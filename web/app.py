"""TrucoBot: web page to play hands of truco con envido against the MCCFR bot (Gradio).

The bot plays the average strategy of an exported table (experiments/export_policy.py,
truco/algorithms/policy_table.py). The hand runs on the OpenSpiel game (truco/games/hand.py); for
each decision of the bot it is converted to the numba simulator to compute the key, as
mccfr_hand.HandMCCFRPolicy does with the training tables.

The page has three columns: the score and the hand's events; the table (the bot's cards face down
at the top with what it says in a speech bubble, the cards played in the middle, the player's
cards at the bottom); and a panel with a button per legal call. Cards are played by touching them,
which in a window of calls also means not calling (paso).

Each finished hand is appended as one JSON line to logs/; with LOG_REPO set the folder is also
uploaded to that Hugging Face dataset every few minutes (a Space's disk is erased on restart).

Usage:
    python web/app.py --policy results/exports/<name>   # local table
    POLICY_REPO=<user>/<model repo> python web/app.py   # downloads it (on the Space)

Environment: POLICY_REPO, LOG_REPO, and HF_TOKEN if those repos are private.
"""

import argparse
import base64
import json
import os
import threading
import uuid
from datetime import UTC, datetime
from functools import partial
from itertools import permutations
from pathlib import Path

import gradio as gr
import numpy as np
import pyspiel

import truco.games.hand  # noqa: F401  (registers the game)
from truco.algorithms.hand_abstraction import KEY_MODES
from truco.algorithms.policy_table import INFO_FILE, PolicyTable
from truco.games import hand_numba as hn
from truco.games.cards import (
    HAND_SIZE,
    NUM_CARDS,
    NUM_TRUCO_LEVELS,
    SUITS,
    card_to_string,
    envido_value,
    tantos,
    truco_level,
)
from truco.games.cards import rank as card_rank
from truco.games.cards import suit as card_suit
from truco.games.hand import Action

HUMAN, BOT = 0, 1
# Columns of the chart of points by who had the better cards (see `advantage`).
HUMAN_AHEAD, EVEN, BOT_AHEAD = 0, 1, 2
ADVANTAGE_LABELS = ("Ventaja tuya", "Parejo", "Ventaja del bot")
TRUCO_AHEAD_SHARE = 2 / 3  # share of the ways of playing the cards won, to count as ahead
ENVIDO_EVEN_MARGIN = 3  # difference of tantos that still counts as even
WEB_DIR = Path(__file__).parent
CARDS_DIR = WEB_DIR / "assets" / "cards"
LOG_DIR = WEB_DIR / "logs"
POLICY_DIR = WEB_DIR / "policy"  # the table downloaded from POLICY_REPO
LOG_EVERY_MINUTES = 5
LABELS = {
    Action.PASO: "Paso",
    Action.TRUCO: "Truco",
    Action.RETRUCO: "Retruco",
    Action.VALE_CUATRO: "Vale cuatro",
    Action.QUIERO: "Quiero",
    Action.NO_QUIERO: "No quiero",
    Action.MAZO: "Me voy al mazo",
    Action.ENVIDO: "Envido",
    Action.REAL_ENVIDO: "Real envido",
}
# Buttons of the panel besides the cards: (action, kind). The kind gives the color; quiero and no
# quiero have one button per kind, shown according to what they answer.
CALL_BUTTONS = (
    (Action.PASO, "paso"),
    (Action.TRUCO, "truco"),
    (Action.RETRUCO, "truco"),
    (Action.VALE_CUATRO, "truco"),
    (Action.QUIERO, "truco"),
    (Action.NO_QUIERO, "truco"),
    (Action.ENVIDO, "envido"),
    (Action.REAL_ENVIDO, "envido"),
    (Action.QUIERO, "envido"),
    (Action.NO_QUIERO, "envido"),
    (Action.MAZO, "mazo"),
)
# What the bot says (in a speech bubble) for each call; a paso is silent.
BOT_SAYS = {
    Action.TRUCO: "¡Truco!",
    Action.RETRUCO: "¡Quiero retruco!",
    Action.VALE_CUATRO: "¡Quiero vale cuatro!",
    Action.QUIERO: "¡Quiero!",
    Action.NO_QUIERO: "No quiero",
    Action.MAZO: "Me voy al mazo",
    Action.ENVIDO: "Envido",
    Action.REAL_ENVIDO: "¡Real envido!",
}
CSS = """
footer { display: none !important; }
.mesa { --h: min(18vh, 170px); --w: calc(var(--h) * 73 / 113); position: relative;
        container-type: inline-size;
        background: #1e5c38; border-radius: 16px; padding: 18px; min-height: 85vh;
        box-sizing: border-box; display: flex; flex-direction: column;
        justify-content: space-between; align-items: center; }
.mesa .fila { display: flex; gap: 12px; justify-content: center; }
.mesa .centro { background: rgba(0, 0, 0, 0.18); border-radius: 14px; padding: 14px 22px;
                display: flex; flex-direction: column; gap: 12px; }
.mesa img, .mesa .hueco { width: var(--w); height: var(--h); }
.mesa img { image-rendering: pixelated; border-radius: 5px; }
.mesa .hueco { border: 2px dashed rgba(255, 255, 255, 0.2); border-radius: 6px;
               box-sizing: border-box; }
.mesa .jugable { cursor: pointer; transition: transform 0.1s; }
.mesa .jugable:hover { transform: translateY(-12px); }
.mesa .perdio { filter: brightness(0.45); }
.mesa .lado { position: relative; }
.mesa .baraja { position: absolute; z-index: 5; }
.mesa .baraja.arriba { left: 9%; top: calc(18px + var(--h) * 0.4); }
.mesa .baraja.abajo { right: 9%; bottom: calc(18px + var(--h) * 0.4); }
.mesa .baraja img { box-shadow: 3px 3px 0 #d8d2c0, 6px 6px 0 #b9b3a2; }
.mesa .globo { position: absolute; left: calc(100% + 24px); top: 50%; z-index: 6;
               transform: translateY(-50%); background: #fff; color: #111;
               border-radius: 16px; padding: 10px 16px; font-size: 1.2rem; font-weight: 700;
               white-space: nowrap; box-shadow: 0 3px 8px rgba(0, 0, 0, 0.35); }
.mesa .globo::before { content: ""; position: absolute; left: -12px; top: calc(50% - 7px);
                       border: 7px solid transparent; border-right: 7px solid #fff;
                       border-right-width: 12px; border-left-width: 0; }
/* A narrow table has no room at the right of the cards: the bubble goes over them. */
@container (max-width: 820px) {
    .mesa .globo { left: 50%; transform: translate(-50%, -50%); }
    .mesa .globo::before { display: none; }
}
.paso, .paso button { background: #6b7280 !important; color: #fff !important; }
.truco, .truco button { background: #b91c1c !important; color: #fff !important; }
.envido, .envido button { background: #c2570c !important; color: #fff !important; }
.mazo, .mazo button { background: #374151 !important; color: #fff !important; }
.columna-izquierda { height: calc(100vh - 40px); flex-wrap: nowrap !important; }
.registro { flex: 1 1 0 !important; min-height: 0; overflow-y: auto; }
.grafico-bloque { flex: none !important; }
.grafico .titulo { font-weight: 600; margin-bottom: 8px; }
.grafico .columnas { display: flex; gap: 12px; align-items: flex-start; }
.grafico .columna { flex: 1; display: flex; flex-direction: column; align-items: center;
                    gap: 4px; font-size: 0.8rem; text-align: center; }
.grafico .etiqueta { min-height: 2.6em; line-height: 1.3em; }
.grafico .total { font-weight: 700; font-size: 0.9rem; }
.grafico .barra { width: 100%; max-width: 56px; height: 150px; border-radius: 6px;
                  overflow: hidden; display: flex; flex-direction: column-reverse;
                  background: rgba(128, 128, 128, 0.25); }
.grafico .gano { background: #3a9d5d; }
.grafico .perdio { background: #c0504d; }
.grafico .gano, .grafico .perdio { color: #fff; font-size: 0.75rem; display: flex;
                                   align-items: center; justify-content: center; }
.grafico .leyenda { display: flex; gap: 14px; margin-top: 10px; font-size: 0.8rem; }
.grafico .muestra { display: inline-block; width: 10px; height: 10px; border-radius: 2px;
                    margin-right: 5px; }
"""
# Clicks on a playable element of the table (a card, or the deck to go to the mazo) send its
# action to Python (listened on the table, which survives the re-renders of its content).
TABLE_JS = """
element.addEventListener('click', (event) => {
    const target = event.target.closest('[data-action]');
    if (target) trigger('click', {action: Number(target.dataset.action)});
});
"""


# --- Bot ---


class Bot:
    def __init__(self, directory: Path):
        self.table = PolicyTable.load(directory)
        self.info = json.loads((directory / INFO_FILE).read_text())
        if self.info["game"] != "hand":
            raise SystemExit(f"{directory} is a table of {self.info['game']}, not of the hand")
        self.key_mode = KEY_MODES[self.info["key"]]

    def action(self, state, rng: np.random.Generator) -> int:
        s = hn.from_openspiel(state)
        player = hn.current_player(s)
        actions = np.empty(hn.MAX_ACTIONS, dtype=np.int64)
        n = hn.abstract_legal_actions(s, actions)
        probs = self.table.strategy(int(hn.info_key(s, player, self.key_mode)), n)
        action = int(actions[rng.choice(n, p=probs)])
        if action < NUM_TRUCO_LEVELS:  # a level: play the card of that level
            action = int(hn.card_of_level(s, player, action))
        return action


# --- Log of hands ---


class HandLog:
    """Appends finished hands to a JSONL file of this process (unique name, so a restarted Space
    does not overwrite the file uploaded before)."""

    def __init__(self, repo: str | None):
        LOG_DIR.mkdir(exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        self.path = LOG_DIR / f"hands_{stamp}_{uuid.uuid4().hex[:6]}.jsonl"
        self.lock = threading.Lock()
        if repo:
            from huggingface_hub import CommitScheduler

            scheduler = CommitScheduler(
                repo_id=repo,
                repo_type="dataset",
                folder_path=LOG_DIR,
                path_in_repo="hands",
                every=LOG_EVERY_MINUTES,
            )
            self.lock = scheduler.lock  # so a file is not uploaded halfway written

    def write(self, record: dict) -> None:
        with self.lock, self.path.open("a") as f:
            f.write(json.dumps(record) + "\n")


# --- Game ---


def describe(action: int) -> str:
    return card_to_string(action) if action < NUM_CARDS else LABELS[Action(action)]


def deal(game, mano: int, rng: np.random.Generator):
    state = game.new_initial_state()
    state.apply_action(mano)
    for _ in range(2):  # one hand per player
        outcomes = [outcome for outcome, _ in state.chance_outcomes()]
        state.apply_action(int(rng.choice(outcomes)))
    return state


def scoring(state) -> list[tuple[str, int, int]]:
    """How a finished hand scored: (part, winner, points) for the truco and, if it was played,
    the envido (so both players may score in the same hand)."""
    truco_returns = state.truco.returns()
    truco_winner = HUMAN if truco_returns[HUMAN] > 0 else BOT
    parts = [("truco", truco_winner, int(truco_returns[truco_winner]))]
    if state.envido_winner is not None:
        parts.append(("envido", state.envido_winner, state.envido_points))
    return parts


def points_won(state) -> list[int]:
    """Points each player won in a finished hand."""
    won = [0, 0]
    for _, winner, points in scoring(state):
        won[winner] += points
    return won


def truco_win_share(mano: int, cards) -> float:
    """Fraction of the 36 ways of playing the cards (each player's order of its 3 cards) in which
    the human wins the truco, playing the hand without calls on the simulator (so the rules of
    pardas and of the mano apply)."""
    wins = 0
    orders = list(permutations(range(HAND_SIZE)))
    actions = np.empty(hn.MAX_ACTIONS, dtype=np.int64)
    for human_order in orders:
        for bot_order in orders:
            order = [[cards[HUMAN][i] for i in human_order], [cards[BOT][i] for i in bot_order]]
            s = hn.new_state(mano, np.array(cards[HUMAN]), np.array(cards[BOT]))
            while (player := hn.current_player(s)) != hn.TERMINAL:
                n = hn.legal_actions(s, actions)
                if hn.PASO in actions[:n]:  # a window of calls: nobody calls
                    hn.apply_action(s, hn.PASO)
                else:
                    hn.apply_action(s, order[player].pop(0))
            wins += hn.returns(s, HUMAN) > 0
    return wins / len(orders) ** 2


def advantage(state, part: str) -> int:
    """Who had the better cards for a part of the hand: HUMAN_AHEAD, EVEN or BOT_AHEAD. For the
    truco, who wins the hand in at least TRUCO_AHEAD_SHARE of the ways of playing the cards; for
    the envido, the tantos."""
    if part == "truco":
        share = truco_win_share(state.mano, state.cards)
        if share >= TRUCO_AHEAD_SHARE:
            return HUMAN_AHEAD
        if share <= 1 - TRUCO_AHEAD_SHARE:
            return BOT_AHEAD
        return EVEN
    difference = tantos(state.cards[HUMAN]) - tantos(state.cards[BOT])
    if difference > ENVIDO_EVEN_MARGIN:
        return HUMAN_AHEAD
    if difference < -ENVIDO_EVEN_MARGIN:
        return BOT_AHEAD
    return EVEN


class Session:
    """A visitor's match: the current hand, the points won and what happened in the hand."""

    def __init__(self):
        self.id = uuid.uuid4().hex
        self.rng = np.random.default_rng()
        self.score = [0, 0]
        # Points won by each player, by who had the better cards for that part of the hand.
        self.by_advantage = [[0, 0] for _ in ADVANTAGE_LABELS]
        self.hands = 0
        self.first_mano = int(self.rng.integers(2))
        self.new_hand()

    def new_hand(self):
        self.state = deal(GAME, (self.first_mano + self.hands) % 2, self.rng)
        self.events: list[str] = []
        self.played: list[list[int]] = [[], []]  # cards played by each player, in order
        self.bot_says: list[str] = []  # what the bot said since the human's last action
        self.advance()

    def apply(self, player: int, action: int, automatic: bool = False):
        """Applies `action`; an automatic paso of the human keeps the bot's speech bubble."""
        if player == HUMAN and not automatic:
            self.bot_says = []
        if action < NUM_CARDS:
            self.played[player].append(action)
            verb = "Tirás" if player == HUMAN else "El bot tira"
            self.events.append(f"{verb} el {describe(action)}")
        else:
            self.events.append(f"{'Vos' if player == HUMAN else 'Bot'}: {describe(action)}")
            if player == BOT and action in BOT_SAYS:
                self.bot_says.append(BOT_SAYS[action])
        resolving = self.state.envido_pending and action in (Action.QUIERO, Action.NO_QUIERO)
        self.state.apply_action(action)
        if resolving and self.state.declared_string():
            declared = self.state.declared
            human = declared[HUMAN] if declared[HUMAN] is not None else "son buenas"
            bot = declared[BOT] if declared[BOT] is not None else "son buenas"
            self.events.append(f"Envido: vos {human}, bot {bot}")
            self.bot_says.append(str(bot).capitalize())

    def play_card(self, card: int):
        """Plays `card`; in a window of calls, first passes (touching a card means not calling).
        If the bot calls after the pass, the card is not played: the human must answer first."""
        legal = self.legal_actions()
        if card not in legal:
            if Action.PASO not in legal or card not in self.state.cards_left[HUMAN]:
                return  # a stale click does nothing
            self.apply(HUMAN, Action.PASO)
            self.advance()
            if card not in self.legal_actions():
                return
        self.apply(HUMAN, card)
        self.advance()

    def playable_cards(self) -> list[int]:
        """Cards the human can touch now: to play them, or to pass and then play them."""
        legal = self.legal_actions()
        if Action.PASO in legal:
            return list(self.state.cards_left[HUMAN])
        return [a for a in legal if a < NUM_CARDS]

    def advance(self):
        """Plays the bot until it is the human's turn or the hand ends. The human passes
        automatically in a window where it can only pass or go to the mazo and the bot plays next
        (the bot leads the next trick, or the human just played its card)."""
        while not self.state.is_terminal():
            if self.state.current_player() == BOT:
                self.apply(BOT, BOT_PLAYER.action(self.state, self.rng))
            elif self.only_paso_or_mazo():
                self.apply(HUMAN, Action.PASO, automatic=True)
            else:
                break
        if self.state.is_terminal():
            self.finish()

    def only_paso_or_mazo(self) -> bool:
        """Whether the human may only pass or go to the mazo, and after the paso the bot plays."""
        legal = set(self.legal_actions())
        if Action.PASO not in legal or not legal <= {Action.PASO, Action.MAZO}:
            return False
        after = self.state.clone()
        after.apply_action(Action.PASO)
        return after.is_terminal() or after.current_player() != HUMAN

    def finish(self):
        won = points_won(self.state)
        self.score[HUMAN] += won[HUMAN]
        self.score[BOT] += won[BOT]
        for part, winner, points in scoring(self.state):
            self.by_advantage[advantage(self.state, part)][winner] += points
        self.hands += 1
        LOG.write(
            {
                "time": datetime.now(UTC).isoformat(timespec="seconds"),
                "session": self.id,
                "hand": self.hands,
                "mano": "human" if self.state.mano == HUMAN else "bot",
                "human_cards": list(self.state.cards[HUMAN]),
                "bot_cards": list(self.state.cards[BOT]),
                "history": self.state.history_string(),
                "points_human": won[HUMAN],
                "points_bot": won[BOT],
                "policy": BOT_PLAYER.info,
            }
        )

    def legal_actions(self) -> list[int]:
        if self.state.is_terminal():
            return []
        return self.state.legal_actions(HUMAN)


# --- Page ---


def _image(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


# The images go inside the HTML, so they need no file serving (~200 KB in all).
CARD_IMAGES = {
    c: _image(CARDS_DIR / f"{card_rank(c)}_{SUITS[card_suit(c)]}.png") for c in range(NUM_CARDS)
}
BACK_IMAGE = _image(CARDS_DIR / "back.png")


def _card_html(card: int, playable: bool = False, lost: bool = False) -> str:
    if playable:
        return f'<img class="jugable" data-action="{card}" src="{CARD_IMAGES[card]}">'
    return f'<img{" class=perdio" if lost else ""} src="{CARD_IMAGES[card]}">'


def _deck_html(mano: int, playable: bool) -> str:
    """The deck, on the side of the one who dealt (the pie): top left if the human is mano,
    bottom right if the bot is. Touching it goes to the mazo."""
    place = "arriba" if mano == HUMAN else "abajo"
    if playable:
        return (
            f'<div class="baraja {place} jugable" data-action="{int(Action.MAZO)}" '
            f'title="Irse al mazo"><img src="{BACK_IMAGE}"></div>'
        )
    return f'<div class="baraja {place}"><img src="{BACK_IMAGE}"></div>'


def envido_cards(hand) -> list[int]:
    """The cards that make the tantos of `hand`: the two highest of a suit for 20 or more, else
    the highest card."""
    best = [max(hand, key=envido_value)]
    for s in range(len(SUITS)):
        same = sorted((c for c in hand if card_suit(c) == s), key=envido_value, reverse=True)
        if len(same) >= 2 and tantos(tuple(same[:2])) > tantos(tuple(best)):
            best = same[:2]
    return best


def trick_losers(played: list[list[int]]) -> list[list[bool]]:
    """For each card played, whether it lost its trick (not on a parda: equal levels)."""
    lost = [[False] * len(played[p]) for p in (HUMAN, BOT)]
    for i in range(min(len(played[HUMAN]), len(played[BOT]))):
        human, bot = truco_level(played[HUMAN][i]), truco_level(played[BOT][i])
        if human != bot:  # level 0 is the highest card
            lost[HUMAN if human > bot else BOT][i] = True
    return lost


def _row(cells: list[str], slots: int = 0) -> str:
    """A row of cards, padded with empty slots up to `slots`."""
    cells = cells + ['<div class="hueco"></div>'] * (slots - len(cells))
    return f'<div class="fila">{"".join(cells)}</div>'


def table_html(session: Session) -> str:
    """The table: the bot's cards (face down, except at the end of the hand those that prove the
    tantos it declared) with what it says, the cards played (darkened if they lost their trick),
    the human's cards (those that can be touched now are playable) and the deck."""
    state = session.state
    shown = []
    if state.is_terminal() and state.declared[BOT] is not None:
        shown = envido_cards(state.cards[BOT])
    bot_hand = [
        _card_html(c) if c in shown else f'<img src="{BACK_IMAGE}">' for c in state.cards_left[BOT]
    ]
    bubble = ""
    if session.bot_says:
        bubble = f'<div class="globo">{"<br>".join(session.bot_says)}</div>'
    playable = session.playable_cards()
    lost = trick_losers(session.played)
    played = [
        [_card_html(c, lost=lost[p][i]) for i, c in enumerate(session.played[p])]
        for p in (HUMAN, BOT)
    ]
    human_hand = [_card_html(c, c in playable) for c in state.cards_left[HUMAN]]
    rows = [
        '<div class="mesa">',
        _deck_html(state.mano, Action.MAZO in session.legal_actions()),
        _side(_row(bot_hand), bubble),
        '<div class="centro">',
        _row(played[BOT], HAND_SIZE),
        _row(played[HUMAN], HAND_SIZE),
        "</div>",
        _side(_row(human_hand), ""),
        "</div>",
    ]
    return "".join(rows)


def _side(hand: str, bubble: str) -> str:
    """A player's hand, centered, with the speech bubble (absolute: it never moves the cards)."""
    return f'<div class="lado">{hand}{bubble}</div>'


def chart_html(session: Session) -> str:
    """Stacked bars, one per advantage: the share of the points that the human won (bottom) and
    lost (top), with the total points played under that advantage below its label."""
    columns = []
    for label, (human, bot) in zip(ADVANTAGE_LABELS, session.by_advantage, strict=True):
        total = human + bot
        bar = ""
        if total:
            won = 100 * human / total
            text = f"{won:.0f}%" if won >= 12 else ""  # only where the text fits
            bar = (
                f'<div class="gano" style="height:{won:.1f}%">{text}</div>'
                f'<div class="perdio" style="height:{100 - won:.1f}%"></div>'
            )
        columns.append(
            f'<div class="columna"><div class="barra">{bar}</div>'
            f'<div class="etiqueta">{label}</div><div class="total">{total} pts</div></div>'
        )
    return (
        '<div class="grafico"><div class="titulo">Puntos según quién tenía mejores cartas</div>'
        f'<div class="columnas">{"".join(columns)}</div>'
        '<div class="leyenda"><span><span class="muestra gano"></span>ganaste</span>'
        '<span><span class="muestra perdio"></span>perdiste</span></div></div>'
    )


def info_text(session: Session) -> str:
    """Left column, top: score and who is mano."""
    score = f"### Vos {session.score[HUMAN]} · Bot {session.score[BOT]}"
    return f"{score}\n\nEs mano: **{'vos' if session.state.mano == HUMAN else 'el bot'}**"


def log_text(session: Session) -> str:
    """Left column, middle (scrollable): what happened in the hand."""
    return "\n".join(f"{i}. {event}" for i, event in enumerate(session.events, 1))


def status_text(session: Session) -> str:
    """Right column, above the buttons: what the human has to do."""
    state = session.state
    if state.is_terminal():
        won = points_won(state)
        return f"**Fin de la mano.** Ganaste {won[HUMAN]}, el bot {won[BOT]}."
    legal = session.legal_actions()
    if Action.PASO in legal:
        return "Cantá, o tocá una carta para jugar sin cantar."
    if legal[0] < NUM_CARDS:
        return "Tocá una carta."
    return "Respondé."


def render(session: Session):
    actions = session.legal_actions()
    envido_pending = session.state.envido_pending
    call_buttons = []
    for action, kind in CALL_BUTTONS:
        visible = action in actions
        if action in (Action.QUIERO, Action.NO_QUIERO):
            visible = visible and (kind == "envido") == envido_pending
        call_buttons.append(gr.Button(visible=visible))
    return [
        session,
        info_text(session),
        log_text(session),
        chart_html(session),
        table_html(session),
        status_text(session),
        *call_buttons,
        gr.Button(visible=session.state.is_terminal()),
    ]


def start():
    return render(Session())


def touch_table(session: Session, event: gr.EventData):
    """A touched card plays it; the touched deck goes to the mazo."""
    action = int(event.action)
    if action == Action.MAZO:
        return play_call(action, session)
    session.play_card(action)
    return render(session)


def play_call(action: int, session: Session):
    if action in session.legal_actions():  # a stale click does nothing
        session.apply(HUMAN, action)
        session.advance()
    return render(session)


def next_hand(session: Session):
    session.new_hand()
    return render(session)


def build_page() -> gr.Blocks:
    with gr.Blocks(title="TrucoBot", fill_width=True) as page:
        session = gr.State()
        with gr.Row():
            with gr.Column(scale=1, min_width=220, elem_classes="columna-izquierda"):
                gr.Markdown("# TrucoBot\nTruco con envido, 1 contra 1, sin flor.")
                info = gr.Markdown()
                log = gr.Markdown(elem_classes="registro")
                chart = gr.HTML(elem_classes="grafico-bloque")
            with gr.Column(scale=3):
                table = gr.HTML(js_on_load=TABLE_JS)
            with gr.Column(scale=1, min_width=220):
                gr.Markdown("### Cantos")
                status = gr.Markdown()
                call_buttons = [
                    gr.Button(LABELS[action], visible=False, elem_classes=kind)
                    for action, kind in CALL_BUTTONS
                ]
                next_button = gr.Button("Nueva mano", variant="primary", visible=False)
        outputs = [session, info, log, chart, table, status, *call_buttons, next_button]

        page.load(start, outputs=outputs)
        events = {"outputs": outputs, "show_progress": "hidden"}
        table.click(touch_table, inputs=session, **events)
        for (action, _), button in zip(CALL_BUTTONS, call_buttons, strict=True):
            button.click(partial(play_call, action), inputs=session, **events)
        next_button.click(next_hand, inputs=session, **events)
    return page


def policy_dir(arg: Path | None) -> Path:
    if arg is not None:
        return arg
    repo = os.environ.get("POLICY_REPO")
    if not repo:
        raise SystemExit("Pass --policy <dir> or set POLICY_REPO")
    from huggingface_hub import snapshot_download

    # Into the project, where web/prepare.py leaves it at build time: then it is only checked.
    return Path(snapshot_download(repo_id=repo, local_dir=POLICY_DIR))


def main() -> None:
    global GAME, BOT_PLAYER, LOG
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", type=Path, help="exported table (default: POLICY_REPO)")
    args = parser.parse_args()

    GAME = pyspiel.load_game("truco_con_envido")
    BOT_PLAYER = Bot(policy_dir(args.policy))
    LOG = HandLog(os.environ.get("LOG_REPO"))
    print(f"Bot: {BOT_PLAYER.info}", flush=True)
    rng = np.random.default_rng()
    BOT_PLAYER.action(deal(GAME, BOT, rng), rng)  # compiles numba now, not on a visitor's move
    # Sessions are independent (the bot and the log are safe to share), so several visitors' clicks
    # can run at once.
    build_page().queue(default_concurrency_limit=8).launch(css=CSS, footer_links=[])


if __name__ == "__main__":
    main()
