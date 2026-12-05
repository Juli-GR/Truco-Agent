"""Compact, read-only copy of an MCCFR average strategy, for playing (not training).

A training checkpoint (mccfr.Tables) keeps an open-addressing hash table with regrets and
unnormalized strategy sums, most of it free slots and data only training needs. To play, only the
average strategy of each stored information set is needed, so `export` keeps:

- keys.npy: int64 (entries,), sorted, the keys with a nonzero strategy sum;
- probs.npy: uint8 (entries, actions), the normalized average strategy scaled to 0..255.

A key is looked up by binary search. Keys that were dropped (never visited, or visited only as the
traverser, so their strategy sum is zero) are played uniformly, as mccfr.average_strategy does.
Rounding to 1/255 changes each probability by at most 1/510 before renormalizing.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from truco.algorithms import mccfr

SCALE = 255
INFO_FILE = "info.json"
CHUNK = 1 << 22  # slots processed at a time, to export tables larger than RAM


@dataclass
class PolicyTable:
    keys: np.ndarray  # int64 (entries,), sorted
    probs: np.ndarray  # uint8 (entries, actions)

    def save(self, directory: Path, info: dict) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "keys.npy", self.keys)
        np.save(directory / "probs.npy", self.probs)
        (directory / INFO_FILE).write_text(json.dumps(info, indent=2))

    @classmethod
    def load(cls, directory: Path, mmap: bool = True) -> "PolicyTable":
        mode = "r" if mmap else None
        return cls(
            keys=np.load(directory / "keys.npy", mmap_mode=mode),
            probs=np.load(directory / "probs.npy", mmap_mode=mode),
        )

    def nbytes(self) -> int:
        return self.keys.nbytes + self.probs.nbytes

    def strategy(self, key: int, n: int) -> np.ndarray:
        """Average strategy over the first `n` actions of the information set with `key`
        (uniform if it is not stored)."""
        i = int(np.searchsorted(self.keys, key))
        if i < len(self.keys) and self.keys[i] == key:
            row = self.probs[i, :n].astype(np.float64)
            total = row.sum()
            if total > 0:
                return row / total
        return np.full(n, 1.0 / n)


def export(tables: mccfr.Tables) -> PolicyTable:
    """Compact copy of the average strategy of `tables`, reading them chunk by chunk (so they can
    be memory-mapped)."""
    keys_parts, probs_parts = [], []
    for start in range(0, len(tables.keys), CHUNK):
        keys = np.asarray(tables.keys[start : start + CHUNK])
        sums = np.asarray(tables.strategy_sum[start : start + CHUNK], dtype=np.float64)
        totals = sums.sum(axis=1)
        used = (keys != mccfr.EMPTY) & (totals > 0)
        keys_parts.append(keys[used])
        probs_parts.append(np.rint(sums[used] / totals[used, None] * SCALE).astype(np.uint8))
    keys = np.concatenate(keys_parts)
    probs = np.concatenate(probs_parts)
    order = np.argsort(keys, kind="stable")
    return PolicyTable(keys=keys[order], probs=probs[order])
