import numpy as np

from truco.algorithms import mccfr
from truco.algorithms.policy_table import SCALE, PolicyTable, export


def _random_tables(seed: int) -> mccfr.Tables:
    tables = mccfr.Tables.create(10, num_actions=5)
    rng = np.random.default_rng(seed)
    for key in rng.integers(0, 1 << 62, size=600):
        slot = mccfr.find_or_insert(tables.keys, tables.stats, key)
        n = rng.integers(2, 6)
        tables.strategy_sum[slot, :n] = rng.random(n) * rng.choice([1e-3, 1.0, 1e5])
    return tables


def test_export_matches_the_average_strategy():
    tables = _random_tables(0)
    table = export(tables)
    assert len(table.keys) == tables.num_entries
    assert np.all(np.diff(table.keys) > 0)
    out = np.empty(5)
    for key in table.keys:
        mccfr.average_strategy(tables.keys, tables.strategy_sum, key, 5, out)
        got = table.strategy(int(key), 5)
        assert abs(got.sum() - 1) < 1e-9
        assert np.abs(got - out).max() < 5 / SCALE


def test_keys_without_strategy_are_dropped_and_played_uniformly():
    tables = mccfr.Tables.create(6, num_actions=3)
    visited = mccfr.find_or_insert(tables.keys, tables.stats, 7)
    tables.strategy_sum[visited] = [1.0, 3.0, 0.0]
    mccfr.find_or_insert(tables.keys, tables.stats, 9)  # stored, but only regrets
    table = export(tables)
    assert table.keys.tolist() == [7]
    assert np.allclose(table.strategy(7, 3), [0.25, 0.75, 0.0], atol=1 / SCALE)
    assert np.allclose(table.strategy(9, 3), [1 / 3] * 3)
    assert np.allclose(table.strategy(123, 2), [0.5, 0.5])


def test_save_and_load(tmp_path):
    table = export(_random_tables(1))
    table.save(tmp_path, {"game": "hand"})
    loaded = PolicyTable.load(tmp_path)
    assert np.array_equal(loaded.keys, table.keys)
    assert np.array_equal(loaded.probs, table.probs)
