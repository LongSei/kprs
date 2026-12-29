"""The ALMANAC merge must refuse a damaged set of shards, not score it.

Every test here builds its own screen and its own shard files inside pytest's
``tmp_path``, so no test can name a real artefact. An earlier test of this
merge overwrote the recorded results with random predictions; passing the right
path fixed that instance, and getting the directory by construction is what
stops the next test from having to remember.

The cases are the ways a shard can land and still look present, because
presence was the original check and presence is what a broken shard satisfies:
a fold missing, a column of nulls, one non-finite value, a short column, and
the same fold written by two shards.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

N_CELLS, N_DRUGS = 12, 6


@pytest.fixture()
def screen(tmp_path, monkeypatch):
    """A small synthetic screen, written where the loader will find it."""
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    mask = np.ones((N_CELLS, N_DRUGS))
    R = rng.normal(size=(N_CELLS, N_DRUGS))
    np.savez(tmp_path / "almanac_features.npz", R=R, mask=mask,
             Zc=rng.normal(size=(N_CELLS, 8)),
             Zd=rng.normal(size=(N_DRUGS, 8)))
    base = {"cell_mean": {"name": "per-cell-line mean",
                          "per_drug_pcc": [0.4] * N_DRUGS}}
    out = tmp_path / "results.json"
    out.write_text(json.dumps(base))
    return tmp_path, out


def write_shard(d: Path, name: str, cols: dict) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(json.dumps({
        "folds": [int(k) for k in cols],
        "cols": cols,
        "audit": [{"drug": int(k), "config": 0, "epochs": 5, "val_pcc": 0.1}
                  for k in cols]}))


def good_col(j: int) -> list:
    return [float(x) for x in np.random.default_rng(j).normal(size=N_CELLS)]


def all_folds() -> dict:
    return {str(j): good_col(j) for j in range(N_DRUGS)}


def run_merge(screen):
    import run_almanac_fusion as F
    tmp, out = screen
    F.merge(tmp / "shards", out)


def test_complete_set_is_scored(screen):
    tmp, out = screen
    write_shard(tmp / "shards", "shard_00.json", all_folds())
    run_merge(screen)
    assert "fusion_raw" in json.loads(out.read_text())


def test_missing_fold_is_refused(screen):
    tmp, _ = screen
    cols = all_folds()
    del cols["3"]
    write_shard(tmp / "shards", "shard_00.json", cols)
    with pytest.raises(SystemExit, match="absent"):
        run_merge(screen)


def test_all_null_column_is_refused(screen):
    """Presence alone passed this one, which is why the check changed."""
    tmp, _ = screen
    cols = all_folds()
    cols["2"] = [None] * N_CELLS
    write_shard(tmp / "shards", "shard_00.json", cols)
    with pytest.raises(SystemExit, match="not finite"):
        run_merge(screen)


def test_single_non_finite_value_is_refused(screen):
    tmp, _ = screen
    cols = all_folds()
    cols["4"][7] = None
    write_shard(tmp / "shards", "shard_00.json", cols)
    with pytest.raises(SystemExit, match="not finite"):
        run_merge(screen)


def test_short_column_is_refused(screen):
    tmp, _ = screen
    cols = all_folds()
    cols["1"] = cols["1"][:-2]
    write_shard(tmp / "shards", "shard_00.json", cols)
    with pytest.raises(SystemExit, match="expected"):
        run_merge(screen)


def test_duplicate_fold_is_refused(screen):
    tmp, _ = screen
    write_shard(tmp / "shards", "shard_00.json", all_folds())
    write_shard(tmp / "shards", "shard_01.json", {"2": good_col(2)})
    with pytest.raises(SystemExit, match="twice"):
        run_merge(screen)


def test_a_real_results_file_is_never_named(screen):
    """The guard against the mistake that prompted these tests."""
    tmp, _ = screen
    assert not (tmp / "data").exists()
    assert Path.cwd() == tmp


def test_a_shard_cannot_declare_what_was_owed(screen):
    """The folds field is a shard's own claim and must carry no authority.

    A shard that announces it covered every fold while writing no column must
    still be refused: what is owed comes from the screen on this machine, not
    from shard output.
    """
    tmp, _ = screen
    d = tmp / "shards"
    d.mkdir(parents=True, exist_ok=True)
    (d / "shard_00.json").write_text(json.dumps({
        "folds": list(range(N_DRUGS)),   # the lie
        "cols": {},                      # the truth
        "audit": []}))
    with pytest.raises(SystemExit, match="absent"):
        run_merge(screen)


def test_an_empty_column_cannot_claim_nothing_was_owed(screen):
    """An empty column for a fold the screen does owe must be refused."""
    tmp, _ = screen
    cols = all_folds()
    cols["0"] = []
    write_shard(tmp / "shards", "shard_00.json", cols)
    with pytest.raises(SystemExit, match="expected"):
        run_merge(screen)
