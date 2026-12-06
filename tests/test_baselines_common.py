import json

import numpy as np
import pytest

from pinna205 import baselines, folds, io
from pinna205.schema import SCHEMA


def test_parsers():
    assert baselines.parse_folds("all") == list(range(folds.n_folds()))
    assert baselines.parse_folds("3,1,1") == [1, 3]
    with pytest.raises(ValueError):
        baselines.parse_folds("7")
    assert baselines.parse_limit(None) == (None, None)
    assert baselines.parse_limit("8,2") == (8, 2) and baselines.parse_limit("5") == (5, 5)
    assert baselines.parse_limit("all,4") == (None, 4)
    train, test = baselines.fold_split(2, (3, 2))
    assert len(train) == 3 and len(test) == 2 and test == folds.split(2)[1][:2]


def test_folds_written_apart_merge_into_one_file(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    truth = {e: rng.standard_normal((SCHEMA.n_landmarks, 3)) for e in folds.ears()}

    def labels(ears):
        for e in ears:
            folds.label_access(e)
        return np.stack([truth[e] for e in ears])

    monkeypatch.setattr(baselines, "canonical_labels", labels)
    for k in (3, 0):
        test = folds.split(k)[1][:4]
        pred = np.stack([truth[e] + 0.5 for e in test])
        info = {"recipe": {"a": 1}, "limited": True, "fold": k, "note": np.float64(1.5)}
        baselines.save_fold(tmp_path, k, test, pred, info, raw=pred + 1.0)
        res = baselines.collect(tmp_path, "toy", variants=("raw",))
    oof = io.load_preds(tmp_path / "oof.npz")
    order = [e for e in folds.ears() if e in set(oof["names"])]
    assert oof["names"] == order and len(order) == 8
    assert list(oof["fold"]) == [folds.fold_of_ear(e) for e in order]
    assert np.allclose(oof["raw"] - oof["points"], 1.0)
    assert res["folds_done"] == [0, 3] and not res["complete"] and res["limited"] and res["recipe"] == {"a": 1}
    assert abs(res["summary"]["mean_mm"] - np.sqrt(3 * 0.25)) < 1e-9
    assert abs(res["summary_raw"]["mean_mm"] - np.sqrt(3 * 2.25)) < 1e-9
    assert json.loads((tmp_path / "results.json").read_text())["folds"]["fold0"]["note"] == 1.5
    assert not list(tmp_path.rglob(".*tmp*"))
    test = folds.split(1)[1][:2]
    baselines.save_fold(tmp_path, 1, test, np.stack([truth[e] for e in test]), {"recipe": {"a": 2}})
    with pytest.raises(ValueError):
        baselines.collect(tmp_path, "toy")


def test_policy_of_a_fold_is_chosen_on_the_other_folds(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    truth = {e: rng.standard_normal((SCHEMA.n_landmarks, 3)) for e in folds.ears()}
    monkeypatch.setattr(baselines, "canonical_labels", lambda ears: np.stack([truth[e] for e in ears]))
    # mean offsets on the other folds: fold 0 a 0.5 / b 0.15, fold 1 a 0.3 / b 0.4, fold 2 a 0.3 / b 0.35
    off = {0: {"a": 0.1, "b": 0.6}, 1: {"a": 0.5, "b": 0.1}, 2: {"a": 0.5, "b": 0.2}}
    for k, o in off.items():
        test = folds.split(k)[1][:2]
        var = {v: np.stack([truth[e] + d for e in test]) for v, d in o.items()}
        baselines.save_fold(tmp_path, k, test, var["a"], {"recipe": {}}, **var)
    res = baselines.collect(tmp_path, "toy", variants=("a", "b"), choose=("a", "b"))
    assert res["choice_per_fold"] == {"0": "b", "1": "a", "2": "a"}
    oof = io.load_preds(tmp_path / "oof.npz")
    f = np.asarray(oof["fold"])
    assert np.allclose(oof["points"][f == 0], oof["b"][f == 0])
    assert np.allclose(oof["points"][f == 2], oof["a"][f == 2])
