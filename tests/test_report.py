import json

import numpy as np
import pytest

from pinna205 import folds, report
from pinna205.config import HOME, RUNS_DIR
from pinna205.schema import SCHEMA

L = SCHEMA.n_landmarks


def test_rounded_rounds_floats_and_keeps_the_rest():
    doc = {"a": 1.23456789, "b": [np.float64(0.00005), 3, "x"], "c": {"d": np.int64(4), "e": None},
           "f": np.array([1.00004, 2.0])}
    out = report.rounded(doc, 4)
    assert out == {"a": 1.2346, "b": [0.0001, 3, "x"], "c": {"d": 4, "e": None}, "f": [1.0, 2.0]}
    json.dumps(out)                                   # serialisable


def test_write_json_rounds_and_creates_the_directory(tmp_path):
    path = tmp_path / "a" / "b.json"
    report.write_json(path, {"x": 1 / 3})
    assert json.loads(path.read_text()) == {"x": 0.3333}


def test_rel_path_never_returns_an_absolute_path(tmp_path):
    assert report.rel_path(RUNS_DIR / "surface" / "m" / "oof.npz") == "surface/m/oof.npz"
    assert report.rel_path(HOME / "cache" / "x.npz") == "cache/x.npz"
    assert report.rel_path(tmp_path / "elsewhere.npz") == "elsewhere.npz"


def test_choose_policy_per_fold_uses_the_other_folds_only():
    names = folds.ears()
    f = np.array([folds.fold_of_ear(n) for n in names])
    # policy "a" is best everywhere except on fold 0, where "b" is far better: fold 0 must still choose "a"
    a = np.full(len(names), 1.0)
    b = np.full(len(names), 2.0)
    b[f == 0] = 0.1
    choice = report.choose_policy_per_fold({"a": a, "b": b}, names)
    assert choice[0]["policy"] == "a" and all(c["policy"] == "a" for c in choice.values())
    assert choice[0]["scores_mm"]["b"] == pytest.approx(2.0)
    X = report.assemble_by_policy({"a": np.zeros((len(names), L, 3)), "b": np.ones((len(names), L, 3))},
                                  {0: {"policy": "b"}, **{k: {"policy": "a"} for k in range(1, folds.n_folds())}},
                                  names)
    assert np.all(X[f == 0] == 1.0) and np.all(X[f != 0] == 0.0)


def test_per_contour_split_and_paired_report_shapes():
    rng = np.random.default_rng(0)
    names = folds.ears()
    G = rng.normal(size=(len(names), L, 3))
    X = G + 0.1 * rng.normal(size=G.shape)
    split = report.per_contour_split(X, G)
    assert set(split) == set(SCHEMA.names)
    for v in split.values():
        assert v["along_mm"] <= v["mean_mm"] and 0.0 <= v["along_share_of_squared_error"] <= 1.0
    s = report.system_stats(X, G, names)
    assert len(s["per_landmark_mm"]) == L and len(s["fold_means_mm"]) == folds.n_folds()
    p = report.paired_report(np.ones(len(names)), np.full(len(names), 0.9), names, "base", "new")
    assert p["mean_diff_mm"] == pytest.approx(-0.1) and p["half_width95_mm"] == pytest.approx(0.0)
    assert p["base"] == "base" and p["subjects_improved"] == 55
