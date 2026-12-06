import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from pinna205 import folds, metric, report
from pinna205.schema import SCHEMA

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("emphasis_script", REPO / "scripts/analysis/emphasis.py")
script = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = script
spec.loader.exec_module(script)

L = SCHEMA.n_landmarks


def straight_labels(n):
    X = np.zeros((n, L, 3))
    X[..., 0] = np.arange(L)                 # every contour runs along x
    return X


def test_resample_means_give_the_interval_of_metric_bootstrap_for_every_column():
    rng = np.random.default_rng(3)
    v = rng.normal(size=(55, 7)) + 0.1 * np.arange(7)
    means = script.resample_means(v, chunk=333)
    assert means.shape == (metric.N_BOOT, 7)
    assert np.allclose(means, script.resample_means(v, chunk=metric.N_BOOT), rtol=0, atol=1e-12)
    lo, hi = script.percentile_interval(means)
    for j in range(v.shape[1]):
        assert np.allclose((lo[j], hi[j]), metric.bootstrap(v[:, j]), rtol=0, atol=1e-12)


def test_bootstrap_p_agrees_with_the_interval_and_is_never_zero():
    rng = np.random.default_rng(4)
    v = np.c_[rng.normal(1.0, 0.5, 55), rng.normal(0.0, 0.5, 55), rng.normal(-1.0, 0.5, 55)]
    means = script.resample_means(v, n_boot=2000)
    p = script.bootstrap_p(means)
    lo, hi = script.percentile_interval(means)
    assert p[0] == pytest.approx(2 / 2001) and p[2] == pytest.approx(2 / 2001)
    assert p[1] > 0.05 and lo[1] < 0 < hi[1]
    assert np.array_equal(p < 0.05, (lo > 0) | (hi < 0))
    assert np.all(p > 0) and np.all(p <= 1)


def test_benjamini_hochberg_is_a_step_up_procedure():
    assert script.benjamini_hochberg([0.01, 0.04, 0.03, 0.005]).all()
    assert script.benjamini_hochberg([0.001, 0.2, 0.03, 0.04]).tolist() == [True, False, False, False]
    # the smallest p-value misses its own threshold (0.02) but a larger rank passes: all up to that rank count
    assert script.benjamini_hochberg([0.03, 0.035, 0.05, 0.9], q=0.08).tolist() == [True, True, True, False]
    assert not script.benjamini_hochberg([0.5, 0.9]).any()


def test_subject_rows_equal_metric_subject_means_per_column():
    ears = folds.ears()
    v = np.random.default_rng(5).normal(size=(len(ears), 4))
    names, rows = script.subject_rows(v, ears)
    assert rows.shape == (55, 4)
    for j in range(4):
        n2, s = metric.subject_means(v[:, j], ears)
        assert names == n2 and np.allclose(rows[:, j], s)


def test_relative_change_and_paired_change():
    rel, (lo, hi) = script.relative_change(np.full(55, 2.0), np.full(55, 1.5))
    assert rel == pytest.approx(-0.25) and lo == pytest.approx(-0.25) and hi == pytest.approx(-0.25)
    ears = folds.ears()
    rng = np.random.default_rng(6)
    base = 2.0 + 0.3 * rng.normal(size=len(ears))
    new = base - 0.2 + 0.05 * rng.normal(size=len(ears))
    p = script.paired_change(base, new, ears)
    ref = metric.paired(base, new, ears)
    assert "adopt" not in p
    assert p["mean_diff_mm"] == pytest.approx(ref["mean_diff_mm"]) and p["relative"] == pytest.approx(ref["relative"])
    assert p["relative_ci95"][0] < p["relative"] < p["relative_ci95"][1] < 0
    assert list(p["ci95_mm"]) == pytest.approx(list(ref["ci95_mm"]))


def test_choices_between_two_systems():
    d1 = np.array([[1.0, 3.0], [1.0, 3.0], [1.0, 1.0]])
    d2 = np.array([[2.0, 2.0], [2.0, 2.0], [2.0, 2.0]])
    oc = script.oracle_choices(d1, d2)
    assert oc["per_landmark"].tolist() == [[True, False]]
    assert oc["per_ear"].tolist() == [[True], [True], [True]]          # a tie picks the first
    X1, X2 = np.zeros((3, 2, 3)), np.ones((3, 2, 3))
    Y = script.choose(X1, X2, oc["per_landmark"])
    assert np.all(Y[:, 0] == 0) and np.all(Y[:, 1] == 1)
    # out of fold: the choice for a fold reads the other folds only
    fold = np.array([0, 0, 1, 1])
    a = np.array([[5.0, 1.0], [5.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
    b = np.full((4, 2), 2.0)
    c = script.choice_out_of_fold(a, b, fold)
    assert c[:2, 0].all() and not c[2:, 0].any()
    a2 = a.copy()
    a2[:2] = 100.0                                                       # fold 0's own values change
    assert np.array_equal(script.choice_out_of_fold(a2, b, fold)[:2], c[:2])


def test_error_cosine_of_along_and_across_errors():
    G = straight_labels(2)
    X1 = G + np.array([1.0, 1.0, 0.0])
    X2 = G + np.array([1.0, -1.0, 0.0])
    cos = script.error_cosine(X1, X2, G)
    assert cos["error_vector"] == pytest.approx(0.0) and cos["along"] == pytest.approx(1.0)
    assert cos["across"] == pytest.approx(-1.0)
    assert script.error_cosine(X1, X1, G)["error_vector"] == pytest.approx(1.0)
    assert script.error_cosine(X1, 2 * G - X1, G)["error_vector"] == pytest.approx(-1.0)
    assert math.isnan(script.error_cosine(G + [1.0, 0, 0], G + [2.0, 0, 0], G)["across"])


def test_arc_length_runs_from_the_upper_end():
    pts = np.array([[0, 0, 3.0], [0, 0, 2.0], [0, 0, 0.0]])
    assert np.allclose(script.arc_from_upper_end(pts), [0, 1 / 3, 1])
    assert np.allclose(script.arc_from_upper_end(pts[::-1]), [1, 1 / 3, 0])      # the point at z = 2 is 1/3 down


def test_region_summary_matches_the_shared_split():
    rng = np.random.default_rng(7)
    G = 10.0 * rng.normal(size=(6, L, 3))
    X = G + rng.normal(size=G.shape)
    comp = script.components(X, G)
    summary = script.region_summary(comp)
    ref = report.per_contour_split(X, G)
    for c in SCHEMA.names:
        for k in ("mean_mm", "along_mm", "across_mm"):
            assert summary[c][k] == pytest.approx(ref[c][k])
    assert summary["all"]["mean_mm"] == pytest.approx(metric.ear_errors(X, G).mean())
    assert np.allclose(script.ear_values(comp)["all"]["distance"], metric.ear_errors(X, G))
    assert set(summary) == {"all", *SCHEMA.names}


def test_family_summary_and_ranking():
    rows = [{"all": {"mean_mm": 1.0, "along_mm": 0.5, "across_mm": 0.2}},
            {"all": {"mean_mm": 3.0, "along_mm": 1.5, "across_mm": 0.4}}]
    f = script.family_summary(rows)["all"]
    assert (f["mean_mm"], f["mean_min_mm"], f["mean_max_mm"]) == (2.0, 1.0, 3.0)
    assert f["across_mm"] == pytest.approx(0.3) and f["along_max_mm"] == 1.5
    r = script.best_and_worst({"a": 2.0, "b": 1.0, "c": 3.0})
    assert (r["best"], r["worst"], r["spread_mm"], r["order"]) == ("b", "c", 2.0, ["b", "a", "c"])
