import numpy as np
import pytest
import trimesh

from pinna205 import folds, fusion
from pinna205.schema import SCHEMA


def labels_on_plane(n, rng):
    """Contours as uneven arcs in the plane z = 0."""
    G = np.zeros((n, SCHEMA.n_landmarks, 3))
    for k, c in enumerate(SCHEMA.contours):
        u = np.sort(rng.uniform(0, 1, (n, c.size)), axis=1)
        G[:, c.start:c.stop, 0] = 20 * np.cos(2 * u + k) + rng.normal(0, 0.5, (n, 1))
        G[:, c.start:c.stop, 1] = 20 * np.sin(2 * u + k)
    return G


def two_lines(G, rng, along_sd=1.0, across_sd=1.0, small=0.1):
    """Surface line wrong along the contour, image line wrong across it."""
    T = SCHEMA.tangents(G)
    N = np.cross(T, [0.0, 0.0, 1.0])
    a = rng.normal(0, 1, G.shape[:2])[..., None]
    b = rng.normal(0, 1, G.shape[:2])[..., None]
    S = G + along_sd * a * T + small * b * N
    I = G + small * rng.normal(0, 1, G.shape[:2])[..., None] * T + across_sd * b * N
    return S, I


def test_components_add_up_and_split_by_direction():
    rng = np.random.default_rng(0)
    G = labels_on_plane(2, rng)
    S, I = two_lines(G, rng)
    along, across = fusion.components(S, I)
    assert np.allclose(S + along + across, I)
    T = SCHEMA.tangents(0.5 * (S + I))
    assert np.allclose(np.sum(across * T, axis=-1), 0.0, atol=1e-12)


def test_directional_weights_take_each_line_where_it_is_right():
    rng = np.random.default_rng(1)
    G = labels_on_plane(40, rng)
    S, I = two_lines(G, rng)
    d = fusion.fit(S, I, G)
    s = fusion.fit(S, I, G, scalar=True)
    assert d.wt.mean() > 0.7 and d.wb.mean() < 0.3 and np.array_equal(s.wt, s.wb)
    err = lambda t: np.linalg.norm(t.apply(S, I) - G, axis=-1).mean()
    assert err(d) < err(s) < min(np.linalg.norm(S - G, axis=-1).mean(), np.linalg.norm(I - G, axis=-1).mean())
    t = fusion.FusionTable.from_arrays(d.to_arrays())
    assert np.array_equal(t.wt, d.wt) and np.array_equal(t.wb, d.wb)


def test_out_of_fold_reads_no_label_of_the_held_out_fold():
    rng = np.random.default_rng(2)
    names = folds.ears()
    G = labels_on_plane(len(names), rng)
    S, I = two_lines(G, rng)
    lab = dict(zip(names, G))
    seen = []

    def label(e):
        folds.label_access(e)          # raises inside the guard of the ear's own fold
        seen.append(e)
        return lab[e]

    plane = trimesh.creation.box(extents=(200, 200, 1e-3))
    X, report = fusion.out_of_fold(S, I, names, label, mesh_fn=lambda e: plane)
    assert np.isfinite(X).all() and set(report) == set(range(folds.n_folds()))
    assert all(r["policy"] in ("none", "uniform", "learned") for r in report.values())
    assert np.linalg.norm(X - G, axis=-1).mean() < np.linalg.norm(S - G, axis=-1).mean()
    with pytest.raises(folds.FoldLeak):
        with folds.guard(0):
            fusion.choose_policy(S, I, names, label, lambda e: plane, among=[0, 1])
