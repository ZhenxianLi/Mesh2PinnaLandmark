import json

import numpy as np
import pytest
import torch
import trimesh

from pinna205 import folds
from pinna205.deep import ensemble
from pinna205.deep.data import canonical_reference
from pinna205.deep.model import LandmarkDiffusionNet, save_checkpoint
from pinna205.deep.registry import model_config, member_recipe
from pinna205.schema import SCHEMA

torch.set_num_threads(1)
L = SCHEMA.n_landmarks


def test_geometric_median_basics():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(L, 3))
    same = np.stack([x] * 3)
    assert np.allclose(ensemble.weighted_geometric_median(same, np.ones((3, L))), x)
    X = np.stack([x + rng.normal(scale=0.01, size=x.shape) for _ in range(4)] + [x + 10.0])
    med = ensemble.weighted_geometric_median(X, np.ones((5, L)), blocks=())
    assert np.abs(med - x).max() < 0.05 and np.abs(X.mean(0) - x).max() > 1.0
    # pooled over a block, a source far off on one landmark loses weight on the whole block
    Y = np.stack([x, x + 1.0, x + 1.0])
    Y[1, 0] += 50.0
    a, b = SCHEMA.blocks[0]
    pooled = ensemble.weighted_geometric_median(Y, np.ones((3, L)))
    single = ensemble.weighted_geometric_median(Y, np.ones((3, L)), blocks=())
    assert np.abs(pooled[a + 5] - x[a + 5]).mean() < np.abs(single[a + 5] - x[a + 5]).mean()
    batch = ensemble.weighted_geometric_median(np.stack([Y, Y], axis=1), np.ones((3, L)))
    assert np.allclose(batch[0], pooled) and np.allclose(batch[1], pooled)


def test_reliability_weights_count_families_equally():
    W = ensemble.reliability_weights(np.ones((3, L)), ["a", "a", "b"], p=8)
    assert np.allclose(W[0] + W[1], W[2]) and np.allclose(W.sum(0), 1)
    E = np.ones((2, L))
    E[0, :10] = 0.5
    W = ensemble.reliability_weights(E, ["a", "b"], p=4)
    assert np.all(W[0, :10] > 0.9) and np.allclose(W[:, 10:], 0.5)


def members_for_all_ears(seed=0):
    """Labels of every ear and two sources, each reliable on a different half of the landmarks."""
    rng = np.random.default_rng(seed)
    names = folds.ears()
    G = rng.normal(scale=10.0, size=(len(names), L, 3))
    noise = np.ones(L)
    noise[L // 2:] = 4.0
    S = np.stack([G + rng.normal(size=G.shape) * noise[:, None],
                  G + rng.normal(size=G.shape) * noise[::-1, None]])
    return names, G, S


def test_combination_weights_are_estimated_without_the_held_out_fold():
    names, G, S = members_for_all_ears()
    labels = dict(zip(names, G))

    def label(ear):
        folds.label_access(ear)                 # raises FoldLeak for an ear of the guarded fold
        return labels[ear]

    out, fitted = ensemble.cross_validated_combination(S, names, ["m0", "m1"], ["a", "b"], label,
                                                       p_grid=(0, 4, 8))
    assert sorted(fitted) == list(range(folds.n_folds())) and np.isfinite(out).all()
    err = np.linalg.norm(out - G, axis=-1).mean()
    assert err < min(np.linalg.norm(S[m] - G, axis=-1).mean() for m in range(2))
    assert all(c.p > 0 for c in fitted.values())
    # changing the labels and the predictions of the held-out fold changes neither its weights nor p
    fold = np.array([folds.fold_of_ear(n) for n in names])
    labels2 = {n: (g + 5.0 if folds.fold_of_ear(n) == 1 else g) for n, g in labels.items()}
    S2 = S.copy()
    S2[:, fold == 1] += 1.0
    _, fitted2 = ensemble.cross_validated_combination(S2, names, ["m0", "m1"], ["a", "b"],
                                                      lambda e: (folds.label_access(e), labels2[e])[1],
                                                      p_grid=(0, 4, 8))
    assert np.array_equal(fitted2[1].weights, fitted[1].weights) and fitted2[1].p == fitted[1].p
    assert not np.array_equal(fitted2[2].weights, fitted[2].weights)


def tiny_bundle(path, prior):
    """Two members (crop frame scratch head; canonical pose displacement head) with random tiny weights."""
    families = {}
    for name in ("scratch_s0", "canpre_s0"):
        recipe = {**member_recipe(name), "width": 8, "blocks": 1, "k_eig": 8}
        cfg = model_config(recipe)
        torch.manual_seed(0)
        ref = canonical_reference([prior, prior + 1.0]) if recipe["canon"] else None
        models = []
        for tag in ("fold0", "final"):
            save_checkpoint(path / name / f"{tag}.pt", LandmarkDiffusionNet(cfg).state_copy(), ref, half=True)
            models.append({"file": f"{tag}.pt", "weight": 3.0 if tag == "final" else 1.0})
        families[name] = {"family": recipe["family"], "recipe": recipe, "models": models}
    sources = list(families) + [ensemble.PRIOR_SOURCE]
    (path / "config.json").write_text(json.dumps({"schema": SCHEMA.name, "pooling": "contour", "p": 8.0,
                                                  "sources": sources, "members": families}))
    np.savez_compressed(path / "tables.npz", sources=np.array(sources), weights=np.full((3, L), 1 / 3),
                        schema=SCHEMA.name)


def test_bundle_round_trip_and_schema_check(tmp_path):
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=15.0)
    rng = np.random.default_rng(1)
    prior = mesh.vertices[rng.choice(len(mesh.vertices), L)] + rng.normal(scale=0.3, size=(L, 3))
    tiny_bundle(tmp_path, prior)
    ens = ensemble.SurfaceEnsemble(tmp_path)
    assert [len(m.models) for m in ens.members] == [2, 2] and ens.members[1].models[0][2] is not None
    preds = ens.member_predictions(mesh, prior)
    assert set(preds) == {"scratch_s0", "canpre_s0", ensemble.PRIOR_SOURCE}
    out = ens.predict(mesh, prior)
    assert out.shape == (L, 3) and np.isfinite(out).all()
    assert np.abs(np.linalg.norm(out, axis=1) - 15.0).max() < 0.2        # snapped onto the surface
    only = ensemble.SurfaceEnsemble(tmp_path, members=["canpre_s0"])
    assert only.combine({"canpre_s0": prior}).shape == (L, 3)
    meta = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({**meta, "schema": "another-schema"}))
    with pytest.raises(ValueError):
        ensemble.SurfaceEnsemble(tmp_path)
