import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import trimesh

from pinna205 import folds, pipeline, stage_a
from pinna205.deep.data import POOL_MANIFEST, SyntheticTensorSet
from pinna205.schema import SCHEMA
from pinna205.template import EarTemplate

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_synthetic", REPO / "scripts/surface/build_synthetic.py")
bs = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = bs        # dataclasses look up the module of a class by name
spec.loader.exec_module(bs)
torch.set_num_threads(1)
L = SCHEMA.n_landmarks
TRAIN, TEST = folds.split(0)
SMALL = ["--fold", "0", "--components", "3", "--k-eig", "8", "--policy", "none"]


def blob() -> trimesh.Trimesh:
    """A smooth closed surface without symmetry, about 60 x 40 x 20 mm, 162 vertices."""
    m = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    u = np.asarray(m.vertices)
    bump = np.exp(-np.sum((u - [0.6, 0.5, 0.6]) ** 2, axis=1) / 0.1)
    return trimesh.Trimesh(u * [30.0, 20.0, 10.0] + 4.0 * bump[:, None] * u, m.faces, process=False)


def variants(mesh: trimesh.Trimesh, n: int, seed: int = 0) -> np.ndarray:
    """n smooth random deformations of a mesh, (n, V, 3)."""
    rng = np.random.default_rng(seed)
    v = np.asarray(mesh.vertices)
    u = v / np.abs(v).max(axis=0)
    out = []
    for _ in range(n):
        a = rng.standard_normal((4, 3))
        out.append(v + np.c_[np.sin(u @ a[:3, 0] + a[3, 0]), np.cos(u @ a[:3, 1] + a[3, 1]),
                             np.sin(u @ a[:3, 2] + a[3, 2])])
    return np.stack(out)


@pytest.fixture
def fold0(tmp_path, monkeypatch):
    """Fold 0 of a toy benchmark in caches under tmp_path: a template, five registered training ears and one
    held-out ear, all deformations of one blob; returns the ear cache."""
    m = blob()
    idx = np.linspace(0, len(m.vertices) - 1, L).astype(int)
    cache = tmp_path / "ears"
    cache.mkdir()
    monkeypatch.setattr(stage_a, "STAGE_A_CACHE", tmp_path / "stage_a")
    monkeypatch.setattr(stage_a, "training_ears", lambda fold: TRAIN[:5])
    monkeypatch.setattr(bs, "EAR_CACHE", cache)
    monkeypatch.setattr(bs, "RUNS_DIR", tmp_path / "runs")          # no cross-validation: --policy is given
    tpl = EarTemplate.from_ear(m, np.asarray(m.vertices)[idx], ear=TRAIN[0])
    stage_a.save_template(0, tpl)
    names = TRAIN[:5] + TEST[:1]
    for ear, v in zip(names, variants(m, len(names))):
        np.savez(cache / f"{ear}.npz", vertices=v.astype(np.float32), faces=m.faces.astype(np.int32),
                 landmarks=v[idx], ear=ear, side=ear.rsplit("_", 1)[1], schema=SCHEMA.name)
        path = stage_a.registration_path(0, ear)
        path.parent.mkdir(parents=True, exist_ok=True)
        pipeline.save_npz(path, vertices=v.astype(np.float32), template_id=stage_a.template_id(tpl))
    return cache


def as_arrays(sample) -> dict:
    op, landmarks, prior, _ = sample
    return {**op.arrays(), "landmarks": landmarks, "prior": prior}


def same_sample(a, b) -> bool:
    """Equal arrays, except that the eigensolver (ARPACK, random start) fixes eigenvectors only up to their sign
    and its tolerance; the diffusion of the network does not depend on either."""
    if sorted(a) != sorted(b):
        return False
    exact = all(np.array_equal(a[k], b[k]) for k in a if k not in ("eigenvalues", "eigenvectors"))
    overlap = np.sum(a["eigenvectors"] * b["eigenvectors"] * a["mass"][:, None], axis=0)   # mass-orthonormal
    return (exact and np.allclose(a["eigenvalues"], b["eigenvalues"], rtol=1e-5, atol=1e-6)
            and np.abs(np.abs(overlap) - 1).max() < 1e-4)


def test_samples_are_reproducible_from_the_seed(fold0):
    assets = bs.fold_assets(0, stage_a.Recipe(components=3), ear_cache=fold0)
    sampler = bs.Sampler(seed=0, k_eig=8)
    first = as_arrays(bs.make_sample(assets, sampler, 3))
    bs.make_sample(assets, sampler, 1)                        # another sample in between changes nothing
    again = as_arrays(bs.make_sample(assets, sampler, 3))
    assert same_sample(first, again)
    other_seed = as_arrays(bs.make_sample(assets, bs.Sampler(seed=1, k_eig=8), 3))
    other_index = as_arrays(bs.make_sample(assets, sampler, 4))
    for x in (other_seed, other_index):
        assert np.abs(x["vertices"] - first["vertices"]).max() > 0.1
    assert first["prior"].shape == first["landmarks"].shape == (L, 3) and np.isfinite(first["prior"]).all()
    # the labels are the template landmarks carried by the synthetic surface (vertices stored as float32)
    assert np.abs(assets.bundle.template.transfer(first["vertices"]) - first["landmarks"]).max() < 1e-4
    # a pure model sample lies in the span of the model, the residual of a training ear takes it out
    model = assets.bundle.model
    for mix, inside in ((0.0, True), (1.0, False)):
        mesh, _ = bs.draw_ear(assets, bs.Sampler(residual_mix=mix, surface_noise=0.0), 3)
        local = [p.inverse().apply(mesh.vertices) for p in assets.poses]
        gap = min(np.abs(x - model.decode(model.encode(x))).max() for x in local)
        assert (gap < 1e-6) == inside


def test_shards_fill_one_pool_that_reads_back(fold0, tmp_path):
    one, split = tmp_path / "one", tmp_path / "split"
    assert bs.main(SMALL + ["--count", "3", "--out", str(one)]) == 0
    assert bs.main(SMALL + ["--count", "2", "--out", str(split)]) == 0
    assert bs.main(SMALL + ["--start", "2", "--count", "1", "--out", str(split)]) == 0
    for i in range(3):
        with np.load(one / f"s{i:05d}.npz") as a, np.load(split / f"s{i:05d}.npz") as b:
            assert same_sample(dict(a), dict(b))
    doc = json.loads((split / POOL_MANIFEST).read_text())
    assert (doc["fold"], doc["count"], doc["k_eig"], doc["components"], doc["seed"]) == (0, 3, 8, 3, 0)
    assert doc["recipe"]["components"] == 3 and doc["policy"] == "none" and doc["code"]
    # a rerun resumes: samples on disk are kept as they are
    stamp = (one / "s00001.npz").stat().st_mtime_ns
    assert bs.main(SMALL + ["--count", "3", "--out", str(one)]) == 0
    assert (one / "s00001.npz").stat().st_mtime_ns == stamp
    assert json.loads((one / "log_00000_00002.json").read_text())["made"] == 0
    # another setting cannot join the pool
    with pytest.raises(SystemExit):
        bs.main(SMALL + ["--start", "3", "--count", "1", "--seed", "1", "--out", str(split)])
    assert not (split / "s00003.npz").exists()

    ds = SyntheticTensorSet(split, fold=0, k_eig=8, prior_sigma=1.5)
    s = ds.get(2)
    n = len(blob().vertices)
    assert len(ds) == 3 and s.name == "s00002"
    assert s.features.shape == (n, 7 + L) and s.ops["xyz"].shape == (n, 3) and s.ops["evecs"].shape == (n, 8)
    assert s.target.shape == s.prior.shape == (L, 3) and torch.isfinite(s.features).all()
    with pytest.raises(ValueError):
        SyntheticTensorSet(split, fold=1)


def test_the_builder_cannot_read_a_held_out_label(fold0, tmp_path, monkeypatch):
    monkeypatch.setattr(stage_a, "training_ears", lambda fold: TRAIN[:5] + TEST[:1])
    with pytest.raises(folds.FoldLeak):
        bs.fold_assets(0, stage_a.Recipe(components=3), ear_cache=fold0)
    with pytest.raises(folds.FoldLeak):
        bs.main(SMALL + ["--count", "1", "--out", str(tmp_path / "pool")])
    assert not (tmp_path / "pool" / "s00000.npz").exists()
