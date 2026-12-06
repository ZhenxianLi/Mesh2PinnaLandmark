from collections import OrderedDict

import numpy as np
import pytest
import torch
import trimesh
from scipy.spatial.transform import Rotation

from pinna205 import folds
from pinna205.deep import data
from pinna205.deep.model import heatmaps
from pinna205.deep.operators import compute_operators
from pinna205.schema import SCHEMA

torch.set_num_threads(1)
L = SCHEMA.n_landmarks


def test_random_rotation_is_a_bounded_rotation():
    rng = np.random.default_rng(0)
    assert np.allclose(data.random_rotation(0.0, rng), np.eye(3))
    for _ in range(20):
        R = data.random_rotation(8.0, rng)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12) and abs(np.linalg.det(R) - 1) < 1e-12
        assert np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))) <= 8.0 + 1e-6


def test_canonical_rotation_brings_rotated_priors_to_one_pose():
    rng = np.random.default_rng(1)
    base = rng.normal(scale=10.0, size=(L, 3))
    rots = Rotation.random(6, random_state=2).as_matrix()
    priors = [base @ R.T + rng.normal(size=3) * 20 + rng.normal(scale=0.05, size=base.shape) for R in rots]
    ref = data.canonical_reference(priors)
    assert abs(np.linalg.norm(ref) - 1) < 1e-12 and np.allclose(ref.mean(axis=0), 0, atol=1e-12)
    posed = [(p - p.mean(0)) @ data.canonical_rotation(p, ref).T for p in priors]
    for x in posed[1:]:
        assert np.abs(x - posed[0]).max() < 0.5                       # same pose up to the noise


class _OneEar(data.EarTensorSet):
    """An EarTensorSet over one synthetic sample, without the ear cache."""

    def __init__(self, augment):
        self.device = self.cache_device = torch.device("cpu")
        self.prior_sigma, self.use_prior, self.augment = 1.5, True, augment
        self._cache, self.cache_size = OrderedDict(), 4
        rng = np.random.default_rng(0)
        V = 300
        xyz = torch.tensor(rng.normal(scale=15, size=(V, 3)) + [10, 80, 5], dtype=torch.float32)
        normals = torch.nn.functional.normalize(torch.tensor(rng.normal(size=(V, 3)), dtype=torch.float32))
        prior = xyz[:L].clone()
        target = prior + torch.tensor(rng.normal(scale=1.5, size=(L, 3)), dtype=torch.float32)
        eye = torch.eye(V).to_sparse()
        ops = {"xyz": xyz, "mass": torch.rand(V) + 0.1, "evals": torch.linspace(0, 1, 8),
               "evecs": torch.randn(V, 8), "grad_x": eye, "grad_y": eye}
        feats = data.input_features(xyz, normals, torch.randn(V, 1), prior, 1.5, True)
        self.sample = data.EarSample("pp02_left", ops, feats, target, prior)

    def get(self, i):
        return self.sample


def pairwise(x, y):
    return np.linalg.norm(x.double().numpy()[:, None] - y.double().numpy()[None], axis=-1)


def test_ear_augmentation_is_a_similarity_and_leaves_the_cache_alone():
    ds = _OneEar(data.AugmentConfig(ear_rotation_deg=15.0, ear_scale=0.1))
    base = ds.get(0)
    feats0 = base.features.clone()
    aug = ds.augmented(0, np.random.default_rng(3))
    d0 = pairwise(base.ops["xyz"], base.prior)
    ratio = pairwise(aug.ops["xyz"], aug.prior)[d0 > 1e-3] / d0[d0 > 1e-3]
    s = float(np.median(ratio))
    assert abs(s - 1) <= 0.1 + 1e-6 and np.abs(ratio - s).max() < 1e-3        # distances scale by one factor
    assert torch.allclose(aug.ops["mass"], base.ops["mass"] * s * s, rtol=1e-3)
    assert torch.allclose(aug.ops["evals"], base.ops["evals"] / (s * s), rtol=1e-3)
    assert abs((aug.prior - aug.target).norm(dim=1).mean().item()
               - s * (base.prior - base.target).norm(dim=1).mean().item()) < 1e-3
    assert (aug.features[:, :3] - base.features[:, :3]).abs().max() > 1e-3
    assert torch.allclose(aug.features[:, 6], base.features[:, 6])           # curvature is scale-free
    assert torch.allclose(aug.features[:, 7:], heatmaps(aug.prior, aug.ops["xyz"], 1.5), atol=1e-5)
    assert torch.equal(ds.get(0).features, feats0)


def test_prior_augmentation_moves_the_prior_only():
    ds = _OneEar(data.AugmentConfig(prior_rotation_deg=5.0, prior_translation_mm=1.0, prior_noise_mm=0.3))
    base = ds.get(0)
    worse = []
    for i in range(10):
        aug = ds.augmented(0, np.random.default_rng(i))
        assert torch.equal(aug.ops["xyz"], base.ops["xyz"]) and torch.equal(aug.target, base.target)
        worse.append((aug.prior - aug.target).norm(dim=1).mean().item())
    assert np.mean(worse) > (base.prior - base.target).norm(dim=1).mean().item()


def test_uncanon_inverts_the_canonical_pose():
    R = Rotation.from_rotvec([0.1, 0.5, -0.3]).as_matrix()
    c = np.array([3.0, 70.0, -4.0])
    p = np.random.default_rng(4).normal(size=(L, 3))
    s = data.EarSample("x", {}, torch.zeros(1), torch.zeros(1), torch.zeros(1), (R, c))
    assert np.allclose(data.EarTensorSet.uncanon(s, (p - c) @ R.T + c), p)


def synthetic_predictions(seed=0):
    """Labels, a stage-A-like prior and an image-line-like estimate for every ear of the benchmark."""
    rng = np.random.default_rng(seed)
    names = folds.ears()
    labels = rng.normal(scale=10.0, size=(len(names), L, 3))
    prior = labels + rng.normal(scale=0.5, size=labels.shape)
    image = labels + rng.normal(scale=0.5, size=labels.shape)
    failed = rng.choice(len(names), 6, replace=False)
    prior[failed] += 8.0
    return names, labels, prior, image, failed


def test_repair_replaces_failed_priors_with_thresholds_from_the_other_folds():
    names, labels, prior, image, failed = synthetic_predictions()
    r = data.repair_priors(names, prior, image)
    assert set(np.flatnonzero(r.replaced)) == set(failed.tolist())
    assert np.array_equal(r.points[failed], image[failed])
    keep = np.setdiff1d(np.arange(len(names)), failed)
    assert np.array_equal(r.points[keep], prior[keep])
    fold = np.array([folds.fold_of_ear(n) for n in names])
    d = r.disagreement
    assert r.tau[2] == pytest.approx(data.repair_threshold(d[fold != 2]))
    # the disagreements of fold 2 do not move its own threshold
    image2 = image.copy()
    image2[fold == 2] += 3.0
    assert data.repair_priors(names, prior, image2).tau[2] == pytest.approx(r.tau[2])
    lm = data.repair_priors(names, prior, image, unit="landmark")
    assert lm.replaced.shape == (len(names), L) and lm.replaced[failed].mean() > 0.9
    assert lm.replaced[keep].mean() < 0.01


def test_repair_threshold_is_median_plus_mad():
    v = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    assert data.repair_threshold(v, 5.0) == pytest.approx(3.0 + 5.0 * 1.0)
    with pytest.raises(ValueError):
        data.repair_threshold([])


def test_synthetic_pool_round_trip(tmp_path):
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=12.0)
    op = compute_operators(mesh, k_eig=12)
    rng = np.random.default_rng(5)
    lm = mesh.vertices[rng.choice(len(mesh.vertices), L)]
    data.write_pool_manifest(tmp_path, fold=3, count=2, k_eig=12, description="test pool")
    for i in range(2):
        data.write_synthetic_sample(tmp_path / f"s{i:05d}.npz", op, lm, lm + 0.5)
    (tmp_path / "s00002.npz").write_bytes(b"truncated")
    ds = data.SyntheticTensorSet(tmp_path, fold=3, k_eig=8, prior_sigma=1.5)
    assert len(ds) == 3
    s = ds.get(0)
    assert s.features.shape == (len(mesh.vertices), 7 + L) and s.ops["evecs"].shape[1] == 8
    assert torch.allclose(s.target + 0.5, s.prior, atol=1e-5)
    assert ds.get(2).name == "s00000"                         # an unreadable sample is skipped
    with pytest.raises(ValueError):
        data.SyntheticTensorSet(tmp_path, fold=1)
    with pytest.raises(ValueError):
        data.write_synthetic_sample(tmp_path / "bad.npz", op, lm[:10], lm[:10])
