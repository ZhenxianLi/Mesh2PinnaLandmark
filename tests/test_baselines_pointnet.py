from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pinna205 import baselines, folds  # noqa: E402
from pinna205.baselines import pointnet as pn  # noqa: E402
from pinna205.schema import SCHEMA  # noqa: E402

torch.set_num_threads(1)

SMALL = pn.Config(points=256, levels=((64, 0.5, 8, (16, 16)), (16, 1.0, 8, (32,)), (8, 2.0, 4, (32,))),
                  global_widths=(64,), head_widths=(32,), dropout=0.0, epochs=1, batch=4, tta=2)


def sphere(n, seed=0):
    X = np.random.default_rng(seed).standard_normal((n, 3))
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def toy_batch(b=4, n=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    xyz = torch.randn(b, n, 3, generator=g) * 10.0
    normals = torch.nn.functional.normalize(torch.randn(b, n, 3, generator=g), dim=-1)
    target = xyz.mean(1, keepdim=True) + torch.randn(b, SCHEMA.n_landmarks, 3, generator=g)
    return xyz, normals, target


def test_farthest_point_sample_is_distinct_and_even_on_a_sphere():
    X = sphere(2000)
    idx = pn.farthest_point_sample(torch.as_tensor(X)[None], 100)[0].numpy()
    assert len(set(idx.tolist())) == 100
    S = X[idx]
    cover = np.linalg.norm(X[:, None] - S[None], axis=-1).min(1).max()
    gaps = np.linalg.norm(S[:, None] - S[None], axis=-1) + np.diag(np.full(100, np.inf))
    assert gaps.min() >= cover - 1e-12                            # each pick was the farthest point left
    hexagonal = np.sqrt(2 * (4 * np.pi / 100) / (3 * np.sqrt(3)))   # covering radius of a perfect tiling
    assert cover < 1.5 * hexagonal
    rng = np.random.default_rng(1)
    random_cover = min(np.linalg.norm(X[:, None] - X[rng.choice(2000, 100, replace=False)][None], axis=-1)
                       .min(1).max() for _ in range(5))
    assert cover < 0.7 * random_cover
    octants = np.bincount(((S > 0) * [1, 2, 4]).sum(1), minlength=8)
    assert octants.min() >= 8 and octants.max() <= 18


def test_ball_query_keeps_to_the_radius():
    g = torch.Generator().manual_seed(0)
    xyz = torch.rand(2, 300, 3, generator=g)
    xyz[:, -1] = 10.0                                             # an isolated point
    centres_idx = torch.cat([pn.farthest_point_sample(xyz[:, :-1], 20), torch.full((2, 1), 299)], dim=1)
    centres = pn.gather(xyz, centres_idx)
    idx = pn.ball_query(xyz, centres, 0.2, 16)
    assert idx.shape == (2, 21, 16)
    d = (pn.gather(xyz, idx) - centres[:, :, None]).norm(dim=-1)
    assert (d <= 0.2 + 1e-6).all()
    assert (idx[:, -1] == 299).all()                              # nothing near: the centre itself
    full = torch.cdist(centres, xyz)
    for b in range(2):
        for s in range(20):
            inside = torch.nonzero(full[b, s] <= 0.2).flatten()
            want = inside[full[b, s, inside].argsort()][:16]
            assert set(idx[b, s, :len(want)].tolist()) == set(want.tolist())


def test_network_shape_and_order_invariance():
    torch.manual_seed(0)
    net = pn.Network(SMALL).eval()
    torch.nn.init.normal_(net.out.weight, std=0.1)                # the last layer starts at zero
    xyz, normals, _ = toy_batch(3)
    with torch.no_grad():
        out = net(xyz, normals)
        perm = torch.randperm(xyz.shape[1])
        shuffled = net(xyz[:, perm], normals[:, perm])
    assert out.shape == (3, SCHEMA.n_landmarks, 3)
    assert out.abs().max() > 0
    assert torch.allclose(out, shuffled, atol=1e-5)
    R = pn.rotation(torch.randn(5, 3))
    assert torch.allclose(R @ R.transpose(1, 2), torch.eye(3).expand(5, 3, 3), atol=1e-6)
    assert torch.allclose(torch.linalg.det(R), torch.ones(5), atol=1e-6)


def test_one_step_reduces_the_loss():
    xyz, normals, target = toy_batch(4, seed=1)
    stats = pn.FoldStats.fit(xyz.numpy(), target.numpy())
    torch.manual_seed(0)
    reg = pn.Regressor(stats, replace(SMALL, lr=1e-2))
    opt = torch.optim.AdamW(reg.net.parameters(), lr=1e-2, weight_decay=0.0)
    reg.net.train()
    with torch.no_grad():
        before = float(reg.loss(xyz, normals, target))
    mean_shape = torch.as_tensor(stats.mean_shape, dtype=torch.float32)
    assert abs(before - float((mean_shape - target).abs().mean())) < 1e-4       # the untrained net: the mean
    reg.step(opt, xyz, normals, target)
    with torch.no_grad():
        after = float(reg.loss(xyz, normals, target))
    assert after < before


def test_prediction_and_state_round_trip():
    xyz, normals, target = toy_batch(4, seed=2)
    reg = pn.Regressor(pn.FoldStats.fit(xyz.numpy(), target.numpy()), SMALL)
    reg.fit(xyz.numpy(), normals.numpy(), target.numpy(), seed=0)
    pred = reg.predict(xyz.numpy(), normals.numpy())
    assert pred.shape == (4, SCHEMA.n_landmarks, 3) and np.isfinite(pred).all()
    again = pn.Regressor.from_state(reg.state()).predict(xyz.numpy(), normals.numpy())
    assert np.allclose(pred, again, atol=1e-5)


def test_training_refuses_a_held_out_ear():
    train, test = folds.split(1)
    with pytest.raises(folds.FoldLeak):
        pn.train_fold(1, [test[0]], clouds={})
    with pytest.raises(folds.FoldLeak):
        pn.train_fold(1, train[:2] + test[:1], clouds={})
    with folds.guard(1):
        with pytest.raises(folds.FoldLeak):
            baselines.canonical_labels(test[:1])
