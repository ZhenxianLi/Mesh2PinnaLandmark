import numpy as np
import pytest
import torch
import trimesh

from pinna205.deep import model as dm
from pinna205.deep.model import LandmarkDiffusionNet, LearnedDiffusion, ModelConfig
from pinna205.deep.operators import compute_operators
from pinna205.schema import SCHEMA

torch.set_num_threads(1)
L = SCHEMA.n_landmarks


def toy_ops(V=300, k=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    dense = torch.randn(V, V, generator=g) * 0.01
    return {"xyz": torch.randn(V, 3, generator=g) * 15, "mass": torch.rand(V, generator=g) + 0.1,
            "evals": torch.linspace(0, 2, k), "evecs": torch.randn(V, k, generator=g) * 0.05,
            "grad_x": dense.to_sparse(), "grad_y": dense.T.to_sparse()}


def test_input_channels_follow_the_schema():
    assert ModelConfig(head="displace").in_channels == 7 + L
    assert ModelConfig(head="heatmap").in_channels == 7 + L
    assert ModelConfig(head="scratch").in_channels == 7
    with pytest.raises(ValueError):
        ModelConfig(head="protocol")


def test_diffusion_preserves_constants_and_smooths():
    op = compute_operators(trimesh.creation.icosphere(subdivisions=3, radius=10.0), k_eig=32)
    evals, evecs, mass = (torch.tensor(np.asarray(x, np.float32))
                          for x in (op.eigenvalues, op.eigenvectors, op.mass))
    layer = LearnedDiffusion(channels=2)
    with torch.no_grad():
        layer.log_t.fill_(2.0)
    noise = torch.randn(len(mass), 1, generator=torch.Generator().manual_seed(0))
    out = layer(torch.cat([torch.ones(len(mass), 1), noise], 1), evals, evecs, mass)
    assert torch.allclose(out[:, 0], torch.ones(len(mass)), atol=1e-4)
    assert out[:, 1].std() < 0.5 * noise.std()


def test_soft_argmax_recovers_a_peaked_heatmap():
    ops = toy_ops()
    m = LandmarkDiffusionNet(ModelConfig(head="scratch", logit_scale=100.0))
    logits = torch.zeros(len(ops["xyz"]), 4)
    targets = [7, 42, 100, 250]
    for j, v in enumerate(targets):
        logits[v, j] = 60.0
    pos = m.decode(logits, ops)
    assert torch.allclose(pos, ops["xyz"][targets], atol=1e-3)


def test_untrained_heatmap_decode_returns_the_prior():
    ops = toy_ops()
    m = LandmarkDiffusionNet(ModelConfig(head="heatmap", prior_sigma=3.0))
    prior = ops["xyz"][:L] + 0.5
    pos = m.decode(torch.zeros(len(ops["xyz"]), L), ops, prior)
    assert torch.allclose(pos, prior, atol=1e-4)


def test_displacement_is_bounded_by_max_shift_and_trainable():
    ops = toy_ops()
    cfg = ModelConfig(head="displace", width=16, n_blocks=1, k_eig=16, max_shift=6.0)
    m = LandmarkDiffusionNet(cfg)
    with torch.no_grad():
        for p in m.disp.parameters():
            p.mul_(50.0)                                    # drive the offset into saturation
    prior = ops["xyz"][:L].clone()
    pos = m.predict(torch.randn(len(ops["xyz"]), cfg.in_channels) * 50.0, ops, prior)
    off = pos - prior
    assert pos.shape == (L, 3)
    assert off.abs().max() <= cfg.max_shift + 1e-4 and off.abs().max() > 0.9 * cfg.max_shift
    assert off.norm(dim=-1).max() <= cfg.max_shift * np.sqrt(3) + 1e-4
    pos.sum().backward()
    touched = {n.split(".")[0] for n, p in m.named_parameters() if p.grad is not None}
    assert {"disp", "blocks", "inp"} <= touched and "head" not in touched


@pytest.mark.parametrize("head", dm.HEADS)
def test_every_head_runs_forward_and_backward(head):
    ops = toy_ops()
    cfg = ModelConfig(head=head, width=16, n_blocks=2, k_eig=16)
    m = LandmarkDiffusionNet(cfg)
    pos, logits = m.outputs(torch.randn(len(ops["xyz"]), cfg.in_channels), ops, ops["xyz"][:L] + 1.0)
    assert pos.shape == (L, 3) and (logits is None) == (head == "displace")
    loss, dist = dm.landmark_loss(pos, ops["xyz"][:L], 3.0)
    if logits is not None:
        assert logits.shape == (len(ops["xyz"]), L) and logits.abs().max() <= cfg.logit_scale
        loss = loss + dm.heatmap_loss(logits, ops, ops["xyz"][:L], 2.0)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_chunked_reductions_agree_with_the_plain_ones(monkeypatch):
    ops = toy_ops(V=300)
    cfg = ModelConfig(head="displace", width=16, n_blocks=2, k_eig=16)
    torch.manual_seed(0)
    m = LandmarkDiffusionNet(cfg)
    feats, prior = torch.randn(300, cfg.in_channels), ops["xyz"][:L] + 1.0

    def run():
        m.zero_grad()
        pos = m.predict(feats, ops, prior)
        pos.square().sum().backward()
        return pos.detach(), {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}

    plain, g_plain = run()
    monkeypatch.setattr(dm, "CHUNKED", "1")
    monkeypatch.setattr(dm, "CHUNK", 64)
    chunked, g_chunked = run()
    assert torch.allclose(plain, chunked, atol=1e-4)
    for n in g_plain:
        assert torch.allclose(g_plain[n], g_chunked[n], rtol=1e-3, atol=1e-5), n


def test_snapshots_do_not_alias_the_live_weights():
    m = LandmarkDiffusionNet(ModelConfig(width=8, n_blocks=1, k_eig=4))
    alias = {k: v.detach().cpu() for k, v in m.state_dict().items()}      # the bug: same storage on the CPU
    snap = m.state_copy()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(1.0)
    live = m.state_dict()
    assert all(torch.equal(alias[k], live[k]) for k in live)              # the alias followed the update
    assert not any(torch.equal(snap[k], live[k]) for k in live if live[k].is_floating_point())


def test_average_and_checkpoint_round_trip(tmp_path):
    a = LandmarkDiffusionNet(ModelConfig(width=8, n_blocks=1, k_eig=4)).state_copy()
    b = {k: v + 2.0 for k, v in a.items()}
    avg = dm.average_states([a, b])
    assert all(torch.allclose(avg[k], a[k] + 1.0) for k in a)
    ref = np.random.default_rng(0).normal(size=(L, 3))
    dm.save_checkpoint(tmp_path / "m.pt", avg, ref, half=True, epoch=7)
    ck = dm.load_checkpoint(tmp_path / "m.pt")
    assert ck["epoch"] == 7 and np.allclose(ck["canon_ref"], ref)
    assert all(ck["state"][k].dtype == torch.float32 and torch.allclose(ck["state"][k], avg[k], atol=2e-2)
               for k in avg)
    dm.save_snapshots(tmp_path / "s.pt", {60: b, 50: a})
    snaps, none = dm.load_snapshots(tmp_path / "s.pt")
    assert sorted(snaps) == [50, 60] and none is None and torch.equal(snaps[60]["inp.weight"], b["inp.weight"])
    doc = torch.load(tmp_path / "m.pt", weights_only=True)
    torch.save({**doc, "schema": "another-schema"}, tmp_path / "x.pt")
    with pytest.raises(ValueError):
        dm.load_checkpoint(tmp_path / "x.pt")
