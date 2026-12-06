import numpy as np
import pytest
import torch

from pinna205.image import heatmap_net as hn
from pinna205.image import net
from pinna205.image.train import Trainer, TrainConfig, group
from pinna205.schema import SCHEMA

torch.set_num_threads(1)


def blobs(uv, H, W, sigma):
    return hn.gaussian_heatmaps(torch.as_tensor(uv, dtype=torch.float64)[None], H, W, sigma)[0].numpy()


def test_decoding_a_gaussian_heatmap_within_a_tenth_of_a_pixel():
    rng = np.random.default_rng(0)
    H, W = 60, 70
    uv = rng.uniform([15, 15], [W - 15, H - 15], (12, 2))
    got, conf = net.decode(blobs(uv, H, W, 6.0), mode="dark", sigma_px=6.0)    # the width of the targets
    assert np.abs(got - uv).max() < 0.1 and np.allclose(conf, 1.0, atol=0.02)
    got, _ = net.decode(blobs(uv, H, W, 1.5), mode="centroid")                  # a peak inside the window
    assert np.abs(got - uv).max() < 0.1
    with pytest.raises(ValueError):
        net.decode(blobs(uv, H, W, 1.5), mode="mix")


def test_affine_warp_round_trip():
    H, W = 64, 80
    M, theta = hn.affine_matrices(H, W, 7.0, 1.06, 3.0, -2.0)
    uv = np.array([[[30.3, 20.7], [50.0, 40.2]]])
    moved = hn.apply_affine_uv(M[None], uv)
    assert np.allclose(hn.apply_affine_uv(np.linalg.inv(M)[None], moved), uv)
    img = torch.as_tensor(blobs(uv[0], H, W, 2.5))[None].float()
    warped = hn.warp(img, theta[None])[0].numpy()               # the image moves where M moves the targets
    got, _ = net.decode(warped, mode="dark", sigma_px=2.5 * 1.06)
    assert np.abs(got - moved[0]).max() < 0.1
    _, theta_id = hn.affine_matrices(H, W, 0.0, 1.0, 0.0, 0.0)
    assert torch.allclose(hn.warp(img, theta_id[None]), img, atol=1e-5)
    assert hn.tta_transforms(1) == [(0.0, 1.0, 0.0, 0.0)] and len(hn.tta_transforms(8)) == 8


def test_rotated_normals_follow_the_image():
    M, _ = hn.affine_matrices(32, 32, 90.0, 1.0, 0.0, 0.0)     # a quarter turn in the image plane
    x = torch.zeros(1, 4, 2, 2)
    x[:, 1] = 1.0                                             # normal along +x (to the right in the image)
    r = net.rotate_normals(x, M[None], "dn")
    # the image direction +u turns into +v (down), which is -z
    assert torch.allclose(r[:, 1], torch.zeros(1, 2, 2), atol=1e-6)
    assert torch.allclose(r[:, 3], -torch.ones(1, 2, 2))


@pytest.mark.parametrize("arch", net.ARCHS)
def test_networks_put_out_one_map_per_landmark_and_offset(arch):
    torch.manual_seed(0)
    m = net.make_net(arch, net.n_channels("dn"), 2 * SCHEMA.n_landmarks, pretrained=False).eval()
    with torch.no_grad():
        y = m(torch.randn(1, 4, 50, 70))
    assert y.shape == (1, 2 * SCHEMA.n_landmarks, 50, 70) and torch.all(y == 0)   # the output starts at zero
    with pytest.raises(ValueError):
        net.make_net("unet32", 4, 2)


def test_the_step_budget_is_respected():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    N, H, W, K = 3, 40, 48, SCHEMA.n_landmarks
    X = rng.standard_normal((N, 4, H, W)).astype(np.float32)
    UV = rng.uniform(8, 32, (N, K, 2))
    cfg = TrainConfig(pretrained=False, steps=3, batch=2, check_every=100, tta=3)
    tr = Trainer(cfg, 4, px=0.5, device=torch.device("cpu"))
    tr.fit(X, UV, np.ones((N, K), bool), np.zeros((N, K)), log=lambda m: None)
    assert tr.steps_done == 3 and [h["step"] for h in tr.history] == [3]
    uv, conf, off = tr.predict(X[0])
    assert uv.shape == (K, 2) and conf.shape == (K,) and off.shape == (K,)
    st = tr.state()
    again = Trainer.from_state(st, torch.device("cpu"))
    assert again.cfg.steps == 3 and not again.cfg.pretrained
    assert all(torch.equal(a, b) for a, b in zip(again.net.state_dict().values(), st["net"].values()))
    with pytest.raises(ValueError):
        Trainer.from_state({**st, "schema": "another-schema"})


def test_a_bundle_of_another_schema_is_refused(tmp_path):
    from pinna205.image.image_line import ImageLine
    np.savez(tmp_path / "bundle.npz", schema="another-schema", groups=np.array(["g"]))
    with pytest.raises(ValueError, match="schema"):
        ImageLine(tmp_path)


def test_group_settings():
    g = group("hrnet_canonical_t25_p45", {"steps": 7})
    assert g.pose == "canonical" and g.train.arch == "hrnet_w32" and g.train.steps == 7
    assert g.train.occl_weight == 1.0 and g.view.R().shape == (3, 3)
    with pytest.raises(ValueError):
        group("resunet_crop_t0_p20", {"no_such_setting": 1})
