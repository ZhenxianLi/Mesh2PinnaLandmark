import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from pinna205 import contours, correct, folds, nicp, pipeline, ssm, stage_a
from pinna205.earset import CachedEar
from pinna205.schema import SCHEMA
from pinna205.shape import Rigid
from pinna205.template import EarTemplate


def blob(subdivisions: int = 3) -> trimesh.Trimesh:
    """A smooth closed surface without symmetry: an ellipsoid with a bump, about 60 x 40 x 20 mm."""
    m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    u = np.asarray(m.vertices)
    bump = np.exp(-np.sum((u - [0.6, 0.5, 0.6]) ** 2, axis=1) / 0.1)
    return trimesh.Trimesh(u * [30.0, 20.0, 10.0] + 4.0 * bump[:, None] * u, m.faces, process=False)


def smooth_variants(mesh: trimesh.Trimesh, n: int, seed: int = 0, amplitude: float = 1.0) -> np.ndarray:
    """n smooth random deformations of a mesh, (n, V, 3)."""
    rng = np.random.default_rng(seed)
    v = np.asarray(mesh.vertices)
    u = v / np.abs(v).max(axis=0)
    out = []
    for _ in range(n):
        a = rng.standard_normal((4, 3)) * amplitude
        out.append(v + np.c_[np.sin(u @ a[:3, 0] + a[3, 0]), np.cos(u @ a[:3, 1] + a[3, 1]),
                             np.sin(u @ a[:3, 2] + a[3, 2])])
    return np.stack(out)


def landmark_vertices(mesh: trimesh.Trimesh) -> np.ndarray:
    return np.linspace(0, len(mesh.vertices) - 1, SCHEMA.n_landmarks).astype(int)


def test_ssm_reconstructs_its_training_samples():
    m = blob()
    V = smooth_variants(m, 7)
    model = ssm.DenseSSM.fit(V, m.faces, n_components=6)
    for v in V:
        assert np.abs(model.decode(model.encode(v)) - v).max() < 1e-6
    with pytest.raises(ValueError):
        ssm.DenseSSM.fit(V, m.faces, n_components=7)


def test_stages_default_to_the_whole_model():
    assert ssm.FitConfig().stages is None
    assert ssm.fit_stages(60) == (10, 20, 40, 60)
    assert ssm.fit_stages(100) == (10, 20, 40, 100)
    assert ssm.fit_stages(30) == (10, 20, 30)
    assert ssm.fit_stages(5) == (5,)
    assert ssm.fit_stages(30, (10, 20, 40, 60)) == (10, 20, 30)


def test_fit_releases_every_component():
    m = blob(2)
    model = ssm.DenseSSM.fit(smooth_variants(m, 48, amplitude=0.5), m.faces, n_components=45)
    coeffs = 0.5 * np.sqrt(model.variance)
    target = trimesh.Trimesh(model.decode(coeffs), m.faces, process=False)
    cfg = ssm.FitConfig(curvature_weight=0.0, normal_threshold=0.0)
    fitted, pose = ssm.fit_to_mesh(model, target, cfg)
    assert np.all(fitted[40:] != 0.0)
    assert np.abs(pose.apply(model.decode(fitted)) - target.vertices).mean() < 0.2
    truncated, _ = ssm.fit_to_mesh(model, target, ssm.FitConfig(stages=(10, 20, 40), curvature_weight=0.0))
    assert np.all(truncated[40:] == 0.0)


def test_nicp_registers_a_mesh_onto_a_moved_copy():
    m = blob()
    move = Rigid(Rotation.from_rotvec([0.02, -0.03, 0.04]).as_matrix(), np.array([0.8, -0.5, 0.6]))
    moved = trimesh.Trimesh(move.apply(m.vertices), m.faces, process=False)
    start = nicp.rigid_icp(m.vertices, moved)
    out = nicp.register(m, moved, nicp.NICPConfig(), initial=start)
    assert np.abs(out - moved.vertices).max() < 1e-3


def test_nicp_landmark_term_moves_the_correspondence():
    m = blob()
    target = trimesh.Trimesh(smooth_variants(m, 1, seed=3)[0], m.faces, process=False)
    idx = landmark_vertices(m)
    tpl = EarTemplate.from_ear(m, np.asarray(m.vertices)[idx])
    L = nicp.landmark_operator(len(m.vertices), m.faces, tpl.face_idx, tpl.bary)
    slid = [m.vertex_neighbors[i][0] for i in idx]       # labels one edge away from the closest-point match
    goal = np.asarray(target.vertices)[slid]
    free = nicp.register(m, target, nicp.NICPConfig())
    pinned = nicp.register(m, target, nicp.NICPConfig(landmark_weight=5.0), target_landmarks=goal,
                           landmark_map=L)
    err = [np.linalg.norm(tpl.transfer(v) - goal, axis=1).mean() for v in (free, pinned)]
    assert err[1] < 0.5 * err[0]


def test_correctors_are_exact_on_linear_data():
    rng = np.random.default_rng(0)
    C = rng.standard_normal((60, 6))
    B = rng.standard_normal((6, 3 * SCHEMA.n_landmarks))
    Y = (C @ B + rng.standard_normal(3 * SCHEMA.n_landmarks)).reshape(60, SCHEMA.n_landmarks, 3)
    lc = correct.LandmarkCorrector.fit(C, Y, alpha=1e-10)
    assert np.abs(lc.apply(C) - Y).max() < 1e-6 and lc.apply(C[0]).shape == (SCHEMA.n_landmarks, 3)
    M = rng.standard_normal((6, 6))
    cc = correct.CoefficientCorrector.fit(C, C @ M + 1.0, alpha=1e-10)
    assert np.abs(cc.apply(C) - (C @ M + 1.0)).max() < 1e-6
    variant = correct.LandmarkCorrector.fit(C, Y, nonlinear_modes=2, size_interaction=3)
    back = correct.LandmarkCorrector.from_arrays(variant.to_arrays())
    assert np.allclose(back.apply(C), variant.apply(C)) and back.weights.shape == (6 + 3 + 2 + 1, Y[0].size)


def test_policy_is_chosen_on_the_other_folds():
    f = np.repeat(np.arange(5), 4)
    errors = {"none": np.where(f == 0, 0.1, 2.0), "uniform": np.full(20, 1.5), "learned": np.full(20, 1.5)}
    assert stage_a.choose_policy(0, errors, f) == "uniform"          # the low errors of fold 0 do not count
    assert stage_a.choose_policy(1, errors, f) == "uniform"          # ties go to the simpler policy
    assert stage_a.choose_policy(0, errors, np.zeros(20, int)) is None


def synthetic_bundle(n: int = 6) -> tuple[pipeline.ModelBundle, np.ndarray]:
    m = blob(2)
    tpl = EarTemplate.from_ear(m, np.asarray(m.vertices)[landmark_vertices(m)])
    V = smooth_variants(m, n)
    bundle = stage_a.build_model(tpl, V, stage_a.Recipe(components=n - 1))
    rng = np.random.default_rng(1)
    coeffs = rng.standard_normal((n, n - 1))
    bundle.corrector = correct.LandmarkCorrector.fit(coeffs, [tpl.transfer(v) for v in V])
    bundle.resampler = contours.Resampler.fit("uniform")
    return bundle, V


def test_bundle_round_trip_and_mean_shape_fallback(tmp_path):
    bundle, V = synthetic_bundle()
    bundle.save(tmp_path / "a")
    back = pipeline.ModelBundle.load(tmp_path / "a")
    target = trimesh.Trimesh(V[0], bundle.model.faces, process=False)
    assert np.array_equal(pipeline.predict_ear(bundle, target), pipeline.predict_ear(back, target))
    assert back.resampler.policy == "uniform" and back.fit == bundle.fit
    est = stage_a.StageA(tmp_path / "a")
    left, right = est.extract(trimesh.creation.box(extents=(1.0, 1.0, 1.0)))    # nothing inside the crop boxes
    assert np.allclose(left, pipeline.mean_landmarks(bundle)) and np.allclose(right, left @ SCHEMA.mirror())
    np.savez(tmp_path / "other.npz", schema="another-schema", x=np.zeros(1))
    with pytest.raises(ValueError):
        pipeline.load_npz(tmp_path / "other.npz")


def test_a_bundle_without_the_template_mesh_predicts_the_same(tmp_path):
    bundle, V = synthetic_bundle()
    bundle.save(tmp_path / "a")
    t = pipeline.load_npz(tmp_path / "a" / "template.npz")
    del t["vertices"], t["faces"]
    pipeline.save_npz(tmp_path / "a" / "template.npz", **t)        # as released: no copy of the template ear
    back = pipeline.ModelBundle.load(tmp_path / "a")
    assert np.array_equal(back.template.mesh.faces, bundle.model.faces)
    target = trimesh.Trimesh(V[2], bundle.model.faces, process=False)
    assert np.array_equal(pipeline.predict_ear(bundle, target), pipeline.predict_ear(back, target))
    assert np.array_equal(pipeline.mean_landmarks(bundle), pipeline.mean_landmarks(back))
    coeffs, pose = np.full(len(bundle.model.variance), 0.3), Rigid(np.eye(3), np.zeros(3))
    for corrected in (True, False):
        assert np.array_equal(pipeline.landmarks_of_fit(bundle, coeffs, pose, corrected),
                              pipeline.landmarks_of_fit(back, coeffs, pose, corrected))


def write_ear(cache, ear, mesh, landmarks):
    np.savez(cache / f"{ear}.npz", vertices=np.asarray(mesh.vertices, np.float32),
             faces=np.asarray(mesh.faces, np.int32), landmarks=landmarks, ear=ear, side=ear.rsplit("_", 1)[1],
             schema=SCHEMA.name)


def test_fold_code_cannot_read_a_held_out_label(tmp_path, monkeypatch):
    monkeypatch.setattr(stage_a, "STAGE_A_CACHE", tmp_path / "stage_a")
    train, test = folds.split(0)
    m = blob()
    idx = landmark_vertices(m)
    cache = tmp_path / "ears"
    cache.mkdir()
    names = train[:3] + test[:1]
    for ear, v in zip(names, smooth_variants(m, len(names), seed=2)):
        write_ear(cache, ear, trimesh.Trimesh(v, m.faces, process=False), v[idx])
    ears = [CachedEar(e, cache / f"{e}.npz") for e in names]
    stage_a.save_template(0, EarTemplate.from_ear(ears[0].mesh, ears[0].landmarks))
    cfg = nicp.NICPConfig(alphas=(50.0, 5.0), inner_iterations=2, landmark_weight=5.0)
    assert stage_a.register_ear(0, train[1], cfg, cache_dir=cache)["landmark_residual_mm"] < 1.0
    with pytest.raises(folds.FoldLeak):
        stage_a.register_ear(0, test[0], cfg, cache_dir=cache)
    tpl = stage_a.load_template(0)
    V = smooth_variants(tpl.mesh, 4, seed=5)
    recipe = stage_a.Recipe(components=2, fit=ssm.FitConfig(iterations_per_stage=2))
    with folds.guard(0):
        stage_a.train(tpl, ears[:3], V[:3], recipe)
        with pytest.raises(folds.FoldLeak):
            stage_a.train(tpl, ears, V, recipe)
