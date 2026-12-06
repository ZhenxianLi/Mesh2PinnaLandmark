import json
import os
import shutil

import numpy as np
import pytest
import trimesh
from scipy.special import eval_legendre, spherical_jn, spherical_yn

from pinna205.acoustic import mesh, numcalc, spectra


def numcalc_available() -> bool:
    exe = numcalc.numcalc_path()
    return bool(shutil.which(exe) or (os.path.isfile(exe) and os.access(exe, os.X_OK)))


def pymeshlab_usable() -> bool:
    try:
        import pymeshlab
    except ImportError:
        return False
    return hasattr(pymeshlab.MeshSet(), "meshing_isotropic_explicit_remeshing")


def tetrahedron():
    V = np.array([[0.0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10]])
    F = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    return V, F


def test_project_files(tmp_path):
    V, F = tetrahedron()
    P = np.array([[1.5, 0, 0], [0, 1.5, 0], [0, 0, 1.5], [-1.5, 0, 0]])
    root = numcalc.write_project(tmp_path / "p", V, F, 3, [3000.0, 3250.0], P)
    nc = (root / numcalc.SOURCE / "NC.inp").read_text().splitlines()
    assert nc[nc.index("## 1. Main Parameters I") + 1] == "2 6 8 0 0 2 1 4 0"     # 4 + 2 elements, 4 + 4 nodes
    assert "0.000001 0.300000e+04 0.0" in nc and "0.000002 0.325000e+04 0.0" in nc
    assert "ELEM 3 TO 3 VELO 0.1 -1 0.0 -1" in nc
    nodes = (root / "ObjectMeshes/Reference/Nodes.txt").read_text().splitlines()
    assert nodes[0] == "4" and nodes[2] == "1 0.0100000 0.0000000 0.0000000"            # written in metres
    grid_nodes = (root / "EvaluationGrids" / numcalc.GRID / "Nodes.txt").read_text().splitlines()
    assert grid_nodes[0] == "4" and grid_nodes[1].startswith("200000 1.5")
    meta = json.loads((root / "project.json").read_text())
    assert meta["source_area_m2"] == pytest.approx(0.5 * np.sqrt(3) * 1e-4)          # face 3, in m^2
    assert not numcalc.step_done(root, 1)


def test_reading_results(tmp_path):
    V, F = tetrahedron()
    root = numcalc.write_project(tmp_path / "p", V, F, 0, [1000.0, 2000.0], np.eye(3) * 1.5)
    for k in (1, 2):
        d = root / numcalc.SOURCE / "be.out" / f"be.{k}"
        d.mkdir(parents=True)
        rows = [f"{200000 + i} {k * (i + 1):.6E} {-i:.6E}" for i in (2, 0, 1)]
        (d / "pEvalGrid").write_text("Mesh2HRTF 1.0.0\n    1\n    1   3\n" + "\n".join(rows) + "\n")
    (root / numcalc.SOURCE / "NC1-1.out").write_text(
        "Step 1, Frequency = 1000 Hz\nCGS solver: number of iterations = 36, relative error = 6.0812e-10\n"
        "Total                                  : 43\n")
    (root / numcalc.SOURCE / "NC2-2.out").write_text(
        "Step 2, Frequency = 2000 Hz\nMaximum number of iterations is reached!\n")
    res = numcalc.read_results(root)
    assert res["pressure"].shape == (3, 2)
    assert np.allclose(res["pressure"][:, 1], [2, 4 - 1j, 6 - 2j])
    log = res["logs"][0]
    assert log["frequency_hz"] == 1000 and log["iterations"] == 36 and log["seconds"] == 43
    assert log["relative_error"] == pytest.approx(6.0812e-10) and log["converged"]
    assert not res["logs"][1]["converged"]
    assert numcalc.step_done(root, 2)


def test_solve_order_resume_and_cleanup(tmp_path):
    fake = tmp_path / "fake_numcalc"
    fake.write_text("#!/bin/sh\nmkdir -p be.out/be.$2\necho $2 >> order.txt\n"
                    "printf 'x\\n200000 1.0 0.0\\n' > be.out/be.$2/pEvalGrid\ntouch be.out/be.$2/pBoundary\n")
    fake.chmod(0o755)
    V, F = tetrahedron()
    root = numcalc.write_project(tmp_path / "p", V, F, 0, [1000.0 * k for k in range(1, 6)], [[1.5, 0, 0]])
    done = numcalc.solve(root, steps=[1, 2, 3, 4], numcalc=str(fake), log=lambda s: None)
    assert sorted(done) == [1, 2, 3, 4] and all(rc == 0 for rc, _ in done.values())
    order = (root / numcalc.SOURCE / "order.txt").read_text().split()
    assert order == ["1", "4", "2", "3"]                                  # alternately low and high
    assert not (root / numcalc.SOURCE / "be.out" / "be.1" / "pBoundary").exists()
    assert sorted(numcalc.solve(root, numcalc=str(fake), log=lambda s: None)) == [5]   # only the missing step
    assert np.allclose(numcalc.read_results(root)["pressure"], 1.0)


def sphere_hrtf_db(freq, a, r, theta, c=spectra.SPEED_OF_SOUND):
    """Rigid sphere of radius a (m), point source at distance r (m), receiver on the surface at angle theta from
    the source direction; level relative to the free field at the centre (Duda and Martens 1998)."""
    k = 2 * np.pi * freq / c
    mu, rho = k * a, r / a
    s = 0.0
    for m in range(int(mu * rho) + 40):
        h = spherical_jn(m, mu * rho) + 1j * spherical_yn(m, mu * rho)
        dh = spherical_jn(m, mu, derivative=True) + 1j * spherical_yn(m, mu, derivative=True)
        s = s + (2 * m + 1) * eval_legendre(m, np.cos(theta)) * h / dh
    return 20 * np.log10(np.abs(rho / mu * s))


@pytest.mark.skipif(not numcalc_available(), reason="NumCalc not found (P205_NUMCALC or the PATH)")
def test_numcalc_on_a_rigid_sphere(tmp_path):
    a = 87.5
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=a)
    face, point = mesh.canal_face(sphere, "left")
    ang = np.radians(np.arange(0.0, 360.0, 30.0))
    P = 1.47 * np.c_[np.cos(ang), np.sin(ang), np.zeros_like(ang)]
    root = numcalc.write_project(tmp_path / "s", sphere.vertices, sphere.faces, face, [1000.0], P)
    done = numcalc.solve(root, log=lambda s: None)
    assert done[1][0] == 0
    res = numcalc.read_results(root)
    assert res["logs"][0]["converged"]
    level = spectra.bem_level(res["pressure"], res["frequencies_hz"], res["source_area_m2"], 1.47)[:, 0]
    theta = np.arccos(np.clip(P @ point / (1.47 * np.linalg.norm(point)), -1, 1))
    assert np.abs(level - sphere_hrtf_db(1000.0, a * 1e-3, 1.47, theta)).max() < 0.3


def test_collapse_of_a_micro_edge_keeps_the_mesh_closed():
    s = trimesh.creation.icosphere(subdivisions=2, radius=80.0)
    V, F = s.vertices.copy(), s.faces.copy()
    a, b = s.edges_unique[0]
    V[b] = V[a] + 1e-4 * (V[b] - V[a])
    m = mesh.clean(V, F)
    assert m.is_watertight and m.is_winding_consistent and len(m.faces) == len(F) - 2
    assert m.edges_unique_length.min() > 1.0
    assert mesh.aspect(m).max() < 5.0


def test_flat_face_is_flipped():
    V = np.array([[0.0, 0, 0], [4, 0, 0], [2, 0.05, 0], [2, -3, 0]])      # c lies almost on the edge a-b
    F = np.array([[0, 1, 2], [1, 0, 3]])
    _, G = mesh.flip_caps(V, F)
    assert sorted(map(sorted, G.tolist())) == [[0, 2, 3], [1, 2, 3]]
    n = np.cross(V[G[:, 1]] - V[G[:, 0]], V[G[:, 2]] - V[G[:, 0]])
    assert (n[:, 2] > 0).all()                                               # orientation kept
    assert mesh.aspect(trimesh.Trimesh(V, G, process=False)).max() < 3.0


def test_source_element_on_a_sphere():
    s = trimesh.creation.icosphere(subdivisions=4, radius=80.0)
    for side, sign in (("left", 1.0), ("right", -1.0)):
        face, point = mesh.canal_face(s, side)
        assert sign * point[1] > 79.0 and np.hypot(point[0], point[2]) <= 3.0 + 1e-9
        assert np.allclose(s.triangles_center[face], point, atol=6.0)


@pytest.mark.skipif(not pymeshlab_usable(), reason="pymeshlab not usable")
def test_prepare_a_graded_mesh_of_a_sphere():
    s = trimesh.creation.icosphere(subdivisions=4, radius=80.0)
    lm = np.array([[0.0, 80.0, 0.0]]) + np.random.default_rng(0).normal(scale=3.0, size=(20, 3))
    bem, q = mesh.prepare(s, lm, "pp99_left")
    assert q["watertight"] and q["aspect_max"] < mesh.MAX_ASPECT
    m = bem.trimesh()
    centres = m.vertices[m.edges_unique].mean(1)
    d = np.linalg.norm(centres - bem.ear_centroid, axis=1)
    fine, coarse = np.median(m.edges_unique_length[d < 30]), np.median(m.edges_unique_length[d > 60])
    assert 1.5 < fine < 2.6 and 4.0 < coarse < 7.0      # the remesher keeps edges within 0.8-1.33 x target
    assert bem.canal_point[1] > 79.0 and bem.canal_area() > 0
