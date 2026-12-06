import h5py
import numpy as np
import pytest

from pinna205.acoustic import design, grid, sofa, spectra, warp
from pinna205.schema import SCHEMA


def ear_like_landmarks():
    """Four open contours on arcs in the plane y = 70 mm, about 1 mm between neighbours, like a pinna."""
    X = np.zeros((SCHEMA.n_landmarks, 3))
    for k, c in enumerate(SCHEMA.contours):
        t = np.linspace(0.0, 1.0, c.size)
        r = 30.0 - 6.0 * k
        X[c.start:c.stop] = np.c_[r * np.cos(np.pi * t), np.full(c.size, 70.0), r * np.sin(np.pi * t)]
    return X


# warp ---------------------------------------------------------------------------------------------------------------

def test_field_reproduces_a_common_displacement_and_isolated_landmarks():
    L = ear_like_landmarks()
    d = np.array([0.4, -0.3, 0.2])
    F = warp.field(L, L, np.tile(d, (len(L), 1)))
    assert np.allclose(F, d, atol=1e-12)                      # at the landmarks
    near = L + np.array([0.0, 3.0, 0.0])                      # within 4 mm of a landmark
    assert np.allclose(warp.field(near, L, np.tile(d, (len(L), 1))), d, atol=1e-12)
    assert warp.fidelity(L, np.tile(d, (len(L), 1))) == pytest.approx(1.0)
    iso = np.c_[np.arange(5) * 40.0, np.zeros(5), np.zeros(5)]    # landmarks 16 sigma apart
    D = np.random.default_rng(0).normal(size=(5, 3))
    assert np.allclose(warp.field(iso, iso, D), D, atol=1e-9)


def test_field_fades_to_zero_beyond_the_fade_out():
    L = ear_like_landmarks()
    D = np.random.default_rng(1).normal(size=L.shape)
    far = L[:3] + np.array([0.0, warp.FADE[1] + 0.5, 0.0])
    assert np.all(warp.field(far, L, D) == 0.0)
    mid = L[:1] + np.array([0.0, 0.5 * (warp.FADE[0] + warp.FADE[1]), 0.0])
    assert 0.0 < np.linalg.norm(warp.field(mid, L, D)) < np.linalg.norm(warp.field(L[:1], L, D)) + 1e-12
    assert warp.fade(warp.FADE[0]) == 1.0 and warp.fade(warp.FADE[1]) == 0.0


def test_along_and_across_split_the_field():
    L = ear_like_landmarks()
    pred = L + np.random.default_rng(2).normal(scale=0.8, size=L.shape)
    full, across, along = warp.split(L, pred)
    T = SCHEMA.tangents(L)
    assert np.allclose(full, across + along)
    assert np.allclose(np.cross(along, T), 0.0, atol=1e-12)             # along: parallel to the tangent
    assert np.allclose((across * T).sum(1), 0.0, atol=1e-12)            # across: perpendicular to it
    P = L[::7] + np.random.default_rng(3).normal(scale=2.0, size=(len(L[::7]), 3))
    assert np.allclose(warp.field(P, L, full), warp.field(P, L, along) + warp.field(P, L, across), atol=1e-12)
    V = np.r_[L, P]
    assert np.allclose(warp.warp(V, L, full) - V, warp.field(V, L, full))


def test_quality_counts_turned_faces():
    V0 = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    V1 = V0.copy()
    V1[2, 1] = -1.0
    assert warp.quality(V0, V0 + 0.1, [[0, 1, 2]])["flipped_faces"] == 0
    assert warp.quality(V0, V1, [[0, 1, 2]])["flipped_faces"] == 1


def test_smooth_random_size_direction_and_seed():
    L = ear_like_landmarks()
    T = SCHEMA.tangents(L)
    a = warp.smooth_random(L, 1.0, "along", seed=0)
    c = warp.smooth_random(L, 1.0, "across", seed=0)
    assert np.sqrt(np.mean((a ** 2).sum(1))) == pytest.approx(1.0)
    assert np.sqrt(np.mean((c ** 2).sum(1))) == pytest.approx(1.0)
    assert np.allclose(np.cross(a, T), 0.0, atol=1e-10)
    assert np.allclose((c * T).sum(1), 0.0, atol=1e-10)
    assert np.allclose(a, warp.smooth_random(L, 1.0, "along", seed=0))
    assert not np.allclose(a, warp.smooth_random(L, 1.0, "along", seed=1))
    c0 = SCHEMA.contours[0]
    seg = a[c0.start:c0.stop]
    step = np.linalg.norm(np.diff(seg, axis=0), axis=1)
    assert np.median(step) < 0.7 * np.median(np.linalg.norm(seg, axis=1))      # smooth along the contour


# SOFA ---------------------------------------------------------------------------------------------------------------

def write_sofa(path, fs=32000.0, receivers=((0, 0.08, 0), (0, -0.08, 0)), cartesian=False):
    az = np.array([0.0, 90.0, 270.0, 350.0])
    el = np.array([0.0, 0.0, 10.0, -20.0])
    ir = np.zeros((4, 2, 16))
    ir[:, 0, 2] = 1.0
    ir[:, 1, 3] = 0.5
    with h5py.File(path, "w") as f:
        f.attrs["SOFAConventions"] = np.bytes_("SimpleFreeFieldHRIR")
        f.attrs["ListenerShortName"] = np.bytes_("pp7")
        f["Data.IR"] = ir
        f["Data.SamplingRate"] = np.array([fs])
        pos = sofa.cartesian(az, el, np.full(4, 1.5)) if cartesian else np.c_[az, el, np.full(4, 1.5)]
        f["SourcePosition"] = pos
        f["SourcePosition"].attrs["Type"] = np.bytes_("cartesian" if cartesian else "spherical")
        f["SourcePosition"].attrs["Units"] = np.bytes_("metre" if cartesian else "degree, degree, metre")
        f["ReceiverPosition"] = np.asarray(receivers, float)[:, :, None]
        f["ReceiverPosition"].attrs["Type"] = np.bytes_("cartesian")
    return az, el, ir


def test_sofa_reader_on_a_synthetic_file(tmp_path):
    p = tmp_path / "pp07_measured.sofa"
    az, el, ir = write_sofa(p)
    h = sofa.load_hrirs("pp07", "measured", root=tmp_path)
    assert h.fs == 32000.0 and h.n_directions == 4 and h.ir.shape == (4, 2, 16)
    assert np.allclose(h.azimuth, az) and np.allclose(h.elevation, el) and np.allclose(h.radius, 1.5)
    assert np.allclose(h.ear("left"), ir[:, 0]) and np.allclose(h.ear("right"), ir[:, 1])
    assert h.receivers[0, 1] > 0
    write_sofa(tmp_path / "c.sofa", cartesian=True)
    hc = sofa.read_sofa(tmp_path / "c.sofa")
    assert np.allclose(hc.azimuth, az % 360) and np.allclose(hc.elevation, el) and np.allclose(hc.radius, 1.5)
    with pytest.raises(ValueError):
        sofa.read_sofa(p, subject="pp08")                     # ListenerShortName of another subject


def test_sofa_reader_refuses_a_right_ear_first(tmp_path):
    write_sofa(tmp_path / "swap.sofa", receivers=((0, -0.08, 0), (0, 0.08, 0)))
    with pytest.raises(ValueError, match="receiver 0"):
        sofa.read_sofa(tmp_path / "swap.sofa")


# spectra ------------------------------------------------------------------------------------------------------------

def test_spectral_distance():
    rng = np.random.default_rng(4)
    a = rng.normal(size=(6, 49))
    assert np.all(spectra.spectral_distance(a, a) == 0.0)
    assert np.allclose(spectra.spectral_distance(a + 7.0, a), 0.0)                 # a level offset is ignored
    assert np.allclose(spectra.spectral_distance(a + 7.0, a, shape=False), 7.0)
    b = a.copy()
    b[:, ::2] += 2.0
    b[:, 1::2] -= 2.0
    assert np.allclose(spectra.spectral_distance(b[:, :48], a[:, :48]), 2.0)


def test_ir_level_and_bem_reference():
    fs, freqs = 44100.0, np.arange(3000.0, 15001.0, 250.0)
    ir = np.zeros(256)
    ir[10] = 0.5
    assert np.allclose(spectra.ir_level(ir, fs, freqs), 20 * np.log10(0.5), atol=1e-9)
    ref = spectra.point_source_pressure(freqs, spectra.SOURCE_VELOCITY * 2e-6, 1.47)
    assert np.allclose(spectra.bem_level(ref * np.exp(1j * freqs), freqs, 2e-6, 1.47), 0.0, atol=1e-9)


def test_notch_detection_finds_a_synthetic_notch():
    f = np.arange(3000.0, 15001.0, 250.0)
    level = -3.0 * np.cos(f / 2500.0)                                   # smooth ripple of 6 dB at most
    level -= 5.0 * np.exp(-0.5 * ((f - 6000.0) / 300.0) ** 2)          # shallow dip: not a notch
    level -= 18.0 * np.exp(-0.5 * ((f - 8130.0) / 400.0) ** 2)         # N1
    level -= 20.0 * np.exp(-0.5 * ((f - 11000.0) / 400.0) ** 2)        # a deeper, higher notch
    n1 = spectra.notch_frequency(f, level)
    assert abs(n1 - 8130.0) < 40.0
    assert np.isnan(spectra.notch_frequency(f, -3.0 * np.cos(f / 2500.0)))
    assert np.isnan(spectra.notch_frequency(f, level, band=(12000.0, 14000.0)))
    shift, n = spectra.notch_shift([8000.0, np.nan, 9000.0], [8400.0, 7000.0, 9000.0])
    assert n == 2 and shift == pytest.approx(0.025)


# evaluation grid ----------------------------------------------------------------------------------------------------

def test_grid_union_keeps_exact_directions():
    m_az, m_el = np.meshgrid(np.arange(0.0, 360.0, 10.0), np.arange(-40.0, 81.0, 10.0))
    m_az, m_el = np.r_[m_az.ravel(), 0.0], np.r_[m_el.ravel(), 90.0]
    s_az = np.array([0.0, 12.345678, 347.9, 359.5, 25.0, 0.0, 180.0, 0.0, 33.0, 123.0])
    s_el = np.array([0.0, 4.75, 10.0, -45.0, 60.0, 90.0, 0.0, 53.56, 0.0, 90.0])
    g = grid.union((m_az, m_el, np.full(len(m_az), 1.47)), (s_az, s_el, np.full(len(s_az), 1.47)))
    n_measured = int(grid.in_sector(m_az, m_el).sum())
    assert n_measured == 7 * 13 + 1
    # in the sector and not already measured: (12.345678, 4.75), (-12.1, 10), (-0.5, -45), (25, 60), (0, 53.56);
    # (0, 0) and both poles coincide with measured directions, (180, 0) and (33, 0) lie outside
    assert len(g) == n_measured + 5
    keys = g.keys()
    assert len(set(keys)) == len(g)
    for i in np.flatnonzero(g.measured >= 0):
        j = g.measured[i]
        assert keys[i] == grid.keys([m_az[j]], [m_el[j]])[0]
    for i in np.flatnonzero(g.simulated >= 0):
        j = g.simulated[i]
        assert keys[i] == grid.keys([s_az[j]], [s_el[j]])[0]
        assert g.elevation[i] == s_el[j]
    both = np.flatnonzero((g.measured >= 0) & (g.simulated >= 0))
    assert sorted(keys[i] for i in both) == [(0.0, 0.0), (0.0, 90.0)]
    assert grid.keys([123.0], [90.0])[0] == (0.0, 90.0)                 # the pole has one key
    i = keys.index((round(-12.1, 6), 10.0))
    assert g.azimuth[i] == pytest.approx(-12.1) and g.simulated[i] == 2
    mp = g.median_plane()
    assert all(keys[k][0] == 0.0 for k in mp) and list(g.elevation[mp]) == sorted(g.elevation[mp])
    assert len(mp) == 13 + 1 + 1                                        # measured -40..80, the pole, 53.56
    P = g.points()
    assert np.allclose(np.linalg.norm(P, axis=1), 1.47)
    assert np.allclose(P[keys.index((0.0, 0.0))], [1.47, 0.0, 0.0])


def test_grid_round_trip(tmp_path):
    g = grid.union((np.array([0.0, 10.0]), np.array([0.0, 0.0]), np.full(2, 1.5)),
                   (np.array([0.0, 20.0]), np.array([0.0, 30.0]), np.full(2, 1.5)))
    g.save(tmp_path / "g.json")
    h = grid.EvalGrid.load(tmp_path / "g.json")
    assert np.array_equal(h.azimuth, g.azimuth) and np.array_equal(h.simulated, g.simulated)
    with pytest.raises(ValueError):
        grid.union((np.array([0.0]), np.array([0.0]), np.array([1.5])),
                   (np.array([0.0]), np.array([0.0]), np.array([1.2])))


# design -------------------------------------------------------------------------------------------------------------

def test_study_ears_one_per_decile():
    rng = np.random.default_rng(5)
    ears = [f"pp{s:02d}_{side}" for s in range(2, 57) for side in ("left", "right")]
    err = rng.gamma(9.0, 0.12, size=len(ears))
    chosen = design.select_study_ears(ears, err)
    assert len(chosen) == 10 and len(set(chosen)) == 10
    e = np.array([err[ears.index(c)] for c in chosen])
    assert np.all(np.diff(e) > 0)
    rank = np.argsort(np.argsort(err))
    bins = [rank[ears.index(c)] * 10 // len(ears) for c in chosen]
    assert bins == list(range(10))                                      # one ear in every decile
    for k, c in enumerate(chosen):
        q = np.quantile(err, (k + 0.5) / 10)
        assert abs(err[ears.index(c)] - q) == pytest.approx(np.min(np.abs(err - q)))
    assert design.select_study_ears(ears[::-1], err[::-1]) == chosen   # independent of the order
    tied = design.select_study_ears(["b", "a", "c"], [1.0, 1.0, 1.0], n=2)
    assert tied == ["a", "b"]


def test_perturbation_design():
    ears = [f"pp{s:02d}_{side}" for s in range(2, 57) for side in ("left", "right")]
    chosen = design.select_perturbation_ears(ears)
    assert len(chosen) == 3 and len({c.split("_")[0] for c in chosen}) == 3
    assert chosen == design.select_perturbation_ears(list(reversed(ears)))
    names = design.perturbation_variants()
    assert len(names) == 18 and len(set(names)) == 18
    assert design.parse_perturbation_variant(design.perturbation_variant("across", 0.5, 2)) == ("across", 0.5, 2)
    assert design.FREQUENCIES_HZ[0] == 3000.0 and design.FREQUENCIES_HZ[-1] == 15000.0
    assert len(design.FREQUENCIES_HZ) == 49
