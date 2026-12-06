import numpy as np
import pytest
import trimesh

from pinna205 import contours, crop, system
from pinna205.fusion import FusionTable
from pinna205.schema import SCHEMA

L = SCHEMA.n_landmarks


def plane_at(y: float) -> trimesh.Trimesh:
    """A square sheet in the plane y = const, inside the crop box of one ear."""
    m = trimesh.creation.box(extents=(80, 1e-3, 90))
    m.apply_translation([-5.0, y, 2.5])
    return m


def truth() -> np.ndarray:
    t = np.linspace(0, 1, L)
    return np.c_[-30 + 50 * t, np.full(L, 80.0), -30 + 60 * np.sin(3 * t)]


class FakeStageA:
    def __init__(self, offset=0.0):
        self.offset = offset

    def predict_crop(self, ear):
        return truth() + [self.offset, 0, 0]

    def fallback(self):
        return truth()


class FakeImage:
    def __init__(self, fail=False, shift=0.4):
        self.fail, self.shift = fail, shift

    def predict(self, ear):
        if self.fail:
            raise RuntimeError("no views")
        return truth() + [0, 0, self.shift]


class FakeSurface:
    def __init__(self, fail=False):
        self.fail, self.priors = fail, []

    def predict(self, mesh, prior, resampler):
        if self.fail:
            raise RuntimeError("no operators")
        self.priors.append(np.asarray(prior).copy())
        return np.asarray(prior) + [0, 0, -0.4]


def assembly_file(tmp_path, tau=2.0, unit="ear"):
    t = FusionTable(np.full(L, 0.5), np.full(L, 0.5))
    path = tmp_path / "assembly.npz"
    np.savez(path, **t.to_arrays(), **contours.Resampler().to_arrays(), repair_tau=tau, repair_unit=unit)
    return system.Assembly(path)


def ear():
    return crop.EarCrop("pp02_left", "left", plane_at(80.0))


def test_fusion_of_both_lines(tmp_path):
    x = system.LandmarkExtractor(stage_a=FakeStageA(), image_line=FakeImage(), surface=FakeSurface(),
                                 assembly=assembly_file(tmp_path))
    X, report = x.predict_ear(ear())
    assert report["used"] == "fusion" and report["repaired"] == 0
    assert np.allclose(X, truth(), atol=1e-6)            # +0.4 and -0.4 in z, weighted equally


def test_repair_and_fallbacks(tmp_path):
    surface = FakeSurface()
    x = system.LandmarkExtractor(stage_a=FakeStageA(offset=10.0), image_line=FakeImage(), surface=surface,
                                 assembly=assembly_file(tmp_path, tau=2.0))
    _, report = x.predict_ear(ear())
    assert report["repaired"] == 1 and np.allclose(surface.priors[-1], truth() + [0, 0, 0.4])
    x = system.LandmarkExtractor(stage_a=FakeStageA(), image_line=FakeImage(fail=True), surface=FakeSurface(),
                                 assembly=assembly_file(tmp_path))
    X, report = x.predict_ear(ear())
    assert report["used"] == "surface line" and report["image"].startswith("failed")
    x = system.LandmarkExtractor(stage_a=FakeStageA(offset=1.0), image_line=FakeImage(fail=True),
                                 surface=FakeSurface(fail=True), assembly=assembly_file(tmp_path))
    X, report = x.predict_ear(ear())
    assert report["used"] == "stage A" and np.allclose(X, truth() + [1.0, 0, 0])


def test_extract_returns_both_sides_in_the_head_frame(tmp_path):
    head = trimesh.util.concatenate([plane_at(80.0), plane_at(-80.0)])
    x = system.LandmarkExtractor(stage_a=FakeStageA(), image_line=FakeImage(), surface=FakeSurface(),
                                 assembly=assembly_file(tmp_path))
    left, right = x.extract(head)
    assert left.shape == right.shape == (L, 3)
    assert (left[:, 1] > 0).all() and (right[:, 1] < 0).all()


def test_assembly_of_another_schema_is_refused(tmp_path):
    t = FusionTable(np.zeros(L), np.zeros(L))
    path = tmp_path / "bad.npz"
    np.savez(path, **{**t.to_arrays(), "schema": "other"}, **contours.Resampler().to_arrays(), repair_tau=1.0,
             repair_unit="ear")
    with pytest.raises(ValueError):
        system.Assembly(path)
