"""Level spectra of HRTFs, the spectral distance between two sets of HRTFs, and the first pinna notch.

Spectra are arrays (..., frequencies) in dB, frequency on the last axis. The distance between two sets on the
same directions is, per direction, the standard deviation over frequency of their level difference: a level
offset common to all frequencies is ignored, since the absolute level of a boundary-element result depends on
its reference while that of a measurement depends on its calibration. N1 is the first notch of the median
plane: the local minimum of lowest frequency in 4.5-14 kHz whose prominence (scipy.signal.find_peaks on the
negated level inside that band) is at least 10 dB, refined by a parabola through it and its two neighbours.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

N_FFT = 4096
NOTCH_BAND = (4500.0, 14000.0)
NOTCH_PROMINENCE = 10.0
RHO = 1.1839            # density of air, kg/m^3 (Mesh2HRTF default)
SPEED_OF_SOUND = 346.18     # m/s (Mesh2HRTF default)
SOURCE_VELOCITY = 0.1       # m/s, normal velocity of the canal element in Mesh2HRTF projects


def ir_level(ir, fs: float, freqs, n_fft: int = N_FFT) -> np.ndarray:
    """Level in dB of impulse responses (..., samples) at `freqs` (Hz): magnitude of the zero-padded FFT,
    interpolated linearly between its bins."""
    ir = np.asarray(ir, float)
    n_fft = max(n_fft, ir.shape[-1])
    F = np.fft.rfftfreq(n_fft, 1.0 / fs)
    db = 20.0 * np.log10(np.abs(np.fft.rfft(ir, n_fft, axis=-1)) + 1e-12)
    freqs = np.asarray(freqs, float)
    if freqs.min() < 0 or freqs.max() > F[-1]:
        raise ValueError(f"frequencies must lie in [0, {F[-1]}] Hz")
    j = np.clip(np.searchsorted(F, freqs, side="right") - 1, 0, len(F) - 2)
    w = (freqs - F[j]) / (F[j + 1] - F[j])
    return db[..., j] * (1.0 - w) + db[..., j + 1] * w


def point_source_pressure(freqs, volume_velocity: float, radius: float, rho: float = RHO) -> np.ndarray:
    """|p| at `radius` (m) of a point source of volume velocity `volume_velocity` (m^3/s) in free field: the
    reference of Mesh2HRTF for a vibrating element as the source."""
    return rho * 2.0 * np.pi * np.asarray(freqs, float) * volume_velocity / (4.0 * np.pi * radius)


def bem_level(pressure, freqs, source_area_m2: float, radius: float, rho: float = RHO,
              velocity: float = SOURCE_VELOCITY) -> np.ndarray:
    """HRTF level in dB of boundary-element pressures (..., frequencies) produced by the canal element of area
    `source_area_m2` vibrating with `velocity`, relative to the free-field point source of the same volume
    velocity at the centre of the head."""
    ref = point_source_pressure(freqs, velocity * source_area_m2, radius, rho)
    return 20.0 * np.log10(np.abs(np.asarray(pressure)) / ref + 1e-12)


def spectral_distance(a, b, shape: bool = True) -> np.ndarray:
    """Distance in dB between two sets of spectra (..., frequencies), one value per spectrum.

    shape=True: standard deviation over frequency of the level difference (offset ignored);
    shape=False: root-mean-square level difference.
    """
    d = np.asarray(a, float) - np.asarray(b, float)
    if shape:
        d = d - d.mean(axis=-1, keepdims=True)
    return np.sqrt(np.mean(d ** 2, axis=-1))


def notch_frequency(freqs, level, band=NOTCH_BAND, prominence: float = NOTCH_PROMINENCE) -> float:
    """N1 of one spectrum (Hz), NaN when the band holds no minimum of the required prominence."""
    f, y = np.asarray(freqs, float), np.asarray(level, float)
    inside = np.flatnonzero((f >= band[0]) & (f <= band[1]))
    if len(inside) < 3:
        return float("nan")
    peaks, _ = find_peaks(-y[inside], prominence=prominence)
    if not len(peaks):
        return float("nan")
    k = inside[0] + peaks[0]
    y0, y1, y2 = y[k - 1], y[k], y[k + 1]
    den = y0 - 2.0 * y1 + y2
    step = 0.5 * (f[k + 1] - f[k - 1])
    return float(f[k] + (0.5 * (y0 - y2) / den if den else 0.0) * step)


def notches(freqs, levels, **kw) -> np.ndarray:
    """N1 of every spectrum of (directions, frequencies)."""
    return np.array([notch_frequency(freqs, y, **kw) for y in np.atleast_2d(levels)])


def notch_shift(ref, test) -> tuple[float, int]:
    """Median over directions of |test - ref| / ref of two arrays of N1 frequencies, over the directions with a
    notch in both, and the number of such directions (NaN, 0 when there is none)."""
    ref, test = np.asarray(ref, float), np.asarray(test, float)
    ok = np.isfinite(ref) & np.isfinite(test)
    if not ok.any():
        return float("nan"), 0
    return float(np.median(np.abs(test[ok] - ref[ok]) / ref[ok])), int(ok.sum())
