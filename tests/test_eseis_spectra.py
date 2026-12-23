import numpy as np
import pytest
from scipy.signal import detrend, periodogram

from fluvialseis.eseis_spectra import (
    EseisSpectrogram,
    band_mean_db,
    clip_eseis_spectrogram,
    eseis_spectrogram,
    eseis_spectrum,
)


def test_eseis_spectrum_pads_odd_record_and_retains_positive_fft_bins():
    # A centered impulse has no slope. Removing its mean and halving the two
    # end samples gives the analytic vector for a 13-sample, 10% cosine taper.
    samples = np.zeros(13)
    samples[6] = 1.0
    tapered = np.array([-0.5, -1, -1, -1, -1, -1, 12, -1, -1, -1, -1, -1, -0.5]) / 13
    positive_bins = np.arange(1, 8)
    phases = -2j * np.pi * np.outer(positive_bins, np.arange(13)) / 15
    expected_power = abs(np.exp(phases) @ tapered) ** 2 / (13 * 0.875)

    result = eseis_spectrum(samples + 2 + 0.25 * np.arange(13), sample_rate_hz=30)

    np.testing.assert_array_equal(result.fft_frequency_hz, [2, 4, 6, 8, 10, 12, 14])
    np.testing.assert_array_equal(result.frequency_hz, [0, 2.5, 5, 7.5, 10, 12.5, 15])
    np.testing.assert_allclose(result.power, expected_power, rtol=1e-13)


@pytest.mark.parametrize(
    ("width", "slices"),
    [
        (2, [(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]),
        (4, [(0, 3), (0, 4), (1, 5), (2, 6), (3, 6), (4, 6)]),
    ],
)
def test_eseis_spectrum_even_smoothing_aligns_and_shrinks_at_edges(width, slices):
    samples = [0, 1, 3, 2, 1, -2, 1, 3, 1, 0, -3]
    raw = eseis_spectrum(samples, sample_rate_hz=24)
    smoothed = eseis_spectrum(samples, sample_rate_hz=24, smoothing_bins=width)

    np.testing.assert_array_equal(smoothed.frequency_hz, raw.frequency_hz)
    np.testing.assert_allclose(smoothed.power, [raw.power[a:b].mean() for a, b in slices])


def test_eseis_spectrum_smoothing_preserves_weak_bins_after_a_strong_peak():
    samples = 1e-6 * np.sin(2 * np.pi * 8 * np.arange(8192) / 256)
    raw = eseis_spectrum(samples, sample_rate_hz=256)

    smoothed = eseis_spectrum(samples, sample_rate_hz=256, smoothing_bins=4)

    expected = np.array([raw.power[max(0, i - 1) : i + 3].mean() for i in range(raw.power.size)])
    assert np.all(smoothed.power > 0)
    np.testing.assert_allclose(smoothed.power, expected, rtol=1e-15, atol=0)


def test_legacy_normalization_and_velocity_unit_conversion_are_separate():
    # Match detrending, taper and FFT exactly to isolate the normalization.
    rate = 350
    velocity = 1e-6 * np.random.default_rng(2416).normal(size=3600)
    edge = np.sin(np.pi * (np.arange(360) + 0.5) / 720) ** 2
    taper = np.r_[edge, np.ones(2880), edge[::-1]]
    freq, density = periodogram(velocity, fs=rate, window=taper, detrend="linear")
    legacy = eseis_spectrum(velocity, sample_rate_hz=rate)
    # The R convention omits DC. One-sided densities double only interior bins.
    np.testing.assert_allclose(legacy.fft_frequency_hz, freq[1:])
    np.testing.assert_allclose(legacy.power[:-1], density[1:-1] * rate / 2, rtol=1e-10)
    np.testing.assert_allclose(legacy.power[-1], density[-1] * rate, rtol=1e-10)

    twice_scaled = eseis_spectrum(velocity * 1e-6, sample_rate_hz=rate)
    np.testing.assert_allclose(
        10 * np.log10(twice_scaled.power / legacy.power), -120, atol=1e-9, rtol=0
    )


def test_eseis_spectrum_smooths_real_500_bin_width_before_logging():
    rng = np.random.default_rng(2416)
    t = np.arange(3600) / 350
    samples = 1e-6 * (rng.normal(size=t.size) + 4 * np.sin(2 * np.pi * 32 * t))
    raw = eseis_spectrum(samples, sample_rate_hz=350)
    smooth = eseis_spectrum(samples, sample_rate_hz=350, smoothing_bins=500)

    assert raw.power.size == 1800
    expected = [raw.power[max(0, i - 249) : i + 251].mean() for i in range(raw.power.size)]
    np.testing.assert_array_equal(smooth.frequency_hz, raw.frequency_hz)
    np.testing.assert_allclose(smooth.power, expected, rtol=3e-15, atol=0)


def test_eseis_spectrum_resamples_smoothed_linear_power():
    samples = [0, 1, 3, 2, 1, -2, 1, 3, 1, 0, -3]
    smoothed = eseis_spectrum(samples, sample_rate_hz=20, smoothing_bins=4)
    interpolated = eseis_spectrum(samples, sample_rate_hz=20, smoothing_bins=4, resolution=11)

    assert interpolated.fft_frequency_hz is None
    np.testing.assert_array_equal(interpolated.frequency_hz, np.arange(11))
    np.testing.assert_allclose(interpolated.power[::2], smoothed.power)


def test_eseis_spectrum_log_grid_starts_at_first_positive_displayed_frequency():
    samples = [0, 1, 3, 2, 1, -2, 1, 3, 1, 0, -3]

    result = eseis_spectrum(samples, sample_rate_hz=20, resolution=3, log_frequency=True)

    np.testing.assert_allclose(result.frequency_hz, [2, np.sqrt(20), 10])


def test_eseis_spectrogram_omits_exact_terminal_window_and_labels_earlier_starts():
    samples = np.random.default_rng(0).uniform(-1, 1, size=26)
    expected = eseis_spectrum(samples[:13], sample_rate_hz=32)

    result = eseis_spectrogram(
        samples, sample_rate_hz=32, window_seconds=13 / 32, overlap=0, start_time_seconds=100
    )

    np.testing.assert_array_equal(result.start_samples, [0])
    np.testing.assert_array_equal(result.time_seconds, [100])
    np.testing.assert_array_equal(result.frequency_hz, expected.frequency_hz)
    np.testing.assert_array_equal(result.fft_frequency_hz, expected.fft_frequency_hz)
    np.testing.assert_array_equal(result.valid, [True])
    np.testing.assert_allclose(result.power_db, [10 * np.log10(expected.power)])


def test_eseis_spectrogram_preserves_half_open_gap_mask_through_clip():
    samples = np.random.default_rng(0).uniform(-1, 1, size=25)
    samples[8] = np.nan
    result = eseis_spectrogram(
        samples, sample_rate_hz=8, window_seconds=1, overlap=0.5, start_time_seconds=100
    )
    clipped = clip_eseis_spectrogram(result, frequency_range_hz=(1, 3), resolution=5)

    np.testing.assert_array_equal(result.start_samples, [0, 4, 8, 12, 16])
    np.testing.assert_array_equal(result.time_seconds, [100, 100.5, 101, 101.5, 102])
    np.testing.assert_array_equal(result.valid, [True, False, False, True, True])
    np.testing.assert_array_equal(clipped.valid, result.valid)
    assert np.isnan(result.power_db[~result.valid]).all()
    assert np.isnan(clipped.power_db[~clipped.valid]).all()
    assert np.isfinite(clipped.power_db[clipped.valid]).all()


def test_eseis_welch_uses_four_strict_subwindows_and_averages_in_linear_power():
    fs = 20
    t = np.arange(450 * fs) / fs
    samples = (1 + t / 20) * np.random.default_rng(2416).normal(size=t.size)
    result = eseis_spectrogram(
        samples,
        sample_rate_hz=fs,
        window_seconds=180,
        subwindow_seconds=60,
        start_time_seconds=300,
    )

    np.testing.assert_array_equal(result.start_samples, [0, 1800, 3600])
    np.testing.assert_array_equal(result.time_seconds, [300, 390, 480])
    np.testing.assert_array_equal(result.frequency_hz, np.linspace(0, 10, 600))
    np.testing.assert_allclose(result.fft_frequency_hz, np.arange(1, 601) / 60, rtol=3e-16)
    np.testing.assert_array_equal(result.valid, [True, True, True])
    edge = np.sin(np.pi * (np.arange(120) + 0.5) / 240) ** 2
    weights = np.r_[edge, np.ones(960), edge[::-1]]
    expected = []
    for outer in (0, 1800, 3600):
        powers = []
        for inner in (0, 600, 1200, 1800):
            segment = samples[outer + inner : outer + inner + 1200]
            transformed = np.fft.rfft(weights * detrend(segment))[1:]
            powers.append(np.abs(transformed) ** 2 / (1200 * 0.875))
        expected.append(10 * np.log10(np.mean(powers, axis=0)))
    np.testing.assert_allclose(result.power_db, expected, atol=1e-11, rtol=0)


def test_eseis_welch_gap_invalidates_outer_row_even_outside_subwindows():
    samples = np.random.default_rng(0).uniform(-1, 1, size=25)
    samples[11] = np.inf
    result = eseis_spectrogram(
        samples,
        sample_rate_hz=4,
        window_seconds=3,
        overlap=0,
        subwindow_seconds=1,
        subwindow_overlap=0,
    )

    np.testing.assert_array_equal(result.start_samples, [0, 12])
    np.testing.assert_array_equal(result.valid, [False, True])
    assert np.isnan(result.power_db[0]).all()
    assert np.isfinite(result.power_db[1]).all()


@pytest.mark.parametrize(
    ("subwindow_seconds", "subwindow_overlap"),
    [(0, 0.5), (-1, 0.5), (1, 0.5), (np.inf, 0.5), (0.5, -0.1), (0.5, 1), (0.5, 0.99)],
)
def test_eseis_welch_rejects_invalid_subwindows(subwindow_seconds, subwindow_overlap):
    with pytest.raises(ValueError, match="subwindow"):
        eseis_spectrogram(
            np.ones(25),
            sample_rate_hz=8,
            window_seconds=1,
            subwindow_seconds=subwindow_seconds,
            subwindow_overlap=subwindow_overlap,
        )


def test_band_mean_db_uses_inclusive_existing_bins_and_preserves_invalid_rows():
    result = EseisSpectrogram(
        frequency_hz=np.arange(4.0),
        start_samples=np.array([0, 4, 8, 12]),
        time_seconds=np.array([0.0, 1.0, 2.0, 3.0]),
        power_db=np.array(
            [
                [1, -100, -80, 1],
                [1, -95, -60, 1],
                [np.nan, -120, -100, np.nan],
                [1, -np.inf, -60, 1],
            ]
        ),
        valid=np.array([True, False, True, True]),
    )

    np.testing.assert_array_equal(
        band_mean_db(result, frequency_range_hz=(1, 2)), [-90, np.nan, -110, -np.inf]
    )
    np.testing.assert_array_equal(
        band_mean_db(result, frequency_range_hz=(0.5, 1.5)), [-100, np.nan, -120, -np.inf]
    )


@pytest.mark.parametrize(
    "bounds",
    [(1.5, 1.9), (4.1, 5), (2, 1), (1, 1), (1,), (1, np.inf), (-1, 2), (True, 3), None],
)
def test_band_mean_db_rejects_invalid_or_empty_bands(bounds):
    result = eseis_spectrogram(np.zeros(17), sample_rate_hz=8, window_seconds=1)

    with pytest.raises(ValueError, match="frequency"):
        band_mean_db(result, frequency_range_hz=bounds)


def test_eseis_clip_uses_fmm_boundary_cubics_in_db_including_right_extrapolation():
    frequencies = np.arange(5, dtype=float)
    spectrogram = EseisSpectrogram(
        frequency_hz=frequencies,
        start_samples=np.array([0]),
        time_seconds=np.array([100.0]),
        power_db=frequencies[None, :] ** 4,
        valid=np.array([True]),
        fft_frequency_hz=None,
    )

    clipped = clip_eseis_spectrogram(spectrogram, frequency_range_hz=(0.5, 4.5), resolution=5)

    # For knots y = x**4 at x = 0, ..., 4, the end cubics have third
    # derivatives 36 and 60. Solving the five continuity equations yields
    # these midpoint and extrapolation values.
    np.testing.assert_array_equal(clipped.frequency_hz, [0.5, 1.5, 2.5, 3.5, 4.5])
    np.testing.assert_allclose(clipped.power_db, [[5 / 6, 29 / 6, 233 / 6, 905 / 6, 404]])
    np.testing.assert_array_equal(clipped.time_seconds, spectrogram.time_seconds)
    np.testing.assert_array_equal(clipped.start_samples, spectrogram.start_samples)
    assert clipped.fft_frequency_hz is None


def test_eseis_zero_window_preserves_db_zero_before_clip_mask():
    result = eseis_spectrogram(np.zeros(17), sample_rate_hz=8, window_seconds=1, overlap=0)

    assert np.isneginf(result.power_db).all()
    np.testing.assert_array_equal(result.valid, [True, True])

    clipped = clip_eseis_spectrogram(result, frequency_range_hz=(1, 3), resolution=5)
    np.testing.assert_array_equal(clipped.valid, [False, False])
    assert np.isnan(clipped.power_db).all()


@pytest.mark.parametrize(
    ("starts", "times"),
    [([[0, 4]], [100.0, 100.5]), ([0, 4], [100.0]), ([0, 4], [[100.0, 100.5]])],
)
def test_eseis_clip_rejects_axes_that_do_not_match_window_rows(starts, times):
    spectrogram = EseisSpectrogram(
        frequency_hz=np.array([0.0, 1.0]),
        start_samples=np.array(starts),
        time_seconds=np.array(times),
        power_db=np.array([[-100.0, -110.0], [-102.0, -120.0]]),
        valid=np.array([True, True]),
    )

    with pytest.raises(ValueError, match="time and frequency axes"):
        clip_eseis_spectrogram(spectrogram)
    with pytest.raises(ValueError, match="time and frequency axes"):
        band_mean_db(spectrogram, frequency_range_hz=(0, 1))


@pytest.mark.parametrize("options", [{"window_seconds": 2}, {"overlap": 0.98}])
def test_eseis_rejects_empty_window_grid_or_rounded_zero_step(options):
    settings = {"sample_rate_hz": 8, "window_seconds": 1, **options}
    with pytest.raises(ValueError):
        eseis_spectrogram(np.ones(16), **settings)
