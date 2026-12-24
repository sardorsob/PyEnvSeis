from dataclasses import replace

import numpy as np
import pytest

from fluvialseis import (
    EseisFitResult,
    EseisSpectrogram,
    ModelCandidate,
    Spectrogram,
    build_catalogue,
    clip_eseis_spectrogram,
    eseis_spectrogram,
    fit_eseis,
    fit_eseis_catalogue,
)


@pytest.fixture
def example():
    # Same deterministic waveform and ordered model rows as the guide.
    t = np.arange(1024) / 256
    samples = 1e-6 * (
        np.sin(2 * np.pi * 32 * t)
        + 0.7 * np.cos(2 * np.pi * (12 * t + 2 * t**2))
        + 0.35 * np.sin(2 * np.pi * 87.3 * t)
        + 0.2 * np.cos(2 * np.pi * (65 * t - 5 * t**2))
    )
    raw = eseis_spectrogram(samples, sample_rate_hz=256, window_seconds=1, overlap=0)
    observed = clip_eseis_spectrogram(raw, frequency_range_hz=(5, 120), resolution=100)
    catalogue = build_catalogue(
        observed.frequency_hz.copy(),
        candidates=[
            ModelCandidate("A", 0.2, 0),
            ModelCandidate("B", 0.2, 2.5 / 2650),
            ModelCandidate("C", 1.2, 0),
            ModelCandidate("D", 1.2, 2.5 / 2650),
            ModelCandidate("E", 1.2, 5 / 2650),
        ],
        d_s=0.07,
        s_s=0.5,
        r_s=2650,
        w_w=11,
        a_w=0.1,
        r_0=14,
        f_0=1,
        q_0=20,
        v_0=1200,
        p_0=0.48,
        n_0_a=0.8,
        n_0_b=1.0,
        e_0=0.17,
    )
    return observed, catalogue


def test_guide_matches_array_api_and_r_scores(example):
    observed, catalogue = example
    for obj in example:
        for array in vars(obj).values():
            if isinstance(array, np.ndarray):
                array.flags.writeable = False
    result = fit_eseis(observed, catalogue)
    assert isinstance(result, EseisFitResult)
    expected = fit_eseis_catalogue(
        observed.power_db,
        candidate_ids=catalogue.candidate_ids,
        candidate_power_db=catalogue.combined_db,
    )
    assert result.fit.candidate_ids == expected.candidate_ids == ("A",) * 3
    assert result.selected_candidates == (catalogue.candidates[0],) * 3
    assert result.selected_candidates[0].q_s == 0
    np.testing.assert_array_equal(result.frequency_hz, observed.frequency_hz)
    for key in ("rmse_db", "margin_db", "residual_db"):
        np.testing.assert_array_equal(getattr(result.fit, key), getattr(expected, key))
    # eseis 0.8.1 coupled reference, including forward-model integration tolerance.
    np.testing.assert_allclose(
        result.fit.rmse_db, [17.7969296227, 19.8365881835, 21.5210083105], atol=0.0010001, rtol=0
    )


@pytest.mark.parametrize("all_invalid", [True, False])
def test_window_alignment_and_missing_diagnostics(example, all_invalid):
    _, catalogue = example
    power = catalogue.combined_db[[1, 2, 3, 4]]
    power[2, 0] = np.nan
    observed = EseisSpectrogram(
        catalogue.frequency_hz,
        np.arange(4) * 256 + 32,
        np.arange(4) + 7.125,
        power,
        np.array([True, False, True, True]) & (not all_invalid),
    )
    result = fit_eseis(observed, catalogue)
    np.testing.assert_array_equal(result.start_samples, observed.start_samples)
    np.testing.assert_array_equal(result.time_seconds, observed.time_seconds)
    assert np.isfinite(power[1]).all()
    expected = (None,) * 4 if all_invalid else ("B", None, None, "E")
    assert result.fit.candidate_ids == expected
    assert tuple(c.candidate_id if c else None for c in result.selected_candidates) == expected
    missing = np.array([item is None for item in expected])
    for scores in (result.fit.rmse_db, result.fit.margin_db, result.fit.residual_db):
        assert np.isnan(scores[missing]).all()
        assert np.isfinite(scores[~missing]).all()


@pytest.mark.parametrize("rows", [(2,), (1, 2), (2, 1)])
def test_tie_order_near_tie_and_single_candidate(example, rows):
    obs, cat = example
    db = np.zeros((len(rows), cat.frequency_hz.size))
    obs = replace(obs, power_db=np.zeros_like(obs.power_db))
    cat = replace(cat, candidates=tuple(cat.candidates[i] for i in rows), combined_db=db)
    result = fit_eseis(obs, cat)
    assert result.selected_candidates == (cat.candidates[0],) * 3
    assert np.all(result.fit.margin_db == (0 if len(rows) == 2 else np.inf))
    if len(rows) == 2:
        db[0] = 1e-12
        result = fit_eseis(obs, cat)
        assert result.selected_candidates == (cat.candidates[1],) * 3
        assert np.all(result.fit.margin_db > 0)


@pytest.mark.parametrize("defect", ["shift", "bin", "reversed", "nan", "duplicate", "matrix"])
def test_frequency_labels_checked_before_scoring(example, defect):
    obs, cat = example
    grid = cat.frequency_hz.copy()
    if defect == "shift":
        grid += 1
    elif defect == "bin":
        grid[1] = np.nextafter(grid[1], np.inf)
    elif defect == "reversed":
        grid = grid[::-1]
    elif defect == "nan":
        grid[1] = np.nan
    elif defect == "duplicate":
        grid[1] = grid[0]
    else:
        grid = grid[:, None]
    with pytest.raises(ValueError, match="frequency"):
        fit_eseis(obs, replace(cat, frequency_hz=grid))


def test_reject_wrong_types_and_bad_catalogue(example):
    obs, cat = example
    with pytest.raises(ValueError, match="boolean"):
        fit_eseis(replace(obs, valid=obs.valid.astype(int)), cat)
    native = Spectrogram(obs.frequency_hz, obs.start_samples, obs.power_db, obs.valid)
    with pytest.raises(TypeError, match="EseisSpectrogram"):
        fit_eseis(native, cat)
    with pytest.raises(TypeError, match="ModelCatalogue"):
        fit_eseis(obs, cat.combined_db)
    for key in ("", "B"):
        rows = (replace(cat.candidates[0], candidate_id=key), *cat.candidates[1:])
        with pytest.raises(ValueError, match="candidate_ids"):
            fit_eseis(obs, replace(cat, candidates=rows))
    with pytest.raises(ValueError, match="shape"):
        fit_eseis(obs, replace(cat, candidates=cat.candidates[:-1]))
    with pytest.raises(ValueError, match="finite"):
        fit_eseis(obs, replace(cat, combined_db=np.full_like(cat.combined_db, np.inf)))


@pytest.mark.parametrize("field", ["power_db", "valid", "time_seconds", "start_samples"])
def test_malformed_windows(example, field):
    obs, cat = example
    with pytest.raises(ValueError, match="axes"):
        fit_eseis(replace(obs, **{field: getattr(obs, field)[:-1]}), cat)
