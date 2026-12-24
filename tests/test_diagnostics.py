from dataclasses import replace

import numpy as np
import pytest

from fluvialseis import (
    EseisSpectrogram,
    ModelCatalogue,
    boundary_diagnostics,
    candidate_grid,
    fit_eseis,
    rmse_surface,
)


def example(depths=(1.2, 0.2), fluxes=(0.003, 0, 0.001)):
    rows = candidate_grid(h_w=depths, q_s=fluxes)
    n = len(rows)
    f = np.array([5.0, 10.0])
    db = np.arange(n * 2, dtype=float).reshape(n, 2) - 110
    power = 10 ** (db / 10)
    cat = ModelCatalogue(f, rows, power, np.zeros_like(power), power, db)
    obs = EseisSpectrogram(
        f.copy(), np.arange(n) * 10 + 5, np.arange(n) + 4.5, db.copy(), np.ones(n, bool)
    )
    return obs, cat


def test_order_scores_and_directional_limits():
    obs, cat = example()
    for obj in (obs, cat):
        for value in vars(obj).values():
            if isinstance(value, np.ndarray):
                value.flags.writeable = False
    fit = fit_eseis(obs, cat)
    flags = boundary_diagnostics(fit, cat)
    np.testing.assert_array_equal(flags.depth_upper, [1, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(flags.depth_lower, [0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(flags.flux_upper, [1, 0, 0, 1, 0, 0])
    np.testing.assert_array_equal(flags.flux_lower, [0, 1, 0, 0, 1, 0])
    np.testing.assert_array_equal(flags.zero_flux, flags.flux_lower)
    assert flags.valid.all() and not flags.tied.any()
    for i, row in enumerate(cat.candidates):
        s = rmse_surface(obs, cat, window=np.int64(i))
        assert s.valid and s.selected_candidate == row
        assert s.start_sample == 5 + 10 * i and s.time_seconds == i + 4.5
        np.testing.assert_array_equal(s.depth_m, [1.2, 0.2])
        np.testing.assert_array_equal(s.flux_m2_s, [0.003, 0, 0.001])
        np.testing.assert_array_equal(s.candidate_ids.ravel(), cat.candidate_ids)
        np.testing.assert_array_equal(s.rmse_db.ravel(), 2 * abs(np.arange(6) - i))
        assert s.rmse_db.min() == fit.fit.rmse_db[i]
        assert s.margin_db == fit.fit.margin_db[i]


def test_permutation_ties_use_catalogue_order_before_reshaping():
    obs, cat = example()
    order = [0, 4, 1, 2, 3, 5]
    db = cat.combined_db[order]
    db[1:3] = obs.power_db[1]
    cat = replace(cat, candidates=tuple(cat.candidates[i] for i in order), combined_db=db)
    surface = rmse_surface(obs, cat, window=1)
    assert surface.candidate_ids[0, 1] == "grid-2"
    assert surface.candidate_ids[1, 1] == "grid-5"
    assert surface.rmse_db[0, 1] == surface.rmse_db[1, 1] == 0
    assert surface.selected_candidate.candidate_id == "grid-5"
    diag = boundary_diagnostics(fit_eseis(obs, cat))
    assert diag.tied[1] and diag.depth_lower[1] and diag.zero_flux[1]
    db[:] = 0
    assert boundary_diagnostics(fit_eseis(obs, cat)).tied.all()
    assert rmse_surface(obs, cat, window=0).selected_candidate == cat.candidates[0]


@pytest.mark.parametrize(
    "depths,fluxes", [([0.5], [0]), ([0.5], [0.001, 0.002]), ([0.2, 0.5], [0])]
)
def test_fixed_parameters_and_positive_lower_bound(depths, fluxes):
    obs, cat = example(depths, fluxes)
    s = rmse_surface(obs, cat, window=0)
    d = boundary_diagnostics(fit_eseis(obs, cat))
    assert s.rmse_db.shape == (len(depths), len(fluxes))
    assert d.depth_fixed == (len(depths) == 1)
    assert d.flux_fixed == (len(fluxes) == 1)
    assert d.depth_lower[0] == (not d.depth_fixed)
    assert d.flux_lower[0] == (not d.flux_fixed)
    assert d.zero_flux[0] == (fluxes[0] == 0)
    assert np.isinf(s.margin_db) == (len(cat.candidates) == 1)


def test_masked_nonfinite_and_all_invalid():
    obs, cat = example()
    obs.valid[0] = False
    obs.power_db[1, 0] = np.nan
    obs.power_db[2, 1] = np.inf
    for i in range(3):
        s = rmse_surface(obs, cat, window=i)
        assert not s.valid and s.selected_candidate is None
        assert np.isnan(s.rmse_db).all() and np.isnan(s.margin_db)
        assert s.time_seconds == i + 4.5
    np.testing.assert_array_equal(
        boundary_diagnostics(fit_eseis(obs, cat)).valid, [0, 0, 0, 1, 1, 1]
    )
    obs.valid[:] = False
    assert all(not np.any(a) for a in vars(boundary_diagnostics(fit_eseis(obs, cat))).values())


@pytest.mark.parametrize("duplicate", [True, False])
def test_irregular_catalogue_remains_fittable(duplicate):
    obs, cat = example()
    last = replace(cat.candidates[-1], h_w=1.2 if duplicate else 0.7)
    cat = replace(cat, candidates=(*cat.candidates[:-1], last))
    fit = fit_eseis(obs, cat)
    for fn in (lambda: boundary_diagnostics(fit), lambda: rmse_surface(obs, cat, window=0)):
        with pytest.raises(ValueError, match="duplicate" if duplicate else "rectangular"):
            fn()


def test_wrong_grid_rejected_even_if_selected_record_is_shared():
    obs, cat = example()
    obs.power_db[:] = obs.power_db[0]
    fit = fit_eseis(obs, cat)
    _, other = example(depths=(1.2, 0.1))
    with pytest.raises(ValueError, match="fitted"):
        boundary_diagnostics(fit, other)
    shifted = replace(cat, frequency_hz=cat.frequency_hz + 1)
    with pytest.raises(ValueError, match="fitted"):
        boundary_diagnostics(fit, shifted)
    with pytest.raises(ValueError, match="frequency"):
        rmse_surface(obs, shifted, window=0)
    for index in (-1, 6):
        with pytest.raises(IndexError):
            rmse_surface(obs, cat, window=index)
    for index in (True, np.bool_(False), 1.5):
        with pytest.raises(TypeError):
            rmse_surface(obs, cat, window=index)
