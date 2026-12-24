import numpy as np
import pytest

from fluvialseis import models
from fluvialseis.models import (
    ModelCandidate,
    build_catalogue,
    model_bedload,
    model_turbulence,
    sample_candidates,
)

FREQUENCY = np.array([5.0, 12.0, 40.0, 117.0])
REACH = {
    "d_s": 0.07,
    "s_s": 0.5,
    "r_s": 2650.0,
    "w_w": 11.0,
    "a_w": 0.1,
    "r_0": 14.0,
    "f_0": 1.0,
    "q_0": 20.0,
    "v_0": 1200.0,
    "p_0": 0.48,
}


def test_sample_candidates_draws_ordered_reproducible_uniform_values():
    options = {"h_w": (0.2, 2.0), "q_s": (0, 0.005), "seed": 2416}
    n = 1000
    candidates = sample_candidates(n, **options)
    assert candidates == sample_candidates(n, **options)
    assert candidates != sample_candidates(n, **{**options, "seed": 2417})
    assert tuple(row.candidate_id for row in candidates) == tuple(
        f"candidate-{i}" for i in range(1, n + 1)
    )

    unit_depth, unit_flux = np.random.default_rng(2416).random((2, n))
    depths = np.array([row.h_w for row in candidates])
    fluxes = np.array([row.q_s for row in candidates])
    np.testing.assert_allclose(depths, 0.2 + 1.8 * unit_depth, rtol=3e-16, atol=0)
    np.testing.assert_allclose(fluxes, 0.005 * unit_flux, rtol=3e-16, atol=0)
    assert np.all((0.2 <= depths) & (depths <= 2.0))
    assert np.all((0 <= fluxes) & (fluxes <= 0.005))


def test_sample_candidates_accepts_fixed_depth_and_zero_flux():
    result = sample_candidates(np.int64(2), h_w=(0.5, 0.5), q_s=(0, 0), seed=np.int64(0))

    assert result == (ModelCandidate("candidate-1", 0.5, 0), ModelCandidate("candidate-2", 0.5, 0))


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("n", 0),
        ("n", True),
        ("n", 1.5),
        ("seed", -1),
        ("seed", False),
        ("seed", None),
        ("h_w", (0, 1)),
        ("h_w", (1, 0.5)),
        ("h_w", (True, 1)),
        ("h_w", (1,)),
        ("q_s", (-1, 0)),
        ("q_s", (0, np.inf)),
        ("q_s", (0, np.nan)),
        ("q_s", None),
    ],
)
def test_sample_candidates_rejects_invalid_inputs(parameter, value):
    options = {"n": 3, "h_w": (0.2, 2), "q_s": (0, 0.005), "seed": 2416}
    options[parameter] = value

    with pytest.raises(ValueError, match=parameter):
        sample_candidates(**options)


def test_direct_model_options_against_eseis_081():
    # Rows 1, 44, and 100 of seq(5, 120, length.out=100), evaluated in
    # R 4.5.2 by the CRAN 0.8.1 model_turbulence and model_bedload functions.
    # These settings exercise direct calls with a nonzero turbulence Q
    # exponent and the unadjusted bedload grain-bin weighting.
    frequency = [5.0, 54.94949494949495, 120.0]
    turbulence = model_turbulence(frequency, **REACH, h_w=0.5, n_0=(0.8, 1.0), e_0=0.17)
    bedload = model_bedload(
        frequency, **REACH, h_w=0.5, n_0=1.0, e_0=0.17, q_s=2.5 / 2650, adjust=False
    )

    np.testing.assert_allclose(
        turbulence,
        [7.463387111601984e-14, 2.412411958260617e-12, 8.268927904877184e-13],
        rtol=1e-7,
        atol=0,
    )
    np.testing.assert_allclose(
        bedload,
        [4.749297091945815e-16, 2.340551840385854e-11, 1.742817566215496e-10],
        rtol=1e-12,
        atol=0,
    )


def test_turbulence_quadrature_converges_when_doubling_nodes(monkeypatch):
    frequency = np.linspace(5, 120, 100)
    power = model_turbulence(frequency, **REACH, h_w=0.2, n_0=(0.8, 1.0))

    nodes, weights = np.polynomial.legendre.leggauss(128)
    monkeypatch.setattr(models, "_LOG_GRAIN_NODES", nodes)
    monkeypatch.setattr(models, "_LOG_GRAIN_WEIGHTS", weights)
    refined = model_turbulence(frequency, **REACH, h_w=0.2, n_0=(0.8, 1.0))

    np.testing.assert_allclose(power, refined, rtol=1e-12, atol=0)


def test_turbulence_uses_both_greens_coefficients():
    power = model_turbulence(FREQUENCY, **REACH, h_w=0.5, n_0=(0.8, 1.0))
    normal_only = model_turbulence(FREQUENCY, **REACH, h_w=0.5, n_0=(0.8, 0.0))

    assert power.shape == FREQUENCY.shape
    assert np.all(np.isfinite(power) & (power > 0))
    np.testing.assert_allclose(power, normal_only * (0.8**2 + 1.0) / 0.8**2, atol=0)


@pytest.mark.parametrize("adjust", [True, False])
def test_bedload_scales_with_flux_and_preserves_exact_zero(adjust):
    args = dict(REACH, h_w=0.5, n_0=0.8, e_0=0.17, adjust=adjust)
    power = model_bedload(FREQUENCY, **args, q_s=0.001)

    assert np.all(np.isfinite(power) & (power > 0))
    np.testing.assert_allclose(model_bedload(FREQUENCY, **args, q_s=0.002), 2 * power, atol=0)
    np.testing.assert_array_equal(model_bedload(FREQUENCY, **args, q_s=0.0), np.zeros(4))


def test_models_evaluate_the_exact_frequency_grid():
    # Two frequencies are two evaluation points even on an uneven grid.
    select = [0, 2]
    for model, options in (
        (model_turbulence, {"n_0": (0.8, 1.0)}),
        (model_bedload, {"n_0": 0.8, "q_s": 0.001}),
    ):
        kwargs = dict(REACH, h_w=0.5, **options)
        full = model(FREQUENCY, **kwargs)
        np.testing.assert_allclose(model(FREQUENCY[select], **kwargs), full[select], atol=0)


def test_catalogue_keeps_row_order_and_uses_the_eseis_parameter_mapping():
    candidates = (
        ModelCandidate("higher", h_w=1.2, q_s=0.002),
        ModelCandidate("lower", h_w=0.2, q_s=0.0),
    )
    catalogue = build_catalogue(
        FREQUENCY, **REACH, candidates=candidates, n_0_a=0.8, n_0_b=1.0, e_0=0.17
    )

    assert catalogue.candidate_ids == ("higher", "lower")
    assert catalogue.candidates == candidates
    np.testing.assert_array_equal(catalogue.frequency_hz, FREQUENCY)
    for row, candidate in enumerate(candidates):
        turbulence = model_turbulence(
            FREQUENCY, **REACH, h_w=candidate.h_w, n_0=(0.8, 1.0), e_0=0.0
        )
        bedload = model_bedload(
            FREQUENCY, **REACH, h_w=candidate.h_w, q_s=candidate.q_s, n_0=0.8, e_0=0.17
        )
        np.testing.assert_array_equal(catalogue.turbulence_power[row], turbulence)
        np.testing.assert_array_equal(catalogue.bedload_power[row], bedload)
        np.testing.assert_array_equal(catalogue.combined_power[row], turbulence + bedload)
        np.testing.assert_array_equal(
            catalogue.combined_db[row], 10 * np.log10(turbulence + bedload)
        )


@pytest.mark.parametrize("frequency", [[0.0, 1.0], [-1.0], [2.0, 1.0], [2.0, 2.0], [np.nan]])
def test_forward_models_reject_invalid_frequency_axes(frequency):
    with pytest.raises(ValueError, match="frequency_hz"):
        model_turbulence(frequency, **REACH, h_w=0.5, n_0=(0.8, 1.0))
    with pytest.raises(ValueError, match="frequency_hz"):
        model_bedload(frequency, **REACH, h_w=0.5, q_s=0.001, n_0=0.8)


@pytest.mark.parametrize(
    ("field", "value"),
    [("d_s", 0.0), ("s_s", np.nan), ("a_w", 0.0), ("a_w", np.pi / 2), ("p_0", -1.0)],
)
def test_models_reject_invalid_common_parameters(field, value):
    kwargs = dict(REACH, h_w=0.5)
    kwargs[field] = value
    with pytest.raises(ValueError, match=field):
        model_turbulence(FREQUENCY, **kwargs, n_0=(0.8, 1.0))
    with pytest.raises(ValueError, match=field):
        model_bedload(FREQUENCY, **kwargs, q_s=0.001, n_0=0.8)


def test_invalid_depth_flux_and_grain_support_raise():
    with pytest.raises(ValueError, match="h_w"):
        model_turbulence(FREQUENCY, **REACH, h_w=0.05, n_0=(0.8, 1.0))
    with pytest.raises(ValueError, match="q_s"):
        model_bedload(FREQUENCY, **REACH, h_w=0.5, q_s=-0.001, n_0=0.8)
    with pytest.raises(ValueError, match="r_s"):
        model_bedload(FREQUENCY, **dict(REACH, r_s=999.0), h_w=0.5, q_s=0.001, n_0=0.8)
    with pytest.raises(ValueError, match="grain"):
        model_bedload(FREQUENCY, **dict(REACH, d_s=1000.0), h_w=0.5, q_s=0.001, n_0=0.8)


@pytest.mark.parametrize("coefficient", [0.8, (0.8,), (0.8, np.nan), (0.0, 0.0)])
def test_turbulence_requires_two_valid_greens_coefficients(coefficient):
    with pytest.raises(ValueError, match="n_0"):
        model_turbulence(FREQUENCY, **REACH, h_w=0.5, n_0=coefficient)


@pytest.mark.parametrize("ids", [(), ("",), ("repeat", "repeat")])
def test_catalogue_requires_nonempty_distinct_ids(ids):
    candidates = [ModelCandidate(name, h_w=0.5, q_s=0.001) for name in ids]
    with pytest.raises(ValueError, match="candidate"):
        build_catalogue(FREQUENCY, **REACH, candidates=candidates, n_0_a=0.8, n_0_b=1.0)


def test_grid_preserves_axis_order_and_matches_explicit_rows():
    from fluvialseis import EseisSpectrogram, candidate_grid, fit_eseis

    depths = np.array([1.2, 0.2])
    depths.flags.writeable = False
    rows = candidate_grid(h_w=depths, q_s=[0.002, 0, 0.0001])
    expected = (
        ModelCandidate("grid-1", 1.2, 0.002),
        ModelCandidate("grid-2", 1.2, 0),
        ModelCandidate("grid-3", 1.2, 0.0001),
        ModelCandidate("grid-4", 0.2, 0.002),
        ModelCandidate("grid-5", 0.2, 0),
        ModelCandidate("grid-6", 0.2, 0.0001),
    )
    assert rows == expected == candidate_grid(h_w=(1.2, 0.2), q_s=np.array([0.002, 0, 0.0001]))
    site = dict(REACH, n_0_a=0.8, n_0_b=1.0, e_0=0.17)
    cat = build_catalogue(FREQUENCY, candidates=rows, **site)
    manual = build_catalogue(FREQUENCY, candidates=expected, **site)
    np.testing.assert_array_equal(cat.combined_db, manual.combined_db)
    np.testing.assert_array_equal(cat.bedload_power[[1, 4]], 0)
    np.testing.assert_array_equal(cat.combined_power[[1, 4]], cat.turbulence_power[[1, 4]])
    obs = EseisSpectrogram(
        FREQUENCY, np.arange(6), np.arange(6.0), manual.combined_db, np.ones(6, bool)
    )
    result = fit_eseis(obs, cat)
    assert result.selected_candidates == expected
    np.testing.assert_array_equal(result.fit.rmse_db, 0)


@pytest.mark.parametrize("depths,fluxes", [([0.5], [0]), ([0.2, 0.8], [0]), ([0.5], [0, 0.001])])
def test_grid_singleton_axes(depths, fluxes):
    rows = models.candidate_grid(h_w=depths, q_s=fluxes)
    assert [(r.h_w, r.q_s) for r in rows] == [(h, q) for h in depths for q in fluxes]


@pytest.mark.parametrize("axis", ["h_w", "q_s"])
@pytest.mark.parametrize(
    "bad",
    [
        [],
        {1, 2},
        "12",
        b"12",
        0.5,
        np.array(0.5),
        np.ones((1, 2)),
        [[1], [2]],
        [10**400],
        [1, True],
        [np.bool_(False)],
        [1j],
        [np.nan],
        [np.inf],
        [-1],
        [1, 1.0],
        np.ma.array([1.0, 2.0], mask=[False, True]),
    ],
)
def test_grid_rejects_invalid_axes(axis, bad):
    values = {"h_w": [0.5], "q_s": [0]}
    values[axis] = bad
    with pytest.raises(ValueError, match=axis):
        models.candidate_grid(**values)


def test_grid_defers_site_specific_roughness_limit_to_catalogue():
    with pytest.raises(ValueError, match="h_w"):
        models.candidate_grid(h_w=[0], q_s=[0])
    rows = models.candidate_grid(h_w=[0.2, 0.015], q_s=[0])
    with pytest.raises(ValueError, match="grid-2.*roughness"):
        build_catalogue(FREQUENCY, candidates=rows, **dict(REACH, d_s=0.01), n_0_a=0.8, n_0_b=1)


def test_grid_inversion_matches_eseis_081_synthetic_controls():
    from fluvialseis import EseisSpectrogram, candidate_grid, fit_eseis

    # Same site and frequency labels as the R benchmark. The last two controls
    # are between grid points and outside the search range, respectively.
    frequency = np.linspace(5, 120, 100)
    site = dict(REACH, n_0_a=0.8, n_0_b=1.0, e_0=0.17)
    rows = candidate_grid(h_w=[1.2, 0.8, 0.5, 0.2], q_s=np.array([0, 0.5, 2.5, 5]) / 2650)
    catalogue = build_catalogue(frequency, candidates=rows, **site)
    controls = [
        ModelCandidate("zero", 0.5, 0),
        ModelCandidate("interior", 0.8, 2.5 / 2650),
        ModelCandidate("between", 0.65, 1.25 / 2650),
        ModelCandidate("outside", 1.7, 7 / 2650),
    ]
    db = build_catalogue(frequency, candidates=controls, **site).combined_db
    observed = EseisSpectrogram(frequency, np.arange(4), np.arange(4.0), db, np.ones(4, bool))
    fit = fit_eseis(observed, catalogue).fit
    assert fit.candidate_ids == ("grid-9", "grid-7", "grid-7", "grid-4")
    np.testing.assert_allclose(fit.rmse_db, [0, 0, 2.72031642, 3.46464733], rtol=0, atol=0.0010001)
