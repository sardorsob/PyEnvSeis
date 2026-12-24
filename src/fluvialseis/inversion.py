"""Compare observations with caller-supplied spectra in the same power convention."""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .eseis_spectra import EseisSpectrogram, _validate_spectrogram_shape
from .models import ModelCandidate, ModelCatalogue, _positive_frequency_grid
from .spectra import Spectrogram, _frequency_grid


@dataclass(frozen=True)
class FitResult:
    """Winning ID, RMSE, bin residuals and runner-up margin for each window."""

    candidate_ids: tuple[str | None, ...]
    rmse_db: NDArray[np.float64]
    residual_db: NDArray[np.float64]
    margin_db: NDArray[np.float64]


def fit_catalogue(
    observed: Spectrogram,
    *,
    frequency_hz: ArrayLike,
    candidate_ids: Sequence[str],
    candidate_power: ArrayLike,
) -> FitResult:
    """Find the minimum dB RMSE on a shared, explicitly supplied frequency grid.

    Supply linear, positive catalogue PSDs with rows in candidate order and
    units matching the observations. The first row wins an exact tie.
    Windows with gaps or nonpositive power have no winning ID and NaN scores.
    A catalogue with one candidate has an infinite runner-up margin.
    """
    grid = _frequency_grid(frequency_hz)
    if not np.array_equal(grid, observed.frequency_hz):
        raise ValueError("catalogue and observed frequency grids must match")
    ids, catalogue = _catalogue(candidate_ids, candidate_power, grid.size)
    if not np.isfinite(catalogue).all() or np.any(catalogue <= 0):
        raise ValueError("candidate_power must be finite and strictly positive")
    shape = (observed.start_samples.size, grid.size)
    if observed.power.shape != shape or observed.valid.shape != (shape[0],):
        raise ValueError("observed power and validity must match the window and frequency axes")

    observed_db = np.full(shape, np.nan)
    positive = (observed.power > 0) & np.isfinite(observed.power)
    np.log10(observed.power, out=observed_db, where=positive)
    return _fit_db(10 * observed_db, 10 * np.log10(catalogue), ids, observed.valid)


@dataclass(frozen=True)
class EseisFitResult:
    """Window labels, selected model records and diagnostics in observation order."""

    start_samples: NDArray[np.int64]
    time_seconds: NDArray[np.float64]
    frequency_hz: NDArray[np.float64]
    selected_candidates: tuple[ModelCandidate | None, ...]
    fit: FitResult
    candidates: tuple[ModelCandidate, ...] = field(default=(), repr=False)


def fit_eseis(observed: EseisSpectrogram, catalogue: ModelCatalogue) -> EseisFitResult:
    """Match labelled eseis dB spectra without regridding or changing power conventions.

    Invalid or nonfinite windows retain their positions with no candidate and
    NaN diagnostics. The first minimum wins, even for a poor fit. Matching
    frequency labels alone cannot establish physical calibration.
    """
    grid = _validate_eseis(observed, catalogue)
    power, reference, ids = _eseis_inputs(
        observed.power_db, catalogue.candidate_ids, catalogue.combined_db
    )
    fit = _fit_db(power, reference, ids, observed.valid)
    by_id = dict(zip(ids, catalogue.candidates, strict=True))
    return EseisFitResult(
        observed.start_samples.copy(),
        observed.time_seconds.copy(),
        grid.copy(),
        tuple(by_id[key] if key is not None else None for key in fit.candidate_ids),
        fit,
        tuple(catalogue.candidates),
    )


def _validate_eseis(observed: EseisSpectrogram, catalogue: ModelCatalogue) -> NDArray[np.float64]:
    if not isinstance(observed, EseisSpectrogram):
        raise TypeError("observed must be an EseisSpectrogram")
    if not isinstance(catalogue, ModelCatalogue):
        raise TypeError("catalogue must be a ModelCatalogue")
    grid = _positive_frequency_grid(observed.frequency_hz)
    if not np.array_equal(grid, _positive_frequency_grid(catalogue.frequency_hz)):
        raise ValueError("observed and catalogue frequency_hz must match exactly in order")
    _validate_spectrogram_shape(observed, grid.size)
    if observed.valid.dtype != np.bool_ or np.ma.is_masked(observed.valid):
        raise ValueError("observed.valid must be an unmasked boolean array")
    if any(not isinstance(row, ModelCandidate) for row in catalogue.candidates):
        raise ValueError("catalogue candidates must be ModelCandidate records")
    return grid


def fit_eseis_catalogue(
    observed_power_db: ArrayLike,
    *,
    candidate_ids: Sequence[str],
    candidate_power_db: ArrayLike,
) -> FitResult:
    """Match already aligned spectra using the eseis unweighted dB RMSE.

    Supply observations in (window, frequency) order and references in
    (candidate, frequency) order, with identical frequencies in each column.
    The first candidate wins an exact tie. Windows with nonfinite values are
    skipped. Bin residuals are absolute differences in dB.
    """
    observed, catalogue, ids = _eseis_inputs(observed_power_db, candidate_ids, candidate_power_db)
    return _fit_db(observed, catalogue, ids, np.ones(observed.shape[0], dtype=bool))


def _eseis_inputs(
    observed_power_db: ArrayLike, candidate_ids: Sequence[str], candidate_power_db: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64], tuple[str, ...]]:
    if np.iscomplexobj(observed_power_db):
        raise ValueError("observed_power_db must be real")
    observed = np.ma.asarray(observed_power_db, dtype=np.float64).filled(np.nan)
    if observed.ndim != 2 or observed.shape[1] == 0:
        raise ValueError("observed_power_db must have shape (window, frequency)")
    ids, catalogue = _catalogue(candidate_ids, candidate_power_db, observed.shape[1])
    if not np.isfinite(catalogue).all():
        raise ValueError("candidate_power_db must be finite")
    return observed, catalogue, ids


def _catalogue(
    candidate_ids: Sequence[str], candidate_power: ArrayLike, frequency_count: int
) -> tuple[tuple[str, ...], NDArray[np.float64]]:
    # Keep the public validation error consistent for malformed candidate IDs.
    if isinstance(candidate_ids, str):
        raise ValueError("candidate_ids must be a sequence of unique, non-empty strings")  # noqa: TRY004
    ids = tuple(candidate_ids)
    if not ids or any(not isinstance(name, str) or not name for name in ids):
        raise ValueError("candidate_ids must be a sequence of unique, non-empty strings")
    if len(set(ids)) != len(ids):
        raise ValueError("candidate_ids must be unique")
    if np.iscomplexobj(candidate_power) or np.ma.is_masked(candidate_power):
        raise ValueError("candidate_power must be real and unmasked")
    catalogue = np.asarray(candidate_power, dtype=np.float64)
    if catalogue.shape != (len(ids), frequency_count):
        raise ValueError("candidate_power must have shape (candidate, frequency)")
    return ids, catalogue


def _score_window(
    observed: NDArray[np.float64], reference: NDArray[np.float64]
) -> tuple[NDArray[np.float64], int, float]:
    scores = np.sqrt(np.mean((reference - observed) ** 2, axis=1))
    best = int(np.argmin(scores))
    margin = np.partition(scores, 1)[1] - scores[best] if scores.size > 1 else np.inf
    return scores, best, float(margin)


def _fit_db(
    observed_db: NDArray[np.float64],
    reference_db: NDArray[np.float64],
    ids: tuple[str, ...],
    valid: NDArray[np.bool_],
) -> FitResult:
    window_count = observed_db.shape[0]
    selected: list[str | None] = [None] * window_count
    rmse = np.full(window_count, np.nan)
    margin = np.full(window_count, np.nan)
    residual = np.full(observed_db.shape, np.nan)
    for row in np.flatnonzero(valid & np.isfinite(observed_db).all(axis=1)):
        scores, best, margin[row] = _score_window(observed_db[row], reference_db)
        selected[row] = ids[best]
        rmse[row] = scores[best]
        residual[row] = np.abs(reference_db[best] - observed_db[row])
    return FitResult(tuple(selected), rmse, residual, margin)
