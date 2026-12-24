"""Selected-window and grid-boundary diagnostics for labelled eseis fits."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import NDArray

from .eseis_spectra import EseisSpectrogram
from .inversion import EseisFitResult, _eseis_inputs, _score_window, _validate_eseis
from .models import ModelCandidate, ModelCatalogue, _finite_real


@dataclass(frozen=True)
class RMSESurface:
    """Scores and candidate IDs indexed by depth row and flux column."""

    depth_m: NDArray[np.float64]
    flux_m2_s: NDArray[np.float64]
    rmse_db: NDArray[np.float64]
    candidate_ids: NDArray[np.str_]
    time_seconds: float
    start_sample: int
    valid: bool
    selected_candidate: ModelCandidate | None
    margin_db: float


@dataclass(frozen=True)
class BoundaryDiagnostics:
    """Per-window flags for the selected row. Fixed axes are not search limits."""

    valid: NDArray[np.bool_]
    depth_lower: NDArray[np.bool_]
    depth_upper: NDArray[np.bool_]
    flux_lower: NDArray[np.bool_]
    flux_upper: NDArray[np.bool_]
    zero_flux: NDArray[np.bool_]
    depth_fixed: bool
    flux_fixed: bool
    tied: NDArray[np.bool_]


def _grid(
    rows: tuple[ModelCandidate, ...],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.intp]]:
    # Check completeness before allocating a potentially huge sparse rectangle.
    if not rows:
        raise ValueError("a complete candidate grid is required")
    cells = {}
    for i, row in enumerate(rows):
        _finite_real("h_w", row.h_w)
        _finite_real("q_s", row.q_s)
        if row.h_w <= 0 or row.q_s < 0:
            raise ValueError("grid requires positive depth and nonnegative flux")
        key = (row.h_w, row.q_s)
        if key in cells:
            raise ValueError("duplicate depth and flux pair in candidate grid")
        cells[key] = i
    depths = list(dict.fromkeys(r.h_w for r in rows))
    fluxes = list(dict.fromkeys(r.q_s for r in rows))
    if len(depths) * len(fluxes) != len(rows):
        raise ValueError("diagnostics require a complete rectangular depth and flux grid")
    indices = np.array([[cells[h, q] for q in fluxes] for h in depths], dtype=np.intp)
    return np.asarray(depths, dtype=float), np.asarray(fluxes, dtype=float), indices


def rmse_surface(
    observed: EseisSpectrogram, catalogue: ModelCatalogue, *, window: int
) -> RMSESurface:
    """Score one zero-based window. Axes follow first occurrence in the catalogue.

    Ties follow original row order, even when rows are permuted. Invalid
    windows retain their labels and return NaN scores and no winner.
    """
    _validate_eseis(observed, catalogue)
    if isinstance(window, bool) or not isinstance(window, Integral):
        raise TypeError("window must be an integer")
    i = int(window)
    if not 0 <= i < observed.start_samples.size:
        raise IndexError("window index out of range")
    power, reference, ids = _eseis_inputs(
        observed.power_db[i : i + 1], catalogue.candidate_ids, catalogue.combined_db
    )
    depths, fluxes, index = _grid(catalogue.candidates)
    valid = bool(observed.valid[i] and np.isfinite(power).all())
    if valid:
        scores, best, margin = _score_window(power[0], reference)
        winner = catalogue.candidates[best]
    else:
        scores = np.full(len(ids), np.nan)
        winner = None
        margin = np.nan
    return RMSESurface(
        depths,
        fluxes,
        scores[index],
        np.asarray(ids)[index],
        float(observed.time_seconds[i]),
        int(observed.start_samples[i]),
        valid,
        winner,
        margin,
    )


def boundary_diagnostics(
    result: EseisFitResult, catalogue: ModelCatalogue | None = None
) -> BoundaryDiagnostics:
    """Locate winners on numerical grid limits using the original fitted rows.

    An optional catalogue must match the ordered candidate records and frequency
    labels. Zero flux is flagged independently. A tie describes the selected
    first winner only. Invalid windows have all per-window flags false.
    """
    if not isinstance(result, EseisFitResult):
        raise TypeError("result must be an EseisFitResult")
    if catalogue is not None and (
        not isinstance(catalogue, ModelCatalogue)
        or result.candidates != catalogue.candidates
        or not np.array_equal(result.frequency_hz, catalogue.frequency_hz)
    ):
        raise ValueError("catalogue must match the fitted candidates and frequencies")
    depths, fluxes, _ = _grid(result.candidates)
    depth = np.array([r.h_w if r else np.nan for r in result.selected_candidates])
    flux = np.array([r.q_s if r else np.nan for r in result.selected_candidates])
    valid = np.isfinite(depth)
    return BoundaryDiagnostics(
        valid=valid,
        depth_lower=(depth == depths.min()) & (depths.size > 1),
        depth_upper=(depth == depths.max()) & (depths.size > 1),
        flux_lower=(flux == fluxes.min()) & (fluxes.size > 1),
        flux_upper=(flux == fluxes.max()) & (fluxes.size > 1),
        zero_flux=flux == 0,
        depth_fixed=depths.size == 1,
        flux_fixed=fluxes.size == 1,
        tied=valid & (result.fit.margin_db == 0),
    )
