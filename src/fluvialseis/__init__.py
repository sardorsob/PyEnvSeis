"""Native Python spectral tools for fluvial seismology."""

from .diagnostics import BoundaryDiagnostics, RMSESurface, boundary_diagnostics, rmse_surface
from .eseis_spectra import (
    EseisSpectrogram,
    EseisSpectrum,
    band_mean_db,
    clip_eseis_spectrogram,
    eseis_spectrogram,
    eseis_spectrum,
)
from .inversion import EseisFitResult, FitResult, fit_catalogue, fit_eseis, fit_eseis_catalogue
from .miniseed import (
    ResampledVelocityPSD,
    VelocityProvenance,
    VelocityTrace,
    read_resampled_velocity_psd,
    read_velocity_mseed,
    read_velocity_segments,
)
from .models import (
    ModelCandidate,
    ModelCatalogue,
    build_catalogue,
    candidate_grid,
    model_bedload,
    model_turbulence,
    sample_candidates,
)
from .spectra import Spectrogram, Spectrum, periodogram, regrid_spectrogram, windowed_psd

__all__ = [
    "BoundaryDiagnostics",
    "EseisFitResult",
    "EseisSpectrogram",
    "EseisSpectrum",
    "FitResult",
    "ModelCandidate",
    "ModelCatalogue",
    "RMSESurface",
    "ResampledVelocityPSD",
    "Spectrogram",
    "Spectrum",
    "VelocityProvenance",
    "VelocityTrace",
    "band_mean_db",
    "boundary_diagnostics",
    "build_catalogue",
    "candidate_grid",
    "clip_eseis_spectrogram",
    "eseis_spectrogram",
    "eseis_spectrum",
    "fit_catalogue",
    "fit_eseis",
    "fit_eseis_catalogue",
    "model_bedload",
    "model_turbulence",
    "periodogram",
    "read_resampled_velocity_psd",
    "read_velocity_mseed",
    "read_velocity_segments",
    "regrid_spectrogram",
    "rmse_surface",
    "sample_candidates",
    "windowed_psd",
]
