"""Read a single continuous MiniSEED trace as velocity with declared units."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from math import isclose, isfinite
from numbers import Real
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from obspy import Trace
    from obspy.core.inventory import Inventory, Response

VelocityUnits = Literal["m/s", "um/s", "counts"]
PreFilter = tuple[float, float, float, float]

# Motion units supported by ObsPy's evalresp conversion to SI velocity.
_UNIT_PREFIX_SCALE = {"M": 1.0, "CM": 100.0, "MM": 1_000.0, "NM": 1e9}
_MOTION_UNITS = {
    f"{prefix}{suffix}"
    for prefix in _UNIT_PREFIX_SCALE
    for suffix in ("", "/S", "/SEC", "/S**2", "/(S**2)", "/SEC**2", "/(SEC**2)")
} | {"M/S/S"}
_COUNT_UNITS = {"COUNT", "COUNTS"}


@dataclass(frozen=True)
class VelocityProvenance:
    """Declared input units and the conversion used to obtain SI velocity."""

    input_units: VelocityUnits
    method: Literal["identity", "scale", "remove_response"]
    scale_factor: float | None = None
    pre_filt: PreFilter | None = None
    response_source: str | None = None


@dataclass(frozen=True)
class VelocityTrace:
    """A continuous trace in m/s with a timezone-aware UTC start time."""

    samples_m_s: NDArray[np.float64]
    sample_rate_hz: float
    trace_id: str
    start_time_utc: datetime
    provenance: VelocityProvenance


def _validated_pre_filt(corners: Sequence[float] | None, nyquist: float) -> PreFilter:
    message = "counts require four finite pre_filt corners with 0 < f1 < f2 < f3 < f4 < Nyquist"
    try:
        f1, f2, f3, f4 = corners if corners is not None else ()
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if not all(
        isinstance(f, Real) and not isinstance(f, bool) and isfinite(f) for f in (f1, f2, f3, f4)
    ) or not (0 < f1 < f2 < f3 < f4 < nyquist):
        raise ValueError(message)
    return float(f1), float(f2), float(f3), float(f4)


def _matching_response(trace: Trace, inventory: Inventory) -> Response:
    stats = trace.stats
    overlapping = []
    for network in inventory:
        if network.code != stats.network:
            continue
        for station in network:
            if station.code != stats.station:
                continue
            for channel in station:
                if (channel.location_code, channel.code) != (stats.location, stats.channel):
                    continue
                # Respect parent epochs as well as the matching channel's epoch.
                epochs = (network, station, channel)
                start = max(
                    (e.start_date.ns for e in epochs if e.start_date is not None),
                    default=stats.starttime.ns,
                )
                end = min(
                    (e.end_date.ns for e in epochs if e.end_date is not None),
                    default=stats.endtime.ns,
                )
                if start <= stats.endtime.ns and end >= stats.starttime.ns and start <= end:
                    overlapping.append((channel, start, end))

    if len(overlapping) != 1:
        raise ValueError(f"counts require one unambiguous matching response epoch for {trace.id}")
    channel, start, end = overlapping[0]
    if start > stats.starttime.ns or end < stats.endtime.ns:
        raise ValueError(f"matching response epoch must cover the entire trace for {trace.id}")
    if channel.sample_rate is None or not isclose(
        channel.sample_rate, stats.sampling_rate, rel_tol=1e-6
    ):
        raise ValueError(f"matching response sample rate differs from MiniSEED for {trace.id}")
    if channel.response is None:
        raise ValueError(f"matching channel has no instrument response for {trace.id}")
    return channel.response


def _remove_response(trace: Trace, response: Response, corners: PreFilter) -> None:
    from obspy.core.inventory import PolynomialResponseStage

    sensitivity = response.instrument_sensitivity
    stages = response.response_stages
    if (
        sensitivity is None
        or str(sensitivity.input_units).upper() not in _MOTION_UNITS
        or str(sensitivity.output_units).upper() not in _COUNT_UNITS
        or sensitivity.value is None
        or not isfinite(sensitivity.value)
        or sensitivity.value <= 0
        or sensitivity.frequency is None
        or not isfinite(sensitivity.frequency)
        or sensitivity.frequency < 0
        or not stages
        or response.instrument_polynomial is not None
        or any(isinstance(stage, PolynomialResponseStage) for stage in stages)
    ):
        raise ValueError("counts require a linear instrument response from ground motion to counts")

    # Evalresp returns unchanged native units for some non-motion sensors.
    first = min(stages, key=lambda stage: stage.stage_sequence_number)
    last = max(stages, key=lambda stage: stage.stage_sequence_number)
    if (
        first.input_units is not None
        and _canonical_motion_unit(first.input_units)
        != _canonical_motion_unit(sensitivity.input_units)
    ) or (last.output_units is not None and last.output_units.upper() not in _COUNT_UNITS):
        raise ValueError("instrument response stage units conflict with overall sensitivity")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            # Evalresp reports a 5% sensitivity discrepancy on native stderr.
            # Check the same physical quantity explicitly before using the response.
            native_length_unit = sensitivity.input_units.upper().split("/")[0]
            reported_gain = sensitivity.value * _UNIT_PREFIX_SCALE[native_length_unit]
            stage_gain = abs(
                response.get_evalresp_response_for_frequencies(
                    [sensitivity.frequency], output="DEF"
                )[0]
            )
            if not isclose(reported_gain, stage_gain, rel_tol=0.05):
                raise ValueError("reported instrument sensitivity conflicts with response stages")
            # Check invertibility within the declared passband before ObsPy's
            # inverse can silently set zero response bins to zero.
            gain = response.get_evalresp_response_for_frequencies(
                [(corners[1] + corners[2]) / 2], output="VEL"
            )[0]
            if not np.isfinite(gain) or abs(gain) == 0:
                raise ValueError("response is zero or nonfinite in the passband")
            trace.stats.response = response
            trace.remove_response(output="VEL", pre_filt=corners, water_level=None)
    except Exception as exc:
        raise ValueError(f"could not remove instrument response for {trace.id}: {exc}") from exc


def _canonical_motion_unit(unit: str) -> str:
    return unit.upper().replace("SEC", "S").replace("(S**2)", "S**2").replace("/S/S", "/S**2")


def _finite_samples(trace: Trace) -> NDArray[np.float64]:
    if np.ma.is_masked(trace.data):
        raise ValueError("MiniSEED trace must contain no gaps")
    samples = np.asarray(trace.data, dtype=np.float64)
    if samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError("MiniSEED trace must contain finite samples")
    return samples


def read_velocity_mseed(
    path: str | PathLike[str],
    *,
    units: VelocityUnits,
    inventory: Inventory | str | PathLike[str] | None = None,
    pre_filt: Sequence[float] | None = None,
) -> VelocityTrace:
    """Read one continuous local MiniSEED trace using the optional ObsPy extra.

    Declare physical sample units as "m/s" or "um/s". For "counts", pass an
    ObsPy Inventory or local StationXML path and four frequency-domain
    prefilter corners in Hz. Response removal uses ObsPy's VEL output, mean
    removal and 5% cosine taper, with the specified prefilter and no water
    level. The trace keeps its native sample rate and full sample span.
    """
    if units not in ("m/s", "um/s", "counts"):
        raise ValueError("units must be 'm/s', 'um/s', or 'counts'")
    if units == "counts" and inventory is None:
        raise ValueError("counts require a matching Inventory or StationXML path")
    if units != "counts" and (inventory is not None or pre_filt is not None):
        raise ValueError("inventory and pre_filt are only valid for counts")

    try:
        from obspy import read, read_inventory
        from obspy.core.inventory import Inventory
    except ImportError as exc:
        raise ImportError(
            "Reading MiniSEED requires ObsPy. Install fluvialseis[miniseed]."
        ) from exc

    with Path(path).open("rb") as waveform, warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        stream = read(waveform, format="MSEED")
    if len(stream) != 1:
        raise ValueError("MiniSEED must contain exactly one continuous trace without gaps")
    trace = stream[0]
    sample_rate = float(trace.stats.sampling_rate)
    if not isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("MiniSEED sample rate must be positive and finite")
    samples = _finite_samples(trace)
    if units == "counts":
        corners = _validated_pre_filt(pre_filt, sample_rate / 2)
        if isinstance(inventory, (str, PathLike)):
            inventory_path = Path(inventory)
            source = str(inventory_path)
            with inventory_path.open("rb") as stationxml:
                inventory = read_inventory(stationxml, format="STATIONXML")
        else:
            source = "Inventory"
        if not isinstance(inventory, Inventory):
            raise TypeError("inventory must be an ObsPy Inventory or StationXML path")
        _remove_response(trace, _matching_response(trace, inventory), corners)
        samples = _finite_samples(trace)
        provenance = VelocityProvenance(
            units, "remove_response", pre_filt=corners, response_source=source
        )
    else:
        scale = 1e-6 if units == "um/s" else 1.0
        samples = samples * scale
        provenance = VelocityProvenance(
            units, "scale" if units == "um/s" else "identity", scale_factor=scale
        )
    return VelocityTrace(
        samples,
        sample_rate,
        trace.id,
        trace.stats.starttime.datetime.replace(tzinfo=UTC),
        provenance,
    )
