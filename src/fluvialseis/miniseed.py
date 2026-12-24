"""Read and calibrate continuous MiniSEED segments with declared units."""

from __future__ import annotations

import os
import stat
import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from io import BufferedReader, BytesIO, FileIO
from math import isclose, isfinite
from numbers import Real
from os import PathLike
from pathlib import Path, PurePosixPath
from typing import IO, TYPE_CHECKING, Literal
from zipfile import ZipFile

import numpy as np
from numpy.typing import NDArray
from scipy import signal

from .spectra import Spectrogram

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
_MAX_ARCHIVE_BYTES = 512 * 1024**2
_MAX_ZIP_METADATA_BYTES = 8 * 1024**2
_MAX_WAVEFORM_BYTES = 512 * 1024**2
_MAX_TOTAL_WAVEFORM_BYTES = 2 * 1024**3
_MAX_ENTRIES = 10_000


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


@dataclass(frozen=True)
class ResampledVelocityPSD:
    """Velocity PSD and calibration metadata for one continuous MiniSEED segment."""

    psd: Spectrogram
    sample_rate_hz: float
    native_rate_hz: float
    start_time_utc: datetime
    trace_id: str
    sample_count: int
    window_samples: int
    response_source: str
    resampling: Literal["obspy_hann"]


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


def _matching_response(
    trace: Trace, inventory: Inventory, *, native_rate_hz: float | None = None
) -> Response:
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
    expected_rate = stats.sampling_rate if native_rate_hz is None else native_rate_hz
    if channel.sample_rate is None or not isclose(channel.sample_rate, expected_rate, rel_tol=1e-6):
        rate_source = "MiniSEED" if native_rate_hz is None else "the declared native_rate_hz"
        raise ValueError(f"matching response sample rate differs from {rate_source} for {trace.id}")
    if channel.response is None:
        raise ValueError(f"matching channel has no instrument response for {trace.id}")
    return channel.response


def _validate_response_stages(response: Response) -> None:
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


def _validate_reported_sensitivity(response: Response) -> None:
    # Evalresp reports a 5% sensitivity discrepancy on native stderr.
    sensitivity = response.instrument_sensitivity
    native_length_unit = sensitivity.input_units.upper().split("/")[0]
    reported_gain = sensitivity.value * _UNIT_PREFIX_SCALE[native_length_unit]
    stage_gain = abs(
        response.get_evalresp_response_for_frequencies([sensitivity.frequency], output="DEF")[0]
    )
    if not isclose(reported_gain, stage_gain, rel_tol=0.05):
        raise ValueError("reported instrument sensitivity conflicts with response stages")


def _remove_response(trace: Trace, response: Response, corners: PreFilter) -> None:
    _validate_response_stages(response)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            _validate_reported_sensitivity(response)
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


def _validate_units(
    units: VelocityUnits,
    inventory: Inventory | str | PathLike[str] | None,
    pre_filt: Sequence[float] | None,
) -> None:
    if units not in ("m/s", "um/s", "counts"):
        raise ValueError("units must be 'm/s', 'um/s', or 'counts'")
    if units == "counts" and inventory is None:
        raise ValueError("counts require a matching Inventory or StationXML path")
    if units != "counts" and (inventory is not None or pre_filt is not None):
        raise ValueError("inventory and pre_filt are only valid for counts")


def _read_trace(waveform: IO[bytes] | Path) -> Trace:
    try:
        from obspy import read
    except ImportError as exc:
        raise ImportError(
            "Reading MiniSEED requires ObsPy. Install fluvialseis[miniseed]."
        ) from exc

    opened = waveform.open("rb") if isinstance(waveform, Path) else nullcontext(waveform)
    with opened as source, warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        stream = read(source, format="MSEED")
    if len(stream) != 1:
        raise ValueError("MiniSEED must contain exactly one continuous trace without gaps")
    trace = stream[0]
    sample_rate = float(trace.stats.sampling_rate)
    if not isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("MiniSEED sample rate must be positive and finite")
    _finite_samples(trace)
    return trace


def _load_inventory(
    inventory: Inventory | str | PathLike[str],
) -> tuple[Inventory, str]:
    from obspy import read_inventory
    from obspy.core.inventory import Inventory

    if isinstance(inventory, (str, PathLike)):
        inventory_path = Path(inventory)
        with inventory_path.open("rb") as stationxml:
            return read_inventory(stationxml, format="STATIONXML"), str(inventory_path)
    if not isinstance(inventory, Inventory):
        raise TypeError("inventory must be an ObsPy Inventory or StationXML path")
    return inventory, "Inventory"


def _as_velocity(
    trace: Trace,
    units: VelocityUnits,
    calibration: tuple[Inventory, str] | None,
    pre_filt: Sequence[float] | None,
) -> VelocityTrace:
    sample_rate = float(trace.stats.sampling_rate)
    if units == "counts":
        assert calibration is not None
        inventory, source = calibration
        corners = _validated_pre_filt(pre_filt, sample_rate / 2)
        _remove_response(trace, _matching_response(trace, inventory), corners)
        samples = _finite_samples(trace)
        provenance = VelocityProvenance(
            units, "remove_response", pre_filt=corners, response_source=source
        )
    else:
        scale = 1e-6 if units == "um/s" else 1.0
        samples = _finite_samples(trace) * scale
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
    _validate_units(units, inventory, pre_filt)
    trace = _read_trace(Path(path))
    calibration = _load_inventory(inventory) if inventory is not None else None
    return _as_velocity(trace, units, calibration, pre_filt)


@contextmanager
def _open_regular(path: Path) -> Iterator[FileIO]:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"waveform source must be a regular file: {path}")

    def open_file(name: str, flags: int) -> int:
        return os.open(name, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))

    with open(path, "rb", buffering=0, opener=open_file) as source:
        if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
            raise ValueError(f"waveform source must be a regular file: {path}")
        yield source


class _ArchiveReader(BufferedReader):
    # ZipFile reads the entire central directory before exposing member counts.
    opening_archive = True

    def read(self, size: int | None = -1, /) -> bytes:
        if not self.opening_archive:
            return super().read(size)
        if size is not None and size > _MAX_ZIP_METADATA_BYTES:
            raise ValueError("ZIP metadata exceeds the size limit")
        if size is not None and size >= 0:
            return super().read(size)
        data = super().read(_MAX_ZIP_METADATA_BYTES + 1)
        if len(data) > _MAX_ZIP_METADATA_BYTES:
            raise ValueError("ZIP metadata exceeds the size limit")
        return data


def _waveform_files(path: Path) -> Iterator[Path]:
    if path.is_symlink():
        raise ValueError(f"waveform source must not be a symlink: {path}")
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_dir():
        for index, entry in enumerate(path.iterdir()):
            if index >= _MAX_ENTRIES:
                raise ValueError("waveform folder has too many entries")
            if (
                entry.suffix.lower() in {".zip", ".mseed"}
                and not entry.name.startswith(".")
                and (entry.is_symlink() or not entry.is_dir())
            ):
                yield entry
    else:
        yield path


def _waveform_members(path: Path) -> Iterator[tuple[str, int, IO[bytes]]]:
    with _open_regular(path) as source:
        size = os.fstat(source.fileno()).st_size
        if path.suffix.lower() != ".zip":
            yield str(path), size, source
            return
        if size > _MAX_ARCHIVE_BYTES:
            raise ValueError(f"ZIP exceeds the compressed size limit: {path}")
        with _ArchiveReader(source) as reader, ZipFile(reader) as archive:
            reader.opening_archive = False
            if len(archive.infolist()) > _MAX_ENTRIES:
                raise ValueError(f"ZIP has too many entries: {path}")
            for member in archive.infolist():
                name = PurePosixPath(member.filename)
                if member.is_dir() or name.suffix.lower() != ".mseed":
                    continue
                if any(part.startswith(".") and part != ".." for part in name.parts):
                    continue
                if "__MACOSX" in name.parts:
                    continue
                mode = stat.S_IFMT(member.external_attr >> 16)
                if (
                    name.is_absolute()
                    or ".." in name.parts
                    or ":" in member.filename
                    or "\\" in member.filename
                    or mode not in (0, stat.S_IFREG)
                    or member.flag_bits & 1
                ):
                    raise ValueError(f"unsafe MiniSEED ZIP member: {member.filename!r}")
                with archive.open(member) as waveform:
                    yield f"{path}!{member.filename}", member.file_size, waveform


def _read_collection(path: Path) -> list[Trace]:
    traces: list[Trace] = []
    seen: set[bytes] = set()
    total = duplicates = 0
    members = (member for file in _waveform_files(path) for member in _waveform_members(file))
    for index, (label, size, waveform) in enumerate(members):
        if index >= _MAX_ENTRIES:
            raise ValueError("MiniSEED collection has too many waveform inputs")
        total += size
        if size > _MAX_WAVEFORM_BYTES or total > _MAX_TOTAL_WAVEFORM_BYTES:
            raise ValueError(f"MiniSEED collection exceeds waveform size limits at {label}")
        data = waveform.read(size + 1)
        if len(data) != size:
            raise ValueError(f"incomplete or changed MiniSEED source: {label}")
        digest = sha256(data).digest()
        if digest in seen:
            duplicates += 1
            continue
        seen.add(digest)
        try:
            traces.append(_read_trace(BytesIO(data)))
        except ImportError:
            raise
        except Exception as exc:
            raise ValueError(f"invalid MiniSEED source {label}: {exc}") from exc
    if not traces:
        raise ValueError(f"no MiniSEED waveforms found in {path}")
    if duplicates:
        warnings.warn(f"Skipped {duplicates} byte-identical MiniSEED input(s).", stacklevel=3)
    return traces


def _continuous_traces(traces: list[Trace]) -> Iterator[Trace]:
    traces.sort(key=lambda trace: trace.stats.starttime.ns)
    first = traces[0]
    trace_id = first.id
    rate = first.stats.sampling_rate
    tolerance_ns = min(1000, 0.1e9 / rate)
    start = first.stats.starttime.ns
    total = first.stats.npts
    chunks = [first.data]
    for trace in traces[1:]:
        if trace.id != trace_id or trace.stats.sampling_rate != rate:
            raise ValueError("all MiniSEED inputs must have the same trace ID and sample rate")
        offset_ns = trace.stats.starttime.ns - (start + round(total * 1e9 / rate))
        if offset_ns < -tolerance_ns:
            raise ValueError(
                f"overlapping MiniSEED inputs for {trace_id} at {trace.stats.starttime}"
            )
        if offset_ns > tolerance_ns:
            if len(chunks) > 1:
                first.data = np.concatenate(chunks)
            yield first
            first = trace
            start = first.stats.starttime.ns
            total = 0
            chunks = []
        chunks.append(trace.data)
        total += trace.stats.npts
    if len(chunks) > 1:
        first.data = np.concatenate(chunks)
    yield first


def read_velocity_segments(
    path: str | PathLike[str],
    *,
    units: VelocityUnits,
    inventory: Inventory | str | PathLike[str] | None = None,
    pre_filt: Sequence[float] | None = None,
) -> tuple[VelocityTrace, ...]:
    """Read ordered continuous segments from a local file, ZIP or folder.

    Folders use direct .mseed and .zip files. ZIPs use .mseed members at any
    depth, without extraction. Byte-identical inputs are skipped with a
    warning. All inputs must share a trace ID and sample rate. Adjacent
    files join within 1 microsecond (at most one tenth of a sample). Gaps
    start a new segment and other overlaps raise an error. Counts use the
    same correction as `read_velocity_mseed`, once per joined segment.
    """
    _validate_units(units, inventory, pre_filt)
    segments = tuple(_continuous_traces(_read_collection(Path(path))))
    calibration = _load_inventory(inventory) if inventory is not None else None
    return tuple(_as_velocity(trace, units, calibration, pre_filt) for trace in segments)


def _resampled_psd(
    trace: Trace,
    response: Response,
    native_rate_hz: float,
    window_samples: int,
    frequency_range_hz: tuple[float, float],
) -> Spectrogram:
    sample_rate_hz = float(trace.stats.sampling_rate)
    samples = _finite_samples(trace)
    window_count = samples.size // window_samples
    if window_count == 0:
        raise ValueError(
            f"segment {trace.id} at {trace.stats.starttime} has no complete PSD window"
        )

    frequency = np.fft.rfftfreq(window_samples, d=1 / sample_rate_hz)
    low_hz, high_hz = frequency_range_hz
    retained = slice(frequency.searchsorted(low_hz), frequency.searchsorted(high_hz, side="right"))
    frequency = frequency[retained]
    if frequency.size == 0:
        raise ValueError("frequency_range_hz contains no PSD frequency bins")

    _validate_response_stages(response)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            _validate_reported_sensitivity(response)
            gain = response.get_evalresp_response_for_frequencies(frequency, output="VEL")
    except Exception as exc:
        raise ValueError(f"could not evaluate instrument response for {trace.id}: {exc}") from exc
    # ObsPy's Hann weight multiplies Fourier amplitudes on the native frequency grid.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        power_gain = (np.abs(gain) * np.cos(np.pi * (frequency / native_rate_hz)) ** 2) ** 2
    if not np.isfinite(power_gain).all() or np.any(power_gain <= 0):
        raise ValueError(
            f"response power gain is zero or nonfinite at retained bins for {trace.id}"
        )

    windows = samples[: window_count * window_samples].reshape(window_count, window_samples)
    taper = signal.windows.hann(window_samples, sym=False)
    power = np.empty((window_count, frequency.size), dtype=np.float64)
    # Batch the detrend and FFT with bounded temporary arrays for long recordings.
    batch_windows = max(1, 2**20 // window_samples)
    for start in range(0, window_count, batch_windows):
        rows = slice(start, start + batch_windows)
        _, counts_power = signal.periodogram(
            windows[rows], fs=sample_rate_hz, window=taper, detrend="linear", scaling="density"
        )
        with np.errstate(over="ignore", invalid="ignore"):
            power[rows] = counts_power[:, retained] / power_gain
        if not np.isfinite(power[rows]).all():
            raise ValueError(f"calibrated PSD has nonfinite power for {trace.id}")
    return Spectrogram(
        frequency,
        np.arange(window_count, dtype=np.int64) * window_samples,
        power,
        np.ones(window_count, dtype=np.bool_),
    )


def read_resampled_velocity_psd(
    path: str | PathLike[str],
    *,
    inventory: Inventory | str | PathLike[str],
    native_rate_hz: float,
    resampling: Literal["obspy_hann"],
    units: Literal["counts"],
    window_seconds: float = 2.0,
    frequency_range_hz: tuple[float, float] = (1.0, 100.0),
) -> tuple[ResampledVelocityPSD, ...]:
    """Calibrate downsampled counts to velocity PSD in (m/s)²/Hz.

    Accepts local MiniSEED files, ZIPs and folders using the same segment
    rules as `read_velocity_segments`. Declare `units="counts"` and
    `resampling="obspy_hann"` for data downsampled with ObsPy's Hann Fourier
    resampler without additional filtering. The StationXML response must
    cover each whole segment and match `native_rate_hz`.

    Use complete, nonoverlapping windows at the delivered sample rate with
    linear detrending and a periodic Hann taper. Retain true FFT bins within
    the inclusive frequency interval strictly below delivered Nyquist and
    above DC. Correct each retained bin for the velocity response and native
    Hann resampling weight. Window starts are relative to each segment.
    """
    if units != "counts":
        raise ValueError("resampled velocity PSD requires units='counts'")
    if resampling != "obspy_hann":
        raise ValueError("resampled velocity PSD requires resampling='obspy_hann'")
    _validate_units(units, inventory, None)
    for name, value in (("native_rate_hz", native_rate_hz), ("window_seconds", window_seconds)):
        if (
            not isinstance(value, Real)
            or isinstance(value, bool)
            or not isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{name} must be finite and positive")

    traces = _read_collection(Path(path))
    sample_rate_hz = float(traces[0].stats.sampling_rate)
    if native_rate_hz <= sample_rate_hz:
        raise ValueError("native_rate_hz must be higher than the delivered sample rate")
    requested_samples = window_seconds * sample_rate_hz
    if not isfinite(requested_samples):
        raise ValueError("window_seconds must give a finite integer number of delivered samples")
    window_samples = round(requested_samples)
    if window_samples < 2 or not isclose(
        requested_samples, window_samples, rel_tol=0, abs_tol=1e-9
    ):
        raise ValueError(
            "window_seconds must give an integer number of at least two delivered samples"
        )

    range_error = "frequency_range_hz must satisfy 0 < low < high < delivered Nyquist"
    try:
        low_hz, high_hz = frequency_range_hz
    except (TypeError, ValueError):
        raise ValueError(range_error) from None
    if not all(
        isinstance(f, Real) and not isinstance(f, bool) and isfinite(f) for f in (low_hz, high_hz)
    ):
        raise ValueError(range_error)
    if not 0 < low_hz < high_hz < sample_rate_hz / 2:
        raise ValueError(range_error)

    metadata, source = _load_inventory(inventory)
    result = []
    for trace in _continuous_traces(traces):
        response = _matching_response(trace, metadata, native_rate_hz=native_rate_hz)
        psd = _resampled_psd(trace, response, native_rate_hz, window_samples, (low_hz, high_hz))
        result.append(
            ResampledVelocityPSD(
                psd=psd,
                sample_rate_hz=sample_rate_hz,
                native_rate_hz=float(native_rate_hz),
                start_time_utc=trace.stats.starttime.datetime.replace(tzinfo=UTC),
                trace_id=trace.id,
                sample_count=trace.stats.npts,
                window_samples=window_samples,
                response_source=source,
                resampling=resampling,
            )
        )
    return tuple(result)
