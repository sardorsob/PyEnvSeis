"""Offline MiniSEED and StationXML checks using synthetic velocity."""

import builtins
from datetime import UTC, datetime
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import pytest

from fluvialseis import read_velocity_segments
from fluvialseis.miniseed import VelocityProvenance, read_velocity_mseed

_SAMPLE_RATE = 100.0
_GAIN = 1e8
_PRE_FILT = (1.0, 2.0, 15.0, 25.0)


def test_helpful_optional_dependency_error(monkeypatch):
    import_module = builtins.__import__

    def without_obspy(name, *args, **kwargs):
        if name == "obspy":
            raise ModuleNotFoundError("No module named 'obspy'")
        return import_module(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_obspy)
    with pytest.raises(ImportError, match=r"fluvialseis\[miniseed\]"):
        read_velocity_mseed("unused.mseed", units="m/s")


@pytest.fixture
def trace():
    obspy = pytest.importorskip("obspy")
    return obspy.Trace(
        data=np.arange(1_000, dtype=np.int32),
        header={
            "network": "XX",
            "station": "1234",
            "location": "",
            "channel": "GPZ",
            "sampling_rate": _SAMPLE_RATE,
            "starttime": obspy.UTCDateTime("2024-07-26T12:00:00.123456Z"),
        },
    )


@pytest.fixture
def mseed(trace, tmp_path):
    path = tmp_path / "trace.mseed"
    trace.write(str(path), format="MSEED")
    return path


@pytest.fixture
def inventory(trace):
    from obspy.core.inventory import Channel, Inventory, Network, Response, Station

    channel = Channel(
        code=trace.stats.channel,
        location_code=trace.stats.location,
        latitude=0,
        longitude=0,
        elevation=0,
        depth=0,
        sample_rate=_SAMPLE_RATE,
        start_date=trace.stats.starttime - 10,
        end_date=trace.stats.endtime + 100,
        response=Response.from_paz([], [], _GAIN, output_units="COUNTS"),
    )
    station = Station(code=trace.stats.station, latitude=0, longitude=0, elevation=0)
    station.channels.append(channel)
    return Inventory([Network(code=trace.stats.network, stations=[station])], "synthetic")


@pytest.mark.parametrize(
    ("units", "scale", "method"), [("m/s", 1.0, "identity"), ("um/s", 1e-6, "scale")]
)
def test_declared_velocity_units(mseed, trace, units, scale, method):
    result = read_velocity_mseed(mseed, units=units)
    np.testing.assert_array_equal(result.samples_m_s, trace.data * scale)
    assert result.samples_m_s.dtype == np.float64
    assert result.sample_rate_hz == _SAMPLE_RATE
    assert result.trace_id == "XX.1234..GPZ"
    assert result.start_time_utc == datetime(2024, 7, 26, 12, microsecond=123456, tzinfo=UTC)
    assert result.provenance == VelocityProvenance(units, method, scale_factor=scale)


@pytest.mark.parametrize("from_xml", [False, True])
def test_counts_recover_known_tone(trace, inventory, tmp_path, from_xml):
    velocity_m_s = 2e-4 * np.sin(2 * np.pi * 5 * np.arange(8_000) / _SAMPLE_RATE)
    trace.data = np.rint(velocity_m_s * _GAIN).astype(np.int32)
    mseed = tmp_path / "counts.mseed"
    trace.write(str(mseed), format="MSEED")
    metadata = inventory
    source = "Inventory"
    if from_xml:
        metadata = tmp_path / "station.xml"
        inventory.write(str(metadata), format="STATIONXML", validate=True)
        source = str(metadata)

    result = read_velocity_mseed(mseed, units="counts", inventory=metadata, pre_filt=_PRE_FILT)
    assert result.samples_m_s.shape == velocity_m_s.shape
    assert result.sample_rate_hz == _SAMPLE_RATE
    np.testing.assert_allclose(
        result.samples_m_s[1000:-1000], velocity_m_s[1000:-1000], rtol=0, atol=1e-8
    )
    assert result.provenance == VelocityProvenance(
        "counts", "remove_response", pre_filt=_PRE_FILT, response_source=source
    )
    assert result.start_time_utc.timestamp() == pytest.approx(float(trace.stats.starttime))


@pytest.mark.parametrize(
    ("units", "options", "message"),
    [
        ("auto", {}, "units must be"),
        ("counts", {}, "require a matching Inventory"),
        ("m/s", {"inventory": "station.xml"}, "only valid for counts"),
        ("um/s", {"pre_filt": _PRE_FILT}, "only valid for counts"),
    ],
)
def test_ambiguous_units_or_calibration(units, options, message):
    with pytest.raises(ValueError, match=message):
        read_velocity_mseed("unused.mseed", units=units, **options)


@pytest.mark.parametrize(
    "pre_filt",
    [
        None,
        (1, 2, 3),
        (0, 2, 3, 4),
        (True, 2, 3, 4),
        (1, 3, 2, 4),
        (1, 2, 2, 4),
        (1, 2, 3, 50),
        (1, 2, 3, np.inf),
        (1, 2, "3", 4),
    ],
)
def test_invalid_pre_filter(mseed, inventory, pre_filt):
    with pytest.raises(ValueError, match="pre_filt corners"):
        read_velocity_mseed(mseed, units="counts", inventory=inventory, pre_filt=pre_filt)


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("wrong_location", "matching response epoch"),
        ("wrong_rate", "sample rate differs"),
        ("late_start", "cover the entire trace"),
        ("early_end", "cover the entire trace"),
        ("partial_overlap", "unambiguous matching response epoch"),
        ("missing_response", "no instrument response"),
        ("non_motion", "from ground motion to counts"),
        ("conflicting_response", "sensitivity conflicts with response stages"),
        ("malformed_response", "could not remove instrument response"),
    ],
)
def test_response_must_match_entire_trace(mseed, trace, inventory, defect, message):
    station = inventory[0][0]
    channel = station[0]
    if defect == "wrong_location":
        channel.location_code = "10"
    elif defect == "wrong_rate":
        channel.sample_rate = 101
    elif defect == "late_start":
        channel.start_date = trace.stats.starttime + 0.01
    elif defect == "early_end":
        station.end_date = trace.stats.endtime - 0.01
    elif defect == "partial_overlap":
        duplicate = channel.copy()
        duplicate.start_date = trace.stats.endtime - 1
        station.channels.append(duplicate)
    elif defect == "missing_response":
        channel.response = None
    elif defect == "non_motion":
        channel.response.instrument_sensitivity.input_units = "PA"
    elif defect == "conflicting_response":
        channel.response.instrument_sensitivity.value *= 10
    elif defect == "malformed_response":
        channel.response.response_stages.append(channel.response.response_stages[0])
    with pytest.raises(ValueError, match=message):
        read_velocity_mseed(mseed, units="counts", inventory=inventory, pre_filt=_PRE_FILT)


@pytest.mark.parametrize("defect", ["gap", "overlap", "second_channel"])
def test_discontinuous_or_multiple_traces(trace, tmp_path, defect):
    from obspy import Stream

    later = trace.copy()
    later.stats.starttime = trace.stats.endtime + trace.stats.delta
    if defect == "gap":
        later.stats.starttime += trace.stats.delta
    elif defect == "overlap":
        later.stats.starttime -= trace.stats.delta
    else:
        later.stats.channel = "GPN"
    path = tmp_path / "segments.mseed"
    Stream([trace, later]).write(str(path), format="MSEED")
    with pytest.raises(ValueError, match="exactly one continuous trace"):
        read_velocity_mseed(path, units="m/s")


@pytest.mark.parametrize("missing", [np.nan, np.inf])
def test_nonfinite_samples(trace, tmp_path, missing):
    trace.data = trace.data.astype(np.float32)
    trace.data[10] = missing
    path = tmp_path / "nonfinite.mseed"
    trace.write(str(path), format="MSEED")
    with pytest.raises(ValueError, match="finite samples"):
        read_velocity_mseed(path, units="m/s")


def _write_part(trace, path, samples, start_index):
    part = trace.copy()
    part.data = samples
    part.stats.starttime = trace.stats.starttime + start_index / trace.stats.sampling_rate
    part.write(str(path), format="MSEED")
    return part


def test_single_source_collection(mseed):
    (segment,) = read_velocity_segments(mseed, units="m/s")
    single = read_velocity_mseed(mseed, units="m/s")
    np.testing.assert_array_equal(segment.samples_m_s, single.samples_m_s)
    assert segment.start_time_utc == single.start_time_utc
    assert segment.provenance == single.provenance


def test_collection_joins_orders_and_splits_one_sample_gap(trace, tmp_path):
    folder = tmp_path / "waveforms"
    folder.mkdir()
    samples = trace.data
    first = folder / "z-first.mseed"
    middle = tmp_path / "middle.mseed"
    last = folder / "a-last.MSEED"
    _write_part(trace, first, samples[:300], 0)
    _write_part(trace, middle, samples[300:650], 300)
    last_part = _write_part(trace, last, samples[651:], 651)
    (folder / "README.txt").write_text("metadata")
    (folder / "subfolder").mkdir()
    (folder / "subfolder" / "unrelated.mseed").write_bytes(b"ignored")
    with ZipFile(folder / "source.ZIP", "w", compression=ZIP_DEFLATED) as archive:
        archive.write(middle, "nested/MIDDLE.MSEED")
        archive.write(first, "nested/repeated.mseed")
        archive.writestr("__MACOSX/._middle.mseed", b"junk")
        archive.writestr("nested/notes.txt", b"junk")

    with pytest.warns(UserWarning, match="Skipped 1 byte-identical"):
        early, late = read_velocity_segments(folder, units="um/s")
    np.testing.assert_array_equal(early.samples_m_s, samples[:650] * 1e-6)
    np.testing.assert_array_equal(late.samples_m_s, samples[651:] * 1e-6)
    assert late.start_time_utc == last_part.stats.starttime.datetime.replace(tzinfo=UTC)
    assert early.start_time_utc < late.start_time_utc
    assert sorted(file.name for file in folder.iterdir()) == [
        "README.txt",
        "a-last.MSEED",
        "source.ZIP",
        "subfolder",
        "z-first.mseed",
    ]


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("overlap", "overlapping MiniSEED"),
        ("same_data_different_bytes", "overlapping MiniSEED"),
        ("mixed_id", "same trace ID and sample rate"),
        ("mixed_rate", "same trace ID and sample rate"),
        ("bad_file", "invalid MiniSEED source"),
    ],
)
def test_collection_rejects_other_overlaps_and_mixed_inputs(
    mseed, trace, tmp_path, defect, message
):
    second = trace.copy()
    if defect == "overlap":
        second.stats.starttime = trace.stats.endtime
    elif defect != "same_data_different_bytes":
        second.stats.starttime = trace.stats.endtime + trace.stats.delta
    if defect == "mixed_id":
        second.stats.station = "5678"
    elif defect == "mixed_rate":
        second.stats.sampling_rate *= 2
    path = tmp_path / "second.mseed"
    if defect == "bad_file":
        path.write_bytes(b"not MiniSEED")
    else:
        second.write(str(path), format="MSEED", reclen=512)
    assert path.read_bytes() != mseed.read_bytes()
    with pytest.raises(ValueError, match=message):
        read_velocity_segments(tmp_path, units="m/s")


def test_collection_corrects_counts_after_join(trace, inventory, tmp_path):
    data = np.rint(2e-4 * _GAIN * np.sin(2 * np.pi * 5 * np.arange(8_000) / _SAMPLE_RATE))
    data = data.astype(np.int32)
    whole = tmp_path / "whole.mseed"
    _write_part(trace, whole, data, 0)
    left = tmp_path / "left.mseed"
    right = tmp_path / "right.mseed"
    _write_part(trace, left, data[:4_000], 0)
    _write_part(trace, right, data[4_000:], 4_000)
    zipped = tmp_path / "waveforms.zip"
    with ZipFile(zipped, "w") as archive:
        archive.write(right, "latter/second.mseed")
        archive.write(left, "earlier/first.mseed")
    options = {"units": "counts", "inventory": inventory, "pre_filt": _PRE_FILT}
    expected = read_velocity_mseed(whole, **options)
    (actual,) = read_velocity_segments(zipped, **options)
    np.testing.assert_array_equal(actual.samples_m_s, expected.samples_m_s)

    # Each file fits one response epoch, but the joined segment spans both.
    channel = inventory[0][0][0]
    later = channel.copy()
    later.start_date = trace.stats.starttime + 40
    channel.end_date = later.start_date - 0.01
    inventory[0][0].channels.append(later)
    with pytest.raises(ValueError, match="one unambiguous matching response epoch"):
        read_velocity_segments(zipped, **options)


def test_collection_checks_timing_against_segment_anchor(trace, tmp_path):
    samples = trace.data[:100]
    for number in range(3):
        part = trace.copy()
        part.data = samples
        part.stats.starttime += number + number * 1e-6
        part.write(str(tmp_path / f"{number}.mseed"), format="MSEED")
    assert [len(trace.samples_m_s) for trace in read_velocity_segments(tmp_path, units="m/s")] == [
        200,
        100,
    ]


def test_collection_rejects_empty_sources_and_local_symlinks(tmp_path):
    with pytest.raises(ValueError, match="no MiniSEED waveforms"):
        read_velocity_segments(tmp_path, units="m/s")
    empty_zip = tmp_path / "empty.zip"
    with ZipFile(empty_zip, "w") as archive:
        archive.writestr("README.txt", b"metadata")
    with pytest.raises(ValueError, match="no MiniSEED waveforms"):
        read_velocity_segments(empty_zip, units="m/s")
    link = tmp_path / "link.mseed"
    try:
        link.symlink_to(empty_zip)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    with pytest.raises(ValueError, match="regular file"):
        read_velocity_segments(tmp_path, units="m/s")


@pytest.mark.parametrize("unsafe", ["../outside.mseed", "/outside.mseed", "link.mseed"])
def test_collection_rejects_unsafe_zip_members(mseed, tmp_path, unsafe):
    zipped = tmp_path / "waveforms.zip"
    with ZipFile(zipped, "w") as archive:
        archive.write(mseed, "normal.mseed")
        bad = ZipInfo(unsafe)
        if unsafe == "link.mseed":
            bad.create_system = 3
            bad.external_attr = 0o120777 << 16
        archive.writestr(bad, mseed.read_bytes())
    with pytest.raises(ValueError, match="unsafe MiniSEED ZIP member"):
        read_velocity_segments(zipped, units="m/s")


def test_collection_checks_uncompressed_zip_size(mseed, tmp_path, monkeypatch):
    from fluvialseis import miniseed

    zipped = tmp_path / "waveforms.zip"
    with ZipFile(zipped, "w", compression=ZIP_DEFLATED) as archive:
        archive.write(mseed, "waveform.mseed")
    monkeypatch.setattr(miniseed, "_MAX_WAVEFORM_BYTES", mseed.stat().st_size - 1)
    with pytest.raises(ValueError, match="waveform size limits"):
        read_velocity_segments(zipped, units="m/s")


def test_collection_checks_zip_metadata_size(tmp_path, monkeypatch):
    from fluvialseis import miniseed

    zipped = tmp_path / "waveforms.zip"
    with ZipFile(zipped, "w") as archive:
        archive.writestr("long-filename-" * 10 + ".txt", b"metadata")
    monkeypatch.setattr(miniseed, "_MAX_ZIP_METADATA_BYTES", 100)
    with pytest.raises(ValueError, match="ZIP metadata exceeds the size limit"):
        read_velocity_segments(zipped, units="m/s")
