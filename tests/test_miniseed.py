"""Offline MiniSEED and StationXML checks using synthetic velocity."""

import builtins
from datetime import UTC, datetime

import numpy as np
import pytest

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
