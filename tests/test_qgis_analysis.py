"""Tests for optional QGIS hydrological analysis helpers."""

import gzip
from datetime import date, timedelta

import pandas as pd
import pytest

from integrations.qgis.aquascope_gauges.analysis import (
    AnalysisError,
    AnalysisUnavailableError,
    analysis_available,
    explorer_station_url,
    fetch_observations,
    load_analysis_series,
    observation_url,
    parse_number_list,
    parse_observations,
    records_to_series,
    run_flood_frequency,
    run_flow_duration,
    run_trend_analysis,
    unavailable_message,
    write_svg_plot,
)


def _daily_discharge(years=12, start=date(2000, 10, 1)):
    records = []
    day = start
    end = date(start.year + years, start.month, start.day)
    value = 10.0
    while day < end:
        seasonal = 8.0 + 6.0 * ((day.timetuple().tm_yday % 365) / 365)
        peak = 40.0 if day.month == 3 and day.day == 15 else 0.0
        records.append({"date": day, "value": value + seasonal + peak + (day.year - start.year)})
        day += timedelta(days=1)
        value += 0.002
    return records


def test_analysis_available_when_api_imports():
    assert analysis_available() is True


def test_analysis_unavailable_when_api_missing(monkeypatch):
    import builtins
    import sys

    real_import = builtins.__import__
    monkeypatch.delitem(sys.modules, "aquascope.api", raising=False)

    def fake_import(name, *args, **kwargs):
        if name == "aquascope.api" or name.startswith("aquascope.api."):
            raise ImportError("missing aquascope")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert analysis_available() is False


def test_unavailable_message_links_to_explorer_station():
    message = unavailable_message("usgs", "USGS-01646500")
    assert "aquascope package" in message
    assert "Catalog search still works" in message
    assert explorer_station_url("usgs", "USGS-01646500") in message


def test_observation_url_builds_archive_path():
    url = observation_url("usgs", "USGS-01646500", "discharge")
    assert url.endswith("obs/discharge/usgs/USGS-01646500.csv.gz")


def test_observation_url_sanitizes_station_id():
    url = observation_url("uk_ea", "station/123", "discharge")
    assert url.endswith("obs/discharge/uk_ea/station_123.csv.gz")


def test_observation_url_rejects_missing_station():
    with pytest.raises(AnalysisError, match="station ID"):
        observation_url("usgs", "", "discharge")


def test_parse_observations_reads_csv_gzip():
    payload = gzip.compress(b"date,value\n2020-01-01,12.5\n2020-01-02,13.0\n")
    records = parse_observations(payload)
    assert records == [
        {"date": date(2020, 1, 1), "value": 12.5},
        {"date": date(2020, 1, 2), "value": 13.0},
    ]


def test_parse_observations_rejects_missing_columns():
    with pytest.raises(AnalysisError, match="date and value"):
        parse_observations(gzip.compress(b"time,flow\n2020-01-01,1\n"))


def test_fetch_observations_handles_missing_archive(monkeypatch):
    from urllib.error import HTTPError

    def fake_urlopen(url, timeout):
        raise HTTPError(url, 404, "missing", {}, None)

    monkeypatch.setattr("integrations.qgis.aquascope_gauges.analysis.urlopen", fake_urlopen)
    with pytest.raises(AnalysisError, match="No daily records"):
        fetch_observations("usgs", "missing", "discharge")


def test_records_to_series_requires_values():
    with pytest.raises(AnalysisError, match="empty"):
        records_to_series([])


def test_load_analysis_series_from_local_csv(tmp_path):
    path = tmp_path / "series.csv"
    path.write_text("date,value\n2020-01-01,4\n2020-01-02,5\n", encoding="utf-8")
    series = load_analysis_series(input_file=str(path))
    assert list(series) == [4.0, 5.0]
    assert isinstance(series.index, pd.DatetimeIndex)


def test_parse_number_list_reads_return_periods():
    assert parse_number_list("2, 10, 100", item_type=int, name="return periods") == [2, 10, 100]


def test_flood_frequency_returns_table_rows():
    series = records_to_series(_daily_discharge())
    result = run_flood_frequency(
        series,
        method="gumbel",
        return_periods="10,100",
        source="usgs",
        station_id="USGS-01646500",
    )
    assert [row["return_period"] for row in result["rows"]] == [10, 100]
    assert all(row["discharge"] > 0 for row in result["rows"])
    assert result["rows"][0]["station_id"] == "USGS-01646500"
    assert result["plot_points"]


def test_flood_frequency_rejects_short_record():
    series = records_to_series(_daily_discharge(years=2))
    with pytest.raises(AnalysisError, match="years"):
        run_flood_frequency(series, method="gev")


def test_flood_frequency_rejects_non_discharge():
    series = records_to_series(_daily_discharge())
    with pytest.raises(AnalysisError, match="discharge"):
        run_flood_frequency(series, variable="water_level")


def test_flow_duration_returns_curve_and_percentiles():
    series = records_to_series(_daily_discharge(years=3))
    result = run_flow_duration(series, percentiles="50,95", source="usgs", station_id="1")
    assert result["rows"]
    assert result["rows"][0]["exceedance"] > 0
    assert 50.0 in result["percentiles"]
    assert result["percentiles"][50.0] >= result["percentiles"][95.0]


def test_trend_analysis_reports_direction_and_slope():
    series = records_to_series(_daily_discharge(years=3))
    result = run_trend_analysis(series, method="original", source="usgs", station_id="1")
    row = result["rows"][0]
    assert row["trend"] in {"increasing", "decreasing", "no trend"}
    assert "slope" in row
    assert row["n_samples"] > 3
    assert "Sen's slope" in result["summary"]


def test_trend_analysis_rejects_unknown_method():
    series = records_to_series(_daily_discharge(years=2))
    with pytest.raises(AnalysisError, match="Unknown trend method"):
        run_trend_analysis(series, method="not-a-method")


def test_run_flood_frequency_requires_aquascope(monkeypatch):
    monkeypatch.setattr(
        "integrations.qgis.aquascope_gauges.analysis.analysis_available",
        lambda: False,
    )
    series = records_to_series(_daily_discharge())
    with pytest.raises(AnalysisUnavailableError, match="Explorer"):
        run_flood_frequency(series)


def test_write_svg_plot(tmp_path):
    path = tmp_path / "fdc.svg"
    write_svg_plot(str(path), "Flow duration curve", [(1.0, 10.0), (50.0, 4.0)], x_label="Exceedance")
    text = path.read_text(encoding="utf-8")
    assert "<svg" in text
    assert "Flow duration curve" in text
