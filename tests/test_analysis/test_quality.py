"""Tests for the data quality assessment module."""

import numpy as np
import pandas as pd
import pytest

from aquascope.analysis.quality import (
    QualityReport,
    assess_quality,
    preprocess,
    print_quality_report,
)
from aquascope.schemas.water_data import Quality


def _make_df(
    n_rows: int = 100,
    add_dupes: bool = False,
    add_nulls: bool = False,
    add_quality: bool = False,
) -> pd.DataFrame:
    """Create a sample DataFrame for quality testing."""
    rng = np.random.default_rng(42)
    stations = [f"ST{i:03d}" for i in range(5)]
    params = ["DO", "BOD5", "COD", "NH3-N", "SS"]
    # Mix enum members (not bare strings) so assess_quality must normalize
    # via ``.value`` rather than ``str(Quality.APPROVED)``.
    quality_cycle = (
        Quality.APPROVED,
        Quality.PROVISIONAL,
        Quality.SUSPECT,
        Quality.ESTIMATED,
        Quality.UNKNOWN,
    )
    rows = []
    for i in range(n_rows):
        val = round(rng.normal(5.0, 2.0), 2)
        row = {
            "source": "taiwan_moenv",
            "station_id": stations[i % 5],
            "parameter": params[i % 5],
            "value": val if not add_nulls or i % 10 != 0 else None,
            "unit": "mg/L",
            "sample_datetime": f"2024-{(i % 12) + 1:02d}-{(i % 28) + 1:02d}T10:00:00",
        }
        if add_quality:
            row["quality"] = quality_cycle[i % len(quality_cycle)]
        rows.append(row)
    df = pd.DataFrame(rows)
    if add_dupes:
        df = pd.concat([df, df.head(5)], ignore_index=True)
    return df


class TestQualityAssessment:
    def test_assess_returns_report(self):
        df = _make_df()
        report = assess_quality(df)
        assert isinstance(report, QualityReport)
        assert report.n_records == 100

    def test_detects_duplicates(self):
        df = _make_df(add_dupes=True)
        report = assess_quality(df)
        assert report.n_duplicates > 0

    def test_no_duplicates_when_clean(self):
        df = _make_df()
        report = assess_quality(df)
        assert report.n_duplicates == 0

    def test_detects_nulls(self):
        df = _make_df(add_nulls=True)
        report = assess_quality(df)
        assert "value" in report.null_counts

    def test_completeness_below_100_with_nulls(self):
        df = _make_df(add_nulls=True)
        report = assess_quality(df)
        assert report.completeness_pct < 100.0

    def test_recommended_steps(self):
        df = _make_df(add_dupes=True, add_nulls=True)
        report = assess_quality(df)
        assert "remove_duplicates" in report.recommended_steps

    def test_print_quality_report(self):
        df = _make_df()
        report = assess_quality(df)
        text = print_quality_report(report)
        assert "AquaScope" in text
        assert "Total records" in text

    def test_largest_gaps_keep_their_dates_and_include_late_outages(self):
        dates = pd.date_range("2020-01-01", "2020-02-19")
        for start, count in [("2020-01-04", 6), ("2020-01-13", 6), ("2020-01-22", 6), ("2020-02-01", 15)]:
            dates = dates.difference(pd.date_range(start, periods=count))
        df = pd.DataFrame({"station_id": "S", "reading_datetime": dates[::-1]})
        report = assess_quality(df)
        assert report.temporal_gaps == [
            {"station": "S", "gap_start": "2020-01-31", "gap_days": 16},
            {"station": "S", "gap_start": "2020-01-03", "gap_days": 7},
            {"station": "S", "gap_start": "2020-01-12", "gap_days": 7},
        ]
        assert "16 days between readings" in print_quality_report(report)

    def test_observation_times_set_the_cadence_for_a_multi_parameter_station(self):
        dates = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-10", "2020-01-11"])
        df = pd.DataFrame({"station_id": "S", "sample_datetime": dates})
        # Loading multiple parameters often also leaves repeated DataFrame index labels.
        samples = pd.concat([df.assign(parameter="discharge"), df.assign(parameter="water_level")])
        assert assess_quality(samples).temporal_gaps == [
            {"station": "S", "gap_start": "2020-01-03", "gap_days": 7},
        ]

    @pytest.mark.parametrize("frequency", ["h", "15min"])
    def test_subdaily_stations_report_multiday_gaps(self, frequency):
        before = pd.date_range("2020-01-01", periods=24, freq=frequency)
        after = pd.date_range(before[-1] + pd.Timedelta(days=11), periods=24, freq=frequency)
        df = pd.DataFrame({"station_id": "S", "reading_datetime": before.append(after)})

        report = assess_quality(df)

        assert report.temporal_gaps == [
            {"station": "S", "gap_start": "2020-01-01", "gap_days": 11},
        ]
        assert "11 days between readings" in print_quality_report(report)

    def test_subdaily_gap_of_one_day_is_reported(self):
        dates = pd.to_datetime(["2020-01-01 00:00", "2020-01-01 01:00", "2020-01-02 01:00",
                                "2020-01-02 02:00"])
        df = pd.DataFrame({"station_id": "S", "sample_datetime": dates})

        assert assess_quality(df).temporal_gaps == [
            {"station": "S", "gap_start": "2020-01-01", "gap_days": 1},
        ]

    def test_subdaily_gaps_do_not_produce_zero_day_entries(self):
        dates = pd.to_datetime(["2020-01-01 00:00", "2020-01-01 01:00", "2020-01-01 12:00",
                                "2020-01-01 13:00"])
        df = pd.DataFrame({"station_id": "S", "reading_datetime": dates})

        assert assess_quality(df).temporal_gaps == []

    def test_repeated_observation_time_does_not_create_a_gap(self):
        df = pd.DataFrame({"station_id": "S", "reading_datetime": ["2020-01-01 00:00"] * 4})

        report = assess_quality(df)

        assert report.n_duplicates == 3
        assert report.temporal_gaps == []


class TestQualityFlagBreakdown:
    def test_counts_and_fractions_when_quality_present(self):
        df = _make_df(n_rows=100, add_quality=True)
        report = assess_quality(df)

        assert report.quality_counts
        assert set(report.quality_counts) <= {
            "approved",
            "provisional",
            "estimated",
            "suspect",
            "unknown",
        }
        assert "Quality." not in "".join(report.quality_counts)
        assert report.quality_counts.get("provisional", 0) > 0
        assert report.quality_counts.get("suspect", 0) > 0
        assert 0 < report.provisional_fraction < 1
        assert 0 < report.suspect_fraction < 1

    def test_defaults_when_quality_column_absent(self):
        df = _make_df()
        report = assess_quality(df)
        assert report.quality_counts == {}
        assert report.provisional_fraction == 0.0
        assert report.suspect_fraction == 0.0

    def test_print_includes_quality_flags(self):
        df = _make_df(n_rows=100, add_quality=True)
        report = assess_quality(df)
        text = print_quality_report(report)
        assert "Quality Flags" in text
        assert "provisional" in text
        assert "suspect" in text


class TestPreprocessing:
    @pytest.mark.parametrize("index_kind", ["named", "multi"])
    def test_normalize_preserves_missing_values_within_each_parameter(self, index_kind):
        values = ["5", "5", None, "invalid", "7", None, "1", "3", None, None, None, "9"]
        df = pd.DataFrame({"parameter": ["constant"] * 4 + ["singleton"] * 2 + ["varying"] * 3
                                       + ["empty"] * 2 + [None], "value": values},
                          index=pd.Index([f"row-{i % 3}" for i in range(len(values))], name="sample"))
        if index_kind == "multi":
            df.index = pd.MultiIndex.from_arrays([["batch"] * len(df), df.index], names=["batch", "sample"])
        original = df.copy()
        expected_values = pd.Series([5.0, 5.0, np.nan, np.nan, 7.0, np.nan, 1.0, 3.0, np.nan,
                                     np.nan, np.nan, 9.0], index=df.index, name="value")
        expected_normalized = pd.Series([0.0, 0.0, np.nan, np.nan, 0.0, np.nan, -1 / np.sqrt(2),
                                         1 / np.sqrt(2), np.nan, np.nan, np.nan, np.nan],
                                        index=df.index, name="value_normalized")

        cleaned = preprocess(df, steps=["normalize"])

        pd.testing.assert_series_equal(cleaned["value"], expected_values)
        pd.testing.assert_series_equal(cleaned["value_normalized"], expected_normalized)
        pd.testing.assert_frame_equal(df, original)

    @pytest.mark.parametrize("dtype", ["Float64", "Int64"])
    def test_normalize_keeps_an_all_missing_nullable_group_missing(self, dtype):
        df = pd.DataFrame({"parameter": "DO", "value": pd.array([pd.NA] * 3, dtype=dtype)},
                          index=pd.Index(["a", "a", "b"], name="sample"))
        original = df.copy()

        cleaned = preprocess(df, steps=["normalize"])

        assert cleaned["value_normalized"].isna().all()
        pd.testing.assert_series_equal(cleaned["value"], original["value"])
        pd.testing.assert_index_equal(cleaned.index, original.index)
        pd.testing.assert_frame_equal(df, original)

    @pytest.mark.parametrize("index_kind", ["named", "multi"])
    def test_fill_missing_preserves_values_without_group_keys(self, index_kind):
        df = pd.DataFrame({
            "station_id": ["S", "S", "S", None, "S", None, "S", "EMPTY"],
            "parameter": ["DO", "DO", "DO", "DO", None, "DO", None, "DO"],
            "value": ["1", "3", None, "5", "7", None, "invalid", None],
        }, index=pd.Index(["a", "a", "c", "b", "c", "b", "e", "e"], name="sample"))
        if index_kind == "multi":
            df.index = pd.MultiIndex.from_arrays([["batch"] * len(df), df.index], names=["batch", "sample"])
        original = df.copy()
        expected = df.assign(value=[1.0, 3.0, 2.0, 5.0, 7.0, np.nan, np.nan, np.nan])

        cleaned = preprocess(df, steps=["fill_missing"])

        pd.testing.assert_frame_equal(cleaned, expected)
        pd.testing.assert_frame_equal(df, original)

    @pytest.mark.parametrize("steps", [None, ["remove_outliers"]], ids=["default", "outliers-only"])
    @pytest.mark.parametrize("index_kind", ["integer", "named", "multi"])
    def test_outlier_removal_preserves_other_rows_with_the_same_index(self, steps, index_kind):
        dates = pd.date_range("2020-01-01", periods=11)
        df = pd.concat([
            pd.DataFrame({"station_id": "S", "reading_datetime": dates, "parameter": "DO",
                          "value": [1.0] * 10 + [100.0]}),
            pd.DataFrame({"station_id": "S", "reading_datetime": dates, "parameter": "BOD5", "value": 2.0}),
        ])
        if index_kind == "named":
            df.index = pd.Index([f"row-{i}" for i in range(11)] * 2, name="sample")
        elif index_kind == "multi":
            df.index = pd.MultiIndex.from_arrays([["batch"] * len(df), df.index], names=["batch", "sample"])
        original = df.copy()
        expected = df.iloc[np.arange(len(df)) != 10]

        cleaned = preprocess(df, steps=steps)

        pd.testing.assert_frame_equal(cleaned, expected)
        pd.testing.assert_frame_equal(df, original)

    def test_outlier_removal_keeps_missing_values_and_ungrouped_rows(self):
        df = pd.DataFrame({"parameter": ["DO"] * 13 + [None],
                           "value": [1.0] * 10 + [100.0, "invalid", None, 999.0]},
                          index=pd.Index([0] * 14, name="sample"))
        expected = pd.DataFrame({"parameter": ["DO"] * 12 + [None],
                                 "value": [1.0] * 10 + [np.nan, np.nan, 999.0]},
                                index=pd.Index([0] * 13, name="sample"))

        cleaned = preprocess(df, steps=["remove_outliers"])

        pd.testing.assert_frame_equal(cleaned, expected)

    def test_outlier_removal_keeps_nullable_numeric_missing_values(self):
        df = pd.DataFrame({"parameter": "DO", "value": pd.array([1.0] * 10 + [100.0, pd.NA], dtype="Float64")},
                          index=pd.Index([0] * 12, name="sample"))
        expected = df.iloc[np.arange(len(df)) != 10]

        cleaned = preprocess(df, steps=["remove_outliers"])

        pd.testing.assert_frame_equal(cleaned, expected)

    @pytest.mark.parametrize("datetime_column", ["reading_datetime", "sample_datetime"])
    @pytest.mark.parametrize("timezone_aware", [False, True], ids=["naive", "utc"])
    def test_resample_daily_without_group_columns(self, datetime_column, timezone_aware):
        dates = ["2020-01-01 00:00", "2020-01-01 12:00", "2020-01-02 00:00"]
        if timezone_aware:
            dates = pd.to_datetime(dates, utc=True)
        df = pd.DataFrame({datetime_column: dates, "value": [1.0, 3.0, 9.0]}, index=["a", "b", "c"])
        original = df.copy()
        expected = pd.DataFrame({datetime_column: pd.to_datetime(["2020-01-01", "2020-01-02"], utc=timezone_aware),
                                 "value": [2.0, 9.0]})

        cleaned = preprocess(df, steps=["resample_daily"])

        pd.testing.assert_frame_equal(cleaned, expected)
        pd.testing.assert_frame_equal(df, original)

    @pytest.mark.parametrize("group_columns", [["station_id"], ["parameter"], ["station_id", "parameter"]])
    def test_resample_daily_keeps_existing_groups_separate(self, group_columns):
        dates = ["2020-01-01 00:00", "2020-01-01 12:00", "2020-01-02 00:00"]
        df = pd.DataFrame({"sample_datetime": dates * 2, "value": [1.0, 3.0, 9.0, 10.0, 30.0, 90.0],
                           **{col: ["first"] * 3 + ["second"] * 3 for col in group_columns}})
        expected = pd.DataFrame({**{col: ["first"] * 2 + ["second"] * 2 for col in group_columns},
                                 "sample_datetime": pd.to_datetime(["2020-01-01", "2020-01-02"] * 2),
                                 "value": [2.0, 9.0, 20.0, 90.0]})

        cleaned = preprocess(df, steps=["resample_daily"])

        pd.testing.assert_frame_equal(cleaned, expected)

    def test_resample_daily_without_groups_accepts_an_empty_table(self):
        df = pd.DataFrame({"reading_datetime": pd.Series(dtype="datetime64[ns]"),
                           "value": pd.Series(dtype=float)})

        pd.testing.assert_frame_equal(preprocess(df, steps=["resample_daily"]), df)

    def test_resample_daily_without_groups_omits_invalid_dates(self):
        df = pd.DataFrame({"reading_datetime": ["2020-01-01 00:00", "invalid", "2020-01-01 12:00"],
                           "value": [1.0, 99.0, 3.0]})
        expected = pd.DataFrame({"reading_datetime": pd.to_datetime(["2020-01-01"]), "value": [2.0]})

        pd.testing.assert_frame_equal(preprocess(df, steps=["resample_daily"]), expected)

    def test_remove_duplicates(self):
        df = _make_df(add_dupes=True)
        cleaned = preprocess(df, steps=["remove_duplicates"])
        assert len(cleaned) < len(df)

    def test_fill_missing(self):
        df = _make_df(add_nulls=True)
        assert df["value"].isna().sum() > 0
        cleaned = preprocess(df, steps=["fill_missing"])
        assert cleaned["value"].isna().sum() < df["value"].isna().sum()

    def test_default_steps(self):
        df = _make_df(add_dupes=True, add_nulls=True)
        cleaned = preprocess(df)
        assert len(cleaned) <= len(df)

    def test_normalize_adds_column(self):
        df = _make_df()
        result = preprocess(df, steps=["normalize"])
        assert "value_normalized" in result.columns
