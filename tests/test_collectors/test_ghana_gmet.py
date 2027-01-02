"""Offline tests for Ghana's hourly SYNOP precipitation feed (#922)."""

from datetime import datetime, timedelta, timezone
from unittest import TestCase
from unittest.mock import Mock, patch

from aquascope.collectors import GhanaGMetCollector
from aquascope.collectors.base import CollectorError
from aquascope.schemas.water_data import ClimateReading, DataSource

_MIDNIGHT = datetime(2026, 12, 25, tzinfo=timezone.utc)
_STATION = "0-288-0-00001"
_NAME = "total_precipitation_or_total_water_equivalent"


def _feature(hour=0, **changes):
    """A synthetic hour ending at the given offset from midnight."""
    end = _MIDNIGHT + timedelta(hours=hour)
    start = end - timedelta(hours=1)
    props = {
        "name": _NAME,
        "value": 0,
        "units": "kg m-2",
        "wigos_station_identifier": _STATION,
        "reportTime": f"{end:%Y-%m-%dT%H:%M:%SZ}",
        "phenomenonTime": f"{start:%Y-%m-%dT%H:%M:%SZ}/{end:%Y-%m-%dT%H:%M:%SZ}",
    }
    return {
        "type": "Feature",
        "properties": {**props, **changes},
        "geometry": {"type": "Point", "coordinates": [-1.25, 6.5]},
    }


def _page(*rows, total=None):
    return {"type": "FeatureCollection", "features": list(rows), "numberMatched": len(rows) if total is None else total}


class TestGhanaGMet(TestCase):
    def setUp(self) -> None:
        self.client = Mock()
        self.collector = GhanaGMetCollector(client=self.client)

    def test_request_and_mapping(self) -> None:
        self.client.get_json.return_value = _page(_feature(value=5.8))
        rows = self.collector.collect(station_id=_STATION, start_date="2026-12-25", end_date="2026-12-25")
        args, kwargs = self.client.get_json.call_args
        self.assertIn("urn:wmo:md:gh-gmet:core.surface-based-observations.synop/items", args[0])
        self.assertTrue(kwargs["use_cache"])
        self.assertEqual(kwargs["params"], {
            "f": "json",
            "name": _NAME,
            "wigos_station_identifier": _STATION,
            "datetime": "2026-12-25T00:00:00Z/2026-12-25T23:59:59Z",
            "sortby": "reportTime,wigos_station_identifier",
            "limit": 1000,
            "offset": 0,
        })
        (row,) = rows
        self.assertIsInstance(row, ClimateReading)
        self.assertEqual((row.source, row.station_id), (DataSource.GHANA_GMET, _STATION))
        self.assertEqual((row.parameter, row.value, row.unit), ("rainfall_mm", 5.8, "mm"))
        self.assertEqual((row.location.latitude, row.location.longitude), (6.5, -1.25))
        self.assertEqual(row.sample_datetime, _MIDNIGHT)
        self.assertIn("2026-12-24T23:00:00Z/2026-12-25T00:00:00Z", row.remark)

    def test_both_midnights_have_zero_but_belong_to_different_days(self) -> None:
        raw = [_feature(h, value=3 if h == 1 else 0) for h in range(25)]
        rows = self.collector.normalise(raw)
        by_end = [r for r in rows if r.sample_datetime.date() == _MIDNIGHT.date()]
        by_start = [r for r in rows if "phenomenonTime=2026-12-25T" in r.remark]
        self.assertEqual([r.sample_datetime for r in by_end], [_MIDNIGHT + timedelta(hours=h) for h in range(24)])
        self.assertEqual(by_start, rows[1:])
        self.assertEqual(sum(r.value for r in by_end), sum(r.value for r in by_start))

    def test_last_hour_missing_despite_24_reports_on_the_date(self) -> None:
        rows = self.collector.normalise([_feature(h) for h in range(24)])
        self.assertEqual(len(rows), 24)
        self.assertEqual(sum("phenomenonTime=2026-12-25T" in r.remark for r in rows), 23)
        self.assertEqual(rows[-1].sample_datetime.hour, 23)

    def test_all_24_hours_dry_despite_only_23_reports_on_the_date(self) -> None:
        rows = self.collector.normalise([_feature(h) for h in range(1, 25)])
        self.assertEqual([r.value for r in rows], [0.0] * 24)
        self.assertEqual(sum(r.sample_datetime.date() == _MIDNIGHT.date() for r in rows), 23)
        self.assertTrue(all("phenomenonTime=2026-12-25T" in r.remark for r in rows))

    def test_skip_invalid_observations_and_other_durations(self) -> None:
        raw = [
            None, {}, {"properties": None}, _feature(units="m"), _feature(name="wind_speed"),
            _feature(wigos_station_identifier=" "), _feature(reportTime=None), _feature(phenomenonTime="bad"),
            _feature(phenomenonTime="2026-12-24T18:00:00Z/2026-12-25T00:00:00Z"),
            _feature(reportTime="2026-12-25T01:00:00Z"), _feature(reportTime="2026-12-25T00:00:00"),
        ]
        raw.extend(_feature(value=v) for v in (False, None, -1, "", "trace", float("nan"), float("inf")))
        self.assertEqual(self.collector.normalise(raw), [])

    def test_missing_geometry_does_not_lose_rainfall(self) -> None:
        feature = _feature(value=0.5, reportTime="2026-12-25T01:00:00+01:00")
        for geometry in [None, {"type": "Point", "coordinates": [None, 6]}, {"type": "Point", "coordinates": [1, 92]}]:
            (row,) = self.collector.normalise([{**feature, "geometry": geometry}])
            self.assertIsNone(row.location)
            self.assertEqual((row.sample_datetime, row.value), (_MIDNIGHT, 0.5))

    def test_offsets_count_raw_features_including_invalid_and_repeated_hours(self) -> None:
        self.client.get_json.side_effect = [
            _page(_feature(), _feature(1, value=None), total=5),
            _page(_feature(), _feature(wigos_station_identifier="0-288-0-00002"), _feature(2), total=5),
        ]
        rows = self.collector.collect()
        calls = self.client.get_json.call_args_list
        self.assertEqual([c.kwargs["params"]["offset"] for c in calls], [0, 2])
        self.assertEqual([r.sample_datetime.hour for r in rows], [0, 0, 2])
        self.assertNotEqual(rows[0].station_id, rows[1].station_id)

    def test_conflicting_hour_is_not_silently_counted(self) -> None:
        with self.assertRaisesRegex(CollectorError, "Conflicting"):
            self.collector.normalise([_feature(), _feature(value=2)])

    def test_empty_feed_and_open_bounds(self) -> None:
        self.client.get_json.return_value = _page()
        self.assertEqual(self.collector.collect(start_date="2026-12-25"), [])
        self.assertEqual(self.client.get_json.call_args.kwargs["params"]["datetime"], "2026-12-25T00:00:00Z/..")
        self.assertEqual(self.collector.collect(end_date="2026-12-25"), [])
        self.assertEqual(self.client.get_json.call_args.kwargs["params"]["datetime"], "../2026-12-25T23:59:59Z")

    def test_invalid_dates_do_not_request(self) -> None:
        for start in ["2026-12-26", "invalid"]:
            with self.assertRaises(ValueError):
                self.collector.collect(start_date=start, end_date="2026-12-25")
        self.client.get_json.assert_not_called()

    def test_invalid_page_never_becomes_empty_data(self) -> None:
        for payload in (None, [], {}, {"features": {}}, _page(total=1), _page(total="unknown")):
            self.client.get_json.return_value = payload
            with self.assertRaises(CollectorError):
                self.collector.collect()

    def test_changing_count_does_not_mix_snapshots(self) -> None:
        self.client.get_json.side_effect = [_page(_feature(), total=2), _page(_feature(1), total=3)]
        with self.assertRaisesRegex(CollectorError, "changed"):
            self.collector.collect()

    def test_large_count_stops_after_first_page(self) -> None:
        self.client.get_json.return_value = _page(_feature(), total=5001)
        with self.assertRaisesRegex(CollectorError, "page limit"):
            self.collector.collect()
        self.client.get_json.assert_called_once()

    def test_second_page_failure_does_not_return_partial_data(self) -> None:
        cause = RuntimeError("offline")
        self.client.get_json.side_effect = [_page(_feature(), total=2), cause]
        with self.assertRaises(CollectorError) as error:
            self.collector.collect()
        self.assertIs(error.exception.__cause__, cause)
        self.assertEqual(error.exception.source, "ghana_gmet")

    @patch("aquascope.collectors.ghana_gmet._PAGE_SIZE", 1)
    def test_page_limit_without_total(self) -> None:
        self.client.get_json.return_value = {"features": [_feature()]}
        with self.assertRaisesRegex(CollectorError, "page limit"):
            self.collector.collect()
        self.assertEqual(self.client.get_json.call_count, 5)
