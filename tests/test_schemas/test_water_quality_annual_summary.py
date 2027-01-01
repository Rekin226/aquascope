"""Tests for WaterQualityAnnualSummary (#346)."""

import pytest
from pydantic import ValidationError

from aquascope.schemas.water_data import (
    DataSource,
    GeoLocation,
    WaterQualityAnnualSummary,
    WaterQualitySample,
)


def _summary(**overrides):
    base = {
        "source": DataSource.BRAZIL_ANA,
        "station_id": "88045000",
        "parameter": "DO",
        "unit": "mg/L",
        "year": 2020,
        "mean": 8.758,
        "min": 4.47,
        "max": 10.53,
    }
    base.update(overrides)
    return WaterQualityAnnualSummary(**base)


def test_basic_summary():
    s = _summary(location=GeoLocation(latitude=-32.5, longitude=-53.3))
    assert (s.year, s.mean, s.min, s.max) == (2020, 8.758, 4.47, 10.53)
    assert s.alt_ids == []
    assert s.location is not None and s.location.datum == "WGS84"


def test_alt_ids_are_not_shared_between_instances():
    a, b = _summary(), _summary()
    a.alt_ids.append("GER69")
    assert b.alt_ids == []


def test_index_parameter_has_no_unit():
    s = _summary(parameter="IQA", unit=None)
    assert s.unit is None


def test_partial_statistics_allowed():
    s = _summary(min=None, max=None)
    assert s.mean == 8.758 and s.min is None and s.max is None


def test_requires_at_least_one_statistic():
    with pytest.raises(ValidationError):
        _summary(mean=None, min=None, max=None)


def test_requires_year():
    with pytest.raises(ValidationError):
        WaterQualityAnnualSummary(source=DataSource.BRAZIL_ANA, station_id="1", parameter="DO", unit="mg/L", mean=1.0)


def test_is_not_a_water_quality_sample():
    """Guards the design: nothing that reads samples may pick this up."""
    s = _summary()
    assert not isinstance(s, WaterQualitySample)
    assert not hasattr(s, "sample_datetime")
    assert not hasattr(s, "value")
