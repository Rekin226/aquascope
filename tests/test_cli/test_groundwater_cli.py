"""Tests for the groundwater CLI command, focusing on p-value formatting."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import pytest

from aquascope import cli
from aquascope.groundwater.wells import WellTrendResult


def test_groundwater_trend_cli_formats_tiny_p_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
):
    """Verify that a tiny p-value (< 0.001) in well trend CLI outputs '< 0.001' rather than '0.0000'."""
    csv_file = tmp_path / "well_levels.csv"
    csv_file.write_text("datetime,water_level\n2020-01-01,10.5\n2020-01-02,10.4\n2020-01-03,10.3\n", encoding="utf-8")

    fake_result = WellTrendResult(
        trend="decreasing",
        slope=-0.1,
        intercept=10.5,
        z_statistic=-3.5,
        p_value=1e-12,
        method="mann_kendall",
    )

    with mock.patch("aquascope.groundwater.wells.trend_detection", return_value=fake_result):
        monkeypatch.setattr(sys, "argv", ["aquascope", "groundwater", "--file", str(csv_file), "--analysis", "trend"])
        cli.main()

    captured = capsys.readouterr()
    assert "Well Trend Analysis (Mann-Kendall)" in captured.out
    assert "Trend: decreasing" in captured.out
    assert "p-value: < 0.001" in captured.out
    assert "0.0000" not in captured.out


def test_groundwater_trend_cli_formats_standard_p_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
):
    """Verify that a moderate p-value (>= 0.001) in well trend CLI outputs rounded 3 decimals."""
    csv_file = tmp_path / "well_levels.csv"
    csv_file.write_text("datetime,water_level\n2020-01-01,10.5\n2020-01-02,10.4\n2020-01-03,10.3\n", encoding="utf-8")

    fake_result = WellTrendResult(
        trend="decreasing",
        slope=-0.05,
        intercept=10.5,
        z_statistic=-1.8,
        p_value=0.0423,
        method="mann_kendall",
    )

    with mock.patch("aquascope.groundwater.wells.trend_detection", return_value=fake_result):
        monkeypatch.setattr(sys, "argv", ["aquascope", "groundwater", "--file", str(csv_file), "--analysis", "trend"])
        cli.main()

    captured = capsys.readouterr()
    assert "Well Trend Analysis (Mann-Kendall)" in captured.out
    assert "p-value: 0.042" in captured.out

def test_groundwater_recharge_cli_uses_csv_dates_and_specific_yield(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
):
    """Regression: use real CSV dates rather than nanosecond RangeIndex dates."""
    import numpy as np
    import pandas as pd

    from aquascope.groundwater.recharge import water_table_fluctuation

    dates = pd.date_range("2018-01-01", "2022-12-31", freq="D")
    change = np.full(len(dates), -1.5 / 365)
    for k in range(5):
        for day in (290, 320, 350):
            i = k * 365 + day
            change[i:i + 3] += 0.5 / 3
    levels = pd.Series(10 + np.cumsum(change), index=dates)
    csv_file = tmp_path / "well_level.csv"
    levels.rename("water_level").rename_axis("datetime").to_csv(csv_file)

    expected = water_table_fluctuation(levels, specific_yield=0.1).value_mm_per_year
    monkeypatch.setattr(sys, "argv", [
        "aquascope", "groundwater", "--analysis", "recharge-wtf",
        "--file", str(csv_file), "--specific-yield", "0.1",
    ])
    cli.main()
    output = capsys.readouterr().out
    assert "WTF Recharge Estimation (Sy=0.1)" in output
    assert f"Recharge: {expected:.1f} mm/year" in output
    assert 140 < expected < 155


def test_groundwater_theis_cli_matches_python(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
):
    """Theis CLI must accept parameters without requiring an unrelated CSV."""
    from aquascope.groundwater.aquifer import theis_drawdown

    monkeypatch.setattr(sys, "argv", [
        "aquascope", "groundwater", "--analysis", "theis",
        "--transmissivity", "500", "--storativity", "0.001",
        "--pumping-rate", "2000", "--distance", "100",
    ])
    cli.main()
    output = capsys.readouterr().out
    expected = float(theis_drawdown(500, 0.001, 2000, 100, 1.0)[0])
    assert "Theis Drawdown (T=500.0, S=0.001, Q=2000.0, r=100.0)" in output
    assert f"{1.0:12.2f}  {expected:12.4f}" in output


def test_groundwater_rejects_missing_dates(tmp_path: Path):
    """Missing dates should not silently become epoch-nanosecond timestamps."""
    csv_file = tmp_path / "missing_date.csv"
    csv_file.write_text("datetime,water_level\n,10.5\n2020-01-02,10.4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing dates"):
        cli._load_groundwater_levels(str(csv_file))
