"""Tests for the agriculture module (FAO-56 implementation).

Validates against worked examples from FAO Irrigation & Drainage Paper 56.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from aquascope.agri.crop_water import (
    DEFAULT_STAGE_LENGTHS,
    KC_TABLE,
    KCB_TABLE,
    compute_ke,
    crop_et,
    crop_water_requirement,
    effective_rainfall,
    get_kc,
    get_kcb,
    irrigation_schedule,
)
from aquascope.agri.eto import (
    atmospheric_pressure,
    clear_sky_radiation,
    extraterrestrial_radiation,
    hargreaves,
    net_longwave_radiation,
    net_radiation,
    net_shortwave_radiation,
    penman_monteith_daily,
    psychrometric_constant,
    saturation_vapor_pressure,
    slope_vapor_pressure_curve,
)
from aquascope.agri.water_balance import SoilProperties, SoilWaterBalance
from aquascope.collectors.aquastat import AquastatCollector, parse_csv, resolve_area
from aquascope.collectors.wapor import WaPORCollector
from aquascope.schemas.agriculture import AquastatRecord, ETReference

# ── Helper to build ETo/precip series for crop water tests ──────────────


def _make_daily_series(n_days: int, value: float, start: str = "2024-01-01") -> pd.Series:
    """Create a constant daily series for testing."""
    idx = pd.date_range(start=start, periods=n_days, freq="D")
    return pd.Series([value] * n_days, index=idx)


# =========================================================================
# FAO-56 ET₀ helper functions
# =========================================================================


class TestSaturationVaporPressure:
    def test_at_20c(self):
        """FAO-56 Example 3: e°(20) = 2.338 kPa."""
        assert abs(saturation_vapor_pressure(20.0) - 2.338) < 0.001

    def test_at_35c(self):
        """e°(35) ≈ 5.624 kPa."""
        assert abs(saturation_vapor_pressure(35.0) - 5.624) < 0.01

    def test_at_0c(self):
        """e°(0) ≈ 0.6108 kPa (by definition of the equation)."""
        assert abs(saturation_vapor_pressure(0.0) - 0.6108) < 0.001


class TestSlopeVaporPressureCurve:
    def test_at_20c(self):
        """Slope at 20 °C should be approximately 0.1447 kPa/°C."""
        delta = slope_vapor_pressure_curve(20.0)
        assert abs(delta - 0.1447) < 0.001


class TestAtmosphericPressure:
    def test_at_sea_level(self):
        """P at z=0 should be 101.3 kPa."""
        assert abs(atmospheric_pressure(0.0) - 101.3) < 0.1

    def test_at_1800m(self):
        """FAO-56 Example 2: P at z=1800 → ~81.8 kPa."""
        p = atmospheric_pressure(1800.0)
        assert abs(p - 81.8) < 0.5


class TestPsychrometricConstant:
    def test_at_sea_level(self):
        """FAO-56 Example 2: γ at z=0 → P=101.3 → γ ≈ 0.0674 kPa/°C."""
        gamma = psychrometric_constant(0.0)
        assert abs(gamma - 0.0674) < 0.001

    def test_at_1800m(self):
        """FAO-56 Example 2: γ at z=1800m → ~0.054 kPa/°C."""
        gamma = psychrometric_constant(1800.0)
        assert abs(gamma - 0.054) < 0.002


class TestExtraterrestrialRadiation:
    def test_known_value(self):
        """FAO-56 Example 8: Ra at lat=-22.9° on Sep 3 (DOY 246) ≈ 32.2 MJ/m²/day."""
        ra = extraterrestrial_radiation(-22.9, 246)
        assert abs(ra - 32.2) < 1.5

    def test_positive_value(self):
        """Ra should always be positive for inhabited latitudes."""
        ra = extraterrestrial_radiation(45.0, 172)
        assert ra > 0

    def test_polar_day_and_polar_night(self):
        """High latitudes clamp sunset hour angle instead of raising math domain error."""
        # Tromso (69.6 N): midnight sun at June solstice (~41.3 MJ/m2/day, FAO-56 Table 2.6), polar night in December
        ra_summer = extraterrestrial_radiation(69.6, 172)
        ra_winter = extraterrestrial_radiation(69.6, 355)
        assert 40.0 < ra_summer < 43.0
        assert ra_winter == 0.0

        # Southern hemisphere polar night (June) and midnight sun (December)
        assert extraterrestrial_radiation(-69.6, 172) == 0.0
        assert extraterrestrial_radiation(-69.6, 355) > 40.0

        # Exact poles stay finite and non-negative
        assert extraterrestrial_radiation(90.0, 172) > 40.0
        assert extraterrestrial_radiation(90.0, 355) == 0.0
        assert extraterrestrial_radiation(-90.0, 172) == 0.0
        assert extraterrestrial_radiation(-90.0, 355) > 40.0


class TestClearSkyRadiation:
    def test_basic(self):
        """Rso at sea level should be 0.75 × Ra."""
        ra = 30.0
        rso = clear_sky_radiation(ra, 0.0)
        assert abs(rso - 0.75 * ra) < 0.01


class TestNetShortwaveRadiation:
    def test_default_albedo(self):
        """Rns = (1 - 0.23) × Rs."""
        rns = net_shortwave_radiation(20.0)
        assert abs(rns - 0.77 * 20.0) < 0.01


class TestNetLongwaveRadiation:
    def test_positive(self):
        """Net longwave radiation should be positive (outgoing)."""
        rnl = net_longwave_radiation(20.0, 30.0, 2.0, 18.0, 22.0)
        assert rnl > 0

    def test_heavy_cloud_stays_outgoing(self):
        """Rnl stays an outgoing flux down to total overcast.

        Rs/Rso is bounded to 0.3-1.0 (ASCE-EWRI 2005, Eq. 18). Unbounded, the
        cloudiness factor (1.35 Rs/Rso - 0.35) turns negative below Rs/Rso =
        0.26 and Rnl becomes a net longwave gain, which leaves Rn > 0 with no
        incoming shortwave radiation at all.
        """
        rso = 26.53  # clear-sky radiation, Bangkok in October (FAO-56 Example 18)
        for rs in (0.0, 2.0, 4.0, 6.0, 8.0, 15.0, rso):
            assert net_longwave_radiation(25.6, 34.8, 2.0, rs, rso) >= 0.0

        assert net_radiation(0.0, rso, 25.6, 34.8, 2.0, 2.0) <= 0.0


class TestNetRadiation:
    def test_basic(self):
        """Rn = Rns - Rnl; should be positive for daytime conditions."""
        rn = net_radiation(20.0, 22.0, 15.0, 30.0, 2.0, 100.0)
        assert rn > 0


# =========================================================================
# Full Penman-Monteith ET₀
# =========================================================================


class TestPenmanMonteith:
    def test_fao56_example18(self):
        """FAO-56 Example 18: Bangkok, Thailand.

        T_min=25.6, T_max=34.8, RH_min=63, RH_max=84,
        u2=2.0, Rs=22.0, lat=13.73, elev=2, DOY=274.
        Expected ET₀ ≈ 5.0 mm/day (within ±0.5).
        """
        eto = penman_monteith_daily(
            t_min=25.6,
            t_max=34.8,
            rh_min=63.0,
            rh_max=84.0,
            u2=2.0,
            rs=22.0,
            latitude=13.73,
            elevation=2.0,
            doy=274,
        )
        assert abs(eto - 5.0) < 0.5

    def test_non_negative(self):
        """ET₀ should never be negative."""
        eto = penman_monteith_daily(
            t_min=5.0,
            t_max=10.0,
            rh_min=80.0,
            rh_max=95.0,
            u2=0.5,
            rs=5.0,
            latitude=50.0,
            elevation=100.0,
            doy=15,
        )
        assert eto >= 0.0

    def test_polar_latitude_midnight_sun_and_polar_night(self):
        """Penman-Monteith works above the Arctic Circle in summer and winter."""
        eto_summer = penman_monteith_daily(
            t_min=8.0,
            t_max=16.0,
            rh_min=55.0,
            rh_max=85.0,
            u2=2.0,
            rs=20.0,
            latitude=69.6,
            elevation=10.0,
            doy=172,
        )
        eto_winter = penman_monteith_daily(
            t_min=-6.0,
            t_max=-2.0,
            rh_min=75.0,
            rh_max=90.0,
            u2=2.0,
            rs=0.0,
            latitude=69.6,
            elevation=10.0,
            doy=355,
        )
        assert np.isfinite(eto_summer) and eto_summer > 0.0
        assert np.isfinite(eto_winter) and eto_winter >= 0.0


# =========================================================================
# Hargreaves
# =========================================================================


class TestHargreaves:
    def test_basic(self):
        """Hargreaves should give reasonable ET₀ (2–10 mm/day for tropics)."""
        ra = extraterrestrial_radiation(10.0, 180)
        eto = hargreaves(24.0, 34.0, ra)
        assert 2.0 < eto < 10.0

    def test_zero_temp_range(self):
        """Zero temperature range → zero ET₀."""
        eto = hargreaves(25.0, 25.0, 30.0)
        assert eto == 0.0

    def test_cold_day_is_non_negative(self):
        """Cold-weather extrapolation should not return a negative ET₀."""
        ra = extraterrestrial_radiation(64.8, 60)
        assert ra > 0.0
        assert hargreaves(-26.0, -14.0, ra) == 0.0


# =========================================================================
# Crop coefficients and water requirements
# =========================================================================


class TestKcTable:
    def test_known_crops_exist(self):
        """All 20 crops should be in KC_TABLE."""
        assert len(KC_TABLE) >= 20

    def test_get_kc_maize_mid(self):
        """Kc for maize mid-season = 1.20."""
        kc = get_kc("maize", "mid")
        assert kc == 1.20

    def test_get_kc_all_stages(self):
        """get_kc without stage returns a dict."""
        result = get_kc("wheat_winter")
        assert isinstance(result, dict)
        assert "initial" in result
        assert "mid" in result
        assert "late" in result

    def test_get_kc_unknown_crop(self):
        """Raises ValueError for unknown crop."""
        with pytest.raises(ValueError, match="Unknown crop"):
            get_kc("unicorn_grass")


class TestCropEt:
    def test_basic(self):
        """ETc = Kc × ET₀."""
        assert abs(crop_et(5.0, 1.2) - 6.0) < 0.001


class TestCropWaterRequirement:
    def test_maize_growing_season(self):
        """Full growing season CWR for maize returns a DataFrame."""
        n_days = sum(DEFAULT_STAGE_LENGTHS["maize"].values())
        eto = _make_daily_series(n_days + 30, 5.0)
        df = crop_water_requirement(eto, "maize", date(2024, 1, 1))
        assert len(df) == n_days
        assert "stage" in df.columns
        assert "kc" in df.columns
        assert "etc" in df.columns

    def test_stages_cover_full_season(self):
        """All days should be assigned a stage."""
        n_days = sum(DEFAULT_STAGE_LENGTHS["maize"].values())
        eto = _make_daily_series(n_days + 30, 5.0)
        df = crop_water_requirement(eto, "maize", date(2024, 1, 1))
        stages = set(df["stage"].unique())
        assert stages == {"initial", "development", "mid", "late"}

    def test_unknown_crop_raises(self):
        """Unknown crop without stage_lengths should raise."""
        eto = _make_daily_series(30, 5.0)
        with pytest.raises(ValueError):
            crop_water_requirement(eto, "unicorn_grass", date(2024, 1, 1))

    # ── dual method ───────────────────────────────────────────────────────

    def test_dual_method_returns_extra_columns(self):
        """Dual method DataFrame must contain kcb, ke, kc_dual columns."""
        n_days = sum(DEFAULT_STAGE_LENGTHS["maize"].values())
        eto = _make_daily_series(n_days + 30, 5.0)
        df = crop_water_requirement(eto, "maize", date(2024, 1, 1), method="dual")
        for col in ("kcb", "ke", "kc_dual"):
            assert col in df.columns, f"Missing column: {col}"

    def test_single_method_no_dual_columns(self):
        """Single method (default) must NOT contain kcb/ke/kc_dual columns."""
        n_days = sum(DEFAULT_STAGE_LENGTHS["maize"].values())
        eto = _make_daily_series(n_days + 30, 5.0)
        df = crop_water_requirement(eto, "maize", date(2024, 1, 1), method="single")
        for col in ("kcb", "ke", "kc_dual"):
            assert col not in df.columns, f"Unexpected column in single mode: {col}"

    def test_dual_kc_dual_equals_kcb_plus_ke(self):
        """kc_dual must equal kcb + ke for every row."""
        n_days = sum(DEFAULT_STAGE_LENGTHS["maize"].values())
        eto = _make_daily_series(n_days + 30, 5.0)
        df = crop_water_requirement(eto, "maize", date(2024, 1, 1), method="dual")
        np.testing.assert_allclose(
            df["kc_dual"].values,
            (df["kcb"] + df["ke"]).round(3).values,
            rtol=1e-4,
        )

    def test_dual_etc_equals_kc_dual_times_eto(self):
        """ETc must equal kc_dual × ETo for every row."""
        n_days = sum(DEFAULT_STAGE_LENGTHS["maize"].values())
        eto_val = 5.0
        eto = _make_daily_series(n_days + 30, eto_val)
        df = crop_water_requirement(eto, "maize", date(2024, 1, 1), method="dual")
        expected = (df["kc_dual"] * eto_val).round(2)
        np.testing.assert_allclose(df["etc"].values, expected.values, rtol=1e-3)

    def test_dual_ke_non_negative(self):
        """Ke must never be negative."""
        n_days = sum(DEFAULT_STAGE_LENGTHS["tomato"].values())
        eto = _make_daily_series(n_days + 30, 4.0)
        df = crop_water_requirement(eto, "tomato", date(2024, 3, 1), method="dual")
        assert (df["ke"] >= 0).all()

    def test_dual_kcb_plus_ke_le_kc_max(self):
        """kcb + ke must not exceed kc_max (default 1.20)."""
        n_days = sum(DEFAULT_STAGE_LENGTHS["maize"].values())
        eto = _make_daily_series(n_days + 30, 5.0)
        df = crop_water_requirement(eto, "maize", date(2024, 1, 1), method="dual")
        assert (df["kc_dual"] <= 1.20 + 1e-6).all()

    def test_invalid_method_raises(self):
        """Unknown method string must raise ValueError."""
        eto = _make_daily_series(30, 5.0)
        with pytest.raises(ValueError, match="method"):
            crop_water_requirement(eto, "maize", date(2024, 1, 1), method="triple")

    def test_dual_vs_single_etc_differs(self):
        """Dual ETc should differ from single ETc for most crops."""
        n_days = sum(DEFAULT_STAGE_LENGTHS["maize"].values())
        eto = _make_daily_series(n_days + 30, 5.0)
        single = crop_water_requirement(eto, "maize", date(2024, 1, 1), method="single")
        dual = crop_water_requirement(eto, "maize", date(2024, 1, 1), method="dual")
        assert not (single["etc"] == dual["etc"]).all()

    def test_dual_fao56_worked_example(self):
        """
        Hand-checked FAO-56 dual Kc example — maize mid-season.

        FAO-56 Table 17: Kcb_mid (maize) = 1.15
        compute_ke with defaults (kr=1, few=1, kc_max=1.20):
            Ke = min(1 * (1.20 - 1.15), 1 * 1.20) = min(0.05, 1.20) = 0.05
        kc_dual = 1.15 + 0.05 = 1.20
        ETo = 6.0 mm/day → ETc = 1.20 × 6.0 = 7.20 mm/day
        """
        lengths = DEFAULT_STAGE_LENGTHS["maize"]
        n_days = sum(lengths.values())
        eto = _make_daily_series(n_days + 10, 6.0)
        df = crop_water_requirement(eto, "maize", date(2024, 1, 1), method="dual")

        mid_rows = df[df["stage"] == "mid"]
        assert len(mid_rows) > 0

        np.testing.assert_allclose(mid_rows["kcb"].values, 1.15, rtol=1e-3)
        np.testing.assert_allclose(mid_rows["ke"].values, 0.05, rtol=1e-3)
        np.testing.assert_allclose(mid_rows["kc_dual"].values, 1.20, rtol=1e-3)
        np.testing.assert_allclose(mid_rows["etc"].values, 7.20, rtol=1e-3)


class TestComputeKe:
    """Tests for the soil-evaporation coefficient helper."""

    def test_wet_bare_soil_upper_bound(self):
        """kr=1, few=1: Ke = min(kc_max - kcb, kc_max)."""
        ke = compute_ke(kcb=0.15, kc_max=1.20, few=1.0, kr=1.0)
        assert abs(ke - 1.05) < 1e-6

    def test_ke_zero_when_kcb_equals_kc_max(self):
        """When Kcb = kc_max, Ke must be 0."""
        ke = compute_ke(kcb=1.20, kc_max=1.20)
        assert ke == pytest.approx(0.0, abs=1e-6)

    def test_ke_non_negative(self):
        """Ke must never be negative."""
        ke = compute_ke(kcb=1.25, kc_max=1.20)
        assert ke >= 0.0

    def test_kr_reduces_ke(self):
        """Lower kr (dry soil) should reduce Ke."""
        ke_wet = compute_ke(kcb=0.15, kc_max=1.20, kr=1.0)
        ke_dry = compute_ke(kcb=0.15, kc_max=1.20, kr=0.3)
        assert ke_dry < ke_wet

    def test_few_limits_ke(self):
        """Ke cannot exceed few × kc_max."""
        few = 0.4
        ke = compute_ke(kcb=0.15, kc_max=1.20, few=few, kr=1.0)
        assert ke <= few * 1.20 + 1e-9


class TestGetKcb:
    """Tests for KCB_TABLE lookup."""

    def test_known_crop_mid(self):
        """Kcb mid for maize = 1.15 per FAO-56 Table 17."""
        assert get_kcb("maize", "mid") == pytest.approx(1.15)

    def test_all_stages_returned(self):
        """get_kcb without stage returns dict with initial/mid/late."""
        result = get_kcb("tomato")
        assert isinstance(result, dict)
        assert set(result.keys()) == {"initial", "mid", "late"}

    def test_unknown_crop_raises(self):
        """Raises ValueError for unknown crop."""
        with pytest.raises(ValueError, match="Unknown crop"):
            get_kcb("dragon_fruit")

    def test_all_crops_have_kcb(self):
        """Every crop in KC_TABLE must also have a KCB_TABLE entry."""
        for crop in KC_TABLE:
            assert crop in KCB_TABLE, f"Missing KCB entry for {crop}"


class TestEffectiveRainfall:
    def test_usda_method(self):
        """USDA SCS method returns less than actual rainfall."""
        eff = effective_rainfall(50.0, method="usda")
        assert 0 < eff < 50.0

    def test_zero_rain(self):
        """Zero precip → zero effective rain."""
        assert effective_rainfall(0.0) == 0.0

    def test_fao_method(self):
        """FAO method should return a reasonable value."""
        eff = effective_rainfall(30.0, method="fao")
        assert 0 < eff < 30.0

    def test_unknown_method_raises(self):
        """Unknown method should raise ValueError."""
        with pytest.raises(ValueError):
            effective_rainfall(10.0, method="magic")


# =========================================================================
# Irrigation schedule
# =========================================================================


class TestIrrigationSchedule:
    def test_schedule_returns_dataframe(self):
        """Returns DataFrame with expected columns."""
        n_days = sum(DEFAULT_STAGE_LENGTHS["maize"].values()) + 30
        eto = _make_daily_series(n_days, 5.0)
        precip = _make_daily_series(n_days, 2.0)
        df = irrigation_schedule(eto, precip, "maize", date(2024, 1, 1))
        assert "net_irrigation" in df.columns
        assert "gross_irrigation" in df.columns
        assert len(df) > 0

    def test_gross_exceeds_net(self):
        """Gross irrigation = net / efficiency → gross >= net."""
        n_days = sum(DEFAULT_STAGE_LENGTHS["maize"].values()) + 30
        eto = _make_daily_series(n_days, 6.0)
        precip = _make_daily_series(n_days, 1.0)
        df = irrigation_schedule(eto, precip, "maize", date(2024, 1, 1), efficiency=0.7)
        mask = df["net_irrigation"] > 0
        if mask.any():
            assert (df.loc[mask, "gross_irrigation"] >= df.loc[mask, "net_irrigation"]).all()


# =========================================================================
# Soil water balance
# =========================================================================


class TestSoilWaterBalance:
    def setup_method(self):
        """Create a standard soil for tests."""
        self.soil = SoilProperties(field_capacity=0.30, wilting_point=0.15, root_depth=1.0)

    def test_total_available_water(self):
        """TAW = 1000 × (0.30 - 0.15) × 1.0 = 150 mm."""
        assert abs(self.soil.total_available_water - 150.0) < 0.1

    def test_readily_available_water(self):
        """RAW = 0.5 × 150 = 75 mm."""
        assert abs(self.soil.readily_available_water() - 75.0) < 0.1

    def test_field_capacity_start(self):
        """Starting at FC, no irrigation trigger initially."""
        swb = SoilWaterBalance(self.soil, initial_depletion=0.0)
        status = swb.step(etc=3.0, precipitation=3.0)
        assert not status.irrigation_trigger

    def test_depletion_increases_without_rain(self):
        """Depletion grows when ETc > 0 and no rain."""
        swb = SoilWaterBalance(self.soil, initial_depletion=0.0)
        status = swb.step(etc=5.0, precipitation=0.0)
        assert status.depletion_mm > 0

    def test_auto_irrigate_triggers(self):
        """Auto-irrigation fires when depletion > RAW."""
        swb = SoilWaterBalance(self.soil, initial_depletion=0.0)
        n_days = 30
        etc = _make_daily_series(n_days, 6.0)
        precip = _make_daily_series(n_days, 0.0)
        df = swb.auto_irrigate(etc, precip)
        assert df["irrigation_mm"].sum() > 0

    def test_auto_irrigate_no_deep_percolation_from_efficiency_loss(self):
        """Application/conveyance losses must not appear as deep percolation.

        Regression test for issue #38: previously, the full gross
        irrigation (net_needed / efficiency) was passed into step(),
        so at low efficiency the "extra" water counted as deep
        percolation even though it never reached the root zone.
        """
        n_days = 14
        etc = _make_daily_series(n_days, 10.0)
        precip = _make_daily_series(n_days, 0.0)

        for efficiency in (0.9, 0.5):
            swb = SoilWaterBalance(self.soil)
            df = swb.auto_irrigate(etc, precip, efficiency=efficiency)
            assert df["deep_percolation_mm"].sum() == pytest.approx(0.0, abs=0.01)

    def test_auto_irrigate_gross_reflects_efficiency(self):
        """irrigation_mm (gross applied/pumped) should rise as efficiency drops."""
        n_days = 14
        etc = _make_daily_series(n_days, 10.0)
        precip = _make_daily_series(n_days, 0.0)

        applied = {}
        for efficiency in (0.9, 0.5):
            swb = SoilWaterBalance(self.soil)
            df = swb.auto_irrigate(etc, precip, efficiency=efficiency)
            applied[efficiency] = df["irrigation_mm"].sum()

        assert applied[0.5] > applied[0.9]

    def test_deep_percolation_after_heavy_rain(self):
        """DP > 0 when P pushes moisture above FC."""
        swb = SoilWaterBalance(self.soil, initial_depletion=5.0)
        status = swb.step(etc=0.0, precipitation=100.0)
        assert status.deep_percolation_mm > 0

    def test_run_returns_dataframe(self):
        """Run method returns DataFrame with correct length."""
        swb = SoilWaterBalance(self.soil)
        n_days = 10
        etc = _make_daily_series(n_days, 4.0)
        precip = _make_daily_series(n_days, 1.0)
        df = swb.run(etc, precip)
        assert len(df) == n_days


# =========================================================================
# Schemas
# =========================================================================


class TestSchemas:
    def test_et_reference_model(self):
        """ETReference schema validates correctly."""
        record = ETReference(
            date=date(2024, 7, 1),
            eto_mm=5.2,
            method="penman_monteith",
            t_min=22.0,
            t_max=35.0,
        )
        assert record.eto_mm == 5.2
        assert record.method == "penman_monteith"

    def test_aquastat_record(self):
        """AquastatRecord schema validates."""
        record = AquastatRecord(
            country="Egypt",
            country_code="EGY",
            year=2020,
            variable="Agricultural water withdrawal",
            value=61.35,
            unit="10^9 m3/year",
        )
        assert record.country == "Egypt"
        assert record.source == "AQUASTAT"


# =========================================================================
# Collectors (instantiation only – no live API calls)
# =========================================================================


class TestAquastatCollector:
    def test_collector_instantiates(self):
        """Can create AquastatCollector instance."""
        collector = AquastatCollector()
        assert collector.name == "aquastat"

    def test_normalise_empty(self):
        """Normalising an empty list returns an empty list."""
        collector = AquastatCollector()
        assert collector.normalise([]) == []

    def test_normalise_valid_record(self):
        """Normalise a valid CSV row from the BigQuery export."""
        collector = AquastatCollector()
        raw = [
            {
                "Country": "Egypt",
                "m49": "818",
                "Year": "2020",
                "Variable": "Total water withdrawal",
                "Value": "77.5",
                "Unit": "10^9 m3/year",
            }
        ]
        records = collector.normalise(raw)
        assert len(records) == 1
        assert records[0].country == "Egypt"
        assert records[0].country_code == "818"
        assert records[0].year == 2020
        assert records[0].variable == "Total water withdrawal"
        assert records[0].value == 77.5
        assert records[0].unit == "10^9 m3/year"

    def test_normalise_skips_missing_values(self):
        """Rows without a value (the export's ``-`` placeholder) are dropped."""
        collector = AquastatCollector()
        raw = [
            {"Country": "Egypt", "m49": "818", "Year": "2020", "Variable": "x", "Value": "-", "Unit": "km3"},
            {"Country": "Egypt", "m49": "818", "Year": "2020", "Variable": "x", "Value": "", "Unit": "km3"},
        ]
        assert collector.normalise(raw) == []

    def test_resolve_area_translates_iso3(self):
        """ISO3 codes become the English area names the endpoint accepts."""
        assert resolve_area("EGY") == "Egypt"
        assert resolve_area("ken") == "Kenya"

    def test_resolve_area_defaults_to_world(self):
        """``all`` and an empty selector both mean every country."""
        assert resolve_area("all") == "World"
        assert resolve_area("") == "World"

    def test_resolve_area_rejects_unknown_iso3(self):
        """An unknown three-letter code raises instead of returning nothing."""
        with pytest.raises(ValueError, match="Unknown ISO3"):
            resolve_area("ZZZ")

    def test_resolve_area_passes_names_through(self):
        """English names and comma separated lists are passed through unchanged."""
        assert resolve_area("Egypt") == "Egypt"
        assert resolve_area("Egypt,Kenya") == "Egypt,Kenya"

    def test_parse_csv_skips_blank_rows(self):
        """The parser drops the trailing blank row and the BOM."""
        text = "\ufeffCountry,Year,Value\nEgypt,2020,77.5\n,,\n"
        rows = parse_csv(text)
        assert len(rows) == 1
        assert rows[0]["Country"] == "Egypt"


class TestWaPORCollector:
    def test_collector_instantiates(self):
        """Can create WaPORCollector instance."""
        collector = WaPORCollector()
        assert collector.name == "wapor"

    def test_normalise_empty(self):
        """Normalising an empty list returns an empty list."""
        collector = WaPORCollector()
        assert collector.normalise([]) == []


class TestNewFao56Crops:
    """Sorghum, groundnut and sugar beet, added from FAO-56 Tables 12 and 17."""

    NEW_CROPS = ["sorghum", "groundnut", "sugar_beet"]

    @pytest.mark.parametrize("crop", NEW_CROPS)
    def test_get_kc_returns_dict(self, crop):
        """get_kc returns the full Kc dict for each new crop."""
        kc = get_kc(crop)
        assert set(kc) == {"initial", "mid", "late"}
        assert all(isinstance(v, float) for v in kc.values())

    @pytest.mark.parametrize("crop", NEW_CROPS)
    def test_present_in_every_table(self, crop):
        """Each new crop is in KC_TABLE, KCB_TABLE and DEFAULT_STAGE_LENGTHS."""
        assert crop in KC_TABLE
        assert crop in KCB_TABLE
        assert crop in DEFAULT_STAGE_LENGTHS

    @pytest.mark.parametrize("crop", NEW_CROPS)
    def test_crop_water_requirement_runs(self, crop):
        """A full season computes and every day gets a stage."""
        n_days = sum(DEFAULT_STAGE_LENGTHS[crop].values())
        eto = _make_daily_series(n_days, 5.0)
        df = crop_water_requirement(eto, crop, date(2024, 1, 1))
        assert len(df) == n_days
        assert set(df["stage"].unique()) == {"initial", "development", "mid", "late"}
        assert (df["etc"] > 0).all()

    @pytest.mark.parametrize("crop", NEW_CROPS)
    def test_dual_method_runs(self, crop):
        """The dual Kcb approach works, which needs KCB_TABLE to have the crop."""
        n_days = sum(DEFAULT_STAGE_LENGTHS[crop].values())
        eto = _make_daily_series(n_days, 5.0)
        df = crop_water_requirement(eto, crop, date(2024, 1, 1), method="dual")
        assert len(df) == n_days
        assert get_kcb(crop, "mid") <= get_kc(crop, "mid")

    def test_fao56_mid_season_values(self):
        """Kc mid-season values match FAO-56 Rev.1 (2025)."""
        assert get_kc("sorghum", "mid") == 1.05
        assert get_kc("groundnut", "mid") == 1.05
        assert get_kc("sugar_beet", "mid") == 1.10


class TestMilletCassavaChickpea:
    """Millet, cassava and chickpea added from FAO-56 Tables 11, 12 and 17."""

    NEW_CROPS = ["millet", "cassava", "chickpea"]

    @pytest.mark.parametrize("crop", NEW_CROPS)
    def test_get_kc_returns_dict(self, crop):
        """get_kc returns the full Kc dict for each new crop."""
        kc = get_kc(crop)

        assert set(kc) == {"initial", "mid", "late"}
        assert all(isinstance(v, float) for v in kc.values())

    @pytest.mark.parametrize("crop", NEW_CROPS)
    def test_present_in_required_tables(self, crop):
        """Each new crop has Kc, Kcb and default growth-stage data."""
        assert crop in KC_TABLE
        assert crop in KCB_TABLE
        assert crop in DEFAULT_STAGE_LENGTHS

    @pytest.mark.parametrize("crop", NEW_CROPS)
    def test_crop_water_requirement_runs(self, crop):
        """A full season computes and every day gets a stage."""
        n_days = sum(DEFAULT_STAGE_LENGTHS[crop].values())
        eto = _make_daily_series(n_days, 5.0)

        df = crop_water_requirement(eto, crop, date(2024, 1, 1))

        assert len(df) == n_days
        assert set(df["stage"].unique()) == {
            "initial",
            "development",
            "mid",
            "late",
        }
        assert (df["etc"] > 0).all()

    def test_fao56_mid_season_values(self):
        """Kc mid-season values match FAO-56 Rev.1 (2025)."""
        assert get_kc("millet", "mid") == 1.10
        assert get_kc("cassava", "mid") == 1.00
        assert get_kc("chickpea", "mid") == 1.05


class TestFao56Revised2025Citations:
    """Verify FAO-56 revised 2025 edition citations and table integrity."""

    def test_crop_water_docstring_cites_2025_edition(self):
        from aquascope.agri import crop_water

        doc = crop_water.__doc__ or ""
        assert "Pereira, L. S." in doc
        assert "10.4060/cd6621en" in doc
        assert "Second edition, revised 2025" in doc

    def test_methods_preconditions_cite_2025_edition(self):
        from aquascope.methods import METHODS

        cwr_method = METHODS["crop_water_requirement"]
        assert "10.4060/cd6621en" in cwr_method.citation
        assert "FAO (2025) revised edition" in cwr_method.citation
        assert "1998/2025" in (cwr_method.note or "")

    def test_all_kc_crops_have_kcb_and_stage_lengths(self):
        for crop in KC_TABLE:
            assert crop in KCB_TABLE, f"Missing KCB entry for crop '{crop}'"
            assert crop in DEFAULT_STAGE_LENGTHS, f"Missing DEFAULT_STAGE_LENGTHS for crop '{crop}'"
            for stage in ("initial", "mid", "late"):
                assert stage in KC_TABLE[crop], f"Missing Kc stage '{stage}' for '{crop}'"
                assert stage in KCB_TABLE[crop], f"Missing Kcb stage '{stage}' for '{crop}'"


class TestWoodyCropRevisedFao56Parameterization:
    """Verify woody crops and winter wheat FAO-56 Rev.1 Table 6.3/6.2 parameterization."""

    @pytest.mark.parametrize(
        ("crop", "expected_mid_kc", "expected_mid_kcb"),
        [
            ("olive", 0.50, 0.35),
            ("grape", 0.80, 0.70),
            ("citrus", 0.70, 0.65),
            ("wheat_winter", 1.15, 1.10),
        ],
    )
    def test_default_parameterless_lookup(self, crop, expected_mid_kc, expected_mid_kcb):
        """Default lookup returns standard documented Rev.1 class without parameters."""
        kc = get_kc(crop)
        kcb = get_kcb(crop)
        assert isinstance(kc, dict)
        assert isinstance(kcb, dict)
        assert get_kc(crop, "mid") == pytest.approx(expected_mid_kc)
        assert get_kcb(crop, "mid") == pytest.approx(expected_mid_kcb)

    def test_pinned_fao56_rev1_table_values(self):
        """Pin specific classes to exact printed values from FAO-56 Rev.1 (2025)."""
        # Table 6.3, row a.1.6: Olive, super-intensive high density hedgerow (1500-2000 pl/ha)
        assert get_kc("olive", class_name="super_intensive_high_density") == {
            "initial": 0.60,
            "mid": 0.70,
            "late": 0.70,
        }
        # Table 7.3, row a.1.6: Olive, super-intensive high density Kcb
        assert get_kcb("olive", class_name="super_intensive_high_density") == {
            "initial": 0.50,
            "mid": 0.65,
            "late": 0.60,
        }
        # Table 6.3, row a.1.1: Olive, young (< 7 yrs trad / < 4 yrs int)
        assert get_kc("olive", class_name="young") == {
            "initial": 0.40,
            "mid": 0.35,
            "late": 0.40,
        }
        # Table 7.3, row a.1.1: Olive, young Kcb
        assert get_kcb("olive", class_name="young") == {
            "initial": 0.20,
            "mid": 0.30,
            "late": 0.20,
        }

        # Table 6.3, row a.2.3: Table grapes, high cover (overhead / Y-trellis, fc 0.60-0.95)
        assert get_kc("grape", class_name="table_high_cover") == {
            "initial": 0.45,
            "mid": 1.10,
            "late": 0.80,
        }
        # Table 7.3, row a.2.3: Table grapes, high cover Kcb
        assert get_kcb("grape", class_name="table_high_cover") == {
            "initial": 0.35,
            "mid": 1.05,
            "late": 0.75,
        }

        # Table 6.3, row a.3.3: Wine grapes, medium cover (VSP / cordon / Guyot, fc 0.35-0.50)
        assert get_kc("grape", class_name="wine_medium_cover") == {
            "initial": 0.40,
            "mid": 0.80,
            "late": 0.55,
        }
        # Table 7.3, row a.3.3: Wine grapes, medium cover Kcb
        assert get_kcb("grape", class_name="wine_medium_cover") == {
            "initial": 0.25,
            "mid": 0.70,
            "late": 0.45,
        }

        # Table 6.3, row a.4.2.3: Lemon, medium density (vase, 200-400 pl/ha, fc 0.50-0.70)
        assert get_kc("citrus", class_name="lemon_medium_density") == {
            "initial": 0.75,
            "mid": 0.75,
            "late": 0.80,
        }
        # Table 7.3, row a.4.2.3: Lemon, medium density Kcb
        assert get_kcb("citrus", class_name="lemon_medium_density") == {
            "initial": 0.65,
            "mid": 0.70,
            "late": 0.70,
        }

        # Table 6.3, row a.4.3.3: Orange, medium density (vase, 400-600 pl/ha, fc 0.40-0.70)
        assert get_kc("citrus", class_name="orange_medium_density") == {
            "initial": 0.70,
            "mid": 0.70,
            "late": 0.70,
        }
        # Table 7.3, row a.4.3.3: Orange, medium density Kcb
        assert get_kcb("citrus", class_name="orange_medium_density") == {
            "initial": 0.60,
            "mid": 0.65,
            "late": 0.60,
        }

        # Table 6.2, row f (Wheat, common): Common winter wheat, low grain moisture at harvest
        assert get_kc("wheat_winter", class_name="common_winter_low_moisture") == {
            "initial": 0.70,
            "mid": 1.15,
            "late": 0.25,
        }
        # Table 7.2, row e (Wheat, common): Common winter wheat, low grain moisture Kcb
        assert get_kcb("wheat_winter", class_name="common_winter_low_moisture") == {
            "initial": 0.15,
            "mid": 1.10,
            "late": 0.20,
        }

        # Table 6.2, row f (Wheat, common): Common winter wheat, high grain moisture at harvest
        assert get_kc("wheat_winter", class_name="common_winter_high_moisture") == {
            "initial": 0.70,
            "mid": 1.15,
            "late": 0.55,
        }

        # Table 6.2, row f (Wheat, durum): Durum winter wheat, low grain moisture at harvest
        assert get_kc("wheat_winter", class_name="durum_winter_low_moisture") == {
            "initial": 0.50,
            "mid": 1.05,
            "late": 0.25,
        }
        # Table 7.2, row e (Wheat, durum): Durum winter wheat, low grain moisture Kcb
        assert get_kcb("wheat_winter", class_name="durum_winter_low_moisture") == {
            "initial": 0.15,
            "mid": 1.00,
            "late": 0.20,
        }

    def test_olive_subclasses(self):
        """Olive resolves young, traditional medium, intensive, and super-intensive classes."""
        assert get_kc("olive", "mid", density="young") == 0.35
        assert get_kc("olive", "mid", density="traditional_low") == 0.45
        assert get_kc("olive", "mid", density="traditional_medium") == 0.50
        assert get_kc("olive", "mid", ground_cover=0.25) == 0.50
        assert get_kc("olive", "mid", density="intensive") == 0.60
        assert get_kc("olive", "mid", ground_cover=0.35) == 0.60
        assert get_kc("olive", "mid", density="super_intensive_medium") == 0.65
        assert get_kc("olive", "mid", density="super_intensive") == 0.70
        assert get_kc("olive", "mid", ground_cover=0.55) == 0.70
        assert get_kcb("olive", "mid", density="super_intensive") == 0.65

    def test_grape_subclasses(self):
        """Grape resolves table grapes and wine grape ground-cover classes."""
        assert get_kc("grape", "mid", variety="table") == 0.95
        assert get_kcb("grape", "mid", variety="table") == 0.85
        assert get_kc("grape", "mid", variety="table", density="high") == 1.10
        assert get_kcb("grape", "mid", variety="table", density="high") == 1.05
        assert get_kc("grape", "mid", variety="wine", density="low") == 0.60
        assert get_kc("grape", "mid", ground_cover=0.25) == 0.60
        assert get_kc("grape", "mid", ground_cover=0.45) == 0.80
        assert get_kc("grape", "mid", ground_cover=0.55) == 0.95
        assert get_kc("grape", "mid", density="high") == 0.95

    def test_citrus_subclasses(self):
        """Citrus resolves mandarin, lemon, and orange density classes."""
        assert get_kc("citrus", "mid", variety="mandarin") == 0.75
        assert get_kc("citrus", "mid", variety="mandarin", density="young") == 0.50
        assert get_kc("citrus", "mid", variety="lemon") == 0.75
        assert get_kc("citrus", "mid", variety="lemon", density="young") == 0.40
        assert get_kc("citrus", "mid", variety="lemon", density="high") == 0.80
        assert get_kcb("citrus", "mid", variety="lemon") == 0.70
        assert get_kc("citrus", "mid", variety="orange", density="low") == 0.60
        assert get_kc("citrus", "mid", variety="orange", density="high") == 0.80
        assert get_kc("citrus", "mid", ground_cover=0.30) == 0.60
        assert get_kc("citrus", "mid", ground_cover=0.55) == 0.70
        assert get_kc("citrus", "mid", ground_cover=0.80) == 0.80

    def test_wheat_winter_subclasses(self):
        """Winter wheat resolves standard common and durum classes with moisture levels."""
        assert get_kc("wheat_winter", "late", variety="common", density="low_moisture") == 0.25
        assert get_kc("wheat_winter", "late", variety="common", density="high_moisture") == 0.55
        assert get_kc("wheat_winter", "mid", variety="durum") == 1.05
        assert get_kc("wheat_winter", "late", variety="durum", density="low_moisture") == 0.25
        assert get_kc("wheat_winter", "late", variety="durum", density="high_moisture") == 0.55
        assert get_kcb("wheat_winter", "mid", variety="durum") == 1.00
        assert get_kcb("wheat_winter", "late", variety="durum", density="high_moisture") == 0.45

    def test_explicit_class_name(self):
        """Explicit class_name parameter resolves target class directly."""
        assert get_kc("olive", "mid", class_name="super_intensive_high_density") == 0.70
        assert get_kc("grape", "mid", class_name="table_high_cover") == 1.10

    def test_unknown_class_name_raises(self):
        """Unknown class_name raises ValueError."""
        with pytest.raises(ValueError, match="Unknown class_name"):
            get_kc("olive", class_name="nonexistent_class")

    def test_unrecognised_variety_raises(self):
        """Unrecognised variety raises ValueError with descriptive message."""
        with pytest.raises(ValueError, match="Unknown variety 'satsuma'"):
            get_kc("citrus", "mid", variety="satsuma")

        with pytest.raises(ValueError, match="Unknown variety 'concord'"):
            get_kc("grape", "mid", variety="concord")

        with pytest.raises(ValueError, match="does not differentiate varieties"):
            get_kc("olive", "mid", variety="kalamata")

    def test_unrecognised_density_raises(self):
        """Unrecognised density raises ValueError."""
        with pytest.raises(ValueError, match="Unknown density"):
            get_kc("citrus", "mid", variety="orange", density="ultra_dense")

        with pytest.raises(ValueError, match="Unknown density"):
            get_kc("olive", "mid", density="unknown_density")

    def test_cwr_and_schedule_pass_through(self):
        """Crop water requirement and irrigation schedule pass planting parameters through."""
        n_days = sum(DEFAULT_STAGE_LENGTHS["grape"].values())
        eto = _make_daily_series(n_days + 10, 5.0)
        precip = _make_daily_series(n_days + 10, 1.0)

        df_table = crop_water_requirement(eto, "grape", date(2024, 1, 1), variety="table")
        df_wine_low = crop_water_requirement(eto, "grape", date(2024, 1, 1), ground_cover=0.25)

        assert df_table.loc[df_table["stage"] == "mid", "kc"].iloc[0] == 0.95
        assert df_wine_low.loc[df_wine_low["stage"] == "mid", "kc"].iloc[0] == 0.60
        assert df_table["etc"].sum() > df_wine_low["etc"].sum()

        sched_table = irrigation_schedule(eto, precip, "grape", date(2024, 1, 1), variety="table")
        sched_wine_low = irrigation_schedule(eto, precip, "grape", date(2024, 1, 1), ground_cover=0.25)
        assert sched_table["gross_irrigation"].sum() > sched_wine_low["gross_irrigation"].sum()
