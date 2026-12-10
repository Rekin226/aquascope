"""The offline GR engine is shared by workbench, CLI and MCP surfaces."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aquascope import cli, mcp_server, workbench
from aquascope.ai_engine import analyst
from aquascope.models.rainfall_runoff import GR_MODEL_CLASSES


def _inputs(name="gr6j"):
    dates = pd.date_range("2024-01-01", periods=40, freq="D")
    precip = pd.Series(np.resize([45.0, 10.0, 0.0, 0.0, 0.0], len(dates)), index=dates)
    pet = pd.Series(1.2, index=dates)
    params = {"X1": 280.0, "X2": 1.2, "X3": 85.0, "X4": 2.2}
    if name != "gr4j":
        params["X5"] = 0.4
    if name == "gr6j":
        params["X6"] = 4.5
    expected = GR_MODEL_CLASSES[name](**{key.lower(): value for key, value in params.items()}).simulate(precip, pet)
    frame = pd.DataFrame(
        {"date": dates, "precip": precip.to_numpy(), "pet": pet.to_numpy(), "observed": expected.streamflow.to_numpy()}
    )
    return frame, params, expected


@pytest.mark.parametrize("name", ["gr4j", "gr5j", "gr6j"])
def test_offline_workbench_matches_core_and_preserves_input(name):
    frame, params, expected = _inputs(name)
    before = frame.copy(deep=True)

    result = workbench.run("rainfall_runoff", frame, hydro_model=name, params=params, observed_column="observed")

    json.dumps(result, allow_nan=False)
    assert result["hydro_model"] == name and result["mode"] == "simulate"
    assert result["params"] == params
    assert result["n_days"] == len(frame)
    assert result["units"]["streamflow"] == "mm/day"
    assert result["series"]["index"] == [date.isoformat() for date in frame["date"]]
    np.testing.assert_array_equal(result["series"]["streamflow"], expected.streamflow)
    np.testing.assert_array_equal(result["series"]["routing_store"], expected.routing_store)
    assert result["skill"]["nse"] == pytest.approx(1)
    if name == "gr6j":
        np.testing.assert_array_equal(result["series"]["exponential_store"], expected.exponential_store)
    assert result["methods"][0]["citation"]
    pd.testing.assert_frame_equal(frame, before)


def test_workbench_real_calibration_returns_replayable_parameters():
    frame, params, expected = _inputs("gr5j")
    result = workbench.run(
        "rainfall_runoff",
        frame,
        hydro_model="gr5j",
        calibrate=True,
        observed_column="observed",
        objective="nse",
        warmup_days=5,
        param_bounds={key: (value, value) for key, value in params.items()},
        maxiter=0,
    )
    assert result["mode"] == "calibrate"
    assert result["calibration"]["score"] == pytest.approx(1)
    assert result["params"] == params
    np.testing.assert_allclose(result["series"]["streamflow"], expected.streamflow, rtol=0, atol=1e-12)
    json.dumps(result, allow_nan=False)


def test_workbench_accepts_explicit_columns_and_a_datetime_index():
    frame, params, expected = _inputs()
    frame = frame.set_index("date").rename(columns={"precip": "rain_mm", "pet": "et_mm"})
    result = workbench.rainfall_runoff(
        frame,
        hydro_model="gr6j",
        params=params,
        precip_column="rain_mm",
        pet_column="et_mm",
    )
    np.testing.assert_array_equal(result["series"]["streamflow"], expected.streamflow)


@pytest.mark.parametrize("bad", ["missing_params", "bad_model", "date_gap", "missing_rain", "negative", "no_observed"])
def test_workbench_rejects_invalid_daily_requests(bad):
    frame, params, _ = _inputs()
    options = {"hydro_model": "gr6j", "params": params}
    if bad == "missing_params":
        options.pop("params")
    elif bad == "bad_model":
        options["hydro_model"] = "gr7j"
    elif bad == "date_gap":
        frame = frame.drop(index=3)
    elif bad == "missing_rain":
        frame.loc[3, "precip"] = np.nan
    elif bad == "negative":
        frame.loc[3, "pet"] = -1
    else:
        options = {"hydro_model": "gr6j", "calibrate": True}
    with pytest.raises(ValueError):
        workbench.run("rainfall_runoff", frame, **options)


def test_cli_runs_the_shared_offline_engine(tmp_path, monkeypatch, capsys):
    frame, params, expected = _inputs()
    path = tmp_path / "daily.csv"
    frame.to_csv(path, index=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aquascope",
            "hydro",
            "--analysis",
            "rainfall-runoff",
            "--file",
            str(path),
            "--hydro-model",
            "gr6j",
            "--params",
            json.dumps(params),
        ],
    )
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert result["hydro_model"] == "gr6j"
    np.testing.assert_allclose(result["series"]["streamflow"], expected.streamflow, rtol=0, atol=1e-12)


def test_mcp_analysis_uses_the_same_csv_engine_and_lists_it():
    frame, params, expected = _inputs("gr5j")
    result = mcp_server.analyse_table(
        frame.to_csv(index=False),
        "rainfall_runoff",
        {"hydro_model": "gr5j", "params": params},
    )
    np.testing.assert_allclose(result["series"]["streamflow"], expected.streamflow, rtol=0, atol=1e-12)
    assert any(item["name"] == "rainfall_runoff" for item in mcp_server.list_analyses()["analyses"])
    json.dumps(result, allow_nan=False)


def test_offline_engine_is_available_without_becoming_a_studio_plan_step():
    from aquascope.studio import catalogue

    assert "rainfall_runoff" in workbench.TOOLS
    assert any(item["name"] == "rainfall_runoff" for item in mcp_server.list_analyses()["analyses"])
    assert "rainfall_runoff" not in catalogue.entries()
    assert catalogue.get("rainfall_runoff") is None
    assert all(item["tool"] != "rainfall_runoff" for item in catalogue.compact())
    assert catalogue.get("baseflow") is not None  # Existing tools keep the default registration.
    frame, params, expected = _inputs("gr6j")
    result = workbench.run("rainfall_runoff", frame, hydro_model="gr6j", params=params)
    np.testing.assert_array_equal(result["series"]["streamflow"], expected.streamflow)


def test_analyst_exposes_only_the_supported_offline_model_selection():
    specs = {tool.name: tool for tool in analyst._tool_specs()}
    description = specs["analyse_table"].description
    assert "rainfall_runoff" in description and "gr4j/gr5j/gr6j" in description
    assert "no snow preprocessing" in description
    for name in ("catchment_model", "climate_projection"):
        assert "hydro_model" not in specs[name].parameters["properties"]


@pytest.mark.parametrize("name", ["gr4j", "gr5j", "gr6j"])
@pytest.mark.parametrize("extra", [{"X6": 4.5}, {"DDF": 3.0, "T0": 0.0}, {"CTG": 0.4, "Kf": 3.0}])
def test_model_identity_rejects_parameters_from_other_formulations(name, extra):
    frame, params, _ = _inputs(name)
    if set(extra) <= set(params):
        params.pop("X5")
    params.update(extra)
    with pytest.raises(ValueError, match="requires exactly"):
        workbench.rainfall_runoff(frame, hydro_model=name, params=params)


@pytest.mark.parametrize("key", ["X5", "X6", "CTG"])
def test_gr4j_bounds_from_other_formulations_are_rejected_before_fitting(monkeypatch, key):
    frame, params, _ = _inputs("gr4j")

    def forbidden(*args, **kwargs):
        pytest.fail("A bound from another model reached the optimizer")

    monkeypatch.setattr("scipy.optimize.differential_evolution", forbidden)
    with pytest.raises(ValueError, match="Unknown calibration bounds"):
        workbench.rainfall_runoff(
            frame,
            hydro_model="gr4j",
            calibrate=True,
            observed_column="observed",
            param_bounds={**{name: (value, value) for name, value in params.items()}, key: (0.2, 0.8)},
            maxiter=0,
        )


@pytest.mark.parametrize("warmup", [True, np.bool_(True), -1, 40, 0.5])
def test_invalid_warmup_is_rejected_in_simulation_too(warmup):
    frame, params, _ = _inputs()
    with pytest.raises(ValueError, match="warmup_days"):
        workbench.rainfall_runoff(frame, hydro_model="gr6j", params=params, warmup_days=warmup)


def test_constant_observations_are_null_in_simulation_and_rejected_before_fitting(monkeypatch):
    frame, params, _ = _inputs()
    frame["observed"] = 0.1
    result = workbench.rainfall_runoff(frame, hydro_model="gr6j", params=params, observed_column="observed")
    assert result["skill"] == {"nse": None, "kge": None, "log_nse": None}
    json.dumps(result, allow_nan=False)

    def forbidden(*args, **kwargs):
        pytest.fail("Undefined observations reached the optimizer")

    monkeypatch.setattr("scipy.optimize.differential_evolution", forbidden)
    with pytest.raises(ValueError, match="Cannot evaluate"):
        workbench.rainfall_runoff(frame, hydro_model="gr6j", calibrate=True, observed_column="observed")


def test_nullable_observations_preserve_forcing_and_drop_only_score_pairs():
    frame, params, expected = _inputs("gr5j")
    frame["observed"] = frame["observed"].astype("Float64")
    frame.loc[8, "observed"] = pd.NA
    result = workbench.rainfall_runoff(frame, hydro_model="gr5j", params=params, observed_column="observed")
    assert result["skill"]["nse"] == pytest.approx(1.0)
    np.testing.assert_array_equal(result["series"]["streamflow"], expected.streamflow)


def test_snow_options_are_not_advertised_or_silently_accepted():
    import inspect

    assert "snow" not in inspect.signature(workbench.rainfall_runoff).parameters
    frame, params, _ = _inputs()
    with pytest.raises(TypeError, match="snow"):
        workbench.rainfall_runoff(frame, hydro_model="gr6j", params=params, snow=True)


@pytest.mark.parametrize("mode,name", [("simulate", "gr6j"), ("calibrate", "gr5j")])
def test_real_cli_subprocess_runs_from_a_daily_csv(tmp_path, mode, name):
    frame, params, expected = _inputs(name)
    csv_path = tmp_path / "daily.csv"
    output = tmp_path / "result.json"
    frame.to_csv(csv_path, index=False)
    command = [
        sys.executable,
        "-m",
        "aquascope",
        "hydro",
        "--analysis",
        "rainfall-runoff",
        "--file",
        str(csv_path),
        "--hydro-model",
        name,
        "--output",
        str(output),
    ]
    if mode == "calibrate":
        command.extend(
            [
                "--calibrate",
                "--observed-column",
                "observed",
                "--objective",
                "nse",
                "--warmup-days",
                "5",
                "--maxiter",
                "0",
                "--param-bounds",
                json.dumps({key: [value, value] for key, value in params.items()}),
            ]
        )
    else:
        command.extend(["--params", json.dumps(params)])
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    completed = subprocess.run(
        command,
        cwd=tmp_path,
        env=environment,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(output.read_text())
    assert result["mode"] == mode and result["hydro_model"] == name
    assert result["params"] == params
    np.testing.assert_allclose(result["series"]["streamflow"], expected.streamflow, rtol=0, atol=1e-12)
    if mode == "calibrate":
        assert result["calibration"]["score"] == pytest.approx(1.0)
