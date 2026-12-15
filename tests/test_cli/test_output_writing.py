"""`--output` files must be strict JSON: no bare NaN or Infinity tokens."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from aquascope import cli


def _strict(path) -> object:
    """Parse the way a browser or another language would: NaN and Infinity are errors."""

    def reject(token: str) -> None:
        raise AssertionError(f"non-standard JSON constant written: {token}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def test_serializable_turns_non_finite_floats_into_null():
    assert cli._serializable(float("nan")) is None
    assert cli._serializable(float("inf")) is None
    assert cli._serializable(float("-inf")) is None
    assert cli._serializable(np.float64("nan")) is None
    assert cli._serializable(np.float32("inf")) is None
    assert cli._serializable([1.5, float("nan")]) == [1.5, None]
    assert cli._serializable({"a": float("nan")}) == {"a": None}


def test_serializable_recurses_into_numpy_arrays():
    # np.ndarray.tolist() alone hands back a Python NaN, which json.dumps writes as NaN.
    assert cli._serializable(np.array([1.0, np.nan])) == [1.0, None]
    assert cli._serializable(np.array([[np.inf, 2.0], [np.nan, -np.inf]])) == [[None, 2.0], [None, None]]
    assert cli._serializable(np.array([1.5, 2.5])) == [1.5, 2.5]


def test_serializable_keeps_finite_numbers():
    assert cli._serializable(1.5) == 1.5
    assert cli._serializable(np.float64(2.5)) == 2.5
    assert cli._serializable(0.0) == 0.0


def test_json_output_of_a_table_with_gaps_is_strict_json(tmp_path):
    frame = pd.DataFrame({"station": ["A", "B"], "discharge": [12.5, float("nan")]})
    path = cli._write_output(frame, str(tmp_path / "out.json"))

    payload = _strict(path)
    assert payload == [
        {"index": 0, "station": "A", "discharge": 12.5},
        {"index": 1, "station": "B", "discharge": None},
    ]


def test_json_output_of_a_mapping_with_gaps_is_strict_json(tmp_path):
    # What `aquascope flood --analysis low-flow` writes when the statistic is undefined.
    path = cli._write_output(
        {"n_day": 7, "return_period": 10, "discharge": float("nan")}, str(tmp_path / "low_flow.json")
    )

    assert _strict(path) == {"n_day": 7, "return_period": 10, "discharge": None}


def test_csv_output_still_writes_a_gap_as_an_empty_cell(tmp_path):
    frame = pd.DataFrame({"station": ["A", "B"], "discharge": [12.5, float("nan")]})
    path = cli._write_output(frame, str(tmp_path / "out.csv"))

    assert path.read_text(encoding="utf-8").splitlines() == [
        "index,station,discharge",
        "0,A,12.5",
        "1,B,",
    ]
