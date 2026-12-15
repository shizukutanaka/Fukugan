import json

import pytest

from fukugan.cli import main
from fukugan.evaluation import (
    METRIC_NAMES,
    body_shape_consistency,
    evaluate_sequence,
    foot_contact_correctness,
    stability_margin,
)


def synthetic_sequence():
    return {
        "coordinate_unit": "m",
        "vertical_axis": "z",
        "feet": ["left", "right"],
        "skeleton": [
            ["left_hip", "left_knee"],
            ["left_knee", "left_ankle"],
        ],
        "frames": [
            {
                "time": 0.0,
                "center_of_mass": [0.0, 0.1, 1.0],
                "foot_contacts": {"left": True, "right": True},
                "reference_foot_contacts": {"left": True, "right": True},
                "joints": {
                    "left_heel": [-0.1, 0.0, 0.0],
                    "left_toe": [0.1, 0.0, 0.0],
                    "right_heel": [-0.1, 0.2, 0.0],
                    "right_toe": [0.1, 0.2, 0.0],
                    "left_hip": [0.0, 0.0, 1.0],
                    "left_knee": [0.0, 0.0, 0.6],
                    "left_ankle": [0.0, 0.0, 0.2],
                },
            },
            {
                "time": 0.5,
                "center_of_mass": [0.15, 0.1, 1.0],
                "foot_contacts": {"left": True, "right": True},
                "reference_foot_contacts": {"left": False, "right": True},
                "joints": {
                    "left_heel": [-0.1, 0.0, 0.0],
                    "left_toe": [0.1, 0.0, 0.0],
                    "right_heel": [-0.1, 0.2, 0.0],
                    "right_toe": [0.1, 0.2, 0.0],
                    "left_hip": [0.0, 0.0, 1.0],
                    "left_knee": [0.0, 0.0, 0.56],
                    "left_ankle": [0.0, 0.0, 0.2],
                },
            },
        ],
    }


def test_synthetic_sequence_regression_metrics_are_fixed():
    result = evaluate_sequence(synthetic_sequence())

    assert result["schema_version"] == 1
    assert result["metric_names"] == list(METRIC_NAMES)
    assert set(result["metrics"]) == set(METRIC_NAMES)

    contact = result["metrics"]["foot_contact_correctness"]
    assert contact["status"] == "measured"
    assert contact["value"] == 0.75
    assert contact["details"] == {"correct": 3, "comparisons": 4}

    stability = result["metrics"]["stability_margin"]
    assert stability["status"] == "measured"
    assert stability["value"] == pytest.approx(-0.05)
    assert stability["details"]["frames_measured"] == 2
    assert stability["details"]["airborne_frames_skipped"] == 0
    assert stability["details"]["mean_margin"] == pytest.approx(0.025)
    assert stability["details"]["per_frame"] == pytest.approx([0.1, -0.05])

    shape = result["metrics"]["body_shape_consistency"]
    assert shape["status"] == "measured"
    assert shape["value"] == pytest.approx(0.10526315789473682)
    assert shape["details"]["bones_measured"] == 2
    assert shape["details"]["bones_skipped"] == []
    assert shape["details"]["per_bone"]["left_hip-left_knee"][
        "normalized_variation"
    ] == pytest.approx(0.09523809523809523)
    assert shape["details"]["per_bone"]["left_knee-left_ankle"][
        "normalized_variation"
    ] == pytest.approx(0.10526315789473682)


def test_foot_contact_missing_reference_is_explicitly_unmeasurable():
    data = synthetic_sequence()
    del data["frames"][0]["reference_foot_contacts"]["right"]

    result = foot_contact_correctness(data)

    assert result["status"] == "unmeasurable"
    assert "right" in result["reason"]
    assert "value" not in result


def test_stability_without_vertical_axis_is_explicitly_unmeasurable():
    data = synthetic_sequence()
    del data["vertical_axis"]

    result = stability_margin(data)

    assert result["status"] == "unmeasurable"
    assert "vertical_axis" in result["reason"]
    assert "value" not in result


def test_stability_with_non_finite_center_of_mass_is_unmeasurable():
    data = synthetic_sequence()
    data["frames"][0]["center_of_mass"][0] = float("nan")

    result = stability_margin(data)

    assert result["status"] == "unmeasurable"
    assert "non-finite" in result["reason"]
    assert "value" not in result


def test_single_frame_shape_is_explicitly_unmeasurable():
    data = synthetic_sequence()
    data["frames"] = data["frames"][:1]

    result = body_shape_consistency(data)

    assert result["status"] == "unmeasurable"
    assert "at least two" in result["reason"]
    assert "value" not in result


def test_shape_without_complete_skeleton_bone_is_unmeasurable():
    data = synthetic_sequence()
    for frame in data["frames"]:
        del frame["joints"]["left_hip"]
        del frame["joints"]["left_knee"]
        del frame["joints"]["left_ankle"]

    result = body_shape_consistency(data)

    assert result["status"] == "unmeasurable"
    assert "no skeleton bone" in result["reason"]
    assert "value" not in result


def test_degenerate_single_point_support_has_zero_margin_only_exactly_on_it():
    data = synthetic_sequence()
    data["vertical_axis"] = "z"
    data["frames"] = [data["frames"][0]]
    frame = data["frames"][0]
    frame["foot_contacts"] = {"left": True, "right": False}
    frame["joints"] = {"left_ankle": [0.0, 0.0, 0.0]}
    frame["center_of_mass"] = [0.0, 0.0, 1.0]
    assert stability_margin(data)["value"] == 0.0

    frame["center_of_mass"] = [0.0, 0.2, 1.0]
    assert stability_margin(data)["value"] == pytest.approx(-0.2)


def test_cli_evaluate_writes_strict_json_output(tmp_path):
    input_path = tmp_path / "sequence.json"
    output_path = tmp_path / "metrics.json"
    input_path.write_text(json.dumps(synthetic_sequence()), encoding="utf-8")

    rc = main([
        "evaluate",
        "--input", str(input_path),
        "--output", str(output_path),
    ])

    assert rc == 0
    raw = output_path.read_text(encoding="utf-8")
    assert "NaN" not in raw
    assert "Infinity" not in raw
    result = json.loads(raw)
    assert result["metrics"]["foot_contact_correctness"]["value"] == 0.75
    assert result["metrics"]["stability_margin"]["status"] == "measured"
    assert result["metrics"]["body_shape_consistency"]["status"] == "measured"


def test_cli_evaluate_rejects_non_finite_json_constant(tmp_path, capsys):
    input_path = tmp_path / "sequence.json"
    input_path.write_text('{"frames": [], "bad": NaN}', encoding="utf-8")

    rc = main(["evaluate", "--input", str(input_path)])

    captured = capsys.readouterr()
    assert rc == 1
    assert "evaluation failed" in captured.err
    assert "non-finite" in captured.err
    assert "Traceback" not in captured.err


def test_non_object_frame_is_not_silently_dropped():
    data = synthetic_sequence()
    data["frames"].append(42)

    result = evaluate_sequence(data)

    assert result["metrics"]["foot_contact_correctness"]["status"] == "unmeasurable"
    assert result["metrics"]["stability_margin"]["status"] == "unmeasurable"
    assert result["metrics"]["body_shape_consistency"]["status"] == "unmeasurable"


def test_airborne_frame_is_skipped_but_counted_in_stability_details():
    data = synthetic_sequence()
    data["frames"][1]["foot_contacts"] = {"left": False, "right": False}
    data["frames"][1]["reference_foot_contacts"] = {"left": False, "right": False}

    result = stability_margin(data)

    assert result["status"] == "measured"
    assert result["details"]["frames_measured"] == 1
    assert result["details"]["airborne_frames_skipped"] == 1
    assert result["details"]["per_frame"] == pytest.approx([0.1])


def test_string_coordinates_are_rejected_instead_of_being_coerced():
    data = synthetic_sequence()
    data["frames"][0]["center_of_mass"][0] = "0.0"

    result = stability_margin(data)

    assert result["status"] == "unmeasurable"
    assert "must be numbers" in result["reason"]


def test_cli_evaluate_reports_deeply_nested_json_without_traceback(tmp_path, capsys):
    input_path = tmp_path / "sequence.json"
    depth = 20000
    input_path.write_text('{"frames": ' + "[" * depth + "]" * depth + "}", encoding="utf-8")

    rc = main(["evaluate", "--input", str(input_path)])

    captured = capsys.readouterr()
    assert rc == 1
    assert "evaluation failed" in captured.err
    assert "Traceback" not in captured.err
