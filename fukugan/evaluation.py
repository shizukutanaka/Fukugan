"""Pose-sequence evaluation metrics.

This module is deliberately independent from pose estimation: it consumes
already-estimated measurement data and returns observation metrics only.
A metric that cannot be computed from the supplied input is explicitly
reported as ``unmeasurable``; it is never silently replaced by zero or a
passing value.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

MAX_EVALUATION_FILE_BYTES = 1024 * 1024
METRIC_NAMES = (
    "foot_contact_correctness",
    "stability_margin",
    "body_shape_consistency",
)
_AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


def _unmeasurable(reason: str) -> dict[str, Any]:
    return {"status": "unmeasurable", "reason": reason}


def _finite_vector(value: Any, length: int = 3) -> np.ndarray:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"expected a {length}-element vector")
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
        raise ValueError("vector elements must be numbers")
    arr = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("vector contains a non-finite value")
    return arr


def _frames(data: dict[str, Any]) -> list[Any]:
    frames = data.get("frames")
    if not isinstance(frames, list):
        return []
    return frames


def _feet(data: dict[str, Any]) -> list[Any]:
    feet = data.get("feet", ["left", "right"])
    if not isinstance(feet, list):
        return []
    return feet


def _valid_feet(feet: list[Any]) -> bool:
    return (
        bool(feet)
        and all(isinstance(foot, str) and foot for foot in feet)
        and len(set(feet)) == len(feet)
    )


def foot_contact_correctness(data: dict[str, Any]) -> dict[str, Any]:
    """Fraction of predicted foot-contact labels matching reference labels.

    Required input per frame: boolean ``foot_contacts`` and
    ``reference_foot_contacts`` for every configured foot. Missing or
    non-boolean labels make the sequence-level metric unmeasurable rather
    than partially passing.
    """
    frames = _frames(data)
    feet = _feet(data)
    if not frames:
        return _unmeasurable("no evaluation frames were supplied")
    if not _valid_feet(feet):
        return _unmeasurable("feet must contain at least one non-empty foot name")
    correct = 0
    comparisons = 0
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict):
            return _unmeasurable(f"frame {index} is not a JSON object")
        predicted = frame.get("foot_contacts")
        reference = frame.get("reference_foot_contacts")
        if not isinstance(predicted, dict) or not isinstance(reference, dict):
            return _unmeasurable(
                f"frame {index} lacks foot_contacts or reference_foot_contacts"
            )
        for foot in feet:
            if (
                foot not in predicted
                or foot not in reference
                or not isinstance(predicted[foot], bool)
                or not isinstance(reference[foot], bool)
            ):
                return _unmeasurable(
                    f"frame {index} lacks boolean contact labels for {foot!r}"
                )
            comparisons += 1
            correct += int(predicted[foot] == reference[foot])
    if comparisons == 0:
        return _unmeasurable("no foot-contact comparisons were available")
    return {
        "status": "measured",
        "value": correct / comparisons,
        "unit": "ratio",
        "definition": (
            "correct boolean foot-contact predictions divided by all "
            "frame-foot comparisons"
        ),
        "details": {"correct": correct, "comparisons": comparisons},
    }


def _point_inside_or_on_polygon(point: np.ndarray, polygon: np.ndarray) -> bool:
    x, y = point
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        on_segment = (
            abs(cross) <= 1e-12
            and min(x1, x2) - 1e-12 <= x <= max(x1, x2) + 1e-12
            and min(y1, y2) - 1e-12 <= y <= max(y1, y2) + 1e-12
        )
        if on_segment:
            return True
        if (y1 > y) != (y2 > y):
            x_cross = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < x_cross:
                inside = not inside
    return inside


def _segment_distance(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom == 0.0:
        return float(np.linalg.norm(point - a))
    t = float(np.dot(point - a, ab) / denom)
    t = max(0.0, min(1.0, t))
    return float(np.linalg.norm(point - (a + t * ab)))


def _convex_hull(points: np.ndarray) -> np.ndarray:
    unique = sorted({(float(p[0]), float(p[1])) for p in points})
    if len(unique) <= 1:
        return np.asarray(unique, dtype=float)

    def cross(origin, a, b):
        return (
            (a[0] - origin[0]) * (b[1] - origin[1])
            - (a[1] - origin[1]) * (b[0] - origin[0])
        )

    lower: list[tuple[float, float]] = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    hull = lower[:-1] + upper[:-1]
    return np.asarray(hull, dtype=float)


def _signed_support_margin(point: np.ndarray, support: np.ndarray) -> float:
    if len(support) == 1:
        distance = float(np.linalg.norm(point - support[0]))
        return 0.0 if distance <= 1e-12 else -distance
    hull = _convex_hull(support)
    if len(hull) <= 2:
        distance = _segment_distance(point, hull[0], hull[-1])
        return 0.0 if distance <= 1e-12 else -distance
    edge_distances = [
        _segment_distance(point, hull[i], hull[(i + 1) % len(hull)])
        for i in range(len(hull))
    ]
    nearest = min(edge_distances)
    if _point_inside_or_on_polygon(point, hull):
        return nearest
    return -nearest


def _support_points_for_foot(frame: dict[str, Any], foot: str) -> list[np.ndarray]:
    joints = frame.get("joints")
    if not isinstance(joints, dict):
        raise ValueError("frame lacks a joints object")
    points: list[np.ndarray] = []
    toe = joints.get(f"{foot}_toe")
    heel = joints.get(f"{foot}_heel")
    if toe is not None and heel is not None:
        points.append(_finite_vector(toe))
        points.append(_finite_vector(heel))
        return points
    for suffix in ("foot", "ankle"):
        value = joints.get(f"{foot}_{suffix}")
        if value is not None:
            points.append(_finite_vector(value))
            return points
    raise ValueError(f"no support-point joints are available for {foot!r}")


def stability_margin(data: dict[str, Any]) -> dict[str, Any]:
    """Signed distance from projected center of mass to the support hull.

    The value reported for a sequence is the minimum per-frame margin (the
    weakest frame). Positive means the projected center of mass is inside
    the support hull, zero means on its boundary (or exactly on a
    degenerate point/line support), and negative means outside it.
    """
    frames = _frames(data)
    feet = _feet(data)
    axis_name = data.get("vertical_axis")
    if not frames:
        return _unmeasurable("no evaluation frames were supplied")
    if not _valid_feet(feet):
        return _unmeasurable("feet must contain at least one non-empty foot name")
    if axis_name not in _AXIS_INDEX:
        return _unmeasurable("vertical_axis must be explicitly set to x, y, or z")
    vertical = _AXIS_INDEX[axis_name]
    horizontal = [index for index in range(3) if index != vertical]
    margins: list[float] = []
    airborne_frames = 0
    try:
        for frame_index, frame in enumerate(frames):
            if not isinstance(frame, dict):
                return _unmeasurable(f"frame {frame_index} is not a JSON object")
            contacts = frame.get("foot_contacts")
            if not isinstance(contacts, dict):
                return _unmeasurable(f"frame {frame_index} lacks foot_contacts")
            active = [
                foot for foot in feet
                if isinstance(contacts.get(foot), bool) and contacts[foot]
            ]
            unknown = [
                foot for foot in feet
                if not isinstance(contacts.get(foot), bool)
            ]
            if unknown:
                return _unmeasurable(
                    f"frame {frame_index} lacks boolean contact labels "
                    f"for {unknown[0]!r}"
                )
            if not active:
                airborne_frames += 1
                continue
            com = _finite_vector(frame.get("center_of_mass"))
            support = []
            for foot in active:
                support.extend(_support_points_for_foot(frame, foot))
            projected_com = np.asarray([com[horizontal[0]], com[horizontal[1]]])
            projected_support = np.asarray(
                [
                    [point[horizontal[0]], point[horizontal[1]]]
                    for point in support
                ],
                dtype=float,
            )
            margins.append(_signed_support_margin(projected_com, projected_support))
    except (TypeError, ValueError) as exc:
        return _unmeasurable(f"invalid stability input: {exc}")
    if not margins:
        return _unmeasurable(
            "no frame had both a center of mass and an active support contact"
        )
    return {
        "status": "measured",
        "value": min(margins),
        "unit": data.get("coordinate_unit", "coordinate units"),
        "definition": (
            "minimum signed horizontal distance from the projected center "
            "of mass to the convex hull of active foot support points"
        ),
        "details": {
            "frames_measured": len(margins),
            "airborne_frames_skipped": airborne_frames,
            "mean_margin": sum(margins) / len(margins),
            "per_frame": margins,
        },
    }


def body_shape_consistency(data: dict[str, Any]) -> dict[str, Any]:
    """Maximum normalized bone-length variation across the sequence.

    For each declared skeleton bone, lengths are computed in every frame
    where both endpoint positions are finite. The bone score is
    ``(max_length - min_length) / median_length``. The sequence value is
    the maximum bone score; lower is more consistent.
    """
    frames = _frames(data)
    skeleton = data.get("skeleton")
    if len(frames) < 2:
        return _unmeasurable("at least two evaluation frames are required")
    if not isinstance(skeleton, list) or not skeleton:
        return _unmeasurable("skeleton must declare at least one bone")
    bone_scores: dict[str, float] = {}
    bone_details: dict[str, dict[str, float | int]] = {}
    invalid_bones: list[str] = []
    for item in skeleton:
        valid_bone = (
            isinstance(item, (list, tuple))
            and len(item) == 2
            and all(isinstance(joint, str) and joint for joint in item)
        )
        if not valid_bone:
            invalid_bones.append(repr(item))
            continue
        start, end = item
        name = f"{start}-{end}"
        lengths: list[float] = []
        try:
            for frame in frames:
                if not isinstance(frame, dict):
                    raise ValueError("frame is not a JSON object")
                joints = frame.get("joints")
                if not isinstance(joints, dict):
                    raise ValueError("frame lacks a joints object")
                a = _finite_vector(joints.get(start))
                b = _finite_vector(joints.get(end))
                lengths.append(float(np.linalg.norm(b - a)))
        except (TypeError, ValueError):
            invalid_bones.append(name)
            continue
        if min(lengths) <= 0.0:
            invalid_bones.append(name)
            continue
        median = float(np.median(lengths))
        score = (max(lengths) - min(lengths)) / median
        bone_scores[name] = score
        bone_details[name] = {
            "frames": len(lengths),
            "min_length": min(lengths),
            "max_length": max(lengths),
            "median_length": median,
            "normalized_variation": score,
        }
    if not bone_scores:
        reason = "no skeleton bone had finite endpoint positions in every frame"
        if invalid_bones:
            reason += f"; invalid or incomplete bones: {', '.join(invalid_bones)}"
        return _unmeasurable(reason)
    value = max(bone_scores.values())
    return {
        "status": "measured",
        "value": value,
        "unit": "ratio",
        "definition": (
            "maximum per-bone normalized length variation, where each bone "
            "variation is (maximum length - minimum length) / median length"
        ),
        "details": {
            "bones_measured": len(bone_scores),
            "bones_skipped": invalid_bones,
            "per_bone": bone_details,
        },
    }


def evaluate_sequence(data: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a pose sequence and return strict-JSON-compatible results."""
    if not isinstance(data, dict):
        raise ValueError("evaluation input must be a JSON object")
    return {
        "schema_version": 1,
        "metric_names": list(METRIC_NAMES),
        "metrics": {
            "foot_contact_correctness": foot_contact_correctness(data),
            "stability_margin": stability_margin(data),
            "body_shape_consistency": body_shape_consistency(data),
        },
    }


def load_evaluation_file(path: str) -> dict[str, Any]:
    if os.path.getsize(path) > MAX_EVALUATION_FILE_BYTES:
        raise ValueError(
            f"evaluation file is too large (max {MAX_EVALUATION_FILE_BYTES} bytes)"
        )
    with open(path, encoding="utf-8") as handle:
        return json.load(
            handle,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON constant: {value}")
            ),
        )


def evaluation_json(data: dict[str, Any], *, indent: int | None = 2) -> str:
    return json.dumps(data, indent=indent, ensure_ascii=False, allow_nan=False)
