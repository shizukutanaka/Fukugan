"""Calibration tests use synthetic checkerboard views: a planar board
texture warped by known homographies. No real camera is involved, but
the full OpenCV detection + calibration path runs for real."""

import io
import json
import os
import zipfile
import zlib

import cv2
import numpy as np
import pytest

import fukugan.pipeline as pipeline_mod
from fukugan.calibrate import (
    MAX_JSON_FILE_BYTES,
    CalibrationResult,
    board_object_points,
    calibrate_pair,
    find_board,
    load_calibration,
    rectification_maps,
    save_calibration,
)
from fukugan.compose import StereoComposer
from fukugan.config import Config
from fukugan.encoder import EncoderChoice
from fukugan.pipeline import Pipeline

PATTERN = (9, 6)  # inner corners
SQUARE_PX = 40


def board_texture() -> np.ndarray:
    cols, rows = PATTERN[0] + 1, PATTERN[1] + 1
    tex = np.zeros((rows * SQUARE_PX, cols * SQUARE_PX), dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                tex[r * SQUARE_PX:(r + 1) * SQUARE_PX,
                    c * SQUARE_PX:(c + 1) * SQUARE_PX] = 255
    return tex


def render_view(tex: np.ndarray, quad: np.ndarray,
                size=(640, 480)) -> np.ndarray:
    h, w = tex.shape
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    m = cv2.getPerspectiveTransform(src, quad.astype(np.float32))
    canvas = np.full((size[1], size[0]), 200, dtype=np.uint8)
    warped = cv2.warpPerspective(tex, m, size, dst=canvas,
                                 borderMode=cv2.BORDER_TRANSPARENT)
    return cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)


def make_pairs(n: int = 6, shift: int = 28):
    tex = board_texture()
    rng = np.random.default_rng(7)
    left_views, right_views = [], []
    for i in range(n):
        cx, cy = 320 + rng.integers(-30, 30), 240 + rng.integers(-20, 20)
        bw, bh = 340 + rng.integers(-30, 30), 235 + rng.integers(-20, 20)
        tilt = rng.integers(-25, 25)
        quad = np.float32([
            [cx - bw / 2, cy - bh / 2 + tilt],
            [cx + bw / 2, cy - bh / 2 - tilt],
            [cx + bw / 2 - tilt, cy + bh / 2],
            [cx - bw / 2 + tilt, cy + bh / 2],
        ])
        left_views.append(render_view(tex, quad))
        right_views.append(render_view(tex, quad + np.float32([shift, 3])))
    return left_views, right_views


def synthetic_result() -> CalibrationResult:
    return CalibrationResult(
        image_size=(64, 48),
        left_camera_matrix=np.array(
            [[50.0, 0.0, 32.0], [0.0, 50.0, 24.0], [0.0, 0.0, 1.0]]
        ),
        left_distortion=np.zeros((1, 5)),
        right_camera_matrix=np.array(
            [[51.0, 0.0, 31.0], [0.0, 51.0, 24.0], [0.0, 0.0, 1.0]]
        ),
        right_distortion=np.zeros((1, 5)),
        rotation=np.eye(3),
        translation=np.array([[60.0], [0.0], [0.0]]),
        left_error=0.1,
        right_error=0.2,
        stereo_error=0.3,
    )


def calibration_payload() -> dict:
    result = synthetic_result()
    return {
        "image_size": list(result.image_size),
        "left_camera_matrix": result.left_camera_matrix.tolist(),
        "left_distortion": result.left_distortion.tolist(),
        "right_camera_matrix": result.right_camera_matrix.tolist(),
        "right_distortion": result.right_distortion.tolist(),
        "rotation": result.rotation.tolist(),
        "translation": result.translation.tolist(),
        "left_error": result.left_error,
        "right_error": result.right_error,
        "stereo_error": result.stereo_error,
        "baseline_mm": result.baseline_mm,
    }


def write_calibration_raw(directory, raw: str) -> None:
    (directory / "calibration.json").write_text(raw, encoding="utf-8")
    zero_map = np.zeros((48, 64), dtype=np.float32)
    np.savez_compressed(
        directory / "maps.npz",
        lmapx=zero_map, lmapy=zero_map, rmapx=zero_map, rmapy=zero_map,
    )


def write_calibration_payload(directory, payload: dict) -> None:
    write_calibration_raw(directory, json.dumps(payload))


def rewrite_rectification_archive(directory, transform) -> None:
    path = directory / "maps.npz"
    with zipfile.ZipFile(path) as archive:
        entries = {
            name: archive.read(name) for name in archive.namelist()
        }
    transform(entries)
    with zipfile.ZipFile(
        path, "w", compression=zipfile.ZIP_STORED
    ) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)


def valid_rectification_arrays(dtype=np.float32) -> dict:
    zero_map = np.zeros((48, 64), dtype=dtype)
    return {
        "lmapx": zero_map.copy(),
        "lmapy": zero_map.copy(),
        "rmapx": zero_map.copy(),
        "rmapy": zero_map.copy(),
    }


def npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


def npy_bytes_with_declared_shape(shape_text: str) -> bytes:
    zero_map = np.zeros((48, 64), dtype=np.float32)
    valid_member = npy_bytes(zero_map)
    header_size = int.from_bytes(valid_member[8:10], "little")
    core = (
        "{'descr': '<f4', 'fortran_order': False, 'shape': "
        + shape_text + ", }"
    )
    header = (
        core + " " * (header_size - len(core) - 1) + "\n"
    ).encode("latin1")
    assert len(header) == header_size
    data_end = 10 + header_size
    return valid_member[:10] + header + valid_member[data_end:]


def write_declared_shape_rectification_archive(
    path, shape_text: str, declared_file_size: int | None = None
) -> None:
    zero_map = np.zeros((48, 64), dtype=np.float32)
    valid_member = npy_bytes(zero_map)
    damaged_member = npy_bytes_with_declared_shape(shape_text)
    with zipfile.ZipFile(
        path, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        archive.writestr("lmapx.npy", damaged_member)
        for key in ("lmapy", "rmapx", "rmapy"):
            archive.writestr(f"{key}.npy", valid_member)

    if declared_file_size is None:
        return
    data = bytearray(path.read_bytes())
    local_header = data.find(b"PK\x03\x04")
    central_header = data.find(b"PK\x01\x02")
    size_bytes = declared_file_size.to_bytes(4, "little")
    data[local_header + 22:local_header + 26] = size_bytes
    data[central_header + 24:central_header + 28] = size_bytes
    path.write_bytes(data)


def block_large_allocations(monkeypatch) -> None:
    real_ndarray = np.ndarray

    def fail_large_allocation(shape, dtype=None, *args, **kwargs):
        try:
            elements = int(shape)
        except (TypeError, ValueError):
            elements = 0
        if elements > 48 * 64:
            raise AssertionError("large array allocation was attempted")
        return real_ndarray(shape, dtype=dtype, *args, **kwargs)

    monkeypatch.setattr(np, "ndarray", fail_large_allocation)


def write_crc_mismatched_rectification_archive(path) -> None:
    zero_map = np.zeros((48, 64), dtype=np.float32)
    valid_member = npy_bytes(zero_map)
    damaged_member = bytearray(valid_member)
    header_size = int.from_bytes(damaged_member[8:10], "little")
    damaged_member[8:10] = (header_size - 1).to_bytes(2, "little")
    with zipfile.ZipFile(
        path, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        archive.writestr("lmapx.npy", bytes(damaged_member))
        for key in ("lmapy", "rmapx", "rmapy"):
            archive.writestr(f"{key}.npy", valid_member)

    data = bytearray(path.read_bytes())
    crc = zlib.crc32(valid_member).to_bytes(4, "little")
    local_header = data.find(b"PK\x03\x04")
    central_header = data.find(b"PK\x01\x02")
    data[local_header + 14:local_header + 18] = crc
    data[central_header + 16:central_header + 20] = crc
    path.write_bytes(data)


def test_board_object_points_shape():
    objp = board_object_points(9, 6, 25.0)
    assert objp.shape == (54, 3)
    assert objp[1, 0] == 25.0
    assert objp[0, 2] == 0.0


def test_find_board_on_rendered_view():
    tex = board_texture()
    quad = np.float32([[120, 90], [520, 90], [520, 330], [120, 330]])
    view = render_view(tex, quad)
    found, corners = find_board(cv2.cvtColor(view, cv2.COLOR_BGR2GRAY),
                                PATTERN)
    assert found
    assert corners.reshape(-1, 2).shape == (54, 2)


def test_find_board_rejects_blank_image():
    blank = np.full((480, 640), 128, dtype=np.uint8)
    found, _ = find_board(blank, PATTERN)
    assert not found


def test_calibrate_pair_end_to_end(tmp_path):
    left, right = make_pairs()
    result, notes = calibrate_pair(left, right, pattern_size=PATTERN,
                                   square_mm=25.0)
    assert np.isfinite(result.stereo_error)
    assert result.stereo_error < 5.0  # generous bound for synthetic views
    assert result.baseline_mm > 0
    assert result.left_camera_matrix.shape == (3, 3)
    assert any("pairs" in n for n in notes)

    (lmapx, lmapy), (rmapx, rmapy) = rectification_maps(result)
    assert lmapx.shape == (480, 640)
    assert rmapy.shape == (480, 640)

    save_calibration(result, str(tmp_path))
    loaded, maps, warnings = load_calibration(str(tmp_path))
    assert loaded.image_size == result.image_size
    assert np.allclose(loaded.translation, result.translation)
    assert maps[0][0].shape == (480, 640)


def test_calibrate_pair_requires_enough_pairs():
    left, right = make_pairs(n=2)
    with pytest.raises(ValueError, match="at least 5"):
        calibrate_pair(left, right, pattern_size=PATTERN)


@pytest.mark.parametrize(
    "square_mm",
    [float("nan"), float("inf"), float("-inf"), 0.0, -25.0],
)
def test_calibrate_pair_rejects_bad_square_mm(square_mm):
    with pytest.raises(ValueError, match="square_mm must be a positive"):
        calibrate_pair([], [], square_mm=square_mm)


@pytest.mark.parametrize(
    "pattern_size",
    [(0, 6), (9, 0), (-3, 6), (9,), (9.5, 6), (True, 6)],
)
def test_calibrate_pair_rejects_bad_pattern_size(pattern_size):
    with pytest.raises(ValueError, match="pattern_size must contain"):
        calibrate_pair([], [], pattern_size=pattern_size)


def test_calibrate_pair_rejects_oversized_pattern():
    # 100000x100000 corners would make board_object_points try to
    # allocate ~112 GiB; it must be a reasoned ValueError instead.
    with pytest.raises(ValueError, match="too many corners"):
        calibrate_pair([], [], pattern_size=(100000, 100000))


def test_calibrate_pair_rejects_mismatched_counts():
    left, right = make_pairs(n=3)
    with pytest.raises(ValueError, match="differ"):
        calibrate_pair(left, right[:2], pattern_size=PATTERN)


def test_calibrate_pair_rejects_mismatched_eye_dimensions():
    left = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(5)]
    right = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(5)]
    right[4] = np.zeros((360, 480, 3), dtype=np.uint8)
    with pytest.raises(
        ValueError, match="pair 4: left/right image sizes differ"
    ):
        calibrate_pair(left, right, pattern_size=PATTERN)


def test_calibrate_pair_rejects_inconsistent_dimensions_across_pairs():
    left = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(5)]
    right = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(5)]
    left[3] = np.zeros((360, 640, 3), dtype=np.uint8)
    right[3] = np.zeros((360, 640, 3), dtype=np.uint8)
    with pytest.raises(
        ValueError, match="pair 3: image size .* differs from earlier pairs"
    ):
        calibrate_pair(left, right, pattern_size=PATTERN)


def test_save_load_roundtrip_accepts_valid_calibration(tmp_path):
    result = synthetic_result()
    save_calibration(result, str(tmp_path))
    loaded, maps, warnings = load_calibration(str(tmp_path))
    assert warnings == []
    assert loaded.image_size == result.image_size
    assert loaded.left_distortion.shape == (1, 5)
    assert loaded.translation.shape == (3, 1)
    assert np.allclose(loaded.left_camera_matrix, result.left_camera_matrix)
    assert np.allclose(loaded.translation, result.translation)
    assert maps[0][0].shape == (48, 64)


def test_save_calibration_json_write_failure_preserves_existing_files(
    tmp_path, monkeypatch
):
    save_calibration(synthetic_result(), str(tmp_path))
    json_path = tmp_path / "calibration.json"
    maps_path = tmp_path / "maps.npz"
    original_json = json_path.read_bytes()
    original_maps = maps_path.read_bytes()

    def partial_dump(data, fh, indent=None, allow_nan=True):
        fh.write('{"image_size": [64, 48], "left_camera_matrix"')
        fh.flush()
        raise OSError("simulated disk full during json write")

    monkeypatch.setattr(json, "dump", partial_dump)
    replacement = synthetic_result()
    replacement.left_camera_matrix[0, 0] = 70.0
    with pytest.raises(OSError, match="simulated disk full"):
        save_calibration(replacement, str(tmp_path))

    assert json_path.read_bytes() == original_json
    assert maps_path.read_bytes() == original_maps
    loaded, _, _ = load_calibration(str(tmp_path))
    assert loaded.left_camera_matrix[0, 0] == 50.0
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "calibration.json", "maps.npz"
    ]


def test_save_calibration_npz_write_failure_preserves_existing_files(
    tmp_path, monkeypatch
):
    save_calibration(synthetic_result(), str(tmp_path))
    json_path = tmp_path / "calibration.json"
    maps_path = tmp_path / "maps.npz"
    original_json = json_path.read_bytes()
    original_maps = maps_path.read_bytes()

    def partial_savez(file, **arrays):
        if hasattr(file, "write"):
            file.write(b"PK\x03\x04partial-npz")
            file.flush()
        else:
            with open(file, "wb") as fh:
                fh.write(b"PK\x03\x04partial-npz")
        raise OSError("simulated disk full during npz write")

    monkeypatch.setattr(np, "savez_compressed", partial_savez)
    replacement = synthetic_result()
    replacement.left_camera_matrix[0, 0] = 70.0
    with pytest.raises(OSError, match="simulated disk full"):
        save_calibration(replacement, str(tmp_path))

    assert json_path.read_bytes() == original_json
    assert maps_path.read_bytes() == original_maps
    loaded, _, _ = load_calibration(str(tmp_path))
    assert loaded.left_camera_matrix[0, 0] == 50.0
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "calibration.json", "maps.npz"
    ]


def test_interrupted_paired_calibration_write_cannot_load_mixed_generation(
    tmp_path, monkeypatch
):
    save_calibration(synthetic_result(), str(tmp_path))
    replacement = synthetic_result()
    replacement.left_camera_matrix[0, 0] = 70.0

    real_replace = os.replace
    replacements = 0

    def crash_between_replacements(src, dst):
        nonlocal replacements
        replacements += 1
        if replacements == 1:
            return real_replace(src, dst)
        raise OSError("simulated crash between paired-file replacements")

    monkeypatch.setattr(os, "replace", crash_between_replacements)
    with pytest.raises(OSError, match="simulated crash"):
        save_calibration(replacement, str(tmp_path))
    monkeypatch.undo()

    with pytest.raises(ValueError, match="different writes"):
        load_calibration(str(tmp_path))


def test_interrupted_write_after_legacy_calibration_rejects_one_sided_token(
    tmp_path, monkeypatch
):
    write_calibration_payload(tmp_path, calibration_payload())
    write_identity_rectification_archive(tmp_path)
    load_calibration(str(tmp_path))

    replacement = synthetic_result()
    replacement.left_camera_matrix[0, 0] = 70.0
    real_replace = os.replace
    replacements = 0

    def crash_between_replacements(src, dst):
        nonlocal replacements
        replacements += 1
        if replacements == 1:
            return real_replace(src, dst)
        raise OSError("simulated crash between paired-file replacements")

    monkeypatch.setattr(os, "replace", crash_between_replacements)
    with pytest.raises(OSError, match="simulated crash"):
        save_calibration(replacement, str(tmp_path))
    monkeypatch.undo()

    with pytest.raises(ValueError, match="only one file carries a write token"):
        load_calibration(str(tmp_path))


@pytest.mark.parametrize(
    "field, value",
    [
        ("stereo_error", float("nan")),
        ("left_error", float("inf")),
        ("right_error", float("-inf")),
    ],
)
def test_save_calibration_rejects_non_finite_values(tmp_path, field, value):
    result = synthetic_result()
    setattr(result, field, value)
    with pytest.raises(ValueError, match="Out of range float values"):
        save_calibration(result, str(tmp_path))
    # The rejected write leaves nothing behind: no output, no temp files.
    assert list(tmp_path.iterdir()) == []


def test_save_calibration_non_finite_preserves_existing_files(tmp_path):
    save_calibration(synthetic_result(), str(tmp_path))
    json_path = tmp_path / "calibration.json"
    maps_path = tmp_path / "maps.npz"
    original_json = json_path.read_bytes()
    original_maps = maps_path.read_bytes()

    replacement = synthetic_result()
    replacement.stereo_error = float("nan")
    with pytest.raises(ValueError, match="Out of range float values"):
        save_calibration(replacement, str(tmp_path))

    assert json_path.read_bytes() == original_json
    assert maps_path.read_bytes() == original_maps
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "calibration.json", "maps.npz"
    ]


@pytest.mark.parametrize(
    "raw, type_name",
    [
        ("[]", "list"),
        ('"x"', "str"),
        ("123", "int"),
        ("null", "NoneType"),
        ("true", "bool"),
    ],
)
def test_load_calibration_rejects_non_object_root(tmp_path, raw, type_name):
    write_calibration_raw(tmp_path, raw)
    with pytest.raises(
        ValueError,
        match=f"root must be a JSON object, got {type_name}",
    ):
        load_calibration(str(tmp_path))


def test_load_calibration_rejects_nan_camera_matrix(tmp_path):
    payload = calibration_payload()
    payload["left_camera_matrix"][0][0] = float("nan")
    write_calibration_payload(tmp_path, payload)
    with pytest.raises(ValueError, match="left_camera_matrix.*NaN"):
        load_calibration(str(tmp_path))


def test_load_calibration_rejects_infinite_error(tmp_path):
    payload = calibration_payload()
    payload["right_error"] = float("inf")
    write_calibration_payload(tmp_path, payload)
    with pytest.raises(ValueError, match="right_error.*finite"):
        load_calibration(str(tmp_path))


def test_load_calibration_rejects_wrong_matrix_shape(tmp_path):
    payload = calibration_payload()
    payload["right_camera_matrix"] = [[1.0]]
    write_calibration_payload(tmp_path, payload)
    with pytest.raises(ValueError, match="right_camera_matrix.*shape"):
        load_calibration(str(tmp_path))


@pytest.mark.parametrize(
    "key, value, match",
    [
        ("left_distortion", [[0.0, 0.0], [0.0, 0.0]], "left_distortion"),
        ("translation", [1.0, 2.0], "translation"),
        ("image_size", [640, 0], "image_size"),
        ("stereo_error", -0.1, "stereo_error.*non-negative"),
    ],
)
def test_load_calibration_rejects_invalid_shapes_and_values(
    tmp_path, key, value, match
):
    payload = calibration_payload()
    payload[key] = value
    write_calibration_payload(tmp_path, payload)
    with pytest.raises(ValueError, match=match):
        load_calibration(str(tmp_path))


@pytest.mark.parametrize("image_size", [[32767, 1], [1, 32767]])
def test_load_calibration_rejects_remap_dimension_limit(tmp_path, image_size):
    payload = calibration_payload()
    payload["image_size"] = image_size
    write_calibration_payload(tmp_path, payload)
    with pytest.raises(ValueError, match="image_size.*below 32767"):
        load_calibration(str(tmp_path))


@pytest.mark.parametrize("image_size", [[32766, 1], [1, 32766]])
def test_load_calibration_accepts_largest_remap_dimension(tmp_path, image_size):
    payload = calibration_payload()
    payload["image_size"] = image_size
    write_calibration_payload(tmp_path, payload)
    shape = (image_size[1], image_size[0])
    arrays = {
        key: np.zeros(shape, dtype=np.float32)
        for key in ("lmapx", "lmapy", "rmapx", "rmapy")
    }
    np.savez_compressed(tmp_path / "maps.npz", **arrays)

    loaded, maps, warnings = load_calibration(str(tmp_path))

    assert loaded.image_size == tuple(image_size)
    assert maps[0][0].shape == shape
    assert warnings == []


def test_load_calibration_rejects_missing_rectification_map_key(tmp_path):
    write_calibration_payload(tmp_path, calibration_payload())
    arrays = valid_rectification_arrays()
    del arrays["rmapy"]
    np.savez_compressed(tmp_path / "maps.npz", **arrays)
    with pytest.raises(ValueError, match="maps\\.npz.*missing keys.*rmapy"):
        load_calibration(str(tmp_path))


@pytest.mark.parametrize("raw", [b"", b"not a zip archive"])
def test_load_calibration_rejects_corrupt_rectification_maps(tmp_path, raw):
    write_calibration_payload(tmp_path, calibration_payload())
    (tmp_path / "maps.npz").write_bytes(raw)
    with pytest.raises(ValueError, match="maps\\.npz.*could not be loaded"):
        load_calibration(str(tmp_path))


@pytest.mark.parametrize("dtype", [np.float64, np.int32])
def test_load_calibration_rejects_unexpected_rectification_map_dtype(
    tmp_path, dtype
):
    write_calibration_payload(tmp_path, calibration_payload())
    np.savez_compressed(
        tmp_path / "maps.npz", **valid_rectification_arrays(dtype=dtype)
    )
    with pytest.raises(ValueError, match="lmapx.*dtype float32"):
        load_calibration(str(tmp_path))


def test_load_calibration_rejects_wrong_rectification_map_shape(tmp_path):
    write_calibration_payload(tmp_path, calibration_payload())
    arrays = {
        key: np.zeros((24, 32), dtype=np.float32)
        for key in ("lmapx", "lmapy", "rmapx", "rmapy")
    }
    np.savez_compressed(tmp_path / "maps.npz", **arrays)
    with pytest.raises(ValueError, match="lmapx.*shape"):
        load_calibration(str(tmp_path))


def test_load_calibration_rejects_mismatched_rectification_map_shapes(tmp_path):
    write_calibration_payload(tmp_path, calibration_payload())
    arrays = valid_rectification_arrays()
    arrays["lmapy"] = np.zeros((24, 32), dtype=np.float32)
    np.savez_compressed(tmp_path / "maps.npz", **arrays)
    with pytest.raises(ValueError, match="lmapy.*shape"):
        load_calibration(str(tmp_path))


def test_load_calibration_rejects_non_finite_rectification_maps(tmp_path):
    write_calibration_payload(tmp_path, calibration_payload())
    arrays = valid_rectification_arrays()
    arrays["lmapx"].fill(np.nan)
    np.savez_compressed(tmp_path / "maps.npz", **arrays)
    with pytest.raises(ValueError, match="lmapx.*NaN or infinite"):
        load_calibration(str(tmp_path))


@pytest.mark.parametrize("value", [32768.0, -32768.0, 1.0e20])
def test_load_calibration_rejects_unrepresentable_rectification_coordinate(
    tmp_path, value
):
    write_calibration_payload(tmp_path, calibration_payload())
    arrays = valid_rectification_arrays()
    arrays["lmapx"][0, 0] = value
    np.savez_compressed(tmp_path / "maps.npz", **arrays)
    with pytest.raises(ValueError, match="lmapx.*coordinates outside"):
        load_calibration(str(tmp_path))


@pytest.mark.parametrize("value", [-32767.0, 32767.0])
def test_load_calibration_accepts_representable_rectification_coordinate(
    tmp_path, value
):
    write_calibration_payload(tmp_path, calibration_payload())
    arrays = valid_rectification_arrays()
    arrays["lmapx"][0, 0] = value
    np.savez_compressed(tmp_path / "maps.npz", **arrays)

    _, maps, warnings = load_calibration(str(tmp_path))

    assert warnings == []
    assert maps[0][0][0, 0] == np.float32(value)


def test_load_calibration_rejects_damaged_rectification_member(tmp_path):
    write_calibration_payload(tmp_path, calibration_payload())

    def corrupt_magic(entries):
        member = bytearray(entries["lmapx.npy"])
        member[:6] = b"xxxxxx"
        entries["lmapx.npy"] = bytes(member)

    rewrite_rectification_archive(tmp_path, corrupt_magic)
    with pytest.raises(ValueError, match="maps\\.npz could not be loaded"):
        load_calibration(str(tmp_path))


def test_load_calibration_rejects_rectification_data_length_before_allocation(
    tmp_path, monkeypatch
):
    write_calibration_payload(tmp_path, calibration_payload())
    write_declared_shape_rectification_archive(
        tmp_path / "maps.npz", "(1000000, 64)"
    )
    block_large_allocations(monkeypatch)
    with pytest.raises(ValueError, match="data length mismatch"):
        load_calibration(str(tmp_path))


def test_load_calibration_rejects_oversized_rectification_shape_before_allocation(
    tmp_path, monkeypatch
):
    write_calibration_payload(tmp_path, calibration_payload())
    shape_text = "(1000000, 64)"
    declared_nbytes = 1000000 * 64 * np.dtype(np.float32).itemsize
    header_size = int.from_bytes(
        npy_bytes_with_declared_shape(shape_text)[8:10], "little"
    )
    write_declared_shape_rectification_archive(
        tmp_path / "maps.npz", shape_text,
        declared_file_size=10 + header_size + declared_nbytes,
    )
    block_large_allocations(monkeypatch)
    with pytest.raises(ValueError, match="must have shape"):
        load_calibration(str(tmp_path))


def test_load_calibration_rejects_inflated_rectification_member_before_allocation(
    tmp_path, monkeypatch
):
    payload = calibration_payload()
    payload["image_size"] = [32766, 32766]
    write_calibration_payload(tmp_path, payload)
    shape_text = "(32766, 32766)"
    declared_nbytes = 32766 * 32766 * np.dtype(np.float32).itemsize
    header_size = int.from_bytes(
        npy_bytes_with_declared_shape(shape_text)[8:10], "little"
    )
    write_declared_shape_rectification_archive(
        tmp_path / "maps.npz", shape_text,
        declared_file_size=10 + header_size + declared_nbytes,
    )
    block_large_allocations(monkeypatch)
    with pytest.raises(ValueError, match="archive member declares"):
        load_calibration(str(tmp_path))


def test_load_calibration_rejects_crc_damaged_rectification_map(tmp_path):
    write_calibration_payload(tmp_path, calibration_payload())
    write_crc_mismatched_rectification_archive(tmp_path / "maps.npz")
    with pytest.raises(ValueError, match="maps\\.npz could not be loaded"):
        load_calibration(str(tmp_path))


def test_load_calibration_rejects_bit_damaged_compressed_member(tmp_path):
    write_calibration_payload(tmp_path, calibration_payload())
    path = tmp_path / "maps.npz"
    data = bytearray(path.read_bytes())
    local_header = data.find(b"PK\x03\x04")
    name_len = int.from_bytes(
        data[local_header + 26:local_header + 28], "little"
    )
    extra_len = int.from_bytes(
        data[local_header + 28:local_header + 30], "little"
    )
    payload = local_header + 30 + name_len + extra_len
    data[payload + 1] ^= 0xFF
    path.write_bytes(data)
    with pytest.raises(ValueError, match="maps\\.npz could not be loaded"):
        load_calibration(str(tmp_path))


def test_load_calibration_rejects_unsupported_rectification_compression(tmp_path):
    write_calibration_payload(tmp_path, calibration_payload())
    path = tmp_path / "maps.npz"
    data = bytearray(path.read_bytes())
    local_header = data.find(b"PK\x03\x04")
    central_header = data.find(b"PK\x01\x02")
    data[local_header + 8:local_header + 10] = (99).to_bytes(2, "little")
    data[central_header + 10:central_header + 12] = (99).to_bytes(2, "little")
    path.write_bytes(data)
    with pytest.raises(ValueError, match="maps\\.npz could not be loaded"):
        load_calibration(str(tmp_path))


def test_load_calibration_rejects_unsupported_rectification_archive_version(tmp_path):
    write_calibration_payload(tmp_path, calibration_payload())
    path = tmp_path / "maps.npz"
    data = bytearray(path.read_bytes())
    central_header = data.find(b"PK\x01\x02")
    data[central_header + 6:central_header + 8] = (173).to_bytes(2, "little")
    path.write_bytes(data)
    with pytest.raises(ValueError, match="maps\\.npz could not be loaded"):
        load_calibration(str(tmp_path))


def test_pipeline_corrupt_rectification_maps_degrade_with_reason(tmp_path):
    write_calibration_payload(tmp_path, calibration_payload())
    (tmp_path / "maps.npz").write_bytes(b"")
    cfg = Config.default_virtual()
    cfg.calibration_dir = str(tmp_path)
    pipeline = Pipeline(cfg)
    pipeline._load_calibration()
    assert pipeline._rectify_maps is None
    assert len(pipeline._calibration_warnings) == 1
    assert "could not be loaded" in pipeline._calibration_warnings[0]
    assert "running without rectification" in pipeline._calibration_warnings[0]


def test_pipeline_remap_dimension_limit_degrades_with_reason(tmp_path):
    payload = calibration_payload()
    payload["image_size"] = [32767, 1]
    write_calibration_payload(tmp_path, payload)
    cfg = Config.default_virtual()
    cfg.calibration_dir = str(tmp_path)
    pipeline = Pipeline(cfg)

    pipeline._load_calibration()

    assert pipeline._rectify_maps is None
    assert len(pipeline._calibration_warnings) == 1
    assert "below 32767" in pipeline._calibration_warnings[0]
    assert "running without rectification" in pipeline._calibration_warnings[0]


def write_identity_rectification_archive(
    directory, *, shift_x: float = 0.0
) -> None:
    height, width = 48, 64
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    mapx = np.clip(x + shift_x, 0, width - 1).astype(np.float32)
    arrays = {
        "lmapx": mapx,
        "lmapy": y.copy(),
        "rmapx": mapx.copy(),
        "rmapy": y.copy(),
    }
    np.savez_compressed(directory / "maps.npz", **arrays)


def calibration_pipeline(directory) -> Pipeline:
    cfg = Config.default_virtual()
    cfg.calibration_dir = str(directory)
    pipeline = Pipeline(cfg)
    pipeline._load_calibration()
    return pipeline


def assert_calibration_rejected_before_compose(pipeline, expected: str) -> None:
    assert pipeline._rectify_maps is None
    assert len(pipeline._calibration_warnings) == 1
    warning = pipeline._calibration_warnings[0]
    assert expected in warning
    assert "calibration could not be loaded" in warning
    assert "running without rectification" in warning


def corrupt_left_camera_matrix_nan(payload, arrays) -> None:
    payload["left_camera_matrix"][0][0] = float("nan")


def corrupt_left_camera_matrix_shape(payload, arrays) -> None:
    payload["left_camera_matrix"] = [[1.0]]


def corrupt_rotation_missing(payload, arrays) -> None:
    payload.pop("rotation")


def corrupt_left_map_nan(payload, arrays) -> None:
    arrays["lmapx"][0, 0] = np.nan


def corrupt_left_map_shape(payload, arrays) -> None:
    arrays["lmapx"] = arrays["lmapx"][:, :32].copy()


def corrupt_left_map_extreme(payload, arrays) -> None:
    arrays["lmapx"][0, 0] = 1.0e20


def corrupt_right_map_missing(payload, arrays) -> None:
    arrays.pop("rmapy")


@pytest.mark.parametrize(
    "corrupt, expected",
    [
        (corrupt_left_camera_matrix_nan, "left_camera_matrix"),
        (corrupt_left_camera_matrix_shape, "left_camera_matrix"),
        (corrupt_rotation_missing, "rotation"),
        (corrupt_left_map_nan, "lmapx"),
        (corrupt_left_map_shape, "lmapx"),
        (corrupt_left_map_extreme, "coordinates outside"),
        (corrupt_right_map_missing, "rmapy"),
    ],
)
def test_pipeline_rejects_broken_calibration_before_compose(
    tmp_path, corrupt, expected
):
    payload = calibration_payload()
    arrays = valid_rectification_arrays()
    corrupt(payload, arrays)
    write_calibration_payload(tmp_path, payload)
    np.savez_compressed(tmp_path / "maps.npz", **arrays)

    pipeline = calibration_pipeline(tmp_path)

    assert_calibration_rejected_before_compose(pipeline, expected)


def test_pipeline_rejects_missing_rectification_archive_before_compose(tmp_path):
    write_calibration_payload(tmp_path, calibration_payload())
    (tmp_path / "maps.npz").unlink()

    pipeline = calibration_pipeline(tmp_path)

    assert_calibration_rejected_before_compose(pipeline, "maps.npz")


def test_pipeline_loaded_calibration_maps_reach_the_composer(tmp_path):
    write_calibration_payload(tmp_path, calibration_payload())
    write_identity_rectification_archive(tmp_path, shift_x=1.0)

    pipeline = calibration_pipeline(tmp_path)

    assert pipeline._calibration_warnings == []
    assert pipeline._rectify_maps is not None
    composer = StereoComposer(
        128, 48, rectify_maps=pipeline._rectify_maps
    )
    left = np.zeros((48, 64, 3), dtype=np.uint8)
    right = np.zeros((48, 64, 3), dtype=np.uint8)
    left[24, 32] = (255, 255, 255)
    right[24, 32] = (255, 255, 255)

    frame, reasons = composer.compose_with_fallback([left, right], (0, 1), 0)

    assert reasons == []
    assert frame is not None
    assert frame[24, 31, 0] == 255
    assert frame[24, 32, 0] == 0
    assert frame[24, 64 + 31, 0] == 255
    assert frame[24, 64 + 32, 0] == 0


def test_pipeline_start_surfaces_rejected_calibration_reason(
    tmp_path, monkeypatch
):
    write_calibration_payload(tmp_path, calibration_payload())
    arrays = valid_rectification_arrays()
    arrays["lmapx"][0, 0] = np.nan
    np.savez_compressed(tmp_path / "maps.npz", **arrays)
    cfg = Config.default_virtual()
    cfg.calibration_dir = str(tmp_path)
    monkeypatch.setattr(
        pipeline_mod,
        "select_encoder",
        lambda preference, preset: EncoderChoice("libx264", False, "test"),
    )
    monkeypatch.setattr(Pipeline, "_start_ffmpeg", lambda self: None)
    pipeline = Pipeline(cfg)

    try:
        ok, message = pipeline.start()

        assert ok, message
        assert pipeline._rectify_maps is None
        status = pipeline.status()
        assert status["state"] == "running"
        assert any(
            "calibration could not be loaded" in reason
            and "lmapx" in reason
            and "running without rectification" in reason
            for reason in status["reasons"]
        )
    finally:
        pipeline.stop()


def test_pipeline_loaded_calibration_size_mismatch_is_reported_at_compose(
    tmp_path,
):
    write_calibration_payload(tmp_path, calibration_payload())
    write_identity_rectification_archive(tmp_path)
    pipeline = calibration_pipeline(tmp_path)
    assert pipeline._rectify_maps is not None
    composer = StereoComposer(
        128, 48, rectify_maps=pipeline._rectify_maps
    )
    left = np.zeros((24, 32, 3), dtype=np.uint8)
    right = np.zeros((24, 32, 3), dtype=np.uint8)

    frame, reasons = composer.compose_with_fallback([left, right], (0, 1), 0)

    assert frame is not None
    assert any(
        "rectification not applied" in reason
        and "32x24" in reason
        and "64x48" in reason
        for reason in reasons
    )


def test_load_calibration_rejects_deeply_nested_json(tmp_path):
    depth = 50000
    directory = tmp_path / "calibration"
    directory.mkdir()
    (directory / "calibration.json").write_text(
        '{"image_size": [640, 480], "left_camera_matrix": '
        + "[" * depth + "]" * depth + "}",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="nesting is too deep"):
        load_calibration(str(directory))


def test_load_calibration_rejects_oversized_json(tmp_path):
    # A file past the size cap must be rejected by size, with a reason,
    # before it is read: json.load would otherwise pay ~10x the file
    # size in memory before field validation could reject anything
    # (a 105 MB flat JSON measured ~1.1 GB RSS / ~47 s).
    directory = tmp_path / "calibration"
    directory.mkdir()
    (directory / "calibration.json").write_text(
        '{"padding": "' + "x" * MAX_JSON_FILE_BYTES + '"}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="too large"):
        load_calibration(str(directory))


def test_saved_calibration_is_far_below_size_cap(tmp_path):
    # Pin the yardstick: a calibration the product itself writes must
    # stay far below the cap, so the cap can only ever reject files no
    # real calibration resembles.
    save_calibration(synthetic_result(), str(tmp_path))
    size = (tmp_path / "calibration.json").stat().st_size
    assert size < MAX_JSON_FILE_BYTES // 100
