"""Checkerboard stereo calibration.

Workflow: collect synchronized image pairs that show the board in both
cameras -> calibrate each camera -> stereoCalibrate -> stereoRectify.
Results persist as a directory:

    calibration.json   human-readable parameters + reprojection errors
    maps.npz           rectification maps (numeric arrays)

A calibration whose stereo reprojection error exceeds the quality
threshold is still loadable, but the loader reports it as low quality so
the application can warn instead of silently trusting it.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import zipfile
from dataclasses import dataclass

import cv2
import numpy as np

QUALITY_ERROR_THRESHOLD_PX = 1.0
OPENCV_REMAP_DIMENSION_LIMIT = 32767
# cv2.remap quantizes floating-point coordinates onto a fixed-point grid
# whose integer coordinate is stored in a signed 16-bit lane. Values past
# the symmetric limit below therefore cannot address the source location
# they name; OpenCV saturates them and emits border pixels instead.
OPENCV_REMAP_COORDINATE_LIMIT = 32767
# Upper bound on checkerboard inner corners (cols * rows). Real boards
# have at most a few hundred corners; the bound exists so a mistaken or
# crafted pattern size cannot make board_object_points allocate an
# unbounded array (100000x100000 would ask for ~112 GiB).
MAX_PATTERN_POINTS = 1_000_000

# Largest calibration.json load_calibration will read. The file is
# fixed-shape (two 3x3 matrices, two distortion vectors, R, T, three
# error values): save_calibration writes about a kilobyte, so this
# leaves orders of magnitude of headroom -- but json.load reads and
# builds the whole document before any field validation can run, at
# roughly ten times the file size in memory (measured: a 105 MB flat
# JSON costs ~1.1 GB RSS and ~47 s), so an unbounded file is an
# unbounded cost that never reaches the reasoned ValueError path.
# Same value as the config file bound in config.py.
MAX_JSON_FILE_BYTES = 1024 * 1024


@dataclass
class CalibrationResult:
    image_size: tuple[int, int]
    left_camera_matrix: np.ndarray
    left_distortion: np.ndarray
    right_camera_matrix: np.ndarray
    right_distortion: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray
    left_error: float
    right_error: float
    stereo_error: float

    @property
    def baseline_mm(self) -> float:
        return float(np.linalg.norm(self.translation))

    @property
    def quality_ok(self) -> bool:
        return self.stereo_error <= QUALITY_ERROR_THRESHOLD_PX


def board_object_points(cols: int, rows: int, square_mm: float) -> np.ndarray:
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= square_mm
    return objp


def find_board(gray: np.ndarray, pattern_size: tuple[int, int]):
    """Locate checkerboard corners with sub-pixel refinement."""
    found, corners = cv2.findChessboardCorners(gray, pattern_size, None)
    if not found:
        return False, None
    # OpenCV versions differ: corners arrive as (N, 1, 2) or (N, 2).
    corners = np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return True, refined.reshape(-1, 1, 2)


def calibrate_pair(
    left_images: list[np.ndarray],
    right_images: list[np.ndarray],
    pattern_size: tuple[int, int] = (9, 6),
    square_mm: float = 25.0,
) -> tuple[CalibrationResult, list[str]]:
    """Run stereo calibration from synchronized image pairs.

    Returns (result, notes). Raises ValueError with a reason when there
    are not enough usable pairs -- calibration must never fail silently.
    """
    if not math.isfinite(square_mm) or square_mm <= 0:
        raise ValueError(
            "square_mm must be a positive finite number, "
            f"got {square_mm}"
        )
    if (
        not isinstance(pattern_size, (list, tuple))
        or len(pattern_size) != 2
        or any(
            isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0
            for dim in pattern_size
        )
    ):
        raise ValueError(
            "pattern_size must contain exactly two positive integers, "
            f"got {pattern_size!r}"
        )
    if pattern_size[0] * pattern_size[1] > MAX_PATTERN_POINTS:
        raise ValueError(
            f"pattern_size {pattern_size[0]}x{pattern_size[1]} has too "
            f"many corners (max {MAX_PATTERN_POINTS})"
        )
    if len(left_images) != len(right_images):
        raise ValueError(
            f"left/right image counts differ: {len(left_images)} vs "
            f"{len(right_images)}"
        )
    objp = board_object_points(pattern_size[0], pattern_size[1], square_mm)
    obj_points: list[np.ndarray] = []
    left_points: list[np.ndarray] = []
    right_points: list[np.ndarray] = []
    notes: list[str] = []
    image_size: tuple[int, int] | None = None
    for i, (limg, rimg) in enumerate(zip(left_images, right_images)):
        lsize = (limg.shape[1], limg.shape[0])
        rsize = (rimg.shape[1], rimg.shape[0])
        if lsize != rsize:
            raise ValueError(
                f"pair {i}: left/right image sizes differ: "
                f"{lsize[0]}x{lsize[1]} vs {rsize[0]}x{rsize[1]}"
            )
        if image_size is None:
            image_size = lsize
        elif lsize != image_size:
            raise ValueError(
                f"pair {i}: image size {lsize[0]}x{lsize[1]} differs "
                f"from earlier pairs ({image_size[0]}x{image_size[1]})"
            )
        lgray = cv2.cvtColor(limg, cv2.COLOR_BGR2GRAY)
        rgray = cv2.cvtColor(rimg, cv2.COLOR_BGR2GRAY)
        lok, lcorn = find_board(lgray, pattern_size)
        rok, rcorn = find_board(rgray, pattern_size)
        if lok and rok:
            obj_points.append(objp)
            left_points.append(lcorn)
            right_points.append(rcorn)
        else:
            missing = []
            if not lok:
                missing.append("left")
            if not rok:
                missing.append("right")
            notes.append(
                f"pair {i}: checkerboard not found in {'/'.join(missing)} "
                "image; skipped"
            )
    if len(obj_points) < 5:
        raise ValueError(
            f"only {len(obj_points)} usable pairs; at least 5 are needed "
            "for a trustworthy calibration"
        )
    assert image_size is not None
    lerr, lmtx, ldist, _, _ = cv2.calibrateCamera(
        obj_points, left_points, image_size, None, None
    )
    rerr, rmtx, rdist, _, _ = cv2.calibrateCamera(
        obj_points, right_points, image_size, None, None
    )
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)
    serr, _, _, _, _, rot, trans, _, _ = cv2.stereoCalibrate(
        obj_points, left_points, right_points, lmtx, ldist, rmtx, rdist,
        image_size, criteria=criteria,
        flags=cv2.CALIB_FIX_INTRINSIC,
    )
    result = CalibrationResult(
        image_size=image_size,
        left_camera_matrix=lmtx,
        left_distortion=ldist,
        right_camera_matrix=rmtx,
        right_distortion=rdist,
        rotation=rot,
        translation=trans,
        left_error=float(lerr),
        right_error=float(rerr),
        stereo_error=float(serr),
    )
    notes.append(
        f"used {len(obj_points)} pairs; stereo reprojection error "
        f"{serr:.3f} px; baseline {result.baseline_mm:.1f} mm"
    )
    if not result.quality_ok:
        notes.append(
            f"warning: stereo error {serr:.3f} px exceeds the "
            f"{QUALITY_ERROR_THRESHOLD_PX:.1f} px quality threshold"
        )
    return result, notes


def rectification_maps(result: CalibrationResult):
    """Compute (and return) the stereo rectification maps for both eyes."""
    size = result.image_size
    r1, r2, p1, p2, _, _, _ = cv2.stereoRectify(
        result.left_camera_matrix, result.left_distortion,
        result.right_camera_matrix, result.right_distortion,
        size, result.rotation, result.translation, alpha=0,
    )
    lmapx, lmapy = cv2.initUndistortRectifyMap(
        result.left_camera_matrix, result.left_distortion, r1, p1, size,
        cv2.CV_32FC1,
    )
    rmapx, rmapy = cv2.initUndistortRectifyMap(
        result.right_camera_matrix, result.right_distortion, r2, p2, size,
        cv2.CV_32FC1,
    )
    return (lmapx, lmapy), (rmapx, rmapy)


def _remove_temporary_file(path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


def _write_calibration_json_temp(directory: str, data: dict) -> str:
    fd, path = tempfile.mkstemp(
        prefix=".calibration.json.", dir=directory
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, allow_nan=False)
            fh.flush()
            os.fsync(fh.fileno())
    except Exception:
        _remove_temporary_file(path)
        raise
    return path


def _write_rectification_archive_temp(
    directory: str, arrays: dict[str, np.ndarray]
) -> str:
    fd, path = tempfile.mkstemp(
        prefix=".maps.", suffix=".npz", dir=directory
    )
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez_compressed(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
    except Exception:
        _remove_temporary_file(path)
        raise
    return path


def _fsync_directory(directory: str) -> None:
    if os.name == "nt":
        return
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


_CALIBRATION_TOKEN_KEY = "calibration_token"
_CALIBRATION_TOKEN_SHAPE = (64,)


def _calibration_write_token(data: dict) -> str:
    """Content-derived generation token shared by the paired output files."""
    canonical = json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _calibration_token_array(token: str) -> np.ndarray:
    return np.frombuffer(token.encode("ascii"), dtype=np.uint8).copy()


def _validate_calibration_token_text(token) -> str:
    if (
        not isinstance(token, str)
        or len(token) != 64
        or any(ch not in "0123456789abcdef" for ch in token)
    ):
        raise ValueError(
            "calibration write token must be a 64-character lowercase "
            "hexadecimal string"
        )
    return token


def save_calibration(result: CalibrationResult, directory: str) -> None:
    os.makedirs(directory, exist_ok=True)
    data = {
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
    write_token = _calibration_write_token(data)
    data[_CALIBRATION_TOKEN_KEY] = write_token
    (lmapx, lmapy), (rmapx, rmapy) = rectification_maps(result)
    arrays = {
        "lmapx": lmapx,
        "lmapy": lmapy,
        "rmapx": rmapx,
        "rmapy": rmapy,
        _CALIBRATION_TOKEN_KEY: _calibration_token_array(write_token),
    }
    json_temp = None
    maps_temp = None
    try:
        json_temp = _write_calibration_json_temp(directory, data)
        maps_temp = _write_rectification_archive_temp(directory, arrays)
        os.replace(
            maps_temp, os.path.join(directory, "maps.npz")
        )
        maps_temp = None
        os.replace(
            json_temp, os.path.join(directory, "calibration.json")
        )
        json_temp = None
        _fsync_directory(directory)
    finally:
        if json_temp is not None:
            _remove_temporary_file(json_temp)
        if maps_temp is not None:
            _remove_temporary_file(maps_temp)


def _calibration_array(data: dict, key: str) -> np.ndarray:
    try:
        value = data[key]
    except KeyError as exc:
        raise ValueError(f"calibration field '{key}' is missing") from exc
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"calibration field '{key}' must be a numeric array: {exc}"
        ) from exc
    if array.dtype.kind not in "iuf":
        raise ValueError(
            f"calibration field '{key}' must be numeric, "
            f"got dtype {array.dtype}"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError(
            f"calibration field '{key}' contains NaN or infinite values"
        )
    return array


def _require_matrix_shape(array: np.ndarray, key: str) -> None:
    if array.shape != (3, 3):
        raise ValueError(
            f"calibration field '{key}' must have shape (3, 3), "
            f"got {array.shape}"
        )


def _validate_distortion(array: np.ndarray, key: str) -> None:
    is_vector = array.ndim == 1 or (array.ndim == 2 and 1 in array.shape)
    if array.size == 0 or not is_vector:
        raise ValueError(
            f"calibration field '{key}' must be a one-dimensional vector "
            f"with at least one element, got shape {array.shape}"
        )


def _validate_translation(array: np.ndarray) -> None:
    if array.size != 3:
        raise ValueError(
            "calibration field 'translation' must contain exactly 3 "
            f"elements, got {array.size}"
        )


def _validate_image_size(value) -> tuple[int, int]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(
            isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0
            for dim in value
        )
    ):
        raise ValueError(
            "calibration field 'image_size' must contain exactly two "
            "positive integers"
        )
    if any(dim >= OPENCV_REMAP_DIMENSION_LIMIT for dim in value):
        raise ValueError(
            "calibration field 'image_size' dimensions must be below "
            f"{OPENCV_REMAP_DIMENSION_LIMIT} for OpenCV remap, "
            f"got {value[0]}x{value[1]}"
        )
    return tuple(value)


def _calibration_error(data: dict, key: str) -> float:
    try:
        value = data[key]
    except KeyError as exc:
        raise ValueError(f"calibration field '{key}' is missing") from exc
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"calibration field '{key}' must be a number")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"calibration field '{key}' must be finite")
    if result < 0:
        raise ValueError(f"calibration field '{key}' must be non-negative")
    return result


_RECTIFICATION_MAP_KEYS = ("lmapx", "lmapy", "rmapx", "rmapy")


def _read_rectification_member_header(member):
    version = np.lib.format.read_magic(member)
    if version == (1, 0):
        shape, fortran_order, dtype = (
            np.lib.format.read_array_header_1_0(member)
        )
    elif version in ((2, 0), (3, 0)):
        shape, fortran_order, dtype = (
            np.lib.format.read_array_header_2_0(member)
        )
    else:
        raise ValueError(
            "we only support npy format version (1,0), (2,0), and (3,0), "
            f"not {version}"
        )
    return member.tell(), shape, fortran_order, dtype


def _validate_rectification_member(
    maps_data: np.lib.npyio.NpzFile, key: str, expected_shape: tuple[int, int]
) -> None:
    names = set(maps_data.zip.namelist())
    member_name = key if key in names else f"{key}.npy"
    info = maps_data.zip.getinfo(member_name)
    with maps_data.zip.open(member_name) as member:
        data_offset, shape, _, dtype = _read_rectification_member_header(member)
        if dtype != np.dtype(np.float32):
            raise ValueError(
                f"rectification map '{key}' must have dtype float32, "
                f"got {dtype}"
            )
        declared_nbytes = math.prod(shape) * dtype.itemsize
        member_nbytes = info.file_size - data_offset
        if member_nbytes != declared_nbytes:
            raise ValueError(
                f"rectification map '{key}' data length mismatch: "
                f"npy header declares {declared_nbytes} bytes, "
                f"but archive member contains {member_nbytes} bytes"
            )
        if shape != expected_shape:
            raise ValueError(
                f"rectification map '{key}' must have shape "
                f"{expected_shape}, got {shape}"
            )
        read_nbytes = 0
        while chunk := member.read(1024 * 1024):
            read_nbytes += len(chunk)
        if read_nbytes != member_nbytes:
            raise ValueError(
                f"rectification map '{key}' data length mismatch: "
                f"archive member declares {member_nbytes} bytes, "
                f"but streamed {read_nbytes} bytes"
            )


def _read_calibration_token_member(maps_data: np.lib.npyio.NpzFile) -> str:
    key = _CALIBRATION_TOKEN_KEY
    names = set(maps_data.zip.namelist())
    member_name = key if key in names else f"{key}.npy"
    info = maps_data.zip.getinfo(member_name)
    with maps_data.zip.open(member_name) as member:
        data_offset, shape, _, dtype = _read_rectification_member_header(member)
        if dtype != np.dtype(np.uint8) or shape != _CALIBRATION_TOKEN_SHAPE:
            raise ValueError(
                "calibration write token must be a 64-byte uint8 array, "
                f"got dtype {dtype} and shape {shape}"
            )
        declared_nbytes = math.prod(shape) * dtype.itemsize
        member_nbytes = info.file_size - data_offset
        if member_nbytes != declared_nbytes:
            raise ValueError(
                "calibration write token data length mismatch: "
                f"npy header declares {declared_nbytes} bytes, "
                f"but archive member contains {member_nbytes} bytes"
            )
        raw = member.read()
    if len(raw) != declared_nbytes:
        raise ValueError(
            "calibration write token data length mismatch: "
            f"archive member declares {member_nbytes} bytes, "
            f"but streamed {len(raw)} bytes"
        )
    try:
        token = raw.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError("calibration write token is not ASCII") from exc
    return _validate_calibration_token_text(token)


def _read_rectification_archive(
    path: str, image_size: tuple[int, int]
) -> tuple[dict[str, np.ndarray], str | None]:
    try:
        maps_data = np.load(path)
    except (
        OSError, EOFError, NotImplementedError, ValueError,
        zipfile.BadZipFile
    ) as exc:
        raise ValueError(f"maps.npz could not be loaded: {exc}") from exc
    try:
        if not isinstance(maps_data, np.lib.npyio.NpzFile):
            raise ValueError(
                "maps.npz could not be loaded: expected an NPZ archive"
            )
        expected_shape = (image_size[1], image_size[0])
        missing = [
            key for key in _RECTIFICATION_MAP_KEYS
            if key not in maps_data.files
        ]
        if missing:
            raise ValueError(
                "maps.npz is missing keys: " + ", ".join(missing)
            )
        write_token = None
        if _CALIBRATION_TOKEN_KEY in maps_data.files:
            try:
                write_token = _read_calibration_token_member(maps_data)
            except Exception as exc:
                raise ValueError(
                    f"maps.npz could not be loaded: {exc}"
                ) from exc
        arrays = {}
        for key in _RECTIFICATION_MAP_KEYS:
            try:
                _validate_rectification_member(maps_data, key, expected_shape)
                array = maps_data[key]
            except Exception as exc:
                raise ValueError(
                    f"maps.npz could not be loaded: {exc}"
                ) from exc
            if not isinstance(array, np.ndarray):
                raise ValueError(
                    "maps.npz could not be loaded: "
                    f"entry '{key}' must be a NumPy array, "
                    f"got {type(array).__name__}"
                )
            arrays[key] = array
        return arrays, write_token
    finally:
        close = getattr(maps_data, "close", None)
        if close is not None:
            close()


def _validate_rectification_maps(
    arrays: dict[str, np.ndarray], image_size: tuple[int, int]
):
    expected_shape = (image_size[1], image_size[0])
    for key in _RECTIFICATION_MAP_KEYS:
        array = arrays[key]
        if array.dtype != np.dtype(np.float32):
            raise ValueError(
                f"rectification map '{key}' must have dtype float32, "
                f"got {array.dtype}"
            )
        if array.shape != expected_shape:
            raise ValueError(
                f"rectification map '{key}' must have shape "
                f"{expected_shape} for image_size {image_size}, "
                f"got {array.shape}"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError(
                f"rectification map '{key}' contains NaN or infinite values"
            )
        minimum = float(np.min(array))
        maximum = float(np.max(array))
        if (
            minimum < -OPENCV_REMAP_COORDINATE_LIMIT
            or maximum > OPENCV_REMAP_COORDINATE_LIMIT
        ):
            raise ValueError(
                f"rectification map '{key}' has coordinates outside "
                f"±{OPENCV_REMAP_COORDINATE_LIMIT} px "
                f"(observed range {minimum}..{maximum}); OpenCV remap "
                "cannot represent them"
            )
    return (
        (arrays["lmapx"], arrays["lmapy"]),
        (arrays["rmapx"], arrays["rmapy"]),
    )


def load_calibration(directory: str) -> tuple[CalibrationResult, tuple, list[str]]:
    """Load a saved calibration.

    Returns (result, rectify_maps, warnings). Warnings is non-empty when
    the calibration is low quality -- callers must surface it, per the
    "never fail (or trust) silently" rule.
    """
    json_path = os.path.join(directory, "calibration.json")
    # A missing file keeps the historical behaviour: getsize raises
    # the same FileNotFoundError open() would have raised.
    size = os.path.getsize(json_path)
    if size > MAX_JSON_FILE_BYTES:
        raise ValueError(
            f"calibration file is too large: {size} bytes "
            f"(max {MAX_JSON_FILE_BYTES})"
        )
    try:
        with open(json_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except RecursionError as exc:
        # json.load raises RecursionError (not a ValueError) on input
        # nested deeper than the interpreter limit; keep the loader's
        # "ValueError with a reason" contract for this input too.
        raise ValueError(
            "calibration file JSON nesting is too deep"
        ) from exc
    if not isinstance(data, dict):
        raise ValueError(
            "calibration file root must be a JSON object, got "
            f"{type(data).__name__}"
        )
    json_write_token = None
    if _CALIBRATION_TOKEN_KEY in data:
        json_write_token = _validate_calibration_token_text(
            data[_CALIBRATION_TOKEN_KEY]
        )

    image_size = _validate_image_size(data.get("image_size"))
    arrays = {
        key: _calibration_array(data, key)
        for key in (
            "left_camera_matrix",
            "left_distortion",
            "right_camera_matrix",
            "right_distortion",
            "rotation",
            "translation",
        )
    }
    for key in ("left_camera_matrix", "right_camera_matrix", "rotation"):
        _require_matrix_shape(arrays[key], key)
    _validate_distortion(arrays["left_distortion"], "left_distortion")
    _validate_distortion(arrays["right_distortion"], "right_distortion")
    _validate_translation(arrays["translation"])
    errors = {
        key: _calibration_error(data, key)
        for key in ("left_error", "right_error", "stereo_error")
    }

    result = CalibrationResult(
        image_size=image_size,
        left_camera_matrix=arrays["left_camera_matrix"],
        left_distortion=arrays["left_distortion"],
        right_camera_matrix=arrays["right_camera_matrix"],
        right_distortion=arrays["right_distortion"],
        rotation=arrays["rotation"],
        translation=arrays["translation"],
        left_error=errors["left_error"],
        right_error=errors["right_error"],
        stereo_error=errors["stereo_error"],
    )
    map_arrays, maps_write_token = _read_rectification_archive(
        os.path.join(directory, "maps.npz"), image_size
    )
    if (json_write_token is None) != (maps_write_token is None):
        raise ValueError(
            "calibration.json and maps.npz belong to different writes: "
            "only one file carries a write token"
        )
    if json_write_token != maps_write_token:
        raise ValueError(
            "calibration.json and maps.npz belong to different writes"
        )
    maps = _validate_rectification_maps(map_arrays, image_size)
    warnings: list[str] = []
    if not result.quality_ok:
        warnings.append(
            f"calibration quality is low: stereo reprojection error "
            f"{result.stereo_error:.3f} px exceeds "
            f"{QUALITY_ERROR_THRESHOLD_PX:.1f} px; rectification may be "
            "inaccurate -- consider recalibrating"
        )
    return result, maps, warnings
