"""Side-by-side stereo composition.

Order of operations per eye:
  1. rectification maps (when calibration is loaded),
  2. resize into the eye's half of the output frame,
  3. manual offset translation (always available, calibration or not).
"""

from __future__ import annotations

import cv2
import numpy as np

from .calibrate import (
    OPENCV_REMAP_COORDINATE_LIMIT,
    OPENCV_REMAP_DIMENSION_LIMIT,
)


def frame_format_problem(frame: np.ndarray) -> str | None:
    """Return why a frame cannot become BGR24, or None when it can."""
    if not isinstance(frame, np.ndarray):
        return f"expected a numpy image array, got {type(frame).__name__}"
    if frame.ndim not in (2, 3):
        return (
            "expected a 2D grayscale or 3D color image, "
            f"got shape {frame.shape}"
        )
    if frame.shape[0] == 0 or frame.shape[1] == 0:
        return f"expected a non-empty image, got shape {frame.shape}"
    channels = 1 if frame.ndim == 2 else frame.shape[2]
    if channels not in (1, 3, 4):
        return (
            "expected 1, 3, or 4 image channels, "
            f"got shape {frame.shape}"
        )
    if frame.dtype != np.uint8:
        return f"expected uint8 data, got dtype {frame.dtype}"
    return None


def as_bgr(frame: np.ndarray) -> np.ndarray:
    """Normalize a camera frame to the BGR24 format the encoder consumes."""
    problem = frame_format_problem(frame)
    if problem is not None:
        raise ValueError(problem)
    if frame.ndim == 2 or (frame.ndim == 3 and frame.shape[2] == 1):
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame


def translate(frame: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Shift a frame by (dx, dy) pixels, filling exposed edges with black."""
    if dx == 0 and dy == 0:
        return frame
    h, w = frame.shape[:2]
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(frame, m, (w, h), borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(0, 0, 0))


def _validate_rectification_maps(rectify_maps) -> None:
    """Enforce the calibration map contract at the compose boundary.

    The calibration loader is the normal entrance, but StereoComposer is the
    last boundary before OpenCV consumes the arrays. Checking here prevents a
    direct in-memory handoff from bypassing the loader's representation
    limits.
    """
    if not isinstance(rectify_maps, (tuple, list)) or len(rectify_maps) != 2:
        raise ValueError(
            "rectify_maps must contain exactly two eyes "
            "(left and right)"
        )
    eye_shapes = []
    for eye, eye_maps in enumerate(rectify_maps):
        if not isinstance(eye_maps, (tuple, list)) or len(eye_maps) != 2:
            raise ValueError(
                f"rectification maps for eye {eye} must contain exactly "
                "x/y arrays"
            )
        names = ("lmapx", "lmapy") if eye == 0 else ("rmapx", "rmapy")
        pair_shapes = []
        for key, array in zip(names, eye_maps):
            if not isinstance(array, np.ndarray):
                raise ValueError(
                    f"rectification map '{key}' must be a NumPy array, "
                    f"got {type(array).__name__}"
                )
            if array.dtype != np.dtype(np.float32):
                raise ValueError(
                    f"rectification map '{key}' must have dtype float32, "
                    f"got {array.dtype}"
                )
            if array.ndim != 2 or 0 in array.shape:
                raise ValueError(
                    f"rectification map '{key}' must be a non-empty 2D "
                    f"array, got shape {array.shape}"
                )
            if any(
                dim >= OPENCV_REMAP_DIMENSION_LIMIT for dim in array.shape
            ):
                raise ValueError(
                    f"rectification map '{key}' dimensions must be below "
                    f"{OPENCV_REMAP_DIMENSION_LIMIT} for OpenCV remap, "
                    f"got {array.shape[1]}x{array.shape[0]}"
                )
            if not np.all(np.isfinite(array)):
                raise ValueError(
                    f"rectification map '{key}' contains NaN or infinite "
                    "values"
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
            pair_shapes.append(array.shape)
        if pair_shapes[0] != pair_shapes[1]:
            raise ValueError(
                f"rectification map '{names[0]}' must have the same shape "
                f"as '{names[1]}', got {pair_shapes[0]} vs {pair_shapes[1]}"
            )
        eye_shapes.append(pair_shapes[0])
    if eye_shapes[0] != eye_shapes[1]:
        raise ValueError(
            "left and right rectification maps must have the same shape, "
            f"got {eye_shapes[0]} vs {eye_shapes[1]}"
        )


class StereoComposer:
    def __init__(
        self,
        output_width: int,
        output_height: int,
        *,
        left_offset: tuple[int, int] = (0, 0),
        right_offset: tuple[int, int] = (0, 0),
        rectify_maps: tuple[tuple[np.ndarray, np.ndarray],
                            tuple[np.ndarray, np.ndarray]] | None = None,
    ):
        if output_width % 2 != 0:
            raise ValueError("output width must be even for side-by-side")
        if rectify_maps is not None:
            _validate_rectification_maps(rectify_maps)
        self.out_w = output_width
        self.out_h = output_height
        self.eye_w = output_width // 2
        self.left_offset = left_offset
        self.right_offset = right_offset
        self.rectify_maps = rectify_maps  # ((lmapx, lmapy), (rmapx, rmapy))

    def _rectification_mismatch(self, frame: np.ndarray, eye: int) -> str | None:
        if self.rectify_maps is None:
            return None
        mapx, _ = self.rectify_maps[eye]
        if frame.shape[1] == mapx.shape[1] and frame.shape[0] == mapx.shape[0]:
            return None
        label = "left" if eye == 0 else "right"
        return (
            f"{label} camera frame is {frame.shape[1]}x{frame.shape[0]}, "
            f"but rectification calibration expects "
            f"{mapx.shape[1]}x{mapx.shape[0]}"
        )

    def _rectification_problem(
        self, left: np.ndarray, right: np.ndarray
    ) -> str | None:
        mismatches = [
            problem
            for problem in (
                self._rectification_mismatch(left, 0),
                self._rectification_mismatch(right, 1),
            )
            if problem is not None
        ]
        if not mismatches:
            return None
        return (
            "rectification not applied: " + "; ".join(mismatches)
            + "; disabled for both eyes to keep the stereo pair consistent"
        )

    def _prepare(self, frame: np.ndarray, eye: int,
                 offset: tuple[int, int], use_rectify: bool) -> np.ndarray:
        img = as_bgr(frame)
        if use_rectify:
            mapx, mapy = self.rectify_maps[eye]
            img = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR)
        if img.shape[1] != self.eye_w or img.shape[0] != self.out_h:
            img = cv2.resize(img, (self.eye_w, self.out_h),
                             interpolation=cv2.INTER_AREA)
        img = translate(img, offset[0], offset[1])
        return img

    def compose(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        use_rectify = (
            self.rectify_maps is not None
            and self._rectification_problem(left, right) is None
        )
        out = np.zeros((self.out_h, self.out_w, 3), dtype=np.uint8)
        out[:, 0 : self.eye_w] = self._prepare(
            left, 0, self.left_offset, use_rectify
        )
        out[:, self.eye_w :] = self._prepare(
            right, 1, self.right_offset, use_rectify
        )
        return out

    def compose_with_fallback(
        self,
        frames: list[np.ndarray | None],
        pair: tuple[int, int],
        reference_index: int,
    ) -> tuple[np.ndarray | None, list[str]]:
        """Compose from a full frame list, substituting the reference
        (center) camera when one side of the pair is missing.

        Returns (frame, reasons). Frame is None only when neither the pair
        nor the fallback can produce both eyes.
        """
        reasons: list[str] = []
        li, ri = pair
        left = frames[li] if li < len(frames) else None
        right = frames[ri] if ri < len(frames) else None
        ref = frames[reference_index] if reference_index < len(frames) else None
        if left is None and ref is not None and reference_index != li:
            left = ref
            reasons.append(
                f"left camera {li} unavailable; center camera "
                f"{reference_index} substituted (depth effect reduced)"
            )
        if right is None and ref is not None and reference_index != ri:
            right = ref
            reasons.append(
                f"right camera {ri} unavailable; center camera "
                f"{reference_index} substituted (depth effect reduced)"
            )
        if left is None or right is None:
            return None, reasons + ["both eyes could not be filled"]
        format_problems = []
        for label, camera_index, frame in (
            ("left", li, left),
            ("right", ri, right),
        ):
            problem = frame_format_problem(frame)
            if problem is not None:
                format_problems.append(
                    f"{label} camera {camera_index} frame format unsupported: "
                    f"{problem}"
                )
        if format_problems:
            return None, reasons + format_problems
        rectification_problem = self._rectification_problem(left, right)
        if rectification_problem is not None:
            reasons.append(rectification_problem)
        return self.compose(left, right), reasons
