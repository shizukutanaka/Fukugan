import numpy as np
import pytest

from fukugan.compose import StereoComposer, translate


def solid(value: int, w: int = 100, h: int = 50) -> np.ndarray:
    return np.full((h, w, 3), value, dtype=np.uint8)


def test_side_by_side_layout():
    comp = StereoComposer(200, 50)
    out = comp.compose(solid(80), solid(160))
    assert out.shape == (50, 200, 3)
    assert out[0, 0, 0] == 80
    assert out[0, 199, 0] == 160


def test_resize_into_eye():
    comp = StereoComposer(200, 100)
    out = comp.compose(solid(10, 640, 480), solid(20, 320, 240))
    assert out.shape == (100, 200, 3)


def test_odd_output_width_rejected():
    with pytest.raises(ValueError):
        StereoComposer(201, 50)


def test_translate_shifts_and_fills_black():
    img = solid(255, 10, 10)
    moved = translate(img, 3, 0)
    assert moved[0, 0, 0] == 0
    assert moved[0, 3, 0] == 255
    assert translate(img, 0, 0) is img


def test_manual_offsets_applied_per_eye():
    left = np.zeros((50, 100, 3), dtype=np.uint8)
    left[25, 50] = (255, 255, 255)
    right = np.zeros((50, 100, 3), dtype=np.uint8)
    right[25, 50] = (255, 255, 255)
    comp = StereoComposer(200, 50, left_offset=(5, -2), right_offset=(-5, 2))
    out = comp.compose(left, right)
    # Left white pixel moved +5 x, -2 y within the left half.
    assert out[23, 55, 0] == 255
    # Right white pixel moved -5 x, +2 y within the right half.
    assert out[27, 100 + 45, 0] == 255


def left_border_width(frame: np.ndarray) -> int:
    comp = StereoComposer(32, 8, left_offset=(4, 0))
    out = comp.compose(frame, frame)
    width = 0
    for value in out[0, :16, 0]:
        if value != 0:
            break
        width += 1
    return width


def test_manual_offset_keeps_output_scale_when_input_resolution_changes():
    original = np.full((8, 16, 3), 255, dtype=np.uint8)
    half_resolution = np.full((4, 8, 3), 255, dtype=np.uint8)

    assert left_border_width(original) == 4
    assert left_border_width(half_resolution) == 4


def test_fallback_substitutes_center_camera():
    comp = StereoComposer(200, 50)
    frames = [solid(30), solid(90), None]  # pair (0, 2), reference 1
    out, reasons = comp.compose_with_fallback(frames, (0, 2), 1)
    assert out is not None
    assert out[0, 199, 0] == 90  # right eye filled from center camera
    assert any("right camera" in r for r in reasons)


def test_fallback_fails_when_no_substitute():
    comp = StereoComposer(200, 50)
    frames = [solid(30), None, None]
    out, reasons = comp.compose_with_fallback(frames, (0, 2), 1)
    assert out is None
    assert reasons


def shifting_rectification_maps(width: int = 8, height: int = 8):
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    mapx = np.clip(x + 1, 0, width - 1).astype(np.float32)
    mapy = y.copy()
    return (mapx, mapy), (mapx.copy(), mapy.copy())


def test_mismatched_input_size_disables_rectification_for_both_eyes():
    left = np.zeros((8, 8, 3), dtype=np.uint8)
    left[4, 4] = (255, 255, 255)
    right = np.zeros((6, 6, 3), dtype=np.uint8)
    comp = StereoComposer(16, 8, rectify_maps=shifting_rectification_maps())

    out = comp.compose(left, right)

    assert out[4, 4, 0] == 255
    assert out[4, 3, 0] == 0


def test_mismatched_input_size_reports_rectification_fallback():
    left = np.zeros((8, 8, 3), dtype=np.uint8)
    right = np.zeros((6, 6, 3), dtype=np.uint8)
    comp = StereoComposer(16, 8, rectify_maps=shifting_rectification_maps())

    out, reasons = comp.compose_with_fallback([left, right], (0, 1), 0)

    assert out is not None
    assert any(
        "rectification not applied" in reason
        and "right camera frame" in reason
        and "6x6" in reason
        and "8x8" in reason
        for reason in reasons
    )


def test_input_pixel_format_changes_are_normalized_to_bgr():
    comp = StereoComposer(16, 8)
    gray = np.full((8, 8), 70, dtype=np.uint8)
    alpha = np.full((8, 8, 4), 90, dtype=np.uint8)

    gray_out = comp.compose(gray, gray)
    alpha_out = comp.compose(alpha, alpha)

    assert gray_out.shape == (8, 16, 3)
    assert gray_out.dtype == np.uint8
    assert int(gray_out[0, 0, 0]) == 70
    assert alpha_out.shape == (8, 16, 3)
    assert alpha_out.dtype == np.uint8
    assert int(alpha_out[0, 0, 0]) == 90


def test_unsupported_input_format_is_reported_without_composing():
    comp = StereoComposer(16, 8)
    valid = np.full((8, 8, 3), 70, dtype=np.uint8)
    unsupported = np.full((8, 8, 3), 70, dtype=np.uint16)

    out, reasons = comp.compose_with_fallback(
        [valid, unsupported], (0, 1), 0
    )

    assert out is None
    assert any(
        "right camera" in reason
        and "uint8" in reason
        and "uint16" in reason
        for reason in reasons
    )
