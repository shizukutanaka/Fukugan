import binascii
import json
import struct
import zlib

import cv2
import numpy as np
import pytest

import fukugan.cli as cli_module
from fukugan.calibrate import CalibrationResult
from fukugan.cli import main


def png_chunk(kind: bytes, payload: bytes) -> bytes:
    crc = binascii.crc32(kind + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)


def oversized_png() -> bytes:
    ihdr = struct.pack(">IIBBBBB", 40000, 40000, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", ihdr)
        + png_chunk(b"IDAT", zlib.compress(b"\x00"))
        + png_chunk(b"IEND", b"")
    )


def test_calibrate_rejects_oversized_image_without_traceback(tmp_path, capsys):
    image = tmp_path / "oversized.png"
    image.write_bytes(oversized_png())

    rc = main([
        "calibrate",
        "--left", str(image),
        "--right", str(image),
        "--out", str(tmp_path / "out"),
    ])

    captured = capsys.readouterr()
    assert rc == 2
    assert "could not read images" in captured.err
    assert str(image) in captured.err
    assert "Traceback" not in captured.err


def _write_readable_image(path):
    cv2.imwrite(str(path), np.zeros((48, 64, 3), dtype=np.uint8))


def _result_with_error(stereo_error):
    return CalibrationResult(
        image_size=(64, 48),
        left_camera_matrix=np.eye(3),
        left_distortion=np.zeros(5),
        right_camera_matrix=np.eye(3),
        right_distortion=np.zeros(5),
        rotation=np.eye(3),
        translation=np.array([[100.0], [0.0], [0.0]]),
        left_error=0.1,
        right_error=0.1,
        stereo_error=stereo_error,
    )


def _run_calibrate_with_result(tmp_path, monkeypatch, result, stub_save=False):
    image = tmp_path / "pair.png"
    _write_readable_image(image)
    monkeypatch.setattr(
        cli_module, "calibrate_pair", lambda *a, **k: (result, [])
    )
    if stub_save:
        monkeypatch.setattr(
            cli_module, "save_calibration", lambda result, out: None
        )
    return main([
        "calibrate",
        "--left", str(image),
        "--right", str(image),
        "--out", str(tmp_path / "out"),
    ])


@pytest.mark.parametrize("bad_error", [float("nan"), float("inf")])
def test_calibrate_non_finite_result_fails_cleanly(
    tmp_path, capsys, monkeypatch, bad_error
):
    # save_calibration rejects the non-finite value; the CLI must report
    # that as a calibration failure, not escape as an uncaught exception.
    rc = _run_calibrate_with_result(
        tmp_path, monkeypatch, _result_with_error(bad_error)
    )

    captured = capsys.readouterr()
    assert rc == 1
    assert "calibration failed" in captured.err
    assert "Out of range float values" in captured.err
    assert "Traceback" not in captured.err
    assert "NaN" not in captured.out
    assert "Infinity" not in captured.out
    assert not (tmp_path / "out" / "calibration.json").exists()


@pytest.mark.parametrize("bad_error", [float("nan"), float("inf")])
def test_calibrate_summary_rejects_non_finite_without_save_guard(
    tmp_path, capsys, monkeypatch, bad_error
):
    # The printed summary carries its own guard: even with the save step
    # stubbed out, a non-finite value must fail cleanly instead of being
    # printed as a NaN/Infinity token (which is not valid JSON).
    rc = _run_calibrate_with_result(
        tmp_path, monkeypatch, _result_with_error(bad_error), stub_save=True
    )

    captured = capsys.readouterr()
    assert rc == 1
    assert "calibration failed" in captured.err
    assert "saved to" not in captured.out
    assert "NaN" not in captured.out
    assert "Infinity" not in captured.out


def test_calibrate_success_prints_strict_json_summary(
    tmp_path, capsys, monkeypatch
):
    rc = _run_calibrate_with_result(
        tmp_path, monkeypatch, _result_with_error(0.25), stub_save=True
    )

    captured = capsys.readouterr()
    assert rc == 0
    assert "saved to" in captured.out
    summary_text = captured.out[captured.out.index("{"):]
    summary = json.loads(
        summary_text,
        parse_constant=lambda token: (_ for _ in ()).throw(
            AssertionError(f"non-finite token in summary: {token}")
        ),
    )
    assert summary == {"stereo_error_px": 0.25, "quality_ok": True}
