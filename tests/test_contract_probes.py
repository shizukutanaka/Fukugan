"""Cross-surface contract probes.

These tests compare the same contract at every boundary that can observe or
consume it. They are deliberately integration-flavoured: a single boundary's
unit test can pass while the surfaces drift apart.
"""

import http.client
import json
import re
import threading
from pathlib import Path

import numpy as np
import pytest

from fukugan.calibrate import CalibrationResult, save_calibration
from fukugan.compose import StereoComposer
from fukugan.config import AlignmentConfig, Config, MAX_FRAME_DIMENSION
from fukugan.pipeline import Pipeline
from fukugan.server import AppServer

ALIGNMENT_KEYS = ("left_x", "left_y", "right_x", "right_y")
ALIGNMENT_LIMIT_TEXT = str(MAX_FRAME_DIMENSION)


def request(app, method, path, body=None):
    if body is None and method == "POST":
        body = b""
    if isinstance(body, str):
        body = body.encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", app.address[1], timeout=5)
    try:
        conn.request(method, path, body=body)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


@pytest.fixture
def alignment_app():
    cfg = Config.default_virtual()
    cfg.server.host, cfg.server.port = "127.0.0.1", 0
    cfg.alignment.left_x = 12
    cfg.alignment.left_y = -3
    cfg.alignment.right_x = 5
    cfg.alignment.right_y = -7
    app = AppServer(cfg)
    thread = threading.Thread(
        target=app._httpd.serve_forever, daemon=True, name="contract-httpd"
    )
    thread.start()
    try:
        yield app
    finally:
        app._httpd.shutdown()
        app._httpd.server_close()
        thread.join(timeout=5.0)


def test_alignment_defaults_ranges_and_round_trip_match_across_core_surfaces():
    expected_defaults = {key: 0 for key in ALIGNMENT_KEYS}
    assert {
        key: getattr(AlignmentConfig(), key) for key in ALIGNMENT_KEYS
    } == expected_defaults

    low, high = -MAX_FRAME_DIMENSION, MAX_FRAME_DIMENSION
    cfg = Config.default_virtual()
    cfg.alignment.left_x = low
    cfg.alignment.right_y = high
    round_tripped = Config.from_dict(cfg.to_dict())
    assert round_tripped.alignment.left_x == low
    assert round_tripped.alignment.right_y == high
    assert round_tripped.validate() == []

    for value in (-(MAX_FRAME_DIMENSION + 1), MAX_FRAME_DIMENSION + 1):
        rejected = Config.default_virtual()
        rejected.alignment.left_x = value
        assert any(
            "alignment left_x out of range" in error
            for error in rejected.validate()
        )

        pipeline = Pipeline(Config.default_virtual())
        with pytest.raises(ValueError, match="left_x out of range"):
            pipeline.update_alignment({"left_x": value})


def test_alignment_http_accepts_the_same_boundaries_as_config_and_pipeline(
    alignment_app,
):
    for value in (-MAX_FRAME_DIMENSION, MAX_FRAME_DIMENSION):
        pipeline = Pipeline(Config.default_virtual())
        assert pipeline.update_alignment({"right_y": value})[3] == value

        status, body = request(
            alignment_app, "POST", "/api/alignment",
            body=json.dumps({"right_y": value}),
        )
        assert status == 200
        assert json.loads(body)["alignment"]["right_y"] == value


def test_alignment_status_exposes_the_configured_values(alignment_app):
    status, body = request(alignment_app, "GET", "/api/status")

    assert status == 200
    assert json.loads(body)["alignment"] == {
        "left_x": 12,
        "left_y": -3,
        "right_x": 5,
        "right_y": -7,
    }


def test_alignment_status_follows_a_successful_http_write(alignment_app):
    status, _ = request(
        alignment_app, "POST", "/api/alignment",
        body=json.dumps({"left_x": 21, "right_y": -8}),
    )
    assert status == 200

    status, body = request(alignment_app, "GET", "/api/status")

    assert status == 200
    assert json.loads(body)["alignment"] == {
        "left_x": 21,
        "left_y": -3,
        "right_x": 5,
        "right_y": -8,
    }


def test_alignment_ui_probe_preserves_the_integer_and_range_contract():
    root = Path(__file__).resolve().parents[1]
    html = (root / "fukugan/webui/index.html").read_text(encoding="utf-8")

    for key in ALIGNMENT_KEYS:
        match = re.search(rf'<input type="number" id="{key}"[^>]*>', html)
        assert match is not None, key
        tag = match.group(0)
        assert f'min="-{ALIGNMENT_LIMIT_TEXT}"' in tag
        assert f'max="{ALIGNMENT_LIMIT_TEXT}"' in tag
        assert 'step="1"' in tag

    assert "st.alignment" in html
    assert "Number.isInteger" in html
    assert "parseInt" not in html


def test_language_preference_storage_access_is_guarded():
    root = Path(__file__).resolve().parents[1]
    html = (root / "fukugan/webui/index.html").read_text(encoding="utf-8")

    assert "let lang = readLanguagePreference() || \"ja\";" in html
    assert re.search(
        r"function readLanguagePreference\(\) \{\s*try \{\s*"
        r"return localStorage\.getItem\(\"fukugan-lang\"\);\s*"
        r"\} catch \(e\) \{\s*storageAvailable = false;\s*return null;",
        html,
    )
    assert re.search(
        r"function writeLanguagePreference\(value\) \{\s*try \{\s*"
        r"localStorage\.setItem\(\"fukugan-lang\", value\);\s*"
        r"\} catch \(e\) \{\s*storageAvailable = false;",
        html,
    )
    assert "writeLanguagePreference(lang);" in html
    assert 'let lang = localStorage.getItem("fukugan-lang")' not in html
    assert 'localStorage.setItem("fukugan-lang", lang);' not in html


def synthetic_calibration_result() -> CalibrationResult:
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


def pipeline_with_calibration(directory) -> Pipeline:
    cfg = Config.default_virtual()
    cfg.calibration_dir = str(directory)
    pipeline = Pipeline(cfg)
    pipeline._load_calibration()
    return pipeline


def test_calibration_dir_valid_maps_reach_the_compose_boundary(tmp_path):
    save_calibration(synthetic_calibration_result(), str(tmp_path))

    pipeline = pipeline_with_calibration(tmp_path)
    composer = StereoComposer(
        128, 48, rectify_maps=pipeline._rectify_maps
    )
    left = np.zeros((48, 64, 3), dtype=np.uint8)
    right = np.zeros((48, 64, 3), dtype=np.uint8)

    frame, reasons = composer.compose_with_fallback([left, right], (0, 1), 0)

    assert pipeline._calibration_warnings == []
    assert composer.rectify_maps is not None
    assert frame is not None
    assert not any("rectification not applied" in reason for reason in reasons)


def test_calibration_dir_out_of_range_map_cannot_reach_the_compose_boundary(
    tmp_path,
):
    save_calibration(synthetic_calibration_result(), str(tmp_path))
    archive_path = tmp_path / "maps.npz"
    with np.load(archive_path) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["lmapx"][0, 0] = 32768.0
    np.savez_compressed(archive_path, **arrays)

    pipeline = pipeline_with_calibration(tmp_path)
    composer = StereoComposer(
        128, 48, rectify_maps=pipeline._rectify_maps
    )

    assert pipeline._rectify_maps is None
    assert composer.rectify_maps is None
    assert any(
        "coordinates outside" in warning
        for warning in pipeline._calibration_warnings
    )


def rectification_maps(coordinate: float = 0.0):
    shape = (8, 8)
    arrays = {
        key: np.zeros(shape, dtype=np.float32)
        for key in ("lmapx", "lmapy", "rmapx", "rmapy")
    }
    arrays["lmapx"][0, 0] = coordinate
    return (
        (arrays["lmapx"], arrays["lmapy"]),
        (arrays["rmapx"], arrays["rmapy"]),
    )


@pytest.mark.parametrize("coordinate", [-32768.0, 32768.0, 1.0e20])
def test_compose_boundary_rejects_unrepresentable_rectification_coordinates(
    coordinate,
):
    with pytest.raises(ValueError, match="lmapx.*coordinates outside"):
        StereoComposer(16, 8, rectify_maps=rectification_maps(coordinate))


@pytest.mark.parametrize("coordinate", [-32767.0, 32767.0])
def test_compose_boundary_accepts_representable_rectification_coordinates(
    coordinate,
):
    composer = StereoComposer(
        16, 8, rectify_maps=rectification_maps(coordinate)
    )

    assert composer.rectify_maps is not None


@pytest.mark.parametrize(
    "key, value, match",
    [
        ("dtype", np.float64, "lmapx.*dtype float32"),
        ("nan", np.nan, "lmapx.*NaN or infinite"),
    ],
)
def test_compose_boundary_matches_the_calibration_map_contract(
    key, value, match
):
    maps = rectification_maps()
    if key == "dtype":
        maps = (
            (maps[0][0].astype(value), maps[0][1]),
            (maps[1][0], maps[1][1]),
        )
    else:
        maps[0][0][0, 0] = value

    with pytest.raises(ValueError, match=match):
        StereoComposer(16, 8, rectify_maps=maps)


def test_compose_boundary_rejects_inconsistent_rectification_shapes():
    maps = rectification_maps()
    maps = (
        (maps[0][0][:, :4].copy(), maps[0][1]),
        (maps[1][0], maps[1][1]),
    )

    with pytest.raises(ValueError, match="lmapx.*same shape"):
        StereoComposer(16, 8, rectify_maps=maps)


def test_compose_boundary_rejects_the_remap_dimension_limit():
    arrays = {
        key: np.zeros((1, 32767), dtype=np.float32)
        for key in ("lmapx", "lmapy", "rmapx", "rmapy")
    }
    maps = (
        (arrays["lmapx"], arrays["lmapy"]),
        (arrays["rmapx"], arrays["rmapy"]),
    )

    with pytest.raises(ValueError, match="lmapx.*below 32767"):
        StereoComposer(16, 8, rectify_maps=maps)
