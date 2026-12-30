import json

import pytest

from fukugan.config import (
    MAX_FRAME_DIMENSION,
    MAX_JSON_FILE_BYTES,
    CameraConfig,
    Config,
)


FRAME_PIXEL_CAP = 7680 * 4320
HUGE_INTEGER = 10**400


def two_virtual() -> Config:
    cfg = Config()
    cfg.cameras = [
        CameraConfig(type="virtual", label="L"),
        CameraConfig(type="virtual", label="R"),
    ]
    return cfg


def test_default_virtual_is_valid():
    assert Config.default_virtual().validate() == []


def test_too_few_cameras_is_an_error_with_reason():
    cfg = Config()
    cfg.cameras = [CameraConfig(type="virtual")]
    errors = cfg.validate()
    assert any("at least 2" in e for e in errors)


def test_unknown_camera_type_rejected():
    cfg = two_virtual()
    cfg.cameras[0].type = "hologram"
    assert any("unknown type" in e for e in cfg.validate())


def test_odd_output_width_rejected():
    cfg = two_virtual()
    cfg.output.width = 2561
    assert any("even" in e for e in cfg.validate())


def test_odd_output_height_rejected():
    cfg = two_virtual()
    cfg.output.height = 721
    assert any("even" in e for e in cfg.validate())


def test_bad_pair_rejected():
    cfg = two_virtual()
    cfg.pair = [1, 1]
    assert any("differ" in e for e in cfg.validate())
    cfg.pair = [0, 5]
    assert any("out of range" in e for e in cfg.validate())
    cfg.pair = [1, 0]
    assert any("ordered" in e for e in cfg.validate())


def test_pair_selection_defaults_to_outermost():
    cfg = Config()
    cfg.cameras = [CameraConfig(type="virtual") for _ in range(3)]
    assert cfg.select_pair() == (0, 2)
    assert cfg.reference_index() == 1
    cfg.pair = [0, 1]
    assert cfg.select_pair() == (0, 1)


def test_round_trip_through_dict():
    cfg = Config.default_virtual()
    cfg.stream.rtsp_url = "rtsp://localhost:8554/fukugan"
    again = Config.from_dict(cfg.to_dict())
    assert again.stream.rtsp_url == "rtsp://localhost:8554/fukugan"
    assert len(again.cameras) == 2
    assert again.validate() == []


def test_bad_url_and_port_rejected():
    cfg = two_virtual()
    cfg.stream.srt_url = "not a url"
    cfg.server.port = 70000
    errors = cfg.validate()
    assert any("not a URL" in e for e in errors)
    assert any("port" in e for e in errors)


def test_non_object_config_reports_load_error():
    cfg = Config.from_dict([])
    errors = cfg.validate()
    assert errors
    assert "config must be a JSON object" in errors[0]


def test_non_list_cameras_reports_load_error():
    cfg = Config.from_dict({"cameras": "ab"})
    assert cfg.cameras == []
    errors = cfg.validate()
    assert errors
    assert "cameras" in errors[0]
    assert "list" in errors[0]


def test_non_dict_camera_entries_are_skipped_with_index():
    cfg = Config.from_dict({"cameras": ["x", {"type": "virtual"}, 3]})
    assert len(cfg.cameras) == 1
    errors = cfg.validate()
    assert any("camera 0" in e for e in errors)
    assert any("camera 2" in e for e in errors)


@pytest.mark.parametrize(
    "section", ["output", "sync", "encoder", "stream", "server", "alignment"]
)
def test_non_dict_section_reports_load_error(section):
    cfg = Config.from_dict({section: "x"})
    assert getattr(cfg, section) == getattr(Config(), section)
    errors = cfg.validate()
    assert errors
    assert section in errors[0]
    assert "object" in errors[0]


def test_non_list_pair_reports_load_error():
    cfg = Config.from_dict({"pair": "ab"})
    assert cfg.pair == []
    errors = cfg.validate()
    assert errors
    assert "pair" in errors[0]


@pytest.mark.parametrize("pair", [["a", "b"], [0, True], [0, 1.5]])
def test_non_integer_pair_entries_report_load_error(pair):
    cfg = Config.from_dict({"pair": pair})
    assert cfg.pair == []
    errors = cfg.validate()
    assert errors
    assert "pair" in errors[0]


def test_non_string_calibration_dir_reports_load_error():
    cfg = Config.from_dict({"calibration_dir": 3})
    assert cfg.calibration_dir == ""
    errors = cfg.validate()
    assert errors
    assert "calibration_dir" in errors[0]


def valid_config_dict() -> dict:
    return Config.default_virtual().to_dict()


def test_camera_width_type_error_is_load_error_not_exception():
    data = valid_config_dict()
    data["cameras"][0]["width"] = "1280"
    cfg = Config.from_dict(data)
    errors = cfg.validate()
    assert cfg.cameras[0].width == 1280
    assert "camera 0: width must be an integer, got str" in errors


@pytest.mark.parametrize("field", ["width", "height"])
def test_camera_dimensions_above_implementation_limit_rejected(field):
    data = valid_config_dict()
    data["cameras"][0][field] = 2**31
    cfg = Config.from_dict(data)
    errors = cfg.validate()
    assert any(
        f"camera 0: {field} out of range" in error for error in errors
    )


@pytest.mark.parametrize("field", ["width", "height"])
def test_output_dimensions_above_implementation_limit_rejected(field):
    data = valid_config_dict()
    data["output"][field] = 2**31
    cfg = Config.from_dict(data)
    errors = cfg.validate()
    assert any(
        f"output {field} out of range" in error for error in errors
    )


@pytest.mark.parametrize("camera_type", ["device", "virtual"])
def test_camera_index_above_implementation_limit_rejected(camera_type):
    data = valid_config_dict()
    data["cameras"][0]["type"] = camera_type
    data["cameras"][0]["index"] = HUGE_INTEGER

    cfg = Config.from_dict(data)
    errors = cfg.validate()

    assert any(
        "camera 0: index out of range" in error
        and str(HUGE_INTEGER) in error
        and str(MAX_FRAME_DIMENSION) in error
        for error in errors
    )


@pytest.mark.parametrize(
    "section,field",
    [
        ("output", "bitrate_kbps"),
        ("sync", "max_hold_frames"),
        ("stream", "hls_segment_seconds"),
        ("stream", "hls_window"),
    ],
)
def test_integer_field_above_implementation_limit_rejected(section, field):
    data = valid_config_dict()
    data[section][field] = HUGE_INTEGER

    cfg = Config.from_dict(data)
    errors = cfg.validate()

    assert any(
        f"{field} out of range" in error
        and str(HUGE_INTEGER) in error
        and str(MAX_FRAME_DIMENSION) in error
        for error in errors
    )


@pytest.mark.parametrize("camera_type", ["device", "virtual"])
def test_camera_index_at_implementation_limit_is_accepted(camera_type):
    data = valid_config_dict()
    data["cameras"][0]["type"] = camera_type
    data["cameras"][0]["index"] = MAX_FRAME_DIMENSION

    cfg = Config.from_dict(data)

    assert cfg.validate() == []


@pytest.mark.parametrize(
    "section,field",
    [
        ("output", "bitrate_kbps"),
        ("sync", "max_hold_frames"),
        ("stream", "hls_segment_seconds"),
        ("stream", "hls_window"),
    ],
)
def test_integer_field_at_implementation_limit_is_accepted(section, field):
    data = valid_config_dict()
    data[section][field] = MAX_FRAME_DIMENSION

    cfg = Config.from_dict(data)

    assert cfg.validate() == []


def test_output_frame_pixels_above_cap_rejected_with_reason():
    data = valid_config_dict()
    data["output"]["width"] = 8000
    data["output"]["height"] = 5000

    cfg = Config.from_dict(data)
    errors = cfg.validate()

    assert any(
        "output width*height out of range" in error
        and "8000x5000" in error
        and str(8000 * 5000) in error
        and str(FRAME_PIXEL_CAP) in error
        for error in errors
    )


def test_camera_frame_pixels_above_cap_rejected_with_reason():
    data = valid_config_dict()
    data["cameras"][0]["width"] = 8000
    data["cameras"][0]["height"] = 5000

    cfg = Config.from_dict(data)
    errors = cfg.validate()

    assert any(
        "camera 0: width*height out of range" in error
        and "8000x5000" in error
        and str(8000 * 5000) in error
        and str(FRAME_PIXEL_CAP) in error
        for error in errors
    )


def test_output_at_frame_pixel_cap_is_accepted():
    data = valid_config_dict()
    data["output"]["width"] = 7680
    data["output"]["height"] = 4320
    assert 7680 * 4320 == FRAME_PIXEL_CAP

    cfg = Config.from_dict(data)

    assert cfg.validate() == []


def test_default_virtual_stays_within_frame_pixel_cap():
    cfg = Config.default_virtual()

    assert cfg.output.width * cfg.output.height <= FRAME_PIXEL_CAP
    assert all(
        cam.width * cam.height <= FRAME_PIXEL_CAP for cam in cfg.cameras
    )
    assert cfg.validate() == []


@pytest.mark.parametrize(
    "field", ["left_x", "left_y", "right_x", "right_y"]
)
@pytest.mark.parametrize("value", [-(2**31), 2**31, 10**400])
def test_alignment_offset_out_of_range_rejected(field, value):
    data = valid_config_dict()
    data["alignment"][field] = value
    cfg = Config.from_dict(data)
    errors = cfg.validate()
    assert any(
        f"alignment {field} out of range" in error
        and str(value) in error
        and str(2**31 - 1) in error
        for error in errors
    )


@pytest.mark.parametrize(
    "field", ["left_x", "left_y", "right_x", "right_y"]
)
@pytest.mark.parametrize("value", [-(2**31 - 1), 0, 2**31 - 1])
def test_alignment_offset_within_range_is_valid(field, value):
    data = valid_config_dict()
    data["alignment"][field] = value
    cfg = Config.from_dict(data)
    assert getattr(cfg.alignment, field) == value
    assert cfg.validate() == []


@pytest.mark.parametrize(
    "field", ["left_x", "left_y", "right_x", "right_y"]
)
@pytest.mark.parametrize("value", [1.5, True, "5", None])
def test_directly_mutated_alignment_offset_must_be_exact_integer(field, value):
    cfg = Config.default_virtual()
    setattr(cfg.alignment, field, value)

    errors = cfg.validate()

    assert any(
        f"alignment {field} must be an integer" in error
        and f"got {type(value).__name__}" in error
        for error in errors
    )


def test_validate_reports_every_bad_direct_alignment_mutation_without_raising():
    cfg = Config.default_virtual()
    cfg.alignment.left_x = 1.5
    cfg.alignment.left_y = True
    cfg.alignment.right_x = "5"
    cfg.alignment.right_y = None

    errors = cfg.validate()

    for field, value in (
        ("left_x", 1.5),
        ("left_y", True),
        ("right_x", "5"),
        ("right_y", None),
    ):
        assert any(
            f"alignment {field} must be an integer" in error
            and f"got {type(value).__name__}" in error
            for error in errors
        )


def test_output_width_type_error_is_load_error_not_exception():
    data = valid_config_dict()
    data["output"]["width"] = "2560"
    cfg = Config.from_dict(data)
    errors = cfg.validate()
    assert cfg.output.width == 2560
    assert "output.width must be an integer, got str" in errors


def test_server_port_type_error_is_load_error_not_exception():
    data = valid_config_dict()
    data["server"]["port"] = "8080"
    cfg = Config.from_dict(data)
    errors = cfg.validate()
    assert cfg.server.port == 8080
    assert "server.port must be an integer, got str" in errors


def test_stream_rtsp_url_type_error_is_load_error_not_exception():
    data = valid_config_dict()
    data["stream"]["rtsp_url"] = 123
    cfg = Config.from_dict(data)
    errors = cfg.validate()
    assert cfg.stream.rtsp_url == ""
    assert "stream.rtsp_url must be a string, got int" in errors


def test_sync_tolerance_type_error_is_load_error_not_exception():
    data = valid_config_dict()
    data["sync"]["tolerance_ms"] = "50"
    cfg = Config.from_dict(data)
    errors = cfg.validate()
    assert cfg.sync.tolerance_ms == 50.0
    assert "sync.tolerance_ms must be a number (float or int), got str" in errors


def test_sync_tolerance_accepts_int():
    data = valid_config_dict()
    data["sync"]["tolerance_ms"] = 50
    cfg = Config.from_dict(data)
    assert cfg.validate() == []


@pytest.mark.parametrize(
    "tolerance_ms", [float("nan"), float("inf"), float("-inf")]
)
def test_sync_tolerance_rejects_non_finite_values(tolerance_ms):
    data = valid_config_dict()
    data["sync"]["tolerance_ms"] = tolerance_ms
    cfg = Config.from_dict(data)
    assert "sync tolerance_ms must be positive" in cfg.validate()


@pytest.mark.parametrize("tolerance_ms", [50.0, 0.1])
def test_sync_tolerance_accepts_positive_finite_values(tolerance_ms):
    data = valid_config_dict()
    data["sync"]["tolerance_ms"] = tolerance_ms
    cfg = Config.from_dict(data)
    assert cfg.validate() == []


def test_huge_sync_tolerance_is_validation_error_not_exception():
    data = valid_config_dict()
    data["sync"]["tolerance_ms"] = 10**1000
    cfg = Config.from_dict(data)
    assert "sync tolerance_ms must be positive" in cfg.validate()


def test_camera_index_type_error_is_load_error_not_exception():
    data = valid_config_dict()
    data["cameras"][0]["index"] = "0"
    cfg = Config.from_dict(data)
    errors = cfg.validate()
    assert cfg.cameras[0].index == 0
    assert "camera 0: index must be an integer, got str" in errors


@pytest.mark.parametrize(
    "section,field,default",
    [
        ("output", "height", 720),
        ("server", "port", 8080),
        ("stream", "hls_window", 6),
        ("sync", "max_hold_frames", 5),
        ("alignment", "left_x", 0),
    ],
)
def test_bool_is_not_accepted_for_integer_fields(section, field, default):
    data = valid_config_dict()
    data[section][field] = True
    cfg = Config.from_dict(data)
    errors = cfg.validate()
    assert getattr(getattr(cfg, section), field) == default
    assert f"{section}.{field} must be an integer, got bool" in errors


def test_bool_is_not_accepted_for_camera_integer_fields():
    data = valid_config_dict()
    data["cameras"][0]["fps"] = True
    cfg = Config.from_dict(data)
    errors = cfg.validate()
    assert cfg.cameras[0].fps == 30
    assert "camera 0: fps must be an integer, got bool" in errors


def test_bool_is_not_accepted_for_tolerance_ms():
    data = valid_config_dict()
    data["sync"]["tolerance_ms"] = False
    cfg = Config.from_dict(data)
    errors = cfg.validate()
    assert cfg.sync.tolerance_ms == 50.0
    assert (
        "sync.tolerance_ms must be a number (float or int), got bool" in errors
    )


def test_json_integer_digit_limit_reports_load_error(tmp_path):
    data = Config.default_virtual().to_dict()
    text = json.dumps(data).replace(
        '"width": 1280', '"width": 1' + '0' * 4999, 1
    )
    path = tmp_path / "huge-integer.json"
    path.write_text(text, encoding="utf-8")

    cfg = Config.from_json_file(str(path))
    errors = cfg.validate()

    assert errors
    assert any(
        "config file could not be parsed" in error and str(path) in error
        for error in errors
    )


def test_malformed_json_file_reports_load_error(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text('{"cameras": [', encoding="utf-8")

    cfg = Config.from_json_file(str(path))
    errors = cfg.validate()

    assert errors
    assert any(
        "config file is not valid JSON" in error and str(path) in error
        for error in errors
    )


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_json_token_reports_load_error(tmp_path, token):
    path = tmp_path / "non-finite.json"
    path.write_text(
        '{"cameras": [{"type": "virtual"}, {"type": "virtual"}], '
        f'"sync": {{"tolerance_ms": {token}}}}}',
        encoding="utf-8",
    )

    cfg = Config.from_json_file(str(path))
    errors = cfg.validate()

    assert errors
    assert any(
        "config file could not be parsed" in error
        and "not valid JSON" in error
        for error in errors
    )
    # The default survives: the non-finite value never lands in the config.
    assert cfg.sync.tolerance_ms == 50.0


def test_non_finite_json_token_in_unknown_key_reports_load_error(tmp_path):
    path = tmp_path / "non-finite-unknown.json"
    path.write_text(
        '{"cameras": [{"type": "virtual"}, {"type": "virtual"}], '
        '"unrelated": NaN}',
        encoding="utf-8",
    )

    cfg = Config.from_json_file(str(path))

    assert any(
        "config file could not be parsed" in error
        for error in cfg.validate()
    )


def test_missing_json_file_reports_load_error(tmp_path):
    path = tmp_path / "missing.json"

    cfg = Config.from_json_file(str(path))
    errors = cfg.validate()

    assert errors
    assert any(
        "config file not found" in error and str(path) in error
        for error in errors
    )


def test_valid_json_file_round_trip(tmp_path):
    original = Config.default_virtual()
    original.stream.rtsp_url = "rtsp://localhost:8554/fukugan"
    path = tmp_path / "config.json"
    path.write_text(json.dumps(original.to_dict()), encoding="utf-8")

    cfg = Config.from_json_file(str(path))

    assert cfg.load_errors == []
    assert cfg.stream.rtsp_url == "rtsp://localhost:8554/fukugan"
    assert len(cfg.cameras) == 2
    assert cfg.validate() == []


def test_oversized_json_file_reports_load_error(tmp_path):
    # A file past the size cap must be rejected by size, with a reason,
    # before it is read: json.load would otherwise pay ~10x the file
    # size in memory before validation could reject anything (a 105 MB
    # flat JSON measured ~1.1 GB RSS / ~60 s and was accepted silently).
    path = tmp_path / "oversized.json"
    path.write_text(
        '{"padding": "' + "x" * MAX_JSON_FILE_BYTES + '"}',
        encoding="utf-8",
    )
    assert path.stat().st_size > MAX_JSON_FILE_BYTES

    cfg = Config.from_json_file(str(path))

    assert any(
        "config file is too large" in error and str(path) in error
        for error in cfg.load_errors
    )


def test_json_file_at_size_cap_still_loads(tmp_path):
    # The cap rejects strictly above MAX_JSON_FILE_BYTES; a valid file
    # at exactly the cap loads exactly as before.
    overhead = len('{"padding": ""}')
    path = tmp_path / "just-under.json"
    path.write_text(
        '{"padding": "' + "x" * (MAX_JSON_FILE_BYTES - overhead) + '"}',
        encoding="utf-8",
    )
    assert path.stat().st_size == MAX_JSON_FILE_BYTES

    cfg = Config.from_json_file(str(path))

    assert cfg.load_errors == []


def test_size_cap_leaves_real_configs_room():
    # Pin the yardstick: the shipped example config must stay far
    # below the cap, so the cap can only ever reject files no real
    # config resembles.
    import os

    example = os.path.join(
        os.path.dirname(__file__), "..", "examples", "config.example.json"
    )
    assert os.path.getsize(example) < MAX_JSON_FILE_BYTES // 100


def test_deeply_nested_json_file_reports_load_error(tmp_path):
    # Nesting past the parser's recursion limit must join load_errors
    # like every other parse failure, not escape as a RecursionError
    # traceback that kills the CLI before it can print the reasons.
    depth = 50000
    path = tmp_path / "nested.json"
    path.write_text(
        '{"cameras": ' + "[" * depth + "]" * depth + "}",
        encoding="utf-8",
    )

    cfg = Config.from_json_file(str(path))

    assert cfg.load_errors


def mutate_path(cfg: Config, path: tuple, value) -> None:
    target = cfg
    for part in path[:-1]:
        target = target[part] if isinstance(part, int) else getattr(target, part)
    setattr(target, path[-1], value)


DIRECT_INTEGER_FIELDS = [
    (("cameras", 0, "index"), "camera 0: index"),
    (("cameras", 0, "width"), "camera 0: width"),
    (("cameras", 0, "height"), "camera 0: height"),
    (("cameras", 0, "fps"), "camera 0: fps"),
    (("cameras", 0, "hue"), "camera 0: hue"),
    (("output", "width"), "output width"),
    (("output", "height"), "output height"),
    (("output", "fps"), "output fps"),
    (("output", "bitrate_kbps"), "output bitrate_kbps"),
    (("sync", "max_hold_frames"), "sync max_hold_frames"),
    (("server", "port"), "server port"),
    (("stream", "hls_segment_seconds"), "hls_segment_seconds"),
    (("stream", "hls_window"), "hls_window"),
]


@pytest.mark.parametrize("bad_value", ["5", True])
@pytest.mark.parametrize("path,label", DIRECT_INTEGER_FIELDS)
def test_directly_mutated_integer_field_returns_reason_without_raising(
    path, label, bad_value
):
    cfg = two_virtual()
    mutate_path(cfg, path, bad_value)

    errors = cfg.validate()

    assert errors == [
        f"{label} must be an integer, got {type(bad_value).__name__}"
    ]


@pytest.mark.parametrize("bad_value", ["0", True])
@pytest.mark.parametrize("position", [0, 1])
def test_directly_mutated_pair_element_returns_reason_without_raising(
    position, bad_value
):
    cfg = two_virtual()
    cfg.pair = [0, 1]
    cfg.pair[position] = bad_value

    errors = cfg.validate()

    assert errors == [
        f"pair element {position} must be an integer, "
        f"got {type(bad_value).__name__}"
    ]


def test_validate_collects_every_bad_direct_integer_mutation_without_raising():
    cfg = two_virtual()
    for path, _label in DIRECT_INTEGER_FIELDS:
        mutate_path(cfg, path, "5")
    cfg.pair = ["0", True]

    errors = cfg.validate()

    expected = [
        f"{label} must be an integer, got str"
        for _path, label in DIRECT_INTEGER_FIELDS[:5]
    ]
    expected.extend(
        [
            "pair element 0 must be an integer, got str",
            "pair element 1 must be an integer, got bool",
        ]
    )
    expected.extend(
        f"{label} must be an integer, got str"
        for _path, label in DIRECT_INTEGER_FIELDS[5:]
    )
    assert errors == expected


def test_validate_reports_non_string_stream_url_mutation_without_raising():
    cfg = two_virtual()
    cfg.stream.rtsp_url = 123
    cfg.stream.srt_url = b"srt://localhost:8890"

    errors = cfg.validate()

    assert errors == [
        "stream rtsp_url must be a string, got int",
        "stream srt_url must be a string, got bytes",
    ]


def test_validate_stream_url_positive_control():
    cfg = two_virtual()
    cfg.stream.rtsp_url = "rtsp://localhost:8554/fukugan"
    cfg.stream.srt_url = ""

    assert cfg.validate() == []


def test_direct_integer_type_guards_positive_control():
    cfg = two_virtual()
    cfg.cameras[0].index = 0
    cfg.cameras[0].width = 1280
    cfg.cameras[0].height = 720
    cfg.cameras[0].fps = 30
    cfg.cameras[0].hue = 0
    cfg.output.width = 2560
    cfg.output.height = 720
    cfg.output.fps = 30
    cfg.output.bitrate_kbps = 12000
    cfg.sync.max_hold_frames = 5
    cfg.server.port = 8080
    cfg.stream.hls_segment_seconds = 2
    cfg.stream.hls_window = 6
    cfg.pair = [0, 1]

    assert cfg.validate() == []
