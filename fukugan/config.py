"""Configuration definition and validation.

Validation never raises on the first problem: it returns the full list of
human-readable reasons so the UI / CLI can show *why* a config is rejected
instead of failing silently or with a bare traceback.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field, asdict
from typing import Any


MAX_FRAME_DIMENSION = 2**31 - 1

# 8K UHD (7680x4320) is the largest single-frame format Fukugan targets.
# Total pixels need their own cap because frame buffers scale with
# width*height: at this limit an RGB canvas is about 95 MiB, while the
# measured 40000x40000 config passed the per-dimension checks and then
# asked numpy for several GiB at once, ending in an OOM kill.
MAX_FRAME_PIXELS = 7680 * 4320

# Largest config file from_json_file will read. A real config is a few
# hundred bytes (examples/config.example.json is 562 bytes; hundreds of
# cameras would still stay in the tens of kilobytes), so this leaves
# orders of magnitude of headroom -- but json.load reads and builds the
# whole document before any validation can run, at roughly ten times
# the file size in memory (measured: a 105 MB flat JSON costs ~1.1 GB
# RSS and ~60 s), so an unbounded file is an unbounded cost that never
# reaches the reasoned load_errors path. The HTTP API caps request
# bodies separately (MAX_JSON_BODY_BYTES in server.py); this is the
# matching bound for the file path.
MAX_JSON_FILE_BYTES = 1024 * 1024


@dataclass
class CameraConfig:
    type: str = "device"  # "device" | "virtual"
    index: int = 0  # device index (type == "device")
    label: str = ""
    width: int = 1280
    height: int = 720
    fps: int = 30
    # Virtual cameras get a hue shift so left/right are distinguishable.
    hue: int = 0


@dataclass
class OutputConfig:
    width: int = 2560
    height: int = 720
    fps: int = 30
    bitrate_kbps: int = 12000


@dataclass
class SyncConfig:
    tolerance_ms: float = 50.0
    max_hold_frames: int = 5


@dataclass
class EncoderConfig:
    preference: str = "auto"  # "auto" | "nvenc" | "x264"
    preset: str = "veryfast"  # libx264 preset (ignored by nvenc except mapping)


@dataclass
class StreamConfig:
    hls_dir: str = "hls"
    hls_segment_seconds: int = 2
    hls_window: int = 6  # segments kept in the playlist
    rtsp_url: str = ""  # e.g. rtsp://localhost:8554/fukugan
    srt_url: str = ""  # e.g. srt://localhost:8890?streamid=publish:fukugan


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8080


@dataclass
class AlignmentConfig:
    # Manual per-eye pixel offsets applied after rectification. This is a
    # passive data holder, not a validating write API: mutations are checked
    # by Config.validate() at pipeline start, while runtime writes go through
    # Pipeline.update_alignment().
    left_x: int = 0
    left_y: int = 0
    right_x: int = 0
    right_y: int = 0


@dataclass
class Config:
    cameras: list[CameraConfig] = field(default_factory=list)
    output: OutputConfig = field(default_factory=OutputConfig)
    sync: SyncConfig = field(default_factory=SyncConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    stream: StreamConfig = field(default_factory=StreamConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    alignment: AlignmentConfig = field(default_factory=AlignmentConfig)
    # Explicit stereo pair as camera indices; empty = auto (outermost pair).
    pair: list[int] = field(default_factory=list)
    calibration_dir: str = ""  # directory written by fukugan.calibrate
    load_errors: list[str] = field(default_factory=list)

    # -- construction -----------------------------------------------------

    @classmethod
    def from_dict(cls, data: Any) -> "Config":
        cfg = cls()
        if not isinstance(data, dict):
            cfg.load_errors.append(
                f"config must be a JSON object, got {type(data).__name__}"
            )
            return cfg

        if "cameras" in data:
            cameras = data["cameras"]
            if not isinstance(cameras, list):
                cfg.load_errors.append(
                    f"cameras must be a list, got {type(cameras).__name__}"
                )
            else:
                for i, cam in enumerate(cameras):
                    if not isinstance(cam, dict):
                        cfg.load_errors.append(
                            f"camera {i}: entry must be an object, "
                            f"got {type(cam).__name__}"
                        )
                        continue
                    cfg.cameras.append(
                        _filtered(
                            CameraConfig, cam, cfg.load_errors, f"camera {i}: "
                        )
                    )

        for section, klass in (
            ("output", OutputConfig),
            ("sync", SyncConfig),
            ("encoder", EncoderConfig),
            ("stream", StreamConfig),
            ("server", ServerConfig),
            ("alignment", AlignmentConfig),
        ):
            if section not in data:
                continue
            value = data[section]
            if not isinstance(value, dict):
                cfg.load_errors.append(
                    f"{section} section must be an object, "
                    f"got {type(value).__name__}"
                )
                continue
            setattr(
                cfg,
                section,
                _filtered(klass, value, cfg.load_errors, f"{section}."),
            )

        if "pair" in data:
            pair = data["pair"]
            if not isinstance(pair, list) or any(
                isinstance(idx, bool) or not isinstance(idx, int) for idx in pair
            ):
                cfg.load_errors.append(
                    "pair must be a list of integer camera indices"
                )
            else:
                cfg.pair = list(pair)

        if "calibration_dir" in data:
            calibration_dir = data["calibration_dir"]
            if not isinstance(calibration_dir, str):
                cfg.load_errors.append("calibration_dir must be a string")
            else:
                cfg.calibration_dir = calibration_dir
        return cfg

    @classmethod
    def from_json_file(cls, path: str) -> "Config":
        try:
            size = os.path.getsize(path)
        except OSError:
            # Missing / unreadable: the open() below produces the
            # specific reasoned error for that case.
            size = None
        if size is not None and size > MAX_JSON_FILE_BYTES:
            cfg = cls()
            cfg.load_errors.append(
                f"config file is too large: {path}: {size} bytes "
                f"(max {MAX_JSON_FILE_BYTES})"
            )
            return cfg
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh, parse_constant=_reject_json_constant)
        except FileNotFoundError:
            cfg = cls()
            cfg.load_errors.append(f"config file not found: {path}")
            return cfg
        except OSError as exc:
            cfg = cls()
            cfg.load_errors.append(
                f"config file could not be read: {path}: {exc}"
            )
            return cfg
        except json.JSONDecodeError as exc:
            cfg = cls()
            cfg.load_errors.append(
                f"config file is not valid JSON: {path}: {exc}"
            )
            return cfg
        except RecursionError:
            # A file nested deeper than the interpreter's recursion
            # limit makes json.load raise RecursionError, which is not
            # a ValueError: without this clause one crafted file would
            # crash the caller with a traceback instead of joining the
            # load_errors list like every other parse failure.
            cfg = cls()
            cfg.load_errors.append(
                f"config file could not be parsed: {path}: "
                "JSON nesting is too deep"
            )
            return cfg
        except ValueError as exc:
            cfg = cls()
            cfg.load_errors.append(
                f"config file could not be parsed: {path}: {exc}"
            )
            return cfg
        return cls.from_dict(data)

    @classmethod
    def default_virtual(cls) -> "Config":
        """Two virtual cameras: the no-hardware demo / verification setup."""
        cfg = cls()
        cfg.cameras = [
            CameraConfig(type="virtual", label="Virtual L", hue=0),
            CameraConfig(type="virtual", label="Virtual R", hue=40),
        ]
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    # -- stereo pair selection --------------------------------------------

    def select_pair(self) -> tuple[int, int]:
        """Return (left_index, right_index) of the stereo pair.

        Explicit config wins. Otherwise the outermost two cameras form the
        pair (widest baseline); see docs/DESIGN.md section 6.
        """
        if len(self.pair) == 2:
            return int(self.pair[0]), int(self.pair[1])
        n = len(self.cameras)
        return 0, n - 1

    def reference_index(self) -> int:
        """The center camera: sync reference and fallback eye."""
        return len(self.cameras) // 2

    # -- validation ---------------------------------------------------------

    def validate(self) -> list[str]:
        errors: list[str] = list(self.load_errors)
        n = len(self.cameras)
        if n < 2:
            errors.append(
                f"at least 2 cameras are required for stereo capture, got {n}"
            )
        for i, cam in enumerate(self.cameras):
            if cam.type not in ("device", "virtual"):
                errors.append(
                    f"camera {i}: unknown type {cam.type!r} "
                    "(expected 'device' or 'virtual')"
                )
            invalid_integer_fields = set()
            for field_name in ("index", "width", "height", "fps", "hue"):
                value = getattr(cam, field_name)
                if type(value) is not int:
                    errors.append(
                        f"camera {i}: {field_name} must be an integer, "
                        f"got {type(value).__name__}"
                    )
                    invalid_integer_fields.add(field_name)
            if "index" not in invalid_integer_fields:
                if cam.type == "device" and cam.index < 0:
                    errors.append(f"camera {i}: device index must be >= 0")
                if cam.index > MAX_FRAME_DIMENSION:
                    errors.append(
                        f"camera {i}: index out of range: {cam.index} "
                        f"(max {MAX_FRAME_DIMENSION})"
                    )
            width_is_integer = "width" not in invalid_integer_fields
            height_is_integer = "height" not in invalid_integer_fields
            if width_is_integer and height_is_integer:
                if cam.width <= 0 or cam.height <= 0:
                    errors.append(
                        f"camera {i}: width/height must be positive, "
                        f"got {cam.width}x{cam.height}"
                    )
            else:
                if width_is_integer and cam.width <= 0:
                    errors.append(
                        f"camera {i}: width must be positive, got {cam.width}"
                    )
                if height_is_integer and cam.height <= 0:
                    errors.append(
                        f"camera {i}: height must be positive, got {cam.height}"
                    )
            for field_name, value in (
                ("width", cam.width),
                ("height", cam.height),
            ):
                if (
                    field_name not in invalid_integer_fields
                    and value > MAX_FRAME_DIMENSION
                ):
                    errors.append(
                        f"camera {i}: {field_name} out of range: {value} "
                        f"(max {MAX_FRAME_DIMENSION})"
                    )
            if (
                "width" not in invalid_integer_fields
                and "height" not in invalid_integer_fields
                and cam.width > 0
                and cam.height > 0
            ):
                pixels = cam.width * cam.height
                if pixels > MAX_FRAME_PIXELS:
                    errors.append(
                        f"camera {i}: width*height out of range: "
                        f"{cam.width}x{cam.height} = {pixels} pixels "
                        f"(max {MAX_FRAME_PIXELS})"
                    )
            if "fps" not in invalid_integer_fields and not (
                1 <= cam.fps <= 240
            ):
                errors.append(f"camera {i}: fps out of range: {cam.fps}")
        if self.pair:
            if len(self.pair) != 2:
                errors.append("pair must contain exactly 2 camera indices")
            else:
                pair_elements_are_integers = []
                for position, idx in enumerate(self.pair):
                    if type(idx) is not int:
                        errors.append(
                            f"pair element {position} must be an integer, "
                            f"got {type(idx).__name__}"
                        )
                        pair_elements_are_integers.append(False)
                        continue
                    pair_elements_are_integers.append(True)
                    if not (0 <= idx < n):
                        errors.append(
                            f"pair index {idx} out of range (cameras: {n})"
                        )
                if all(pair_elements_are_integers):
                    if self.pair[0] == self.pair[1]:
                        errors.append("pair indices must differ")
                    elif self.pair[0] > self.pair[1]:
                        errors.append(
                            "pair must be ordered (left index < right index)"
                        )
        out = self.output
        output_invalid_integer_fields = set()
        for field_name in ("width", "height", "fps", "bitrate_kbps"):
            value = getattr(out, field_name)
            if type(value) is not int:
                errors.append(
                    f"output {field_name} must be an integer, "
                    f"got {type(value).__name__}"
                )
                output_invalid_integer_fields.add(field_name)
        output_width_is_integer = "width" not in output_invalid_integer_fields
        output_height_is_integer = "height" not in output_invalid_integer_fields
        if output_width_is_integer and output_height_is_integer:
            if out.width <= 0 or out.height <= 0:
                errors.append(
                    f"output size must be positive, got {out.width}x{out.height}"
                )
        else:
            if output_width_is_integer and out.width <= 0:
                errors.append(
                    f"output width must be positive, got {out.width}"
                )
            if output_height_is_integer and out.height <= 0:
                errors.append(
                    f"output height must be positive, got {out.height}"
                )
        for field_name, value in (
            ("width", out.width),
            ("height", out.height),
        ):
            if (
                field_name not in output_invalid_integer_fields
                and value > MAX_FRAME_DIMENSION
            ):
                errors.append(
                    f"output {field_name} out of range: {value} "
                    f"(max {MAX_FRAME_DIMENSION})"
                )
        if (
            "width" not in output_invalid_integer_fields
            and "height" not in output_invalid_integer_fields
            and out.width > 0
            and out.height > 0
        ):
            pixels = out.width * out.height
            if pixels > MAX_FRAME_PIXELS:
                errors.append(
                    f"output width*height out of range: "
                    f"{out.width}x{out.height} = {pixels} pixels "
                    f"(max {MAX_FRAME_PIXELS})"
                )
        if "width" not in output_invalid_integer_fields and out.width % 2 != 0:
            errors.append(
                "output width must be even (two eyes side by side)"
            )
        if (
            "height" not in output_invalid_integer_fields
            and out.height % 2 != 0
        ):
            errors.append(
                "output height must be even (yuv420p requires even dimensions)"
            )
        if "fps" not in output_invalid_integer_fields and not (
            1 <= out.fps <= 240
        ):
            errors.append(f"output fps out of range: {out.fps}")
        if "bitrate_kbps" not in output_invalid_integer_fields:
            if out.bitrate_kbps < 100:
                errors.append(
                    f"output bitrate too low: {out.bitrate_kbps} kbps (min 100)"
                )
            if out.bitrate_kbps > MAX_FRAME_DIMENSION:
                errors.append(
                    f"output bitrate_kbps out of range: {out.bitrate_kbps} "
                    f"(max {MAX_FRAME_DIMENSION})"
                )
        try:
            tolerance_is_finite = math.isfinite(self.sync.tolerance_ms)
        except (TypeError, OverflowError):
            tolerance_is_finite = False
        if not tolerance_is_finite or self.sync.tolerance_ms <= 0:
            errors.append("sync tolerance_ms must be positive")
        if type(self.sync.max_hold_frames) is not int:
            errors.append(
                "sync max_hold_frames must be an integer, "
                f"got {type(self.sync.max_hold_frames).__name__}"
            )
        else:
            if self.sync.max_hold_frames < 0:
                errors.append("sync max_hold_frames must be >= 0")
            if self.sync.max_hold_frames > MAX_FRAME_DIMENSION:
                errors.append(
                    f"sync max_hold_frames out of range: "
                    f"{self.sync.max_hold_frames} (max {MAX_FRAME_DIMENSION})"
                )
        if self.encoder.preference not in ("auto", "nvenc", "x264"):
            errors.append(
                f"encoder preference {self.encoder.preference!r} is unknown "
                "(expected 'auto', 'nvenc' or 'x264')"
            )
        if type(self.server.port) is not int:
            errors.append(
                "server port must be an integer, "
                f"got {type(self.server.port).__name__}"
            )
        elif not (1 <= self.server.port <= 65535):
            errors.append(f"server port out of range: {self.server.port}")
        if type(self.stream.hls_segment_seconds) is not int:
            errors.append(
                "hls_segment_seconds must be an integer, "
                f"got {type(self.stream.hls_segment_seconds).__name__}"
            )
        else:
            if self.stream.hls_segment_seconds < 1:
                errors.append("hls_segment_seconds must be >= 1")
            if self.stream.hls_segment_seconds > MAX_FRAME_DIMENSION:
                errors.append(
                    f"hls_segment_seconds out of range: "
                    f"{self.stream.hls_segment_seconds} (max {MAX_FRAME_DIMENSION})"
                )
        if type(self.stream.hls_window) is not int:
            errors.append(
                "hls_window must be an integer, "
                f"got {type(self.stream.hls_window).__name__}"
            )
        else:
            if self.stream.hls_window < 2:
                errors.append("hls_window must be >= 2")
            if self.stream.hls_window > MAX_FRAME_DIMENSION:
                errors.append(
                    f"hls_window out of range: {self.stream.hls_window} "
                    f"(max {MAX_FRAME_DIMENSION})"
                )
        for name, url in (
            ("rtsp_url", self.stream.rtsp_url),
            ("srt_url", self.stream.srt_url),
        ):
            if type(url) is not str:
                errors.append(
                    f"stream {name} must be a string, "
                    f"got {type(url).__name__}"
                )
                continue
            if url and "://" not in url:
                errors.append(f"stream {name} is not a URL: {url!r}")
        for field_name, value in (
            ("left_x", self.alignment.left_x),
            ("left_y", self.alignment.left_y),
            ("right_x", self.alignment.right_x),
            ("right_y", self.alignment.right_y),
        ):
            if type(value) is not int:
                errors.append(
                    f"alignment {field_name} must be an integer, "
                    f"got {type(value).__name__}"
                )
                continue
            if not (-MAX_FRAME_DIMENSION <= value <= MAX_FRAME_DIMENSION):
                errors.append(
                    f"alignment {field_name} out of range: {value} "
                    f"(max -{MAX_FRAME_DIMENSION}..{MAX_FRAME_DIMENSION})"
                )
        return errors


def _reject_json_constant(token: str) -> float:
    # Python's json accepts the non-standard literals NaN, Infinity and
    # -Infinity by default. They are not valid JSON, and a NaN that lands
    # in a float field silently poisons every comparison it touches, so
    # refuse the file at parse time. (Overflow literals such as 1e999 do
    # not pass through here; they parse to inf and validate() rejects
    # them, as the tolerance check shows.)
    raise ValueError(f"non-finite number {token!r} is not valid JSON")


_SCALAR_FIELDS: dict[type, dict[str, type]] = {
    CameraConfig: {
        "type": str,
        "index": int,
        "label": str,
        "width": int,
        "height": int,
        "fps": int,
        "hue": int,
    },
    OutputConfig: {
        "width": int,
        "height": int,
        "fps": int,
        "bitrate_kbps": int,
    },
    SyncConfig: {
        "tolerance_ms": float,
        "max_hold_frames": int,
    },
    EncoderConfig: {
        "preference": str,
        "preset": str,
    },
    StreamConfig: {
        "hls_dir": str,
        "hls_segment_seconds": int,
        "hls_window": int,
        "rtsp_url": str,
        "srt_url": str,
    },
    ServerConfig: {
        "host": str,
        "port": int,
    },
    AlignmentConfig: {
        "left_x": int,
        "left_y": int,
        "right_x": int,
        "right_y": int,
    },
}


def _filtered(
    klass,
    data: dict[str, Any],
    errors: list[str] | None = None,
    prefix: str = "",
):
    """Build a dataclass from a dict, ignoring unknown keys."""
    allowed = {f.name for f in klass.__dataclass_fields__.values()}
    expected_types = _SCALAR_FIELDS.get(klass, {})
    kwargs = {}
    for key, value in data.items():
        if key not in allowed:
            continue
        expected = expected_types.get(key)
        if expected is not None and not _matches_scalar_type(value, expected):
            if errors is not None:
                errors.append(
                    f"{prefix}{key} must be {_scalar_type_name(expected)}, "
                    f"got {type(value).__name__}"
                )
            continue
        kwargs[key] = value
    return klass(**kwargs)


def _matches_scalar_type(value: Any, expected: type) -> bool:
    if expected is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if expected is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, expected)


def _scalar_type_name(expected: type) -> str:
    if expected is int:
        return "an integer"
    if expected is float:
        return "a number (float or int)"
    return "a string"
