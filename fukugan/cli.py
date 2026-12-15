"""Command line entry point.

Usage:
    python -m fukugan [--config config.json] [--virtual] [--no-autostart]
    python -m fukugan calibrate ...
    python -m fukugan evaluate --input sequence.json [--output metrics.json]

Without --config, a two-device-camera default is used; --virtual selects
the built-in virtual cameras so the whole pipeline can be tried (and
verified) on a machine with no cameras attached.
"""

from __future__ import annotations

import argparse
import json
import sys

from .calibrate import calibrate_pair, save_calibration
from .config import Config
from .evaluation import evaluate_sequence, evaluation_json, load_evaluation_file
from .server import AppServer


def build_config(args: argparse.Namespace) -> Config:
    if args.config:
        cfg = Config.from_json_file(args.config)
    elif args.virtual:
        cfg = Config.default_virtual()
    else:
        cfg = Config()
        from .config import CameraConfig

        cfg.cameras = [
            CameraConfig(type="device", index=0, label="Left"),
            CameraConfig(type="device", index=1, label="Right"),
        ]
    if args.host:
        cfg.server.host = args.host
    if args.port:
        cfg.server.port = args.port
    return cfg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fukugan", description=__doc__)
    parser.add_argument("--config", help="path to a JSON config file")
    parser.add_argument("--virtual", action="store_true",
                        help="use virtual cameras (no hardware needed)")
    parser.add_argument("--host", help="override bind host")
    parser.add_argument("--port", type=int, help="override bind port")
    parser.add_argument("--no-autostart", action="store_true",
                        help="do not start streaming on launch")
    sub = parser.add_subparsers(dest="command")
    cal = sub.add_parser("calibrate",
                         help="run stereo calibration from image pairs")
    cal.add_argument("--left", nargs="+", required=True,
                     help="left-eye image files")
    cal.add_argument("--right", nargs="+", required=True,
                     help="right-eye image files")
    cal.add_argument("--out", required=True, help="output directory")
    cal.add_argument("--cols", type=int, default=9)
    cal.add_argument("--rows", type=int, default=6)
    cal.add_argument("--square-mm", type=float, default=25.0)
    ev = sub.add_parser("evaluate", help="evaluate a measured pose sequence")
    ev.add_argument("--input", required=True, help="pose-evaluation JSON file")
    ev.add_argument("--output", help="write metrics JSON here instead of stdout")
    args = parser.parse_args(argv)

    if args.command == "calibrate":
        return _run_calibrate(args)
    if args.command == "evaluate":
        return _run_evaluate(args)

    cfg = build_config(args)
    errors = cfg.validate()
    if errors:
        for err in errors:
            print(f"config error: {err}", file=sys.stderr)
        return 2
    server = AppServer(cfg)
    if not args.no_autostart:
        ok, message = server.pipeline.start()
        print(f"pipeline: {message}")
        if ok:
            server.start_loop()
    server.serve_forever()
    return 0


def _run_evaluate(args: argparse.Namespace) -> int:
    try:
        data = load_evaluation_file(args.input)
        result = evaluate_sequence(data)
        rendered = evaluation_json(result)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"evaluation failed: {exc}", file=sys.stderr)
        return 1
    if args.output:
        try:
            with open(args.output, "w", encoding="utf-8") as handle:
                handle.write(rendered + "\n")
        except OSError as exc:
            print(f"evaluation failed: could not write output: {exc}", file=sys.stderr)
            return 1
    else:
        print(rendered)
    return 0


def _run_calibrate(args: argparse.Namespace) -> int:
    import cv2

    def read_image(path: str):
        try:
            return cv2.imread(path)
        except cv2.error:
            return None

    left = [read_image(p) for p in args.left]
    right = [read_image(p) for p in args.right]
    bad = [p for p, img in zip(args.left + args.right, left + right)
           if img is None]
    if bad:
        print(f"could not read images: {bad}", file=sys.stderr)
        return 2
    try:
        result, notes = calibrate_pair(
            left, right,
            pattern_size=(args.cols, args.rows),
            square_mm=args.square_mm,
        )
    except ValueError as exc:
        print(f"calibration failed: {exc}", file=sys.stderr)
        return 1
    for note in notes:
        print(note)
    try:
        save_calibration(result, args.out)
        # The summary carries its own allow_nan=False guard: it must not
        # depend on save_calibration having rejected non-finite values
        # first, and a failure here is a calibration failure, not a crash.
        summary = json.dumps(
            {"stereo_error_px": result.stereo_error,
             "quality_ok": result.quality_ok},
            indent=2, allow_nan=False,
        )
    except ValueError as exc:
        print(f"calibration failed: {exc}", file=sys.stderr)
        return 1
    print(f"saved to {args.out} (baseline {result.baseline_mm:.1f} mm)")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
