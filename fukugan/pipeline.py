"""Pipeline orchestration: capture -> sync -> compose -> encode.

One reader thread per source feeds short per-source histories; the main
loop synchronizes, composes and writes raw frames to FFmpeg's stdin.
Every state transition and failure carries a human-readable reason that
is exposed through `status()` -- nothing fails silently.
"""

from __future__ import annotations

import math
import os
import subprocess
import threading
import time
from collections import deque

import numpy as np

from . import calibrate as calibrate_mod
from .compose import StereoComposer
from .config import Config, MAX_FRAME_DIMENSION
from .encoder import EncoderChoice, build_command, select_encoder
from .sources import SourceError, make_source
from .sync import FrameSynchronizer

HISTORY_LEN = 8


def _is_hls_segment_name(name: str) -> bool:
    stem = name[:-3] if name.endswith(".ts") else ""
    return stem.startswith("seg") and stem[3:].isdigit()


class HlsOutputMonitor:
    """Detect an FFmpeg process that consumes frames without producing HLS."""

    def __init__(self, hls_dir: str, fps: int, segment_seconds: int):
        self.playlist_path = os.path.join(hls_dir, "index.m3u8")
        self.frames_needed = max(1, int((2 * segment_seconds + 1) * fps))
        self._signature = self._read_signature()
        self._updated = False
        self._frames_at_update = 0

    def _read_signature(self) -> tuple[int, int, int] | None:
        try:
            stat = os.stat(self.playlist_path)
        except OSError:
            return None
        return (stat.st_ino, stat.st_mtime_ns, stat.st_size)

    def check(self, frames_written: int) -> str | None:
        signature = self._read_signature()
        valid = signature is not None and signature[2] > 0
        if valid and signature != self._signature:
            self._signature = signature
            self._updated = True
            self._frames_at_update = frames_written
        if frames_written < self.frames_needed:
            return None
        if not valid:
            return (
                f"HLS output is not being written: {self.playlist_path} "
                "is missing or empty; check free space and permissions"
            )
        if not self._updated:
            return (
                f"HLS output is not being written: {self.playlist_path} "
                "has not been updated since the encoder started; "
                "check free space and permissions"
            )
        if frames_written - self._frames_at_update >= self.frames_needed:
            return (
                f"HLS output stopped updating: {self.playlist_path}; "
                "check free space and permissions"
            )
        return None


class Pipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.state = "idle"  # idle|starting|running|degraded|error
        self.reasons: list[str] = []
        self.encoder_choice: EncoderChoice | None = None
        self.stats = {
            "frames_composed": 0,
            "frames_written": 0,
            "sync_events": 0,
        }
        self._lock = threading.Lock()
        self._alignment_lock = threading.Lock()
        self._stop = threading.Event()
        self._capture_stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._sources: list = []
        self._histories: list[deque] = []
        self._proc: subprocess.Popen | None = None
        self._hls_monitor: HlsOutputMonitor | None = None
        self._frames_written_at_encoder_start = 0
        self._latest_preview: np.ndarray | None = None
        self._calibration_warnings: list[str] = []
        self._started_at: float | None = None

    def update_alignment(self, updates: dict[str, int]) -> tuple[int, int, int, int]:
        valid_keys = ("left_x", "left_y", "right_x", "right_y")
        with self._alignment_lock:
            validated = []
            for key, value in updates.items():
                if key not in valid_keys:
                    raise ValueError(
                        f"unknown alignment field {key!r} "
                        f"(expected one of: {', '.join(valid_keys)})"
                    )
                if type(value) is not int:
                    raise ValueError(
                        f"{key} must be an integer, got {type(value).__name__}"
                    )
                if not (-MAX_FRAME_DIMENSION <= value <= MAX_FRAME_DIMENSION):
                    raise ValueError(
                        f"{key} out of range: {value} "
                        f"(max -{MAX_FRAME_DIMENSION}..{MAX_FRAME_DIMENSION})"
                    )
                validated.append((key, value))
            align = self.cfg.alignment
            for key, value in validated:
                setattr(align, key, value)
            return self._alignment_snapshot_locked()

    def alignment_snapshot(self) -> tuple[int, int, int, int]:
        with self._alignment_lock:
            return self._alignment_snapshot_locked()

    def _alignment_snapshot_locked(self) -> tuple[int, int, int, int]:
        align = self.cfg.alignment
        return align.left_x, align.left_y, align.right_x, align.right_y

    # -- lifecycle --------------------------------------------------------

    def start(self) -> tuple[bool, str]:
        with self._lock:
            if self.state in ("starting", "running", "degraded"):
                return False, "pipeline is already running"
            errors = self.cfg.validate()
            if errors:
                self.state = "error"
                self.reasons = errors
                return False, "; ".join(errors)
            self.state = "starting"
            self.reasons = []
        try:
            self._open_sources()
            self._load_calibration()
            self.encoder_choice = select_encoder(
                self.cfg.encoder.preference, self.cfg.encoder.preset
            )
            self._start_ffmpeg()
        except (SourceError, OSError, RuntimeError) as exc:
            self._fail(str(exc))
            return False, str(exc)
        self._stop = threading.Event()
        self._capture_stop = threading.Event()
        self._started_at = time.monotonic()
        with self._lock:
            self.state = "running"
            self.reasons = [self.encoder_choice.reason] + self._calibration_warnings
        return True, "started"

    def stop(self) -> None:
        self._stop.set()
        self._stop_capture_inputs()
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
                try:
                    self._proc.wait(timeout=2)
                except Exception:
                    pass
            self._proc = None
        with self._lock:
            if self.state != "error":
                self.state = "idle"
            self.reasons = []

    def _fail(self, reason: str) -> None:
        with self._lock:
            self.state = "error"
            self.reasons = [reason]
        for src in self._sources:
            try:
                src.close()
            except Exception:
                pass
        self._sources = []

    def _stop_capture_inputs(self) -> None:
        self._capture_stop.set()
        for thread in list(self._threads):
            thread.join(timeout=2.0)
        self._threads = []
        for src in list(self._sources):
            try:
                src.close()
            except Exception:
                pass
        self._sources = []

    def _capture_fingerprint(self) -> tuple:
        """Capture-affecting camera configuration as a comparable value."""
        return (
            tuple(
                (
                    camera.type,
                    camera.index,
                    camera.width,
                    camera.height,
                    camera.fps,
                    camera.hue,
                )
                for camera in self.cfg.cameras
            ),
            tuple(self.cfg.pair),
        )

    def _replace_capture_inputs(self) -> None:
        errors = self.cfg.validate()
        if errors:
            raise SourceError("; ".join(errors))
        self._stop_capture_inputs()
        self._capture_stop = threading.Event()
        self._open_sources()

    # -- setup ------------------------------------------------------------

    def _open_sources(self) -> None:
        n = len(self.cfg.cameras)
        ref = self.cfg.reference_index()
        self._sources = []
        self._source_ok: list[bool] = []
        self._histories = [deque(maxlen=HISTORY_LEN) for _ in range(n)]
        failures: list[str] = []
        for i, cam_cfg in enumerate(self.cfg.cameras):
            # Virtual cameras fan out symmetrically around the center so
            # the outermost pair shows the widest parallax.
            parallax = 24 + 14 * abs(i - ref)
            src = make_source(cam_cfg, virtual_parallax=parallax)
            try:
                src.open()
                self._source_ok.append(True)
            except SourceError as exc:
                failures.append(str(exc))
                self._source_ok.append(False)
            self._sources.append(src)
        pair = self.cfg.select_pair()
        if not any(self._source_ok):
            raise SourceError(
                "no camera could be opened: " + "; ".join(failures)
            )
        for idx in pair:
            if not self._source_ok[idx]:
                raise SourceError(
                    f"stereo pair camera {idx} could not be opened: "
                    + "; ".join(failures)
                )
        if failures:
            with self._lock:
                self.reasons = failures

    def _load_calibration(self) -> None:
        self._rectify_maps = None
        self._calibration_warnings = []
        directory = self.cfg.calibration_dir
        if not directory:
            return
        if not os.path.isdir(directory):
            self._calibration_warnings.append(
                f"calibration_dir {directory!r} does not exist; "
                "running without rectification"
            )
            return
        try:
            _, maps, warnings = calibrate_mod.load_calibration(directory)
            self._rectify_maps = maps
            self._calibration_warnings = warnings
        except (OSError, KeyError, ValueError) as exc:
            self._calibration_warnings.append(
                f"calibration could not be loaded ({exc}); "
                "running without rectification"
            )

    def _clear_hls_output(self) -> None:
        for name in os.listdir(self.cfg.stream.hls_dir):
            if name == "index.m3u8" or _is_hls_segment_name(name):
                os.unlink(os.path.join(self.cfg.stream.hls_dir, name))

    def _start_ffmpeg(self) -> None:
        os.makedirs(self.cfg.stream.hls_dir, exist_ok=True)
        self._clear_hls_output()
        assert self.encoder_choice is not None
        cmd = build_command(self.cfg, self.encoder_choice)
        self._hls_monitor = HlsOutputMonitor(
            self.cfg.stream.hls_dir,
            self.cfg.output.fps,
            self.cfg.stream.hls_segment_seconds,
        )
        self._frames_written_at_encoder_start = self.stats["frames_written"]
        self._proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    def _terminate_encoder(self) -> None:
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)
        self._proc = None

    # -- capture threads ----------------------------------------------------

    def _reader(self, src, history: deque, stop: threading.Event) -> None:
        while not stop.is_set():
            item = src.read()
            if item is None:
                time.sleep(0.002)
                continue
            if stop.is_set():
                break
            ts, frame = item
            if not math.isfinite(ts) or ts > time.monotonic():
                continue
            if history and ts < history[-1][0]:
                continue
            history.append((ts, frame))

    def _start_reader_threads(
        self,
        sources: list,
        source_ok: list[bool],
        histories: list[deque],
        capture_stop: threading.Event,
    ) -> str | None:
        for i in range(len(sources)):
            if not source_ok[i]:
                continue  # failed sources stay silent; sync reports them
            thread = threading.Thread(
                target=self._reader,
                args=(sources[i], histories[i], capture_stop),
                daemon=True,
                name=f"reader-{i}",
            )
            try:
                thread.start()
            except RuntimeError as exc:
                capture_stop.set()
                for started in self._threads:
                    started.join(timeout=2.0)
                self._threads = [
                    started for started in self._threads if started.is_alive()
                ]
                return (
                    f"camera input {i}: reader thread could not be started: "
                    f"{exc}; reduce the number of cameras or free system resources"
                )
            self._threads.append(thread)
        return None

    # -- main loop ----------------------------------------------------------

    def run_forever(self) -> None:
        """Blocking compose/encode loop; call from the main thread or a
        dedicated thread after start()."""
        cfg = self.cfg
        stop = self._stop
        encoder = self._proc
        hls_monitor = self._hls_monitor
        frames_written_at_encoder_start = self._frames_written_at_encoder_start

        def start_capture():
            started_at = time.monotonic()
            sources = list(self._sources)
            source_ok = list(self._source_ok)
            histories = list(self._histories)
            syncer = FrameSynchronizer(
                len(cfg.cameras),
                tolerance_ms=cfg.sync.tolerance_ms,
                max_hold_frames=cfg.sync.max_hold_frames,
            )
            stale_after_ms = [
                max(
                    cfg.sync.tolerance_ms,
                    cfg.sync.max_hold_frames * 1000.0 / max(1, camera.fps),
                )
                for camera in cfg.cameras
            ]
            reader_error = self._start_reader_threads(
                sources, source_ok, histories, self._capture_stop
            )
            state = (
                cfg.select_pair(),
                cfg.reference_index(),
                histories,
                syncer,
                stale_after_ms,
                started_at,
            )
            return state, reader_error

        left_x, left_y, right_x, right_y = self.alignment_snapshot()
        composer = StereoComposer(
            cfg.output.width, cfg.output.height,
            left_offset=(left_x, left_y),
            right_offset=(right_x, right_y),
            rectify_maps=getattr(self, "_rectify_maps", None),
        )
        capture_fingerprint = self._capture_fingerprint()
        capture_state, reader_error = start_capture()
        if reader_error is not None:
            self._terminate_encoder()
            self._fail(reader_error)
            return
        (pair, ref, histories, syncer, stale_after_ms,
         capture_started_at) = capture_state

        period = 1.0 / cfg.output.fps
        next_tick = time.monotonic()
        last_reference_ts: float | None = None
        while not stop.is_set():
            if self._capture_fingerprint() != capture_fingerprint:
                try:
                    self._replace_capture_inputs()
                except SourceError as exc:
                    self._terminate_encoder()
                    self._fail(
                        "camera configuration change could not be applied: "
                        f"{exc}"
                    )
                    return
                capture_state, reader_error = start_capture()
                if reader_error is not None:
                    self._terminate_encoder()
                    self._fail(reader_error)
                    return
                (pair, ref, histories, syncer, stale_after_ms,
                 capture_started_at) = capture_state
                capture_fingerprint = self._capture_fingerprint()
                last_reference_ts = None
            now = time.monotonic()
            if now < next_tick:
                time.sleep(min(next_tick - now, 0.005))
                continue
            next_tick += period
            if next_tick < now:
                next_tick = now + period
            history_snapshot = [list(h) for h in histories]
            missing_pair = [i for i in pair if not history_snapshot[i]]
            if missing_pair:
                capture_age_ms = (now - capture_started_at) * 1000.0
                if all(
                    capture_age_ms <= stale_after_ms[i]
                    for i in missing_pair
                ):
                    continue  # still warming up
            reference_ts = self._reference_ts(
                history_snapshot, ref, pair,
                tolerance_ms=cfg.sync.tolerance_ms,
                now=time.monotonic(),
                minimum_ts=last_reference_ts,
                stale_after_ms=stale_after_ms,
            )
            last_reference_ts = reference_ts
            result = syncer.synchronize(history_snapshot, reference_ts)
            # A missing non-pair input must not stall the stream: the
            # composer decides whether both eyes can be filled (with the
            # center camera as fallback) and reports why when it cannot.
            fallback_available = (
                ref < len(result.frames)
                and not result.dead[ref]
                and result.frames[ref] is not None
            )
            frames_for_composition = [
                None
                if (
                    result.dead[i]
                    and i != ref
                    and fallback_available
                )
                else frame
                for i, frame in enumerate(result.frames)
            ]
            frame, notes = composer.compose_with_fallback(
                frames_for_composition, pair, ref
            )
            if stop.is_set():
                break
            sync_notes = bool(result.reasons or notes)
            if sync_notes or self.state == "degraded":
                if sync_notes:
                    self.stats["sync_events"] += 1
                with self._lock:
                    base_reasons = (
                        [self.encoder_choice.reason]
                        + self._calibration_warnings
                    )
                    if sync_notes:
                        self.reasons = base_reasons + result.reasons + notes
                    if self.state == "running" and (result.degraded or notes):
                        self.state = "degraded"
                    elif self.state == "degraded" and not result.degraded and not notes:
                        self.state = "running"
                        self.reasons = base_reasons
            if frame is None:
                continue
            self.stats["frames_composed"] += 1
            self._latest_preview = frame
            if encoder is not None and encoder.stdin is not None:
                try:
                    encoder.stdin.write(frame.tobytes())
                    self.stats["frames_written"] += 1
                except (BrokenPipeError, OSError, ValueError) as exc:
                    if stop.is_set():
                        return
                    self._fail(f"encoder pipe broke: {exc}")
                    return
            if hls_monitor is not None:
                frames_written = (
                    self.stats["frames_written"]
                    - frames_written_at_encoder_start
                )
                output_problem = hls_monitor.check(frames_written)
                if output_problem is not None:
                    self._terminate_encoder()
                    self._fail(output_problem)
                    return
            if encoder is not None and encoder.poll() is not None:
                self._fail(
                    f"ffmpeg exited unexpectedly with code "
                    f"{encoder.returncode}"
                )
                return

    @staticmethod
    def _reference_ts(
        histories, ref: int, pair: tuple[int, int], *,
        tolerance_ms: float, now: float,
        minimum_ts: float | None = None,
        stale_after_ms: list[float] | None = None,
    ) -> float:
        """Sync reference: the center camera's newest frame when it agrees
        with the stereo pair, else the consensus time across them.

        Camera timestamps use the local monotonic clock, so a timestamp in
        the future is evidence of a broken input rather than a usable sync
        reference. Inputs whose newest frame is older than their staleness
        budget do not vote in the consensus while any fresher input remains:
        after a total input stall, their frozen timestamps must not outvote
        the first camera that recovers. The selected reference itself also
        never moves backwards within a run: switching away from the center
        camera must not make an already-issued frame become the newest
        candidate again.
        """
        indices = list(dict.fromkeys((*pair, ref)))
        usable: dict[int, float] = {}
        fresh: dict[int, float] = {}
        for i in indices:
            if not histories[i]:
                continue
            ts = histories[i][-1][0]
            if not math.isfinite(ts) or ts > now:
                continue
            usable[i] = ts
            if stale_after_ms is not None:
                budget = (
                    stale_after_ms[i]
                    if i < len(stale_after_ms)
                    else tolerance_ms
                )
                if (now - ts) * 1000.0 <= budget:
                    fresh[i] = ts
        voting = usable if stale_after_ms is None else fresh
        candidates = list(voting.values())
        consensus = (
            sorted(candidates)[len(candidates) // 2]
            if candidates
            else now
        )
        reference = consensus
        if ref not in pair and ref in voting:
            center_ts = voting[ref]
            if abs(center_ts - consensus) * 1000.0 <= tolerance_ms:
                reference = center_ts
        if minimum_ts is not None and math.isfinite(minimum_ts):
            reference = max(reference, minimum_ts)
        return reference

    # -- introspection ------------------------------------------------------

    def preview_jpeg(self) -> bytes | None:
        frame = self._latest_preview
        if frame is None:
            return None
        import cv2

        ok, buf = cv2.imencode(".jpg", frame,
                               [cv2.IMWRITE_JPEG_QUALITY, 70])
        return buf.tobytes() if ok else None

    def status(self) -> dict:
        left_x, left_y, right_x, right_y = self.alignment_snapshot()
        with self._lock:
            return {
                "state": self.state,
                "alignment": {
                    "left_x": left_x,
                    "left_y": left_y,
                    "right_x": right_x,
                    "right_y": right_y,
                },
                "reasons": list(self.reasons),
                "encoder": (
                    {
                        "codec": self.encoder_choice.codec,
                        "hardware": self.encoder_choice.hardware,
                        "reason": self.encoder_choice.reason,
                    }
                    if self.encoder_choice
                    else None
                ),
                "stats": dict(self.stats),
                "cameras": [
                    {"index": i, "type": c.type,
                     "label": c.label or f"Camera {i}"}
                    for i, c in enumerate(self.cfg.cameras)
                ],
                "pair": list(self.cfg.select_pair()),
                "reference": self.cfg.reference_index(),
                "uptime_seconds": (
                    round(time.monotonic() - self._started_at, 1)
                    if self._started_at and self.state in ("running", "degraded")
                    else 0
                ),
            }
