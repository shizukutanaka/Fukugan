import os
import threading
import time
from collections import deque

import numpy as np
import pytest

import fukugan.pipeline as pipeline_mod
from fukugan.config import CameraConfig, Config, MAX_FRAME_DIMENSION
from fukugan.encoder import EncoderChoice
from fukugan.pipeline import HlsOutputMonitor, Pipeline
from fukugan.sync import FrameSynchronizer


def write_playlist(path, body: str, stamp_ns: int) -> None:
    path.write_text(body, encoding="utf-8")
    os.utime(path, ns=(stamp_ns, stamp_ns))


def test_update_alignment_empty_update_is_a_noop():
    pipeline = Pipeline(Config.default_virtual())

    assert pipeline.update_alignment({}) == (0, 0, 0, 0)
    assert pipeline.alignment_snapshot() == (0, 0, 0, 0)


def test_update_alignment_applies_valid_values():
    pipeline = Pipeline(Config.default_virtual())

    assert pipeline.update_alignment({
        "left_x": 3,
        "left_y": -2,
        "right_x": 7,
        "right_y": -5,
    }) == (3, -2, 7, -5)
    assert pipeline.alignment_snapshot() == (3, -2, 7, -5)


@pytest.mark.parametrize("value", [1.9, True, "5"])
def test_update_alignment_rejects_non_exact_integer_values(value):
    pipeline = Pipeline(Config.default_virtual())

    with pytest.raises(ValueError) as excinfo:
        pipeline.update_alignment({"left_x": value})

    message = str(excinfo.value)
    assert "left_x" in message
    assert type(value).__name__ in message
    assert "integer" in message
    assert pipeline.alignment_snapshot() == (0, 0, 0, 0)
    assert pipeline.cfg.validate() == []


def test_update_alignment_rejects_unknown_keys_without_applying():
    pipeline = Pipeline(Config.default_virtual())

    with pytest.raises(ValueError) as excinfo:
        pipeline.update_alignment({"left_x": 3, "bogus": 1})

    assert "bogus" in str(excinfo.value)
    assert pipeline.alignment_snapshot() == (0, 0, 0, 0)
    assert not hasattr(pipeline.cfg.alignment, "bogus")
    assert pipeline.cfg.validate() == []


@pytest.mark.parametrize(
    "value", [-(MAX_FRAME_DIMENSION + 1), MAX_FRAME_DIMENSION + 1, 10**400]
)
def test_update_alignment_rejects_out_of_range_values(value):
    pipeline = Pipeline(Config.default_virtual())

    with pytest.raises(ValueError) as excinfo:
        pipeline.update_alignment({"right_y": value})

    message = str(excinfo.value)
    assert "right_y" in message
    assert str(value) in message
    assert str(MAX_FRAME_DIMENSION) in message
    assert "out of range" in message
    assert pipeline.alignment_snapshot() == (0, 0, 0, 0)
    assert pipeline.cfg.validate() == []


def test_update_alignment_rejected_mixed_update_is_atomic():
    pipeline = Pipeline(Config.default_virtual())
    pipeline.update_alignment({
        "left_x": 1,
        "left_y": 2,
        "right_x": 3,
        "right_y": 4,
    })

    with pytest.raises(ValueError):
        pipeline.update_alignment({
            "left_x": 10,
            "left_y": 20,
            "right_x": 30,
            "right_y": "40",
        })

    assert pipeline.alignment_snapshot() == (1, 2, 3, 4)
    assert pipeline.cfg.validate() == []


@pytest.mark.parametrize("value", [-MAX_FRAME_DIMENSION, MAX_FRAME_DIMENSION])
def test_update_alignment_accepts_boundary_values(value):
    pipeline = Pipeline(Config.default_virtual())

    assert pipeline.update_alignment({"right_y": value}) == (0, 0, 0, value)
    assert pipeline.cfg.validate() == []


def test_alignment_snapshot_is_an_immutable_read_only_view():
    pipeline = Pipeline(Config.default_virtual())

    snapshot = pipeline.alignment_snapshot()

    # This read surface is intentionally passive: it exposes a value tuple,
    # not a mutable handle into AlignmentConfig. Runtime writes go through
    # update_alignment(); direct dataclass edits remain passive data and are
    # checked by Config.validate() before pipeline start.
    assert type(snapshot) is tuple
    with pytest.raises(TypeError):
        snapshot[0] = 9
    assert pipeline.alignment_snapshot() == (0, 0, 0, 0)


def test_direct_alignment_mutation_is_passive_until_startup_validation():
    pipeline = Pipeline(Config.default_virtual())
    pipeline.cfg.alignment.left_x = "9"

    # AlignmentConfig is deliberately a mutable passive data holder rather
    # than a validating write API. Mutation can therefore exist in memory,
    # but the startup boundary must reject it with reasons instead of
    # consuming it or raising a bare TypeError.
    assert pipeline.alignment_snapshot() == ("9", 0, 0, 0)
    errors = pipeline.cfg.validate()
    assert any(
        "alignment left_x must be an integer" in error and "got str" in error
        for error in errors
    )
    ok, message = pipeline.start()
    assert not ok
    assert "alignment left_x must be an integer" in message
    assert pipeline.state == "error"


def test_missing_playlist_is_accepted_only_during_startup_grace(tmp_path):
    monitor = HlsOutputMonitor(str(tmp_path), fps=10, segment_seconds=1)

    assert monitor.frames_needed == 30
    assert monitor.check(29) is None
    problem = monitor.check(30)
    assert problem is not None
    assert "missing or empty" in problem
    assert "free space and permissions" in problem


def test_stale_preexisting_playlist_is_rejected(tmp_path):
    playlist = tmp_path / "index.m3u8"
    write_playlist(playlist, "#EXTM3U\n", 1_000_000_000)
    monitor = HlsOutputMonitor(str(tmp_path), fps=10, segment_seconds=1)

    problem = monitor.check(30)
    assert problem is not None
    assert "has not been updated" in problem


def test_regularly_updated_playlist_is_accepted(tmp_path):
    playlist = tmp_path / "index.m3u8"
    monitor = HlsOutputMonitor(str(tmp_path), fps=10, segment_seconds=1)
    write_playlist(playlist, "#EXTM3U\n#EXT-X-MEDIA-SEQUENCE:0\n", 1_000_000_000)
    assert monitor.check(1) is None
    assert monitor.check(30) is None

    write_playlist(playlist, "#EXTM3U\n#EXT-X-MEDIA-SEQUENCE:1\n", 1_000_100_000)
    assert monitor.check(31) is None
    assert monitor.check(60) is None


def test_playlist_that_stops_updating_is_rejected(tmp_path):
    playlist = tmp_path / "index.m3u8"
    monitor = HlsOutputMonitor(str(tmp_path), fps=10, segment_seconds=1)
    write_playlist(playlist, "#EXTM3U\n", 1_000_000_000)
    assert monitor.check(1) is None

    problem = monitor.check(61)
    assert problem is not None
    assert "stopped updating" in problem


def test_empty_playlist_after_update_is_rejected(tmp_path):
    playlist = tmp_path / "index.m3u8"
    monitor = HlsOutputMonitor(str(tmp_path), fps=10, segment_seconds=1)
    write_playlist(playlist, "#EXTM3U\n", 1_000_000_000)
    assert monitor.check(1) is None

    write_playlist(playlist, "", 1_000_100_000)
    assert monitor.check(29) is None
    problem = monitor.check(30)
    assert problem is not None
    assert "missing or empty" in problem


class FakeStdin:
    def write(self, data: bytes) -> int:
        return len(data)

    def close(self) -> None:
        pass


class FakeProcess:
    def __init__(self):
        self.stdin = FakeStdin()
        self.terminated = False
        self.killed = False

    def poll(self):
        return None

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.killed = True


def test_stop_reaps_encoder_killed_after_shutdown_timeout():
    cfg = Config.default_virtual()
    pipeline = Pipeline(cfg)

    class HangingProcess(FakeProcess):
        def __init__(self):
            super().__init__()
            self.wait_timeouts = []
            self.reaped = False

        def wait(self, timeout=None):
            self.wait_timeouts.append(timeout)
            if not self.killed:
                raise pipeline_mod.subprocess.TimeoutExpired("ffmpeg", timeout)
            self.reaped = True
            return -9

    proc = HangingProcess()
    pipeline._proc = proc

    pipeline.stop()

    assert proc.killed
    assert proc.wait_timeouts == [5, 2]
    assert proc.reaped
    assert pipeline._proc is None


def test_start_ffmpeg_clears_stale_hls_output(monkeypatch, tmp_path):
    stale_playlist = tmp_path / "index.m3u8"
    stale_playlist.write_text("#EXTM3U\nseg00000.ts\n", encoding="utf-8")
    (tmp_path / "seg00000.ts").write_bytes(b"old segment")
    (tmp_path / "seg00001.ts").write_bytes(b"old segment")
    unrelated = tmp_path / "segment-notes.ts"
    unrelated.write_bytes(b"not encoder output")

    cfg = Config.default_virtual()
    cfg.stream.hls_dir = str(tmp_path)
    pipeline = Pipeline(cfg)
    pipeline.encoder_choice = EncoderChoice("libx264", False, "test")
    popen_calls = []

    def fake_popen(*args, **kwargs):
        popen_calls.append((args, kwargs))
        return FakeProcess()

    monkeypatch.setattr(pipeline_mod.subprocess, "Popen", fake_popen)

    pipeline._start_ffmpeg()

    assert popen_calls
    assert not stale_playlist.exists()
    assert not (tmp_path / "seg00000.ts").exists()
    assert not (tmp_path / "seg00001.ts").exists()
    assert unrelated.read_bytes() == b"not encoder output"


class FailingMonitor:
    def check(self, frames_written: int) -> str:
        return "simulated output failure"


def test_pipeline_reports_output_failure_and_terminates_encoder(tmp_path):
    cfg = Config.default_virtual()
    cfg.output.width = 64
    cfg.output.height = 32
    cfg.output.fps = 10
    pipeline = Pipeline(cfg)
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    now = time.monotonic()
    pipeline._histories = [
        deque([(now, frame)], maxlen=8),
        deque([(now, frame)], maxlen=8),
    ]
    pipeline._source_ok = [False, False]
    pipeline.encoder_choice = EncoderChoice("libx264", False, "test")
    pipeline.state = "running"
    process = FakeProcess()
    pipeline._proc = process
    pipeline._hls_monitor = FailingMonitor()

    pipeline.run_forever()

    assert pipeline.state == "error"
    assert pipeline.reasons == ["simulated output failure"]
    assert process.terminated is True
    assert process.killed is False


class ControlledSource:
    def __init__(
        self, generation: int, index: int, entered, release, release_new
    ):
        self.generation = generation
        self.index = index
        self.entered = entered
        self.release = release
        self.release_new = release_new
        self.value = 30 if generation == 0 else 130 + index
        self.blocks = generation == 0 and index == 0

    def open(self):
        pass

    def read(self):
        if self.blocks:
            self.entered.set()
            self.release.wait()
            frame = np.full((8, 8, 3), self.value, dtype=np.uint8)
            return time.monotonic(), frame
        if self.generation == 1:
            self.release_new.wait()
            frame = np.full((8, 8, 3), self.value, dtype=np.uint8)
            return time.monotonic(), frame
        time.sleep(0.001)
        return None

    def close(self):
        pass


def test_restart_does_not_mix_frames_from_blocked_previous_source(monkeypatch):
    cfg = Config.default_virtual()
    for camera in cfg.cameras:
        camera.width = 8
        camera.height = 8
    cfg.output.width = 16
    cfg.output.height = 8

    created = []
    entered_old_read = threading.Event()
    release_old_read = threading.Event()
    release_new_reads = threading.Event()

    def fake_make_source(cam_cfg, *, virtual_parallax=24):
        generation = len(created) // 2
        index = len(created) % 2
        source = ControlledSource(
            generation, index, entered_old_read, release_old_read,
            release_new_reads
        )
        created.append(source)
        return source

    def fake_start_ffmpeg(self):
        self._proc = FakeProcess()

    monkeypatch.setattr(pipeline_mod, "make_source", fake_make_source)
    monkeypatch.setattr(
        pipeline_mod, "select_encoder",
        lambda preference, preset: EncoderChoice("libx264", False, "test"),
    )
    monkeypatch.setattr(Pipeline, "_start_ffmpeg", fake_start_ffmpeg)

    pipeline = Pipeline(cfg)
    loop = None
    try:
        ok, message = pipeline.start()
        assert ok, message
        loop = threading.Thread(target=pipeline.run_forever, daemon=True)
        loop.start()
        assert entered_old_read.wait(timeout=1)
        deadline = time.monotonic() + 1
        while not pipeline._threads and time.monotonic() < deadline:
            time.sleep(0.001)
        assert pipeline._threads
        pipeline.stop()
        loop.join(timeout=1)

        cfg.cameras[0].label = "Switched L"
        cfg.cameras[1].label = "Switched R"
        ok, message = pipeline.start()
        assert ok, message
        loop = threading.Thread(target=pipeline.run_forever, daemon=True)
        loop.start()

        release_old_read.set()
        deadline = time.monotonic() + 0.2
        while time.monotonic() < deadline:
            values = [
                int(frame[0, 0, 0])
                for history in pipeline._histories
                for _, frame in history
            ]
            if 30 in values:
                break
            time.sleep(0.005)
        assert 30 not in values

        release_new_reads.set()
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            values = [
                int(frame[0, 0, 0])
                for history in pipeline._histories
                for _, frame in history
            ]
            if 130 in values and 131 in values:
                break
            time.sleep(0.005)
        else:
            raise AssertionError("switched sources did not produce frames")
    finally:
        release_old_read.set()
        release_new_reads.set()
        pipeline.stop()
        if loop is not None:
            loop.join(timeout=1)


def test_restart_does_not_write_pre_stop_frame_to_new_encoder(monkeypatch):
    cfg = Config.default_virtual()
    for camera in cfg.cameras:
        camera.width = 8
        camera.height = 8
        camera.fps = 100
    cfg.output.width = 16
    cfg.output.height = 8
    cfg.output.fps = 100

    class RecordingStdin:
        def __init__(self):
            self.writes = []

        def write(self, data: bytes) -> int:
            self.writes.append(bytes(data))
            return len(data)

        def close(self) -> None:
            pass

    class RecordingProcess(FakeProcess):
        def __init__(self):
            self.stdin = RecordingStdin()

    class ImmediateSource:
        def __init__(self, generation: int, index: int):
            value = (30 + index) if generation == 0 else (130 + index)
            self.frame = np.full((8, 8, 3), value, dtype=np.uint8)
            self.closed = False

        def open(self):
            pass

        def read(self):
            if self.closed:
                return None
            return time.monotonic(), self.frame

        def close(self):
            self.closed = True

    created = []
    processes = []

    def fake_make_source(cam_cfg, *, virtual_parallax=24):
        source = ImmediateSource(len(created) // 2, len(created) % 2)
        created.append(source)
        return source

    def fake_start_ffmpeg(self):
        process = RecordingProcess()
        processes.append(process)
        self._proc = process

    compose_entered = threading.Event()
    allow_compose = threading.Event()
    real_composer = pipeline_mod.StereoComposer

    class BlockingComposer:
        def __init__(self, *args, **kwargs):
            self.real = real_composer(*args, **kwargs)
            self.blocked = False

        def compose_with_fallback(self, *args, **kwargs):
            if not self.blocked:
                self.blocked = True
                compose_entered.set()
                allow_compose.wait(timeout=2)
            return self.real.compose_with_fallback(*args, **kwargs)

    monkeypatch.setattr(pipeline_mod, "make_source", fake_make_source)
    monkeypatch.setattr(
        pipeline_mod, "select_encoder",
        lambda preference, preset: EncoderChoice("libx264", False, "test"),
    )
    monkeypatch.setattr(Pipeline, "_start_ffmpeg", fake_start_ffmpeg)
    monkeypatch.setattr(pipeline_mod, "StereoComposer", BlockingComposer)

    pipeline = Pipeline(cfg)
    loop = None
    try:
        ok, message = pipeline.start()
        assert ok, message
        loop = threading.Thread(target=pipeline.run_forever, daemon=True)
        loop.start()
        assert compose_entered.wait(timeout=1)

        pipeline.stop()
        ok, message = pipeline.start()
        assert ok, message

        allow_compose.set()
        loop.join(timeout=1)
        assert not loop.is_alive()
        assert len(processes) == 2
        assert processes[1].stdin.writes == []
    finally:
        allow_compose.set()
        pipeline.stop()
        if loop is not None:
            loop.join(timeout=1)


class SwitchableSource:
    def __init__(self, value: int):
        self.value = value
        self.live = True

    def open(self):
        pass

    def read(self):
        time.sleep(0.001)
        if not self.live:
            return None
        frame = np.full((8, 8, 3), self.value, dtype=np.uint8)
        return time.monotonic(), frame

    def close(self):
        pass


def test_reader_thread_start_failure_is_reported_and_cleans_up(monkeypatch):
    cfg = Config.default_virtual()
    for camera in cfg.cameras:
        camera.width = 8
        camera.height = 8
    cfg.output.width = 16
    cfg.output.height = 8

    sources = [SwitchableSource(10), SwitchableSource(20)]
    created = []

    def fake_make_source(cam_cfg, *, virtual_parallax=24):
        source = sources[len(created)]
        created.append(source)
        return source

    process = FakeProcess()

    def fake_start_ffmpeg(self):
        self._proc = process

    monkeypatch.setattr(pipeline_mod, "make_source", fake_make_source)
    monkeypatch.setattr(
        pipeline_mod, "select_encoder",
        lambda preference, preset: EncoderChoice("libx264", False, "test"),
    )
    monkeypatch.setattr(Pipeline, "_start_ffmpeg", fake_start_ffmpeg)

    real_thread = threading.Thread
    starts = 0

    class PartiallyFailingThread(real_thread):
        def start(self):
            nonlocal starts
            starts += 1
            if starts == 2:
                raise RuntimeError("can't start new thread")
            super().start()

    monkeypatch.setattr(
        pipeline_mod.threading, "Thread", PartiallyFailingThread
    )

    pipeline = Pipeline(cfg)
    ok, message = pipeline.start()
    assert ok, message

    pipeline.run_forever()

    assert pipeline.state == "error"
    assert any(
        "input 1" in reason
        and "reader thread" in reason
        and "can't start new thread" in reason
        for reason in pipeline.reasons
    )
    assert process.terminated is True
    assert pipeline._proc is None
    assert not any(thread.is_alive() for thread in pipeline._threads)


def test_reconnected_input_returns_fresh_frames_and_clears_degraded_state(monkeypatch):
    cfg = Config.default_virtual()
    for camera in cfg.cameras:
        camera.width = 8
        camera.height = 8
    cfg.output.width = 16
    cfg.output.height = 8
    cfg.output.fps = 50
    cfg.sync.tolerance_ms = 40
    cfg.sync.max_hold_frames = 2

    sources = [SwitchableSource(10), SwitchableSource(20)]
    created = []

    def fake_make_source(cam_cfg, *, virtual_parallax=24):
        source = sources[len(created)]
        created.append(source)
        return source

    def fake_start_ffmpeg(self):
        self._proc = FakeProcess()

    monkeypatch.setattr(pipeline_mod, "make_source", fake_make_source)
    monkeypatch.setattr(
        pipeline_mod, "select_encoder",
        lambda preference, preset: EncoderChoice("libx264", False, "test"),
    )
    monkeypatch.setattr(Pipeline, "_start_ffmpeg", fake_start_ffmpeg)

    pipeline = Pipeline(cfg)
    loop = None
    try:
        ok, message = pipeline.start()
        assert ok, message
        loop = threading.Thread(target=pipeline.run_forever, daemon=True)
        loop.start()

        def right_value():
            frame = pipeline._latest_preview
            return None if frame is None else int(frame[0, 12, 0])

        deadline = time.monotonic() + 1
        while (
            (right_value() != 20 or pipeline.state != "running")
            and time.monotonic() < deadline
        ):
            time.sleep(0.005)
        assert right_value() == 20
        assert pipeline.state == "running"

        sources[1].live = False
        deadline = time.monotonic() + 1
        while (
            not any("marked stopped" in r for r in pipeline.reasons)
            and time.monotonic() < deadline
        ):
            time.sleep(0.005)
        assert pipeline.state == "degraded"
        assert any("marked stopped" in r for r in pipeline.reasons)
        assert right_value() == 20

        sources[1].value = 99
        sources[1].live = True
        deadline = time.monotonic() + 1
        while right_value() != 99 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert right_value() == 99

        deadline = time.monotonic() + 1
        while pipeline.state != "running" and time.monotonic() < deadline:
            time.sleep(0.005)
        assert pipeline.state == "running"
        assert not any("marked stopped" in r for r in pipeline.reasons)
    finally:
        pipeline.stop()
        if loop is not None:
            loop.join(timeout=1)


def test_total_input_stop_is_reported_degraded_instead_of_running(monkeypatch):
    cfg = Config.default_virtual()
    for camera in cfg.cameras:
        camera.width = 8
        camera.height = 8
    cfg.output.width = 16
    cfg.output.height = 8
    cfg.output.fps = 50
    cfg.sync.tolerance_ms = 40
    cfg.sync.max_hold_frames = 2

    sources = [SwitchableSource(10), SwitchableSource(20)]
    created = []

    def fake_make_source(cam_cfg, *, virtual_parallax=24):
        source = sources[len(created)]
        created.append(source)
        return source

    def fake_start_ffmpeg(self):
        self._proc = FakeProcess()

    monkeypatch.setattr(pipeline_mod, "make_source", fake_make_source)
    monkeypatch.setattr(
        pipeline_mod, "select_encoder",
        lambda preference, preset: EncoderChoice("libx264", False, "test"),
    )
    monkeypatch.setattr(Pipeline, "_start_ffmpeg", fake_start_ffmpeg)

    pipeline = Pipeline(cfg)
    loop = None
    try:
        ok, message = pipeline.start()
        assert ok, message
        loop = threading.Thread(target=pipeline.run_forever, daemon=True)
        loop.start()

        deadline = time.monotonic() + 1
        while (
            (right_eye_value(pipeline) != 20 or pipeline.state != "running")
            and time.monotonic() < deadline
        ):
            time.sleep(0.005)
        assert right_eye_value(pipeline) == 20
        assert pipeline.state == "running"

        for source in sources:
            source.live = False
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            stopped_inputs = {
                int(reason.split()[1].rstrip(":"))
                for reason in pipeline.reasons
                if reason.startswith("input ") and "marked stopped" in reason
            }
            if pipeline.state == "degraded" and stopped_inputs == {0, 1}:
                break
            time.sleep(0.005)
        else:
            raise AssertionError(
                f"total input stop was not reported: state={pipeline.state}, "
                f"reasons={pipeline.reasons}"
            )
    finally:
        pipeline.stop()
        if loop is not None:
            loop.join(timeout=1)


class SilentSource:
    def open(self):
        pass

    def read(self):
        time.sleep(0.001)
        return None

    def close(self):
        pass


def test_pair_that_never_produces_frames_is_not_reported_running(monkeypatch):
    cfg = Config.default_virtual()
    for camera in cfg.cameras:
        camera.width = 8
        camera.height = 8
    cfg.output.width = 16
    cfg.output.height = 8
    cfg.output.fps = 50
    cfg.sync.tolerance_ms = 40
    cfg.sync.max_hold_frames = 2

    def fake_make_source(cam_cfg, *, virtual_parallax=24):
        return SilentSource()

    def fake_start_ffmpeg(self):
        self._proc = FakeProcess()

    monkeypatch.setattr(pipeline_mod, "make_source", fake_make_source)
    monkeypatch.setattr(
        pipeline_mod, "select_encoder",
        lambda preference, preset: EncoderChoice("libx264", False, "test"),
    )
    monkeypatch.setattr(Pipeline, "_start_ffmpeg", fake_start_ffmpeg)

    pipeline = Pipeline(cfg)
    loop = None
    try:
        ok, message = pipeline.start()
        assert ok, message
        loop = threading.Thread(target=pipeline.run_forever, daemon=True)
        loop.start()

        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            if pipeline.state == "degraded" and any(
                "no frames arriving" in reason for reason in pipeline.reasons
            ):
                break
            time.sleep(0.005)
        else:
            raise AssertionError(
                f"silent inputs were not reported: state={pipeline.state}, "
                f"reasons={pipeline.reasons}"
            )
        assert pipeline.stats["frames_composed"] == 0
        time.sleep(0.1)
        assert any(
            "no frames arriving" in reason for reason in pipeline.reasons
        )
    finally:
        pipeline.stop()
        if loop is not None:
            loop.join(timeout=1)


def test_recovered_pair_camera_is_followed_after_all_inputs_stop(monkeypatch):
    cfg = Config()
    cfg.cameras = [
        CameraConfig(type="virtual", label="L", width=8, height=8),
        CameraConfig(type="virtual", label="C", width=8, height=8),
        CameraConfig(type="virtual", label="R", width=8, height=8),
    ]
    cfg.output.width = 16
    cfg.output.height = 8
    cfg.output.fps = 50
    cfg.sync.tolerance_ms = 40
    cfg.sync.max_hold_frames = 2

    sources = [SwitchableSource(10), SwitchableSource(20), SwitchableSource(30)]
    created = []

    def fake_make_source(cam_cfg, *, virtual_parallax=24):
        source = sources[len(created)]
        created.append(source)
        return source

    def fake_start_ffmpeg(self):
        self._proc = FakeProcess()

    monkeypatch.setattr(pipeline_mod, "make_source", fake_make_source)
    monkeypatch.setattr(
        pipeline_mod, "select_encoder",
        lambda preference, preset: EncoderChoice("libx264", False, "test"),
    )
    monkeypatch.setattr(Pipeline, "_start_ffmpeg", fake_start_ffmpeg)

    pipeline = Pipeline(cfg)
    loop = None
    try:
        ok, message = pipeline.start()
        assert ok, message
        loop = threading.Thread(target=pipeline.run_forever, daemon=True)
        loop.start()

        def right_value():
            frame = pipeline._latest_preview
            return None if frame is None else int(frame[0, 12, 0])

        deadline = time.monotonic() + 1
        while right_value() != 30 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert right_value() == 30

        for source in sources:
            source.live = False
        time.sleep(0.25)

        sources[2].value = 99
        sources[2].live = True
        deadline = time.monotonic() + 1
        while right_value() != 99 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert right_value() == 99
    finally:
        pipeline.stop()
        if loop is not None:
            loop.join(timeout=1)


class ConfiguredSource:
    VALUES = {"A": 10, "B": 20, "C": 30}

    def __init__(self, cfg):
        self.label = cfg.label
        self.value = self.VALUES[cfg.label]
        self.closed = False
        self.live = True

    def open(self):
        pass

    def read(self):
        time.sleep(0.001)
        if not self.live:
            return None
        frame = np.full((8, 8, 3), self.value, dtype=np.uint8)
        return time.monotonic(), frame

    def close(self):
        self.closed = True


def configured_pipeline(monkeypatch, labels: list[str]):
    cfg = Config()
    cfg.cameras = [
        CameraConfig(type="virtual", label=label, width=8, height=8)
        for label in labels
    ]
    cfg.output.width = 16
    cfg.output.height = 8
    cfg.output.fps = 50
    cfg.sync.tolerance_ms = 40
    cfg.sync.max_hold_frames = 2
    created = []

    def fake_make_source(cam_cfg, *, virtual_parallax=24):
        source = ConfiguredSource(cam_cfg)
        created.append(source)
        return source

    def fake_start_ffmpeg(self):
        self._proc = FakeProcess()

    monkeypatch.setattr(pipeline_mod, "make_source", fake_make_source)
    monkeypatch.setattr(
        pipeline_mod, "select_encoder",
        lambda preference, preset: EncoderChoice("libx264", False, "test"),
    )
    monkeypatch.setattr(Pipeline, "_start_ffmpeg", fake_start_ffmpeg)
    return cfg, created


def right_eye_value(pipeline):
    frame = pipeline._latest_preview
    return None if frame is None else int(frame[0, 12, 0])


def wait_for_right_eye(pipeline, value: int, timeout: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if right_eye_value(pipeline) == value:
            return True
        time.sleep(0.005)
    return False


def test_stopped_pair_camera_falls_back_to_center_until_recovery(monkeypatch):
    cfg, created = configured_pipeline(monkeypatch, ["A", "B", "C"])
    pipeline = Pipeline(cfg)
    loop = None
    try:
        ok, message = pipeline.start()
        assert ok, message
        loop = threading.Thread(target=pipeline.run_forever, daemon=True)
        loop.start()
        assert wait_for_right_eye(pipeline, 30)

        created[2].live = False
        deadline = time.monotonic() + 1
        while (
            not any("input 2" in r and "marked stopped" in r
                    for r in pipeline.reasons)
            and time.monotonic() < deadline
        ):
            time.sleep(0.005)
        assert any("input 2" in r and "marked stopped" in r
                   for r in pipeline.reasons)
        assert wait_for_right_eye(pipeline, 20)
        assert any("center camera 1 substituted" in r
                   for r in pipeline.reasons)

        created[2].value = 99
        created[2].live = True
        assert wait_for_right_eye(pipeline, 99)
        deadline = time.monotonic() + 1
        while pipeline.state != "running" and time.monotonic() < deadline:
            time.sleep(0.005)
        assert pipeline.state == "running"
        assert not any("input 2" in reason for reason in pipeline.reasons)
        assert not any("substituted" in reason for reason in pipeline.reasons)
    finally:
        pipeline.stop()
        if loop is not None:
            loop.join(timeout=1)


def test_running_pipeline_follows_added_camera_in_outermost_pair(monkeypatch):
    cfg, created = configured_pipeline(monkeypatch, ["A", "B"])
    pipeline = Pipeline(cfg)
    loop = None
    try:
        ok, message = pipeline.start()
        assert ok, message
        loop = threading.Thread(target=pipeline.run_forever, daemon=True)
        loop.start()
        assert wait_for_right_eye(pipeline, 20)

        cfg.cameras.append(
            CameraConfig(type="virtual", label="C", width=8, height=8)
        )

        assert wait_for_right_eye(pipeline, 30)
        assert pipeline.status()["pair"] == [0, 2]
        assert pipeline.status()["reference"] == 1
        assert any(
            source.label == "C" and not source.closed for source in created
        )
    finally:
        pipeline.stop()
        if loop is not None:
            loop.join(timeout=1)


def test_running_pipeline_follows_removed_camera_in_outermost_pair(monkeypatch):
    cfg, created = configured_pipeline(monkeypatch, ["A", "B", "C"])
    pipeline = Pipeline(cfg)
    loop = None
    try:
        ok, message = pipeline.start()
        assert ok, message
        loop = threading.Thread(target=pipeline.run_forever, daemon=True)
        loop.start()
        assert wait_for_right_eye(pipeline, 30)

        created[2].live = False
        deadline = time.monotonic() + 1
        while (
            not any("input 2" in r and "marked stopped" in r
                    for r in pipeline.reasons)
            and time.monotonic() < deadline
        ):
            time.sleep(0.005)
        assert any("input 2" in r and "marked stopped" in r
                   for r in pipeline.reasons)

        cfg.cameras.pop()

        assert wait_for_right_eye(pipeline, 20)
        deadline = time.monotonic() + 1
        while pipeline.state != "running" and time.monotonic() < deadline:
            time.sleep(0.005)
        assert pipeline.state == "running"
        assert not any("input 2" in reason for reason in pipeline.reasons)
        assert pipeline.status()["pair"] == [0, 1]
        assert all(source.closed for source in created if source.label == "C")
    finally:
        pipeline.stop()
        if loop is not None:
            loop.join(timeout=1)


def sync_probe_frame(value: int) -> np.ndarray:
    return np.full((4, 4, 3), value, dtype=np.uint8)


def test_reference_timestamp_does_not_follow_stopped_center_camera():
    tick = 0.1
    histories = [
        [(0.0, sync_probe_frame(10)), (tick, sync_probe_frame(20))],
        [(0.0, sync_probe_frame(11))],
        [(0.0, sync_probe_frame(12)), (tick, sync_probe_frame(30))],
    ]

    reference = Pipeline._reference_ts(
        histories, ref=1, pair=(0, 2), tolerance_ms=50, now=3.0
    )

    assert reference == tick
    result = FrameSynchronizer(
        3, tolerance_ms=50, max_hold_frames=0
    ).synchronize(histories, reference)
    assert result.frames[0][0, 0, 0] == 20
    assert result.frames[2][0, 0, 0] == 30
    assert result.dead[1] is True
    assert any(
        "input 1" in reason and "marked stopped" in reason
        for reason in result.reasons
    )


def test_reference_timestamp_does_not_follow_skewed_center_camera():
    t = 2.0
    histories = [
        [(t, sync_probe_frame(20))],
        [(t + 0.5, sync_probe_frame(21))],
        [(t - 0.01, sync_probe_frame(30))],
    ]

    reference = Pipeline._reference_ts(
        histories, ref=1, pair=(0, 2), tolerance_ms=50, now=3.0
    )

    assert reference == t
    result = FrameSynchronizer(
        3, tolerance_ms=50, max_hold_frames=0
    ).synchronize(histories, reference)
    assert result.frames[0][0, 0, 0] == 20
    assert result.frames[2][0, 0, 0] == 30
    assert result.dead[1] is True
    assert any(
        "input 1" in reason and "marked stopped" in reason
        for reason in result.reasons
    )


def test_reference_timestamp_rejects_skewed_stereo_pair_camera():
    t = 2.0
    histories = [
        [(t + 0.5, sync_probe_frame(20))],
        [(t, sync_probe_frame(21))],
        [(t - 0.01, sync_probe_frame(30))],
    ]

    reference = Pipeline._reference_ts(
        histories, ref=1, pair=(0, 2), tolerance_ms=50, now=3.0
    )

    assert reference == t
    result = FrameSynchronizer(
        3, tolerance_ms=50, max_hold_frames=0
    ).synchronize(histories, reference)
    assert result.frames[1][0, 0, 0] == 21
    assert result.frames[2][0, 0, 0] == 30
    assert result.dead[0] is True
    assert any(
        "input 0" in reason and "marked stopped" in reason
        for reason in result.reasons
    )


def test_reference_timestamp_ignores_stale_inputs_after_partial_recovery():
    now = 2.0
    histories = [
        [(1.0, sync_probe_frame(20))],
        [(1.0, sync_probe_frame(21))],
        [(now, sync_probe_frame(99))],
    ]

    reference = Pipeline._reference_ts(
        histories, ref=1, pair=(0, 2), tolerance_ms=50, now=now,
        stale_after_ms=[100.0, 100.0, 100.0],
    )

    assert reference == now


def test_reference_timestamp_advances_when_every_input_is_stale():
    now = 2.0
    histories = [
        [(1.0, sync_probe_frame(20))],
        [(1.0, sync_probe_frame(21))],
        [(1.0, sync_probe_frame(30))],
    ]

    reference = Pipeline._reference_ts(
        histories, ref=1, pair=(0, 2), tolerance_ms=50, now=now,
        stale_after_ms=[100.0, 100.0, 100.0],
    )

    assert reference == now


def test_reference_timestamp_accepts_slow_camera_inside_staleness_budget():
    frame_ts = 2.0
    now = frame_ts + 0.5
    histories = [
        [(frame_ts, sync_probe_frame(20))],
        [(frame_ts, sync_probe_frame(21))],
        [(frame_ts, sync_probe_frame(30))],
    ]

    reference = Pipeline._reference_ts(
        histories, ref=1, pair=(0, 2), tolerance_ms=50, now=now,
        stale_after_ms=[1000.0, 1000.0, 1000.0],
    )

    assert reference == frame_ts


def test_reference_timestamp_prefers_center_camera_within_tolerance():
    t = 2.0
    center_ts = t + 0.02
    histories = [
        [(t, sync_probe_frame(20))],
        [(center_ts, sync_probe_frame(21))],
        [(t - 0.01, sync_probe_frame(30))],
    ]

    reference = Pipeline._reference_ts(
        histories, ref=1, pair=(0, 2), tolerance_ms=50, now=3.0
    )

    assert reference == center_ts


def test_run_loop_feeds_previous_reference_back_as_monotonic_floor(monkeypatch):
    cfg = Config.default_virtual()
    for camera in cfg.cameras:
        camera.width = 8
        camera.height = 8
    cfg.output.width = 16
    cfg.output.height = 8
    cfg.sync.max_hold_frames = 10

    pipeline = Pipeline(cfg)
    now = time.monotonic()
    frame = np.full((8, 8, 3), 20, dtype=np.uint8)
    pipeline._histories = [
        deque([(now, frame)], maxlen=8),
        deque([(now, frame)], maxlen=8),
    ]
    pipeline._source_ok = [False, False]
    pipeline.encoder_choice = EncoderChoice("libx264", False, "test")
    pipeline.state = "running"

    class StoppingStdin:
        def __init__(self):
            self.writes = 0

        def write(self, data: bytes) -> int:
            self.writes += 1
            if self.writes == 2:
                pipeline._stop.set()
            return len(data)

        def close(self) -> None:
            pass

    process = FakeProcess()
    process.stdin = StoppingStdin()
    pipeline._proc = process

    minima = []

    def fake_reference_ts(
        histories, ref, pair, *, tolerance_ms, now, minimum_ts=None,
        stale_after_ms=None,
    ):
        minima.append((minimum_ts, now))
        return now if len(minima) == 1 else now - 1.0

    monkeypatch.setattr(
        Pipeline, "_reference_ts", staticmethod(fake_reference_ts)
    )

    pipeline.run_forever()

    assert minima[0][0] is None
    assert minima[1][0] == minima[0][1]
    assert process.stdin.writes == 2


def test_reference_timestamp_floor_prevents_frame_rewind_while_input_is_stalled():
    stalled_left = [(0.970, sync_probe_frame(10))]
    right_before_gap = [
        (1.467, sync_probe_frame(20)),
        (1.501, sync_probe_frame(21)),
    ]
    center_before = [
        (1.494, sync_probe_frame(94)),
        (1.527, sync_probe_frame(127)),
    ]
    center_after = center_before + [(1.560, sync_probe_frame(160))]

    first = Pipeline._reference_ts(
        [stalled_left, center_before, right_before_gap],
        ref=1, pair=(0, 2), tolerance_ms=50, now=1.527,
    )
    assert first == 1.527
    without_floor = Pipeline._reference_ts(
        [stalled_left, center_after, right_before_gap],
        ref=1, pair=(0, 2), tolerance_ms=50, now=1.560,
    )
    assert without_floor == 1.501
    rewound = FrameSynchronizer(
        3, tolerance_ms=50, max_hold_frames=2
    ).synchronize(
        [stalled_left, center_after, right_before_gap], without_floor
    )
    assert rewound.frames[1][0, 0, 0] == 94

    clamped = Pipeline._reference_ts(
        [stalled_left, center_after, right_before_gap],
        ref=1, pair=(0, 2), tolerance_ms=50, now=1.560,
        minimum_ts=first,
    )
    assert clamped == first

    syncer = FrameSynchronizer(3, tolerance_ms=50, max_hold_frames=2)
    before = syncer.synchronize(
        [stalled_left, center_before, right_before_gap], first
    )
    after = syncer.synchronize(
        [stalled_left, center_after, right_before_gap], clamped
    )
    assert before.frames[1][0, 0, 0] == 127
    assert after.frames[1][0, 0, 0] == 127


def test_reference_timestamp_rejects_future_pair_timestamp_in_two_camera_setup():
    t = 2.0
    histories = [
        [(t, sync_probe_frame(20))],
        [(t + 10.0, sync_probe_frame(21))],
    ]

    reference = Pipeline._reference_ts(
        histories, ref=1, pair=(0, 1), tolerance_ms=50, now=t
    )

    assert reference == t
    result = FrameSynchronizer(
        2, tolerance_ms=50, max_hold_frames=0
    ).synchronize(histories, reference)
    assert result.frames[0][0, 0, 0] == 20
    assert result.dead[1] is True
    assert any(
        "input 1" in reason and "marked stopped" in reason
        for reason in result.reasons
    )


class BlockingWriteStdin:
    def __init__(self, block_on: int):
        self.block_on = block_on
        self.blocked = threading.Event()
        self.release = threading.Event()
        self.calls = 0
        self.writes = []

    def write(self, data: bytes) -> int:
        self.calls += 1
        call = self.calls
        if call == self.block_on:
            self.blocked.set()
            self.release.wait(timeout=2.0)
        self.writes.append((call, time.monotonic()))
        return len(data)

    def close(self) -> None:
        pass


def test_output_pacing_does_not_burst_after_an_encoder_stall(monkeypatch):
    cfg = Config.default_virtual()
    for camera in cfg.cameras:
        camera.width = 8
        camera.height = 8
    cfg.output.width = 16
    cfg.output.height = 8
    cfg.output.fps = 50

    sources = [SwitchableSource(10), SwitchableSource(20)]
    created = []

    def fake_make_source(cam_cfg, *, virtual_parallax=24):
        source = sources[len(created)]
        created.append(source)
        return source

    process = FakeProcess()
    blocking_stdin = BlockingWriteStdin(block_on=3)
    process.stdin = blocking_stdin

    def fake_start_ffmpeg(self):
        self._proc = process

    monkeypatch.setattr(pipeline_mod, "make_source", fake_make_source)
    monkeypatch.setattr(
        pipeline_mod, "select_encoder",
        lambda preference, preset: EncoderChoice("libx264", False, "test"),
    )
    monkeypatch.setattr(Pipeline, "_start_ffmpeg", fake_start_ffmpeg)

    pipeline = Pipeline(cfg)
    loop = None
    try:
        ok, message = pipeline.start()
        assert ok, message
        loop = threading.Thread(target=pipeline.run_forever, daemon=True)
        loop.start()
        assert blocking_stdin.blocked.wait(timeout=1.0)
        time.sleep(0.12)
        blocking_stdin.release.set()

        deadline = time.monotonic() + 1.0
        while len(blocking_stdin.writes) < 6 and time.monotonic() < deadline:
            time.sleep(0.002)
        assert len(blocking_stdin.writes) >= 6
    finally:
        blocking_stdin.release.set()
        pipeline.stop()
        if loop is not None:
            loop.join(timeout=1)

    blocked_pos = next(
        i for i, (call, _) in enumerate(blocking_stdin.writes) if call == 3
    )
    post_stall = blocking_stdin.writes[blocked_pos + 1:]
    assert len(post_stall) >= 2
    first_to_second_gap = post_stall[1][1] - post_stall[0][1]
    assert first_to_second_gap >= 0.5 / cfg.output.fps


class BackwardTimestampSource:
    def __init__(self, stop: threading.Event):
        self.stop = stop
        self.items = [
            (2.0, np.full((8, 8, 3), 20, dtype=np.uint8)),
            (1.0, np.full((8, 8, 3), 21, dtype=np.uint8)),
        ]

    def read(self):
        if self.items:
            return self.items.pop(0)
        self.stop.set()
        return None


def test_reader_drops_frames_whose_timestamps_move_backwards():
    stop = threading.Event()
    history = deque(maxlen=8)
    source = BackwardTimestampSource(stop)

    Pipeline(Config.default_virtual())._reader(source, history, stop)

    assert len(history) == 1
    assert history[0][0] == 2.0
    assert history[0][1][0, 0, 0] == 20


class FutureThenCorrectedTimestampSource:
    def __init__(self, stop: threading.Event):
        self.stop = stop
        self.frames = 0

    def read(self):
        if self.frames == 0:
            self.frames += 1
            return (
                time.monotonic() + 0.5,
                np.full((8, 8, 3), 20, dtype=np.uint8),
            )
        if self.frames == 1:
            self.frames += 1
            return (
                time.monotonic(),
                np.full((8, 8, 3), 21, dtype=np.uint8),
            )
        self.stop.set()
        return None


def test_reader_drops_future_timestamps_so_corrected_frames_can_reenter():
    stop = threading.Event()
    history = deque(maxlen=8)
    source = FutureThenCorrectedTimestampSource(stop)

    Pipeline(Config.default_virtual())._reader(source, history, stop)

    assert len(history) == 1
    assert history[0][1][0, 0, 0] == 21
    assert history[0][0] <= time.monotonic()


def test_input_pixel_format_switch_keeps_compose_loop_alive(monkeypatch):
    cfg = Config.default_virtual()
    for camera in cfg.cameras:
        camera.width = 8
        camera.height = 8
        camera.fps = 100
    cfg.output.width = 16
    cfg.output.height = 8
    cfg.output.fps = 50

    class FormatSwitchingSource:
        def __init__(self, value: int):
            self.value = value
            self.channels = 3
            self.closed = False

        def open(self):
            pass

        def read(self):
            time.sleep(0.001)
            if self.closed:
                return None
            shape = (8, 8, self.channels) if self.channels != 1 else (8, 8)
            frame = np.full(shape, self.value, dtype=np.uint8)
            return time.monotonic(), frame

        def close(self):
            self.closed = True

    sources = [FormatSwitchingSource(10), FormatSwitchingSource(20)]
    created = []

    def fake_make_source(cam_cfg, *, virtual_parallax=24):
        source = sources[len(created)]
        created.append(source)
        return source

    def fake_start_ffmpeg(self):
        self._proc = FakeProcess()

    monkeypatch.setattr(pipeline_mod, "make_source", fake_make_source)
    monkeypatch.setattr(
        pipeline_mod, "select_encoder",
        lambda preference, preset: EncoderChoice("libx264", False, "test"),
    )
    monkeypatch.setattr(Pipeline, "_start_ffmpeg", fake_start_ffmpeg)

    pipeline = Pipeline(cfg)
    loop = None
    try:
        ok, message = pipeline.start()
        assert ok, message
        loop = threading.Thread(target=pipeline.run_forever, daemon=True)
        loop.start()

        deadline = time.monotonic() + 1
        while pipeline.stats["frames_written"] < 3 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert pipeline.stats["frames_written"] >= 3
        written_before_switch = pipeline.stats["frames_written"]

        for source in sources:
            source.channels = 1
        deadline = time.monotonic() + 1
        while (
            pipeline.stats["frames_written"] < written_before_switch + 3
            and time.monotonic() < deadline
        ):
            time.sleep(0.005)

        assert pipeline.stats["frames_written"] >= written_before_switch + 3
        assert loop.is_alive()
        assert pipeline.state == "running"
        assert pipeline._latest_preview is not None
        assert pipeline._latest_preview.shape == (8, 16, 3)
    finally:
        pipeline.stop()
        if loop is not None:
            loop.join(timeout=1)
