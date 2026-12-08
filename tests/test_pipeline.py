import os
import time
from collections import deque

import numpy as np

from fukugan.config import Config
from fukugan.encoder import EncoderChoice
from fukugan.pipeline import HlsOutputMonitor, Pipeline


def write_playlist(path, body: str, stamp_ns: int) -> None:
    path.write_text(body, encoding="utf-8")
    os.utime(path, ns=(stamp_ns, stamp_ns))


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
