import socket
import subprocess
import threading
import time

import numpy as np

from fukugan.config import Config
from fukugan.encoder import (
    EncoderChoice,
    build_command,
    encoder_args,
    probe_nvenc,
    select_encoder,
)

X264 = EncoderChoice("libx264", False, "test")
NVENC = EncoderChoice("h264_nvenc", True, "test")


def test_probe_with_missing_ffmpeg_reports_reason():
    ok, detail = probe_nvenc(ffmpeg="/nonexistent/ffmpeg")
    assert ok is False
    assert "not found" in detail


def test_select_x264_skips_probe():
    choice = select_encoder("x264", ffmpeg="/nonexistent/ffmpeg")
    assert choice.codec == "libx264"
    assert choice.hardware is False


def test_select_nvenc_falls_back_with_reason_when_probe_fails():
    choice = select_encoder("nvenc", ffmpeg="/nonexistent/ffmpeg")
    assert choice.codec == "libx264"
    assert "fell back" in choice.reason


def test_hls_only_command_shape():
    cfg = Config.default_virtual()
    cmd = build_command(cfg, X264)
    assert cmd[0] == "ffmpeg"
    assert "rawvideo" in cmd and "bgr24" in cmd
    assert "2560x720" in cmd
    assert "libx264" in cmd
    assert cmd[-2] == "hls"
    assert cmd[-1].endswith("index.m3u8")
    assert "tee" not in cmd


def test_push_command_uses_tee_with_all_targets():
    cfg = Config.default_virtual()
    cfg.stream.rtsp_url = "rtsp://localhost:8554/fukugan"
    cfg.stream.srt_url = "srt://localhost:8890?streamid=publish:fukugan"
    cmd = build_command(cfg, X264)
    assert "tee" in cmd
    tee = cmd[-1]
    assert "index.m3u8" in tee
    assert "rtsp://localhost:8554/fukugan" in tee
    assert "srt://localhost:8890" in tee
    # Push targets must not be able to kill the local HLS output.
    assert tee.count("onfail=ignore") == 2
    assert tee.count("use_fifo=1") == 2
    assert tee.count("fifo_options=drop_pkts_on_overflow=1") == 2


def test_nvenc_args_use_hardware_preset_mapping():
    cfg = Config.default_virtual()
    args = encoder_args(NVENC, cfg)
    assert "h264_nvenc" in args
    assert "yuv420p" in args
    xargs = encoder_args(X264, cfg)
    assert "zerolatency" in xargs


def test_keyframe_interval_matches_segment_length():
    cfg = Config.default_virtual()
    cfg.stream.hls_segment_seconds = 4
    cmd = build_command(cfg, X264)
    gop = cmd[cmd.index("-g") + 1]
    assert gop == str(cfg.output.fps * 4)


def test_stalled_rtsp_push_does_not_stop_hls_or_input_writes(tmp_path):
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(0.1)
    port = listener.getsockname()[1]
    accepted = []
    server_stop = threading.Event()

    def accept_blackhole_connections():
        while not server_stop.is_set():
            try:
                conn, _ = listener.accept()
                accepted.append(conn)
            except socket.timeout:
                continue
            except OSError:
                return

    accept_thread = threading.Thread(
        target=accept_blackhole_connections, daemon=True
    )
    accept_thread.start()

    cfg = Config.default_virtual()
    cfg.output.width = 64
    cfg.output.height = 32
    cfg.output.fps = 15
    cfg.output.bitrate_kbps = 200
    cfg.stream.hls_dir = str(tmp_path)
    cfg.stream.hls_segment_seconds = 1
    cfg.stream.rtsp_url = f"rtsp://127.0.0.1:{port}/fukugan"
    proc = subprocess.Popen(
        build_command(cfg, X264),
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    frame = np.zeros((cfg.output.height, cfg.output.width, 3), dtype=np.uint8).tobytes()
    input_stop = threading.Event()
    writes = 0

    def feed_encoder():
        nonlocal writes
        while not input_stop.is_set():
            try:
                assert proc.stdin is not None
                proc.stdin.write(frame)
                proc.stdin.flush()
                writes += 1
            except (BrokenPipeError, OSError):
                return
            time.sleep(1.0 / cfg.output.fps)

    feed_thread = threading.Thread(target=feed_encoder, daemon=True)
    feed_thread.start()
    playlist_path = tmp_path / "index.m3u8"
    playlist_ready = False
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if playlist_path.exists() and ".ts" in playlist_path.read_text(
                encoding="utf-8", errors="ignore"
            ):
                playlist_ready = True
                break
            time.sleep(0.1)
        assert playlist_ready, (
            f"HLS did not continue while RTSP was stalled; writes={writes}, "
            f"ffmpeg_rc={proc.poll()}"
        )
        time.sleep(0.4)
        assert writes >= 15, f"input writes were backpressured: {writes}"
    finally:
        input_stop.set()
        server_stop.set()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)
        for conn in accepted:
            try:
                conn.close()
            except OSError:
                pass
        listener.close()
        accept_thread.join(timeout=1)
        feed_thread.join(timeout=1)


def test_hls_output_duration_reflects_wallclock_input_gap(tmp_path):
    cfg = Config.default_virtual()
    cfg.output.width = 128
    cfg.output.height = 64
    cfg.output.fps = 10
    cfg.output.bitrate_kbps = 200
    cfg.stream.hls_dir = str(tmp_path)
    cfg.stream.hls_segment_seconds = 1
    cfg.stream.hls_window = 10
    proc = subprocess.Popen(
        build_command(cfg, X264),
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    frame = np.zeros(
        (cfg.output.height, cfg.output.width, 3), dtype=np.uint8
    ).tobytes()
    fps = cfg.output.fps
    schedule = [i / fps for i in range(fps)]
    schedule += [1.8 + i / fps for i in range(fps)]
    write_times = []
    try:
        time.sleep(0.3)
        start = time.monotonic()
        for target in schedule:
            delay = start + target - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            assert proc.stdin is not None
            proc.stdin.write(frame)
            proc.stdin.flush()
            write_times.append(time.monotonic())
        proc.stdin.close()
        assert proc.stderr is not None
        stderr = proc.stderr.read().decode(errors="replace")
        rc = proc.wait(timeout=10)
        assert rc == 0, stderr
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2)

    playlist = (tmp_path / "index.m3u8").read_text(encoding="utf-8")
    hls_duration = sum(
        float(line.split(":", 1)[1].split(",", 1)[0])
        for line in playlist.splitlines()
        if line.startswith("#EXTINF:")
    )
    input_span = write_times[-1] - write_times[0]
    frame_count_duration = len(write_times) / fps
    assert input_span > frame_count_duration + 0.5
    assert hls_duration >= input_span - 0.3
