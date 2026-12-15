import http.client
import json
import threading

import pytest

from fukugan import server
from fukugan.config import AlignmentConfig, Config
from fukugan.server import AppServer, headset_urls


@pytest.fixture
def lan(monkeypatch):
    monkeypatch.setattr(server, "lan_address", lambda: "192.168.1.23")


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_loopback_bind_offers_no_headset_url(lan, host):
    assert headset_urls(host, 8080) == []


@pytest.mark.parametrize("host", ["0.0.0.0", ""])
def test_wildcard_bind_resolves_to_lan_address(lan, host):
    assert headset_urls(host, 8080) == [
        "http://192.168.1.23:8080/hls/index.m3u8"
    ]


def test_wildcard_bind_without_lan_offers_no_url(monkeypatch):
    monkeypatch.setattr(server, "lan_address", lambda: None)
    assert headset_urls("0.0.0.0", 8080) == []


def test_explicit_address_is_used_as_is(lan):
    assert headset_urls("10.0.0.5", 9000) == [
        "http://10.0.0.5:9000/hls/index.m3u8"
    ]


def test_lan_address_is_never_loopback():
    address = server.lan_address()
    assert address is None or not address.startswith("127.")


def test_app_server_reports_the_actually_bound_port(lan):
    cfg = Config.default_virtual()
    cfg.server.host, cfg.server.port = "0.0.0.0", 0
    app = AppServer(cfg)
    try:
        port = app.address[1]
        assert port != 0
        assert app.headset_urls() == [
            f"http://192.168.1.23:{port}/hls/index.m3u8"
        ]
    finally:
        app._httpd.server_close()


@pytest.fixture
def running_app():
    cfg = Config.default_virtual()
    cfg.server.host, cfg.server.port = "127.0.0.1", 0
    app = AppServer(cfg)
    thread = threading.Thread(
        target=app._httpd.serve_forever, daemon=True, name="test-httpd"
    )
    thread.start()
    try:
        yield app
    finally:
        app._httpd.shutdown()
        app._httpd.server_close()
        thread.join(timeout=5.0)


def request(app, method, path, headers=None, body=None):
    if body is None and method == "POST":
        body = b""
    if isinstance(body, str):
        body = body.encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", app.address[1], timeout=5)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        response = conn.getresponse()
        response_body = response.read()
        return response.status, response_body
    finally:
        conn.close()


def test_cross_origin_post_is_forbidden(running_app):
    status, body = request(
        running_app, "POST", "/api/stop",
        headers={"Origin": "http://evil.example"},
    )
    assert status == 403
    assert "error" in json.loads(body)


def test_status_response_with_non_finite_value_is_an_error(running_app):
    pipeline = running_app.pipeline
    original_status = pipeline.status
    pipeline.status = lambda: {
        **original_status(), "probe_value": float("nan")
    }
    try:
        status, body = request(running_app, "GET", "/api/status")
    finally:
        pipeline.status = original_status
    # No NaN token may leak: the response is a strict-JSON 500 error body.
    assert status == 500
    assert b"NaN" not in body
    parsed = json.loads(
        body,
        parse_constant=lambda value: (_ for _ in ()).throw(
            ValueError(f"non-JSON constant: {value}")
        ),
    )
    assert "error" in parsed


def test_null_origin_post_is_forbidden(running_app):
    status, body = request(
        running_app, "POST", "/api/stop", headers={"Origin": "null"},
    )
    assert status == 403
    assert "error" in json.loads(body)


def test_unknown_host_header_get_is_forbidden(running_app):
    status, body = request(
        running_app, "GET", "/api/status",
        headers={"Host": "evil.example"},
    )
    assert status == 403
    assert "error" in json.loads(body)


def test_plain_get_status_is_ok(running_app):
    status, body = request(running_app, "GET", "/api/status")
    assert status == 200
    assert "headset_urls" in json.loads(body)


def test_post_without_origin_is_allowed(running_app):
    status, body = request(running_app, "POST", "/api/stop")
    assert status == 200
    assert json.loads(body)["ok"] is True


def test_same_host_origin_post_is_allowed(running_app):
    port = running_app.address[1]
    status, body = request(
        running_app, "POST", "/api/stop",
        headers={"Origin": f"http://127.0.0.1:{port}"},
    )
    assert status == 200
    assert json.loads(body)["ok"] is True


@pytest.mark.parametrize("body", [b"42", b"[]", b'"left_x"'])
def test_non_object_alignment_body_is_rejected(running_app, body):
    status, response_body = request(
        running_app, "POST", "/api/alignment", body=body,
    )
    assert status == 400
    assert "JSON object" in json.loads(response_body)["error"]


def test_malformed_alignment_json_is_rejected(running_app):
    status, body = request(
        running_app, "POST", "/api/alignment", body=b'{"left_x":',
    )
    assert status == 400
    assert "valid JSON" in json.loads(body)["error"]


def test_deeply_nested_alignment_json_is_rejected(running_app):
    # ~40 KB of nesting fits inside the 64 KiB body cap but exceeds the
    # JSON parser's recursion limit; the handler must answer 400 with
    # an error body, not die and drop the connection.
    depth = 20000
    body = ('{"left_x": ' + "[" * depth + "]" * depth + "}").encode()
    assert len(body) <= 64 * 1024
    status, response_body = request(
        running_app, "POST", "/api/alignment", body=body,
    )
    assert status == 400
    assert "error" in json.loads(response_body)


def test_non_numeric_content_length_is_rejected(running_app):
    status, body = request(
        running_app, "POST", "/api/alignment",
        headers={"Content-Length": "abc"}, body=b"{}",
    )
    assert status == 400
    assert "Content-Length" in json.loads(body)["error"]


def test_oversized_content_length_is_rejected(running_app):
    status, body = request(
        running_app, "POST", "/api/alignment",
        body=b" " * (64 * 1024 + 1),
    )
    assert status == 400
    assert "too large" in json.loads(body)["error"]


def test_empty_alignment_body_is_a_noop(running_app):
    status, body = request(running_app, "POST", "/api/alignment")
    assert status == 200
    payload = json.loads(body)
    assert payload["ok"] is True
    assert payload["alignment"] == {
        "left_x": 0, "left_y": 0, "right_x": 0, "right_y": 0,
    }


def test_valid_alignment_body_is_applied(running_app):
    status, body = request(
        running_app, "POST", "/api/alignment",
        body=json.dumps({"left_x": 3, "right_y": -2}),
    )
    assert status == 200
    payload = json.loads(body)
    assert payload["ok"] is True
    assert payload["alignment"] == {
        "left_x": 3, "left_y": 0, "right_x": 0, "right_y": -2,
    }


def test_unknown_alignment_key_is_rejected(running_app):
    status, body = request(
        running_app, "POST", "/api/alignment",
        body=json.dumps({"bogus": 1}),
    )

    assert status == 400
    error = json.loads(body)["error"]
    assert "bogus" in error
    assert "unknown alignment field" in error


def test_mixed_unknown_alignment_key_rejects_entire_write(running_app):
    status, _ = request(
        running_app, "POST", "/api/alignment",
        body=json.dumps({"left_x": 1, "right_y": -2}),
    )
    assert status == 200

    status, body = request(
        running_app, "POST", "/api/alignment",
        body=json.dumps({"left_x": 9, "bogus": 1}),
    )

    assert status == 400
    error = json.loads(body)["error"]
    assert "bogus" in error
    align = running_app.pipeline.cfg.alignment
    assert (align.left_x, align.left_y, align.right_x, align.right_y) == (1, 0, 0, -2)


@pytest.mark.parametrize(
    "value_json",
    ["1.9", "true", '"5"', "1e999", "NaN", "null", "[1]", "{}"],
)
def test_non_integer_alignment_values_are_rejected_without_applying(
    running_app, value_json
):
    status, _ = request(
        running_app, "POST", "/api/alignment",
        body=json.dumps({"left_x": 3, "right_y": -2}),
    )
    assert status == 200

    status, body = request(
        running_app, "POST", "/api/alignment",
        body='{"left_x": ' + value_json + ', "left_y": 9}',
    )

    assert status == 400
    assert json.loads(body)["error"] == "left_x must be an integer"
    align = running_app.pipeline.cfg.alignment
    assert (align.left_x, align.left_y, align.right_x, align.right_y) == (3, 0, 0, -2)


def test_rejected_alignment_write_does_not_partially_apply(running_app):
    status, _ = request(
        running_app, "POST", "/api/alignment",
        body=json.dumps({"left_x": 1, "left_y": 2, "right_x": 3, "right_y": 4}),
    )
    assert status == 200

    status, body = request(
        running_app, "POST", "/api/alignment",
        body=json.dumps({"left_x": 9, "left_y": 8, "right_x": 7, "right_y": None}),
    )

    assert status == 400
    assert "right_y" in json.loads(body)["error"]
    align = running_app.pipeline.cfg.alignment
    assert (align.left_x, align.left_y, align.right_x, align.right_y) == (1, 2, 3, 4)


@pytest.mark.parametrize("value", [-(2**31), 2**31, 10**400])
def test_out_of_range_alignment_values_are_rejected_without_applying(
    running_app, value
):
    status, _ = request(
        running_app, "POST", "/api/alignment",
        body=json.dumps({"left_x": 3, "right_y": -2}),
    )
    assert status == 200

    status, body = request(
        running_app, "POST", "/api/alignment",
        body=json.dumps({"left_x": value, "left_y": 9}),
    )

    assert status == 400
    assert "left_x" in json.loads(body)["error"]
    assert "out of range" in json.loads(body)["error"]
    align = running_app.pipeline.cfg.alignment
    assert (align.left_x, align.left_y, align.right_x, align.right_y) == (3, 0, 0, -2)


@pytest.mark.parametrize("value", [-(2**31 - 1), 2**31 - 1])
def test_boundary_alignment_values_are_applied(running_app, value):
    status, body = request(
        running_app, "POST", "/api/alignment",
        body=json.dumps({"right_y": value}),
    )
    assert status == 200
    assert json.loads(body)["alignment"]["right_y"] == value


def test_stop_and_start_posts_are_serialized(running_app, monkeypatch):
    stop_loop_entered = threading.Event()
    release_stop_loop = threading.Event()
    start_entered = threading.Event()
    results = []

    monkeypatch.setattr(running_app.pipeline, "stop", lambda: None)

    def fake_start():
        start_entered.set()
        return True, "started"

    def blocking_stop_loop():
        stop_loop_entered.set()
        release_stop_loop.wait(timeout=2)

    monkeypatch.setattr(running_app.pipeline, "start", fake_start)
    monkeypatch.setattr(running_app, "start_loop", lambda: None)
    monkeypatch.setattr(running_app, "stop_loop", blocking_stop_loop)

    def post(path):
        status, _ = request(running_app, "POST", path)
        results.append((path, status))

    stop_thread = threading.Thread(target=post, args=("/api/stop",))
    start_thread = threading.Thread(target=post, args=("/api/start",))
    stop_thread.start()
    try:
        assert stop_loop_entered.wait(timeout=1)
        start_thread.start()
        start_thread.join(timeout=0.2)
        assert not start_entered.is_set()
    finally:
        release_stop_loop.set()
    stop_thread.join(timeout=2)
    start_thread.join(timeout=2)

    assert not stop_thread.is_alive()
    assert not start_thread.is_alive()
    assert start_entered.is_set()
    assert sorted(results) == [("/api/start", 200), ("/api/stop", 200)]


def test_concurrent_alignment_writes_do_not_interleave(running_app):
    first_left_x_written = threading.Event()
    release_first = threading.Event()
    second_write_finished = threading.Event()

    class BlockingAlignment(AlignmentConfig):
        def __setattr__(self, key, value):
            super().__setattr__(key, value)
            if key == "left_x" and value == 1:
                first_left_x_written.set()
                release_first.wait(timeout=2)
            if key == "right_y" and value == -4:
                second_write_finished.set()

    running_app.pipeline.cfg.alignment = BlockingAlignment()
    keys = ("left_x", "left_y", "right_x", "right_y")
    first_values = (1, 2, 3, 4)
    second_values = (-1, -2, -3, -4)
    statuses = []

    def post_values(values):
        body = json.dumps(dict(zip(keys, values)))
        status, _ = request(
            running_app, "POST", "/api/alignment", body=body,
        )
        statuses.append(status)

    first = threading.Thread(target=post_values, args=(first_values,))
    second = threading.Thread(target=post_values, args=(second_values,))
    first.start()
    try:
        assert first_left_x_written.wait(timeout=1)
        second.start()
        second_write_finished.wait(timeout=0.3)
    finally:
        release_first.set()
    first.join(timeout=2)
    second.join(timeout=2)

    assert not first.is_alive()
    assert not second.is_alive()
    assert statuses == [200, 200]
    align = running_app.pipeline.cfg.alignment
    actual = (align.left_x, align.left_y, align.right_x, align.right_y)
    assert actual in (first_values, second_values)
