import threading

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

from anime_mirror.engine import Snapshot, validate_command  # noqa: E402
from anime_mirror.server.app import create_app, origin_allowed  # noqa: E402

PORT = 8765


class FakeEngine:
    def __init__(self):
        self.commands = []
        self.compare_image = None
        self.alive = True
        self._snap = Snapshot(1, np.full((64, 64, 3), 200, np.uint8), np.zeros((64, 64, 3), np.uint8), 0.0)
        self._event = threading.Event()

    def state(self):
        return {"preset": "anime_cel", "fps": 12.0, "busy": False, "running": True}

    def wait_frame(self, after_seq, timeout):
        return self._snap if self._snap.seq > after_seq else (self._event.wait(timeout) and None)

    def submit(self, cmd, **kw):
        validate_command(cmd, kw)
        self.commands.append((cmd, kw))


@pytest.fixture
def client_engine(tmp_path):
    eng = FakeEngine()
    client = TestClient(create_app(eng, PORT, extra_hosts=["testserver"], captures_dir=tmp_path))
    client.captures_dir = tmp_path
    return client, eng


def test_gallery_list_file_thumb_and_download(client_engine):
    from anime_mirror.recorder import save_screenshot

    client, _ = client_engine
    assert client.get("/api/captures").json() == []
    path = save_screenshot(np.full((40, 80, 3), 90, np.uint8), client.captures_dir)
    items = client.get("/api/captures").json()
    assert [i["name"] for i in items] == [path.name] and items[0]["kind"] == "image"
    r = client.get(f"/captures/{path.name}")
    assert r.status_code == 200 and r.headers["cross-origin-resource-policy"] == "same-origin"
    assert "attachment" in client.get(f"/captures/{path.name}?download=1").headers["content-disposition"]
    thumb = cv2.imdecode(np.frombuffer(client.get(f"/captures/{path.name}/thumb.jpg").content, np.uint8), 1)
    assert thumb.shape[1] == 320


def test_gallery_refuses_paths_outside_recordings(client_engine):
    client, _ = client_engine
    (client.captures_dir.parent / "secret.png").write_bytes(b"x")
    for bad in ("..%2Fsecret.png", "..%5Csecret.png", "notes.txt", "missing.png"):
        assert client.get(f"/captures/{bad}").status_code == 404, bad


def test_index_and_state(client_engine):
    client, _ = client_engine
    r = client.get("/")
    assert r.status_code == 200 and "Anime Mirror" in r.text
    js = client.get("/static/app.js")
    assert js.status_code == 200 and js.headers["cache-control"] == "no-cache"
    assert 'rel="icon"' in r.text
    for path in ("/static/favicon.svg", "/favicon.ico"):
        fav = client.get(path)
        assert fav.status_code == 200 and fav.headers["content-type"].startswith("image/svg+xml")
    assert client.get("/api/state").json()["preset"] == "anime_cel"


def test_compare_404_then_jpeg(client_engine):
    client, eng = client_engine
    assert client.get("/api/compare.jpg").status_code == 404
    eng.compare_image = np.zeros((32, 64, 3), np.uint8)
    r = client.get("/api/compare.jpg")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"


def test_foreign_host_rejected():
    client = TestClient(create_app(FakeEngine(), PORT))  # no testserver allowance
    assert client.get("/", headers={"host": "evil.example"}).status_code == 400


def test_websocket_streams_state_and_frames_and_forwards_commands(client_engine):
    client, eng = client_engine
    with client.websocket_connect("/ws") as ws:
        got_state = got_frame = False
        for _ in range(5):
            msg = ws.receive()
            if msg.get("text"):
                got_state = True
            elif msg.get("bytes"):
                img = cv2.imdecode(np.frombuffer(msg["bytes"], np.uint8), cv2.IMREAD_COLOR)
                assert img.shape == (64, 64, 3)
                got_frame = True
            if got_state and got_frame:
                break
        assert got_state and got_frame
        ws.send_json({"cmd": "set_strength", "value": 0.3})
        ws.send_json({"cmd": "bogus"})
        err = None
        for _ in range(10):
            msg = ws.receive()
            if msg.get("text") and '"error"' in msg["text"]:
                err = msg["text"]
                break
        assert err and "unknown command" in err
    assert ("set_strength", {"value": 0.3}) in eng.commands


def test_websocket_from_other_site_rejected(client_engine):
    client, _ = client_engine
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws", headers={"origin": "https://evil.example"}) as ws:
            ws.receive()


@pytest.mark.parametrize(
    "origin,ok",
    [
        (None, True),
        (f"http://127.0.0.1:{PORT}", True),
        (f"http://localhost:{PORT}", True),
        ("http://localhost:9999", False),
        ("https://evil.example", False),
        ("null", False),
    ],
)
def test_origin_allowed(origin, ok):
    assert origin_allowed(origin, PORT) is ok
