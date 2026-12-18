"""FastAPI app: serves the control panel, streams frames over a WebSocket, forwards commands to the engine.

Privacy: the server only binds to loopback (enforced in config), only answers requests whose Host is
localhost (blocks DNS-rebinding), and only accepts WebSocket connections whose Origin is this viewer
(so another website open in your browser can't read the camera stream).

Frame pacing: the browser acks each frame after drawing it and the server sends the newest frame only
after an ack, so a slow tab gets fewer frames instead of growing lag.
"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

STATIC_DIR = Path(__file__).parent / "static"
STATE_INTERVAL_S = 0.25
LOCAL_HOSTS = ["127.0.0.1", "localhost", "[::1]", "::1"]


def encode_jpeg(img: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def compose_view(snap, ab: bool) -> np.ndarray:
    return np.hstack([snap.webcam, snap.anime]) if ab else snap.anime


def origin_allowed(origin: Optional[str], port: int) -> bool:
    """Only the viewer itself (http://localhost:<port> or loopback IPs) may open the WebSocket."""
    if origin is None:
        return True  # non-browser clients (no Origin header) can't be a cross-site page
    allowed = {f"http://{h}:{port}" for h in ("127.0.0.1", "localhost", "[::1]")}
    return origin in allowed


def create_app(engine, port: int, jpeg_quality: int = 80, extra_hosts=(), captures_dir: Optional[Path] = None) -> FastAPI:
    """`extra_hosts` exists only for tests (Starlette's TestClient uses Host: testserver)."""
    from anime_mirror.recorder import list_captures, safe_capture_path, video_thumbnail

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS + list(extra_hosts))
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    thumb_cache = {}

    @app.middleware("http")
    async def same_origin_only(request, call_next):
        # Other websites can't even embed our images/videos (they already can't read them).
        response = await call_next(request)
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        if request.url.path.startswith("/static/"):
            # Revalidate on every load (cheap 304s) so an updated panel never runs with a stale CSS/JS.
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.get("/api/captures")
    def captures():
        if captures_dir is None:
            return JSONResponse([])
        return JSONResponse(list_captures(captures_dir))

    @app.get("/captures/{name}")
    def capture_file(name: str, download: bool = False):
        p = safe_capture_path(captures_dir, name) if captures_dir else None
        if p is None:
            return Response(status_code=404)
        headers = {"Content-Disposition": f'attachment; filename="{p.name}"'} if download else None
        return FileResponse(p, headers=headers)

    @app.get("/captures/{name}/thumb.jpg")
    def capture_thumb(name: str):
        p = safe_capture_path(captures_dir, name) if captures_dir else None
        if p is None:
            return Response(status_code=404)
        key = (p.name, p.stat().st_mtime)
        if key not in thumb_cache:
            if p.suffix.lower() == ".png":
                img = cv2.imread(str(p))
                img = None if img is None else cv2.resize(img, (320, max(1, round(img.shape[0] * 320 / img.shape[1]))),
                                                          interpolation=cv2.INTER_AREA)
            else:
                img = video_thumbnail(p)
            if img is None:
                return Response(status_code=404)
            thumb_cache[key] = encode_jpeg(img, 80)
        return Response(thumb_cache[key], media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/favicon.ico")
    def favicon():
        # Some browsers ask for /favicon.ico regardless of the <link>; serve the same SVG.
        return FileResponse(STATIC_DIR / "favicon.svg", media_type="image/svg+xml")

    @app.get("/api/state")
    def state():
        return JSONResponse(engine.state())

    @app.get("/api/compare.jpg")
    def compare():
        img = engine.compare_image
        if img is None:
            return Response(status_code=404)
        return Response(encode_jpeg(img, 90), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        if not origin_allowed(sock.headers.get("origin"), port):
            await sock.close(code=1008)
            return
        await sock.accept()
        view = {"ab": False}
        acked = asyncio.Event()
        acked.set()

        async def sender():
            seq, last_state = 0, 0.0
            while True:
                await acked.wait()
                snap = await asyncio.to_thread(engine.wait_frame, seq, STATE_INTERVAL_S)
                now = time.monotonic()
                if now - last_state >= STATE_INTERVAL_S:
                    await sock.send_json({"type": "state", **engine.state()})
                    last_state = now
                if snap is None:
                    if not engine.alive:
                        await sock.send_json({"type": "state", **engine.state()})
                        return
                    continue
                seq = snap.seq
                jpg = await asyncio.to_thread(encode_jpeg, compose_view(snap, view["ab"]), jpeg_quality)
                acked.clear()
                await sock.send_bytes(jpg)

        async def receiver():
            while True:
                msg = await sock.receive_json()
                cmd = msg.pop("cmd", None)
                if cmd == "ack":
                    acked.set()
                elif cmd == "view":
                    view["ab"] = bool(msg.get("ab"))
                else:
                    try:
                        engine.submit(cmd, **msg)
                    except ValueError as e:
                        await sock.send_json({"type": "error", "message": str(e)})

        tasks = [asyncio.create_task(sender()), asyncio.create_task(receiver())]
        try:
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                exc = t.exception()
                if exc and not isinstance(exc, WebSocketDisconnect):
                    raise exc
        except WebSocketDisconnect:
            pass
        finally:
            for t in tasks:
                t.cancel()

    return app


class ServerThread:
    """Runs uvicorn in a background thread so the main thread is free for the optional desktop window."""

    def __init__(self, app: FastAPI, host: str, port: int):
        import uvicorn

        self.url = f"http://{'[::1]' if host == '::1' else '127.0.0.1'}:{port}"
        config = uvicorn.Config(app, host=host, port=port, log_level="warning", lifespan="off")
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, name="web", daemon=True)

    def start(self, timeout: float = 10.0) -> bool:
        """Start serving; False if it didn't come up (e.g. the port is already in use)."""
        self.thread.start()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.server.started:
                return True
            if not self.thread.is_alive():
                return False
            time.sleep(0.05)
        return False

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=5)
