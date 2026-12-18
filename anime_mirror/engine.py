"""The engine: camera -> StreamDiffusion -> outputs, in one worker thread.

All GPU work (inference, preset loads, ControlNet, comparisons) happens on this thread. UIs (the web
viewer, the optional desktop window) never touch the pipeline directly: they read `latest()` /
`state()` and send commands with `submit()`. Commands are applied between frames.
"""

from __future__ import annotations

import gc
import queue
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from anime_mirror.config import AppConfig
from anime_mirror.metrics import Ema, LatencyStats, RollingFps, VramMonitor

MIN_SAMPLES_FOR_COST = 20

# command -> allowed keyword arguments
COMMANDS: Dict[str, Tuple[str, ...]] = {
    "select_preset": ("name",),
    "set_strength": ("value",),
    "set_blend": ("value",),
    "set_filter": ("on",),
    "set_controlnet": ("on",),
    "set_virtualcam": ("on",),
    "set_framing": ("on",),
    "set_background": ("scene",),   # scene name, or "" / None for off
    "cycle_background": (),
    "screenshot": (),
    "record": (),                    # start, or stop if recording
    "set_capture_view": ("view",),   # anime | side_by_side | call
    "open_folder": (),               # open recordings/ in Explorer
    "discard_capture": ("name",),    # move a capture to the Recycle Bin
    "compare": (),
    "stop": (),
}
_COALESCE = {"set_strength", "set_blend"}  # only the newest queued value matters


@dataclass(frozen=True)
class Snapshot:
    seq: int
    anime: np.ndarray   # BGR uint8
    webcam: np.ndarray  # the cropped webcam frame this output was made from, BGR uint8
    timestamp: float


def coalesce(cmds: List[Tuple[str, dict]]) -> List[Tuple[str, dict]]:
    """Drop all but the last of each slider command, keeping order otherwise."""
    last = {name: i for i, (name, _) in enumerate(cmds) if name in _COALESCE}
    return [c for i, c in enumerate(cmds) if c[0] not in _COALESCE or last[c[0]] == i]


def validate_command(cmd: str, kwargs: dict) -> None:
    if cmd not in COMMANDS:
        raise ValueError(f"unknown command {cmd!r}")
    extra = set(kwargs) - set(COMMANDS[cmd])
    missing = set(COMMANDS[cmd]) - set(kwargs)
    if extra or missing:
        raise ValueError(f"{cmd}: expected arguments {COMMANDS[cmd]}, got {tuple(kwargs)}")


class MirrorEngine:
    def __init__(self, cfg: AppConfig, log: Callable[[str], None] = print, camera=None, virtualcam_factory=None,
                 open_camera_on_main_thread: bool = True):
        """`open_camera_on_main_thread`: the webcam must be opened by the main thread (which then has to call
        `service_main_thread()` regularly). On Windows, opening it from a worker thread makes the OBS
        virtual camera show its placeholder to other apps (found by testing with OBS 33 on Windows 11)."""
        from anime_mirror.capture import Camera

        self.cfg = cfg
        self._camera_on_main = open_camera_on_main_thread
        self._camera_request = threading.Event()
        self._camera_done = threading.Event()
        self._camera_error: Optional[str] = None
        self.log = log
        self.cam = camera or Camera(cfg.camera)
        self.pipe = None
        self.preset_names = list(cfg.presets)

        self._cmds: "queue.Queue[Tuple[str, dict]]" = queue.Queue()
        self._cond = threading.Condition()
        self._latest: Optional[Snapshot] = None
        self._seq = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.fps, self.lat, self.vram = RollingFps(1.0), LatencyStats(120), VramMonitor()
        self.proc_ms: Dict[Tuple[str, bool], Tuple[Ema, str]] = {}
        self.blend = cfg.flicker.temporal_blend
        self.sim_filter = cfg.flicker.similarity_filter

        self.busy = True
        self.status = "Starting..."
        self.message = ""
        self.message_id = 0
        self.error: Optional[str] = None

        self.compare_image: Optional[np.ndarray] = None
        self.compare_seq = 0

        self._vcam_factory = virtualcam_factory
        self.vcam = None
        self.vcam_wanted = cfg.virtualcam.enabled
        self.vcam_error: Optional[str] = None

        self.framer = None
        self.framing_wanted = cfg.framing.enabled
        self.face_found = False
        self.box = None
        self.bg = None
        self.bg_wanted: Optional[str] = cfg.background.scene if cfg.background.enabled else None
        self.recorder = None
        self.last_saved: Optional[str] = None
        self.capture_view = cfg.recording.view
        self.captures_seq = 0  # bumps when a capture is saved: the panel pops up a preview
        self.gallery_seq = 0   # bumps when captures are saved or discarded: the panel refreshes its gallery

        self.hotkeys_info: List[dict] = []  # filled in by main once global hotkeys are registered

        self.frames = 0
        self.started_at: Optional[float] = None

    # ---------- lifecycle ----------

    def start(self) -> "MirrorEngine":
        self._thread = threading.Thread(target=self._run, name="engine", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()

    def join(self, timeout: Optional[float] = None) -> None:
        if self._thread:
            self._thread.join(timeout)

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def service_main_thread(self) -> None:
        """Call regularly from the main thread: opens the webcam there when the engine asks for it."""
        if not self._camera_request.is_set():
            return
        self._camera_request.clear()
        try:
            self.cam.start()
            self._camera_error = None
        except Exception as e:
            self._camera_error = f"{type(e).__name__}: {e}"
        self._camera_done.set()

    def _start_camera(self) -> None:
        if not self._camera_on_main:
            self.cam.start()
            return
        self._camera_done.clear()
        self._camera_request.set()
        while not self._camera_done.wait(0.1):
            if self._stop.is_set():
                raise RuntimeError("stopped while waiting for the camera")
        if self._camera_error:
            raise RuntimeError(self._camera_error)

    def submit(self, cmd: str, **kwargs) -> None:
        validate_command(cmd, kwargs)
        self._cmds.put((cmd, kwargs))

    # ---------- reading ----------

    def latest(self) -> Optional[Snapshot]:
        with self._cond:
            return self._latest

    def wait_frame(self, after_seq: int, timeout: float) -> Optional[Snapshot]:
        """Newest snapshot with seq > after_seq, or None on timeout / stop."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while not self._stop.is_set() and (self._latest is None or self._latest.seq <= after_seq):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)
            if self._latest is None or self._latest.seq <= after_seq:
                return None
            return self._latest

    def controlnet_cost(self) -> Tuple[Optional[float], str]:
        """(ms per frame, note) once both states have enough samples on the current preset."""
        if self.pipe is None:
            return None, ""
        p = self.pipe.preset_name
        on, off = self.proc_ms.get((p, True)), self.proc_ms.get((p, False))
        if not on or not off or on[0].count < MIN_SAMPLES_FOR_COST or off[0].count < MIN_SAMPLES_FOR_COST:
            return None, "toggle ControlNet to measure"
        note = f"includes {off[1]} -> {on[1]}" if on[1] != off[1] else ""
        return on[0].value - off[0].value, note

    def state(self) -> dict:
        pipe = self.pipe
        cost, cost_note = self.controlnet_cost()
        presets = [
            {"key": n, "index": i + 1, "model_id": p.model_id, "base": p.base, "steps": p.steps}
            for i, (n, p) in enumerate(self.cfg.presets.items())
        ]
        return {
            "presets": presets,
            "preset": pipe.preset_name if pipe else None,
            "base": pipe.preset.base if pipe else None,
            "strength": pipe.strength if pipe else None,
            "blend": pipe.blender.alpha if pipe else self.blend,
            "filter": pipe.similarity_filter if pipe else self.sim_filter,
            "controlnet": pipe.controlnet_enabled if pipe else False,
            "controlnet_cost_ms": round(cost, 1) if cost is not None else None,
            "controlnet_cost_note": cost_note,
            "acceleration": pipe.acceleration if pipe else None,
            "width": pipe.width if pipe else self.cfg.generation.width,
            "height": pipe.height if pipe else self.cfg.generation.height,
            "steps": pipe.steps if pipe else None,
            "fps": round(self.fps.fps, 1),
            "latency_p50_ms": round(self.lat.p50_ms),
            "latency_p95_ms": round(self.lat.p95_ms),
            "vram_used_gb": round(self.vram.used_mb / 1024, 2),
            "vram_total_gb": round(self.vram.total_mb / 1024, 2),
            "busy": self.busy,
            "status": self.status,
            "message": self.message,
            "message_id": self.message_id,
            "error": self.error,
            "compare_seq": self.compare_seq,
            "framing": {"enabled": self.framer is not None, "face_found": self.face_found},
            "hotkeys": self.hotkeys_info,
            "background": {
                "scene": self.bg.scene if self.bg is not None else None,
                "scenes": list(self.cfg.background.scenes),
                "generated": self._generated_scenes(),
            },
            "recording": {
                "active": self.recorder is not None and self.recorder.active,
                "elapsed": round(self.recorder.elapsed, 1) if self.recorder is not None and self.recorder.active else 0,
                "max_seconds": self.cfg.recording.max_seconds,
                "view": self.capture_view,
                "dir": str(self.cfg.resolve_path(self.cfg.recording.dir)),
                "last_saved": self.last_saved,
                "captures_seq": self.captures_seq,
                "gallery_seq": self.gallery_seq,
            },
            "virtualcam": {
                "wanted": self.vcam_wanted,
                "running": self.vcam is not None,
                "device": getattr(self.vcam, "device", None),
                "frames_sent": getattr(self.vcam, "frames_sent", 0),
                "error": self.vcam_error,
            },
            "running": self.alive and not self._stop.is_set(),
        }

    def summary_lines(self) -> List[str]:
        lines = []
        if self.frames and self.started_at:
            el = time.perf_counter() - self.started_at
            lines.append(
                f"Average {self.frames / el:.1f} fps over {self.frames} frames; latency p50 {self.lat.p50_ms:.0f} ms, "
                f"p95 {self.lat.p95_ms:.0f} ms; peak VRAM {self.vram.peak_mb / 1024:.1f} GB"
            )
        p = self.pipe
        if p is not None:
            lines += [
                "",
                "Session settings (copy into config.yaml to keep them):",
                f"  active_preset: {p.preset_name}",
                f"  presets.{p.preset_name}.strength: {p.strength:.2f}",
                f"  flicker.temporal_blend: {p.blender.alpha:.2f}",
                f"  flicker.similarity_filter: {str(p.similarity_filter).lower()}",
                f"  controlnet.enabled: {str(p.controlnet_enabled).lower()}",
            ]
        return lines

    # ---------- worker thread ----------

    def flash(self, text: str) -> None:
        self.log(text)
        self.message = text
        self.message_id += 1

    def _publish(self, anime: np.ndarray, webcam: np.ndarray) -> None:
        with self._cond:
            self._seq += 1
            self._latest = Snapshot(self._seq, anime, webcam, time.perf_counter())
            self._cond.notify_all()

    def _generated_scenes(self) -> List[str]:
        from anime_mirror.background import scene_paths

        return list(scene_paths(self.cfg.resolve_path(self.cfg.background.dir)))

    def _run(self) -> None:
        try:
            self._load(self.cfg.active_preset, self.cfg.controlnet.enabled)
            for wanted, enable, label in ((self.framing_wanted, lambda: self._cmd_set_framing(True), "Face framing"),
                                          (self.bg_wanted, lambda: self._cmd_set_background(self.bg_wanted), "Background")):
                if wanted:
                    try:
                        enable()
                    except Exception as e:  # optional features never stop the app
                        self.flash(f"{label} unavailable: {e}")
            if self.vcam_wanted:
                self._set_virtualcam(True)
            last_id = 0
            self.started_at = time.perf_counter()
            while not self._stop.is_set():
                self._drain_commands()
                if self._stop.is_set():
                    break
                frame = self.cam.wait_newer(last_id, timeout=0.5)
                if frame is None:
                    continue
                last_id = frame.id
                if self.framer is not None:
                    fr = self.framer.update(frame.image)
                    self.box, self.face_found = fr.box, fr.face_found
                res = self.pipe.process(frame, box=self.box, background=self._active_bg())
                now = time.perf_counter()
                self.fps.tick(now)
                self.lat.add(now - res.source_ts)  # capture -> output ready
                key = (self.pipe.preset_name, self.pipe.controlnet_enabled)
                if key not in self.proc_ms:
                    self.proc_ms[key] = (Ema(0.05), self.pipe.acceleration)
                self.proc_ms[key][0].add(res.process_ms)
                self.vram.sample()
                self.frames += 1
                self._publish(res.image, res.source_image)
                if self.vcam is not None:
                    self.vcam.send(res.image)
                    err = getattr(self.vcam, "error", None)
                    if err:
                        self.vcam_error = err
                        self._close_vcam()
                        self.flash(f"Virtual camera stopped: {err}")
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            self.status = f"Error: {self.error}"
            traceback.print_exc()
        finally:
            self.busy = False
            self._close_vcam()
            if self.recorder is not None:
                self.recorder.stop()
                self.recorder.join(5)  # let it finish writing the file
            for obj in (self.framer, self.bg):
                if obj is not None:
                    try:
                        obj.close()
                    except Exception:
                        pass
            self.cam.stop()
            self._stop.set()
            with self._cond:
                self._cond.notify_all()

    def _drain_commands(self) -> None:
        cmds = []
        while True:
            try:
                cmds.append(self._cmds.get_nowait())
            except queue.Empty:
                break
        for name, kw in coalesce(cmds):
            try:
                getattr(self, f"_cmd_{name}")(**kw)
            except Exception as e:
                traceback.print_exc()
                self.busy = False
                self.flash(f"{name} failed: {type(e).__name__}: {e}")
            if self._stop.is_set():
                return

    # ---------- operations (worker thread only) ----------

    def _load(self, preset_name: str, controlnet: bool, status: str = "") -> None:
        """(Re)build the pipeline. Frees the old one first: two SD models don't fit in 6 GB."""
        import torch

        from anime_mirror.pipeline import MirrorPipeline

        self.busy = True
        self.status = status or f"Loading preset '{preset_name}'..."
        if self.pipe is not None:
            self.pipe = None
            gc.collect()
            torch.cuda.empty_cache()
        pipe = MirrorPipeline(self.cfg, preset_name=preset_name, controlnet=controlnet, log=self.log)
        pipe.set_temporal_blend(self.blend)
        pipe.set_similarity_filter(self.sim_filter)
        if not self.cam.running:  # the camera only turns on once the model is ready
            self.status = "Starting camera..."
            self._start_camera()
            if self.cam.wait_newer(0, timeout=5.0) is None:
                raise RuntimeError("the camera opened but sent no frames within 5 s")
        pipe.warmup(self.cam.latest(), self.cfg.preview.warmup_frames)
        self.pipe = pipe
        self.lat = LatencyStats(120)
        self.busy = False
        self.status = "Running"
        self.flash(f"Preset '{preset_name}' ({pipe.acceleration}{', ControlNet' if pipe.controlnet_enabled else ''})")

    def _cmd_select_preset(self, name: str) -> None:
        if name not in self.cfg.presets:
            raise ValueError(f"unknown preset {name!r}")
        if name == self.pipe.preset_name:
            return
        target = self.cfg.presets[name]
        cn = self.pipe.controlnet_enabled and target.base == "sd15"
        if self.pipe.controlnet_enabled and not cn:
            self.flash(f"'{name}' is {target.base}: ControlNet turned off")
        if cn == self.pipe.controlnet_enabled and self.pipe.can_switch_in_place(target):
            self.pipe.switch_preset_in_place(name)
            self.flash(f"Preset '{name}'")
        else:
            self._load(name, controlnet=cn)

    def _cmd_set_strength(self, value) -> None:
        wanted = float(value)
        applied = self.pipe.set_strength(wanted)
        if abs(applied - wanted) > 0.005:
            self.flash(f"Strength {wanted:.2f} is too low for {self.pipe.steps} steps; using {applied:.2f}")

    def _cmd_set_blend(self, value) -> None:
        self.blend = self.pipe.set_temporal_blend(float(value))

    def _cmd_set_filter(self, on) -> None:
        self.sim_filter = bool(on)
        self.pipe.set_similarity_filter(self.sim_filter)

    def _cmd_set_controlnet(self, on) -> None:
        want = bool(on)
        if want == self.pipe.controlnet_enabled:
            return
        if want and self.pipe.preset.base != "sd15":
            raise ValueError(f"ControlNet lineart needs an SD 1.5 preset ('{self.pipe.preset_name}' is {self.pipe.preset.base})")
        if self.pipe.set_controlnet(want):
            self.flash(f"ControlNet {'on' if want else 'off'}")
        else:
            self._load(self.pipe.preset_name, controlnet=want,
                       status=f"{'Enabling' if want else 'Disabling'} ControlNet (reloading)...")

    def _cmd_set_virtualcam(self, on) -> None:
        self._set_virtualcam(bool(on))

    def _active_bg(self):
        return self.bg if self.bg is not None and self.bg.scene else None

    def _cmd_set_framing(self, on) -> None:
        if bool(on) and self.framer is None:
            from anime_mirror.framing import FaceFramer

            f = self.cfg.framing
            self.framer = FaceFramer(face_fraction=f.face_fraction, smoothing=f.smoothing, lost_frames=f.lost_frames)
            self.flash("Face framing on")
        elif not on and self.framer is not None:
            self.framer.close()
            self.framer, self.box, self.face_found = None, None, False
            self.flash("Face framing off")
        self.framing_wanted = bool(on)

    def _cmd_set_background(self, scene) -> None:
        if not scene:
            if self.bg is not None:
                self.bg.close()
                self.bg = None
                self.flash("Background: off")
            return
        if self.bg is None:
            from anime_mirror.background import BackgroundReplacer

            b = self.cfg.background
            self.bg = BackgroundReplacer(self.cfg.resolve_path(b.dir), self.pipe.width, self.pipe.height,
                                         feather=b.feather, mask_smoothing=b.mask_smoothing)
        try:
            self.bg.set_scene(str(scene))
        except ValueError:
            if self.bg.scene is None:
                self.bg.close()
                self.bg = None
            raise
        self.flash(f"Background: {scene}")

    def _cmd_cycle_background(self) -> None:
        scenes = self._generated_scenes()
        if not scenes:
            raise ValueError("no backgrounds generated yet: run python scripts/make_backgrounds.py")
        current = self.bg.scene if self.bg is not None else None
        order = [None] + scenes
        nxt = order[(order.index(current) + 1) % len(order)] if current in order else scenes[0]
        self._cmd_set_background(nxt)

    def _call_frame(self, anime: np.ndarray) -> np.ndarray:
        """The 16:9 picture the call receives (same as the virtual camera sends)."""
        import cv2

        from anime_mirror.virtualcam import pad_to_frame

        vc = self.cfg.virtualcam
        img = cv2.flip(anime, 1) if vc.unmirror and self.cfg.camera.mirror else anime
        return pad_to_frame(img, vc.width, vc.height)

    def capture_frame(self) -> Optional[np.ndarray]:
        """The latest frame composed for the current capture view (anime / side_by_side / call)."""
        from anime_mirror.recorder import compose_capture

        snap = self.latest()
        if snap is None:
            return None
        return compose_capture(self.capture_view, snap.anime, snap.webcam, self._call_frame)

    def _saved(self, path) -> None:
        self.last_saved = str(path)
        self.captures_seq += 1
        self.gallery_seq += 1

    def _cmd_discard_capture(self, name) -> None:
        from anime_mirror.recorder import discard, safe_capture_path

        path = safe_capture_path(self.cfg.resolve_path(self.cfg.recording.dir), str(name))
        if path is None:
            raise ValueError(f"no capture named {name!r}")
        discard(path)
        if self.last_saved and Path(self.last_saved).name == path.name:
            self.last_saved = None
        self.gallery_seq += 1
        self.flash(f"Discarded {path.name} (moved to the Recycle Bin)")

    def _cmd_screenshot(self) -> None:
        from anime_mirror.recorder import save_screenshot

        img = self.capture_frame()
        if img is None:
            raise ValueError("no frame yet")
        path = save_screenshot(img, self.cfg.resolve_path(self.cfg.recording.dir))
        self._saved(path)
        self.flash(f"Screenshot saved: {path.name}")

    def _cmd_record(self) -> None:
        from anime_mirror.recorder import ClipRecorder

        if self.recorder is not None and self.recorder.active:
            self.recorder.stop()  # second press stops
            return

        def done(path, err):
            if err:
                self.flash(f"Recording failed: {err}")
            else:
                self._saved(path)
                self.flash(f"Recording saved: {path.name}")

        self.recorder = ClipRecorder(self.capture_frame, self.cfg.resolve_path(self.cfg.recording.dir),
                                     self.cfg.recording.max_seconds, done)
        self.flash("Recording... press again to stop")

    def _cmd_set_capture_view(self, view) -> None:
        from anime_mirror.recorder import CAPTURE_VIEWS

        if view not in CAPTURE_VIEWS:
            raise ValueError(f"view must be one of {CAPTURE_VIEWS}")
        if self.recorder is not None and self.recorder.active:
            raise ValueError("stop the recording before changing what's captured")
        self.capture_view = view

    def _cmd_open_folder(self) -> None:
        import os

        d = self.cfg.resolve_path(self.cfg.recording.dir)
        d.mkdir(parents=True, exist_ok=True)
        if hasattr(os, "startfile"):
            os.startfile(str(d))  # Windows Explorer
        else:
            raise ValueError(f"open {d} in your file manager")

    def _cmd_stop(self) -> None:
        self.status = "Stopped"
        self.stop()

    def _cmd_compare(self) -> None:
        """Render the current webcam frame through every preset into a labeled grid (`compare_image`)."""
        from anime_mirror.capture import center_crop_resize
        from anime_mirror.overlay import compare_grid

        frame = self.cam.latest()
        presets = self.cfg.presets
        orig_name, orig_cn, orig_strength = self.pipe.preset_name, self.pipe.controlnet_enabled, self.pipe.strength
        order = sorted(self.preset_names, key=lambda n: (not self.pipe.can_switch_in_place(presets[n]),
                                                         self.preset_names.index(n)))
        images = {}
        try:
            for i, name in enumerate(order, 1):
                self.busy = True
                self.status = f"Comparing presets: '{name}' ({i}/{len(order)})"
                if name != self.pipe.preset_name:
                    if self.pipe.can_switch_in_place(presets[name]):
                        self.pipe.switch_preset_in_place(name)
                    else:
                        self._load(name, controlnet=False, status=self.status + " - loading model")
                if name == orig_name:
                    self.pipe.set_strength(orig_strength)
                label = f"[{self.preset_names.index(name) + 1}] {name}  s={self.pipe.strength:.2f}"
                if self.pipe.controlnet_enabled:
                    label += " +CN"
                images[name] = (label, self.pipe.render_still(frame.image, box=self.box, background=self._active_bg()))
        finally:
            if self.pipe.preset_name != orig_name or self.pipe.controlnet_enabled != orig_cn:
                if self.pipe.can_switch_in_place(presets[orig_name]) and self.pipe.controlnet_enabled == orig_cn:
                    self.pipe.switch_preset_in_place(orig_name)
                else:
                    self._load(orig_name, controlnet=orig_cn, status=f"Restoring '{orig_name}'...")
            self.pipe.set_strength(orig_strength)
            self.busy = False
            self.status = "Running"

        g = self.cfg.generation
        webcam = center_crop_resize(frame.image, g.width, g.height, self.cfg.camera.mirror, box=self.box)
        tiles = [("webcam", webcam)] + [images[n] for n in self.preset_names if n in images]
        self.compare_image = compare_grid(tiles)
        self.compare_seq += 1
        self.flash("Comparison ready")

    def _set_virtualcam(self, on: bool) -> None:
        self.vcam_wanted = on
        if on and self.vcam is None:
            try:
                factory = self._vcam_factory
                if factory is None:
                    from anime_mirror.virtualcam import VirtualCamSink as factory
                self.vcam = factory(self.cfg.virtualcam, mirrored_input=self.cfg.camera.mirror)
                self.vcam_error = None
                self.flash(f"Virtual camera on: {self.vcam.device}")
            except Exception as e:
                self.vcam_error = str(e)
                self.flash(f"Virtual camera unavailable: {e}")
        elif not on and self.vcam is not None:
            self._close_vcam()
            self.flash("Virtual camera off")

    def _close_vcam(self) -> None:
        if self.vcam is not None:
            self.vcam.close()
            self.vcam = None
