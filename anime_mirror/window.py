"""Optional desktop window (OpenCV) on top of the engine: preview, stats overlay, sliders and hotkeys.

Must run on the main thread (OpenCV GUI requirement on Windows).
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from anime_mirror.overlay import draw_stats, stats_lines

HELP = "1-9 preset | a A/B | f filter | c CN | z framing | b bg | s shot | r rec | g compare | q quit"
COMPARE_TITLE_SUFFIX = " - compare presets"


def _bottom_text(img: np.ndarray, lines) -> None:
    for i, text in enumerate(reversed(lines)):
        y = img.shape[0] - 10 - i * 20
        cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)


def run_window(engine, cfg) -> None:
    title = cfg.preview.window_title
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.createTrackbar("Strength %", title, 35, 100, lambda v: None)
    cv2.createTrackbar("Blend %", title, int(round(cfg.flicker.temporal_blend * 100)), 95, lambda v: None)

    ab = cfg.preview.ab_view
    help_until = time.perf_counter() + 8.0
    last_seq, compare_seen, msg_seen = 0, 0, None
    message, message_until = "", 0.0
    synced = {"Strength %": None, "Blend %": None}
    pending_since = None
    hold_sync_until = 0.0  # after sending a slider value, give the engine time to apply it before syncing back
    last_img = np.zeros((cfg.generation.height, cfg.generation.width, 3), np.uint8)

    while engine.alive:
        engine.service_main_thread()  # the webcam is opened here, on the main thread
        snap = engine.wait_frame(last_seq, timeout=0.03)
        st = engine.state()
        now = time.perf_counter()

        if st["message_id"] != msg_seen:
            if msg_seen is not None and st["message"]:
                message, message_until = st["message"], now + 3.0
            msg_seen = st["message_id"]

        # Keep the sliders in step with the engine (preset switches change strength), unless being dragged.
        for name, key in (("Strength %", "strength"), ("Blend %", "blend")):
            if st[key] is not None:
                pos = int(round(st[key] * 100))
                if synced[name] != pos and pending_since is None and now >= hold_sync_until:
                    cv2.setTrackbarPos(name, title, pos)
                    synced[name] = pos

        if snap is not None:
            last_seq = snap.seq
            out = snap.anime.copy()
            if cfg.preview.show_stats:
                lines = stats_lines(st["fps"], st["latency_p50_ms"], st["latency_p95_ms"], st["vram_used_gb"] * 1024,
                                    st["vram_total_gb"] * 1024, st["acceleration"] or "-", st["width"], st["height"],
                                    st["steps"] or 1)
                cost = st["controlnet_cost_ms"]
                lines += [
                    f"preset {st['preset']}",
                    f"strength {st['strength']:.2f}  blend {st['blend']:.2f}  filter {'on' if st['filter'] else 'off'}",
                    f"ControlNet {'ON' if st['controlnet'] else 'off'}"
                    + (f"  cost {cost:+.0f} ms/frame" if cost is not None else ""),
                ]
                draw_stats(out, lines)
            last_img = np.hstack([snap.webcam, out]) if ab else out
        frame = last_img.copy()
        bottom = []
        if st["busy"]:
            bottom.append(st["status"])
        if now < message_until:
            bottom.append(message)
        if now < help_until:
            bottom.append(HELP)
        _bottom_text(frame, bottom)
        cv2.imshow(title, frame)

        if st["compare_seq"] != compare_seen and engine.compare_image is not None:
            compare_seen = st["compare_seq"]
            cv2.imshow(title + COMPARE_TITLE_SUFFIX, engine.compare_image)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            engine.submit("stop")
            break
        if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            engine.submit("stop")
            break
        if not st["busy"]:
            if ord("1") <= key <= ord("9") and key - ord("1") < len(st["presets"]):
                engine.submit("select_preset", name=st["presets"][key - ord("1")]["key"])
            elif key == ord("a"):
                ab = not ab
            elif key == ord("f"):
                engine.submit("set_filter", on=not st["filter"])
            elif key == ord("c") and st["base"] == "sd15":
                engine.submit("set_controlnet", on=not st["controlnet"])
            elif key == ord("g"):
                engine.submit("compare")
            elif key == ord("z"):
                engine.submit("set_framing", on=not st["framing"]["enabled"])
            elif key == ord("b"):
                engine.submit("cycle_background")
            elif key == ord("s"):
                engine.submit("screenshot")
            elif key == ord("r"):
                engine.submit("record")
        if key == ord("h"):
            help_until = 0.0 if now < help_until else float("inf")

        # Sliders: send after the value has been still for 150 ms.
        s_pos = cv2.getTrackbarPos("Strength %", title)
        b_pos = cv2.getTrackbarPos("Blend %", title)
        if s_pos != synced["Strength %"] or b_pos != synced["Blend %"]:
            pending_since = pending_since or now
            if now - pending_since >= 0.15:
                if s_pos != synced["Strength %"]:
                    engine.submit("set_strength", value=max(s_pos, 1) / 100.0)
                    synced["Strength %"] = s_pos
                if b_pos != synced["Blend %"]:
                    engine.submit("set_blend", value=b_pos / 100.0)
                    synced["Blend %"] = b_pos
                pending_since = None
                hold_sync_until = now + 1.0
        else:
            pending_since = None

    cv2.destroyAllWindows()
