"""Global hotkeys: work while Meet / Discord (or any other app) has focus. Uses the `keyboard` package."""

from __future__ import annotations

from typing import Callable, List

from anime_mirror.config import AppConfig


def bindings(cfg: AppConfig, engine) -> List[tuple]:
    """(hotkey, description, callback) for every configured hotkey."""
    hk = cfg.hotkeys
    out = []
    for i, name in enumerate(list(cfg.presets)[:9], 1):
        out.append((f"{hk.preset_prefix}+{i}", f"preset {name}",
                    lambda n=name: engine.submit("select_preset", name=n)))
    out += [
        (hk.background, "cycle background", lambda: engine.submit("cycle_background")),
        (hk.framing, "toggle face framing", lambda: engine.submit("set_framing", on=not engine.state()["framing"]["enabled"])),
        (hk.virtualcam, "toggle virtual camera",
         lambda: engine.submit("set_virtualcam", on=not engine.state()["virtualcam"]["wanted"])),
        (hk.screenshot, "screenshot", lambda: engine.submit("screenshot")),
        (hk.record, "start / stop recording", lambda: engine.submit("record")),
    ]
    return out


class Hotkeys:
    def __init__(self, cfg: AppConfig, engine, log: Callable[[str], None] = print):
        import keyboard

        self._kb = keyboard
        self.registered = []
        for combo, desc, cb in bindings(cfg, engine):
            try:
                keyboard.add_hotkey(combo, self._safe(cb, log), suppress=False)
                self.registered.append((combo, desc))
            except Exception as e:  # bad combo in config: skip it, keep the others
                log(f"Hotkey '{combo}' ({desc}) not registered: {e}")

    @staticmethod
    def _safe(cb, log):
        def run():
            try:
                cb()
            except Exception as e:
                log(f"Hotkey action failed: {e}")
        return run

    def close(self) -> None:
        try:
            self._kb.unhook_all_hotkeys()
        except Exception:
            pass
