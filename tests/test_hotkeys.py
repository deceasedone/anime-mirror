from anime_mirror.config import load_config
from anime_mirror.engine import validate_command
from anime_mirror.hotkeys import bindings


class RecordingEngine:
    def __init__(self):
        self.sent = []

    def submit(self, cmd, **kw):
        validate_command(cmd, kw)  # every hotkey must produce a valid engine command
        self.sent.append((cmd, kw))

    def state(self):
        return {"framing": {"enabled": True}, "virtualcam": {"wanted": True}}


def test_every_hotkey_maps_to_a_valid_command():
    cfg = load_config()
    eng = RecordingEngine()
    combos = bindings(cfg, eng)
    keys = [c for c, _, _ in combos]
    assert len(keys) == len(set(keys)), "duplicate hotkeys"
    assert f"{cfg.hotkeys.preset_prefix}+1" in keys
    for _, _, cb in combos:
        cb()
    cmds = [c for c, _ in eng.sent]
    assert cmds.count("select_preset") == len(cfg.presets)
    assert ("set_framing", {"on": False}) in eng.sent       # toggles from the current state
    assert ("set_virtualcam", {"on": False}) in eng.sent
    assert {"cycle_background", "screenshot", "record"} <= set(cmds)
