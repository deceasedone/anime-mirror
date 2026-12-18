import pytest
from pydantic import ValidationError

from anime_mirror.config import AppConfig, clamp_strength, load_config, t_index_list


def test_project_config_loads():
    cfg = load_config()
    assert cfg.generation.width % 64 == 0
    assert cfg.active_preset in cfg.presets
    for p in cfg.presets.values():
        assert p.t_index_list == t_index_list(p.strength, p.steps)


@pytest.mark.parametrize(
    "strength,steps,expected",
    [
        (1.0, 1, [0]),
        (0.1, 1, [45]),
        (0.5, 3, [25, 33, 41]),
    ],
)
def test_t_index_list(strength, steps, expected):
    assert t_index_list(strength, steps) == expected


def test_t_index_list_monotonic_and_in_range():
    for s in (0.2, 0.4, 0.6, 0.8, 1.0):
        for n in (1, 2, 3, 4):
            idx = t_index_list(s, n)
            assert idx == sorted(idx) and len(set(idx)) == n
            assert 0 <= idx[0] and idx[-1] <= 49


def test_t_index_list_rejects_impossible():
    with pytest.raises(ValueError):
        t_index_list(0.02, 4)
    with pytest.raises(ValueError):
        t_index_list(0.0, 1)


def test_clamp_strength():
    assert clamp_strength(0.45, 2) == 0.45
    assert clamp_strength(0.0, 1) == 0.01
    low = clamp_strength(0.01, 4)
    assert low > 0.01
    t_index_list(low, 4)  # valid
    assert clamp_strength(5.0, 1) == 1.0


TURBO = {"model_id": "stabilityai/sd-turbo", "base": "sd21", "prompt": "x", "strength": 0.35}
ANIME = {"model_id": "Lykon/AnyLoRA", "base": "sd15", "use_lcm_lora": True, "prompt": "y", "strength": 0.45, "steps": 2}


def _cfg(presets=None, active="turbo", **extra):
    raw = {"active_preset": active, "presets": presets or {"turbo": dict(TURBO), "anime": dict(ANIME)}}
    raw.update(extra)
    return raw


def test_presets_and_defaults():
    cfg = AppConfig.model_validate(_cfg())
    assert cfg.preset.is_turbo and cfg.preset.steps == 1
    assert cfg.presets["anime"].t_index_list == t_index_list(0.45, 2)
    assert cfg.acceleration.mode == "tensorrt"
    assert cfg.flicker.similarity_filter is True
    assert cfg.controlnet.enabled is False
    assert cfg.resolve_path("engines").is_absolute()


def test_active_preset_must_exist():
    with pytest.raises(ValidationError):
        AppConfig.model_validate(_cfg(active="nope"))


def test_non_turbo_needs_lcm_lora():
    bad = dict(ANIME, use_lcm_lora=False)
    with pytest.raises(ValidationError):
        AppConfig.model_validate(_cfg({"a": bad}, active="a"))


def test_lcm_lora_needs_sd15():
    bad = dict(ANIME, base="sd21")
    with pytest.raises(ValidationError):
        AppConfig.model_validate(_cfg({"a": bad}, active="a"))


@pytest.mark.parametrize("size", [500, 128, 2048])
def test_bad_resolution_rejected(size):
    with pytest.raises(ValidationError):
        AppConfig.model_validate(_cfg(generation={"width": size}))


def test_unknown_key_rejected():
    with pytest.raises(ValidationError):
        AppConfig.model_validate(_cfg({"t": dict(TURBO, strenght=0.5)}, active="t"))  # typo


def test_flicker_bounds():
    with pytest.raises(ValidationError):
        AppConfig.model_validate(_cfg(flicker={"temporal_blend": 0.99}))
