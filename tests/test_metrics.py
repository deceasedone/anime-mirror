import pytest

from anime_mirror.metrics import Ema, LatencyStats, RollingFps, choose_best, percentile


def test_ema():
    e = Ema(0.5)
    assert e.value is None
    e.add(10)
    e.add(20)
    assert e.value == pytest.approx(15) and e.count == 2


def test_percentile():
    assert percentile([], 50) == 0.0
    assert percentile([5], 95) == 5
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([0, 10], 95) == pytest.approx(9.5)


def test_rolling_fps_steady_20fps():
    f = RollingFps(window_s=1.0)
    for i in range(41):
        f.tick(i * 0.05)
    assert f.fps == pytest.approx(20.0)


def test_rolling_fps_drops_old_samples():
    f = RollingFps(window_s=1.0)
    for i in range(10):
        f.tick(i * 0.01)  # a burst long ago
    for i in range(11):
        f.tick(10 + i * 0.1)  # then 10 fps
    assert f.fps == pytest.approx(10.0)


def test_rolling_fps_needs_two_ticks():
    f = RollingFps()
    assert f.fps == 0.0
    f.tick(1.0)
    assert f.fps == 0.0


def test_latency_stats_ms_and_window():
    s = LatencyStats(maxlen=3)
    for v in (1.0, 0.05, 0.06, 0.07):  # the 1.0 s outlier falls out of the window
        s.add(v)
    assert len(s) == 3
    assert s.p50_ms == pytest.approx(60.0)
    assert s.last_ms == pytest.approx(70.0)


def _r(mode, res, fps, ok=True):
    return {"mode": mode, "resolution": res, "fps": fps, "ok": ok}


def test_choose_best_prefers_highest_resolution_meeting_target():
    results = [_r("tensorrt", 512, 16), _r("tensorrt", 384, 25), _r("xformers", 512, 7)]
    best, met = choose_best(results, 15)
    assert met and best["resolution"] == 512 and best["mode"] == "tensorrt"


def test_choose_best_falls_back_to_max_fps():
    results = [_r("tensorrt", 512, 12), _r("tensorrt", 384, 14), _r("xformers", 512, 6)]
    best, met = choose_best(results, 15)
    assert not met and best["resolution"] == 384


def test_choose_best_ignores_failures():
    results = [{"mode": "tensorrt", "resolution": 512, "ok": False, "error": "x"}, _r("xformers", 512, 8)]
    best, met = choose_best(results, 15)
    assert best["mode"] == "xformers" and not met
    assert choose_best([{"ok": False}], 15) == (None, False)
