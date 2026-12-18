from anime_mirror.hardware import GpuInfo, recommend


def gpu(name, vram_gb, cc=(8, 6)):
    return GpuInfo(name=name, vram_total_mb=int(vram_gb * 1024), driver_version="999", compute_capability=cc)


def test_no_gpu_is_unsupported_with_clear_reason():
    r = recommend(None)
    assert not r.supported
    assert "No NVIDIA GPU" in r.reasons[0]


def test_too_little_vram():
    r = recommend(gpu("NVIDIA GeForce GTX 1050", 2, cc=(6, 1)))
    assert not r.supported and r.tier == "insufficient"


def test_rtx3050_laptop_is_entry_and_borderline():
    r = recommend(gpu("NVIDIA GeForce RTX 3050 6GB Laptop GPU", 6))
    assert r.supported and r.tier == "entry"
    assert r.acceleration == "tensorrt" and r.resolution == 512 and r.steps == 1
    assert r.est_fps_tensorrt[0] < 15 <= r.est_fps_tensorrt[1]  # laptop-scaled, straddles target
    assert any("Laptop" in n for n in r.notes)
    assert any("borderline" in n for n in r.notes)


def test_desktop_mid_and_high_tiers():
    assert recommend(gpu("NVIDIA GeForce RTX 3060", 12)).tier == "mid"
    high = recommend(gpu("NVIDIA GeForce RTX 4090", 24, cc=(8, 9)))
    assert high.tier == "high" and high.steps == 2
    assert high.est_fps_tensorrt[0] >= 60


def test_old_architecture_avoids_tensorrt():
    r = recommend(gpu("NVIDIA GeForce GTX 1080", 8, cc=(6, 1)))
    assert r.supported and r.acceleration == "xformers" and r.resolution == 384


def test_is_laptop_detection():
    assert gpu("NVIDIA GeForce RTX 4060 Laptop GPU", 8).is_laptop
    assert gpu("NVIDIA GeForce RTX 2080 with Max-Q Design", 8).is_laptop
    assert not gpu("NVIDIA GeForce RTX 4070", 12).is_laptop
