# Anime Mirror

Turn your webcam into a live anime version of you, in real time, on your own GPU, and use it as your
camera in Google Meet, Discord or anything else that takes a webcam. Your expressions and head movement
carry through; nothing leaves your machine.

Built on [StreamDiffusion](https://github.com/cumulo-autumn/StreamDiffusion) (img2img) with TensorRT
acceleration, a local browser control panel and an OBS virtual camera.

**Features**

- **Real-time anime style**, about 15 fps on a laptop RTX 3050 with TensorRT (much faster on bigger GPUs)
- **Style presets**: SD-Turbo for speed, an anime SD 1.5 model (AnyLoRA + LCM-LoRA) for a stronger look; add your own
- **Strength slider**: from "clearly you" to "full anime"
- **Flicker reduction**: fixed seed, similarity filter, temporal blending
- **Face framing**: follows and zooms on your face, so eyes and mouth get more detail
- **Anime background replacement** with scenes generated on your own GPU
- **Virtual camera** (via OBS) for Meet / Discord / Zoom, sent at a steady 30 fps and un-mirrored
- **Browser control panel** on `127.0.0.1`: live view, side-by-side with your webcam, all controls, preset comparison grid
- **Global hotkeys** that work while your call app is focused
- **Screenshots and recordings** (anime only, side by side with your webcam, or the 16:9 frame the call sees),
  with a gallery in the panel to view and download them
- Optional **ControlNet lineart** for extra shape fidelity, with its cost measured live
- One config file for every setting; benchmark and hardware-check scripts

> Screenshot: add your own at `docs/screenshot.png` (this repo ships no pictures of anyone).

---

## How it works

```
webcam ─► face framing ─► (background swap) ─► StreamDiffusion img2img ─► (background paste) ─┬─► browser panel (WebSocket, localhost)
 (OpenCV)   (MediaPipe)     (MediaPipe mask)    TensorRT UNet + TAESD                          ├─► OBS Virtual Camera ─► Meet / Discord
                                                 1–2 denoising steps                            └─► screenshots / clips
```

All GPU work runs on one engine thread; the browser panel, hotkeys and the optional desktop window send it commands.

## Requirements

| | Minimum | Notes |
|---|---|---|
| GPU | NVIDIA, 4 GB VRAM, RTX 20xx or newer | No AMD / Intel / Apple / CPU support |
| Driver | Any recent driver with CUDA 12.x support | No separate CUDA Toolkit needed |
| RAM | 16 GB | TensorRT engine builds are memory-hungry |
| Disk | ~20 GB free | Python packages ~10 GB, models ~5 GB, engines ~1.7 GB each |
| Python | **3.10** | StreamDiffusion's pinned dependencies don't install on 3.11+ |
| Git | any | StreamDiffusion installs from GitHub |
| OBS Studio | 30+ | Only for the virtual camera; OBS itself doesn't need to be running |
| OS | Windows 10/11 | Developed and tested on Windows 11. Linux should mostly work (untested) |

## Quick start (Windows)

```powershell
git clone https://github.com/deceasedone/anime-mirror.git
cd anime-mirror
.\setup.ps1
```

`setup.ps1` creates `.venv`, installs PyTorch (CUDA 12.1), the requirements and TensorRT 10, then runs a hardware check.
Use `.\setup.ps1 -SkipTensorRT` to skip the 2.2 GB TensorRT download (about half the speed).
If PowerShell blocks the script: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

Then:

1. **Install [OBS Studio](https://obsproject.com/download)** (defaults are fine). It provides the virtual camera driver.
2. **Download models and build TensorRT engines** (once, 20–40 minutes; the first build is the slow part):
   ```powershell
   .\.venv\Scripts\python.exe -m anime_mirror --prebuild
   ```
3. **Generate the anime background scenes** (optional, about a minute):
   ```powershell
   .\.venv\Scripts\python.exe scripts\make_backgrounds.py
   ```
4. **Start it**: double-click `start.bat`, or `.\.venv\Scripts\python.exe -m anime_mirror`.
   The control panel opens at **http://127.0.0.1:8765**.

<details>
<summary>Manual installation (what setup.ps1 does)</summary>

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch==2.1.0 torchvision==0.16.0 xformers==0.0.22.post7 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install "tensorrt-cu12==10.16.1.11" "polygraphy==0.53.6" "onnx-graphsurgeon==0.5.8" "cuda-python>=12.1,<13" --extra-index-url https://pypi.nvidia.com
python scripts/hwcheck.py
```

Don't use StreamDiffusion's own `install-tensorrt` tool: it installs TensorRT 9.0.1, whose installer stalls on
Windows. Anime Mirror adapts StreamDiffusion to TensorRT 10 at runtime ([`anime_mirror/trt_compat.py`](anime_mirror/trt_compat.py)).
</details>

## Using it

### In Google Meet / Discord

1. Start Anime Mirror; the panel shows *Sending to "OBS Virtual Camera"* under **Virtual camera**.
2. **Meet**: Settings ⚙ → Video → Camera → **OBS Virtual Camera**. **Discord**: User Settings → Voice & Video → Camera.
3. Don't click "Start Virtual Camera" inside OBS: only one app can feed that camera.

Calls get 1280×720: the square anime frame centered on blurred side bars (nothing cropped), un-mirrored so people
see you the right way round. **Ctrl+Alt+V** (or the panel toggle) stops sending instantly.

### Control panel (http://127.0.0.1:8765)

Fits the window without scrolling (checked from 1024×640 to 1536×730). Top bar: live fps, latency, VRAM.
**Left**, how it looks: presets, Strength / Temporal blend, similarity filter, ControlNet, face framing, background.
**Center**, the live mirror (📷 and ⏺ on the picture, a REC timer while recording) with your captures underneath.
**Right**, capture and outputs: Screenshot / Record and what to capture, virtual camera, side-by-side view,
**Compare presets**, **Stop app**, hotkey list.
Panel shortcuts: `1–9` preset, `a` side-by-side, `f` filter, `c` ControlNet, `z` framing, `b` background,
`s` screenshot, `r` record, `g` compare.

### Screenshots and recordings

- **Screenshot** (📷 on the mirror, `s`, Ctrl+Alt+S) saves a PNG; **Record** (⏺, `r`, Ctrl+Alt+R) records until you
  press it again (or `recording.max_seconds`, default 5 minutes). Recordings are H.264 MP4 at 15 fps, which plays
  in any browser and player.
- **Capture** chooses what's saved: *Anime only*, *Side by side with webcam*, or *As the call sees it* (the 16:9,
  un-mirrored frame the virtual camera sends).
- After each screenshot (with a camera-flash) and each finished recording, a preview pops up showing **where it was
  saved** (full path), with **Save a copy as…** (a "Save as" window in Chrome/Edge; a download elsewhere),
  **Download** and **Open folder**.
- Everything is saved to `recordings/` automatically (so hotkeys work mid-call). The **Captures** strip under the
  mirror shows the newest ones; click one to view or play it with the same save options.

### Global hotkeys (work while Meet/Discord is focused)

| Keys | Action |
|---|---|
| Ctrl+Alt+1…9 | Switch preset |
| Ctrl+Alt+B | Cycle background: off → each scene → off |
| Ctrl+Alt+F | Face framing on/off |
| Ctrl+Alt+V | Virtual camera on/off (privacy switch) |
| Ctrl+Alt+S | Screenshot |
| Ctrl+Alt+R | Start / stop recording |

Change them in `config.yaml` → `hotkeys`. Disable with `--no-hotkeys`.

### Command-line options

| Option | Effect |
|---|---|
| `--preset NAME` | Start with another preset |
| `--window` | Also open a desktop preview window (OpenCV) |
| `--no-virtualcam` / `--no-hotkeys` / `--no-browser` | Turn those off |
| `--port N` | Control panel port (default 8765) |
| `--prebuild` | Download all models and build all engines, then exit |

## Features in detail

**Presets** live in `config.yaml` → `presets`. Presets sharing a model and step count switch instantly; a
different model reloads in a few seconds (a 6 GB GPU can't hold two). Any diffusers-format SD 1.5 model on
Hugging Face works with `use_lcm_lora: true` (check its license first).

**Strength** maps to StreamDiffusion's `t_index_list` over a 50-step schedule (`start = round((1 − strength) × 50)`).
Around 0.25–0.35 keeps you recognizable on `turbo_fast`; 0.35–0.55 for the 2-step anime presets.

**Flicker**: a fixed seed keeps the noise identical every frame; the similarity filter reuses the last output when
the webcam frame barely changed; temporal blending mixes in the previous output (0.2–0.35 calms flicker; above 0.5
leaves ghost trails).

**Face framing** finds your face each frame (MediaPipe BlazeFace on a downscaled copy, ~2–4 ms), crops a square so
your face fills `framing.face_fraction` of the height, and glides smoothly; it zooms back out if it loses you.

**Background replacement** segments you (MediaPipe Selfie Segmentation), puts the anime scene behind you *before*
generation so the model draws one coherent picture, and pastes the clean scene back *after* generation so the
background doesn't flicker. Scenes are generated once by `scripts/make_backgrounds.py` from the prompts in
`config.yaml` → `background.scenes`; add your own prompt and re-run it.

**ControlNet lineart** traces your outline with OpenCV (no extra model) and makes the output follow it. It only
runs on xformers (StreamDiffusion's TensorRT engines can't take ControlNet inputs), so it costs a lot of speed;
the panel shows the measured cost.

## Configuration

Everything is in [`config.yaml`](config.yaml), validated on load (typos are errors, not silently ignored).
The most useful keys:

| Key | Default | Effect |
|---|---|---|
| `active_preset` | anime_cel | Preset at startup |
| `presets.<name>.strength` / `.steps` / `.prompt` | | Per-preset look |
| `generation.width` / `height` | 512 | Generation size (multiple of 64). 512 is the sweet spot, see Performance |
| `generation.seed` | 2 | Fixed noise seed |
| `flicker.*` | | Similarity filter and temporal blending |
| `framing.enabled` / `face_fraction` | true / 0.45 | Face framing and zoom |
| `background.enabled` / `scene` / `scenes` | false | Background replacement |
| `virtualcam.*` | | Size, fps, un-mirroring |
| `recording.view` / `max_seconds` | anime / 300 | What captures contain; longest recording |
| `hotkeys.*` | | Global hotkeys |
| `acceleration.mode` | tensorrt | `tensorrt`, `xformers` or `none` |
| `camera.index` | 0 | Which webcam |
| `server.port` | 8765 | Control panel port (host is always loopback) |
| `privacy.offline` | false | `true` after the first run blocks all model-library network access |

## Performance

Measured on an **RTX 3050 6 GB Laptop GPU** (95 W), 512×512:

| Preset | xformers | TensorRT 10 | Latency (capture → output) |
|---|---|---|---|
| `turbo_fast` (SD-Turbo, 1 step) | 7.5 fps | **15 fps** | ~70 ms |
| `anime_cel` / `anime_soft` (AnyLoRA + LCM, 2 steps) | 4.5 fps | **9.6 fps** | ~210 ms (2 steps = 1 extra frame) |
| + ControlNet (xformers only) | ~3 fps | n/a | |

Where a frame's 65 ms goes with TensorRT (`turbo_fast`): UNet 46 ms, VAE encode + decode 14 ms, everything on the
CPU ~4 ms. The app's own overhead is negligible; the model is the bottleneck.

Rough expectations for other GPUs (SD-Turbo, 1 step, TensorRT): entry 4–7 GB (RTX 3050/2060/4050) 10–20 fps;
mid 8–15 GB (RTX 3060/4060/4070) 30–50 fps; high 16 GB+ (RTX 3090/4080/4090) 60–100 fps.
Measure yours with `python scripts/benchmark.py` (add `--preset NAME`, `--resolutions 512`, `--controlnet`).

**Tuning notes** (what was tried on the RTX 3050):

- *TensorRT* is the big win: about 2× over xformers.
- *CUDA graphs* (`acceleration.cuda_graph`): no measurable gain; the GPU is compute-bound. Off by default.
- *Lower resolution* (448): no reliable gain. TensorRT's kernels run best at 512 on this GPU. Face framing gives
  better facial detail at 512 than lowering the size would save.
- *All kernel tactics* (`acceleration.all_tactics`, lets TensorRT also try cuBLAS/cuDNN kernels): slightly slower
  (14.7 vs 15.5 fps). Off by default.
- Laptops: plug in and use Windows' *Best performance* power mode. Webcams drop to 15 fps in dim light, so light your face.

## Privacy

- Inference runs locally on your GPU. Frames go only to the local control panel and to the virtual camera you
  pick in your call app (which then sends them like any webcam).
- The control panel listens on `127.0.0.1` only (other hosts are refused by config validation), answers only
  `localhost` Host headers (no DNS rebinding), refuses WebSocket connections from other websites, and marks every
  response same-origin only, so a page open in another tab can't read your camera or your captures. Commands
  (including "open folder") only travel over that origin-checked WebSocket.
- The only network access is the one-time model download from Hugging Face and pip installs. Hugging Face telemetry
  is disabled; set `privacy.offline: true` once models are downloaded.
- Global hotkeys use the `keyboard` package, which watches key presses system-wide to detect the combinations; it
  stores and sends nothing. Turn hotkeys off with `hotkeys.enabled: false` if you prefer.

## Models and licenses

The code in this repository is MIT-licensed ([LICENSE](LICENSE)). Models are downloaded at runtime and keep their
own licenses (as shown on each model card in December 2026):

| Model / library | Used for | License |
|---|---|---|
| [Lykon/AnyLoRA](https://huggingface.co/Lykon/AnyLoRA) | Anime presets (SD 1.5), background scenes | CreativeML OpenRAIL-M (use-based restrictions) |
| [latent-consistency/lcm-lora-sdv1-5](https://huggingface.co/latent-consistency/lcm-lora-sdv1-5) | Few-step SD 1.5 | OpenRAIL++ |
| [stabilityai/sd-turbo](https://huggingface.co/stabilityai/sd-turbo) | `turbo_fast` preset (SD 2.1) | Stability AI license; see [stability.ai/license](https://stability.ai/license) for commercial terms |
| [madebyollin/taesd](https://huggingface.co/madebyollin/taesd) | Fast image encode/decode | MIT |
| [lllyasviel/control_v11p_sd15_lineart](https://huggingface.co/lllyasviel/control_v11p_sd15_lineart) | Optional ControlNet | CreativeML OpenRAIL-M |
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) (face detection, selfie segmentation) | Framing, backgrounds | Apache-2.0 |
| [StreamDiffusion](https://github.com/cumulo-autumn/StreamDiffusion) | Real-time pipeline | Apache-2.0 |
| [pyvirtualcam](https://github.com/letmaik/pyvirtualcam) | Virtual camera output | GPL-2.0 (installed separately via pip) |
| [OBS Studio](https://obsproject.com) | Virtual camera driver | GPL-2.0 (installed separately) |

ControlNet lines come from an OpenCV filter rather than the `lllyasviel/Annotators` weights, whose repo states no license.
Background scenes are generated locally, so no image assets with unclear licenses are shipped.

## Troubleshooting

**Setup / install**
- *`torch ... cannot use CUDA`*: a CPU-only torch got installed. `pip uninstall -y torch torchvision xformers`, then re-run the PyTorch step.
- *`cannot import name 'cached_download' from 'huggingface_hub'`*: `pip install huggingface_hub==0.25.2`.
- *NumPy 2 errors*: `pip install numpy==1.26.4`. (Newer MediaPipe versions pull NumPy 2; keep `mediapipe==0.10.21`.)
- *`cv2` errors after installing MediaPipe*: both `opencv-python` and `opencv-contrib-python` are installed.
  `pip uninstall -y opencv-python opencv-contrib-python`, then `pip install opencv-contrib-python==4.10.0.84`.
- *`cuda.cudart` errors*: `pip install "cuda-python>=12.1,<13"`.

**TensorRT**
- The first start per model/resolution builds an engine (5–20 min). Run `--prebuild` beforehand.
- *Out of memory during the build* (6 GB GPUs): close browsers, Discord and games, delete the half-built folder in `engines/`, retry.
- After a build, `engines/<name>/onnx/` holds ~3 GB of intermediate files; they're only needed to rebuild and can be deleted.
- If TensorRT fails, the app falls back to xformers automatically (`acceleration.fallback_to_xformers`).

**Virtual camera**
- *"Virtual camera unavailable"*: install OBS. If it's installed, open OBS once, click Start Virtual Camera, Stop, close OBS, then toggle Virtual camera in the panel.
- *Meet shows the OBS logo*: Anime Mirror isn't sending yet (loading, or the toggle is off), or OBS's own virtual camera is running.
- *Not in Meet's camera list*: reload the Meet tab; browsers list cameras when the page loads.
- Run Anime Mirror normally (terminal or `start.bat`). Sandboxed or containerized shells can isolate the virtual camera from other apps.

**Webcam and picture**
- *Could not open camera*: close other apps using it, or set `camera.index: 1` / `camera.backend: msmf`.
- *Low fps but the benchmark looks fine*: check the camera line in `python scripts/hwcheck.py`; dim light halves webcam fps.
- *Ghosting*: lower Temporal blend. *Flicker*: raise it to ~0.3, keep the similarity filter on, add light.
- *Doesn't look like you / too little anime*: adjust Strength.
- *Background edges flicker*: raise `background.mask_smoothing` or `background.feather`.

**Control panel**
- *Port in use*: `--port 8766` or change `server.port`.

## Known limitations and tips

- **Tongue, teeth and fine mouth detail** are often lost. With 1–2 denoising steps the model mostly restyles shapes;
  a mouth is only a few dozen pixels, and anime style simplifies mouths. Face framing helps the most; ControlNet
  helps a little (at a large speed cost). Lower strength keeps more of your real mouth.
- 2-step presets add one frame of latency.
- ControlNet runs without TensorRT.
- The virtual camera needs OBS on Windows. On Linux pyvirtualcam uses v4l2loopback instead (untested here).
- Tested on one machine (Windows 11, RTX 3050 Laptop, OBS 33). Reports from other setups are welcome.

## Project structure

```
anime_mirror/
  main.py          entry point (python -m anime_mirror): engine + web server + hotkeys (+ window)
  engine.py        worker thread: camera -> framing -> pipeline -> outputs; command queue
  pipeline.py      StreamDiffusion wrapper: presets, LCM-LoRA, TensorRT/xformers, live controls
  trt_compat.py    TensorRT 10 support + fixed engine builder for StreamDiffusion
  capture.py       threaded webcam capture, cropping
  framing.py       face auto-framing (MediaPipe)
  background.py    background replacement (MediaPipe selfie segmentation)
  controlnet.py    lineart ControlNet (OpenCV lines + UNet wrapper)
  temporal.py      temporal blending
  virtualcam.py    OBS virtual camera output (own thread, steady 30 fps)
  recorder.py      screenshots and clips
  hotkeys.py       global hotkeys
  window.py        optional OpenCV desktop window
  server/          FastAPI app + static control panel (HTML/CSS/JS)
  config.py, hardware.py, metrics.py, overlay.py
scripts/
  hwcheck.py         GPU/driver/software/webcam check with recommendations
  benchmark.py       fps / latency / VRAM per mode and resolution
  make_backgrounds.py  generate anime background scenes
tests/             pytest suite (no GPU, camera or OBS needed)
config.yaml        every setting
setup.ps1, start.bat
```

## Development

```powershell
.\.venv\Scripts\python.exe -m pytest -q          # unit tests: no GPU, camera or OBS needed
.\.venv\Scripts\python.exe scripts\hwcheck.py    # environment check
.\.venv\Scripts\python.exe scripts\benchmark.py  # performance
```

## Roadmap

- TensorRT for ControlNet
- Smaller/distilled UNets for older GPUs
- Linux support verified end to end
- Per-preset negative prompts and LoRA styles

## Acknowledgements

[StreamDiffusion](https://github.com/cumulo-autumn/StreamDiffusion), [diffusers](https://github.com/huggingface/diffusers),
[TAESD](https://github.com/madebyollin/taesd), [MediaPipe](https://github.com/google-ai-edge/mediapipe),
[pyvirtualcam](https://github.com/letmaik/pyvirtualcam), [OBS Studio](https://obsproject.com), and the authors of the models listed above.

## License

MIT for this repository's code ([LICENSE](LICENSE)); models and third-party libraries under their own licenses (above).
