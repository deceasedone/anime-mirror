# Anime Mirror setup for Windows. Run from the project folder in PowerShell:
#     .\setup.ps1                 (everything, including TensorRT)
#     .\setup.ps1 -SkipTensorRT   (skip the ~2.2 GB TensorRT download; runs about half as fast)
# Needs: an NVIDIA GPU + driver, Python 3.10 (py -3.10 must work), Git. Downloads ~6-8 GB.
# If scripts are blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
param([switch]$SkipTensorRT)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Step($text) { Write-Host "`n==> $text" -ForegroundColor Cyan }
function Run($exe, [string[]]$argv) {
    & $exe @argv
    if ($LASTEXITCODE -ne 0) { throw "Failed: $exe $($argv -join ' ')" }
}

Step "Checking prerequisites"
try { $pyver = & py -3.10 -c "import sys; print(sys.version.split()[0])" } catch { $pyver = $null }
if (-not $pyver) { throw "Python 3.10 not found. Install it from https://www.python.org/downloads/release/python-31011/ (tick 'py launcher')." }
Write-Host "Python $pyver"
if (-not (Get-Command git -ErrorAction SilentlyContinue)) { throw "Git not found. Install it from https://git-scm.com/download/win" }
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { throw "nvidia-smi not found: install the latest NVIDIA driver first." }

Step "Creating the virtual environment (.venv)"
if (-not (Test-Path ".venv\Scripts\python.exe")) { Run "py" @("-3.10", "-m", "venv", ".venv") }
$py = ".\.venv\Scripts\python.exe"
Run $py @("-m", "pip", "install", "--upgrade", "pip")

Step "Installing PyTorch 2.1 + xformers (CUDA 12.1), ~2.5 GB"
Run $py @("-m", "pip", "install", "torch==2.1.0", "torchvision==0.16.0", "xformers==0.0.22.post7",
          "--index-url", "https://download.pytorch.org/whl/cu121")

Step "Installing Anime Mirror requirements"
if ((& $py -m pip list 2>$null) -match "^opencv-python ") { Run $py @("-m", "pip", "uninstall", "-y", "opencv-python") }
Run $py @("-m", "pip", "install", "-r", "requirements.txt")

if (-not $SkipTensorRT) {
    Step "Installing TensorRT 10 (~2.2 GB)"
    Run $py @("-m", "pip", "install", "tensorrt-cu12==10.16.1.11", "polygraphy==0.53.6", "onnx-graphsurgeon==0.5.8",
              "cuda-python>=12.1,<13", "--extra-index-url", "https://pypi.nvidia.com")
}
Run $py @("-m", "pip", "cache", "purge")

Step "Hardware check"
& $py scripts/hwcheck.py --no-camera

Write-Host "`nSetup done. Next:" -ForegroundColor Green
Write-Host "  1. Install OBS Studio for the virtual camera: https://obsproject.com/download"
Write-Host "  2. Download models + build engines (once, 20-40 min):  .\.venv\Scripts\python.exe -m anime_mirror --prebuild"
Write-Host "  3. Generate background scenes (optional, ~1 min):      .\.venv\Scripts\python.exe scripts\make_backgrounds.py"
Write-Host "  4. Start:  double-click start.bat  (or .\.venv\Scripts\python.exe -m anime_mirror)"
