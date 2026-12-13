<div align="center">

# FPV Analog Upscaler

**GPU-Accelerated Hybrid AI Upscaler, 2-Stage RF Interference Filter, 2× FPS Interpolation & Video-Game Style Engine for Analog FPV DVR Footage**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#installation)
[![Windows DirectML](https://img.shields.io/badge/Windows-ONNX%20DirectML-0078D6?logo=windows&logoColor=white)](#hardware-compatibility)
[![GPU Hardware Encoding](https://img.shields.io/badge/HW%20Encode-AMD%20AMF%20%7C%20NVIDIA%20NVENC%20%7C%20Intel%20QSV-ED1C24)](#hardware-compatibility)
[![FFmpeg](https://img.shields.io/badge/FFmpeg-Streaming%20Pipe-007808?logo=ffmpeg&logoColor=white)](#pipeline-architecture)
[![FastAPI](https://img.shields.io/badge/Web%20GUI-FastAPI-009688?logo=fastapi&logoColor=white)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/x-actly/fpv-analog-upscaler?color=ef4444)](https://github.com/x-actly/fpv-analog-upscaler/releases/latest)

*Built and tuned specifically for 5.8 GHz analog Tiny Whoop & FPV DVR recordings (e.g. **BetaFPV Air65 / C03**, Skyzone, FatShark, EV800D) on Windows AMD GPUs — zero ROCm/WSL2 headaches, zero temporary PNG folders.*

<br />

<img src="docs/media/web_gui_overview.jpg" alt="FPV Analog Upscaler Web GUI with live Before/After split-screen on BetaFPV Air65 footage" width="100%" />

</div>

---

## Live Showcase — BetaFPV Air65 Indoor Flight

All three demos below were rendered directly from a **640×480 analog BetaFPV Air65 DVR recording** into **1920×1440 @ 120 fps** on an **AMD Radeon RX 7800 XT** using DirectML + AMD AMF hardware encoding:

| AI Balanced (Standard Upscaling) | Zelda / Ghibli Mode (`AnimeGANv3 Hayao`) | Borderlands / Cel-Shading Mode |
| :---: | :---: | :---: |
| ![AI Balanced Upscaling Demo](docs/media/demo_normal.gif) | ![Zelda Ghibli Mode Demo](docs/media/demo_zelda.gif) | ![Borderlands Cel-Shading Demo](docs/media/demo_borderlands.gif) |
| Crisp 1440p detail + OSD-friendly blend + RF cleanup | Painterly Studio Ghibli / Breath of the Wild game look | Flicker-free cel-shading + bold comic ink outlines |

<details>
<summary><b>Click to inspect 1:1 HD still frames (full color fidelity vs. 128-color GIF)</b></summary>

| AI Balanced (1440p) | Zelda / Ghibli Mode (1440p) | Borderlands Mode (1440p) |
| :---: | :---: | :---: |
| ![AI Balanced Still](docs/media/still_normal.jpg) | ![Zelda Mode Still](docs/media/still_zelda.jpg) | ![Borderlands Mode Still](docs/media/still_borderlands.jpg) |

</details>

---

## Key Features

### 1. Three Purpose-Built FPV Presets
* **Clean Retro FPV (`retro-clean`)** — Pure FFmpeg analog pipeline (`atadenoise` + Lanczos + AMD FidelityFX `cas` sharpening + subtle anti-banding grain). Zero AI flicker, razor-sharp Betaflight OSD, blazing fast.
* **AI Balanced (`fpv-balanced`, recommended)** — 2-stage AI RF interference removal + DirectML GPU Super-Resolution blended with **32% clean original signal** so the Betaflight OSD stays readable and fast maneuvers stay natural.
* **AI Max Detail (`ai-max`)** — Stronger RF denoising + 92% AI detail reconstruction + **4K (2160p) AV1 / HEVC hardware export** to trigger YouTube's high-bitrate VP9/AV1 codecs.

### 2. 2-Stage AI RF Interference Filter (5.8 GHz Multipath & Snow)
* **Stage 1 — Glitch & Tear-Bar Repair (`RIFE 4.9` ONNX on DirectML):** Automatically detects 1–4 frame static flashes / dropouts and localized horizontal multipath tear bars using temporal row-wise frequency analysis (ignoring normal camera movement and static OSD text). Replaces full dropouts via RIFE AI interpolation and seamlessly patches only the glitched horizontal bands.
* **Stage 2 — 5-Frame Temporal AI Denoiser (`FastDVDnet` ONNX on DirectML):** Uses a 5-frame sliding window (`t-2` to `t+2`) with adjustable noise `sigma` (`5–50`) to strip persistent analog snow and chroma banding *before* upscaling — drastically reducing AI temporal flicker.

### 3. Game-Style Engine, 2× FPS Boost & Customizable Motion-Reactive HUDs
Turn any whoop flight into a playable-looking video game clip:
* **7 Visual Game Styles:**
  * `borderlands` — Flicker-free cel-shading + multi-scale dark comic ink outlines
  * `anime_shinkai` — Official `AnimeGANv3 Shinkai` (vivid cel-shaded anime game lighting)
  * `anime_hayao` — Official `AnimeGANv3 Hayao` (painterly Zelda / Studio Ghibli world)
  * `bodycam` — Tactical *Bodycam / Unrecord* look (fisheye barrel warp, cool grade, highlight clipping/bloom, vignette & blinking `REC ●` timestamp)
  * `cyberpunk` — Synthwave neon look (glowing cyan/magenta neon edges, deep violet-teal shadows & bloom)
  * `ps2_arcade` — Highlight bloom, edge chromatic aberration, arcade grading & fine scanlines
  * `pixel_retro` — Bayer 4×4 ordered dithering + crisp nearest-neighbor 16-bit / PS1 pixel art
* **2× FPS Interpolation (`RIFE 4.9`):** Smoothly doubles frame rate (`30 → 60 fps` or `60 → 120 fps`) on the GPU.
* **Customizable Motion-Reactive Game HUDs:** `arcade`, `scifi`, and `retro` HUDs with custom **Pilot Callsign** and individual toggles (`Crosshair`, `Speed / Score`, `Timer / REC`) so nothing clashes with your Betaflight OSD.

### 4. Interactive Web GUI, Batch Queue, 9:16 Vertical & Audio Tools
* **Live Source Player & Visual In/Out Trimming:** Scrub your original DVR clip directly in the browser, cut off startup/crash static with **Set Trim In / Out**, or jump straight to any timestamp for your **5-second Before/After split-screen preview**.
* **Batch Render Queue & Custom Presets:** Drop multiple MP4s at once (or queue clips with different settings) for unattended overnight rendering, and save your favorite combinations as reusable custom presets (`user_presets.json`).
* **Social-Media 9:16 Vertical Export:** Export crisp 1080×1920 / 1440×2560 Shorts, Reels & TikToks with either a **Gaussian-blurred background** (`vertical_9_16_blur`) or centered full-bleed crop (`vertical_9_16_crop`).
* **Audio Cleanup & Background Music:** Keep original audio, mute, strip VTX hum/hiss (`denoise`), or mux an **MP3/WAV background music track** with volume control and automatic fade-in/fade-out.
* **Zero-Temp-PNG Pipe & AMD AMF Hardware Export:** Frames stream directly from FFmpeg → DirectML GPU → FFmpeg (`hevc_amf`, `av1_amf`, `h264_amf`, with automatic CPU fallback).

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Analog DVR MP4<br/>(640x480 / 720x480)"] --> B["FFmpeg Decode & Pre-Filter<br/>(bwdif Deinterlace, Color Lift)"]
    B --> C["Stage 1: RF Glitch Repair<br/>(RIFE 4.9 DirectML)"]
    C --> D["Stage 2: 5-Frame AI Denoise<br/>(FastDVDnet DirectML)"]
    D --> E["Optional 2x FPS Boost<br/>(RIFE 4.9 DirectML)"]
    E --> F["Game Style + AI Upscale<br/>(AnimeGANv3 / Real-ESRGAN)"]
    F --> G["OSD Blend, Post-FX & Game HUD<br/>(OpenCV + AMD CAS + Grain)"]
    G --> H["Hardware Export MP4<br/>(AMD AMF HEVC / AV1 / H.264)"]
```

---

## ONNX Models & RX 7800 XT Benchmarks

All models run natively on Windows via **`onnxruntime-directml`** and download automatically on first use (or via one click in the Web GUI):

| Model ID | Category | Size | Measured Speed (RX 7800 XT @ 480p) | Purpose |
| :--- | :--- | :---: | :---: | :--- |
| `realesr-general-x4v3` | Upscaler (4× Compact) | 4.9 MB | ~11.3 fps raw / ~6 fps full pipe | Fast, clean all-round FPV upscaling |
| `real-esrgan-x2` | Upscaler (2× RRDB) | 67 MB | Medium | Most natural 1080p/1440p detail & OSD preservation |
| `real-esrgan-x4` | Upscaler (4× RRDB) | 67 MB | Slower | Heavy 4K texture reconstruction |
| `rife-4.9` | RF Glitch & 2× FPS | 21.5 MB | **~53 fps** | 1–4 frame RF dropout repair, tear-bar patching & 2× FPS |
| `fastdvdnet` | 5-Frame RF Denoiser | 10.0 MB | **~35 fps** | Temporal 5-frame RF snow removal (97.7% noise drop) |
| `animeganv3-shinkai` | Game Style | 4.2 MB | **~39 fps** | Vivid cel-shaded anime game style |
| `animeganv3-hayao` | Game Style | 4.2 MB | **~39 fps** | Painterly Zelda / Studio Ghibli game style |

> **Custom ONNX Models:** Drop any custom super-resolution `.onnx` file into the `models/` folder — it is automatically discovered and selectable in both the Web GUI and CLI.

---

## Installation

### Option A: Portable Windows ZIP (Recommended — Zero Setup!)
No Python or FFmpeg installation required:
1. Download **`fpv-analog-upscaler-v1.1.0-win64-portable.zip`** from the [**Latest GitHub Release**](https://github.com/x-actly/fpv-analog-upscaler/releases/latest).
2. Extract the ZIP anywhere (e.g. `D:\Tools\fpv-analog-upscaler\`).
3. Double-click **`start_gui.bat`** — the Web GUI opens automatically at **http://127.0.0.1:8765**.

*(ONNX AI models are downloaded automatically on first use into `models/`.)*

### Option B: From Source (Git Clone + 1-Click `install.bat`)

#### Prerequisites
* **Windows 10 / 11** with any DirectX 12 GPU (tested on **AMD Radeon RX 7800 XT 16 GB**; DirectML also supports AMD RX 6000/7000/9000, NVIDIA GTX/RTX, and Intel Arc)
* **Python 3.10 – 3.12**
* **FFmpeg & FFprobe** on `PATH` or placed in `bin/` (GPL build with `--enable-amf` recommended)

#### Setup

```powershell
git clone https://github.com/x-actly/fpv-analog-upscaler.git
cd fpv-analog-upscaler

# Option 1: Double-click install.bat (creates .venv, installs DirectML deps, checks FFmpeg)
.\install.bat

# Option 2: Manual setup
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\fpv-analog-upscaler.exe check
```

---

## Quick Start

### Option 1: Local Web GUI (Recommended)
Double-click **`start_gui.bat`** or launch from PowerShell:

```powershell
.venv\Scripts\fpv-analog-upscaler.exe gui
```

Open **http://127.0.0.1:8765** in your browser. Drag & drop an MP4 (or paste a local file path to avoid copying), pick a preset, test a **5-second Before/After preview**, and export to `output/`.

<p align="center">
  <img src="docs/media/web_gui_tuning.png" alt="Export and Fine-Tuning Panel" width="420" />
</p>

### Option 2: Command-Line Interface (CLI)

```powershell
# Inspect analog DVR metadata (resolution, FPS, interlacing, aspect ratio)
fpv-analog-upscaler probe "D:\FPV\Air65\flight.mp4"

# Render a 5-second Before/After preview starting at 15s
fpv-analog-upscaler preview "D:\FPV\Air65\flight.mp4" --preset fpv-balanced --start 15

# Full 1440p upscale with AI RF Glitch Repair + FastDVDnet + AMD AMF HEVC
fpv-analog-upscaler upscale "D:\FPV\Air65\flight.mp4" --preset fpv-balanced --resolution 1440p --encoder hevc_amf

# 4K YouTube pillarbox export (16:9 canvas) with AMD AMF AV1
fpv-analog-upscaler upscale "D:\FPV\Air65\flight.mp4" --preset ai-max --resolution 4k --aspect pillarbox_16_9 --encoder av1_amf

# Zelda / Ghibli Game Style + 2x FPS Boost (60/120fps) + Arcade HUD
fpv-analog-upscaler upscale "D:\FPV\Air65\flight.mp4" --preset fpv-balanced --game-style anime_hayao --fps-boost --game-hud arcade

# Borderlands Cel-Shading (zero flicker)
fpv-analog-upscaler upscale "D:\FPV\Air65\flight.mp4" --preset fpv-balanced --game-style borderlands --game-intensity 0.85

# List installed & downloadable ONNX models
fpv-analog-upscaler models
```

---

## Hardware Compatibility

| GPU Vendor (Windows 10 / 11) | AI Upscaling / RF Filter / Game Styles | Hardware Video Encoding |
| :--- | :--- | :--- |
| **AMD Radeon (RX 5000 / 6000 / 7000 / 9000)** | Native DirectML (`onnxruntime-directml`) | **AMD AMF** (`hevc_amf`, `av1_amf` on RX 7000+, `h264_amf`) |
| **NVIDIA GeForce (GTX 10/16 & RTX 20/30/40/50)** | Native DirectML (`onnxruntime-directml`) | **NVIDIA NVENC** (`hevc_nvenc`, `av1_nvenc` on RTX 40+, `h264_nvenc`) |
| **Intel Arc (A/B-Series) & Iris Xe / Core Ultra** | Native DirectML (`onnxruntime-directml`) | **Intel QuickSync QSV** (`hevc_qsv`, `av1_qsv`, `h264_qsv`) |
| **CPU Only (No DX12 GPU)** | Automatic CPU fallback | Automatic CPU (`libx265` / `libx264`) |

> Built-in presets use **`auto_hevc`** / **`auto_av1`**, automatically selecting the fastest verified hardware encoder on your system. Multi-GPU rigs can select the target DirectML GPU (`GPU 0 / 1 / 2`) in Fine-Tuning.

---

## Project Structure

```text
fpv-analog-upscaler/
├── analog_upscaler/
│   ├── config.py        # Paths, FFmpeg/FFprobe discovery & hardware capability check
│   ├── probe.py         # FFprobe DVR video metadata inspection
│   ├── presets.py       # Tuned FPV presets & aspect-ratio / resolution math
│   ├── models.py        # ONNX model registry, custom model discovery & downloader
│   ├── rf_filter.py     # Stage 1 RIFE glitch/tear-bar repair & Stage 2 FastDVDnet denoiser
│   ├── game_style.py    # Borderlands, AnimeGANv3, PS2 Arcade, Pixel-Art & motion-reactive HUDs
│   ├── upscaler.py      # DirectML ONNX super-resolution engine with seamless tiling
│   ├── pipeline.py      # Zero-temp-PNG FFmpeg <-> DirectML streaming & 5s preview engine
│   ├── cli.py           # Rich Click CLI
│   └── web/
│       ├── server.py    # FastAPI backend with SSE live progress streaming
│       └── static/      # Single-page dark-mode Web GUI with synchronized A/B video slider
├── docs/media/          # Showcase GIFs, HD stills & Web GUI screenshots
├── start_gui.bat        # One-click Windows Web GUI launcher
└── pyproject.toml
```

---

## Credits & Upstream Models
* [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (`realesr-general-x4v3`, `RealESRGAN_x2plus`, `RealESRGAN_x4plus`)
* [Practical-RIFE](https://github.com/hzwer/Practical-RIFE) (`RIFE 4.9` ONNX)
* [FastDVDnet](https://github.com/m-tassano/fastdvdnet) (5-Frame Temporal Video Denoiser ONNX)
* [AnimeGANv3](https://github.com/TachibanaYoshino/AnimeGANv3) (`AnimeGANv3_Shinkai_37`, `AnimeGANv3_Hayao_36`)
* [ONNX Runtime DirectML](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html) & [FFmpeg](https://ffmpeg.org/)
