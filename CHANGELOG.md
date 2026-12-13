# Changelog

All notable changes to **FPV Analog Upscaler** are documented in this file.

## [1.1.1] - 2026-12-13

### Added
- **Instant Cursor-Following Hover Tooltips:** Added rich descriptions at the mouse cursor position for all 35 Web GUI settings and workflow buttons (RF Interference Filter, Game Styles, HUD, 2× FPS Boost, Output/Audio, Fine-Tuning, Trim, Slow-Mo, Presets, and Batch Queue) with viewport edge-clamping and subtle `?` indicator badges.

### Improved
- **3.5× Faster Cyberpunk Game Style:** Vectorized `apply_cyberpunk_post` using quarter-resolution neon edge glow + bloom and OpenCV C++ SIMD color grading (`cv2.transform` / `cv2.add`), boosting 1440p Cyberpunk rendering from ~2.1 fps to 7–15+ fps.

### Fixed
- **AMD AMF Preview Hangs & Pipe Deadlocks:** Eliminated 13% stall / 60s timeout hangs during back-to-back 1440p 60 fps previews by encoding short 5-second browser previews with fast `libx264 -preset veryfast`, switching full-render `h264_amf` from `qvbr` to stable `cqp`, adding `-async_depth 4` and `-max_muxing_queue_size 4096`, redirecting FFmpeg `stdout` to `DEVNULL`, and making `post_queue.put()` non-blocking with cancellation & encoder health checks.

## [1.1.0] - 2026-12-13

### Added
- **Full Cross-Vendor Hardware Video Encoding:** Added native **NVIDIA NVENC** (`hevc_nvenc`, `av1_nvenc`, `h264_nvenc`) and **Intel QuickSync QSV** (`hevc_qsv`, `av1_qsv`, `h264_qsv`) alongside **AMD AMF** (`hevc_amf`, `av1_amf`, `h264_amf`).
- **Smart Auto-Detect Hardware Encoders (`auto_hevc`, `auto_av1`, `auto_h264`):** Built-in presets now automatically pick the best verified hardware encoder for whichever AMD, NVIDIA, or Intel GPU is installed, falling back cleanly to CPU (`libx265`/`libx264`) if needed.
- **DirectML GPU Device Selector** in Web GUI Fine-Tuning for multi-GPU Windows systems.
- **Dynamic GPU Vendor Badges** in the Web GUI header and unified multi-vendor output in `fpv-analog-upscaler check`.

## [1.0.0] - 2026-12-13

### Added
- **Portable Windows x64 Release (`fpv-analog-upscaler-v1.0.0-win64-portable.zip`)** with embedded Python 3.12, DirectML ONNX Runtime, and bundled FFmpeg/FFprobe — extract and double-click `start_gui.bat` with zero prerequisites.
- **One-Click Source Installer (`install.bat`)** for git clones (auto-creates `.venv`, installs dependencies, and checks FFmpeg).
- **Local `bin/ffmpeg.exe` & `bin/ffprobe.exe` Discovery** in `config.py` ahead of system `PATH`.
- **MIT License**, **GitHub Actions CI** (`.github/workflows/ci.yml`), and **Portable Build Script** (`scripts/build_portable.ps1`).

## [0.3.0] - 2026-12-13

### Added
- **Live Source Video Player & Visual In/Out Trimming** (`Set Trim In`, `Set Trim Out`, `Reset Trim`, `Use as 5s Preview Start`).
- **Batch Render Queue** with multi-file drag-and-drop, live SSE progress bars (frames, FPS, ETA), and auto-reconnect.
- **Custom User Presets** saved locally to `user_presets.json` with one-click load and delete.
- **Social-Media 9:16 Vertical Export** (`vertical_9_16_blur` with Gaussian blurred background, and `vertical_9_16_crop`).
- **Audio Tools & Background Music Overlay** (`keep`, `mute`, `denoise` VTX hum filter, and `music` MP3/WAV muxing with volume & fade in/out).
- **New Game Styles:** `bodycam` (fisheye barrel warp, cool tactical grade, highlight bloom, blinking `REC` timestamp) and `cyberpunk` (glowing cyan/magenta neon edges & synthwave grade).
- **Customizable Game HUDs:** Custom Pilot Callsign + individual toggles for Crosshair, Speed/Score, and Timer/REC.

## [0.2.0] - 2026-12-13

### Added
- Full English UI, CLI, and GitHub showcase README (`fpv-analog-upscaler`).
- **2-Stage AI RF Interference Filter:** `RIFE 4.9` (1–4 frame dropout & horizontal tear-bar repair) + `FastDVDnet` (5-frame temporal AI denoiser).
- **Game-Style Engine & 2× FPS Boost:** `borderlands`, `anime_shinkai`, `anime_hayao`, `ps2_arcade`, `pixel_retro`, `RIFE` 2× FPS interpolation, and motion-reactive HUDs (`arcade`, `scifi`, `retro`).

## [0.1.0] - 2026-12-13

### Added
- Initial DirectML GPU (`onnxruntime-directml`) + AMD AMF (`hevc_amf`, `av1_amf`, `h264_amf`) zero-temp-PNG streaming upscaling pipeline.
- Three FPV presets (`Clean Retro FPV`, `AI Balanced`, `AI Max Detail`), local FastAPI Web GUI with synchronized 5-second Before/After split-screen slider, and Rich CLI.
