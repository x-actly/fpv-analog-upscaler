"""Zero-temp-file FFmpeg + DirectML streaming video upscaling, AI RF filtering, Game Styles, 9:16 vertical, audio/music, and 5s preview pipeline."""

from __future__ import annotations

import datetime
import queue
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Tuple

import cv2
import numpy as np

from .config import HardwareInfo, detect_hardware, find_ffmpeg
from .game_style import (
    AnimeGANStyleEngine,
    GameHudRenderer,
    apply_anime_outlines,
    apply_bodycam_post,
    apply_borderlands_pre,
    apply_cyberpunk_post,
    apply_pixel_retro_post,
    apply_ps2_arcade_post,
)
from .models import download_model, get_model_spec
from .presets import UpscaleSettings, compute_output_dimensions
from .probe import VideoInfo, probe_video
from .rf_filter import RFInterferenceProcessor, RifeInterpolator
from .upscaler import DirectMLUpscaler


@dataclass
class ProgressUpdate:
    stage: str  # "init" | "downloading_model" | "upscaling" | "encoding" | "done" | "error" | "cancelled"
    percent: float
    frame: int
    total_frames: int
    fps: float
    eta_seconds: Optional[float]
    message: str


@dataclass
class RenderResult:
    output_path: Path
    width: int
    height: int
    encoder_used: str
    elapsed_seconds: float
    avg_fps: float
    frames_processed: int
    used_directml: bool
    rf_dropouts_repaired: int = 0
    rf_bands_repaired: int = 0
    used_rife: bool = False
    used_fastdvdnet: bool = False
    output_fps: float = 0.0
    game_style: str = "none"


@dataclass
class PreviewResult:
    original_path: Path
    upscaled_path: Path
    side_by_side_path: Optional[Path]
    width: int
    height: int
    start_seconds: float
    duration_seconds: float
    elapsed_seconds: float
    encoder_used: str
    used_directml: bool
    rf_dropouts_repaired: int = 0
    rf_bands_repaired: int = 0
    used_rife: bool = False
    used_fastdvdnet: bool = False
    output_fps: float = 0.0
    game_style: str = "none"


def _drain_stream(stream, collector: List[str]) -> None:
    try:
        for line in iter(stream.readline, b""):
            text = line.decode("utf-8", errors="replace").rstrip()
            if text:
                collector.append(text)
                if len(collector) > 200:
                    del collector[:50]
    except Exception:
        pass


def resolve_encoder(requested: str, hw: HardwareInfo) -> str:
    """Resolve requested encoder (Auto or vendor-specific AMD/NVIDIA/Intel) to a working encoder."""
    if requested == "auto_hevc":
        return hw.best_encoder_for_codec("hevc")
    if requested == "auto_av1":
        return hw.best_encoder_for_codec("av1")
    if requested == "auto_h264":
        return hw.best_encoder_for_codec("h264")

    verified = hw.hw_encoders_verified
    if requested in verified:
        if verified[requested]:
            return requested
        # Clean fallback to any verified hardware encoder for the same codec, then CPU
        if requested.startswith("av1_"):
            return hw.best_encoder_for_codec("av1")
        if requested.startswith("hevc_"):
            return hw.best_encoder_for_codec("hevc")
        if requested.startswith("h264_"):
            return hw.best_encoder_for_codec("h264")
    if requested.endswith(("_amf", "_nvenc", "_qsv")):
        if requested.startswith("av1_"):
            return hw.best_encoder_for_codec("av1")
        if requested.startswith("hevc_"):
            return hw.best_encoder_for_codec("hevc")
        return hw.best_encoder_for_codec("h264")
    return requested


def build_encoder_args(encoder: str, quality: str) -> List[str]:
    """Build verified FFmpeg encoding arguments for AMD AMF, NVIDIA NVENC, Intel QSV, or CPU."""
    # --- AMD AMF (VCN) ---
    if encoder == "hevc_amf":
        qvbr = {"archival": "16", "high": "20", "balanced": "25"}.get(quality, "20")
        return [
            "-c:v", "hevc_amf",
            "-usage", "transcoding",
            "-quality", "quality",
            "-rc", "qvbr",
            "-qvbr_quality_level", qvbr,
            "-async_depth", "4",
            "-high_motion_quality_boost_enable", "true",
            "-tag:v", "hvc1",
        ]

    if encoder == "av1_amf":
        qvbr = {"archival": "18", "high": "23", "balanced": "28"}.get(quality, "23")
        return [
            "-c:v", "av1_amf",
            "-quality", "quality",
            "-rc", "qvbr",
            "-qvbr_quality_level", qvbr,
            "-async_depth", "4",
            "-high_motion_quality_boost_enable", "true",
        ]

    if encoder == "h264_amf":
        qvbr = {"archival": "16", "high": "20", "balanced": "24"}.get(quality, "20")
        return [
            "-c:v", "h264_amf",
            "-usage", "transcoding",
            "-quality", "quality",
            "-rc", "qvbr",
            "-qvbr_quality_level", qvbr,
            "-async_depth", "4",
            "-profile:v", "high",
        ]

    # --- NVIDIA NVENC ---
    if encoder == "hevc_nvenc":
        cq = {"archival": "16", "high": "20", "balanced": "25"}.get(quality, "20")
        return [
            "-c:v", "hevc_nvenc",
            "-preset", "p6",
            "-rc", "vbr",
            "-cq", cq,
            "-b:v", "0",
            "-spatial-aq", "1",
            "-tag:v", "hvc1",
        ]

    if encoder == "av1_nvenc":
        cq = {"archival": "18", "high": "24", "balanced": "30"}.get(quality, "24")
        return [
            "-c:v", "av1_nvenc",
            "-preset", "p6",
            "-rc", "vbr",
            "-cq", cq,
            "-b:v", "0",
            "-spatial-aq", "1",
        ]

    if encoder == "h264_nvenc":
        cq = {"archival": "16", "high": "20", "balanced": "24"}.get(quality, "20")
        return [
            "-c:v", "h264_nvenc",
            "-preset", "p6",
            "-rc", "vbr",
            "-cq", cq,
            "-b:v", "0",
            "-spatial-aq", "1",
            "-profile:v", "high",
        ]

    # --- Intel QuickSync (QSV) ---
    if encoder == "hevc_qsv":
        gq = {"archival": "16", "high": "20", "balanced": "25"}.get(quality, "20")
        return [
            "-c:v", "hevc_qsv",
            "-preset", "medium",
            "-global_quality", gq,
            "-tag:v", "hvc1",
        ]

    if encoder == "av1_qsv":
        gq = {"archival": "18", "high": "24", "balanced": "30"}.get(quality, "24")
        return [
            "-c:v", "av1_qsv",
            "-preset", "medium",
            "-global_quality", gq,
        ]

    if encoder == "h264_qsv":
        gq = {"archival": "16", "high": "20", "balanced": "24"}.get(quality, "20")
        return [
            "-c:v", "h264_qsv",
            "-preset", "medium",
            "-global_quality", gq,
            "-profile:v", "high",
        ]

    # --- Software CPU Encoders ---
    if encoder == "libx265":
        crf = {"archival": "15", "high": "19", "balanced": "23"}.get(quality, "19")
        return ["-c:v", "libx265", "-preset", "medium", "-crf", crf, "-tag:v", "hvc1"]

    crf = {"archival": "15", "high": "18", "balanced": "22"}.get(quality, "18")
    return ["-c:v", "libx264", "-preset", "medium", "-crf", crf]


def build_pre_filters(info: VideoInfo, settings: UpscaleSettings, hw: HardwareInfo) -> List[str]:
    """Build analog-FPV preprocessing filter list (deinterlace, classic RF denoise, color lift)."""
    filters: List[str] = []

    if settings.deinterlace == "bob_60fps":
        filters.append("bwdif=mode=send_field:parity=auto:deint=all")
    elif settings.deinterlace == "on" or (settings.deinterlace == "auto" and info.is_interlaced):
        filters.append("bwdif=mode=send_frame:parity=auto:deint=all")

    if settings.denoise != "off" and not settings.ai_denoise:
        if hw.has_atadenoise:
            if settings.denoise == "light":
                filters.append("atadenoise=0a=0.015:0b=0.03:1a=0.02:1b=0.04:2a=0.02:2b=0.04:s=7")
            elif settings.denoise == "medium":
                filters.append("atadenoise=0a=0.025:0b=0.05:1a=0.035:1b=0.07:2a=0.035:2b=0.07:s=9")
                filters.append("hqdn3d=1.2:1.5:2.0:2.5")
            else:
                filters.append("atadenoise=0a=0.04:0b=0.08:1a=0.05:1b=0.10:2a=0.05:2b=0.10:s=11")
                filters.append("hqdn3d=2.2:2.5:3.5:4.0")
        else:
            lvl = {"light": "1.2:1.5:2.0:2.5", "medium": "2.0:2.5:3.5:4.0", "strong": "3.5:4.0:5.0:6.0"}[
                settings.denoise
            ]
            filters.append(f"hqdn3d={lvl}")

    if settings.color_boost:
        filters.append("eq=contrast=1.05:saturation=1.10:gamma=0.98")

    return filters


def build_post_filters(settings: UpscaleSettings, hw: HardwareInfo, encoder: str = "") -> List[str]:
    """Build post-upscale filter list (AMD FidelityFX CAS sharpening, subtle film grain, pix_fmt)."""
    filters: List[str] = []

    if settings.sharpen > 0.005:
        if hw.has_cas:
            filters.append(f"cas=strength={settings.sharpen:.2f}")
        else:
            amt = round(settings.sharpen * 1.2, 2)
            filters.append(f"unsharp=5:5:{amt}:5:5:0.0")

    if settings.grain > 0:
        filters.append(f"noise=alls={settings.grain}:allf=t+u")

    filters.append("format=nv12" if encoder.endswith("_qsv") else "format=yuv420p")
    return filters


def _compute_time_window(info: VideoInfo, settings: UpscaleSettings) -> Tuple[Optional[float], Optional[float], float]:
    """Compute (start_sec, duration_sec, effective_duration) honoring preview or In/Out trim."""
    if settings.preview_duration is not None:
        start = max(0.0, min(settings.preview_start or 0.0, max(0.0, info.duration - 0.5))) if info.duration > 0 else (settings.preview_start or 0.0)
        eff = min(settings.preview_duration, max(0.2, info.duration - start)) if info.duration > 0 else settings.preview_duration
        return start, eff, eff

    if settings.trim_start is not None or settings.trim_end is not None:
        start = max(0.0, settings.trim_start or 0.0)
        end = settings.trim_end if settings.trim_end is not None else info.duration
        if info.duration > 0:
            end = min(end, info.duration)
        if end <= start + 0.1:
            raise ValueError(f"Invalid trim range: start ({start:.1f}s) must be earlier than end ({end:.1f}s).")
        dur = end - start
        return start, dur, dur

    return None, None, info.duration


def _compute_expected_frames(info: VideoInfo, settings: UpscaleSettings) -> Tuple[int, float, Optional[float], Optional[float], float]:
    out_fps = info.fps * 2.0 if settings.deinterlace == "bob_60fps" else info.fps
    if settings.fps_boost_2x:
        out_fps *= 2.0
    win_start, win_dur, eff_dur = _compute_time_window(info, settings)
    if eff_dur > 0:
        total = max(1, int(round(eff_dur * out_fps)))
    else:
        total = max(1, info.nb_frames * (2 if settings.fps_boost_2x else 1))
    return total, out_fps, win_start, win_dur, eff_dur


def _build_audio_inputs_and_args(
    in_path: Path,
    info: VideoInfo,
    settings: UpscaleSettings,
    win_start: Optional[float],
    win_dur: Optional[float],
    eff_dur: float,
    video_input_is_pipe: bool,
) -> Tuple[List[str], List[str]]:
    """Return (extra_input_args, output_audio_args) supporting keep, mute, denoise, and music."""
    mode = settings.audio_mode

    if mode == "mute":
        return [], ["-an"]

    if mode == "music" and settings.music_path and Path(settings.music_path).exists():
        extra_in = ["-stream_loop", "-1", "-i", str(Path(settings.music_path).resolve())]
        fade = min(float(settings.music_fade), max(0.0, eff_dur * 0.4)) if eff_dur > 0 else float(settings.music_fade)
        af_parts = [f"volume={settings.music_volume:.2f}"]
        if fade > 0.05:
            af_parts.append(f"afade=t=in:st=0:d={fade:.2f}")
            if eff_dur > fade * 1.2:
                fade_out_st = max(0.0, eff_dur - fade)
                af_parts.append(f"afade=t=out:st={fade_out_st:.2f}:d={fade:.2f}")
        audio_map = "1:a:0"
        out_args = [
            "-map", "0:v:0" if not video_input_is_pipe else "0:v:0",
            "-map", audio_map,
            "-af", ",".join(af_parts),
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
        ]
        return extra_in, out_args

    # Fallback / keep / denoise using source audio (if present)
    if not info.has_audio:
        return [], ["-an"]

    extra_in: List[str] = []
    if video_input_is_pipe:
        if win_start is not None:
            extra_in += ["-ss", f"{win_start:.3f}"]
        if win_dur is not None:
            extra_in += ["-t", f"{win_dur:.3f}"]
        extra_in += ["-i", str(in_path)]
        map_args = ["-map", "0:v:0", "-map", "1:a:0?"]
    else:
        map_args = []

    af_args = ["-af", "highpass=f=120,lowpass=f=7500,afftdn=nf=-22"] if mode == "denoise" else []
    shortest = ["-shortest"] if video_input_is_pipe else []
    return extra_in, [*map_args, *af_args, "-c:a", "aac", "-b:a", "192k", *shortest]


def _compose_vertical_blur(frame_rgb: np.ndarray, canvas_w: int, canvas_h: int) -> np.ndarray:
    """Place crisp content frame centered inside a 9:16 vertical canvas with a fast blurred BG."""
    content_h, content_w, _ = frame_rgb.shape
    # Fast 1/8-res zoomed blur background (~3ms at 1080x1920!)
    bg_small = cv2.resize(frame_rgb, (max(32, canvas_w // 8), max(48, canvas_h // 8)), interpolation=cv2.INTER_AREA)
    bg_small = cv2.GaussianBlur(bg_small, (0, 0), sigmaX=7.5)
    bg_small = np.clip(bg_small.astype(np.float32) * 0.48, 0, 255).astype(np.uint8)
    canvas = cv2.resize(bg_small, (canvas_w, canvas_h), interpolation=cv2.INTER_LINEAR)

    pad_y = max(0, (canvas_h - content_h) // 2)
    pad_x = max(0, (canvas_w - content_w) // 2)
    h_copy = min(content_h, canvas_h - pad_y)
    w_copy = min(content_w, canvas_w - pad_x)
    canvas[pad_y : pad_y + h_copy, pad_x : pad_x + w_copy] = frame_rgb[:h_copy, :w_copy]

    # Subtle separator hairlines above/below the sharp FPV frame
    if pad_y >= 2:
        canvas[pad_y - 2 : pad_y, :] = 20
    if pad_y + h_copy + 2 <= canvas_h:
        canvas[pad_y + h_copy : pad_y + h_copy + 2, :] = 20
    return canvas


def _center_crop_aspect(frame_rgb: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Center-crop frame_rgb to match target_w/target_h aspect ratio before resizing."""
    h, w, _ = frame_rgb.shape
    target_ar = target_w / max(1.0, float(target_h))
    cur_ar = w / max(1.0, float(h))
    if cur_ar > target_ar:
        new_w = max(2, int(round(h * target_ar)))
        x0 = max(0, (w - new_w) // 2)
        cropped = frame_rgb[:, x0 : x0 + new_w]
    else:
        new_h = max(2, int(round(w / target_ar)))
        y0 = max(0, (h - new_h) // 2)
        cropped = frame_rgb[y0 : y0 + new_h, :]
    interp = cv2.INTER_AREA if cropped.shape[0] > target_h else cv2.INTER_LANCZOS4
    return cv2.resize(cropped, (target_w, target_h), interpolation=interp)


def _ensure_model_installed(
    model_id: str,
    emit: Callable[[str, float, int, float, Optional[float], str], None],
) -> Path:
    spec = get_model_spec(model_id)
    if spec.installed:
        return spec.path
    emit("downloading_model", 0.0, 0, 0.0, None, f"Downloading AI model '{spec.name}'...")

    def dl_cb(done_b: int, total_b: int) -> None:
        pct = (done_b / total_b * 100.0) if total_b > 0 else 0.0
        mb_done = done_b / (1024 * 1024)
        mb_tot = total_b / (1024 * 1024)
        emit("downloading_model", pct, 0, 0.0, None, f"Downloading {spec.id}: {mb_done:.1f} / {mb_tot:.1f} MB")

    return download_model(spec.id, progress_cb=dl_cb)


def upscale_video(
    input_path: str | Path,
    output_path: str | Path,
    settings: UpscaleSettings,
    progress_cb: Optional[Callable[[ProgressUpdate], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    force_encoder: Optional[str] = None,
) -> RenderResult:
    """Upscale an MP4 video with optional RF filter, Game Styles, 2x FPS, 9:16 vertical, trim & audio."""
    in_path = Path(input_path).resolve()
    out_path = Path(output_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = find_ffmpeg()
    hw = detect_hardware(verify_amf=True)
    info = probe_video(in_path)

    content_w, content_h, canvas_w, canvas_h = compute_output_dimensions(
        info.width,
        info.height,
        settings.target_resolution,
        settings.aspect_mode,
        info.display_aspect_ratio,
    )
    total_frames, out_fps, win_start, win_dur, eff_dur = _compute_expected_frames(info, settings)
    encoder_used = resolve_encoder(force_encoder or settings.encoder, hw)

    def emit(stage: str, percent: float, frame: int, fps: float, eta: Optional[float], msg: str) -> None:
        if progress_cb:
            progress_cb(
                ProgressUpdate(
                    stage=stage,
                    percent=round(min(100.0, max(0.0, percent)), 1),
                    frame=frame,
                    total_frames=total_frames,
                    fps=round(fps, 2),
                    eta_seconds=round(eta, 1) if eta is not None else None,
                    message=msg,
                )
            )

    t0 = time.perf_counter()
    use_ai_sr = (
        settings.engine == "directml"
        and settings.ai_blend > 0.001
        and settings.game_style != "pixel_retro"
    )
    use_rf_filter = bool(settings.rf_glitch_repair or settings.ai_denoise)
    use_game_fx = bool(settings.game_style != "none" or settings.game_hud != "off" or settings.fps_boost_2x)
    is_vertical_blur = settings.aspect_mode == "vertical_9_16_blur"
    is_vertical_crop = settings.aspect_mode == "vertical_9_16_crop"

    # =========================================================================
    # PATH 1: Pure Single-Process FFmpeg (Retro-Clean without AI/Game stages)
    # =========================================================================
    if not use_ai_sr and not use_rf_filter and not use_game_fx:
        emit("upscaling", 0.0, 0, 0.0, None, f"Starting Clean Retro FPV ({canvas_w}×{canvas_h}, {encoder_used})...")

        pre_parts = build_pre_filters(info, settings, hw)
        post_parts = build_post_filters(settings, hw, encoder=encoder_used)

        cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
        if win_start is not None:
            cmd += ["-ss", f"{win_start:.3f}"]
        cmd += ["-i", str(in_path)]
        if win_dur is not None:
            cmd += ["-t", f"{win_dur:.3f}"]

        extra_audio_in, audio_out_args = _build_audio_inputs_and_args(
            in_path, info, settings, win_start, win_dur, eff_dur, video_input_is_pipe=False
        )
        cmd += extra_audio_in

        if is_vertical_blur:
            pre_chain = (",".join(pre_parts) + ",") if pre_parts else ""
            post_chain = "," + ",".join(post_parts) if post_parts else ""
            fc = (
                f"[0:v]{pre_chain}split=2[bg_src][fg_src];"
                f"[bg_src]scale={canvas_w}:{canvas_h}:force_original_aspect_ratio=increase,"
                f"crop={canvas_w}:{canvas_h},boxblur=24:4,eq=brightness=-0.22[bg];"
                f"[fg_src]scale={content_w}:{content_h}:flags=lanczos+accurate_rnd+full_chroma_int[fg];"
                f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1{post_chain}[vout]"
            )
            cmd += ["-filter_complex", fc]
            if extra_audio_in:
                # Audio args already have -map 0:v:0; replace with [vout]
                audio_out_args = [a if a != "0:v:0" else "[vout]" for a in audio_out_args]
            else:
                cmd += ["-map", "[vout]"]
                if settings.audio_mode != "mute" and info.has_audio:
                    cmd += ["-map", "0:a?"]
        else:
            vf_parts = list(pre_parts)
            if is_vertical_crop:
                vf_parts.append(
                    f"scale={canvas_w}:{canvas_h}:force_original_aspect_ratio=increase:flags=lanczos+accurate_rnd+full_chroma_int"
                )
                vf_parts.append(f"crop={canvas_w}:{canvas_h}")
            else:
                vf_parts.append(f"scale={content_w}:{content_h}:flags=lanczos+accurate_rnd+full_chroma_int")
                if canvas_w != content_w or canvas_h != content_h:
                    vf_parts.append(f"pad={canvas_w}:{canvas_h}:(ow-iw)/2:(oh-ih)/2:black")
            vf_parts.append("setsar=1")
            vf_parts.extend(post_parts)
            cmd += ["-vf", ",".join(vf_parts)]

        cmd += build_encoder_args(encoder_used, settings.quality)
        cmd += audio_out_args
        cmd += ["-movflags", "+faststart", "-progress", "pipe:1", str(out_path)]

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        err_lines: List[str] = []
        t_err = threading.Thread(target=_drain_stream, args=(proc.stderr, err_lines), daemon=True)
        t_err.start()

        frames_done = 0
        try:
            assert proc.stdout is not None
            for raw_line in iter(proc.stdout.readline, b""):
                if cancel_event and cancel_event.is_set():
                    proc.terminate()
                    proc.wait(timeout=5)
                    emit("cancelled", 0.0, frames_done, 0.0, None, "Cancelled.")
                    raise InterruptedError("Upscaling cancelled by user.")
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line.startswith("frame="):
                    val = line.split("=", 1)[1].strip()
                    if val.isdigit():
                        frames_done = int(val)
                        elapsed = max(0.01, time.perf_counter() - t0)
                        fps_now = frames_done / elapsed
                        pct = (frames_done / max(1, total_frames)) * 100.0
                        eta = (
                            (total_frames - frames_done) / fps_now
                            if fps_now > 0 and frames_done < total_frames
                            else 0.0
                        )
                        emit(
                            "upscaling",
                            min(99.5, pct),
                            frames_done,
                            fps_now,
                            eta,
                            f"Retro-Clean: Frame {frames_done}/{total_frames} ({fps_now:.1f} fps)",
                        )
            rc = proc.wait()
            t_err.join(timeout=2)
            if rc != 0:
                raise RuntimeError(f"FFmpeg error (exit code {rc}): {' | '.join(err_lines[-6:])}")
        finally:
            if proc.poll() is None:
                proc.kill()

        elapsed = time.perf_counter() - t0
        avg_fps = (frames_done or total_frames) / max(0.01, elapsed)
        emit("done", 100.0, frames_done or total_frames, avg_fps, 0.0, f"Done in {elapsed:.1f}s ({avg_fps:.1f} fps)")
        return RenderResult(
            output_path=out_path,
            width=canvas_w,
            height=canvas_h,
            encoder_used=encoder_used,
            elapsed_seconds=round(elapsed, 2),
            avg_fps=round(avg_fps, 2),
            frames_processed=frames_done or total_frames,
            used_directml=False,
            output_fps=round(out_fps, 2),
            game_style=settings.game_style,
        )

    # =========================================================================
    # PATH 2: DirectML GPU Streaming Pipeline (RF-Filter + 2x FPS + Game + SR)
    # =========================================================================
    rife_path: Optional[Path] = None
    fastdvd_path: Optional[Path] = None
    anime_path: Optional[Path] = None
    sr_path: Optional[Path] = None
    sr_spec = None

    if settings.rf_glitch_repair or settings.fps_boost_2x:
        rife_path = _ensure_model_installed("rife-4.9", emit)
    if settings.ai_denoise:
        fastdvd_path = _ensure_model_installed("fastdvdnet", emit)
    if settings.game_style == "anime_shinkai":
        anime_path = _ensure_model_installed("animeganv3-shinkai", emit)
    elif settings.game_style == "anime_hayao":
        anime_path = _ensure_model_installed("animeganv3-hayao", emit)
    if use_ai_sr:
        sr_spec = get_model_spec(settings.model_id)
        sr_path = _ensure_model_installed(sr_spec.id, emit)

    stage_tags: List[str] = []
    if settings.rf_glitch_repair:
        stage_tags.append("RIFE-Glitch")
    if settings.ai_denoise:
        stage_tags.append(f"FastDVDnet(σ={settings.ai_denoise_sigma})")
    if settings.fps_boost_2x:
        stage_tags.append(f"RIFE-{int(round(out_fps))}fps")
    if settings.game_style != "none":
        stage_tags.append(f"Game:{settings.game_style}")
    if use_ai_sr and sr_spec:
        stage_tags.append(sr_spec.id)
    elif settings.game_style == "pixel_retro":
        stage_tags.append("Pixel-Nearest")
    else:
        stage_tags.append("Lanczos")
    pipeline_tag = " + ".join(stage_tags)

    emit("init", 0.0, 0, 0.0, None, f"Initializing DirectML GPU ({pipeline_tag})...")

    rf_processor: Optional[RFInterferenceProcessor] = None
    if use_rf_filter:
        rf_processor = RFInterferenceProcessor(
            enable_glitch_repair=settings.rf_glitch_repair,
            glitch_sensitivity=settings.rf_glitch_sensitivity,
            max_dropout_frames=settings.rf_max_dropout,
            rife_model_path=rife_path if settings.rf_glitch_repair else None,
            enable_ai_denoise=settings.ai_denoise,
            ai_denoise_sigma=float(settings.ai_denoise_sigma),
            fastdvdnet_model_path=fastdvd_path,
            device_id=settings.dml_device_id,
        )

    fps_rife: Optional[RifeInterpolator] = None
    owns_fps_rife = False
    if settings.fps_boost_2x:
        if rf_processor is not None and rf_processor.rife is not None:
            fps_rife = rf_processor.rife
        elif rife_path is not None:
            fps_rife = RifeInterpolator(rife_path, device_id=settings.dml_device_id)
            owns_fps_rife = True

    anime_engine: Optional[AnimeGANStyleEngine] = None
    if anime_path is not None:
        anime_engine = AnimeGANStyleEngine(anime_path, device_id=settings.dml_device_id)

    hud_renderer: Optional[GameHudRenderer] = (
        GameHudRenderer(
            settings.game_hud,
            fps=out_fps,
            callsign=settings.game_hud_callsign,
            show_crosshair=settings.game_hud_crosshair,
            show_speed=settings.game_hud_speed,
            show_timer=settings.game_hud_timer,
        )
        if settings.game_hud != "off"
        else None
    )

    upscaler: Optional[DirectMLUpscaler] = None
    if use_ai_sr and sr_path is not None and sr_spec is not None:
        upscaler = DirectMLUpscaler(
            model_path=sr_path,
            device_id=settings.dml_device_id,
            tile_size=settings.tile_size,
            expected_scale=sr_spec.scale,
        )

    pre_filters = build_pre_filters(info, settings, hw)
    post_filters = build_post_filters(settings, hw, encoder=encoder_used)

    dec_cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
    if win_start is not None:
        dec_cmd += ["-ss", f"{win_start:.3f}"]
    dec_cmd += ["-i", str(in_path)]
    if win_dur is not None:
        dec_cmd += ["-t", f"{win_dur:.3f}"]
    if pre_filters:
        dec_cmd += ["-vf", ",".join(pre_filters)]
    dec_cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]

    enc_cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{canvas_w}x{canvas_h}",
        "-r", f"{out_fps:.4f}",
        "-i", "-",
    ]

    extra_audio_in, audio_out_args = _build_audio_inputs_and_args(
        in_path, info, settings, win_start, win_dur, eff_dur, video_input_is_pipe=True
    )
    enc_cmd += extra_audio_in
    if post_filters:
        enc_cmd += ["-vf", ",".join(post_filters)]
    enc_cmd += build_encoder_args(encoder_used, settings.quality)
    enc_cmd += audio_out_args
    enc_cmd += ["-max_muxing_queue_size", "4096", "-movflags", "+faststart", str(out_path)]

    dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=4 * 1024 * 1024)
    enc_proc = subprocess.Popen(
        enc_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        bufsize=16 * 1024 * 1024,
    )

    dec_err: List[str] = []
    enc_err: List[str] = []
    t_dec = threading.Thread(target=_drain_stream, args=(dec_proc.stderr, dec_err), daemon=True)
    t_enc = threading.Thread(target=_drain_stream, args=(enc_proc.stderr, enc_err), daemon=True)
    t_dec.start()
    t_enc.start()

    frame_bytes = info.width * info.height * 3
    blend = float(settings.ai_blend)
    need_pillarbox = (canvas_w != content_w or canvas_h != content_h) and not is_vertical_blur
    pad_x = (canvas_w - content_w) // 2
    pad_y = (canvas_h - content_h) // 2
    canvas_buf = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8) if need_pillarbox else None

    frames_done = 0
    t_loop = time.perf_counter()
    used_dml = bool(
        (upscaler and upscaler.using_directml)
        or (rf_processor and (rf_processor.stats.used_rife or rf_processor.stats.used_fastdvdnet))
        or (fps_rife and fps_rife.using_directml)
        or (anime_engine and anime_engine.using_directml)
    )

    game_style = settings.game_style
    game_intensity = float(settings.game_intensity)
    bodycam_base_dt = datetime.datetime.now()

    post_queue: "queue.Queue[Optional[Tuple[int, np.ndarray, Optional[np.ndarray]]]]" = queue.Queue(maxsize=4)
    writer_error: List[BaseException] = []

    def post_writer() -> None:
        assert enc_proc.stdin is not None
        try:
            while True:
                item = post_queue.get()
                if item is None:
                    break
                f_idx, clean_f, ai_f = item
                if game_style == "pixel_retro":
                    if is_vertical_crop:
                        cropped_src = _center_crop_aspect(clean_f, content_w, content_h)
                        final_content = apply_pixel_retro_post(cropped_src, content_w, content_h, intensity=game_intensity)
                    else:
                        final_content = apply_pixel_retro_post(clean_f, content_w, content_h, intensity=game_intensity)
                elif ai_f is not None:
                    if is_vertical_crop:
                        ai_resized = _center_crop_aspect(ai_f, content_w, content_h)
                    elif ai_f.shape[1] != content_w or ai_f.shape[0] != content_h:
                        ai_resized = cv2.resize(ai_f, (content_w, content_h), interpolation=cv2.INTER_LINEAR)
                    else:
                        ai_resized = ai_f

                    if blend < 0.995:
                        orig_resized = (
                            _center_crop_aspect(clean_f, content_w, content_h)
                            if is_vertical_crop
                            else cv2.resize(clean_f, (content_w, content_h), interpolation=cv2.INTER_CUBIC)
                        )
                        final_content = cv2.addWeighted(ai_resized, blend, orig_resized, 1.0 - blend, 0.0)
                    else:
                        final_content = ai_resized
                else:
                    final_content = (
                        _center_crop_aspect(clean_f, content_w, content_h)
                        if is_vertical_crop
                        else cv2.resize(clean_f, (content_w, content_h), interpolation=cv2.INTER_LANCZOS4)
                    )

                # High-res post-upscale Game-Style effects
                if game_style == "ps2_arcade":
                    final_content = apply_ps2_arcade_post(final_content, intensity=game_intensity)
                elif game_style == "cyberpunk":
                    final_content = apply_cyberpunk_post(final_content, intensity=game_intensity)
                elif game_style == "bodycam":
                    final_content = apply_bodycam_post(
                        final_content,
                        intensity=game_intensity,
                        frame_idx=f_idx,
                        fps=out_fps,
                        callsign=settings.game_hud_callsign,
                        show_stamp=settings.game_hud_timer,
                        base_time=bodycam_base_dt,
                    )

                if is_vertical_blur:
                    out_frame = _compose_vertical_blur(final_content, canvas_w, canvas_h)
                elif need_pillarbox and canvas_buf is not None:
                    canvas_buf[pad_y : pad_y + content_h, pad_x : pad_x + content_w] = final_content
                    out_frame = canvas_buf
                else:
                    out_frame = final_content

                if hud_renderer is not None:
                    out_frame = hud_renderer.draw(out_frame)

                enc_proc.stdin.write(out_frame.tobytes())
        except BaseException as exc:
            writer_error.append(exc)

    t_writer = threading.Thread(target=post_writer, daemon=True)
    t_writer.start()

    def raw_frame_reader() -> Iterator[np.ndarray]:
        assert dec_proc.stdout is not None
        while True:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Upscaling cancelled by user.")
            if writer_error:
                raise writer_error[0]
            raw = dec_proc.stdout.read(frame_bytes)
            if not raw or len(raw) < frame_bytes:
                break
            yield np.frombuffer(raw, dtype=np.uint8).reshape((info.height, info.width, 3)).copy()

    def stream_fps_boost(frames_in: Iterator[np.ndarray]) -> Iterator[np.ndarray]:
        if fps_rife is None:
            yield from frames_in
            return
        prev: Optional[np.ndarray] = None
        for cur in frames_in:
            if prev is not None:
                yield fps_rife.interpolate(prev, cur, timestep=0.5)
            yield cur
            prev = cur
        if prev is not None:
            yield prev

    try:
        assert enc_proc.stdin is not None
        frame_stream: Iterator[np.ndarray] = raw_frame_reader()
        if rf_processor is not None:
            frame_stream = rf_processor.process_stream(frame_stream)
        if fps_rife is not None:
            frame_stream = stream_fps_boost(frame_stream)

        for clean_frame in frame_stream:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Upscaling cancelled by user.")
            if writer_error:
                raise writer_error[0]

            if anime_engine is not None:
                styled = anime_engine.stylize(clean_frame, intensity=game_intensity)
                if game_style == "anime_shinkai":
                    styled = apply_anime_outlines(styled, strength=0.30 * game_intensity)
                work_frame = styled
            elif game_style == "borderlands":
                work_frame = apply_borderlands_pre(clean_frame, intensity=game_intensity)
            else:
                work_frame = clean_frame

            ai_frame = upscaler.upscale_frame(work_frame) if upscaler is not None else None
            # Put with timeout so cancel_event, writer_error, or early encoder exit never deadlock
            while True:
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("Upscaling cancelled by user.")
                if writer_error:
                    raise writer_error[0]
                if enc_proc.poll() is not None:
                    raise RuntimeError(
                        f"FFmpeg encoder exited unexpectedly ({enc_proc.returncode}): {' | '.join(enc_err[-5:])}"
                    )
                try:
                    post_queue.put((frames_done, work_frame, ai_frame), timeout=0.5)
                    break
                except queue.Full:
                    continue
            frames_done += 1

            if frames_done == 1 or frames_done % 3 == 0 or frames_done >= total_frames:
                elapsed_loop = max(0.01, time.perf_counter() - t_loop)
                fps_now = frames_done / elapsed_loop
                pct = min(99.5, (frames_done / max(1, total_frames)) * 100.0)
                eta = (total_frames - frames_done) / fps_now if fps_now > 0 and frames_done < total_frames else 0.0
                rf_hint = ""
                if rf_processor is not None and (
                    rf_processor.stats.dropouts_repaired or rf_processor.stats.band_frames_repaired
                ):
                    rf_hint = (
                        f" | RF fixed: {rf_processor.stats.dropouts_repaired}F/"
                        f"{rf_processor.stats.band_frames_repaired}B"
                    )
                emit(
                    "upscaling",
                    pct,
                    frames_done,
                    fps_now,
                    eta,
                    f"{pipeline_tag}: Frame {frames_done}/{total_frames} ({fps_now:.1f} fps){rf_hint}",
                )

        while True:
            if writer_error:
                raise writer_error[0]
            try:
                post_queue.put(None, timeout=0.5)
                break
            except queue.Full:
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("Upscaling cancelled by user.")
                continue
        t_writer.join()
        if writer_error:
            raise writer_error[0]

        enc_proc.stdin.close()
        dec_rc = dec_proc.wait()
        enc_rc = enc_proc.wait()
        t_dec.join(timeout=2)
        t_enc.join(timeout=2)

        if dec_rc != 0:
            raise RuntimeError(f"FFmpeg decoder error ({dec_rc}): {' | '.join(dec_err[-5:])}")
        if enc_rc != 0:
            raise RuntimeError(f"FFmpeg encoder error ({enc_rc}): {' | '.join(enc_err[-5:])}")

    except InterruptedError:
        try:
            post_queue.put_nowait(None)
        except Exception:
            pass
        for p in (dec_proc, enc_proc):
            try:
                p.terminate()
                p.wait(timeout=3)
            except Exception:
                p.kill()
        emit("cancelled", 0.0, frames_done, 0.0, None, "Cancelled.")
        raise
    finally:
        for p in (dec_proc, enc_proc):
            if p.poll() is None:
                p.kill()
        if upscaler is not None:
            upscaler.close()
        if anime_engine is not None:
            anime_engine.close()
        if owns_fps_rife and fps_rife is not None:
            fps_rife.close()
        rf_stats = rf_processor.stats if rf_processor is not None else None
        if rf_processor is not None:
            rf_processor.close()

    elapsed = time.perf_counter() - t0
    avg_fps = frames_done / max(0.01, time.perf_counter() - t_loop)
    rf_dropouts = rf_stats.dropouts_repaired if rf_stats else 0
    rf_bands = rf_stats.band_frames_repaired if rf_stats else 0
    rf_summary = f" | RF Repair: {rf_dropouts} dropouts, {rf_bands} tear bands" if (rf_dropouts or rf_bands) else ""
    emit("done", 100.0, frames_done, avg_fps, 0.0, f"Done in {elapsed:.1f}s ({avg_fps:.1f} fps){rf_summary}")

    return RenderResult(
        output_path=out_path,
        width=canvas_w,
        height=canvas_h,
        encoder_used=encoder_used,
        elapsed_seconds=round(elapsed, 2),
        avg_fps=round(avg_fps, 2),
        frames_processed=frames_done,
        used_directml=used_dml,
        rf_dropouts_repaired=rf_dropouts,
        rf_bands_repaired=rf_bands,
        used_rife=bool((rf_stats and rf_stats.used_rife) or (fps_rife is not None)),
        used_fastdvdnet=bool(rf_stats and rf_stats.used_fastdvdnet),
        output_fps=round(out_fps, 2),
        game_style=settings.game_style,
    )


def render_preview(
    input_path: str | Path,
    preview_dir: str | Path,
    settings: UpscaleSettings,
    start_seconds: float = 0.0,
    duration_seconds: float = 5.0,
    make_side_by_side: bool = False,
    progress_cb: Optional[Callable[[ProgressUpdate], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> PreviewResult:
    """Render a 5-second Before/After preview pair (browser-compatible H.264 for A/B slider)."""
    in_path = Path(input_path).resolve()
    out_dir = Path(preview_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    info = probe_video(in_path)
    hw = detect_hardware(verify_amf=True)
    ffmpeg = find_ffmpeg()

    clamped_start = max(0.0, min(start_seconds, max(0.0, info.duration - 0.5)))
    clamped_dur = (
        min(duration_seconds, max(0.5, info.duration - clamped_start))
        if info.duration > 0
        else duration_seconds
    )

    preview_settings = settings.model_copy(
        update={
            "preview_start": clamped_start,
            "preview_duration": clamped_dur,
        }
    )

    browser_encoder = resolve_encoder("auto_h264", hw)
    upscaled_path = out_dir / "upscaled.mp4"
    original_path = out_dir / "original.mp4"
    sbs_path: Optional[Path] = out_dir / "compare_sbs.mp4" if make_side_by_side else None

    t0 = time.perf_counter()
    res = upscale_video(
        input_path=in_path,
        output_path=upscaled_path,
        settings=preview_settings,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
        force_encoder=browser_encoder,
    )

    content_w, content_h, canvas_w, canvas_h = compute_output_dimensions(
        info.width,
        info.height,
        preview_settings.target_resolution,
        preview_settings.aspect_mode,
        info.display_aspect_ratio,
    )

    orig_vf: List[str] = []
    if preview_settings.deinterlace == "bob_60fps":
        orig_vf.append("bwdif=mode=send_field:parity=auto:deint=all")
    elif preview_settings.deinterlace == "on" or (preview_settings.deinterlace == "auto" and info.is_interlaced):
        orig_vf.append("bwdif=mode=send_frame:parity=auto:deint=all")

    if preview_settings.aspect_mode == "vertical_9_16_crop":
        orig_vf.append(f"scale={canvas_w}:{canvas_h}:force_original_aspect_ratio=increase:flags=bilinear")
        orig_vf.append(f"crop={canvas_w}:{canvas_h}")
    elif preview_settings.aspect_mode == "vertical_9_16_blur":
        orig_vf.append(f"scale={content_w}:{content_h}:flags=bilinear")
        orig_vf.append(f"pad={canvas_w}:{canvas_h}:(ow-iw)/2:(oh-ih)/2:black")
    else:
        orig_vf.append(f"scale={content_w}:{content_h}:flags=bilinear")
        if canvas_w != content_w or canvas_h != content_h:
            orig_vf.append(f"pad={canvas_w}:{canvas_h}:(ow-iw)/2:(oh-ih)/2:black")

    orig_vf.append("setsar=1")
    orig_vf.append("format=nv12" if browser_encoder.endswith("_qsv") else "format=yuv420p")

    orig_cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-ss", f"{clamped_start:.3f}",
        "-i", str(in_path),
        "-t", f"{clamped_dur:.3f}",
        "-vf", ",".join(orig_vf),
        *build_encoder_args(browser_encoder, "high"),
        "-an",
        "-movflags", "+faststart",
        str(original_path),
    ]
    orig_run = subprocess.run(orig_cmd, capture_output=True, text=True, timeout=60)
    if orig_run.returncode != 0:
        raise RuntimeError(f"Original preview failed: {orig_run.stderr.strip()}")

    if sbs_path is not None:
        sbs_cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel", "error",
            "-i", str(original_path),
            "-i", str(upscaled_path),
            "-filter_complex",
            "[0:v]crop=iw/2:ih:0:0,drawbox=x=iw-2:y=0:w=2:h=ih:color=white@0.85:t=fill[left];"
            "[1:v]crop=iw/2:ih:iw/2:0[right];"
            "[left][right]hstack=inputs=2,format=yuv420p[v]",
            "-map", "[v]",
            "-map", "1:a?",
            *build_encoder_args(browser_encoder, "high"),
            "-c:a", "copy",
            "-movflags", "+faststart",
            str(sbs_path),
        ]
        sbs_run = subprocess.run(sbs_cmd, capture_output=True, text=True, timeout=60)
        if sbs_run.returncode != 0:
            sbs_path = None

    elapsed = time.perf_counter() - t0
    return PreviewResult(
        original_path=original_path,
        upscaled_path=upscaled_path,
        side_by_side_path=sbs_path,
        width=res.width,
        height=res.height,
        start_seconds=round(clamped_start, 2),
        duration_seconds=round(clamped_dur, 2),
        elapsed_seconds=round(elapsed, 2),
        encoder_used=res.encoder_used,
        used_directml=res.used_directml,
        rf_dropouts_repaired=res.rf_dropouts_repaired,
        rf_bands_repaired=res.rf_bands_repaired,
        used_rife=res.used_rife,
        used_fastdvdnet=res.used_fastdvdnet,
        output_fps=res.output_fps,
        game_style=res.game_style,
    )
