"""Tuned presets and configuration schema for analog FPV DVR upscaling."""

from __future__ import annotations

from typing import Dict, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from .game_style import GameHudMode, GameStyleMode

PresetId = Literal["retro-clean", "fpv-balanced", "ai-max"]
EngineType = Literal["ffmpeg", "directml"]
TargetResolution = Literal["1080p", "1440p", "4k", "native_2x", "native_4x"]
AspectMode = Literal["keep", "pillarbox_16_9", "stretch_16_9"]
EncoderType = Literal["hevc_amf", "av1_amf", "h264_amf", "libx265", "libx264"]
QualityLevel = Literal["balanced", "high", "archival"]
DeinterlaceMode = Literal["auto", "on", "off", "bob_60fps"]
DenoiseLevel = Literal["off", "light", "medium", "strong"]
GlitchSensitivity = Literal["low", "medium", "high"]


class UpscaleSettings(BaseModel):
    preset: PresetId = "fpv-balanced"
    engine: EngineType = "directml"
    model_id: str = "realesr-general-x4v3"
    target_resolution: TargetResolution = "1440p"
    aspect_mode: AspectMode = "keep"
    encoder: EncoderType = "hevc_amf"
    quality: QualityLevel = "high"
    deinterlace: DeinterlaceMode = "auto"
    denoise: DenoiseLevel = "light"
    # AI RF interference filtering (Stage 1: RIFE Glitch Repair, Stage 2: FastDVDnet 5-Frame AI Denoise)
    rf_glitch_repair: bool = True
    rf_glitch_sensitivity: GlitchSensitivity = "medium"
    rf_max_dropout: int = Field(default=4, ge=1, le=6)
    ai_denoise: bool = True
    ai_denoise_sigma: int = Field(default=18, ge=5, le=50)
    # Game-Style & 60 fps RIFE boost
    game_style: GameStyleMode = "none"
    game_intensity: float = Field(default=0.85, ge=0.1, le=1.0)
    game_hud: GameHudMode = "off"
    fps_boost_2x: bool = False
    ai_blend: float = Field(default=0.68, ge=0.0, le=1.0)
    sharpen: float = Field(default=0.22, ge=0.0, le=1.0)
    grain: int = Field(default=3, ge=0, le=15)
    color_boost: bool = True
    tile_size: int = Field(default=0, ge=0, le=1024)
    dml_device_id: int = Field(default=0, ge=0, le=8)
    preview_start: Optional[float] = Field(default=None, ge=0.0)
    preview_duration: Optional[float] = Field(default=None, gt=0.0, le=30.0)


class PresetDefinition(BaseModel):
    id: PresetId
    name: str
    tagline: str
    description: str
    recommended: bool = False
    settings: UpscaleSettings


PRESETS: Dict[PresetId, PresetDefinition] = {
    "retro-clean": PresetDefinition(
        id="retro-clean",
        name="Clean Retro FPV",
        tagline="Zero AI Flicker • Razor-Sharp OSD • Blazing Fast",
        description=(
            "Pure FFmpeg analog pipeline with zero AI hallucinations: adaptive temporal "
            "RF denoising (atadenoise), Lanczos upscale to 1440p/4K, and AMD FidelityFX "
            "Contrast Adaptive Sharpening (CAS). Ideal for an authentic Air65 look on YouTube."
        ),
        recommended=False,
        settings=UpscaleSettings(
            preset="retro-clean",
            engine="ffmpeg",
            model_id="realesr-general-x4v3",
            target_resolution="1440p",
            aspect_mode="keep",
            encoder="hevc_amf",
            quality="high",
            deinterlace="auto",
            denoise="medium",
            rf_glitch_repair=False,
            rf_glitch_sensitivity="medium",
            ai_denoise=False,
            ai_denoise_sigma=15,
            ai_blend=0.0,
            sharpen=0.45,
            grain=4,
            color_boost=True,
        ),
    ),
    "fpv-balanced": PresetDefinition(
        id="fpv-balanced",
        name="AI Balanced",
        tagline="DirectML GPU • OSD-Friendly • Low Flicker",
        description=(
            "Best all-rounder for BetaFPV Air65 DVR: 2-stage AI RF interference filtering "
            "plus DirectML GPU upscaling blended with 32% clean original signal so the "
            "Betaflight OSD stays legible with no oil-painting look."
        ),
        recommended=True,
        settings=UpscaleSettings(
            preset="fpv-balanced",
            engine="directml",
            model_id="realesr-general-x4v3",
            target_resolution="1440p",
            aspect_mode="keep",
            encoder="hevc_amf",
            quality="high",
            deinterlace="auto",
            denoise="off",
            rf_glitch_repair=True,
            rf_glitch_sensitivity="medium",
            ai_denoise=True,
            ai_denoise_sigma=18,
            ai_blend=0.68,
            sharpen=0.22,
            grain=3,
            color_boost=True,
        ),
    ),
    "ai-max": PresetDefinition(
        id="ai-max",
        name="AI Max Detail",
        tagline="Maximum Sharpness • 4K YouTube Export • AMD AMF AV1/HEVC",
        description=(
            "Stronger RF noise removal, near-full AI reconstruction (92%), and 4K hardware "
            "export. Great for smooth indoor/outdoor cinematic flights with clean reception."
        ),
        recommended=False,
        settings=UpscaleSettings(
            preset="ai-max",
            engine="directml",
            model_id="realesr-general-x4v3",
            target_resolution="4k",
            aspect_mode="keep",
            encoder="av1_amf",
            quality="high",
            deinterlace="auto",
            denoise="off",
            rf_glitch_repair=True,
            rf_glitch_sensitivity="medium",
            ai_denoise=True,
            ai_denoise_sigma=24,
            ai_blend=0.92,
            sharpen=0.30,
            grain=2,
            color_boost=True,
        ),
    ),
}


def get_preset_settings(preset_id: PresetId) -> UpscaleSettings:
    return PRESETS[preset_id].settings.model_copy(deep=True)


def _even(n: int) -> int:
    return max(2, int(round(n / 2.0)) * 2)


def compute_output_dimensions(
    src_w: int,
    src_h: int,
    target_resolution: TargetResolution,
    aspect_mode: AspectMode,
    dar_str: str = "",
) -> Tuple[int, int, int, int]:
    """Compute (content_w, content_h, canvas_w, canvas_h) as even pixel dimensions.

    When aspect_mode == 'pillarbox_16_9', content is centered inside a 16:9 canvas.
    Otherwise content == canvas.
    """
    # Derive display aspect ratio (default to source w/h; analog 720x480/576 often displays 4:3)
    aspect = src_w / src_h if src_h else 4.0 / 3.0
    if dar_str and ":" in dar_str:
        try:
            a, b = dar_str.split(":", 1)
            parsed = float(a) / float(b)
            if 0.5 <= parsed <= 3.0:
                aspect = parsed
        except ValueError:
            pass

    if target_resolution == "native_2x":
        target_h = _even(src_h * 2)
    elif target_resolution == "native_4x":
        target_h = _even(src_h * 4)
    elif target_resolution == "1080p":
        target_h = 1080
    elif target_resolution == "1440p":
        target_h = 1440
    elif target_resolution == "4k":
        target_h = 2160
    else:
        target_h = 1440

    if aspect_mode == "stretch_16_9":
        canvas_w = _even(target_h * 16 / 9)
        return canvas_w, target_h, canvas_w, target_h

    if aspect_mode == "pillarbox_16_9":
        canvas_w = _even(target_h * 16 / 9)
        content_w = min(canvas_w, _even(target_h * aspect))
        return content_w, target_h, canvas_w, target_h

    # keep aspect ratio
    content_w = _even(target_h * aspect)
    return content_w, target_h, content_w, target_h
