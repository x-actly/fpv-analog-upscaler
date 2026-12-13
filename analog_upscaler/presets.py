"""Tuned presets, custom user preset storage, and configuration schema for FPV Analog Upscaler."""

from __future__ import annotations

import json
import re
from typing import Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from .config import USER_PRESETS_PATH
from .game_style import GameHudMode, GameStyleMode

PresetId = Literal["retro-clean", "fpv-balanced", "ai-max"]
EngineType = Literal["ffmpeg", "directml"]
TargetResolution = Literal["1080p", "1440p", "4k", "native_2x", "native_4x"]
AspectMode = Literal[
    "keep",
    "pillarbox_16_9",
    "stretch_16_9",
    "vertical_9_16_blur",
    "vertical_9_16_crop",
]
EncoderType = Literal[
    "auto_hevc",
    "auto_av1",
    "auto_h264",
    "hevc_amf",
    "av1_amf",
    "h264_amf",
    "hevc_nvenc",
    "av1_nvenc",
    "h264_nvenc",
    "hevc_qsv",
    "av1_qsv",
    "h264_qsv",
    "libx265",
    "libx264",
]
QualityLevel = Literal["balanced", "high", "archival"]
DeinterlaceMode = Literal["auto", "on", "off", "bob_60fps"]
DenoiseLevel = Literal["off", "light", "medium", "strong"]
GlitchSensitivity = Literal["low", "medium", "high"]
AudioMode = Literal["keep", "mute", "denoise", "music"]


class UpscaleSettings(BaseModel):
    preset: str = "fpv-balanced"
    engine: EngineType = "directml"
    model_id: str = "realesr-general-x4v3"
    target_resolution: TargetResolution = "1440p"
    aspect_mode: AspectMode = "keep"
    encoder: EncoderType = "auto_hevc"
    quality: QualityLevel = "high"
    deinterlace: DeinterlaceMode = "auto"
    denoise: DenoiseLevel = "light"
    # AI RF interference filtering (Stage 1: RIFE Glitch Repair, Stage 2: FastDVDnet 5-Frame AI Denoise)
    rf_glitch_repair: bool = True
    rf_glitch_sensitivity: GlitchSensitivity = "medium"
    rf_max_dropout: int = Field(default=4, ge=1, le=6)
    ai_denoise: bool = True
    ai_denoise_sigma: int = Field(default=18, ge=5, le=50)
    # Game Style, 2x FPS RIFE boost & customizable HUD
    game_style: GameStyleMode = "none"
    game_intensity: float = Field(default=0.85, ge=0.1, le=1.0)
    game_hud: GameHudMode = "off"
    game_hud_callsign: str = Field(default="AIR65", max_length=24)
    game_hud_crosshair: bool = True
    game_hud_speed: bool = True
    game_hud_timer: bool = True
    fps_boost_2x: bool = False
    # Audio & Background Music
    audio_mode: AudioMode = "keep"
    music_path: Optional[str] = None
    music_volume: float = Field(default=0.75, ge=0.0, le=2.0)
    music_fade: float = Field(default=1.5, ge=0.0, le=10.0)
    # Blend, Sharpen, Grain, Color
    ai_blend: float = Field(default=0.68, ge=0.0, le=1.0)
    sharpen: float = Field(default=0.22, ge=0.0, le=1.0)
    grain: int = Field(default=3, ge=0, le=15)
    color_boost: bool = True
    tile_size: int = Field(default=0, ge=0, le=1024)
    dml_device_id: int = Field(default=0, ge=0, le=8)
    # Trim & 5s Preview windows
    trim_start: Optional[float] = Field(default=None, ge=0.0)
    trim_end: Optional[float] = Field(default=None, gt=0.0)
    preview_start: Optional[float] = Field(default=None, ge=0.0)
    preview_duration: Optional[float] = Field(default=None, gt=0.0, le=30.0)


class PresetDefinition(BaseModel):
    id: str
    name: str
    tagline: str
    description: str
    recommended: bool = False
    custom: bool = False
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
            encoder="auto_hevc",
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
            encoder="auto_hevc",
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
        tagline="Maximum Sharpness • 4K YouTube Export • Hardware AV1/HEVC",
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
            encoder="auto_av1",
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


def get_preset_settings(preset_id: str) -> UpscaleSettings:
    if preset_id in PRESETS:
        return PRESETS[preset_id].settings.model_copy(deep=True)  # type: ignore[index]
    for up in load_user_presets():
        if up.id == preset_id:
            return up.settings.model_copy(deep=True)
    raise ValueError(f"Unknown preset: {preset_id}")


def load_user_presets() -> List[PresetDefinition]:
    """Load saved custom user presets from user_presets.json."""
    if not USER_PRESETS_PATH.exists():
        return []
    try:
        raw = json.loads(USER_PRESETS_PATH.read_text(encoding="utf-8"))
        items: List[PresetDefinition] = []
        for entry in raw:
            p = PresetDefinition.model_validate(entry)
            p.custom = True
            items.append(p)
        return items
    except Exception:
        return []


def _write_user_presets(presets: List[PresetDefinition]) -> None:
    payload = [p.model_dump() for p in presets]
    USER_PRESETS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def save_user_preset(name: str, settings: UpscaleSettings, description: str = "") -> PresetDefinition:
    """Save or update a custom user preset in user_presets.json."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Preset name cannot be empty.")
    slug = re.sub(r"[^a-z0-9]+", "-", clean_name.lower()).strip("-") or "custom"
    preset_id = f"user-{slug}"

    # Strip per-video trim/preview fields when saving a reusable preset
    clean_settings = settings.model_copy(
        update={
            "preset": preset_id,
            "trim_start": None,
            "trim_end": None,
            "preview_start": None,
            "preview_duration": None,
        }
    )

    tags: List[str] = [clean_settings.target_resolution, clean_settings.encoder]
    if clean_settings.game_style != "none":
        tags.append(f"Game:{clean_settings.game_style}")
    if clean_settings.fps_boost_2x:
        tags.append("2×FPS")
    if clean_settings.rf_glitch_repair or clean_settings.ai_denoise:
        tags.append("AI RF Filter")

    preset_def = PresetDefinition(
        id=preset_id,
        name=clean_name,
        tagline=" • ".join(tags),
        description=description.strip() or f"Saved custom preset ({clean_settings.aspect_mode}, {clean_settings.quality}).",
        recommended=False,
        custom=True,
        settings=clean_settings,
    )

    existing = [p for p in load_user_presets() if p.id != preset_id]
    existing.append(preset_def)
    _write_user_presets(existing)
    return preset_def


def delete_user_preset(preset_id: str) -> bool:
    existing = load_user_presets()
    kept = [p for p in existing if p.id != preset_id]
    if len(kept) == len(existing):
        return False
    _write_user_presets(kept)
    return True


def _even(n: float) -> int:
    return max(2, int(round(n / 2.0)) * 2)


def compute_output_dimensions(
    src_w: int,
    src_h: int,
    target_resolution: TargetResolution,
    aspect_mode: AspectMode,
    dar_str: str = "",
) -> Tuple[int, int, int, int]:
    """Compute (content_w, content_h, canvas_w, canvas_h) as even pixel dimensions.

    - 'pillarbox_16_9': centers content inside a 16:9 canvas (black sidebars).
    - 'vertical_9_16_blur': centers crisp content inside a 9:16 vertical canvas over a blurred BG.
    - 'vertical_9_16_crop': fills a 9:16 vertical canvas via centered aspect crop.
    """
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

    if aspect_mode in ("vertical_9_16_blur", "vertical_9_16_crop"):
        # Short edge equals standard 1080p/1440p/4K width for Shorts/Reels/TikTok (e.g. 1080x1920, 1440x2560, 2160x3840)
        canvas_w = target_h
        canvas_h = _even(canvas_w * 16.0 / 9.0)
        if aspect_mode == "vertical_9_16_crop":
            return canvas_w, canvas_h, canvas_w, canvas_h
        # Fit full source width horizontally inside 9:16 canvas
        content_w = canvas_w
        content_h = min(canvas_h, _even(content_w / aspect))
        return content_w, content_h, canvas_w, canvas_h

    if aspect_mode == "stretch_16_9":
        canvas_w = _even(target_h * 16 / 9)
        return canvas_w, target_h, canvas_w, target_h

    if aspect_mode == "pillarbox_16_9":
        canvas_w = _even(target_h * 16 / 9)
        content_w = min(canvas_w, _even(target_h * aspect))
        return content_w, target_h, canvas_w, target_h

    content_w = _even(target_h * aspect)
    return content_w, target_h, content_w, target_h
