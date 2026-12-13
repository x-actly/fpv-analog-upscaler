"""Game-Style visual transformers & customizable motion-reactive Game-HUD overlays for FPV footage.

Supported Game Styles:
- borderlands : Flicker-free cel-shading + dark comic ink outlines + punchy palette
- anime_shinkai: DirectML AnimeGANv3 Shinkai (vibrant anime-game cel look, ~39 fps on RX 7800 XT)
- anime_hayao : DirectML AnimeGANv3 Hayao (Zelda/Ghibli painterly game world, ~39 fps on RX 7800 XT)
- ps2_arcade  : Early-2000s arcade racer look (highlight bloom, edge chromatic aberration, neon grade, scanlines)
- pixel_retro : Authentic 16-bit / PS1 pixel art (Bayer 4x4 ordered dithering + crisp nearest-neighbor scaling)
- bodycam     : Ultra-realistic Unrecord/Bodycam tactical look (fisheye warp, cool grade, highlight bloom, vignette & REC stamp)
- cyberpunk   : Synthwave/Cyberpunk neon look (glowing cyan/magenta neon edges, deep violet-teal grade, strong bloom)

Supported Game HUDs (drawn at final output resolution, customizable callsign & toggles):
- arcade      : Clean FPV-Sim / Arcade Racer HUD (live timer, motion-reactive speed/boost bar, crosshair)
- scifi       : Tactical Sci-Fi Drone HUD (glowing cyan/amber brackets, horizon wings, VEL gauge)
- retro       : 16-Bit Arcade Cabinet HUD (1UP, live motion-reactive SCORE, custom callsign, TIME)
"""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Dict, Literal, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

GameStyleMode = Literal[
    "none",
    "borderlands",
    "anime_shinkai",
    "anime_hayao",
    "ps2_arcade",
    "pixel_retro",
    "bodycam",
    "cyberpunk",
]
GameHudMode = Literal["off", "arcade", "scifi", "retro"]

# Normalized 4x4 Bayer threshold matrix in [-0.5, +0.5] for authentic retro ordered dithering
_BAYER_4X4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    / 16.0
    - 0.5
)

# Caches for heavy per-resolution geometric maps (fisheye barrel distortion & vignette)
_FISHEYE_CACHE: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray]] = {}
_VIGNETTE_CACHE: Dict[Tuple[int, int, int], np.ndarray] = {}


def _get_fisheye_maps(h: int, w: int, strength: float) -> Tuple[np.ndarray, np.ndarray]:
    key = (h, w, int(round(strength * 100)))
    cached = _FISHEYE_CACHE.get(key)
    if cached is not None:
        return cached

    # Subtle realistic bodycam barrel warp (k1 > 0 pushes edges outward smoothly)
    k1 = 0.22 * strength
    y, x = np.indices((h, w), dtype=np.float32)
    cx, cy = w * 0.5, h * 0.5
    nx = (x - cx) / max(1.0, cx)
    ny = (y - cy) / max(1.0, cy)
    r2 = nx * nx + ny * ny
    # Slight zoom factor prevents black corners after barrel warp
    zoom = 1.0 - 0.11 * strength
    scale = zoom / (1.0 + k1 * r2)
    map_x = (nx * scale * cx + cx).astype(np.float32)
    map_y = (ny * scale * cy + cy).astype(np.float32)

    if len(_FISHEYE_CACHE) > 8:
        _FISHEYE_CACHE.clear()
    _FISHEYE_CACHE[key] = (map_x, map_y)
    return map_x, map_y


def _get_vignette_mask(h: int, w: int, strength: float) -> np.ndarray:
    key = (h, w, int(round(strength * 100)))
    cached = _VIGNETTE_CACHE.get(key)
    if cached is not None:
        return cached

    y, x = np.indices((h, w), dtype=np.float32)
    nx = (x - w * 0.5) / max(1.0, w * 0.5)
    ny = (y - h * 0.5) / max(1.0, h * 0.5)
    r2 = nx * nx + ny * ny
    mask = np.clip(1.0 - r2 * (0.34 * strength), 0.35, 1.0).astype(np.float32)[:, :, None]

    if len(_VIGNETTE_CACHE) > 8:
        _VIGNETTE_CACHE.clear()
    _VIGNETTE_CACHE[key] = mask
    return mask


class AnimeGANStyleEngine:
    """Runs official AnimeGANv3 ONNX models on AMD RX 7800 XT via DirectML (~39 fps at 480p)."""

    def __init__(self, model_path: str | Path, device_id: int = 0) -> None:
        self.model_path = Path(model_path).resolve()
        if not self.model_path.exists():
            raise FileNotFoundError(f"AnimeGANv3 model not found: {self.model_path}")

        sess_options = ort.SessionOptions()
        sess_options.enable_mem_pattern = False
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        avail = ort.get_available_providers()
        providers: list = []
        if "DmlExecutionProvider" in avail:
            providers.append(("DmlExecutionProvider", {"device_id": device_id}))
        providers.append("CPUExecutionProvider")

        self.session = ort.InferenceSession(str(self.model_path), sess_options=sess_options, providers=providers)
        self.using_directml = "DmlExecutionProvider" in self.session.get_providers()

        in_meta = self.session.get_inputs()[0]
        self.in_name = in_meta.name
        self.out_name = self.session.get_outputs()[0].name
        self.is_nhwc = len(in_meta.shape) == 4 and in_meta.shape[-1] == 3

    def stylize(self, frame_rgb: np.ndarray, intensity: float = 0.85) -> np.ndarray:
        """Apply AnimeGANv3 style transfer to an RGB uint8 frame."""
        h, w, _ = frame_rgb.shape
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        img = cv2.copyMakeBorder(frame_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101) if (pad_h or pad_w) else frame_rgb

        arr = img.astype(np.float32) * (1.0 / 127.5) - 1.0
        inp = arr[None, ...] if self.is_nhwc else np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...])

        out = self.session.run([self.out_name], {self.in_name: inp})[0][0]
        if not self.is_nhwc:
            out = out.transpose(1, 2, 0)

        out = np.clip((out + 1.0) * 127.5 + 0.5, 0.0, 255.0).astype(np.uint8)
        styled = out[:h, :w] if (pad_h or pad_w) else out

        if intensity < 0.995:
            return cv2.addWeighted(styled, float(intensity), frame_rgb, float(1.0 - intensity), 0.0)
        return styled

    def close(self) -> None:
        self.session = None  # type: ignore[assignment]


def apply_borderlands_pre(frame_rgb: np.ndarray, intensity: float = 0.85) -> np.ndarray:
    """Flicker-free Borderlands cel-shading color flattening + crisp comic ink outlines at source res."""
    strength = float(np.clip(intensity, 0.15, 1.0))

    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    smooth = cv2.bilateralFilter(bgr, d=7, sigmaColor=55 + int(45 * strength), sigmaSpace=7)
    smooth = cv2.bilateralFilter(smooth, d=7, sigmaColor=45 + int(35 * strength), sigmaSpace=7)

    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV).astype(np.float32)
    levels = max(5.0, 11.0 - 5.0 * strength)
    v_norm = hsv[:, :, 2] / 255.0
    v_quant = np.floor(v_norm * levels + 0.5) / levels
    hsv[:, :, 2] = np.clip((v_norm * (1.0 - 0.55 * strength) + v_quant * (0.55 * strength)) * 255.0, 0, 255)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.0 + 0.32 * strength), 0, 255)
    cel_bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(gray_blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)

    thresh_lo = 38.0 - 12.0 * strength
    thresh_hi = thresh_lo + 48.0
    ink = np.clip((mag - thresh_lo) / (thresh_hi - thresh_lo), 0.0, 1.0)
    ink = cv2.dilate(ink, np.ones((2, 2), np.uint8), iterations=1)
    ink_dark = 1.0 - (ink * (0.88 * strength))[:, :, None]

    out_bgr = np.clip(cel_bgr.astype(np.float32) * ink_dark, 0, 255).astype(np.uint8)
    out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
    if strength < 0.995:
        return cv2.addWeighted(out_rgb, strength, frame_rgb, 1.0 - strength, 0.0)
    return out_rgb


def apply_anime_outlines(frame_rgb: np.ndarray, strength: float = 0.35) -> np.ndarray:
    """Add subtle dark cel-shading outlines on top of AnimeGANv3 output for extra game crispness."""
    if strength <= 0.01:
        return frame_rgb
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    ink = np.clip((mag - 45.0) / 70.0, 0.0, 1.0)
    factor = 1.0 - (ink * min(0.55, strength))[:, :, None]
    return np.clip(frame_rgb.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def apply_ps2_arcade_post(frame_rgb: np.ndarray, intensity: float = 0.85) -> np.ndarray:
    """PS2 / Need-for-Speed Underground arcade look at output resolution."""
    strength = float(np.clip(intensity, 0.15, 1.0))
    h, w, _ = frame_rgb.shape

    small = cv2.resize(frame_rgb, (max(64, w // 4), max(48, h // 4)), interpolation=cv2.INTER_AREA)
    bright = np.clip(small.astype(np.float32) - (205.0 - 30.0 * strength), 0.0, 255.0) * 2.4
    glow_small = cv2.GaussianBlur(bright, (0, 0), sigmaX=7.0)
    glow = cv2.resize(glow_small, (w, h), interpolation=cv2.INTER_LINEAR)

    shift = max(1, int(round((w / 1920.0) * (3.0 * strength))))
    r_ch = np.roll(frame_rgb[:, :, 0], shift, axis=1)
    g_ch = frame_rgb[:, :, 1]
    b_ch = np.roll(frame_rgb[:, :, 2], -shift, axis=1)
    ca = np.stack([r_ch, g_ch, b_ch], axis=2).astype(np.float32)

    out = np.clip(ca + glow * (0.45 * strength), 0.0, 255.0)

    lum = (0.299 * out[:, :, 0] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 2]) / 255.0
    shadow_w = np.clip(1.0 - lum * 1.5, 0.0, 1.0) * (14.0 * strength)
    hi_w = np.clip((lum - 0.5) * 1.8, 0.0, 1.0) * (12.0 * strength)
    out[:, :, 0] = np.clip(out[:, :, 0] - shadow_w * 0.4 + hi_w * 0.9, 0, 255)
    out[:, :, 1] = np.clip(out[:, :, 1] + shadow_w * 0.25 + hi_w * 0.2, 0, 255)
    out[:, :, 2] = np.clip(out[:, :, 2] + shadow_w * 0.9 - hi_w * 0.3, 0, 255)

    out_u8 = out.astype(np.uint8)
    hsv = cv2.cvtColor(out_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.0 + 0.25 * strength), 0, 255)
    out_u8 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    step = max(2, h // 360)
    scan_mask = np.ones((h, 1, 1), dtype=np.float32)
    scan_mask[::step, 0, 0] = 1.0 - (0.14 * strength)
    return np.clip(out_u8.astype(np.float32) * scan_mask, 0, 255).astype(np.uint8)


def apply_bodycam_post(
    frame_rgb: np.ndarray,
    intensity: float = 0.85,
    frame_idx: int = 0,
    fps: float = 30.0,
    callsign: str = "AIR65",
    show_stamp: bool = True,
    base_time: Optional[datetime.datetime] = None,
) -> np.ndarray:
    """Ultra-realistic Bodycam / Unrecord look:
    Barrel fisheye distortion, cool desaturated tactical grade, harsh highlight clipping/bloom,
    corner vignette, and authentic blinking REC + AXON timestamp overlay.
    """
    strength = float(np.clip(intensity, 0.15, 1.0))
    h, w, _ = frame_rgb.shape

    # 1. Realistic wide-angle bodycam fisheye warp
    map_x, map_y = _get_fisheye_maps(h, w, strength)
    warped = cv2.remap(frame_rgb, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    # 2. Harsh highlight bloom / overexposure roll-off (Unrecord signature!)
    small = cv2.resize(warped, (max(64, w // 4), max(48, h // 4)), interpolation=cv2.INTER_AREA)
    clipped = np.clip(small.astype(np.float32) - (195.0 - 25.0 * strength), 0.0, 255.0) * 2.8
    bloom = cv2.resize(cv2.GaussianBlur(clipped, (0, 0), sigmaX=8.0), (w, h), interpolation=cv2.INTER_LINEAR)

    # 3. Cool desaturated tactical contrast grade
    hsv = cv2.cvtColor(warped, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.0 - 0.36 * strength), 0, 255)
    graded = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)

    # Contrast S-push + cool slate shadow tint
    graded = (graded - 120.0) * (1.0 + 0.22 * strength) + 120.0
    graded[:, :, 0] -= 4.0 * strength
    graded[:, :, 1] += 2.0 * strength
    graded[:, :, 2] += 7.0 * strength

    # Combine bloom + lens vignette
    vignette = _get_vignette_mask(h, w, strength)
    out = np.clip((graded + bloom * (0.42 * strength)) * vignette, 0.0, 255.0).astype(np.uint8)

    # 4. Authentic Bodycam REC + Live Date/Time Stamp (top-right)
    if show_stamp:
        s = min(h, w) / 1080.0
        t_sec = frame_idx / max(1.0, fps)
        start_dt = base_time or datetime.datetime.now()
        cur_dt = start_dt + datetime.timedelta(seconds=t_sec)
        ts_line1 = cur_dt.strftime("%Y-%m-%d %H:%M:%S +0100")
        tag = (callsign.strip().upper() or "AIR65")[:16]
        ts_line2 = f"BODYCAM // {tag} // CH-01"

        font = cv2.FONT_HERSHEY_DUPLEX
        fs = max(0.45, 0.62 * s)
        th = max(1, int(round(1.6 * s)))
        margin_x = int(42 * s)
        y1 = int(58 * s)
        y2 = int(88 * s)

        (tw1, _), _ = cv2.getTextSize(ts_line1, font, fs, th)
        (tw2, _), _ = cv2.getTextSize(ts_line2, font, fs * 0.85, th)
        x1 = max(16, w - margin_x - tw1)
        x2 = max(16, w - margin_x - tw2)

        # Dark drop shadow for readability against bright sky
        cv2.putText(out, ts_line1, (x1 + 2, y1 + 2), font, fs, (10, 10, 12), th + 1, cv2.LINE_AA)
        cv2.putText(out, ts_line1, (x1, y1), font, fs, (238, 242, 246), th, cv2.LINE_AA)
        cv2.putText(out, ts_line2, (x2 + 2, y2 + 2), font, fs * 0.85, (10, 10, 12), th + 1, cv2.LINE_AA)
        cv2.putText(out, ts_line2, (x2, y2), font, fs * 0.85, (205, 214, 224), th, cv2.LINE_AA)

        # Blinking red REC dot (1 Hz)
        if int(t_sec * 2.0) % 2 == 0:
            dot_x = max(14, x1 - int(22 * s))
            dot_y = y1 - int(7 * s)
            cv2.circle(out, (dot_x, dot_y), max(4, int(7 * s)), (235, 35, 35), -1, cv2.LINE_AA)

    return out


def apply_cyberpunk_post(frame_rgb: np.ndarray, intensity: float = 0.85) -> np.ndarray:
    """Cyberpunk / Synthwave Neon style:
    Glowing cyan/magenta neon edge highlights, deep violet-teal shadows, luminous bloom & CA split.
    """
    strength = float(np.clip(intensity, 0.15, 1.0))
    h, w, _ = frame_rgb.shape

    # 1. Compute glowing neon edges at 1/2 resolution for speed & soft neon halo
    half_w, half_h = max(64, w // 2), max(48, h // 2)
    half = cv2.resize(frame_rgb, (half_w, half_h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(half, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    edge = np.clip((mag - 35.0) / 95.0, 0.0, 1.0)

    # Color horizontal/strong edges in hot magenta and vertical/medium edges in electric cyan
    neon_half = np.zeros((half_h, half_w, 3), dtype=np.float32)
    neon_half[:, :, 0] = edge * (245.0 * np.clip(np.abs(gy) / (mag + 1e-4) + 0.25, 0.0, 1.0))  # R (Magenta)
    neon_half[:, :, 1] = edge * (235.0 * np.clip(np.abs(gx) / (mag + 1e-4) + 0.15, 0.0, 1.0))  # G (Cyan)
    neon_half[:, :, 2] = edge * 255.0  # B (Both Cyan & Magenta!)

    neon_glow_half = cv2.GaussianBlur(neon_half, (0, 0), sigmaX=4.5) * 0.9 + neon_half * 0.45
    neon_glow = cv2.resize(neon_glow_half, (w, h), interpolation=cv2.INTER_LINEAR)

    # 2. Highlight Bloom (at 1/4 res)
    qtr = cv2.resize(half, (max(48, w // 4), max(36, h // 4)), interpolation=cv2.INTER_AREA)
    bright = np.clip(qtr.astype(np.float32) - (185.0 - 25.0 * strength), 0.0, 255.0) * 2.5
    bloom = cv2.resize(cv2.GaussianBlur(bright, (0, 0), sigmaX=7.5), (w, h), interpolation=cv2.INTER_LINEAR)

    # 3. Horizontal Neon Chromatic Split
    shift = max(1, int(round((w / 1920.0) * (4.0 * strength))))
    r_ch = np.roll(frame_rgb[:, :, 0], shift, axis=1)
    g_ch = frame_rgb[:, :, 1]
    b_ch = np.roll(frame_rgb[:, :, 2], -shift, axis=1)
    base = np.stack([r_ch, g_ch, b_ch], axis=2).astype(np.float32)

    # 4. Deep Synthwave Violet/Teal Color Grading
    lum = (0.299 * base[:, :, 0] + 0.587 * base[:, :, 1] + 0.114 * base[:, :, 2]) / 255.0
    sh = np.clip(1.0 - lum * 1.4, 0.0, 1.0) * (34.0 * strength)
    hi = np.clip((lum - 0.45) * 1.8, 0.0, 1.0) * (24.0 * strength)
    base[:, :, 0] = np.clip(base[:, :, 0] * (1.0 - 0.12 * strength) + sh * 0.55 + hi * 0.95, 0, 255)
    base[:, :, 1] = np.clip(base[:, :, 1] * (1.0 - 0.16 * strength) + sh * 0.15 + hi * 0.35, 0, 255)
    base[:, :, 2] = np.clip(base[:, :, 2] * (1.0 + 0.14 * strength) + sh * 1.10 + hi * 0.70, 0, 255)

    # Blend neon edge glow + highlight bloom
    out = np.clip(base + neon_glow * (0.62 * strength) + bloom * (0.48 * strength), 0.0, 255.0).astype(np.uint8)
    hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.0 + 0.30 * strength), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def apply_pixel_retro_post(
    src_frame_rgb: np.ndarray,
    content_w: int,
    content_h: int,
    intensity: float = 0.85,
) -> np.ndarray:
    """Authentic 16-bit / PS1 Pixel-Art pipeline with Bayer 4x4 ordered dithering & nearest-neighbor scale."""
    strength = float(np.clip(intensity, 0.2, 1.0))
    pixel_h = max(120, int(round(270 - 115 * strength)))
    pixel_w = max(160, int(round(pixel_h * (content_w / max(1, content_h)))))

    small = cv2.resize(src_frame_rgb, (pixel_w, pixel_h), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.0 + 0.30 * strength), 0, 255)
    small = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)

    levels = max(5.0, round(12.0 - 6.0 * strength))
    step_val = 255.0 / levels
    tiles_y = (pixel_h + 3) // 4
    tiles_x = (pixel_w + 3) // 4
    bayer = np.tile(_BAYER_4X4, (tiles_y, tiles_x))[:pixel_h, :pixel_w, None]

    dithered = np.clip(small + bayer * step_val * 0.85, 0.0, 255.0)
    quant = np.clip(np.round(dithered / step_val) * step_val, 0.0, 255.0).astype(np.uint8)

    pix = cv2.resize(quant, (content_w, content_h), interpolation=cv2.INTER_NEAREST)

    row_pitch = max(2, int(round(content_h / pixel_h)))
    if row_pitch >= 3:
        scan = np.ones((content_h, 1, 1), dtype=np.float32)
        scan[row_pitch - 1 :: row_pitch, 0, 0] = 1.0 - (0.16 * strength)
        pix = np.clip(pix.astype(np.float32) * scan, 0, 255).astype(np.uint8)

    return pix


class GameHudRenderer:
    """Customizable motion-reactive Game-HUD overlay rendered cleanly at final output resolution."""

    def __init__(
        self,
        mode: GameHudMode,
        fps: float,
        callsign: str = "AIR65",
        show_crosshair: bool = True,
        show_speed: bool = True,
        show_timer: bool = True,
    ) -> None:
        self.mode = mode
        self.fps = max(1.0, fps)
        self.callsign = (callsign.strip().upper() or "AIR65")[:20]
        self.show_crosshair = show_crosshair
        self.show_speed = show_speed
        self.show_timer = show_timer
        self._prev_tiny: Optional[np.ndarray] = None
        self._smooth_speed: float = 0.25
        self._score: float = 0.0
        self._frame_idx: int = 0

    def _update_motion(self, frame_rgb: np.ndarray) -> float:
        """Compute lightweight motion energy [0..1] so HUD speed bar & score react to real flight."""
        tiny = cv2.resize(frame_rgb, (96, 72), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(tiny, cv2.COLOR_RGB2GRAY).astype(np.float32)
        if self._prev_tiny is None:
            raw_motion = 0.25
        else:
            diff = float(np.abs(gray - self._prev_tiny).mean())
            raw_motion = float(np.clip(diff / 28.0, 0.08, 1.0))
        self._prev_tiny = gray
        self._smooth_speed = self._smooth_speed * 0.82 + raw_motion * 0.18
        self._score += 12.0 + self._smooth_speed * 45.0
        self._frame_idx += 1
        return self._smooth_speed

    def draw(self, frame_rgb: np.ndarray) -> np.ndarray:
        if self.mode == "off":
            return frame_rgb

        speed = self._update_motion(frame_rgb)
        h, w, _ = frame_rgb.shape
        s = min(h, w) / 1080.0
        t_sec = self._frame_idx / self.fps
        mins = int(t_sec // 60)
        secs = t_sec % 60.0
        time_str = f"{mins:02d}:{secs:05.2f}"

        canvas = frame_rgb.copy()
        overlay = frame_rgb.copy()

        if self.mode == "arcade":
            m = int(34 * s)
            L = int(52 * s)
            th = max(2, int(3 * s))
            col = (255, 165, 40)
            for (x0, y0, dx, dy) in [
                (m, m, L, L),
                (w - m, m, -L, L),
                (m, h - m, L, -L),
                (w - m, h - m, -L, -L),
            ]:
                cv2.line(overlay, (x0, y0), (x0 + dx, y0), col, th, cv2.LINE_AA)
                cv2.line(overlay, (x0, y0), (x0, y0 + dy), col, th, cv2.LINE_AA)

            if self.show_crosshair:
                cx, cy = w // 2, h // 2
                gap = int(16 * s)
                arm = int(14 * s)
                cv2.circle(overlay, (cx, cy), max(2, int(3 * s)), (255, 255, 255), -1, cv2.LINE_AA)
                cv2.line(overlay, (cx - gap - arm, cy), (cx - gap, cy), (255, 255, 255), max(1, int(2 * s)), cv2.LINE_AA)
                cv2.line(overlay, (cx + gap, cy), (cx + gap + arm, cy), (255, 255, 255), max(1, int(2 * s)), cv2.LINE_AA)

            if self.show_timer:
                px0, py0 = w - int(260 * s), int(48 * s)
                px1, py1 = w - int(52 * s), int(102 * s)
                cv2.rectangle(overlay, (px0, py0), (px1, py1), (12, 16, 24), -1)
                cv2.rectangle(overlay, (px0, py0), (px1, py1), col, max(1, int(2 * s)))
                cv2.putText(
                    overlay,
                    f"TIME {time_str}",
                    (px0 + int(14 * s), py1 - int(17 * s)),
                    cv2.FONT_HERSHEY_DUPLEX,
                    0.70 * s,
                    (245, 248, 255),
                    max(1, int(2 * s)),
                    cv2.LINE_AA,
                )

            if self.show_speed:
                bx0, by0 = int(52 * s), h - int(110 * s)
                bw, bh = int(260 * s), int(52 * s)
                cv2.rectangle(overlay, (bx0, by0), (bx0 + bw, by0 + bh), (12, 16, 24), -1)
                cv2.rectangle(overlay, (bx0, by0), (bx0 + bw, by0 + bh), (70, 90, 120), max(1, int(2 * s)))
                bar_x = bx0 + int(12 * s)
                bar_y = by0 + int(28 * s)
                bar_w = bw - int(24 * s)
                bar_h = int(14 * s)
                cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (35, 42, 56), -1)
                fill_w = max(4, int(bar_w * speed))
                bar_col = (56, 220, 255) if speed < 0.72 else (255, 110, 40)
                cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_col, -1)
                kmh = int(12 + speed * 58)
                cv2.putText(
                    overlay,
                    f"{self.callsign[:10]}  {kmh:02d} KM/H",
                    (bar_x, by0 + int(20 * s)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50 * s,
                    (235, 242, 255),
                    max(1, int(1.5 * s)),
                    cv2.LINE_AA,
                )

            return cv2.addWeighted(overlay, 0.80, canvas, 0.20, 0.0)

        if self.mode == "scifi":
            cyan = (40, 225, 255)
            amber = (255, 185, 40)
            cx, cy = w // 2, h // 2
            th = max(1, int(2 * s))
            rx = int(190 * s)
            ry = int(120 * s)

            if self.show_crosshair:
                cv2.line(overlay, (cx - rx, cy - ry), (cx - rx - int(24 * s), cy - ry + int(24 * s)), cyan, th, cv2.LINE_AA)
                cv2.line(overlay, (cx - rx - int(24 * s), cy - ry + int(24 * s)), (cx - rx - int(24 * s), cy + ry - int(24 * s)), cyan, th, cv2.LINE_AA)
                cv2.line(overlay, (cx - rx - int(24 * s), cy + ry - int(24 * s)), (cx - rx, cy + ry), cyan, th, cv2.LINE_AA)

                cv2.line(overlay, (cx + rx, cy - ry), (cx + rx + int(24 * s), cy - ry + int(24 * s)), cyan, th, cv2.LINE_AA)
                cv2.line(overlay, (cx + rx + int(24 * s), cy - ry + int(24 * s)), (cx + rx + int(24 * s), cy + ry - int(24 * s)), cyan, th, cv2.LINE_AA)
                cv2.line(overlay, (cx + rx + int(24 * s), cy + ry - int(24 * s)), (cx + rx, cy + ry), cyan, th, cv2.LINE_AA)

                d = int(10 * s)
                pts = np.array([[cx, cy - d], [cx + d, cy], [cx, cy + d], [cx - d, cy]], dtype=np.int32)
                cv2.polylines(overlay, [pts], True, amber, th, cv2.LINE_AA)

            if self.show_speed:
                vel_h = int((2 * ry - int(60 * s)) * speed)
                vx = cx - rx - int(36 * s)
                cv2.line(overlay, (vx, cy + ry - int(30 * s)), (vx, cy + ry - int(30 * s) - vel_h), amber, max(3, int(5 * s)), cv2.LINE_AA)

            if self.show_timer:
                cv2.putText(
                    overlay,
                    f"{self.callsign} // VEL {speed * 100:04.1f} // T+{time_str} // {int(round(self.fps))}FPS",
                    (int(48 * s), int(56 * s)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56 * s,
                    cyan,
                    max(1, int(1.6 * s)),
                    cv2.LINE_AA,
                )
            return cv2.addWeighted(overlay, 0.74, canvas, 0.26, 0.0)

        # mode == "retro" (16-Bit Arcade Cabinet HUD)
        bar_h = int(68 * s)
        cv2.rectangle(overlay, (0, 0), (w, bar_h), (8, 8, 16), -1)
        cv2.line(overlay, (0, bar_h), (w, bar_h), (255, 220, 60), max(2, int(3 * s)))

        if self.show_speed:
            score_str = f"{int(self._score):06d}"
            cv2.putText(overlay, "1UP", (int(36 * s), int(28 * s)), cv2.FONT_HERSHEY_PLAIN, 1.8 * s, (255, 75, 75), max(2, int(2.5 * s)))
            cv2.putText(overlay, score_str, (int(36 * s), int(56 * s)), cv2.FONT_HERSHEY_PLAIN, 2.0 * s, (255, 255, 255), max(2, int(2.5 * s)))

        title_txt = f"STAGE 01 - {self.callsign[:12]}"
        (tw, _), _ = cv2.getTextSize(title_txt, cv2.FONT_HERSHEY_PLAIN, 2.0 * s, max(2, int(2.5 * s)))
        cv2.putText(overlay, title_txt, (max(10, (w - tw) // 2), int(46 * s)), cv2.FONT_HERSHEY_PLAIN, 2.0 * s, (80, 245, 255), max(2, int(2.5 * s)))

        if self.show_timer:
            cv2.putText(overlay, "TIME", (w - int(160 * s), int(28 * s)), cv2.FONT_HERSHEY_PLAIN, 1.8 * s, (255, 220, 60), max(2, int(2.5 * s)))
            cv2.putText(overlay, f"{int(t_sec):03d}", (w - int(146 * s), int(56 * s)), cv2.FONT_HERSHEY_PLAIN, 2.0 * s, (255, 255, 255), max(2, int(2.5 * s)))

        if self.show_crosshair:
            cx, cy = w // 2, h // 2
            arm = int(10 * s)
            cv2.line(overlay, (cx - arm, cy), (cx + arm, cy), (255, 255, 90), max(2, int(2 * s)))
            cv2.line(overlay, (cx, cy - arm), (cx, cy + arm), (255, 255, 90), max(2, int(2 * s)))

        return cv2.addWeighted(overlay, 0.88, canvas, 0.12, 0.0)
