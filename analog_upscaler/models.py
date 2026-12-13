"""ONNX model registry (Upscalers, RIFE Glitch Repair, FastDVDnet Temporal Denoiser)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Literal, Optional

import httpx

from .config import MODELS_DIR, ensure_dirs

ModelCategory = Literal["upscaler", "interpolator", "denoiser", "style"]


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    filename: str
    scale: int
    approx_mb: float
    speed_rating: str
    description: str
    urls: tuple[str, ...]
    category: ModelCategory = "upscaler"
    custom: bool = False

    @property
    def path(self) -> Path:
        return MODELS_DIR / self.filename

    @property
    def installed(self) -> bool:
        return self.path.exists() and self.path.stat().st_size > 100_000

    def to_dict(self) -> dict:
        size_mb = round(self.path.stat().st_size / (1024 * 1024), 2) if self.installed else self.approx_mb
        return {
            "id": self.id,
            "name": self.name,
            "filename": self.filename,
            "scale": self.scale,
            "size_mb": size_mb,
            "speed_rating": self.speed_rating,
            "description": self.description,
            "category": self.category,
            "installed": self.installed,
            "custom": self.custom,
            "path": str(self.path),
        }


BUILTIN_MODELS: Dict[str, ModelSpec] = {
    "realesr-general-x4v3": ModelSpec(
        id="realesr-general-x4v3",
        name="Real-ESRGAN General v3 (4× Compact)",
        filename="realesr-general-x4v3.onnx",
        scale=4,
        approx_mb=4.8,
        speed_rating="Very Fast",
        description=(
            "Compact SRVGGNetCompact model (~5 MB). Very fast on RX 7800 XT DirectML, "
            "ideal for analog FPV footage without heavy oil-painting artifacts."
        ),
        urls=(
            "https://huggingface.co/Heliosoph/realesrgan-onnx/resolve/main/realesr-general-x4v3.onnx",
            "https://huggingface.co/momoapps/optimix-models/resolve/main/realesr-general-x4v3.onnx",
        ),
        category="upscaler",
    ),
    "real-esrgan-x2": ModelSpec(
        id="real-esrgan-x2",
        name="Real-ESRGAN x2plus (2× RRDB)",
        filename="real_esrgan_x2.onnx",
        scale=2,
        approx_mb=67.0,
        speed_rating="Medium",
        description=(
            "High-fidelity 2× RRDBNet model. Reconstructs natural detail on 480p/576p "
            "analog DVR with fewer hallucinations than 4× RRDB models."
        ),
        urls=(
            "https://huggingface.co/SceneWorks/real-esrgan-onnx/resolve/main/real_esrgan_x2.onnx",
        ),
        category="upscaler",
    ),
    "real-esrgan-x4": ModelSpec(
        id="real-esrgan-x4",
        name="Real-ESRGAN x4plus (4× RRDB)",
        filename="real_esrgan_x4.onnx",
        scale=4,
        approx_mb=67.0,
        speed_rating="Slower",
        description=(
            "Heavy 23-block RRDBNet (4×). Maximum detail reconstruction for steady "
            "clips with strong analog reception."
        ),
        urls=(
            "https://huggingface.co/SceneWorks/real-esrgan-onnx/resolve/main/real_esrgan_x4.onnx",
        ),
        category="upscaler",
    ),
    "rife-4.9": ModelSpec(
        id="rife-4.9",
        name="RIFE 4.9 (AI Glitch Repair & 2× FPS)",
        filename="rife_4_9.onnx",
        scale=1,
        approx_mb=21.5,
        speed_rating="Ultra Fast (~53 fps)",
        description=(
            "AI frame interpolation on DirectML GPU. Replaces 1–4 frame RF dropouts, "
            "patches horizontal multipath tear bars, and powers 2× FPS interpolation."
        ),
        urls=(
            "https://huggingface.co/ngoqquyen/facefusion-extras/resolve/main/frame_interpolator/rife_4_9.onnx",
        ),
        category="interpolator",
    ),
    "fastdvdnet": ModelSpec(
        id="fastdvdnet",
        name="FastDVDnet (5-Frame AI RF Denoiser)",
        filename="fastdvdnet.onnx",
        scale=1,
        approx_mb=10.0,
        speed_rating="Very Fast (~35 fps)",
        description=(
            "Temporal 5-frame video AI denoiser on DirectML GPU. Removes persistent "
            "analog RF snow and chroma banding before upscaling."
        ),
        urls=(
            "https://huggingface.co/10dallasj/studiocast/resolve/main/open_video/video_denoise/Good%20Quality%20(FastDVDnet%20sigma15)/revisions/0895dcad878f44ff4b610e0569bf701c8e23566e675c22a9bb0d59b95dcfc7ac/model.onnx",
        ),
        category="denoiser",
    ),
    "animeganv3-shinkai": ModelSpec(
        id="animeganv3-shinkai",
        name="AnimeGANv3 Shinkai (AI Cel-Vivid)",
        filename="AnimeGANv3_Shinkai_37.onnx",
        scale=1,
        approx_mb=4.2,
        speed_rating="Very Fast (~39 fps)",
        description=(
            "Official AnimeGANv3 Shinkai model (~4.2 MB). Transforms FPV footage on "
            "DirectML GPU into vibrant cel-shaded anime game visuals."
        ),
        urls=(
            "https://github.com/TachibanaYoshino/AnimeGANv3/releases/download/v1.1.0/AnimeGANv3_Shinkai_37.onnx",
        ),
        category="style",
    ),
    "animeganv3-hayao": ModelSpec(
        id="animeganv3-hayao",
        name="AnimeGANv3 Hayao (AI Zelda/Ghibli)",
        filename="AnimeGANv3_Hayao_36.onnx",
        scale=1,
        approx_mb=4.2,
        speed_rating="Very Fast (~39 fps)",
        description=(
            "Official AnimeGANv3 Hayao model (~4.2 MB). Painterly Zelda / Studio Ghibli "
            "game world look with warm colors and smooth stylized surfaces."
        ),
        urls=(
            "https://github.com/TachibanaYoshino/AnimeGANv3/releases/download/v1.1.0/AnimeGANv3_Hayao_36.onnx",
        ),
        category="style",
    ),
}


def list_models(category: Optional[ModelCategory] = None) -> List[ModelSpec]:
    """Return built-in models (optionally filtered by category) plus custom .onnx upscalers."""
    ensure_dirs()
    models: List[ModelSpec] = [
        m for m in BUILTIN_MODELS.values() if category is None or m.category == category
    ]
    known_files = {m.filename.lower() for m in BUILTIN_MODELS.values()}

    if category is None or category == "upscaler":
        for onnx_file in sorted(MODELS_DIR.glob("*.onnx")):
            if onnx_file.name.lower() in known_files:
                continue
            stem = onnx_file.stem
            scale = 2 if ("2x" in stem.lower() or "x2" in stem.lower()) else 4
            models.append(
                ModelSpec(
                    id=stem,
                    name=f"{stem} (Custom ONNX)",
                    filename=onnx_file.name,
                    scale=scale,
                    approx_mb=round(onnx_file.stat().st_size / (1024 * 1024), 2),
                    speed_rating="Custom",
                    description=f"Custom ONNX model loaded from models/{onnx_file.name}",
                    urls=(),
                    category="upscaler",
                    custom=True,
                )
            )
    return models


def get_model_spec(model_id: str) -> ModelSpec:
    for spec in list_models():
        if spec.id == model_id or spec.filename == model_id:
            return spec
    raise ValueError(f"Unknown model: '{model_id}'. Available: {[m.id for m in list_models()]}")


def download_model(
    model_id: str,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    force: bool = False,
) -> Path:
    """Download a built-in ONNX model into models/ with atomic rename."""
    ensure_dirs()
    spec = get_model_spec(model_id)
    if spec.installed and not force:
        return spec.path
    if not spec.urls:
        raise RuntimeError(f"Model '{model_id}' has no download URL (custom model?).")

    tmp_path = spec.path.with_suffix(".onnx.part")
    last_err: Optional[Exception] = None

    for url in spec.urls:
        try:
            with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length") or 0)
                downloaded = 0
                with tmp_path.open("wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        if not chunk:
                            continue
                        f.write(chunk)
                        downloaded += len(chunk)
                        if progress_cb:
                            progress_cb(downloaded, total)
            if tmp_path.stat().st_size < 100_000:
                raise RuntimeError("Downloaded file is too small (invalid ONNX model).")
            tmp_path.replace(spec.path)
            return spec.path
        except Exception as exc:
            last_err = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    raise RuntimeError(f"Download failed for model '{model_id}': {last_err}")
