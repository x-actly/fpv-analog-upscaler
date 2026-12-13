"""Configuration, workspace paths, and hardware capability detection."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
OUTPUT_DIR = ROOT_DIR / "output"
PREVIEWS_DIR = ROOT_DIR / "previews"
UPLOADS_DIR = ROOT_DIR / "uploads"
MUSIC_DIR = ROOT_DIR / "music"
USER_PRESETS_PATH = ROOT_DIR / "user_presets.json"


def ensure_dirs() -> None:
    """Create runtime working directories if they do not exist."""
    for d in (MODELS_DIR, OUTPUT_DIR, PREVIEWS_DIR, UPLOADS_DIR, MUSIC_DIR):
        d.mkdir(parents=True, exist_ok=True)


def find_ffmpeg() -> str:
    """Locate ffmpeg executable (prefers bundled bin/ffmpeg.exe for portable builds)."""
    bundled = ROOT_DIR / "bin" / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    if bundled.exists():
        return str(bundled)
    env_path = os.environ.get("ANALOG_UPSCALER_FFMPEG")
    if env_path and Path(env_path).exists():
        return env_path
    found = shutil.which("ffmpeg")
    if not found:
        raise RuntimeError(
            "FFmpeg was not found in bin/ or PATH. Please install FFmpeg or set ANALOG_UPSCALER_FFMPEG."
        )
    return found


def find_ffprobe() -> str:
    """Locate ffprobe executable (prefers bundled bin/ffprobe.exe for portable builds)."""
    bundled = ROOT_DIR / "bin" / ("ffprobe.exe" if os.name == "nt" else "ffprobe")
    if bundled.exists():
        return str(bundled)
    env_path = os.environ.get("ANALOG_UPSCALER_FFPROBE")
    if env_path and Path(env_path).exists():
        return env_path
    found = shutil.which("ffprobe")
    if not found:
        ffmpeg = Path(find_ffmpeg())
        sibling = ffmpeg.with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
        if sibling.exists():
            return str(sibling)
        raise RuntimeError(
            "FFprobe was not found in bin/ or PATH. Please install FFmpeg including FFprobe."
        )
    return found


@dataclass
class HardwareInfo:
    ffmpeg_path: Optional[str] = None
    ffprobe_path: Optional[str] = None
    ffmpeg_version: str = ""
    amf_encoders: List[str] = field(default_factory=list)
    amf_verified: Dict[str, bool] = field(default_factory=dict)
    software_encoders: List[str] = field(default_factory=list)
    onnx_providers: List[str] = field(default_factory=list)
    directml_available: bool = False
    has_libplacebo: bool = False
    has_cas: bool = False
    has_atadenoise: bool = False

    def to_dict(self) -> dict:
        return {
            "ffmpeg_path": self.ffmpeg_path,
            "ffprobe_path": self.ffprobe_path,
            "ffmpeg_version": self.ffmpeg_version,
            "amf_encoders": self.amf_encoders,
            "amf_verified": self.amf_verified,
            "software_encoders": self.software_encoders,
            "onnx_providers": self.onnx_providers,
            "directml_available": self.directml_available,
            "has_libplacebo": self.has_libplacebo,
            "has_cas": self.has_cas,
            "has_atadenoise": self.has_atadenoise,
        }


_CACHED_HW: Optional[HardwareInfo] = None


def _test_encoder_runtime(ffmpeg_path: str, encoder: str) -> bool:
    """Run a 1-frame null encode to verify that a hardware encoder initializes on this GPU."""
    cmd = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=256x256:d=0.05:r=30",
        "-frames:v",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        encoder,
        "-f",
        "null",
        "-",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        return res.returncode == 0
    except Exception:
        return False


def detect_hardware(force_refresh: bool = False, verify_amf: bool = True) -> HardwareInfo:
    """Inspect local FFmpeg encoders/filters and ONNX Runtime DirectML availability."""
    global _CACHED_HW
    if _CACHED_HW is not None and not force_refresh:
        return _CACHED_HW

    info = HardwareInfo()

    try:
        info.ffmpeg_path = find_ffmpeg()
        info.ffprobe_path = find_ffprobe()
    except RuntimeError:
        info.ffmpeg_path = None

    if info.ffmpeg_path:
        try:
            ver = subprocess.run(
                [info.ffmpeg_path, "-version"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if ver.stdout:
                info.ffmpeg_version = ver.stdout.splitlines()[0].strip()
        except Exception:
            pass

        try:
            enc_out = subprocess.run(
                [info.ffmpeg_path, "-hide_banner", "-encoders"],
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout
            from concurrent.futures import ThreadPoolExecutor

            found_amf = [enc for enc in ("hevc_amf", "av1_amf", "h264_amf") if f" {enc} " in enc_out]
            info.amf_encoders.extend(found_amf)
            if verify_amf and found_amf:
                with ThreadPoolExecutor(max_workers=len(found_amf)) as pool:
                    futures = {enc: pool.submit(_test_encoder_runtime, info.ffmpeg_path, enc) for enc in found_amf}
                    for enc, fut in futures.items():
                        info.amf_verified[enc] = fut.result()
            else:
                for enc in found_amf:
                    info.amf_verified[enc] = True
            for enc in ("libx265", "libx264", "libsvtav1"):
                if f" {enc} " in enc_out:
                    info.software_encoders.append(enc)
        except Exception:
            pass

        try:
            flt_out = subprocess.run(
                [info.ffmpeg_path, "-hide_banner", "-filters"],
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout
            info.has_libplacebo = " libplacebo " in flt_out
            info.has_cas = " cas " in flt_out
            info.has_atadenoise = " atadenoise " in flt_out
        except Exception:
            pass

    try:
        import onnxruntime as ort

        info.onnx_providers = list(ort.get_available_providers())
        info.directml_available = "DmlExecutionProvider" in info.onnx_providers
    except Exception:
        info.onnx_providers = []
        info.directml_available = False

    _CACHED_HW = info
    return info
