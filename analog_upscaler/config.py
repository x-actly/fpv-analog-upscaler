"""Configuration, workspace paths, and cross-vendor GPU hardware capability detection."""

from __future__ import annotations

import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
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

ALL_HW_ENCODERS = (
    "hevc_amf",
    "av1_amf",
    "h264_amf",
    "hevc_nvenc",
    "av1_nvenc",
    "h264_nvenc",
    "hevc_qsv",
    "av1_qsv",
    "h264_qsv",
)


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
    # Legacy AMF fields (kept for backwards compatibility)
    amf_encoders: List[str] = field(default_factory=list)
    amf_verified: Dict[str, bool] = field(default_factory=dict)
    # Cross-vendor hardware encoders (AMD AMF, NVIDIA NVENC, Intel QSV)
    hw_encoders_verified: Dict[str, bool] = field(default_factory=dict)
    detected_gpu_vendor: str = "CPU"
    software_encoders: List[str] = field(default_factory=list)
    onnx_providers: List[str] = field(default_factory=list)
    directml_available: bool = False
    has_libplacebo: bool = False
    has_cas: bool = False
    has_atadenoise: bool = False

    def best_encoder_for_codec(self, codec: str) -> str:
        """Select the best verified hardware encoder for 'hevc', 'av1', or 'h264', falling back to CPU."""
        v = self.hw_encoders_verified
        if codec == "hevc":
            for cand in ("hevc_amf", "hevc_nvenc", "hevc_qsv"):
                if v.get(cand, False):
                    return cand
            return "libx265"
        if codec == "av1":
            for cand in ("av1_amf", "av1_nvenc", "av1_qsv"):
                if v.get(cand, False):
                    return cand
            # Fallback to hardware HEVC before CPU
            for cand in ("hevc_amf", "hevc_nvenc", "hevc_qsv"):
                if v.get(cand, False):
                    return cand
            return "libx265"
        # h264
        for cand in ("h264_amf", "h264_nvenc", "h264_qsv"):
            if v.get(cand, False):
                return cand
        return "libx264"

    def to_dict(self) -> dict:
        return {
            "ffmpeg_path": self.ffmpeg_path,
            "ffprobe_path": self.ffprobe_path,
            "ffmpeg_version": self.ffmpeg_version,
            "amf_encoders": self.amf_encoders,
            "amf_verified": self.amf_verified,
            "hw_encoders_verified": self.hw_encoders_verified,
            "detected_gpu_vendor": self.detected_gpu_vendor,
            "best_hevc": self.best_encoder_for_codec("hevc"),
            "best_av1": self.best_encoder_for_codec("av1"),
            "best_h264": self.best_encoder_for_codec("h264"),
            "software_encoders": self.software_encoders,
            "onnx_providers": self.onnx_providers,
            "directml_available": self.directml_available,
            "has_libplacebo": self.has_libplacebo,
            "has_cas": self.has_cas,
            "has_atadenoise": self.has_atadenoise,
        }


_CACHED_HW: Optional[HardwareInfo] = None


def _test_encoder_runtime(ffmpeg_path: str, encoder: str) -> bool:
    """Run a 2-frame null encode to verify that a hardware encoder initializes on this machine."""
    pix_fmt = "nv12" if encoder.endswith("_qsv") else "yuv420p"
    cmd = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=256x256:d=0.08:r=30",
        "-frames:v",
        "2",
        "-pix_fmt",
        pix_fmt,
        "-c:v",
        encoder,
        "-f",
        "null",
        "-",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=12)
        return res.returncode == 0
    except Exception:
        return False


def detect_hardware(force_refresh: bool = False, verify_amf: bool = True) -> HardwareInfo:
    """Inspect local FFmpeg encoders (AMD AMF, NVIDIA NVENC, Intel QSV) and DirectML availability."""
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

            present_hw = [enc for enc in ALL_HW_ENCODERS if f" {enc} " in enc_out]
            info.amf_encoders = [e for e in present_hw if e.endswith("_amf")]

            if verify_amf and present_hw:
                with ThreadPoolExecutor(max_workers=len(present_hw)) as pool:
                    futures = {enc: pool.submit(_test_encoder_runtime, info.ffmpeg_path, enc) for enc in present_hw}
                    for enc, fut in futures.items():
                        ok = fut.result()
                        info.hw_encoders_verified[enc] = ok
                        if enc.endswith("_amf"):
                            info.amf_verified[enc] = ok
            else:
                for enc in present_hw:
                    info.hw_encoders_verified[enc] = True
                    if enc.endswith("_amf"):
                        info.amf_verified[enc] = True

            # Determine active hardware encoding vendor
            if any(info.hw_encoders_verified.get(e) for e in ("hevc_amf", "av1_amf", "h264_amf")):
                info.detected_gpu_vendor = "AMD"
            elif any(info.hw_encoders_verified.get(e) for e in ("hevc_nvenc", "av1_nvenc", "h264_nvenc")):
                info.detected_gpu_vendor = "NVIDIA"
            elif any(info.hw_encoders_verified.get(e) for e in ("hevc_qsv", "av1_qsv", "h264_qsv")):
                info.detected_gpu_vendor = "Intel"
            else:
                info.detected_gpu_vendor = "CPU"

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
