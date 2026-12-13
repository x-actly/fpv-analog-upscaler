"""FFprobe-based video metadata inspection for analog FPV DVR files."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

from .config import find_ffprobe


class VideoInfo(BaseModel):
    path: str
    filename: str
    size_bytes: int
    duration: float
    width: int
    height: int
    fps: float
    nb_frames: int
    codec: str
    pix_fmt: str
    field_order: str
    is_interlaced: bool
    display_aspect_ratio: str
    has_audio: bool
    audio_codec: Optional[str] = None
    bitrate: Optional[int] = None


def _parse_fps(rate_str: str) -> float:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return 30.0
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        num, den = float(num_s), float(den_s)
        return round(num / den, 4) if den != 0 else 30.0
    return float(rate_str)


def probe_video(video_path: str | Path) -> VideoInfo:
    """Inspect an MP4/AVI/MOV video file using ffprobe."""
    path = Path(video_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    ffprobe = find_ffprobe()
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {res.stderr.strip()}")

    data = json.loads(res.stdout)
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise ValueError(f"No video stream found in: {path.name}")

    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    width = int(video_stream.get("width", 0))
    height = int(video_stream.get("height", 0))
    fps = _parse_fps(
        video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "30/1"
    )
    duration_raw = video_stream.get("duration") or fmt.get("duration") or "0"
    try:
        duration = float(duration_raw)
    except ValueError:
        duration = 0.0

    nb_frames_raw = video_stream.get("nb_frames")
    if nb_frames_raw and str(nb_frames_raw).isdigit():
        nb_frames = int(nb_frames_raw)
    else:
        nb_frames = max(1, int(round(duration * fps))) if duration > 0 else 0

    field_order = str(video_stream.get("field_order") or "progressive").lower()
    is_interlaced = field_order in ("tt", "bb", "tb", "bt")

    dar = str(video_stream.get("display_aspect_ratio") or "")
    if not dar or dar in ("0:1", "N/A"):
        from math import gcd

        g = gcd(width, height) if width and height else 1
        dar = f"{width // g}:{height // g}" if width and height else "4:3"

    bitrate_raw = fmt.get("bit_rate") or video_stream.get("bit_rate")
    bitrate = int(bitrate_raw) if bitrate_raw and str(bitrate_raw).isdigit() else None

    return VideoInfo(
        path=str(path),
        filename=path.name,
        size_bytes=path.stat().st_size,
        duration=round(duration, 3),
        width=width,
        height=height,
        fps=fps,
        nb_frames=nb_frames,
        codec=str(video_stream.get("codec_name") or "unknown"),
        pix_fmt=str(video_stream.get("pix_fmt") or "yuv420p"),
        field_order=field_order,
        is_interlaced=is_interlaced,
        display_aspect_ratio=dar,
        has_audio=audio_stream is not None,
        audio_codec=str(audio_stream.get("codec_name")) if audio_stream else None,
        bitrate=bitrate,
    )
