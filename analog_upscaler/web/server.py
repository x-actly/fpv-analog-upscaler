"""FastAPI backend for Analog FPV Upscaler Web GUI."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..config import OUTPUT_DIR, PREVIEWS_DIR, UPLOADS_DIR, detect_hardware, ensure_dirs
from ..models import download_model, list_models
from ..pipeline import ProgressUpdate, render_preview, upscale_video
from ..presets import PRESETS, UpscaleSettings
from ..probe import VideoInfo, probe_video

STATIC_DIR = Path(__file__).resolve().parent / "static"

ensure_dirs()

app = FastAPI(title="FPV Analog Upscaler (DirectML + AMD AMF)", version="0.2.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@dataclass
class JobState:
    id: str
    kind: str  # "preview" | "upscale" | "model_download"
    status: str = "queued"  # "queued" | "running" | "done" | "error" | "cancelled"
    stage: str = "init"
    percent: float = 0.0
    frame: int = 0
    total_frames: int = 0
    fps: float = 0.0
    eta_seconds: Optional[float] = None
    message: str = "Waiting to start..."
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "stage": self.stage,
            "percent": self.percent,
            "frame": self.frame,
            "total_frames": self.total_frames,
            "fps": self.fps,
            "eta_seconds": self.eta_seconds,
            "message": self.message,
            "result": self.result,
            "error": self.error,
        }


_JOBS: Dict[str, JobState] = {}
_JOBS_LOCK = threading.Lock()
_SOURCE_FILES: Dict[str, Path] = {}


def _sanitize_name(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_")
    return clean or "video.mp4"


def _register_source(path: Path) -> Tuple[str, VideoInfo]:
    info = probe_video(path)
    file_id = uuid.uuid4().hex[:12]
    _SOURCE_FILES[file_id] = path.resolve()
    return file_id, info


def _resolve_source(file_id: Optional[str], local_path: Optional[str]) -> Path:
    if file_id and file_id in _SOURCE_FILES:
        p = _SOURCE_FILES[file_id]
        if p.exists():
            return p
    if local_path:
        p = Path(local_path.strip().strip('"')).resolve()
        if p.exists() and p.is_file():
            return p
    raise HTTPException(status_code=404, detail="Source video not found. Please re-upload or check the local file path.")


class LocalProbeRequest(BaseModel):
    path: str


class PreviewRequest(BaseModel):
    file_id: Optional[str] = None
    local_path: Optional[str] = None
    start_seconds: float = 0.0
    duration_seconds: float = 5.0
    make_side_by_side: bool = True
    settings: UpscaleSettings


class UpscaleRequest(BaseModel):
    file_id: Optional[str] = None
    local_path: Optional[str] = None
    output_filename: Optional[str] = None
    settings: UpscaleSettings


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/status")
async def api_status() -> Dict[str, Any]:
    hw = detect_hardware(verify_amf=True)
    return {
        "hardware": hw.to_dict(),
        "presets": {k: v.model_dump() for k, v in PRESETS.items()},
        "models": [m.to_dict() for m in list_models(category="upscaler")],
        "rf_models": [
            m.to_dict()
            for m in list_models()
            if m.category in ("interpolator", "denoiser")
        ],
        "style_models": [
            m.to_dict()
            for m in list_models(category="style")
        ],
        "output_dir": str(OUTPUT_DIR),
    }


@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...)) -> Dict[str, Any]:
    ensure_dirs()
    safe_name = _sanitize_name(file.filename or "clip.mp4")
    unique_name = f"{uuid.uuid4().hex[:8]}_{safe_name}"
    dest = UPLOADS_DIR / unique_name

    try:
        with dest.open("wb") as f:
            while chunk := await file.read(1024 * 1024):
                f.write(chunk)
        file_id, info = _register_source(dest)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Could not read video: {exc}") from exc

    return {
        "file_id": file_id,
        "info": info.model_dump(),
        "video_url": f"/api/source/{file_id}",
    }


@app.post("/api/probe-local")
async def api_probe_local(req: LocalProbeRequest) -> Dict[str, Any]:
    raw = req.path.strip().strip('"')
    p = Path(raw).resolve()
    if not p.exists() or not p.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {p}")
    try:
        file_id, info = _register_source(p)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not inspect video: {exc}") from exc

    return {
        "file_id": file_id,
        "info": info.model_dump(),
        "video_url": f"/api/source/{file_id}",
    }


@app.get("/api/source/{file_id}")
async def api_source_video(file_id: str) -> FileResponse:
    p = _SOURCE_FILES.get(file_id)
    if not p or not p.exists():
        raise HTTPException(status_code=404, detail="Source not found.")
    return FileResponse(str(p), media_type="video/mp4")


@app.post("/api/models/{model_id}/download")
async def api_download_model(model_id: str) -> Dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    job = JobState(id=job_id, kind="model_download", status="running", stage="downloading_model", message=f"Downloading {model_id}...")
    with _JOBS_LOCK:
        _JOBS[job_id] = job

    def worker() -> None:
        try:
            def cb(done_b: int, total_b: int) -> None:
                pct = (done_b / total_b * 100.0) if total_b > 0 else 0.0
                job.percent = round(pct, 1)
                job.message = f"Downloading {model_id}: {done_b / 1048576:.1f} / {total_b / 1048576:.1f} MB"

            path = download_model(model_id, progress_cb=cb)
            job.percent = 100.0
            job.stage = "done"
            job.status = "done"
            job.message = f"Model '{model_id}' installed."
            job.result = {"model_id": model_id, "path": str(path)}
        except Exception as exc:
            job.status = "error"
            job.stage = "error"
            job.error = str(exc)
            job.message = f"Error: {exc}"

    threading.Thread(target=worker, daemon=True).start()
    return {"job_id": job_id}


@app.post("/api/preview")
async def api_preview(req: PreviewRequest) -> Dict[str, Any]:
    src_path = _resolve_source(req.file_id, req.local_path)
    job_id = uuid.uuid4().hex[:12]
    job = JobState(id=job_id, kind="preview", status="running", message="Starting 5-second preview...")
    with _JOBS_LOCK:
        _JOBS[job_id] = job

    preview_dir = PREVIEWS_DIR / job_id

    def worker() -> None:
        try:
            def cb(upd: ProgressUpdate) -> None:
                job.stage = upd.stage
                job.percent = upd.percent
                job.frame = upd.frame
                job.total_frames = upd.total_frames
                job.fps = upd.fps
                job.eta_seconds = upd.eta_seconds
                job.message = upd.message

            res = render_preview(
                input_path=src_path,
                preview_dir=preview_dir,
                settings=req.settings,
                start_seconds=req.start_seconds,
                duration_seconds=req.duration_seconds,
                make_side_by_side=req.make_side_by_side,
                progress_cb=cb,
                cancel_event=job.cancel_event,
            )
            job.status = "done"
            job.stage = "done"
            job.percent = 100.0
            job.message = f"5s preview ready in {res.elapsed_seconds}s"
            job.result = {
                "original_url": f"/api/previews/{job_id}/original.mp4",
                "upscaled_url": f"/api/previews/{job_id}/upscaled.mp4",
                "side_by_side_url": f"/api/previews/{job_id}/compare_sbs.mp4" if res.side_by_side_path else None,
                "width": res.width,
                "height": res.height,
                "start_seconds": res.start_seconds,
                "duration_seconds": res.duration_seconds,
                "elapsed_seconds": res.elapsed_seconds,
                "encoder_used": res.encoder_used,
                "used_directml": res.used_directml,
                "rf_dropouts_repaired": res.rf_dropouts_repaired,
                "rf_bands_repaired": res.rf_bands_repaired,
                "used_rife": res.used_rife,
                "used_fastdvdnet": res.used_fastdvdnet,
                "output_fps": res.output_fps,
                "game_style": res.game_style,
            }
        except InterruptedError:
            job.status = "cancelled"
            job.stage = "cancelled"
            job.message = "Preview cancelled."
        except Exception as exc:
            job.status = "error"
            job.stage = "error"
            job.error = str(exc)
            job.message = f"Error: {exc}"

    threading.Thread(target=worker, daemon=True).start()
    return {"job_id": job_id}


@app.post("/api/upscale")
async def api_upscale(req: UpscaleRequest) -> Dict[str, Any]:
    src_path = _resolve_source(req.file_id, req.local_path)
    ensure_dirs()

    base_stem = re.sub(r"^[0-9a-f]{8}_", "", src_path.stem)
    if req.output_filename:
        out_name = _sanitize_name(req.output_filename)
        if not out_name.lower().endswith(".mp4"):
            out_name += ".mp4"
    else:
        ts = time.strftime("%H%M%S")
        style_tag = f"_{req.settings.game_style}" if req.settings.game_style != "none" else ""
        fps_tag = "_2xfps" if req.settings.fps_boost_2x else ""
        out_name = f"{base_stem}_{req.settings.preset}{style_tag}{fps_tag}_{req.settings.target_resolution}_{ts}.mp4"

    out_path = OUTPUT_DIR / out_name
    job_id = uuid.uuid4().hex[:12]
    job = JobState(id=job_id, kind="upscale", status="running", message="Starting full render...")
    with _JOBS_LOCK:
        _JOBS[job_id] = job

    def worker() -> None:
        try:
            def cb(upd: ProgressUpdate) -> None:
                job.stage = upd.stage
                job.percent = upd.percent
                job.frame = upd.frame
                job.total_frames = upd.total_frames
                job.fps = upd.fps
                job.eta_seconds = upd.eta_seconds
                job.message = upd.message

            clean_settings = req.settings.model_copy(update={"preview_start": None, "preview_duration": None})
            res = upscale_video(
                input_path=src_path,
                output_path=out_path,
                settings=clean_settings,
                progress_cb=cb,
                cancel_event=job.cancel_event,
            )
            size_mb = round(res.output_path.stat().st_size / (1024 * 1024), 2)
            job.status = "done"
            job.stage = "done"
            job.percent = 100.0
            job.message = f"Done in {res.elapsed_seconds}s ({res.avg_fps} fps)"
            job.result = {
                "filename": res.output_path.name,
                "path": str(res.output_path),
                "download_url": f"/api/outputs/{res.output_path.name}",
                "size_mb": size_mb,
                "width": res.width,
                "height": res.height,
                "encoder_used": res.encoder_used,
                "elapsed_seconds": res.elapsed_seconds,
                "avg_fps": res.avg_fps,
                "frames_processed": res.frames_processed,
                "used_directml": res.used_directml,
                "rf_dropouts_repaired": res.rf_dropouts_repaired,
                "rf_bands_repaired": res.rf_bands_repaired,
                "used_rife": res.used_rife,
                "used_fastdvdnet": res.used_fastdvdnet,
                "output_fps": res.output_fps,
                "game_style": res.game_style,
            }
        except InterruptedError:
            job.status = "cancelled"
            job.stage = "cancelled"
            job.message = "Render cancelled."
            out_path.unlink(missing_ok=True)
        except Exception as exc:
            job.status = "error"
            job.stage = "error"
            job.error = str(exc)
            job.message = f"Error: {exc}"

    threading.Thread(target=worker, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
async def api_job_status(job_id: str) -> Dict[str, Any]:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job.to_dict()


@app.post("/api/jobs/{job_id}/cancel")
async def api_job_cancel(job_id: str) -> Dict[str, Any]:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    job.cancel_event.set()
    return {"ok": True, "job_id": job_id}


@app.get("/api/jobs/{job_id}/events")
async def api_job_events(job_id: str) -> StreamingResponse:
    if job_id not in _JOBS:
        raise HTTPException(status_code=404, detail="Job not found.")

    async def event_gen():
        last_payload = ""
        while True:
            job = _JOBS.get(job_id)
            if not job:
                break
            payload = json.dumps(job.to_dict(), ensure_ascii=False)
            if payload != last_payload:
                yield f"data: {payload}\n\n"
                last_payload = payload
            if job.status in ("done", "error", "cancelled"):
                break
            await asyncio.sleep(0.25)

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.get("/api/previews/{job_id}/{filename}")
async def api_get_preview(job_id: str, filename: str) -> FileResponse:
    if filename not in ("original.mp4", "upscaled.mp4", "compare_sbs.mp4"):
        raise HTTPException(status_code=400, detail="Invalid filename.")
    p = (PREVIEWS_DIR / job_id / filename).resolve()
    if not p.exists():
        raise HTTPException(status_code=404, detail="Preview file not found.")
    return FileResponse(str(p), media_type="video/mp4")


@app.get("/api/outputs")
async def api_list_outputs() -> List[Dict[str, Any]]:
    ensure_dirs()
    files = sorted(OUTPUT_DIR.glob("*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True)
    return [
        {
            "filename": f.name,
            "path": str(f),
            "size_mb": round(f.stat().st_size / (1024 * 1024), 2),
            "modified": f.stat().st_mtime,
            "download_url": f"/api/outputs/{f.name}",
        }
        for f in files[:30]
    ]


@app.get("/api/outputs/{filename}")
async def api_download_output(filename: str) -> FileResponse:
    safe = Path(filename).name
    p = (OUTPUT_DIR / safe).resolve()
    if not p.exists() or p.parent != OUTPUT_DIR.resolve():
        raise HTTPException(status_code=404, detail="Output file not found.")
    return FileResponse(str(p), media_type="video/mp4", filename=safe)


@app.post("/api/open-output-folder")
async def api_open_output_folder() -> Dict[str, Any]:
    ensure_dirs()
    try:
        if os.name == "nt":
            os.startfile(str(OUTPUT_DIR))  # type: ignore[attr-defined]
        return {"ok": True, "path": str(OUTPUT_DIR)}
    except Exception as exc:
        return {"ok": False, "path": str(OUTPUT_DIR), "error": str(exc)}
