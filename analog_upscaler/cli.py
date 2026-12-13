"""Command-line interface for FPV Analog Upscaler (DirectML GPU + AMD AMF)."""

from __future__ import annotations

import threading
import webbrowser
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)
from rich.table import Table

from . import __version__
from .config import OUTPUT_DIR, PREVIEWS_DIR, detect_hardware, ensure_dirs
from .models import download_model, list_models
from .pipeline import ProgressUpdate, render_preview, upscale_video
from .presets import PRESETS, get_preset_settings
from .probe import probe_video

console = Console()


@click.group()
@click.version_option(__version__, prog_name="fpv-analog-upscaler")
def main() -> None:
    """FPV Analog Upscaler for DirectML GPUs (AMD RX 7800 XT + AMD AMF)."""
    ensure_dirs()


@main.command()
def check() -> None:
    """Check DirectML GPU, hardware encoders (AMD AMF / NVIDIA NVENC / Intel QSV), and FFmpeg."""
    with console.status("[bold cyan]Checking DirectML GPU & hardware encoders (AMD / NVIDIA / Intel)..."):
        hw = detect_hardware(force_refresh=True, verify_amf=True)

    table = Table(title="System & GPU Check", show_header=True, header_style="bold cyan")
    table.add_column("Component", style="bold")
    table.add_column("Status")
    table.add_column("Details")

    table.add_row(
        "DirectML GPU (ONNX)",
        "[green]Active[/green]" if hw.directml_available else "[yellow]Unavailable (CPU fallback)[/yellow]",
        ", ".join(hw.onnx_providers) or "onnxruntime not installed",
    )
    table.add_row(
        "FFmpeg",
        "[green]Found[/green]" if hw.ffmpeg_path else "[red]Missing[/red]",
        hw.ffmpeg_version or (hw.ffmpeg_path or "-"),
    )
    table.add_row(
        "Active GPU Encoder Vendor",
        f"[green]{hw.detected_gpu_vendor}[/green]" if hw.detected_gpu_vendor != "CPU" else "[yellow]CPU Software[/yellow]",
        f"Auto HEVC={hw.best_encoder_for_codec('hevc')} | Auto AV1={hw.best_encoder_for_codec('av1')} | Auto H.264={hw.best_encoder_for_codec('h264')}",
    )

    vendor_groups = [
        ("AMD AMF", ("hevc_amf", "av1_amf", "h264_amf")),
        ("NVIDIA NVENC", ("hevc_nvenc", "av1_nvenc", "h264_nvenc")),
        ("Intel QSV", ("hevc_qsv", "av1_qsv", "h264_qsv")),
    ]
    for label, encs in vendor_groups:
        ready = [e for e in encs if hw.hw_encoders_verified.get(e, False)]
        if ready:
            table.add_row(label, "[green]Ready (Hardware)[/green]", ", ".join(ready))
        else:
            table.add_row(label, "[dim]Not present on this GPU[/dim]", "-")

    table.add_row(
        "Analog Filters",
        "[green]Complete[/green]" if (hw.has_atadenoise and hw.has_cas) else "[yellow]Partial[/yellow]",
        f"atadenoise={hw.has_atadenoise}, cas={hw.has_cas}, libplacebo={hw.has_libplacebo}",
    )

    console.print(table)


@main.command()
@click.argument("video", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def probe(video: Path) -> None:
    """Inspect technical metadata of an analog DVR video file."""
    info = probe_video(video)
    table = Table(title=f"Video Info: {info.filename}", show_header=False)
    table.add_column("Field", style="bold cyan")
    table.add_column("Value")
    table.add_row("Resolution", f"{info.width}×{info.height} (DAR {info.display_aspect_ratio})")
    table.add_row("Frame Rate", f"{info.fps} fps ({info.nb_frames} frames)")
    table.add_row("Duration", f"{info.duration:.2f} s")
    table.add_row("Codec / PixFmt", f"{info.codec} / {info.pix_fmt}")
    table.add_row("Interlaced", f"{'Yes' if info.is_interlaced else 'No'} ({info.field_order})")
    table.add_row("Audio", f"{info.audio_codec}" if info.has_audio else "No audio")
    table.add_row("File Size", f"{info.size_bytes / (1024 * 1024):.2f} MB")
    console.print(table)


@main.command()
def models() -> None:
    """List all available and installed ONNX AI models."""
    table = Table(title="ONNX Models (Upscalers, RF Filter & Game Styles)", header_style="bold cyan")
    table.add_column("ID", style="bold")
    table.add_column("Type")
    table.add_column("Name")
    table.add_column("Scale", justify="center")
    table.add_column("Speed")
    table.add_column("Status")

    cat_labels = {
        "upscaler": "Upscaler",
        "interpolator": "RF Glitch / 2× FPS (RIFE)",
        "denoiser": "RF Denoise",
        "style": "Game Style (AnimeGAN)",
    }
    for m in list_models():
        status = "[green]Installed[/green]" if m.installed else f"[dim]Download (~{m.approx_mb:.0f} MB)[/dim]"
        table.add_row(m.id, cat_labels.get(m.category, m.category), m.name, f"{m.scale}×", m.speed_rating, status)
    console.print(table)


@main.command("download-model")
@click.argument("model_id", default="realesr-general-x4v3")
@click.option("--force", is_flag=True, help="Re-download even if already installed.")
def download_model_cmd(model_id: str, force: bool) -> None:
    """Download an ONNX model into the models/ directory."""
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]{task.description}"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task(f"Downloading {model_id}...", total=None)

        def cb(done: int, total: int) -> None:
            if total > 0:
                progress.update(task_id, total=total, completed=done)
            else:
                progress.update(task_id, completed=done)

        path = download_model(model_id, progress_cb=cb, force=force)
    console.print(f"[green]Saved:[/green] {path}")


def _apply_cli_overrides(
    preset: str,
    resolution: Optional[str],
    aspect: Optional[str],
    encoder: Optional[str],
    quality: Optional[str],
    model: Optional[str],
    denoise: Optional[str],
    deinterlace: Optional[str],
    blend: Optional[float],
    sharpen: Optional[float],
    grain: Optional[int],
    no_color_boost: bool,
    rf_glitch_repair: Optional[bool] = None,
    rf_sensitivity: Optional[str] = None,
    ai_denoise: Optional[bool] = None,
    ai_denoise_sigma: Optional[int] = None,
    game_style: Optional[str] = None,
    game_intensity: Optional[float] = None,
    game_hud: Optional[str] = None,
    callsign: Optional[str] = None,
    no_hud_crosshair: bool = False,
    no_hud_speed: bool = False,
    no_hud_timer: bool = False,
    fps_boost_2x: Optional[bool] = None,
    trim_start: Optional[float] = None,
    trim_end: Optional[float] = None,
    audio_mode: Optional[str] = None,
    music: Optional[Path] = None,
    music_volume: Optional[float] = None,
    music_fade: Optional[float] = None,
):
    settings = get_preset_settings(preset)
    if resolution:
        settings.target_resolution = resolution  # type: ignore[assignment]
    if aspect:
        settings.aspect_mode = aspect  # type: ignore[assignment]
    if encoder:
        settings.encoder = encoder  # type: ignore[assignment]
    if quality:
        settings.quality = quality  # type: ignore[assignment]
    if model:
        settings.model_id = model
    if denoise:
        settings.denoise = denoise  # type: ignore[assignment]
    if deinterlace:
        settings.deinterlace = deinterlace  # type: ignore[assignment]
    if blend is not None:
        settings.ai_blend = blend
    if sharpen is not None:
        settings.sharpen = sharpen
    if grain is not None:
        settings.grain = grain
    if no_color_boost:
        settings.color_boost = False
    if rf_glitch_repair is not None:
        settings.rf_glitch_repair = rf_glitch_repair
    if rf_sensitivity:
        settings.rf_glitch_sensitivity = rf_sensitivity  # type: ignore[assignment]
    if ai_denoise is not None:
        settings.ai_denoise = ai_denoise
    if ai_denoise_sigma is not None:
        settings.ai_denoise_sigma = ai_denoise_sigma
    if game_style:
        settings.game_style = game_style  # type: ignore[assignment]
    if game_intensity is not None:
        settings.game_intensity = game_intensity
    if game_hud:
        settings.game_hud = game_hud  # type: ignore[assignment]
    if callsign:
        settings.game_hud_callsign = callsign
    if no_hud_crosshair:
        settings.game_hud_crosshair = False
    if no_hud_speed:
        settings.game_hud_speed = False
    if no_hud_timer:
        settings.game_hud_timer = False
    if fps_boost_2x is not None:
        settings.fps_boost_2x = fps_boost_2x
    if trim_start is not None:
        settings.trim_start = trim_start
    if trim_end is not None:
        settings.trim_end = trim_end
    if audio_mode:
        settings.audio_mode = audio_mode  # type: ignore[assignment]
    if music is not None:
        settings.audio_mode = "music"
        settings.music_path = str(music.resolve())
    if music_volume is not None:
        settings.music_volume = music_volume
    if music_fade is not None:
        settings.music_fade = music_fade
    return settings


@main.command()
@click.argument("video", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path), default=None)
@click.option("--preset", default="fpv-balanced", show_default=True, help="Built-in or custom preset ID")
@click.option("--resolution", type=click.Choice(["1080p", "1440p", "4k", "native_2x", "native_4x"]), default=None)
@click.option("--aspect", type=click.Choice(["keep", "pillarbox_16_9", "stretch_16_9", "vertical_9_16_blur", "vertical_9_16_crop"]), default=None)
@click.option(
    "--encoder",
    type=click.Choice([
        "auto_hevc", "auto_av1", "auto_h264",
        "hevc_amf", "av1_amf", "h264_amf",
        "hevc_nvenc", "av1_nvenc", "h264_nvenc",
        "hevc_qsv", "av1_qsv", "h264_qsv",
        "libx265", "libx264",
    ]),
    default=None,
)
@click.option("--quality", type=click.Choice(["balanced", "high", "archival"]), default=None)
@click.option("--model", default=None, help="ONNX model ID (e.g. realesr-general-x4v3, real-esrgan-x2)")
@click.option("--denoise", type=click.Choice(["off", "light", "medium", "strong"]), default=None)
@click.option("--deinterlace", type=click.Choice(["auto", "on", "off", "bob_60fps"]), default=None)
@click.option("--blend", type=click.FloatRange(0.0, 1.0), default=None, help="AI blend ratio 0.0..1.0")
@click.option("--sharpen", type=click.FloatRange(0.0, 1.0), default=None, help="AMD CAS sharpen strength 0.0..1.0")
@click.option("--grain", type=click.IntRange(0, 15), default=None, help="Subtle anti-banding film grain 0..15")
@click.option("--no-color-boost", is_flag=True, help="Disable analog contrast/saturation lift")
@click.option("--rf-glitch-repair/--no-rf-glitch-repair", default=None, help="AI RF dropout & tear-bar repair (RIFE)")
@click.option("--rf-sensitivity", type=click.Choice(["low", "medium", "high"]), default=None, help="RF glitch detection sensitivity")
@click.option("--ai-denoise/--no-ai-denoise", default=None, help="5-frame AI RF denoiser (FastDVDnet DirectML)")
@click.option("--ai-denoise-sigma", type=click.IntRange(5, 50), default=None, help="FastDVDnet noise strength (5..50)")
@click.option("--game-style", type=click.Choice(["none", "borderlands", "anime_shinkai", "anime_hayao", "bodycam", "cyberpunk", "ps2_arcade", "pixel_retro"]), default=None, help="Apply video-game visual style")
@click.option("--game-intensity", type=click.FloatRange(0.1, 1.0), default=None, help="Game style intensity (0.1..1.0)")
@click.option("--game-hud", type=click.Choice(["off", "arcade", "scifi", "retro"]), default=None, help="Motion-reactive Game HUD overlay")
@click.option("--callsign", default=None, help="Pilot callsign for HUD / Bodycam stamp (e.g. AIR65)")
@click.option("--no-hud-crosshair", is_flag=True, help="Hide center crosshair in Game HUD")
@click.option("--no-hud-speed", is_flag=True, help="Hide speed/score gauge in Game HUD")
@click.option("--no-hud-timer", is_flag=True, help="Hide timer / Bodycam REC timestamp")
@click.option("--fps-boost/--no-fps-boost", default=None, help="2× FPS interpolation via RIFE AI (e.g. 30 -> 60 fps)")
@click.option("--trim-start", type=float, default=None, help="Trim start time in seconds")
@click.option("--trim-end", type=float, default=None, help="Trim end time in seconds")
@click.option("--audio-mode", type=click.Choice(["keep", "mute", "denoise", "music"]), default=None, help="Audio processing mode")
@click.option("--music", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None, help="Background music file (MP3/WAV)")
@click.option("--music-volume", type=click.FloatRange(0.0, 2.0), default=None, help="Music volume multiplier")
@click.option("--music-fade", type=click.FloatRange(0.0, 10.0), default=None, help="Music fade-in/out duration in seconds")
def upscale(
    video: Path,
    output: Optional[Path],
    preset: str,
    resolution: Optional[str],
    aspect: Optional[str],
    encoder: Optional[str],
    quality: Optional[str],
    model: Optional[str],
    denoise: Optional[str],
    deinterlace: Optional[str],
    blend: Optional[float],
    sharpen: Optional[float],
    grain: Optional[int],
    no_color_boost: bool,
    rf_glitch_repair: Optional[bool],
    rf_sensitivity: Optional[str],
    ai_denoise: Optional[bool],
    ai_denoise_sigma: Optional[int],
    game_style: Optional[str],
    game_intensity: Optional[float],
    game_hud: Optional[str],
    callsign: Optional[str],
    no_hud_crosshair: bool,
    no_hud_speed: bool,
    no_hud_timer: bool,
    fps_boost: Optional[bool],
    trim_start: Optional[float],
    trim_end: Optional[float],
    audio_mode: Optional[str],
    music: Optional[Path],
    music_volume: Optional[float],
    music_fade: Optional[float],
) -> None:
    """Upscale and enhance an analog FPV MP4 recording."""
    settings = _apply_cli_overrides(
        preset,
        resolution,
        aspect,
        encoder,
        quality,
        model,
        denoise,
        deinterlace,
        blend,
        sharpen,
        grain,
        no_color_boost,
        rf_glitch_repair=rf_glitch_repair,
        rf_sensitivity=rf_sensitivity,
        ai_denoise=ai_denoise,
        ai_denoise_sigma=ai_denoise_sigma,
        game_style=game_style,
        game_intensity=game_intensity,
        game_hud=game_hud,
        callsign=callsign,
        no_hud_crosshair=no_hud_crosshair,
        no_hud_speed=no_hud_speed,
        no_hud_timer=no_hud_timer,
        fps_boost_2x=fps_boost,
        trim_start=trim_start,
        trim_end=trim_end,
        audio_mode=audio_mode,
        music=music,
        music_volume=music_volume,
        music_fade=music_fade,
    )
    if output is None:
        style_tag = f"_{settings.game_style}" if settings.game_style != "none" else ""
        fps_tag = "_2xfps" if settings.fps_boost_2x else ""
        vert_tag = "_9x16" if settings.aspect_mode.startswith("vertical_") else ""
        output = OUTPUT_DIR / f"{video.stem}_{settings.preset}{style_tag}{fps_tag}{vert_tag}_{settings.target_resolution}.mp4"

    rf_info = []
    if settings.rf_glitch_repair:
        rf_info.append(f"RIFE-Glitch({settings.rf_glitch_sensitivity})")
    if settings.ai_denoise:
        rf_info.append(f"FastDVDnet(σ={settings.ai_denoise_sigma})")
    rf_str = ", ".join(rf_info) if rf_info else "Off"
    game_str = f"{settings.game_style} (HUD: {settings.game_hud}, 2×FPS: {'Yes' if settings.fps_boost_2x else 'No'})"
    preset_label = PRESETS[settings.preset].name if settings.preset in PRESETS else settings.preset

    console.print(
        Panel.fit(
            f"[bold]{video.name}[/bold] → [cyan]{output.name}[/cyan]\n"
            f"Preset: [green]{preset_label}[/green] | "
            f"Target: {settings.target_resolution} ({settings.aspect_mode}) | "
            f"Encoder: {settings.encoder} | Audio: {settings.audio_mode}\n"
            f"RF Filter: [magenta]{rf_str}[/magenta] | Game Style: [yellow]{game_str}[/yellow]",
            title="FPV Analog Upscaler",
        )
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]{task.fields[msg]}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task("upscale", total=100.0, msg="Starting...")

        def cb(upd: ProgressUpdate) -> None:
            progress.update(task_id, completed=upd.percent, msg=upd.message)

        res = upscale_video(video, output, settings, progress_cb=cb)

    console.print(
        f"[bold green]Done![/bold green] {res.output_path}\n"
        f"Resolution: {res.width}×{res.height} @ {res.output_fps} fps | Encoder: {res.encoder_used} | "
        f"DirectML GPU: {'Yes' if res.used_directml else 'No (FFmpeg)'} | "
        f"Time: {res.elapsed_seconds}s ({res.avg_fps} fps)\n"
        f"RF Repair: {res.rf_dropouts_repaired} dropout frames replaced, "
        f"{res.rf_bands_repaired} tear-bar frames patched"
    )


@main.command()
@click.argument("video", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--preset", type=click.Choice(list(PRESETS.keys())), default="fpv-balanced", show_default=True)
@click.option("--start", type=float, default=0.0, show_default=True, help="Start timestamp in seconds")
@click.option("--duration", type=float, default=5.0, show_default=True, help="Preview length in seconds")
@click.option("--resolution", type=click.Choice(["1080p", "1440p", "4k", "native_2x", "native_4x"]), default=None)
@click.option("--rf-glitch-repair/--no-rf-glitch-repair", default=None, help="AI RF dropout & tear-bar repair (RIFE)")
@click.option("--ai-denoise/--no-ai-denoise", default=None, help="5-frame AI RF denoiser (FastDVDnet)")
@click.option("--game-style", type=click.Choice(["none", "borderlands", "anime_shinkai", "anime_hayao", "bodycam", "cyberpunk", "ps2_arcade", "pixel_retro"]), default=None)
@click.option("--fps-boost/--no-fps-boost", default=None)
@click.option("--sbs", is_flag=True, default=True, help="Also render a split-screen comparison MP4")
def preview(
    video: Path,
    preset: str,
    start: float,
    duration: float,
    resolution: Optional[str],
    rf_glitch_repair: Optional[bool],
    ai_denoise: Optional[bool],
    game_style: Optional[str],
    fps_boost: Optional[bool],
    sbs: bool,
) -> None:
    """Render a 5-second Before/After preview clip."""
    settings = get_preset_settings(preset)  # type: ignore[arg-type]
    if resolution:
        settings.target_resolution = resolution  # type: ignore[assignment]
    if rf_glitch_repair is not None:
        settings.rf_glitch_repair = rf_glitch_repair
    if ai_denoise is not None:
        settings.ai_denoise = ai_denoise
    if game_style:
        settings.game_style = game_style  # type: ignore[assignment]
    if fps_boost is not None:
        settings.fps_boost_2x = fps_boost

    out_dir = PREVIEWS_DIR / f"{video.stem}_{preset}_{int(start)}s"
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]{task.fields[msg]}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task("preview", total=100.0, msg="Rendering 5s preview...")

        def cb(upd: ProgressUpdate) -> None:
            progress.update(task_id, completed=upd.percent, msg=upd.message)

        res = render_preview(
            video,
            out_dir,
            settings,
            start_seconds=start,
            duration_seconds=duration,
            make_side_by_side=sbs,
            progress_cb=cb,
        )

    console.print(f"[bold green]Preview finished ({res.elapsed_seconds}s)![/bold green]")
    console.print(f"  Original:     {res.original_path}")
    console.print(f"  Upscaled:     {res.upscaled_path}")
    if res.side_by_side_path:
        console.print(f"  Split-Screen: {res.side_by_side_path}")
    console.print(
        f"  RF Repair:    {res.rf_dropouts_repaired} dropouts replaced, {res.rf_bands_repaired} tear bars patched"
    )


@main.command()
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8765, show_default=True, type=int)
@click.option("--no-browser", is_flag=True, help="Do not automatically open the browser")
def gui(host: str, port: int, no_browser: bool) -> None:
    """Launch the local Web GUI with drag-and-drop and interactive A/B preview slider."""
    import uvicorn

    url = f"http://{host}:{port}"
    console.print(
        Panel.fit(
            f"[bold green]FPV Analog Upscaler Web GUI is running![/bold green]\n"
            f"URL: [bold cyan]{url}[/bold cyan]\n"
            f"Press [bold]Ctrl+C[/bold] to stop",
            title="FPV Analog Upscaler",
        )
    )
    if not no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    uvicorn.run("analog_upscaler.web.server:app", host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
