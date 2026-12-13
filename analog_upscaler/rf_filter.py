"""AI RF Interference Filtering for 5.8 GHz Analog FPV DVR (RX 7800 XT DirectML).

Two complementary stages:
1. RF Glitch & Tear-Line Repair (RIFE 4.9 DirectML + Horizontal Static Band Masking):
   - Detects sudden 1-4 frame RF dropouts / static flashes using row-wise high-frequency
     noise & vertical discontinuity relative to temporal neighbors (immune to fast yaw/roll
     and static Betaflight OSD).
   - Replaces full dropout frames with RIFE AI interpolated frames from clean neighbors.
   - Patches partial horizontal static/multipath tear bars by blending ONLY the affected
     rows from the RIFE motion-compensated midpoint frame (keeping OSD & clean image intact).
2. 5-Frame Temporal AI RF Denoiser (FastDVDnet ONNX DirectML):
   - Uses a 5-frame sliding window [t-2, t-1, t, t+1, t+2] + configurable sigma noise_map
     to remove persistent analog RF snow & chroma banding before upscaling (~35 fps on RX 7800 XT).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Deque, Iterator, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort


def _create_dml_session(model_path: Path, device_id: int = 0) -> Tuple[ort.InferenceSession, bool]:
    sess_options = ort.SessionOptions()
    sess_options.enable_mem_pattern = False
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    avail = ort.get_available_providers()
    providers: list = []
    if "DmlExecutionProvider" in avail:
        providers.append(("DmlExecutionProvider", {"device_id": device_id}))
    providers.append("CPUExecutionProvider")

    sess = ort.InferenceSession(str(model_path), sess_options=sess_options, providers=providers)
    return sess, "DmlExecutionProvider" in sess.get_providers()


class RifeInterpolator:
    """RIFE 4.9 ONNX frame interpolator running via DirectML on RX 7800 XT (~50 fps at 480p)."""

    def __init__(self, model_path: str | Path, device_id: int = 0) -> None:
        self.model_path = Path(model_path).resolve()
        if not self.model_path.exists():
            raise FileNotFoundError(f"RIFE model not found: {self.model_path}")
        self.session, self.using_directml = _create_dml_session(self.model_path, device_id=device_id)
        ins = self.session.get_inputs()
        self.in_names = [i.name for i in ins]
        self.out_name = self.session.get_outputs()[0].name

    def interpolate(self, frame0: np.ndarray, frame1: np.ndarray, timestep: float = 0.5) -> np.ndarray:
        """Synthesize intermediate RGB uint8 frame at `timestep` in (0, 1)."""
        h, w, _ = frame0.shape
        pad_h = (32 - h % 32) % 32
        pad_w = (32 - w % 32) % 32

        if pad_h or pad_w:
            f0 = cv2.copyMakeBorder(frame0, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
            f1 = cv2.copyMakeBorder(frame1, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
        else:
            f0, f1 = frame0, frame1

        hp, wp = f0.shape[:2]
        t0 = np.empty((1, 3, hp, wp), dtype=np.float32)
        t1 = np.empty((1, 3, hp, wp), dtype=np.float32)
        np.multiply(f0.transpose(2, 0, 1), 1.0 / 255.0, out=t0[0], casting="unsafe")
        np.multiply(f1.transpose(2, 0, 1), 1.0 / 255.0, out=t1[0], casting="unsafe")

        if len(self.in_names) >= 3:
            feed = {
                self.in_names[0]: t0,
                self.in_names[1]: t1,
                self.in_names[2]: np.array([float(timestep)], dtype=np.float32),
            }
        elif len(self.in_names) == 2:
            feed = {self.in_names[0]: t0, self.in_names[1]: t1}
        else:
            feed = {self.in_names[0]: np.concatenate([t0, t1], axis=1)}

        out = self.session.run([self.out_name], feed)[0][0]
        np.clip(out, 0.0, 1.0, out=out)
        out *= 255.0
        out += 0.5
        rgb = np.ascontiguousarray(out.astype(np.uint8).transpose(1, 2, 0))
        return rgb[:h, :w] if (pad_h or pad_w) else rgb

    def close(self) -> None:
        self.session = None  # type: ignore[assignment]


class FastDVDnetDenoiser:
    """5-Frame Temporal Video Denoiser (FastDVDnet ONNX) on RX 7800 XT DirectML (~35 fps at 480p)."""

    def __init__(self, model_path: str | Path, sigma: float = 20.0, device_id: int = 0) -> None:
        self.model_path = Path(model_path).resolve()
        if not self.model_path.exists():
            raise FileNotFoundError(f"FastDVDnet model not found: {self.model_path}")
        self.sigma = float(np.clip(sigma, 3.0, 55.0))
        self.session, self.using_directml = _create_dml_session(self.model_path, device_id=device_id)
        ins = self.session.get_inputs()
        self.noisy_name = ins[0].name
        self.map_name = ins[1].name if len(ins) > 1 else None
        self.out_name = self.session.get_outputs()[0].name
        self._cached_map_shape: Optional[Tuple[int, int]] = None
        self._cached_noise_map: Optional[np.ndarray] = None

    def _get_noise_map(self, hp: int, wp: int) -> np.ndarray:
        if self._cached_map_shape != (hp, wp) or self._cached_noise_map is None:
            self._cached_noise_map = np.full((1, 1, hp, wp), self.sigma / 255.0, dtype=np.float32)
            self._cached_map_shape = (hp, wp)
        return self._cached_noise_map

    def denoise_window(self, frames5: List[np.ndarray]) -> np.ndarray:
        """Denoise the center frame of 5 consecutive RGB uint8 frames [t-2, t-1, t, t+1, t+2]."""
        h, w, _ = frames5[2].shape
        pad_h = (4 - h % 4) % 4
        pad_w = (4 - w % 4) % 4
        hp, wp = h + pad_h, w + pad_w

        stack = np.empty((1, 15, hp, wp), dtype=np.float32)
        for idx, f in enumerate(frames5):
            fp = cv2.copyMakeBorder(f, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101) if (pad_h or pad_w) else f
            np.multiply(fp.transpose(2, 0, 1), 1.0 / 255.0, out=stack[0, idx * 3 : (idx + 1) * 3], casting="unsafe")

        feed = {self.noisy_name: stack}
        if self.map_name is not None:
            feed[self.map_name] = self._get_noise_map(hp, wp)

        out = self.session.run([self.out_name], feed)[0][0]
        np.clip(out, 0.0, 1.0, out=out)
        out *= 255.0
        out += 0.5
        rgb = np.ascontiguousarray(out.astype(np.uint8).transpose(1, 2, 0))
        return rgb[:h, :w] if (pad_h or pad_w) else rgb

    def close(self) -> None:
        self.session = None  # type: ignore[assignment]


@dataclass
class RFStats:
    frames_seen: int = 0
    dropouts_repaired: int = 0
    band_frames_repaired: int = 0
    fastdvdnet_frames: int = 0
    used_rife: bool = False
    used_fastdvdnet: bool = False


def _row_rf_signature(frame_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-row analog RF interference signatures:
    - row_hf: horizontal pixel-to-pixel high-frequency jump (spikes on RF snow/tears)
    - row_vj: vertical row discontinuity vs. above/below rows (spikes on tear lines/sync bars)
    - row_sat: fraction of near-clipped white/black pixels in each row (RF flash bars)
    """
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Horizontal high-frequency energy
    row_hf = np.abs(gray[:, 1:] - gray[:, :-1]).mean(axis=1)
    # Vertical row jump relative to immediate neighbors
    v_pred = np.empty_like(gray)
    v_pred[1:-1] = 0.5 * (gray[:-2] + gray[2:])
    v_pred[0] = gray[1]
    v_pred[-1] = gray[-2]
    row_vj = np.abs(gray - v_pred).mean(axis=1)
    # Clipped pure-white / pure-black snow bursts
    row_sat = ((gray >= 246.0) | (gray <= 8.0)).mean(axis=1)
    return row_hf, row_vj, row_sat


def _optical_flow_midpoint(f0: np.ndarray, f1: np.ndarray, t: float = 0.5) -> np.ndarray:
    """Fast OpenCV DIS optical-flow fallback when RIFE is unavailable."""
    g0 = cv2.cvtColor(f0, cv2.COLOR_RGB2GRAY)
    g1 = cv2.cvtColor(f1, cv2.COLOR_RGB2GRAY)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    flow_fwd = dis.calc(g0, g1, None)
    flow_bwd = dis.calc(g1, g0, None)

    h, w = g0.shape
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map0_x = grid_x - flow_fwd[:, :, 0] * t
    map0_y = grid_y - flow_fwd[:, :, 1] * t
    map1_x = grid_x - flow_bwd[:, :, 0] * (1.0 - t)
    map1_y = grid_y - flow_bwd[:, :, 1] * (1.0 - t)

    w0 = cv2.remap(f0, map0_x, map0_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    w1 = cv2.remap(f1, map1_x, map1_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return cv2.addWeighted(w0, 1.0 - t, w1, t, 0.0)


class RFInterferenceProcessor:
    """Streaming 2-stage AI RF interference filter:
    Stage 1: Glitch & tear-line detection + RIFE AI frame/band repair
    Stage 2: FastDVDnet 5-frame temporal AI denoiser
    """

    def __init__(
        self,
        enable_glitch_repair: bool = True,
        glitch_sensitivity: str = "medium",  # "low" | "medium" | "high"
        max_dropout_frames: int = 4,
        rife_model_path: Optional[Path] = None,
        enable_ai_denoise: bool = True,
        ai_denoise_sigma: float = 20.0,
        fastdvdnet_model_path: Optional[Path] = None,
        device_id: int = 0,
    ) -> None:
        self.enable_glitch_repair = enable_glitch_repair
        self.glitch_sensitivity = glitch_sensitivity
        self.max_dropout_frames = max(1, min(6, int(max_dropout_frames)))
        self.enable_ai_denoise = enable_ai_denoise
        self.stats = RFStats()

        # Threshold presets tuned for 5.8 GHz analog FPV (BetaFPV Air65 / C03)
        # (row_spike_abs, row_spike_ratio, full_dropout_row_frac, band_min_row_frac)
        self._thresh = {
            "low": (16.0, 1.65, 0.48, 0.015),
            "medium": (11.0, 1.45, 0.36, 0.010),
            "high": (7.5, 1.30, 0.28, 0.008),
        }.get(glitch_sensitivity, (11.0, 1.45, 0.36, 0.010))

        self.rife: Optional[RifeInterpolator] = None
        if enable_glitch_repair and rife_model_path is not None and Path(rife_model_path).exists():
            self.rife = RifeInterpolator(rife_model_path, device_id=device_id)
            self.stats.used_rife = self.rife.using_directml

        self.denoiser: Optional[FastDVDnetDenoiser] = None
        if enable_ai_denoise and fastdvdnet_model_path is not None and Path(fastdvdnet_model_path).exists():
            self.denoiser = FastDVDnetDenoiser(fastdvdnet_model_path, sigma=ai_denoise_sigma, device_id=device_id)
            self.stats.used_fastdvdnet = self.denoiser.using_directml

    def _synthesize(self, f0: np.ndarray, f1: np.ndarray, t: float) -> np.ndarray:
        if self.rife is not None:
            return self.rife.interpolate(f0, f1, timestep=t)
        return _optical_flow_midpoint(f0, f1, t=t)

    def _detect_row_glitches(
        self,
        sigs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
        idx: int,
        past_sigs: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    ) -> Tuple[np.ndarray, bool]:
        """Return (glitched_row_bool_mask, is_full_frame_dropout) for frame `idx`."""
        hf, vj, sat = sigs[idx]
        # Gather temporal neighborhood from both past clean frames and lookahead buffer
        n = len(sigs)
        nbrs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        if past_sigs and idx == 0:
            nbrs.extend(past_sigs[-3:])
        for j in range(max(0, idx - 3), min(n, idx + 4)):
            if j != idx:
                nbrs.append(sigs[j])
        if not nbrs:
            return np.zeros(len(hf), dtype=bool), False

        med_hf = np.median([s[0] for s in nbrs], axis=0)
        med_vj = np.median([s[1] for s in nbrs], axis=0)
        med_sat = np.median([s[2] for s in nbrs], axis=0)

        spike_abs, spike_ratio, full_frac, _ = self._thresh

        # A row is glitched if horizontal snow or vertical tear jumps sharply above temporal median
        hf_spike = ((hf - med_hf) > spike_abs) & (hf > (med_hf * spike_ratio + 4.0))
        vj_spike = ((vj - med_vj) > (spike_abs * 0.85)) & (vj > (med_vj * spike_ratio + 3.5))
        sat_spike = ((sat - med_sat) > 0.35) & (sat > 0.45)

        row_mask = hf_spike | vj_spike | sat_spike

        # Also catch sudden uniform black/gray/white signal blackout frames
        global_hf_drop = (hf.mean() < 1.2) and (med_hf.mean() > 5.0)
        global_snow_burst = ((hf.mean() - med_hf.mean()) > spike_abs * 1.1) and (
            hf.mean() > med_hf.mean() * spike_ratio
        )

        bad_frac = float(row_mask.mean())
        is_full_dropout = (bad_frac >= full_frac) or global_hf_drop or global_snow_burst
        return row_mask, is_full_dropout

    def _patch_horizontal_bands(
        self,
        frame: np.ndarray,
        prev_clean: np.ndarray,
        next_clean: np.ndarray,
        row_mask: np.ndarray,
    ) -> np.ndarray:
        """Replace only glitched horizontal bands using RIFE motion-compensated midpoint."""
        h = frame.shape[0]
        # Dilate row mask vertically by ±3 rows and feather smoothly so seams vanish
        mask_u8 = (row_mask.astype(np.uint8) * 255).reshape(h, 1)
        kernel = np.ones((7, 1), np.uint8)
        dilated = cv2.dilate(mask_u8, kernel, iterations=1)
        soft_1d = cv2.GaussianBlur(dilated.astype(np.float32) / 255.0, (1, 9), 0)
        alpha = np.clip(soft_1d, 0.0, 1.0).reshape(h, 1, 1)

        mid = self._synthesize(prev_clean, next_clean, 0.5)
        blended = frame.astype(np.float32) * (1.0 - alpha) + mid.astype(np.float32) * alpha
        return np.clip(blended + 0.5, 0, 255).astype(np.uint8)

    def _stream_glitch_repair(self, frames_iter: Iterator[np.ndarray]) -> Iterator[np.ndarray]:
        """Streaming chunked/windowed glitch repair with O(max_dropout) lookahead."""
        if not self.enable_glitch_repair:
            yield from frames_iter
            return

        # Keep a small sliding buffer of frames + precomputed row signatures
        lookahead = self.max_dropout_frames + 4
        buf_frames: List[np.ndarray] = []
        buf_sigs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        past_sigs: Deque[Tuple[np.ndarray, np.ndarray, np.ndarray]] = deque(maxlen=3)
        last_clean: Optional[np.ndarray] = None

        _, _, _, min_band_frac = self._thresh

        def process_head(flushing: bool) -> Iterator[np.ndarray]:
            nonlocal last_clean
            while buf_frames:
                if not flushing and len(buf_frames) < lookahead:
                    break

                # Evaluate head frame (index 0)
                mask0, is_full0 = self._detect_row_glitches(buf_sigs, 0, past_sigs=list(past_sigs))

                if is_full0 and last_clean is not None:
                    # Measure length of consecutive full dropout run
                    run_len = 1
                    while run_len < len(buf_frames) and run_len <= self.max_dropout_frames:
                        _, next_full = self._detect_row_glitches(buf_sigs, run_len, past_sigs=list(past_sigs))
                        if not next_full:
                            break
                        run_len += 1

                    # If we found a clean anchor frame after the dropout within max_dropout_frames
                    if run_len <= self.max_dropout_frames and run_len < len(buf_frames):
                        anchor_after = buf_frames[run_len]
                        for k in range(1, run_len + 1):
                            t = k / float(run_len + 1)
                            repaired = self._synthesize(last_clean, anchor_after, t)
                            self.stats.dropouts_repaired += 1
                            yield repaired
                        del buf_frames[:run_len]
                        del buf_sigs[:run_len]
                        continue

                # Otherwise check for partial horizontal static bands on frame 0
                cur = buf_frames.pop(0)
                cur_sig = buf_sigs.pop(0)
                bad_frac = float(mask0.mean())
                if (
                    not is_full0
                    and bad_frac >= min_band_frac
                    and last_clean is not None
                    and len(buf_frames) >= 1
                ):
                    cur = self._patch_horizontal_bands(cur, last_clean, buf_frames[0], mask0)
                    self.stats.band_frames_repaired += 1
                    cur_sig = _row_rf_signature(cur)

                if not is_full0:
                    last_clean = cur
                    past_sigs.append(cur_sig)
                yield cur

        for frame in frames_iter:
            self.stats.frames_seen += 1
            buf_frames.append(frame)
            buf_sigs.append(_row_rf_signature(frame))
            if len(buf_frames) >= lookahead:
                yield from process_head(flushing=False)

        yield from process_head(flushing=True)

    def _stream_fastdvdnet(self, frames_iter: Iterator[np.ndarray]) -> Iterator[np.ndarray]:
        """Streaming 5-frame sliding window FastDVDnet temporal denoiser (exact 1:1 frame count)."""
        if not self.enable_ai_denoise or self.denoiser is None:
            yield from frames_iter
            return

        win: Deque[np.ndarray] = deque(maxlen=5)
        pushed = 0
        emitted = 0

        for frame in frames_iter:
            pushed += 1
            if pushed == 1:
                win.append(frame)
                win.append(frame)
                win.append(frame)
            else:
                win.append(frame)
                if len(win) == 5:
                    self.stats.fastdvdnet_frames += 1
                    emitted += 1
                    yield self.denoiser.denoise_window(list(win))

        if pushed == 0:
            return

        last = win[-1]
        while emitted < pushed:
            win.append(last)
            if len(win) == 5:
                self.stats.fastdvdnet_frames += 1
                emitted += 1
                yield self.denoiser.denoise_window(list(win))

    def process_stream(self, frames_iter: Iterator[np.ndarray]) -> Iterator[np.ndarray]:
        """Run Stage 1 (RIFE glitch & band repair) -> Stage 2 (FastDVDnet 5-frame AI denoise)."""
        repaired = self._stream_glitch_repair(frames_iter)
        yield from self._stream_fastdvdnet(repaired)

    def close(self) -> None:
        if self.rife is not None:
            self.rife.close()
            self.rife = None
        if self.denoiser is not None:
            self.denoiser.close()
            self.denoiser = None
