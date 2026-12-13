"""ONNX Runtime DirectML GPU Super-Resolution engine for AMD RX 7800 XT."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort


class DirectMLUpscaler:
    """Runs ONNX super-resolution models on AMD GPUs via DirectML (Windows DX12)."""

    def __init__(
        self,
        model_path: str | Path,
        device_id: int = 0,
        tile_size: int = 0,
        tile_pad: int = 16,
        expected_scale: Optional[int] = None,
    ) -> None:
        self.model_path = Path(model_path).resolve()
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        self.device_id = device_id
        self.tile_size_override = tile_size
        self.tile_pad = tile_pad

        sess_options = ort.SessionOptions()
        sess_options.enable_mem_pattern = False
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        avail = ort.get_available_providers()
        providers: list = []
        if "DmlExecutionProvider" in avail:
            providers.append(("DmlExecutionProvider", {"device_id": device_id}))
        providers.append("CPUExecutionProvider")

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_options,
            providers=providers,
        )
        self.active_providers = self.session.get_providers()
        self.using_directml = "DmlExecutionProvider" in self.active_providers

        in_meta = self.session.get_inputs()[0]
        out_meta = self.session.get_outputs()[0]
        self.input_name = in_meta.name
        self.output_name = out_meta.name
        self.input_dtype = np.float16 if "float16" in in_meta.type else np.float32

        # Detect fixed spatial dimensions if the ONNX graph is non-dynamic
        shape = in_meta.shape
        self.fixed_h = shape[2] if len(shape) == 4 and isinstance(shape[2], int) else None
        self.fixed_w = shape[3] if len(shape) == 4 and isinstance(shape[3], int) else None

        # Warm up and determine exact output scale factor
        probe_h = self.fixed_h or 64
        probe_w = self.fixed_w or 64
        dummy = np.zeros((1, 3, probe_h, probe_w), dtype=self.input_dtype)
        out = self.session.run([self.output_name], {self.input_name: dummy})[0]
        detected_scale = max(1, int(round(out.shape[2] / probe_h)))
        self.scale = expected_scale or detected_scale
        if detected_scale != self.scale:
            self.scale = detected_scale

        self.model_size_mb = self.model_path.stat().st_size / (1024 * 1024)

    def _choose_tile_size(self, h: int, w: int) -> Optional[Tuple[int, int]]:
        """Choose (tile_h, tile_w) or None for single-pass full-frame inference."""
        if self.fixed_h and self.fixed_w:
            return (self.fixed_h, self.fixed_w)

        if self.tile_size_override and self.tile_size_override > 0:
            t = max(64, (self.tile_size_override // 16) * 16)
            if h <= t and w <= t:
                return None
            return (t, t)

        # RX 7800 XT has 16 GB VRAM:
        # Compact models (< 15 MB, e.g. realesr-general-x4v3) run fastest single-pass on SD/HD analog frames!
        if self.model_size_mb < 15.0 and h * w <= 960 * 720:
            return None

        # Heavier RRDB models benefit from fixed-size tiling to keep VRAM & DirectML shaders smooth
        default_tile = 512 if self.scale <= 2 else 384
        if h <= default_tile and w <= default_tile:
            return None
        return (default_tile, default_tile)

    def _run_tensor(self, rgb_u8: np.ndarray) -> np.ndarray:
        """Run model on a single RGB uint8 HxWx3 tile/frame -> RGB uint8 (H*s)x(W*s)x3."""
        # HWC uint8 [0..255] -> NCHW float [0..1]
        inp = np.empty((1, 3, rgb_u8.shape[0], rgb_u8.shape[1]), dtype=self.input_dtype)
        np.multiply(rgb_u8.transpose(2, 0, 1), 1.0 / 255.0, out=inp[0], casting="unsafe")
        out = self.session.run([self.output_name], {self.input_name: inp})[0][0]
        # In-place clamp & scale on contiguous CHW float -> uint8 -> fast HWC transpose
        np.clip(out, 0.0, 1.0, out=out)
        out *= 255.0
        out += 0.5
        return np.ascontiguousarray(out.astype(np.uint8).transpose(1, 2, 0))

    def upscale_frame(self, frame_rgb: np.ndarray) -> np.ndarray:
        """Upscale a full RGB uint8 frame with optional seam-free overlapping tiling."""
        h, w, _ = frame_rgb.shape
        tile_dims = self._choose_tile_size(h, w)

        if tile_dims is None:
            # Pad to multiple of 4 if needed so architectures with pooling/pixelshuffle don't fail
            pad_b = (4 - h % 4) % 4
            pad_r = (4 - w % 4) % 4
            if pad_b or pad_r:
                padded = cv2.copyMakeBorder(
                    frame_rgb, 0, pad_b, 0, pad_r, cv2.BORDER_REFLECT_101
                )
                up = self._run_tensor(padded)
                return up[: h * self.scale, : w * self.scale]
            return self._run_tensor(frame_rgb)

        tile_h, tile_w = tile_dims
        pad = min(self.tile_pad, tile_h // 4, tile_w // 4)
        step_h = max(16, tile_h - 2 * pad)
        step_w = max(16, tile_w - 2 * pad)

        out_h = h * self.scale
        out_w = w * self.scale
        output = np.empty((out_h, out_w, 3), dtype=np.uint8)

        # Reflect-pad full frame so every tile has identical (tile_h, tile_w) shape for DirectML
        pad_bottom = pad + ((step_h - (h % step_h)) % step_h) + tile_h
        pad_right = pad + ((step_w - (w % step_w)) % step_w) + tile_w
        padded_frame = cv2.copyMakeBorder(
            frame_rgb, pad, pad_bottom, pad, pad_right, cv2.BORDER_REFLECT_101
        )

        for y in range(0, h, step_h):
            for x in range(0, w, step_w):
                tile_in = padded_frame[y : y + tile_h, x : x + tile_w]
                tile_out = self._run_tensor(tile_in)

                valid_h = min(step_h, h - y)
                valid_w = min(step_w, w - x)

                src_y0 = pad * self.scale
                src_x0 = pad * self.scale
                src_y1 = src_y0 + valid_h * self.scale
                src_x1 = src_x0 + valid_w * self.scale

                dst_y0 = y * self.scale
                dst_x0 = x * self.scale
                output[
                    dst_y0 : dst_y0 + valid_h * self.scale,
                    dst_x0 : dst_x0 + valid_w * self.scale,
                ] = tile_out[src_y0:src_y1, src_x0:src_x1]

        return output

    def close(self) -> None:
        self.session = None  # type: ignore[assignment]
