from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterator

from PIL import Image


@dataclass
class VisionTokens:
    """Backend-agnostic container for vision encoder output.

    `data` holds the actual tensor/array — its type depends on the backend
    (mlx.core.array, torch.Tensor, np.ndarray, etc.).
    """

    data: Any
    frame_id: int
    timestamp_ms: float
    encode_ms: float = 0.0


@dataclass
class EngineStats:
    """Live performance metrics from the engine."""

    last_encode_ms: float = 0.0
    last_decode_ms: float = 0.0
    last_ttft_ms: float = 0.0
    avg_fps: float = 0.0
    peak_memory_mb: float = 0.0
    cache_hits: int = 0
    cache_misses: int = 0
    frames_processed: int = 0

    # internal — rolling window for fps calculation
    _recent_times: deque[float] = field(
        default_factory=lambda: deque(maxlen=120), repr=False
    )

    def record_frame(self, total_ms: float) -> None:
        """Update rolling FPS after processing a frame."""
        self._recent_times.append(total_ms)
        self.frames_processed += 1
        if self._recent_times:
            avg_ms = sum(self._recent_times) / len(self._recent_times)
            self.avg_fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0


class InferenceEngine(ABC):
    """Abstract two-phase inference engine.

    Phase 1 — encode_vision: images → visual tokens  (batchable, fast)
    Phase 2 — decode:        visual tokens + prompt → text  (sequential, slow)

    One model instance at a time.  Backends: MLX, MPS, CUDA.
    """

    def __init__(self) -> None:
        self._stats = EngineStats()
        self._model_loaded = False

    @property
    def stats(self) -> EngineStats:
        return self._stats

    @property
    def model_loaded(self) -> bool:
        return self._model_loaded

    # ── lifecycle ────────────────────────────────────────────────────

    @abstractmethod
    def load_model(self, model_id: str, **kwargs: Any) -> None:
        """Load model weights. Sets _model_loaded = True on success."""
        ...

    @abstractmethod
    def unload_model(self) -> None:
        """Release GPU memory. Sets _model_loaded = False."""
        ...

    def warmup(self, n_iterations: int = 3) -> None:
        """Run dummy inferences to warm up caches and JIT compilation.

        Override in subclass if the backend needs special warmup logic.
        Default: call infer() with a small blank image n times.
        """
        if not self._model_loaded:
            raise RuntimeError("Cannot warmup: no model loaded")
        dummy = Image.new("RGB", (336, 336), color=(128, 128, 128))
        for _ in range(n_iterations):
            self.infer([dummy], "Describe.", max_tokens=8)

    # ── phase 1: vision encoding ─────────────────────────────────────

    @abstractmethod
    def encode_vision(self, images: list[Image.Image]) -> list[VisionTokens]:
        """Batch-encode images into visual token sequences.

        This IS truly batchable — multiple images in one forward pass.
        Returns one VisionTokens per input image.
        """
        ...

    # ── phase 2: LLM decoding ───────────────────────────────────────

    @abstractmethod
    def decode(
        self,
        vision_tokens: list[VisionTokens],
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> list[str]:
        """Generate text from visual tokens + prompt.

        Uses KV prefix cache for the prompt portion when available.
        Returns one string per VisionTokens entry.
        """
        ...

    @abstractmethod
    def decode_stream(
        self,
        vision_tokens: VisionTokens,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> Iterator[str]:
        """Streaming decode for a single frame. Yields token strings."""
        ...

    # ── convenience ──────────────────────────────────────────────────

    def infer(
        self,
        images: list[Image.Image],
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> list[str]:
        """Encode + decode in one call.  Measures combined timing."""
        t0 = time.perf_counter()
        tokens = self.encode_vision(images)
        t_encode = time.perf_counter()
        results = self.decode(tokens, prompt, max_tokens, temperature)
        t_decode = time.perf_counter()

        encode_ms = (t_encode - t0) * 1000
        decode_ms = (t_decode - t_encode) * 1000
        total_ms = (t_decode - t0) * 1000

        self._stats.last_encode_ms = encode_ms
        self._stats.last_decode_ms = decode_ms
        self._stats.record_frame(total_ms)

        return results

    def get_stats(self) -> EngineStats:
        """Return a copy of current stats."""
        return EngineStats(
            last_encode_ms=self._stats.last_encode_ms,
            last_decode_ms=self._stats.last_decode_ms,
            last_ttft_ms=self._stats.last_ttft_ms,
            avg_fps=self._stats.avg_fps,
            peak_memory_mb=self._stats.peak_memory_mb,
            cache_hits=self._stats.cache_hits,
            cache_misses=self._stats.cache_misses,
            frames_processed=self._stats.frames_processed,
        )