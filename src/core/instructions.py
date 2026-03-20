from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class Instruction:
    """Declarative specification of what the engine should do with each frame."""

    system: str = ""
    prompt: str = "Describe what you see."
    output_schema: dict | None = None
    mode: Literal["realtime", "thorough"] = "realtime"
    decode_strategy: Literal["per_frame", "accumulate"] = "per_frame"
    max_tokens: int = 256
    temperature: float = 0.0

    # Accumulate mode settings
    carrier_window_size: int = 64
    decode_interval_sec: float = 2.0
    decode_on_change: bool = True


@dataclass
class FlexVisionConfig:
    """Runtime configuration for the entire pipeline."""

    # Backend
    backend: Literal["mlx", "mps", "cuda"] = "mlx"
    model_id: str = "apple/FastVLM-0.5B"
    quantization: str = "default"

    # Pipeline
    batch_size: int = 1
    frame_buffer_size: int = 32
    skip_strategy: Literal["latest_n", "uniform", "every_nth"] = "latest_n"

    # Frame differencing
    diff_enabled: bool = True
    diff_threshold: float = 0.02

    # Caching
    vision_cache_enabled: bool = True
    vision_cache_max_mb: int = 512
    kv_prefix_cache_enabled: bool = True

    # Performance
    warmup_iterations: int = 3
    target_fps: float | None = None
    max_tokens: int = 256
    vision_resolution: int | None = None  # None = default (1024); 384 = 3x faster

    # Source
    video_source: str | int = 0

    # Instruction (default, can be overridden per-analyzer)
    instruction: Instruction = field(default_factory=Instruction)