from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from PIL import Image


@dataclass(frozen=True)
class ModelMetadata:
    """Static information about a model variant."""

    name: str
    param_count: str                          # e.g. "0.5B", "7B"
    supported_quantizations: tuple[str, ...]  # e.g. ("4bit", "6bit", "8bit")
    default_resolution: int                   # e.g. 336
    max_tokens: int
    vision_token_count: int                   # tokens per frame at default res


@dataclass
class AnalysisResult:
    """Output of a single frame analysis."""

    text: str
    frame_id: int
    timestamp_ms: float
    encode_ms: float
    decode_ms: float
    structured: dict | None = None


class ModelProvider(ABC):
    """Wraps model-specific preprocessing, prompt formatting, and output parsing.

    One ModelProvider per model family (e.g. FastVLM, Qwen-VL).
    The same provider works across backends — it does NOT touch inference.
    """

    @abstractmethod
    def get_model_id(self) -> str:
        """HuggingFace repo id or local path for this model variant."""
        ...

    @abstractmethod
    def preprocess_image(self, image: Image.Image) -> Any:
        """Resize / normalize / tile an image for this model.

        Returns backend-agnostic preprocessed data (numpy array or PIL Image).
        Backend-specific tensor conversion happens in the engine.
        """
        ...

    @abstractmethod
    def format_prompt(self, instruction: str, system: str = "") -> str:
        """Apply the model's chat template to produce a formatted prompt string."""
        ...

    @abstractmethod
    def parse_output(self, raw: str, output_schema: dict | None = None) -> dict | None:
        """Parse raw model text into structured data per output_schema.

        Returns None if no schema or parsing fails.
        """
        ...

    @abstractmethod
    def get_metadata(self) -> ModelMetadata:
        """Return static model information."""
        ...