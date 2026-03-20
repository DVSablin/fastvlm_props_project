from __future__ import annotations

import json
import re
from typing import Any

from PIL import Image

from src.core.model_provider import AnalysisResult, ModelMetadata, ModelProvider

# FastVLM variants with their known metadata
_VARIANTS: dict[str, ModelMetadata] = {
    "InsightKeeper/FastVLM-0.5B-MLX-4bit": ModelMetadata(
        name="FastVLM-0.5B-4bit",
        param_count="0.5B",
        supported_quantizations=("4bit", "6bit", "8bit"),
        default_resolution=336,
        max_tokens=2048,
        vision_token_count=36,
    ),
    "InsightKeeper/FastVLM-0.5B-MLX-6bit": ModelMetadata(
        name="FastVLM-0.5B-6bit",
        param_count="0.5B",
        supported_quantizations=("4bit", "6bit", "8bit"),
        default_resolution=336,
        max_tokens=2048,
        vision_token_count=36,
    ),
    "InsightKeeper/FastVLM-0.5B-MLX-8bit": ModelMetadata(
        name="FastVLM-0.5B-8bit",
        param_count="0.5B",
        supported_quantizations=("4bit", "6bit", "8bit"),
        default_resolution=336,
        max_tokens=2048,
        vision_token_count=36,
    ),
    "InsightKeeper/FastVLM-1.5B-MLX-4bit": ModelMetadata(
        name="FastVLM-1.5B-4bit",
        param_count="1.5B",
        supported_quantizations=("4bit", "6bit", "8bit"),
        default_resolution=336,
        max_tokens=2048,
        vision_token_count=36,
    ),
    "InsightKeeper/FastVLM-1.5B-MLX-6bit": ModelMetadata(
        name="FastVLM-1.5B-6bit",
        param_count="1.5B",
        supported_quantizations=("4bit", "6bit", "8bit"),
        default_resolution=336,
        max_tokens=2048,
        vision_token_count=36,
    ),
    "InsightKeeper/FastVLM-1.5B-MLX-8bit": ModelMetadata(
        name="FastVLM-1.5B-8bit",
        param_count="1.5B",
        supported_quantizations=("4bit", "6bit", "8bit"),
        default_resolution=336,
        max_tokens=2048,
        vision_token_count=36,
    ),
    "InsightKeeper/FastVLM-7B-MLX-4bit": ModelMetadata(
        name="FastVLM-7B-4bit",
        param_count="7B",
        supported_quantizations=("4bit", "6bit", "8bit"),
        default_resolution=336,
        max_tokens=4096,
        vision_token_count=36,
    ),
    "InsightKeeper/FastVLM-7B-MLX-6bit": ModelMetadata(
        name="FastVLM-7B-6bit",
        param_count="7B",
        supported_quantizations=("4bit", "6bit", "8bit"),
        default_resolution=336,
        max_tokens=4096,
        vision_token_count=36,
    ),
    "InsightKeeper/FastVLM-7B-MLX-8bit": ModelMetadata(
        name="FastVLM-7B-8bit",
        param_count="7B",
        supported_quantizations=("4bit", "6bit", "8bit"),
        default_resolution=336,
        max_tokens=4096,
        vision_token_count=36,
    ),
}

# Fallback for unknown FastVLM variants
_DEFAULT_META = ModelMetadata(
    name="FastVLM-unknown",
    param_count="unknown",
    supported_quantizations=("4bit", "6bit", "8bit"),
    default_resolution=336,
    max_tokens=2048,
    vision_token_count=36,
)


class FastVLMProvider(ModelProvider):
    """ModelProvider for Apple FastVLM family (MLX backend via mlx-vlm)."""

    def __init__(self, model_id: str) -> None:
        self._model_id = model_id
        self._metadata = _VARIANTS.get(model_id, _DEFAULT_META)

    def get_model_id(self) -> str:
        return self._model_id

    def preprocess_image(self, image: Image.Image) -> Image.Image:
        """Resize to model resolution. Actual tensor conversion is in the engine."""
        res = self._metadata.default_resolution
        if image.size != (res, res):
            image = image.resize((res, res), Image.LANCZOS)
        if image.mode != "RGB":
            image = image.convert("RGB")
        return image

    def format_prompt(self, instruction: str, system: str = "") -> str:
        """Build a prompt string for FastVLM (llava_qwen2 chat template).

        The actual chat template application happens in the engine via
        mlx_vlm.prompt_utils.apply_chat_template. Here we just compose
        the raw user message text.
        """
        parts: list[str] = []
        if system:
            parts.append(system.strip())
        parts.append(instruction.strip())
        return "\n".join(parts)

    def parse_output(self, raw: str, output_schema: dict | None = None) -> dict | None:
        if output_schema is None:
            return None

        raw = raw.strip()

        # Try extracting JSON block from markdown fences
        json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
        if json_match:
            raw = json_match.group(1)

        # Try extracting bare JSON object
        if not raw.startswith("{"):
            obj_match = re.search(r"\{.*\}", raw, re.DOTALL)
            if obj_match:
                raw = obj_match.group(0)

        try:
            parsed = json.loads(raw)
            # Validate keys match schema
            if isinstance(parsed, dict):
                return {k: parsed.get(k) for k in output_schema}
        except (json.JSONDecodeError, TypeError):
            pass

        return None

    def get_metadata(self) -> ModelMetadata:
        return self._metadata