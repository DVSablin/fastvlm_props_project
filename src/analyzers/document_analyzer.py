"""Document and image analysis using the same engine.

Same InferenceEngine, mode="thorough", no frame skipping, higher token budget.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image

from src.core.engine import InferenceEngine
from src.core.instructions import Instruction
from src.core.model_provider import AnalysisResult, ModelProvider


class DocumentAnalyzer:
    """Analyze images or document pages with full-detail mode.

    Reuses the exact same InferenceEngine as VideoAnalyzer but with:
    - mode="thorough" (no frame skipping, no diff)
    - Higher token budget
    - Structured output support
    """

    def __init__(
        self,
        engine: InferenceEngine,
        provider: ModelProvider,
    ) -> None:
        self._engine = engine
        self._provider = provider

    def analyze_image(
        self,
        image: Image.Image | np.ndarray | str | Path,
        instruction: Instruction | None = None,
    ) -> AnalysisResult:
        """Analyze a single image with the given instruction.

        Args:
            image: PIL Image, numpy array (RGB), or file path.
            instruction: What to extract/analyze. Defaults to thorough description.
        """
        if not self._engine.model_loaded:
            raise RuntimeError("Engine has no model loaded")

        if instruction is None:
            instruction = Instruction(
                prompt="Describe this image in detail.",
                mode="thorough",
                max_tokens=512,
            )

        pil_image = self._to_pil(image)
        prompt = self._provider.format_prompt(
            instruction.prompt,
            system=instruction.system,
        )

        t0 = time.perf_counter()
        vision_tokens = self._engine.encode_vision([pil_image])
        encode_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        texts = self._engine.decode(
            vision_tokens,
            prompt,
            max_tokens=instruction.max_tokens,
            temperature=instruction.temperature,
        )
        decode_ms = (time.perf_counter() - t1) * 1000

        text = texts[0] if texts else ""
        structured = self._provider.parse_output(text, instruction.output_schema)

        return AnalysisResult(
            text=text,
            frame_id=0,
            timestamp_ms=time.perf_counter() * 1000,
            encode_ms=encode_ms,
            decode_ms=decode_ms,
            structured=structured,
        )

    def analyze_batch(
        self,
        images: list[Image.Image | np.ndarray | str | Path],
        instruction: Instruction | None = None,
    ) -> list[AnalysisResult]:
        """Analyze multiple images sequentially."""
        return [self.analyze_image(img, instruction) for img in images]

    @staticmethod
    def _to_pil(image: Image.Image | np.ndarray | str | Path) -> Image.Image:
        """Convert various input types to PIL Image."""
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        if isinstance(image, np.ndarray):
            return Image.fromarray(image).convert("RGB")
        return Image.open(str(image)).convert("RGB")