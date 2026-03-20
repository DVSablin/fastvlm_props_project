from __future__ import annotations

import time
from typing import Any, Iterator

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image

from src.core.engine import EngineStats, InferenceEngine, VisionTokens


class MLXEngine(InferenceEngine):
    """MLX backend for Apple Silicon — primary high-performance engine.

    Uses mlx-vlm for model loading and the battle-tested generate path.
    Exposes two-phase interface (encode_vision / decode) by accessing
    model internals (vision_tower, mm_projector, language_model).
    """

    # CLIP normalization constants
    _CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073])
    _CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711])

    def __init__(self, vision_resolution: int | None = None) -> None:
        super().__init__()
        self._model: nn.Module | None = None
        self._processor: Any = None
        self._config: Any = None
        self._model_id: str = ""
        self._vision_resolution = vision_resolution  # None = use default (1024)

    # ── lifecycle ────────────────────────────────────────────────────

    def load_model(self, model_id: str, **kwargs: Any) -> None:
        from mlx_vlm import load
        from mlx_vlm.utils import load_config

        self._model, self._processor = load(model_id, **kwargs)
        self._config = load_config(model_id)
        self._model_id = model_id
        self._model_loaded = True

    def unload_model(self) -> None:
        self._model = None
        self._processor = None
        self._config = None
        self._model_id = ""
        self._model_loaded = False
        mx.clear_cache()

    @property
    def vision_resolution(self) -> int | None:
        return self._vision_resolution

    @vision_resolution.setter
    def vision_resolution(self, value: int | None) -> None:
        self._vision_resolution = value

    # ── phase 1: vision encoding ─────────────────────────────────────

    def encode_vision(self, images: list[Image.Image]) -> list[VisionTokens]:
        """Batch-encode images through FastVLM's vision_tower + mm_projector.

        Returns projected features ready for LLM embedding merging.
        When vision_resolution is set, bypasses the default 1024x1024 resize
        for significantly faster encoding at the cost of fewer vision tokens.
        """
        if not self._model_loaded:
            raise RuntimeError("No model loaded")

        t0 = time.perf_counter()

        if self._vision_resolution is not None:
            pixel_values = self._images_to_pixel_values_custom(
                images, self._vision_resolution
            )
        else:
            pixel_values = self._images_to_pixel_values(images)

        # Run vision tower (expects BHWC)
        model_dtype = self._model.language_model.model.embed_tokens.weight.dtype
        pv = pixel_values.astype(model_dtype)
        _, image_features, _ = self._model.vision_tower(pv.transpose(0, 2, 3, 1))

        B, H, W, C = image_features.shape
        image_features = image_features.reshape(B, H * W, C)

        # Project to LLM embedding space
        projected = self._model.mm_projector(image_features)
        mx.eval(projected)

        encode_ms = (time.perf_counter() - t0) * 1000
        self._stats.last_encode_ms = encode_ms

        results = []
        for i in range(B):
            results.append(
                VisionTokens(
                    data=projected[i : i + 1],
                    frame_id=-1,  # caller sets this
                    timestamp_ms=0.0,
                    encode_ms=encode_ms / B,
                )
            )
        return results

    # ── phase 2: LLM decoding ───────────────────────────────────────

    def decode(
        self,
        vision_tokens: list[VisionTokens],
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> list[str]:
        """Generate text from pre-computed vision tokens + prompt.

        Merges cached vision features with text embeddings and runs
        the LLM generation loop directly, skipping re-encoding.
        """
        if not self._model_loaded:
            raise RuntimeError("No model loaded")

        t0 = time.perf_counter()

        # Stack all vision features: [N, num_patches, hidden_dim]
        features = mx.concatenate([vt.data for vt in vision_tokens], axis=0)

        # Tokenize prompt (must contain <image> placeholder per image)
        formatted = self._format_prompt(prompt, num_images=len(vision_tokens))
        input_ids, mask = self._tokenize_with_image_tokens(
            formatted, num_images=len(vision_tokens)
        )

        # Merge vision features with text embeddings
        inputs_embeds = self._model.prepare_inputs_for_multimodal(
            features, input_ids, mask
        )

        # Run generation
        from mlx_vlm.models.cache import make_prompt_cache

        prompt_cache = make_prompt_cache(self._model.language_model)
        results = self._generate_from_embeds(
            inputs_embeds, input_ids, prompt_cache, max_tokens, temperature
        )

        decode_ms = (time.perf_counter() - t0) * 1000
        self._stats.last_decode_ms = decode_ms
        self._stats.last_ttft_ms = decode_ms  # approximate
        self._stats.record_frame(
            self._stats.last_encode_ms + decode_ms
        )

        mx.clear_cache()
        return results

    def decode_stream(
        self,
        vision_tokens: VisionTokens,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> Iterator[str]:
        """Streaming decode for a single frame."""
        if not self._model_loaded:
            raise RuntimeError("No model loaded")

        features = vision_tokens.data  # [1, num_patches, hidden_dim]

        formatted = self._format_prompt(prompt, num_images=1)
        input_ids, mask = self._tokenize_with_image_tokens(formatted, num_images=1)

        inputs_embeds = self._model.prepare_inputs_for_multimodal(
            features, input_ids, mask
        )

        from mlx_vlm.models.cache import make_prompt_cache

        prompt_cache = make_prompt_cache(self._model.language_model)

        tokenizer = (
            self._processor.tokenizer
            if hasattr(self._processor, "tokenizer")
            else self._processor
        )
        detokenizer = self._processor.detokenizer
        detokenizer.reset()

        # Prefill
        outputs = self._model.language_model(
            input_ids[:, -1:],
            inputs_embeds=inputs_embeds,
            cache=prompt_cache,
        )
        y = mx.argmax(outputs.logits[:, -1, :], axis=-1)
        mx.eval(y)

        for _ in range(max_tokens):
            token = y.item()
            if token in (tokenizer.eos_token_id,):
                break
            if hasattr(self._model.config, "eos_token_id"):
                eos_ids = self._model.config.eos_token_id
                if isinstance(eos_ids, list) and token in eos_ids:
                    break
                elif token == eos_ids:
                    break

            detokenizer.add_token(token)
            yield detokenizer.last_segment

            outputs = self._model.language_model(
                y[None, None] if y.ndim == 0 else y[None],
                cache=prompt_cache,
            )
            if temperature == 0.0:
                y = mx.argmax(outputs.logits[:, -1, :], axis=-1)
            else:
                logits = outputs.logits[:, -1, :] / temperature
                y = mx.random.categorical(logits)
            mx.eval(y)

        detokenizer.finalize()
        if detokenizer.last_segment:
            yield detokenizer.last_segment

        mx.clear_cache()

    # ── convenience: uses mlx_vlm.generate directly ──────────────────

    def infer(
        self,
        images: list[Image.Image],
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> list[str]:
        """Full encode+decode in one call.

        When vision_resolution is set, uses the fast two-phase path
        (encode_vision + decode). Otherwise uses mlx_vlm.generate.
        """
        if not self._model_loaded:
            raise RuntimeError("No model loaded")

        # Fast path: custom resolution → use two-phase pipeline
        if self._vision_resolution is not None:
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
            self._stats.peak_memory_mb = mx.get_peak_memory() / 1e6
            return results

        # Standard path: mlx_vlm.generate (1024x1024)
        from mlx_vlm.prompt_utils import apply_chat_template

        t0 = time.perf_counter()

        formatted = apply_chat_template(
            self._processor,
            self._config,
            prompt,
            num_images=len(images),
        )

        result = self._generate_with_pil(
            formatted, images, max_tokens=max_tokens, temperature=temperature
        )

        total_ms = (time.perf_counter() - t0) * 1000
        self._stats.record_frame(total_ms)
        self._stats.peak_memory_mb = mx.get_peak_memory() / 1e6

        mx.clear_cache()
        return [result]

    # ── internal helpers ─────────────────────────────────────────────

    def _images_to_pixel_values(self, images: list[Image.Image]) -> mx.array:
        """Convert PIL images to pixel_values tensor via the processor.

        Uses mlx_vlm's prepare_inputs for reliable preprocessing.
        """
        from mlx_vlm.utils import prepare_inputs

        image_token_index = getattr(self._model.config, "image_token_index", None)
        # Dummy prompt — we only need the pixel_values from prepare_inputs
        dummy_prompt = self._format_prompt("describe", num_images=len(images))
        inputs = prepare_inputs(
            self._processor,
            images=images,
            prompts=dummy_prompt,
            image_token_index=image_token_index,
        )
        return inputs["pixel_values"]

    def _images_to_pixel_values_custom(
        self, images: list[Image.Image], resolution: int
    ) -> mx.array:
        """Convert PIL images to pixel_values at custom resolution.

        Bypasses the default image processor (which forces 1024x1024) to allow
        faster encoding at lower resolutions. Uses standard CLIP normalization.
        """
        batch = []
        for img in images:
            img_rgb = img.convert("RGB").resize(
                (resolution, resolution), Image.LANCZOS
            )
            arr = np.array(img_rgb, dtype=np.float32) / 255.0
            arr = (arr - self._CLIP_MEAN) / self._CLIP_STD
            batch.append(arr)

        # Stack → [B, H, W, C] → transpose to [B, C, H, W]
        pixel_values = np.stack(batch).transpose(0, 3, 1, 2).copy()
        return mx.array(pixel_values)

    def _format_prompt(self, prompt: str, num_images: int) -> str:
        """Format prompt using model's chat template."""
        from mlx_vlm.prompt_utils import apply_chat_template

        return apply_chat_template(
            self._processor,
            self._config,
            prompt,
            num_images=num_images,
        )

    def _tokenize_with_image_tokens(
        self, formatted_prompt: str, num_images: int
    ) -> tuple[mx.array, mx.array]:
        """Tokenize a formatted prompt that contains <image> placeholders.

        Returns (input_ids, attention_mask) as mx.arrays with batch dim.
        """
        image_token_index = getattr(self._model.config, "image_token_index", None)
        if image_token_index is None:
            raise RuntimeError("Model config missing image_token_index")

        tokenizer = (
            self._processor.tokenizer
            if hasattr(self._processor, "tokenizer")
            else self._processor
        )

        # Split on <image> and tokenize each chunk
        chunks = formatted_prompt.split("<image>")
        token_chunks = [tokenizer.encode(chunk) for chunk in chunks]

        # Interleave chunks with image_token_index
        ids: list[int] = []
        for i, chunk in enumerate(token_chunks):
            ids.extend(chunk)
            if i < len(token_chunks) - 1:
                ids.append(image_token_index)

        input_ids = mx.array([ids])
        mask = mx.ones_like(input_ids)
        return input_ids, mask

    def _generate_from_embeds(
        self,
        inputs_embeds: mx.array,
        input_ids: mx.array,
        prompt_cache: list,
        max_tokens: int,
        temperature: float,
    ) -> list[str]:
        """Run LLM generation from pre-computed input embeddings."""
        tokenizer = (
            self._processor.tokenizer
            if hasattr(self._processor, "tokenizer")
            else self._processor
        )
        detokenizer = self._processor.detokenizer
        detokenizer.reset()

        # Determine EOS token IDs
        eos_ids: set[int] = set()
        if hasattr(tokenizer, "eos_token_id") and tokenizer.eos_token_id is not None:
            eid = tokenizer.eos_token_id
            if isinstance(eid, list):
                eos_ids.update(eid)
            else:
                eos_ids.add(eid)
        if hasattr(self._model.config, "eos_token_id"):
            eid = self._model.config.eos_token_id
            if isinstance(eid, list):
                eos_ids.update(eid)
            elif eid is not None:
                eos_ids.add(eid)

        # Prefill: process all input embeddings through LM
        outputs = self._model.language_model(
            input_ids[:, -1:],
            inputs_embeds=inputs_embeds,
            cache=prompt_cache,
        )

        if temperature == 0.0:
            y = mx.argmax(outputs.logits[:, -1, :], axis=-1)
        else:
            logits = outputs.logits[:, -1, :] / temperature
            y = mx.random.categorical(logits)
        mx.eval(y)

        # Autoregressive decode
        tokens_generated = 0
        for _ in range(max_tokens):
            token = y.item()
            if token in eos_ids:
                break

            detokenizer.add_token(token)
            tokens_generated += 1

            outputs = self._model.language_model(
                y[None, None] if y.ndim == 0 else y[None],
                cache=prompt_cache,
            )
            if temperature == 0.0:
                y = mx.argmax(outputs.logits[:, -1, :], axis=-1)
            else:
                logits = outputs.logits[:, -1, :] / temperature
                y = mx.random.categorical(logits)
            mx.eval(y)

            if tokens_generated % 256 == 0:
                mx.clear_cache()

        detokenizer.finalize()
        return [str(detokenizer.text)]

    def _generate_with_pil(
        self,
        formatted_prompt: str,
        images: list[Image.Image],
        max_tokens: int,
        temperature: float,
    ) -> str:
        """Run mlx_vlm generation with in-memory PIL images.

        Uses prepare_inputs directly to avoid saving to temp files.
        """
        from mlx_vlm.generate import generate_step, stream_generate
        from mlx_vlm.utils import prepare_inputs

        image_token_index = getattr(self._model.config, "image_token_index", None)

        inputs = prepare_inputs(
            self._processor,
            images=images,
            prompts=formatted_prompt,
            image_token_index=image_token_index,
        )

        input_ids = inputs["input_ids"]
        pixel_values = inputs.get("pixel_values", None)
        mask = inputs.get("attention_mask", None)

        tokenizer = (
            self._processor.tokenizer
            if hasattr(self._processor, "tokenizer")
            else self._processor
        )
        detokenizer = self._processor.detokenizer
        detokenizer.reset()

        # Reset stopping criteria
        if hasattr(self._model.config, "eos_token_id"):
            tokenizer.stopping_criteria.reset(self._model.config.eos_token_id)

        t_start = time.perf_counter()

        for n, (token, logprobs) in enumerate(
            generate_step(
                input_ids,
                self._model,
                pixel_values,
                mask,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        ):
            if n == 0:
                self._stats.last_ttft_ms = (time.perf_counter() - t_start) * 1000

            if tokenizer.stopping_criteria(token):
                break

            detokenizer.add_token(token)

        detokenizer.finalize()
        return str(detokenizer.text)