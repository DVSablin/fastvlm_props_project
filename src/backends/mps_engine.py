"""PyTorch MPS backend for Apple Silicon GPU.

Uses PyTorch with Metal Performance Shaders (MPS) for GPU acceleration.
Two-phase inference: encode_vision (vision_tower + mm_projector) and
decode (merge embeddings + autoregressive generation with KV cache).
"""

from __future__ import annotations

import time
from typing import Any, Iterator

import numpy as np
import torch
from PIL import Image

from src.core.engine import EngineStats, InferenceEngine, VisionTokens


class MPSEngine(InferenceEngine):
    """PyTorch MPS backend — Metal Performance Shaders on Apple Silicon.

    Two-phase pipeline:
      encode_vision: vision_tower + mm_projector → cached features
      decode: merge features + text embeddings → autoregressive generation

    Also supports one-shot infer via model's native generate method.
    """

    IMAGE_TOKEN_INDEX = -200  # LLaVA/FastVLM sentinel value
    _CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073])
    _CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711])

    def __init__(self, vision_resolution: int | None = None) -> None:
        super().__init__()
        self._model: Any = None
        self._tokenizer: Any = None
        self._image_processor: Any = None
        self._model_id: str = ""
        self._device = torch.device("mps")
        self._dtype = torch.float16
        self._vision_resolution = vision_resolution

    # ── lifecycle ────────────────────────────────────────────────────

    def load_model(self, model_id: str, **kwargs: Any) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = kwargs.pop("dtype", self._dtype)

        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=dtype, trust_remote_code=True,
        ).to(self._device).eval()

        tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=True,
        )

        self._model = model
        self._tokenizer = tokenizer
        self._model_id = model_id
        self._dtype = dtype

        # Extract image processor from vision tower
        if hasattr(model, "model") and hasattr(model.model, "vision_tower"):
            vt = model.model.vision_tower
            if hasattr(vt, "image_processor"):
                self._image_processor = vt.image_processor

        self._model_loaded = True

    def unload_model(self) -> None:
        self._model = None
        self._tokenizer = None
        self._image_processor = None
        self._model_id = ""
        self._model_loaded = False
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    # ── phase 1: vision encoding ─────────────────────────────────────

    @property
    def vision_resolution(self) -> int | None:
        return self._vision_resolution

    @vision_resolution.setter
    def vision_resolution(self, value: int | None) -> None:
        self._vision_resolution = value

    def encode_vision(self, images: list[Image.Image]) -> list[VisionTokens]:
        """Encode images through vision_tower + mm_projector."""
        if not self._model_loaded:
            raise RuntimeError("No model loaded")

        if self._vision_resolution is not None:
            pixel_values = self._preprocess_images_custom(
                images, self._vision_resolution
            )
        else:
            pixel_values = self._preprocess_images(images)

        t0 = time.perf_counter()
        with torch.no_grad():
            if hasattr(self._model, "encode_images"):
                projected = self._model.encode_images(pixel_values)
            else:
                vt = self._model.model.vision_tower
                proj = self._model.model.mm_projector
                features = vt(pixel_values)
                if isinstance(features, (tuple, list)):
                    features = features[1] if len(features) > 1 else features[0]
                if features.ndim == 4:  # [B, H, W, C]
                    B, H, W, C = features.shape
                    features = features.reshape(B, H * W, C)
                projected = proj(features)

        if torch.backends.mps.is_available():
            torch.mps.synchronize()

        encode_ms = (time.perf_counter() - t0) * 1000
        self._stats.last_encode_ms = encode_ms

        results = []
        B = projected.shape[0]
        for i in range(B):
            results.append(
                VisionTokens(
                    data=projected[i : i + 1],
                    frame_id=-1,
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
        """Generate text from pre-computed vision tokens + prompt."""
        if not self._model_loaded:
            raise RuntimeError("No model loaded")

        t0 = time.perf_counter()

        features = torch.cat([vt.data for vt in vision_tokens], dim=0)
        formatted = self._format_prompt(prompt, num_images=len(vision_tokens))
        input_ids = self._tokenize_with_image_tokens(formatted)
        inputs_embeds = self._merge_vision_text(input_ids, features)

        text = self._generate_from_embeds(inputs_embeds, max_tokens, temperature)

        decode_ms = (time.perf_counter() - t0) * 1000
        self._stats.last_decode_ms = decode_ms
        self._stats.record_frame(self._stats.last_encode_ms + decode_ms)

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        return [text]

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

        features = vision_tokens.data
        formatted = self._format_prompt(prompt, num_images=1)
        input_ids = self._tokenize_with_image_tokens(formatted)
        inputs_embeds = self._merge_vision_text(input_ids, features)

        yield from self._generate_stream(inputs_embeds, max_tokens, temperature)

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    # ── convenience: model's native generate ──────────────────────────

    def infer(
        self,
        images: list[Image.Image],
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> list[str]:
        """Full encode+decode via model's native generate method."""
        if not self._model_loaded:
            raise RuntimeError("No model loaded")

        t0 = time.perf_counter()

        pixel_values = self._preprocess_images(images)
        formatted = self._format_prompt(prompt, num_images=len(images))
        input_ids = self._tokenize_with_image_tokens(formatted)

        with torch.no_grad():
            output = self._model.generate(
                inputs=input_ids,
                images=pixel_values,
                max_new_tokens=max_tokens,
                do_sample=temperature > 0,
                **({"temperature": temperature} if temperature > 0 else {}),
            )

        # Decode only the newly generated tokens
        new_tokens = output[0, input_ids.shape[1] :]
        text = self._tokenizer.decode(new_tokens, skip_special_tokens=True)

        total_ms = (time.perf_counter() - t0) * 1000
        self._stats.record_frame(total_ms)

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        return [text]

    # ── internal helpers ─────────────────────────────────────────────

    def _preprocess_images(self, images: list[Image.Image]) -> torch.Tensor:
        """Convert PIL images to pixel_values tensor via model's image processor."""
        if self._image_processor is None:
            raise RuntimeError("No image processor — load model first")
        processed = self._image_processor(images=images, return_tensors="pt")
        return processed["pixel_values"].to(self._device, dtype=self._dtype)

    def _preprocess_images_custom(
        self, images: list[Image.Image], resolution: int,
    ) -> torch.Tensor:
        """Preprocess images at custom resolution, bypassing default 1024x1024."""
        batch = []
        for img in images:
            img_rgb = img.convert("RGB").resize(
                (resolution, resolution), Image.LANCZOS
            )
            arr = np.array(img_rgb, dtype=np.float32) / 255.0
            arr = (arr - self._CLIP_MEAN) / self._CLIP_STD
            batch.append(arr)
        pixel_values = np.stack(batch).transpose(0, 3, 1, 2).copy()
        return torch.from_numpy(pixel_values).to(self._device, dtype=self._dtype)

    def _format_prompt(self, prompt: str, num_images: int) -> str:
        """Build prompt string with <image> placeholders."""
        image_placeholder = "<image>\n" * num_images

        # Try tokenizer's chat template first
        if hasattr(self._tokenizer, "chat_template") and self._tokenizer.chat_template:
            messages = [{"role": "user", "content": f"{image_placeholder}{prompt}"}]
            try:
                return self._tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                )
            except Exception:
                pass

        # Fallback: LLaVA v1 conversation format
        return (
            "A chat between a curious user and an artificial intelligence "
            "assistant. The assistant gives helpful, detailed, and polite "
            "answers to the user's questions. "
            f"USER: {image_placeholder}{prompt} ASSISTANT:"
        )

    def _tokenize_with_image_tokens(self, formatted_prompt: str) -> torch.Tensor:
        """Tokenize prompt, replacing <image> strings with IMAGE_TOKEN_INDEX."""
        chunks = formatted_prompt.split("<image>")
        ids: list[int] = []
        for i, chunk in enumerate(chunks):
            if chunk:
                chunk_ids = self._tokenizer.encode(
                    chunk, add_special_tokens=(i == 0),
                )
                ids.extend(chunk_ids)
            if i < len(chunks) - 1:
                ids.append(self.IMAGE_TOKEN_INDEX)
        return torch.tensor([ids], dtype=torch.long, device=self._device)

    def _merge_vision_text(
        self, input_ids: torch.Tensor, vision_features: torch.Tensor,
    ) -> torch.Tensor:
        """Replace IMAGE_TOKEN_INDEX positions with vision feature embeddings.

        Each IMAGE_TOKEN_INDEX in input_ids is replaced by num_patches tokens
        from the corresponding vision_features entry.

        Args:
            input_ids: [1, seq_len] with IMAGE_TOKEN_INDEX at image positions
            vision_features: [num_images, num_patches, hidden_dim]

        Returns:
            inputs_embeds: [1, new_seq_len, hidden_dim]
        """
        embed_fn = self._model.get_input_embeddings()
        ids = input_ids[0]
        image_positions = (ids == self.IMAGE_TOKEN_INDEX).nonzero(as_tuple=True)[0]

        parts: list[torch.Tensor] = []
        prev_pos = 0
        img_idx = 0

        for pos in image_positions:
            p = pos.item()
            if p > prev_pos:
                text_embeds = embed_fn(ids[prev_pos:p])
                parts.append(text_embeds)
            parts.append(vision_features[img_idx].to(self._dtype))
            img_idx += 1
            prev_pos = p + 1

        if prev_pos < len(ids):
            text_embeds = embed_fn(ids[prev_pos:])
            parts.append(text_embeds)

        return torch.cat(parts, dim=0).unsqueeze(0)

    @torch.no_grad()
    def _generate_from_embeds(
        self,
        inputs_embeds: torch.Tensor,
        max_tokens: int,
        temperature: float,
    ) -> str:
        """Autoregressive generation from pre-merged vision+text embeddings."""
        eos_ids = self._get_eos_ids()

        # Prefill: process all embeddings
        outputs = self._model(inputs_embeds=inputs_embeds, use_cache=True)
        past_kv = outputs.past_key_values
        logits = outputs.logits[0, -1, :]
        next_token = self._sample_token(logits, temperature)

        generated = [next_token]

        for _ in range(max_tokens - 1):
            if generated[-1] in eos_ids:
                generated.pop()
                break

            tok_tensor = torch.tensor(
                [[generated[-1]]], device=self._device, dtype=torch.long,
            )
            outputs = self._model(
                input_ids=tok_tensor,
                past_key_values=past_kv,
                use_cache=True,
            )
            past_kv = outputs.past_key_values
            logits = outputs.logits[0, -1, :]
            next_token = self._sample_token(logits, temperature)
            generated.append(next_token)

        # Clean trailing EOS
        while generated and generated[-1] in eos_ids:
            generated.pop()

        return self._tokenizer.decode(generated, skip_special_tokens=True)

    @torch.no_grad()
    def _generate_stream(
        self,
        inputs_embeds: torch.Tensor,
        max_tokens: int,
        temperature: float,
    ) -> Iterator[str]:
        """Streaming autoregressive generation."""
        eos_ids = self._get_eos_ids()

        outputs = self._model(inputs_embeds=inputs_embeds, use_cache=True)
        past_kv = outputs.past_key_values
        logits = outputs.logits[0, -1, :]
        next_token = self._sample_token(logits, temperature)

        for _ in range(max_tokens):
            if next_token in eos_ids:
                break

            yield self._tokenizer.decode([next_token])

            tok_tensor = torch.tensor(
                [[next_token]], device=self._device, dtype=torch.long,
            )
            outputs = self._model(
                input_ids=tok_tensor,
                past_key_values=past_kv,
                use_cache=True,
            )
            past_kv = outputs.past_key_values
            logits = outputs.logits[0, -1, :]
            next_token = self._sample_token(logits, temperature)

    def _sample_token(self, logits: torch.Tensor, temperature: float) -> int:
        if temperature <= 0:
            return torch.argmax(logits).item()
        probs = torch.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, 1).item()

    def _get_eos_ids(self) -> set[int]:
        eos: set[int] = set()
        if hasattr(self._tokenizer, "eos_token_id") and self._tokenizer.eos_token_id is not None:
            eid = self._tokenizer.eos_token_id
            if isinstance(eid, list):
                eos.update(eid)
            else:
                eos.add(eid)
        if hasattr(self._model, "config") and hasattr(self._model.config, "eos_token_id"):
            eid = self._model.config.eos_token_id
            if isinstance(eid, list):
                eos.update(eid)
            elif eid is not None:
                eos.add(eid)
        return eos