"""Three-layer cache system for FlexVision.

Layer 1 — FrameHashCache:  Perceptual hash → skip duplicate/static frames (CPU, ~0.05ms)
Layer 2 — VisionEmbeddingCache: Content hash → cached vision tokens (skip re-encode, 7-8x)
Layer 3 — KVPrefixCache: Prompt hash → managed by engine backend (5-6x TTFT reduction)
"""

from __future__ import annotations

import hashlib
import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from src.core.engine import VisionTokens


@dataclass
class CacheStats:
    """Unified cache statistics."""

    frame_hash_hits: int = 0
    frame_hash_misses: int = 0
    vision_cache_hits: int = 0
    vision_cache_misses: int = 0
    vision_cache_size_mb: float = 0.0
    vision_cache_entries: int = 0

    @property
    def frame_hash_hit_rate(self) -> float:
        total = self.frame_hash_hits + self.frame_hash_misses
        return self.frame_hash_hits / total if total > 0 else 0.0

    @property
    def vision_cache_hit_rate(self) -> float:
        total = self.vision_cache_hits + self.vision_cache_misses
        return self.vision_cache_hits / total if total > 0 else 0.0


class FrameHashCache:
    """Layer 1: Fast perceptual duplicate detection via difference hash.

    Computes a 64-bit difference hash (dHash) and compares Hamming distance
    to detect near-duplicate frames. Cost: ~0.05ms per frame on CPU.
    """

    def __init__(self, threshold: int = 8) -> None:
        self._threshold = threshold  # max hamming distance to consider duplicate
        self._prev_hash: int | None = None
        self._lock = threading.Lock()

    def is_duplicate(self, frame: np.ndarray) -> bool:
        """Check if frame is a near-duplicate of the previous frame.

        Args:
            frame: numpy array (H, W, 3) uint8 or (H, W) grayscale.

        Returns:
            True if the frame should be skipped (too similar to previous).
        """
        current_hash = self._dhash(frame)
        with self._lock:
            if self._prev_hash is None:
                self._prev_hash = current_hash
                return False
            distance = bin(current_hash ^ self._prev_hash).count("1")
            self._prev_hash = current_hash
            return distance <= self._threshold

    @property
    def threshold(self) -> int:
        return self._threshold

    @threshold.setter
    def threshold(self, value: int) -> None:
        self._threshold = max(0, min(64, value))

    def reset(self) -> None:
        with self._lock:
            self._prev_hash = None

    @staticmethod
    def _dhash(image: np.ndarray, hash_size: int = 8) -> int:
        """Compute difference hash (dHash) — 64-bit perceptual hash.

        Resizes to (hash_size+1, hash_size), compares adjacent pixels.
        """
        if image.ndim == 3:
            gray = np.mean(image, axis=2)
        else:
            gray = image.astype(np.float64)

        h, w = gray.shape
        rows = np.linspace(0, h - 1, hash_size, dtype=int)
        cols = np.linspace(0, w - 1, hash_size + 1, dtype=int)
        resized = gray[np.ix_(rows, cols)]

        diff = resized[:, 1:] > resized[:, :-1]

        result = 0
        for bit in diff.flatten():
            result = (result << 1) | int(bit)
        return result


class VisionEmbeddingCache:
    """Layer 2: Cache vision encoder output keyed by frame content hash.

    LRU eviction when memory limit exceeded. Thread-safe.
    """

    def __init__(self, max_mb: int = 512) -> None:
        self._max_bytes = max_mb * 1024 * 1024
        self._cache: OrderedDict[str, VisionTokens] = OrderedDict()
        self._size_bytes = 0
        self._lock = threading.Lock()

    def get(self, frame: np.ndarray) -> VisionTokens | None:
        """Look up cached vision tokens for a frame."""
        key = self._content_hash(frame)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        return None

    def put(self, frame: np.ndarray, tokens: VisionTokens) -> None:
        """Store vision tokens for a frame. Evicts LRU entries if over limit."""
        key = self._content_hash(frame)
        entry_bytes = self._estimate_size(tokens)

        with self._lock:
            if key in self._cache:
                old = self._cache.pop(key)
                self._size_bytes -= self._estimate_size(old)

            while self._size_bytes + entry_bytes > self._max_bytes and self._cache:
                _, evicted = self._cache.popitem(last=False)
                self._size_bytes -= self._estimate_size(evicted)

            self._cache[key] = tokens
            self._size_bytes += entry_bytes

    @property
    def size_mb(self) -> float:
        return self._size_bytes / (1024 * 1024)

    @property
    def entry_count(self) -> int:
        return len(self._cache)

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self._size_bytes = 0

    @staticmethod
    def _content_hash(frame: np.ndarray) -> str:
        """SHA-256 of downsampled frame content for fast comparison."""
        h, w = frame.shape[:2]
        rows = np.linspace(0, h - 1, 64, dtype=int)
        cols = np.linspace(0, w - 1, 64, dtype=int)
        small = frame[np.ix_(rows, cols)]
        return hashlib.sha256(small.tobytes()).hexdigest()

    @staticmethod
    def _estimate_size(tokens: VisionTokens) -> int:
        """Estimate memory size of cached vision tokens."""
        data = tokens.data
        if hasattr(data, "nbytes"):
            return data.nbytes
        if hasattr(data, "size") and hasattr(data, "itemsize"):
            return data.size * data.itemsize
        return sys.getsizeof(data)


class CacheManager:
    """Composes all cache layers. Single entry point for the pipeline."""

    def __init__(
        self,
        diff_threshold: int = 8,
        vision_cache_max_mb: int = 512,
        frame_cache_enabled: bool = True,
        vision_cache_enabled: bool = True,
    ) -> None:
        self.frame_cache = FrameHashCache(threshold=diff_threshold)
        self.vision_cache = VisionEmbeddingCache(max_mb=vision_cache_max_mb)
        self._frame_cache_enabled = frame_cache_enabled
        self._vision_cache_enabled = vision_cache_enabled
        self._stats = CacheStats()

    @property
    def stats(self) -> CacheStats:
        self._stats.vision_cache_size_mb = self.vision_cache.size_mb
        self._stats.vision_cache_entries = self.vision_cache.entry_count
        return self._stats

    def check_frame_duplicate(self, frame: np.ndarray) -> bool:
        """Layer 1: Is this frame a near-duplicate of the previous?"""
        if not self._frame_cache_enabled:
            return False
        is_dup = self.frame_cache.is_duplicate(frame)
        if is_dup:
            self._stats.frame_hash_hits += 1
        else:
            self._stats.frame_hash_misses += 1
        return is_dup

    def get_vision_tokens(self, frame: np.ndarray) -> VisionTokens | None:
        """Layer 2: Look up cached vision tokens."""
        if not self._vision_cache_enabled:
            return None
        result = self.vision_cache.get(frame)
        if result is not None:
            self._stats.vision_cache_hits += 1
        else:
            self._stats.vision_cache_misses += 1
        return result

    def store_vision_tokens(self, frame: np.ndarray, tokens: VisionTokens) -> None:
        """Layer 2: Cache vision tokens for future lookups."""
        if self._vision_cache_enabled:
            self.vision_cache.put(frame, tokens)

    def reset(self) -> None:
        """Reset all caches and stats."""
        self.frame_cache.reset()
        self.vision_cache.clear()
        self._stats = CacheStats()