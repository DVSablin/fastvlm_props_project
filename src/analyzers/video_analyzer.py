"""Real-time video analysis orchestrator.

Wires together: FrameGrabber → FrameDiffer (cache L1) → VisionCache (cache L2)
→ InferenceEngine (encode + decode) → ResultBus.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from src.core.cache import CacheManager
from src.core.engine import InferenceEngine, VisionTokens
from src.core.frame_pipeline import BatchScheduler, FrameGrabber, StampedFrame
from src.core.instructions import FlexVisionConfig, Instruction
from src.core.model_provider import AnalysisResult, ModelProvider
from src.core.result_bus import ResultBus


@dataclass
class LiveStats:
    """Real-time stats exposed to callers."""

    effective_fps: float = 0.0
    frames_captured: int = 0
    frames_analyzed: int = 0
    frames_skipped_diff: int = 0
    frames_skipped_cache: int = 0
    avg_encode_ms: float = 0.0
    avg_decode_ms: float = 0.0
    cache_hit_rate: float = 0.0
    running: bool = False


class VideoAnalyzer:
    """High-level coordinator for real-time video stream analysis.

    Usage:
        analyzer = VideoAnalyzer(engine, provider, config)
        analyzer.result_bus.subscribe("alerts", filter_fn, callback)
        analyzer.start()
        ...
        analyzer.stop()
    """

    def __init__(
        self,
        engine: InferenceEngine,
        provider: ModelProvider,
        config: FlexVisionConfig,
    ) -> None:
        self._engine = engine
        self._provider = provider
        self._config = config
        self._instruction = config.instruction

        # Pipeline components
        self._grabber = FrameGrabber(
            source=config.video_source,
            buffer_size=config.frame_buffer_size,
        )
        self._scheduler = BatchScheduler(
            grabber=self._grabber,
            batch_size=config.batch_size,
            strategy=config.skip_strategy,
        )
        self._cache = CacheManager(
            diff_threshold=int(config.diff_threshold * 64),  # normalize 0-1 to 0-64
            vision_cache_max_mb=config.vision_cache_max_mb,
            frame_cache_enabled=config.diff_enabled,
            vision_cache_enabled=config.vision_cache_enabled,
        )
        self.result_bus = ResultBus(buffer_size=1000)

        # State
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._stats = LiveStats()
        self._analyze_times: list[float] = []

    @property
    def stats(self) -> LiveStats:
        cache_stats = self._cache.stats
        s = self._stats
        s.cache_hit_rate = cache_stats.vision_cache_hit_rate
        s.frames_skipped_diff = cache_stats.frame_hash_hits
        s.frames_skipped_cache = cache_stats.vision_cache_hits
        if self._analyze_times:
            recent = self._analyze_times[-30:]
            avg_ms = sum(recent) / len(recent)
            s.effective_fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
        return s

    def start(self) -> None:
        """Start video capture and analysis."""
        if self._thread is not None:
            return
        if not self._engine.model_loaded:
            raise RuntimeError("Engine has no model loaded")

        self._stop_event.clear()
        self._grabber.start()
        self._thread = threading.Thread(target=self._analysis_loop, daemon=True)
        self._thread.start()
        self._stats.running = True

    def stop(self) -> None:
        """Stop analysis and release resources."""
        self._stop_event.set()
        self._grabber.stop()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
            self._thread = None
        self._stats.running = False

    def analyze_frame(self, frame: np.ndarray, frame_id: int = 0) -> AnalysisResult | None:
        """Analyze a single frame synchronously (for testing or one-shot use).

        Returns None if frame was skipped (duplicate/cached with no new info).
        """
        return self._process_frame(
            StampedFrame(
                frame_id=frame_id,
                timestamp_ms=time.perf_counter() * 1000,
                image=frame,
                source_fps=0.0,
            )
        )

    def _analysis_loop(self) -> None:
        """Main analysis loop running in dedicated thread."""
        prompt = self._provider.format_prompt(
            self._instruction.prompt,
            system=self._instruction.system,
        )

        while not self._stop_event.is_set():
            batch = self._scheduler.get_batch()
            if not batch:
                time.sleep(0.01)  # no frames yet, brief wait
                continue

            for stamped in batch:
                if self._stop_event.is_set():
                    break
                result = self._process_frame(stamped)
                if result is not None:
                    self.result_bus.publish(result)

    def _process_frame(self, stamped: StampedFrame) -> AnalysisResult | None:
        """Process a single stamped frame through the full pipeline."""
        t0 = time.perf_counter()
        frame = stamped.image
        self._stats.frames_captured += 1

        # Layer 1: Frame difference check
        if self._cache.check_frame_duplicate(frame):
            return None

        # Convert BGR → RGB for the model
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Layer 2: Vision embedding cache check
        cached_tokens = self._cache.get_vision_tokens(rgb)
        if cached_tokens is not None:
            vision_tokens = [cached_tokens]
            encode_ms = 0.0
        else:
            # Full vision encoding
            pil_image = Image.fromarray(rgb)
            t_enc = time.perf_counter()
            vision_tokens = self._engine.encode_vision([pil_image])
            encode_ms = (time.perf_counter() - t_enc) * 1000

            # Update token metadata
            vision_tokens[0].frame_id = stamped.frame_id
            vision_tokens[0].timestamp_ms = stamped.timestamp_ms
            vision_tokens[0].encode_ms = encode_ms

            # Store in cache
            self._cache.store_vision_tokens(rgb, vision_tokens[0])

        # LLM decode
        prompt = self._provider.format_prompt(
            self._instruction.prompt,
            system=self._instruction.system,
        )
        t_dec = time.perf_counter()
        texts = self._engine.decode(
            vision_tokens,
            prompt,
            max_tokens=self._instruction.max_tokens,
            temperature=self._instruction.temperature,
        )
        decode_ms = (time.perf_counter() - t_dec) * 1000

        total_ms = (time.perf_counter() - t0) * 1000
        self._analyze_times.append(total_ms)
        self._stats.frames_analyzed += 1
        self._stats.avg_encode_ms = encode_ms
        self._stats.avg_decode_ms = decode_ms

        text = texts[0] if texts else ""
        structured = self._provider.parse_output(text, self._instruction.output_schema)

        return AnalysisResult(
            text=text,
            frame_id=stamped.frame_id,
            timestamp_ms=stamped.timestamp_ms,
            encode_ms=encode_ms,
            decode_ms=decode_ms,
            structured=structured,
        )