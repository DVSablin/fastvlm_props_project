"""Frame capture, differencing, and batch scheduling.

FrameGrabber  — dedicated thread, captures into ring buffer
FrameDiffer   — CPU pre-filter, skips static frames
BatchScheduler — pulls frames for engine, adaptive backpressure
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np


@dataclass
class StampedFrame:
    """A captured frame with metadata."""

    frame_id: int
    timestamp_ms: float
    image: np.ndarray  # (H, W, 3) uint8 BGR from OpenCV
    source_fps: float


class FrameGrabber:
    """Captures video frames into a ring buffer in a dedicated thread.

    Drops oldest frames when buffer is full (real-time priority: freshness > completeness).
    """

    def __init__(
        self,
        source: str | int = 0,
        buffer_size: int = 32,
    ) -> None:
        self._source = source
        self._buffer_size = buffer_size
        self._buffer: deque[StampedFrame] = deque(maxlen=buffer_size)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame_counter = 0
        self._source_fps = 0.0
        self._running = False

    @property
    def source_fps(self) -> float:
        return self._source_fps

    @property
    def buffer_size(self) -> int:
        with self._lock:
            return len(self._buffer)

    @property
    def running(self) -> bool:
        return self._running

    def start(self) -> None:
        """Start capture thread."""
        if self._running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        self._running = True

    def stop(self) -> None:
        """Stop capture thread and release resources."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        self._running = False

    def grab(self, n: int = 1) -> list[StampedFrame]:
        """Grab up to n frames from the buffer (newest first)."""
        with self._lock:
            if not self._buffer:
                return []
            # Take the n most recent frames
            count = min(n, len(self._buffer))
            frames = [self._buffer[-i - 1] for i in range(count)]
            return list(reversed(frames))

    def grab_latest(self) -> StampedFrame | None:
        """Grab only the latest frame, discard all others."""
        with self._lock:
            if not self._buffer:
                return None
            frame = self._buffer[-1]
            self._buffer.clear()
            return frame

    def _capture_loop(self) -> None:
        """Main capture loop running in dedicated thread."""
        cap = cv2.VideoCapture(self._source)
        if not cap.isOpened():
            self._running = False
            return

        self._source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        try:
            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    # End of file or camera error
                    if isinstance(self._source, str):
                        break  # end of video file
                    continue  # camera glitch, retry

                stamped = StampedFrame(
                    frame_id=self._frame_counter,
                    timestamp_ms=time.perf_counter() * 1000,
                    image=frame,
                    source_fps=self._source_fps,
                )
                self._frame_counter += 1

                with self._lock:
                    self._buffer.append(stamped)  # auto-evicts oldest if full
        finally:
            cap.release()
            self._running = False


class BatchScheduler:
    """Pulls frames from the grabber and organizes them into batches.

    Supports backpressure: when engine is busy, only keep the latest frame(s).
    """

    def __init__(
        self,
        grabber: FrameGrabber,
        batch_size: int = 1,
        strategy: Literal["latest_n", "uniform", "every_nth"] = "latest_n",
    ) -> None:
        self._grabber = grabber
        self._batch_size = batch_size
        self._strategy = strategy
        self._frames_scheduled = 0
        self._frames_skipped = 0

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @batch_size.setter
    def batch_size(self, value: int) -> None:
        self._batch_size = max(1, value)

    @property
    def skip_ratio(self) -> float:
        total = self._frames_scheduled + self._frames_skipped
        return self._frames_skipped / total if total > 0 else 0.0

    def get_batch(self) -> list[StampedFrame]:
        """Get the next batch of frames to process.

        Returns empty list if no frames available.
        """
        if self._strategy == "latest_n":
            return self._strategy_latest_n()
        elif self._strategy == "uniform":
            return self._strategy_uniform()
        elif self._strategy == "every_nth":
            return self._strategy_every_nth()
        return self._strategy_latest_n()

    def _strategy_latest_n(self) -> list[StampedFrame]:
        """Take the N most recent frames, discard older ones."""
        frames = self._grabber.grab(self._batch_size)
        self._frames_scheduled += len(frames)
        skipped = self._grabber.buffer_size  # remaining in buffer = skipped
        self._frames_skipped += skipped
        return frames

    def _strategy_uniform(self) -> list[StampedFrame]:
        """Sample uniformly from available buffer."""
        all_frames = self._grabber.grab(self._grabber.buffer_size)
        if not all_frames:
            return []
        if len(all_frames) <= self._batch_size:
            self._frames_scheduled += len(all_frames)
            return all_frames
        # Uniform sampling
        indices = np.linspace(0, len(all_frames) - 1, self._batch_size, dtype=int)
        selected = [all_frames[i] for i in indices]
        self._frames_scheduled += len(selected)
        self._frames_skipped += len(all_frames) - len(selected)
        return selected

    def _strategy_every_nth(self) -> list[StampedFrame]:
        """Take every Nth frame from buffer."""
        all_frames = self._grabber.grab(self._grabber.buffer_size)
        if not all_frames:
            return []
        n = max(1, len(all_frames) // self._batch_size)
        selected = all_frames[::n][: self._batch_size]
        self._frames_scheduled += len(selected)
        self._frames_skipped += len(all_frames) - len(selected)
        return selected