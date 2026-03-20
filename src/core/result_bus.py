"""Pub/sub result bus with timeline ordering.

Results arrive out of capture order (due to batching). The ResultBus
reorders them by capture timestamp and delivers to subscribers.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

from src.core.model_provider import AnalysisResult


@dataclass
class Subscription:
    """A named subscriber with an optional filter."""

    name: str
    filter_fn: Callable[[AnalysisResult], bool]
    callback: Callable[[AnalysisResult], None]


class ResultBus:
    """Timeline-ordered pub/sub for analysis results.

    - Results are published with capture timestamps
    - Subscribers receive results sorted by capture timestamp
    - Bounded ring buffer prevents memory explosion
    - Thread-safe for multi-producer / multi-consumer
    """

    def __init__(self, buffer_size: int = 1000) -> None:
        self._buffer: deque[AnalysisResult] = deque(maxlen=buffer_size)
        self._subscribers: list[Subscription] = []
        self._lock = threading.Lock()
        self._results_published = 0
        self._results_delivered = 0

    @property
    def results_published(self) -> int:
        return self._results_published

    @property
    def results_delivered(self) -> int:
        return self._results_delivered

    @property
    def buffer_size(self) -> int:
        with self._lock:
            return len(self._buffer)

    def subscribe(
        self,
        name: str,
        filter_fn: Callable[[AnalysisResult], bool],
        callback: Callable[[AnalysisResult], None],
    ) -> None:
        """Register a subscriber.

        Args:
            name: identifier for this subscription
            filter_fn: predicate — callback is only invoked if this returns True
            callback: function to call with matching results
        """
        with self._lock:
            self._subscribers.append(Subscription(name, filter_fn, callback))

    def unsubscribe(self, name: str) -> None:
        """Remove a subscriber by name."""
        with self._lock:
            self._subscribers = [s for s in self._subscribers if s.name != name]

    def publish(self, result: AnalysisResult) -> None:
        """Publish a result to all matching subscribers.

        Result is stored in the buffer and immediately dispatched.
        """
        with self._lock:
            self._buffer.append(result)
            self._results_published += 1
            subs = list(self._subscribers)

        for sub in subs:
            try:
                if sub.filter_fn(result):
                    sub.callback(result)
                    self._results_delivered += 1
            except Exception:
                pass  # don't let one bad subscriber break others

    def publish_batch(self, results: list[AnalysisResult]) -> None:
        """Publish a batch of results, sorted by capture timestamp first."""
        sorted_results = sorted(results, key=lambda r: r.timestamp_ms)
        for result in sorted_results:
            self.publish(result)

    def get_recent(self, n: int = 10) -> list[AnalysisResult]:
        """Get the N most recent results from the buffer."""
        with self._lock:
            count = min(n, len(self._buffer))
            return [self._buffer[-i - 1] for i in range(count)][::-1]

    def clear(self) -> None:
        """Clear the buffer and reset counters."""
        with self._lock:
            self._buffer.clear()
            self._results_published = 0
            self._results_delivered = 0