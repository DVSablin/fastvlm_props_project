"""FlexVision Live — Real-time video analysis with metrics overlay.

Captures from camera (or video file), runs analysis in a background thread,
and displays the feed with live metrics and model descriptions overlaid.
Skips near-duplicate frames via perceptual hashing (dHash).

Usage:
    python -m src.demo.live_stream                          # webcam
    python -m src.demo.live_stream --source video.mp4       # video file
    python -m src.demo.live_stream --instruction "Count the people you see"
    python -m src.demo.live_stream --diff-threshold 5       # more aggressive skip
"""

from __future__ import annotations

import argparse
import sys
import textwrap
import threading
import time
from collections import deque

import cv2
import numpy as np
from PIL import Image

from src.backends.mlx_engine import MLXEngine
from src.core.cache import FrameHashCache
from src.core.engine import InferenceEngine
from src.models.fastvlm import FastVLMProvider


class LiveStream:
    """Real-time video analysis with OpenCV overlay display."""

    def __init__(
        self,
        source: str | int = 0,
        model_id: str = "apple/FastVLM-0.5B",
        max_tokens: int = 24,
        instruction: str = "Describe what you see in one short sentence.",
        system: str = "",
        diff_threshold: int = 10,
    ) -> None:
        self.source = source
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.instruction_text = instruction
        self.system_text = system

        # State shared between threads
        self._latest_frame: np.ndarray | None = None
        self._frame_lock = threading.Lock()
        self._stop = threading.Event()

        # Metrics (written by analysis thread, read by display thread)
        self.description: str = ""
        self.frames_captured: int = 0
        self.frames_analyzed: int = 0
        self.frames_skipped: int = 0
        self.last_encode_ms: float = 0.0
        self.last_decode_ms: float = 0.0
        self.last_total_ms: float = 0.0
        self.analysis_fps: float = 0.0
        self.display_fps: float = 0.0
        self.vision_tokens: int = 256

        # Frame differencing — skip near-duplicate frames
        self._frame_differ = FrameHashCache(threshold=diff_threshold)

        # Engine (initialized in setup)
        self._engine: InferenceEngine | None = None
        self._provider: FastVLMProvider | None = None
        self._prompt: str = ""

    def setup(self) -> None:
        """Load model and prepare engine."""
        print(f"Loading model: {self.model_id}")
        self._engine = MLXEngine()
        self._engine.load_model(self.model_id)

        print("Warming up (1024px, 256 vision tokens)...")
        self._engine.warmup(n_iterations=2)

        self._provider = FastVLMProvider(self.model_id)
        self._prompt = self._provider.format_prompt(
            self.instruction_text, system=self.system_text
        )
        print("Ready.\n")

    def run(self) -> None:
        """Main entry point — starts capture, analysis, and display."""
        if self._engine is None:
            self.setup()

        # Start analysis in background
        analysis_thread = threading.Thread(
            target=self._analysis_loop, daemon=True
        )
        analysis_thread.start()

        # Start terminal logger in background
        log_thread = threading.Thread(
            target=self._terminal_log_loop, daemon=True
        )
        log_thread.start()

        # Main display loop
        self._display_loop()

        # Cleanup
        self._stop.set()
        analysis_thread.join(timeout=5.0)
        log_thread.join(timeout=2.0)
        cv2.destroyAllWindows()
        self.print_summary()

    def _display_loop(self) -> None:
        """Main thread: capture frames + render overlay + display."""
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            print(f"ERROR: Cannot open video source: {self.source}")
            return

        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Source: {src_w}x{src_h} @ {src_fps:.0f}fps")
        print("Press 'q' or ESC to quit\n")

        display_times: deque[float] = deque(maxlen=60)

        while not self._stop.is_set():
            ret, frame = cap.read()
            if not ret:
                if isinstance(self.source, str):
                    break  # end of video file
                continue  # camera glitch

            self.frames_captured += 1

            # Share with analysis thread (latest-only, no queue)
            with self._frame_lock:
                self._latest_frame = frame

            # Draw overlay and display
            overlay = self._draw_overlay(frame)
            cv2.imshow("FlexVision Live", overlay)

            # Track display FPS
            now = time.perf_counter()
            display_times.append(now)
            if len(display_times) > 1:
                dt = display_times[-1] - display_times[0]
                if dt > 0:
                    self.display_fps = (len(display_times) - 1) / dt

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break

        self._stop.set()
        cap.release()

    def _analysis_loop(self) -> None:
        """Background thread: continuously analyze the latest frame."""
        analysis_times: deque[float] = deque(maxlen=30)
        prev_frame_id: int = -1

        while not self._stop.is_set():
            # Grab latest frame
            with self._frame_lock:
                frame = self._latest_frame
                frame_id = self.frames_captured

            if frame is None or frame_id == prev_frame_id:
                time.sleep(0.005)
                continue
            prev_frame_id = frame_id

            # Frame differencing — skip near-duplicate frames
            if self._frame_differ.is_duplicate(frame):
                self.frames_skipped += 1
                continue

            t0 = time.perf_counter()

            # Convert BGR → RGB → PIL
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb)

            try:
                # Phase 1: Vision encode
                t_enc = time.perf_counter()
                vision_tokens = self._engine.encode_vision([pil_image])
                self.last_encode_ms = (time.perf_counter() - t_enc) * 1000
                self.vision_tokens = (
                    vision_tokens[0].data.shape[1] if vision_tokens else 0
                )

                # Phase 2: LLM decode
                t_dec = time.perf_counter()
                texts = self._engine.decode(
                    vision_tokens,
                    self._prompt,
                    max_tokens=self.max_tokens,
                    temperature=0.0,
                )
                self.last_decode_ms = (time.perf_counter() - t_dec) * 1000

                self.description = texts[0] if texts else ""
                self.last_total_ms = (time.perf_counter() - t0) * 1000
                self.frames_analyzed += 1

                # Per-frame terminal log
                desc_short = self.description.replace("\n", " ").strip()[:120]
                print(
                    f"\033[36m[frame {self.frames_analyzed:>4}]\033[0m "
                    f"enc={self.last_encode_ms:>5.0f}ms  "
                    f"dec={self.last_decode_ms:>5.0f}ms  "
                    f"total={self.last_total_ms:>5.0f}ms  "
                    f"skip={self.frames_skipped}  "
                    f"| {desc_short}"
                )

            except Exception as e:
                self.description = f"[Error: {e}]"
                print(f"\033[31m[error]\033[0m {e}")

            # Track analysis FPS
            now = time.perf_counter()
            analysis_times.append(now)
            if len(analysis_times) > 1:
                dt = analysis_times[-1] - analysis_times[0]
                if dt > 0:
                    self.analysis_fps = (len(analysis_times) - 1) / dt

    def _terminal_log_loop(self) -> None:
        """Periodic terminal summary with rolling stats."""
        interval = 5.0  # seconds between summary lines
        while not self._stop.is_set():
            self._stop.wait(timeout=interval)
            if self._stop.is_set():
                break
            if self.frames_analyzed == 0:
                continue
            analysis_bar = self._fps_bar(self.analysis_fps, max_fps=4.0)
            skip_pct = (
                self.frames_skipped * 100 // max(self.frames_skipped + self.frames_analyzed, 1)
            )
            print(
                f"\033[33m[stats]\033[0m "
                f"analysis={self.analysis_fps:.2f} FPS {analysis_bar}  "
                f"display={self.display_fps:.0f} FPS  "
                f"analyzed={self.frames_analyzed}  "
                f"skipped={self.frames_skipped} ({skip_pct}%)  "
                f"captured={self.frames_captured}  "
                f"enc={self.last_encode_ms:.0f}ms  "
                f"dec={self.last_decode_ms:.0f}ms"
            )

    @staticmethod
    def _fps_bar(fps: float, max_fps: float = 4.0, width: int = 20) -> str:
        """Render a small ASCII bar for FPS."""
        filled = int(min(fps / max_fps, 1.0) * width)
        return f"[{'#' * filled}{'.' * (width - filled)}]"

    def print_summary(self) -> None:
        """Print final session summary to terminal."""
        duration = self.frames_captured / max(self.display_fps, 1.0)
        print(f"\n\033[1m{'=' * 60}\033[0m")
        print(f"\033[1m  FlexVision Session Summary\033[0m")
        print(f"\033[1m{'=' * 60}\033[0m")
        skip_pct = (
            self.frames_skipped * 100 // max(self.frames_skipped + self.frames_analyzed, 1)
        )
        print(f"  Model:           {self.model_id}")
        print(f"  Instruction:     {self.instruction_text[:60]}")
        print(f"  Duration:        {duration:.1f}s")
        print(f"  Frames captured: {self.frames_captured}")
        print(f"  Frames analyzed: {self.frames_analyzed}")
        print(f"  Frames skipped:  {self.frames_skipped} ({skip_pct}% duplicate)")
        print(f"  Analysis FPS:    {self.analysis_fps:.2f}")
        print(f"  Display FPS:     {self.display_fps:.0f}")
        print(f"  Last encode:     {self.last_encode_ms:.0f}ms")
        print(f"  Last decode:     {self.last_decode_ms:.0f}ms")
        print(f"  Last total:      {self.last_total_ms:.0f}ms")
        print(f"  Last output:     {self.description.replace(chr(10), ' ')[:100]}")
        print(f"\033[1m{'=' * 60}\033[0m\n")

    def _draw_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Draw metrics panel and description box on the frame."""
        overlay = frame.copy()
        h, w = overlay.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        # ── Top panel: metrics ──────────────────────────────────
        panel_h = 130
        panel = overlay[:panel_h].copy()
        cv2.rectangle(overlay, (0, 0), (w, panel_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay[:panel_h], 0.75, panel, 0.25, 0, overlay[:panel_h])

        y = 22
        # Title
        cv2.putText(
            overlay,
            f"FlexVision Live | {self.model_id}",
            (10, y), font, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
        )

        # FPS
        y += 24
        analysis_color = (
            (0, 255, 0) if self.analysis_fps >= 1.5
            else (0, 255, 255) if self.analysis_fps >= 0.8
            else (0, 100, 255)
        )
        cv2.putText(
            overlay,
            f"Analysis: {self.analysis_fps:.1f} FPS",
            (10, y), font, 0.6, analysis_color, 1, cv2.LINE_AA,
        )
        cv2.putText(
            overlay,
            f"Display: {self.display_fps:.0f} FPS",
            (280, y), font, 0.5, (180, 180, 180), 1, cv2.LINE_AA,
        )

        # Timings
        y += 24
        cv2.putText(
            overlay,
            f"Encode: {self.last_encode_ms:.0f}ms",
            (10, y), font, 0.5, (100, 255, 100), 1, cv2.LINE_AA,
        )
        cv2.putText(
            overlay,
            f"Decode: {self.last_decode_ms:.0f}ms",
            (180, y), font, 0.5, (100, 200, 255), 1, cv2.LINE_AA,
        )
        cv2.putText(
            overlay,
            f"Total: {self.last_total_ms:.0f}ms",
            (350, y), font, 0.5, (255, 255, 100), 1, cv2.LINE_AA,
        )

        # Counters
        y += 24
        skip_pct = (
            self.frames_skipped * 100 // max(self.frames_skipped + self.frames_analyzed, 1)
        )
        cv2.putText(
            overlay,
            f"Analyzed: {self.frames_analyzed}  "
            f"Skipped: {self.frames_skipped} ({skip_pct}%)  "
            f"Captured: {self.frames_captured}",
            (10, y), font, 0.45, (180, 180, 180), 1, cv2.LINE_AA,
        )

        # Instruction
        y += 20
        instr_short = self.instruction_text[:80]
        cv2.putText(
            overlay,
            f"Instruction: {instr_short}",
            (10, y), font, 0.4, (150, 150, 200), 1, cv2.LINE_AA,
        )

        # ── Bottom panel: description ───────────────────────────
        desc = self.description.strip() if self.description else "Waiting for first analysis..."
        lines = textwrap.wrap(desc, width=int(w / 9))[:4]  # max 4 lines
        box_h = 20 + len(lines) * 22
        desc_y = h - box_h

        bottom = overlay[desc_y:].copy()
        cv2.rectangle(overlay, (0, desc_y), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay[desc_y:], 0.8, bottom, 0.2, 0, overlay[desc_y:])

        for i, line in enumerate(lines):
            cv2.putText(
                overlay, line,
                (10, desc_y + 18 + i * 22),
                font, 0.5, (0, 255, 255), 1, cv2.LINE_AA,
            )

        # ── FPS badge (top-right) ───────────────────────────────
        fps_text = f"{self.analysis_fps:.1f}"
        (tw, th), _ = cv2.getTextSize(fps_text, font, 1.2, 2)
        bx = w - tw - 20
        cv2.putText(
            overlay, fps_text,
            (bx, 45), font, 1.2, analysis_color, 2, cv2.LINE_AA,
        )
        cv2.putText(
            overlay, "FPS",
            (bx + tw + 4, 45), font, 0.5, analysis_color, 1, cv2.LINE_AA,
        )

        return overlay


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FlexVision Live — Real-time video analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              python -m src.demo.live_stream
              python -m src.demo.live_stream --source video.mp4
              python -m src.demo.live_stream --max-tokens 48 --instruction "List all objects visible"
              python -m src.demo.live_stream --diff-threshold 5 --system "You are a security monitor"
        """),
    )
    parser.add_argument(
        "--source", default="0",
        help="Video source: camera index (0,1,...) or file path (default: 0)",
    )
    parser.add_argument(
        "--model", default="apple/FastVLM-0.5B",
        help="Model ID",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=24,
        help="Max output tokens per frame (default: 24)",
    )
    parser.add_argument(
        "--instruction",
        default="Describe what you see in one short sentence.",
        help="Analysis instruction / prompt",
    )
    parser.add_argument(
        "--system", default="",
        help="System prompt (optional)",
    )
    parser.add_argument(
        "--diff-threshold", type=int, default=10,
        help="Frame diff threshold 0-64 (lower = skip more duplicates, default: 10)",
    )
    args = parser.parse_args()

    # Parse source: int for camera, str for file
    try:
        source: str | int = int(args.source)
    except ValueError:
        source = args.source

    demo = LiveStream(
        source=source,
        model_id=args.model,
        max_tokens=args.max_tokens,
        instruction=args.instruction,
        system=args.system,
        diff_threshold=args.diff_threshold,
    )
    demo.setup()
    demo.run()


if __name__ == "__main__":
    main()