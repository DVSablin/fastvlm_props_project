"""Per-phase benchmark harness for FlexVision engines.

Measures vision encoding, LLM decoding, and end-to-end performance
across batch sizes, output token counts, and resolutions.

Usage:
    python -m src.benchmarks.performance [--model MODEL] [--iterations N]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from src.core.engine import InferenceEngine


@dataclass
class PhaseResult:
    """Timing results for a single benchmark phase."""

    name: str
    iterations: int
    times_ms: list[float]
    min_ms: float = 0.0
    max_ms: float = 0.0
    mean_ms: float = 0.0
    median_ms: float = 0.0
    stdev_ms: float = 0.0
    fps: float = 0.0

    def __post_init__(self) -> None:
        if self.times_ms:
            self.min_ms = min(self.times_ms)
            self.max_ms = max(self.times_ms)
            self.mean_ms = statistics.mean(self.times_ms)
            self.median_ms = statistics.median(self.times_ms)
            self.stdev_ms = statistics.stdev(self.times_ms) if len(self.times_ms) > 1 else 0.0
            self.fps = 1000.0 / self.mean_ms if self.mean_ms > 0 else 0.0


@dataclass
class BenchmarkReport:
    """Complete benchmark report."""

    model_id: str
    backend: str
    timestamp: str = ""
    warmup_iterations: int = 0
    results: list[PhaseResult] = field(default_factory=list)
    peak_memory_mb: float = 0.0

    def summary_table(self) -> str:
        lines = [
            f"\n{'='*70}",
            f"  Benchmark Report: {self.model_id}",
            f"  Backend: {self.backend}  |  Peak Memory: {self.peak_memory_mb:.0f} MB",
            f"{'='*70}",
            f"  {'Phase':<30} {'Mean':>8} {'Median':>8} {'Min':>8} {'StdDev':>8} {'FPS':>8}",
            f"  {'-'*30} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8}",
        ]
        for r in self.results:
            lines.append(
                f"  {r.name:<30} {r.mean_ms:>7.1f}ms {r.median_ms:>7.1f}ms "
                f"{r.min_ms:>7.1f}ms {r.stdev_ms:>7.1f}ms {r.fps:>7.1f}"
            )
        lines.append(f"{'='*70}")
        return "\n".join(lines)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def _make_test_image(width: int, height: int) -> Image.Image:
    """Generate a synthetic test image with varied content."""
    arr = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    # Add some structure: horizontal gradient + colored rectangles
    arr[:, :, 0] = np.linspace(0, 255, width, dtype=np.uint8)
    arr[height // 4 : height // 2, width // 4 : width // 2] = [255, 0, 0]
    arr[height // 2 : 3 * height // 4, width // 2 : 3 * width // 4] = [0, 0, 255]
    return Image.fromarray(arr)


def benchmark_encode(
    engine: InferenceEngine,
    iterations: int,
    batch_sizes: list[int],
    resolution: int = 336,
) -> list[PhaseResult]:
    """Benchmark vision encoding across batch sizes."""
    results = []
    for bs in batch_sizes:
        images = [_make_test_image(resolution, resolution) for _ in range(bs)]
        times = []
        for _ in range(iterations):
            t0 = time.perf_counter()
            engine.encode_vision(images)
            times.append((time.perf_counter() - t0) * 1000)
        results.append(PhaseResult(
            name=f"encode (batch={bs}, {resolution}px)",
            iterations=iterations,
            times_ms=times,
        ))
    return results


def benchmark_decode(
    engine: InferenceEngine,
    iterations: int,
    token_counts: list[int],
    resolution: int = 336,
) -> list[PhaseResult]:
    """Benchmark LLM decoding at different output token counts."""
    img = _make_test_image(resolution, resolution)
    vision_tokens = engine.encode_vision([img])

    results = []
    for max_tok in token_counts:
        times = []
        for _ in range(iterations):
            t0 = time.perf_counter()
            engine.decode(vision_tokens, "Describe this image.", max_tokens=max_tok)
            times.append((time.perf_counter() - t0) * 1000)
        results.append(PhaseResult(
            name=f"decode (max_tokens={max_tok})",
            iterations=iterations,
            times_ms=times,
        ))
    return results


def benchmark_infer(
    engine: InferenceEngine,
    iterations: int,
    token_counts: list[int],
    resolution: int = 336,
) -> list[PhaseResult]:
    """Benchmark end-to-end inference."""
    img = _make_test_image(resolution, resolution)

    results = []
    for max_tok in token_counts:
        times = []
        for _ in range(iterations):
            t0 = time.perf_counter()
            engine.infer([img], "Describe this image.", max_tokens=max_tok)
            times.append((time.perf_counter() - t0) * 1000)
        results.append(PhaseResult(
            name=f"infer e2e (max_tokens={max_tok})",
            iterations=iterations,
            times_ms=times,
        ))
    return results


def benchmark_resolution(
    engine: InferenceEngine,
    iterations: int,
    resolutions: list[int],
) -> list[PhaseResult]:
    """Benchmark encode at different input resolutions."""
    results = []
    for res in resolutions:
        img = _make_test_image(res, res)
        times = []
        for _ in range(iterations):
            t0 = time.perf_counter()
            vt = engine.encode_vision([img])
            times.append((time.perf_counter() - t0) * 1000)
        token_count = vt[0].data.shape[1] if vt else 0
        results.append(PhaseResult(
            name=f"encode {res}px → {token_count} tokens",
            iterations=iterations,
            times_ms=times,
        ))
    return results


def _get_peak_memory(backend: str) -> float:
    """Get peak memory usage for the given backend."""
    if backend == "mlx":
        try:
            import mlx.core as mx
            return mx.get_peak_memory() / 1e6
        except ImportError:
            return 0.0
    elif backend == "mps":
        try:
            import torch
            if torch.backends.mps.is_available():
                # current_allocated_size is more reliable than driver_allocated_size
                return torch.mps.current_allocated_size() / 1e6
        except (ImportError, AttributeError):
            pass
    return 0.0


def run_benchmark(
    engine: InferenceEngine,
    model_id: str,
    backend: str = "mlx",
    iterations: int = 5,
    warmup: int = 3,
) -> BenchmarkReport:
    """Run the full benchmark suite."""
    report = BenchmarkReport(
        model_id=model_id,
        backend=backend,
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
        warmup_iterations=warmup,
    )

    print(f"Warming up ({warmup} iterations)...")
    engine.warmup(n_iterations=warmup)

    # 1. Encode across batch sizes
    print("\nBenchmarking encode (batch sizes)...")
    report.results.extend(
        benchmark_encode(engine, iterations, batch_sizes=[1, 2, 4])
    )

    # 2. Decode at different output lengths
    print("Benchmarking decode (token counts)...")
    report.results.extend(
        benchmark_decode(engine, iterations, token_counts=[16, 32, 64])
    )

    # 3. End-to-end
    print("Benchmarking end-to-end infer...")
    report.results.extend(
        benchmark_infer(engine, iterations, token_counts=[16, 32, 64])
    )

    # 4. Resolution sweep
    print("Benchmarking resolution sweep...")
    report.results.extend(
        benchmark_resolution(engine, iterations, resolutions=[224, 336, 512, 768])
    )

    report.peak_memory_mb = _get_peak_memory(backend)

    return report


def _create_engine(backend: str, vision_resolution: int | None = None) -> InferenceEngine:
    """Create engine instance for the given backend."""
    if backend == "mlx":
        from src.backends.mlx_engine import MLXEngine
        return MLXEngine(vision_resolution=vision_resolution)
    elif backend == "mps":
        from src.backends.mps_engine import MPSEngine
        return MPSEngine(vision_resolution=vision_resolution)
    else:
        raise ValueError(f"Unknown backend: {backend}")


def run_comparison(
    model_id: str,
    backends: list[str],
    iterations: int = 5,
    warmup: int = 3,
    output_dir: str | None = None,
    vision_resolution: int | None = None,
) -> list[BenchmarkReport]:
    """Run benchmarks on multiple backends and print comparison."""
    reports: list[BenchmarkReport] = []

    for backend in backends:
        print(f"\n{'='*70}")
        res_label = f" @ {vision_resolution}px" if vision_resolution else ""
        print(f"  Backend: {backend.upper()}{res_label}")
        print(f"{'='*70}")

        engine = _create_engine(backend, vision_resolution=vision_resolution)
        print(f"Loading model: {model_id}")
        engine.load_model(model_id)

        report = run_benchmark(
            engine, model_id, backend=backend,
            iterations=iterations, warmup=warmup,
        )
        reports.append(report)
        print(report.summary_table())

        engine.unload_model()

    # Print comparison table
    if len(reports) > 1:
        _print_comparison(reports)

    # Save reports
    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        for r in reports:
            path = out / f"benchmark_{r.backend}.json"
            path.write_text(r.to_json())
            print(f"Saved: {path}")

    return reports


def _print_comparison(reports: list[BenchmarkReport]) -> None:
    """Print side-by-side comparison of benchmark reports."""
    print(f"\n{'='*80}")
    print("  COMPARISON: " + " vs ".join(r.backend.upper() for r in reports))
    print(f"{'='*80}")

    # Build name→backend→result mapping
    all_names: list[str] = []
    by_name: dict[str, dict[str, PhaseResult]] = {}
    for r in reports:
        for pr in r.results:
            if pr.name not in by_name:
                by_name[pr.name] = {}
                all_names.append(pr.name)
            by_name[pr.name][r.backend] = pr

    backends = [r.backend for r in reports]
    header = f"  {'Phase':<30}"
    for b in backends:
        header += f" {b.upper():>12}"
    if len(backends) == 2:
        header += f" {'Speedup':>10}"
    print(header)
    print(f"  {'-'*30}" + f" {'-'*12}" * len(backends) + (" " + "-"*10 if len(backends) == 2 else ""))

    for name in all_names:
        row = f"  {name:<30}"
        vals = []
        for b in backends:
            if b in by_name[name]:
                ms = by_name[name][b].mean_ms
                row += f" {ms:>10.1f}ms"
                vals.append(ms)
            else:
                row += f" {'N/A':>12}"
                vals.append(None)

        if len(backends) == 2 and all(v is not None and v > 0 for v in vals):
            speedup = vals[0] / vals[1]
            winner = backends[1] if speedup > 1 else backends[0]
            ratio = max(speedup, 1 / speedup)
            row += f" {ratio:>6.2f}x {winner}"
        print(row)

    print(f"\n  Peak Memory:")
    for r in reports:
        print(f"    {r.backend.upper()}: {r.peak_memory_mb:.0f} MB")
    print(f"{'='*80}")


def main() -> None:
    parser = argparse.ArgumentParser(description="FlexVision Performance Benchmark")
    parser.add_argument("--model", default="apple/FastVLM-0.5B", help="Model ID")
    parser.add_argument("--backend", default="mlx", choices=["mlx", "mps", "both"],
                        help="Backend to benchmark")
    parser.add_argument("--iterations", type=int, default=5, help="Iterations per test")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup iterations")
    parser.add_argument("--resolution", type=int, default=None,
                        help="Vision resolution override (e.g. 384, 512). Default: 1024")
    parser.add_argument("--output", type=str, default=None, help="Save JSON report(s) to dir")
    args = parser.parse_args()

    if args.backend == "both":
        run_comparison(
            model_id=args.model,
            backends=["mlx", "mps"],
            iterations=args.iterations,
            warmup=args.warmup,
            output_dir=args.output,
            vision_resolution=args.resolution,
        )
    else:
        engine = _create_engine(args.backend, vision_resolution=args.resolution)
        res_label = f" @ {args.resolution}px" if args.resolution else ""
        print(f"Loading model: {args.model}{res_label}")
        engine.load_model(args.model)

        report = run_benchmark(
            engine,
            model_id=args.model,
            backend=args.backend,
            iterations=args.iterations,
            warmup=args.warmup,
        )

        print(report.summary_table())

        if args.output:
            out = Path(args.output)
            out.mkdir(parents=True, exist_ok=True)
            path = out / f"benchmark_{args.backend}.json"
            path.write_text(report.to_json())
            print(f"\nJSON report saved to {path}")


if __name__ == "__main__":
    main()