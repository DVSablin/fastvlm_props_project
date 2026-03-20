# FlexVision — Flexible Stream Video Analysis Engine

## Mission

Achieve **maximum analyzable FPS** for streaming video using Vision Language Models on Apple Silicon. The system must be backend-agnostic, model-agnostic, and reusable across use cases (real-time video, document parsing, image analysis).

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────────────────┐
│                          APPLICATION LAYER                               │
│  ┌──────────────────┐  ┌──────────────────┐  ┌───────────────────────┐  │
│  │  VideoAnalyzer   │  │ DocumentAnalyzer  │  │   CustomAnalyzer     │  │
│  │  (stream → acts) │  │ (pdf/img → text)  │  │   (user-defined)    │  │
│  └───────┬──────────┘  └───────┬──────────┘  └───────┬──────────────┘  │
│          │                     │                     │                   │
│  ┌───────▼─────────────────────▼─────────────────────▼───────────────┐  │
│  │                    InstructionRouter                               │  │
│  │    Routes frames + instructions → engine → decision/output        │  │
│  └───────┬───────────────────────────────────────────────────────────┘  │
│          │                                                              │
├──────────┼──────────────────────────────────────────────────────────────┤
│          │              PERFORMANCE ENGINE LAYER                        │
│  ┌───────▼──────────────────────────────────────────────────────────┐   │
│  │                      FrameOrchestrator                           │   │
│  │                                                                  │   │
│  │  Stage 0         Stage 1           Stage 2          Stage 3      │   │
│  │ ┌───────────┐  ┌──────────────┐  ┌──────────────┐ ┌──────────┐  │   │
│  │ │ Frame     │  │ FrameDiffer  │  │ Vision       │ │ LLM      │  │   │
│  │ │ Grabber   │→ │ (CPU 0.1ms)  │→ │ Encoder      │→│ Decoder  │  │   │
│  │ │ (thread)  │  │ skip static  │  │ (GPU batch)  │ │ (GPU seq)│  │   │
│  │ │           │  │ frames       │  │ + cache      │ │ + cache  │  │   │
│  │ └───────────┘  └──────────────┘  └──────────────┘ └────┬─────┘  │   │
│  │                                                        │         │   │
│  │                                         ┌──────────────▼──────┐  │   │
│  │                                         │    ResultBus        │  │   │
│  │                                         │  (pub/sub timeline) │  │   │
│  │                                         └─────────────────────┘  │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│                                    │                                    │
├────────────────────────────────────┼────────────────────────────────────┤
│                                    │     BACKEND LAYER                  │
│                 ┌──────────────────┼──────────────────┐                 │
│                 │                  │                  │                  │
│          ┌──────▼───┐       ┌──────▼───┐      ┌──────▼───┐             │
│          │ MLXEngine│       │ MPSEngine│      │CUDAEngine│             │
│          │  (mlx)   │       │ (torch)  │      │ (future) │             │
│          └──────┬───┘       └──────┬───┘      └──────┬───┘             │
│                 │                  │                  │                  │
│          ┌──────▼───┐       ┌──────▼───┐      ┌──────▼───┐             │
│          │ FastVLM  │       │ FastVLM  │      │ AnyModel │             │
│          │ (mlx-vlm)│       │ (torch)  │      │ (future) │             │
│          └──────────┘       └──────────┘      └──────────┘             │
│                                                                         │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │                      CACHE LAYER                                 │   │
│  │  ┌────────────────┐ ┌──────────────────┐ ┌───────────────────┐  │   │
│  │  │ Frame Hash     │ │ Vision Embedding │ │ KV Prefix         │  │   │
│  │  │ Cache          │ │ Cache            │ │ Cache             │  │   │
│  │  │ (skip dupes)   │ │ (skip re-encode) │ │ (skip re-prefill) │  │   │
│  │  └────────────────┘ └──────────────────┘ └───────────────────┘  │   │
│  └──────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Core Design Principles

### 1. Single Model, Pipelined Stages (not concurrent instances)

**Why not multiple model instances:**
- Running 2+ model copies **fragments unified memory** and kills throughput
- Metal command buffer contention between instances causes stalls

**Why not "never concurrent" either:**
- A single model CAN process interleaved work via **continuous batching** —
  new requests join at token boundaries, completed ones exit without blocking
  (proven: 3.7x throughput scaling at 16 concurrent requests on M4 Max, omlx 2026)
- The key distinction: one model instance, multiple in-flight requests

**Our approach: 4-stage pipeline with explicit phase separation:**

```
Time →

Thread 1 (Grab):     [F1][F2][F3][F4][F5][F6][F7][F8] ...
                       │       │       │       │
Stage 1 (Differ):    [diff]  [diff]  [diff]  [diff]      ← CPU, ~0.1ms
                       │       ✗skip   │       ✗skip
                       ▼               ▼
Stage 2 (Encode):    [encode F1]     [encode F5]          ← GPU, batchable, ~2-5ms
                       │               │
                       ▼               ▼
Stage 3 (Decode):    [decode F1----] [decode F5----]      ← GPU, sequential, ~50-200ms
                                │               │
Result Bus:                  [R1 emit]       [R5 emit]
```

**Critical insight: VLM inference has two phases with different characteristics.**

| Phase | Component | GPU Batchable? | Latency | Optimization |
|-------|-----------|---------------|---------|-------------|
| Vision encoding | FastViTHD (CNN+Transformer) | **YES** — true tensor batching | ~2-5ms/frame | Batch N frames in one forward pass |
| LLM decoding | Qwen2 (autoregressive) | **Partially** — continuous batching | ~50-200ms/frame | KV prefix cache, short output |

The vision encoder produces **36 tokens per frame** (vs 576 for ViT-L/14). This is FastVLM's core advantage — the vision phase is almost free. **The LLM decode is the bottleneck.**

### 2. Three-Layer Cache System

Consecutive video frames are highly redundant. Caching is the single biggest FPS multiplier.

**Layer 1 — Frame Hash Cache (CPU, pre-ML):**
```python
frame_hash = perceptual_hash(frame)  # or dhash, 64-bit
if hamming_distance(frame_hash, prev_hash) < threshold:
    skip  # frame hasn't changed meaningfully
```
Cost: ~0.05ms. Benefit: eliminates static frames entirely.

**Layer 2 — Vision Embedding Cache (GPU):**
```python
content_hash = sha256(frame_pixels)
if content_hash in vision_cache:
    visual_tokens = vision_cache[content_hash]  # skip encode
else:
    visual_tokens = vision_encoder.encode(frame)
    vision_cache[content_hash] = visual_tokens
```
Benchmark: **7.8x speedup** on cache hit (omlx, Qwen3-VL-8B).
For video: even partial similarity can be exploited with content-based hashing.

**Layer 3 — KV Prefix Cache (GPU, LLM-level):**
The system prompt + instruction text is **identical across all frames**. Its KV state
can be computed once and reused:
```
First frame:  [encode system+prompt KV] + [encode visual tokens] + [decode] = slow
Next frames:  [reuse system+prompt KV]  + [encode visual tokens] + [decode] = fast
```
Benchmark: **5.8x TTFT reduction** (512-token shared prefix).
Combined with vision cache: **28x total speedup** on cached queries.

### 3. Dual Decode Strategy

Two modes for different performance/awareness tradeoffs:

**Mode A — Per-Frame Decode (simple, lower FPS):**
Each frame gets full LLM generation independently.
```
Frame → visual tokens → LLM("Describe what you see") → text output
```
Best for: alerts, simple detection, document analysis.
Expected: ~3-15 FPS depending on output length and caching.

**Mode B — Semantic Carrier Accumulation (advanced, higher FPS):**
Inspired by VideoScan (CVPR 2025). Compress each frame to a single semantic token,
accumulate over a sliding window, decode only on demand or at intervals.
```
Frame → visual tokens → avg_pool → 1 carrier token → accumulate in window[64]
                                                          │
                                              On trigger: [decode over all carriers]
```
- **99% vision token reduction** per frame
- LLM decoding happens at intervals (e.g., every 2s) or on detected change
- Temporal context: the model "sees" 64 frames of history in one decode call
- Expected: **20-40+ effective FPS** for scene understanding

The system supports both modes via `Instruction.decode_strategy`.

### 4. Adaptive Frame Skipping (revised)

Three-level skip strategy, layered:

```python
# Level 1: Source-level — match model throughput
effective_fps = min(source_fps, model_throughput_fps)
skip_interval = source_fps / effective_fps

# Level 2: Content-level — skip unchanged frames (FrameDiffer)
if frame_difference(current, previous) < diff_threshold:
    skip  # nothing changed, no point analyzing

# Level 3: Backpressure — if engine is busy, grab only latest
if engine_busy and ring_buffer.size > 1:
    discard_all_but_latest()  # real-time priority: freshness > completeness
```

The system continuously measures actual throughput and adapts all three levels.

### 5. Backend Abstraction

All backends implement a **two-phase interface** reflecting the actual VLM architecture:

```python
class InferenceEngine(ABC):
    """Single model instance, two-phase inference."""

    @abstractmethod
    def load_model(self, model_id: str, **kwargs) -> None: ...

    @abstractmethod
    def encode_vision(self, images: list[Image]) -> list[VisionTokens]:
        """Phase 1: Batch-encode images to visual token sequences.
        This IS truly batchable — multiple images in one forward pass."""
        ...

    @abstractmethod
    def decode(self, vision_tokens: list[VisionTokens], prompt: str,
               max_tokens: int = 256) -> list[str]:
        """Phase 2: Generate text from visual tokens + prompt.
        Uses KV prefix cache for the prompt portion."""
        ...

    @abstractmethod
    def decode_stream(self, vision_tokens: VisionTokens, prompt: str,
                      max_tokens: int = 256) -> Iterator[str]:
        """Phase 2 streaming variant for single-frame interactive use."""
        ...

    @abstractmethod
    def infer(self, images: list[Image], prompt: str,
              max_tokens: int = 256) -> list[str]:
        """Convenience: encode + decode in one call. For simple use cases."""
        ...

    @abstractmethod
    def get_stats(self) -> EngineStats: ...

    @abstractmethod
    def unload_model(self) -> None: ...

    @abstractmethod
    def warmup(self, n_iterations: int = 3) -> None: ...
```

**Why two-phase matters:**
- Vision encoding of frame N+1 can overlap with LLM decoding of frame N
- Vision results can be cached independently of decode
- Semantic carrier mode only needs `encode_vision`, skips `decode` most of the time
- Benchmarks can measure each phase separately

### 6. Model Provider Abstraction

Models are wrapped in a provider that handles format-specific logic:

```python
class ModelProvider(ABC):
    @abstractmethod
    def get_model_id(self) -> str: ...

    @abstractmethod
    def preprocess_image(self, image: Image) -> Any: ...

    @abstractmethod
    def format_prompt(self, instruction: str, system: str = "") -> str: ...

    @abstractmethod
    def parse_output(self, raw: str) -> AnalysisResult: ...

    @abstractmethod
    def get_metadata(self) -> ModelMetadata: ...
```

`ModelMetadata`: name, param_count, supported_quantizations, default_resolution,
max_tokens, vision_token_count.

### 7. Instruction System

Behavior depends on **what the model sees** + **what the user wants**:

```python
@dataclass
class Instruction:
    system: str                          # system prompt (cached in KV prefix)
    prompt: str                          # per-frame prompt
    output_schema: dict | None = None    # expected JSON structure
    mode: Literal["realtime", "thorough"] = "realtime"
    decode_strategy: Literal["per_frame", "accumulate"] = "per_frame"
    max_tokens: int = 256
    temperature: float = 0.0            # deterministic for video

    # Accumulate mode settings
    carrier_window_size: int = 64       # how many frames of context
    decode_interval_sec: float = 2.0    # decode every N seconds
    decode_on_change: bool = True       # also decode when scene changes
```

Mode affects engine behavior:
- `realtime` + `per_frame`: minimize TTFT, short output, frame skipping ON
- `realtime` + `accumulate`: max FPS, temporal context, periodic decode
- `thorough` + `per_frame`: full generation, no skip, high token budget

The same engine handles:
- **Video stream**: "Alert if someone falls" → realtime, per_frame or accumulate
- **Document parsing**: "Extract all tables" → thorough, per_frame, no skip

---

## Module Specifications

### `src/core/engine.py` — InferenceEngine ABC + EngineStats

Abstract base class with two-phase interface (see section 5 above).

`EngineStats` dataclass:
- `last_encode_ms` — vision encoding latency
- `last_decode_ms` — LLM decoding latency
- `last_ttft_ms` — time to first token
- `avg_fps` — rolling average analyzed frames per second
- `peak_memory_mb` — peak GPU memory usage
- `cache_hits` — vision/KV cache hit count
- `cache_misses` — cache miss count
- `frames_processed` — total frames through the engine

### `src/core/model_provider.py` — ModelProvider ABC + AnalysisResult

Wraps model-specific logic:
- Image preprocessing (resize, normalize, tiling strategy)
- Prompt formatting (chat template application)
- Output parsing (raw text → structured result)
- Model metadata (name, size, supported quantizations, vision token count)

`AnalysisResult` dataclass:
- `text: str` — raw model output
- `structured: dict | None` — parsed JSON if output_schema provided
- `frame_id: int`
- `timestamp_ms: float`
- `encode_ms: float`
- `decode_ms: float`

### `src/core/frame_pipeline.py` — FrameGrabber + FrameDiffer + BatchScheduler

**FrameGrabber** (runs in dedicated thread):
- Opens video source (file, RTSP, webcam via OpenCV)
- Captures frames into a bounded ring buffer
- Stamps each frame: `(frame_id, timestamp_ms, source_fps)`
- Drops oldest frames when buffer full (real-time priority)

**FrameDiffer** (CPU pre-filter):
- Computes perceptual hash or `cv2.absdiff` mean between consecutive frames
- Configurable threshold: `diff_threshold` (0.0 = analyze everything, 1.0 = skip everything)
- Reports skip ratio in stats for adaptive tuning
- Cost: ~0.05-0.1ms per frame — negligible

**BatchScheduler**:
- Pulls frames that passed the differ from the buffer
- Groups into batches for vision encoding
- Implements backpressure: when engine is busy, keep only latest frame(s)
- Strategies: `latest_n`, `uniform_sample`, `every_nth`

### `src/core/cache.py` — Three-Layer Cache

```python
class FrameHashCache:
    """Layer 1: Perceptual hash → skip duplicate/static frames."""
    def is_duplicate(self, frame: np.ndarray) -> bool: ...

class VisionEmbeddingCache:
    """Layer 2: Content hash → cached vision tokens. LRU eviction."""
    def get(self, frame: np.ndarray) -> VisionTokens | None: ...
    def put(self, frame: np.ndarray, tokens: VisionTokens) -> None: ...

class KVPrefixCache:
    """Layer 3: Prompt hash → cached KV state. Managed by engine backend."""
    # This is typically handled inside the engine (mlx-vlm has built-in support)
    # but we expose the interface for stats and manual invalidation.
    def get_or_compute(self, prompt: str, compute_fn: Callable) -> KVState: ...
    def invalidate(self) -> None: ...

class CacheManager:
    """Composes all three layers. Reports unified hit/miss stats."""
    frame_cache: FrameHashCache
    vision_cache: VisionEmbeddingCache
    kv_cache: KVPrefixCache
```

### `src/core/result_bus.py` — ResultBus (Pub/Sub + Timeline)

Solves the timeline ordering problem:
- Results arrive **out of capture order** when batching
- Each result carries `(frame_id, capture_timestamp_ms, analysis_timestamp_ms)`
- Subscribers receive results **sorted by capture timestamp**
- Supports multiple subscribers: logger, alerter, UI, metrics collector
- Ring buffer internally — bounded memory

```python
bus = ResultBus(buffer_size=1000)
bus.subscribe("alerts", filter_fn=lambda r: r.structured.get("alert"), callback=on_alert)
bus.subscribe("all", filter_fn=lambda r: True, callback=on_any_result)
bus.publish(result)
```

### `src/core/instructions.py` — Instruction System

See section 7 above. Dataclass with mode, decode_strategy, and accumulate settings.

### `src/backends/mlx_engine.py` — MLX Backend

Primary backend for Apple Silicon:
- Uses `mlx-vlm` for model loading and inference
- Loads quantized FastVLM models (4/6/8-bit)
- Implements two-phase interface:
  - `encode_vision`: extracts vision encoder from the loaded model, runs batch forward
  - `decode`: runs LLM generation with KV prefix caching (mlx-vlm built-in)
- Uses `mlx-vlm`'s content-based prefix caching for vision embeddings
- Uses `mlx-vlm`'s KV cache quantization for memory efficiency
- Measures per-phase timing with `mx.synchronize()` for accurate GPU timing

### `src/backends/mps_engine.py` — MPS/PyTorch Backend

Secondary backend for comparison and training:
- Uses PyTorch with `device="mps"`
- Loads original FastVLM PyTorch checkpoints
- Same two-phase interface, different internals
- Useful for: benchmarking, fine-tuning, models without MLX export
- Manual KV prefix cache implementation (PyTorch doesn't provide this automatically)

### `src/models/fastvlm.py` — FastVLM Provider

Implements `ModelProvider` for FastVLM:
- Model IDs: `InsightKeeper/FastVLM-{0.5B,1.5B,7B}-MLX-{4,6,8}bit`
- Preprocessing: resize to model's expected resolution (336px default)
- Prompt format: LLaVA-style chat template via `mlx-vlm` `apply_chat_template`
- Output parsing: raw text or JSON extraction
- Metadata: 36 vision tokens at 336px, supported quantizations per size

### `src/analyzers/video_analyzer.py` — VideoAnalyzer

High-level coordinator for video stream analysis:
- Composes: `FrameGrabber` + `FrameDiffer` + `CacheManager` + `InferenceEngine` + `ResultBus`
- Accepts `Instruction` to define behavior
- Main loop:
  ```
  grab → differ (skip static) → cache check (skip cached) →
  batch encode → decode (per-frame or accumulate) → publish
  ```
- Supports both decode strategies via Instruction config
- Exposes `start()`, `stop()`, `get_live_stats()`
- Stats include: effective FPS, skip ratio, cache hit ratio, encode/decode latency

### `src/analyzers/document_analyzer.py` — DocumentAnalyzer

Same engine, different usage:
- Single image or PDF pages as input
- `mode="thorough"`, `decode_strategy="per_frame"`, no frame skipping
- Higher token budget, structured output
- Reuses exact same `InferenceEngine` and `ModelProvider`
- No FrameGrabber/Differ needed — direct image input

### `src/benchmarks/performance.py` — Benchmark Harness

Measures and compares backends with **per-phase granularity**:
- Warmup phase (discard first N iterations)
- Metrics per phase:
  - Vision encode: batch latency, per-frame latency, tokens produced
  - LLM decode: TTFT, tokens/sec, total decode time
  - End-to-end: FPS, peak memory
  - Cache: hit rate, speedup factor
- Tests across: batch sizes (1, 2, 4, 8), quantizations (4/6/8-bit), resolutions (336/512/768)
- Outputs: JSON report + summary table + comparison charts data

---

## Performance Strategy — Maximizing Analyzed FPS

### Priority order (revised with measured impact):

| Priority | Optimization | Expected Impact | Effort |
|----------|-------------|----------------|--------|
| 1 | **Smallest viable model** — FastVLM-0.5B-4bit | Baseline | Config |
| 2 | **KV prefix cache** — reuse system prompt KV state | **5-6x TTFT reduction** | Built into mlx-vlm |
| 3 | **Frame differencing** — skip static frames pre-ML | **2-10x effective FPS** (scene dependent) | ~50 LOC |
| 4 | **Vision embedding cache** — skip re-encode for similar frames | **7-8x encode speedup** on hit | ~100 LOC |
| 5 | **Minimize output tokens** — `max_tokens=64`, constrained output | **2-4x decode speedup** | Config |
| 6 | **Semantic carrier mode** — accumulate, decode on demand | **5-10x fewer decode calls** | ~200 LOC |
| 7 | **Batch vision encoding** — encode N frames in one pass | **~1.5-2x encode throughput** | ~50 LOC |
| 8 | **Resolution tuning** — 336px vs 512px sweet spot | **Variable** | Config |
| 9 | **Warmup model** — 3-5 passes before measurement | Stable baselines | ~10 LOC |
| 10 | **Prefill chunking** — 512-token chunks for memory | Memory stability | Config in mlx-vlm |

### Realistic FPS estimates (FastVLM-0.5B-4bit, Apple Silicon M-series):

| Configuration | Expected FPS | Notes |
|--------------|-------------|-------|
| Naive per-frame, no cache | 3-8 | Baseline |
| + KV prefix cache | 8-15 | Free win via mlx-vlm |
| + Frame differencing | 15-30+ | Scene dependent (static = huge win) |
| + Vision embedding cache | 15-25 | On changing scenes |
| + Short output (64 tokens) | 12-20 | Less decode time |
| + Semantic carrier accumulate | 20-40+ | Decode only every 2s |
| Theoretical max (all combined) | 30-60+ | Depends on scene + hardware |

### What NOT to do:
- No multiple model instances (memory fragmentation)
- No unbounded queues (memory explosion on slow models)
- No concurrent access without continuous batching framework
- No full-resolution processing when 336px suffices
- No long output generation in realtime mode

---

## File Structure

```
PythonProject10/
├── INSTRUCTIONS.md              ← this file
├── pyproject.toml
├── src/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── engine.py            ← InferenceEngine ABC + EngineStats
│   │   ├── model_provider.py    ← ModelProvider ABC + AnalysisResult + ModelMetadata
│   │   ├── frame_pipeline.py    ← FrameGrabber + FrameDiffer + BatchScheduler
│   │   ├── cache.py             ← FrameHashCache + VisionEmbeddingCache + KVPrefixCache
│   │   ├── result_bus.py        ← ResultBus pub/sub + timeline ordering
│   │   └── instructions.py      ← Instruction dataclass
│   ├── backends/
│   │   ├── __init__.py
│   │   ├── mlx_engine.py        ← MLX/mlx-vlm two-phase implementation
│   │   └── mps_engine.py        ← PyTorch/MPS two-phase implementation
│   ├── models/
│   │   ├── __init__.py
│   │   └── fastvlm.py           ← FastVLM model provider
│   ├── analyzers/
│   │   ├── __init__.py
│   │   ├── video_analyzer.py    ← Real-time video analysis orchestrator
│   │   └── document_analyzer.py ← Document/image parsing
│   └── benchmarks/
│       ├── __init__.py
│       └── performance.py       ← Per-phase benchmark harness
└── tests/
    └── ...
```

---

## Configuration

All runtime config via a single dataclass (no YAML/JSON files for now):

```python
@dataclass
class FlexVisionConfig:
    # Backend
    backend: Literal["mlx", "mps", "cuda"] = "mlx"
    model_id: str = "InsightKeeper/FastVLM-0.5B-MLX-4bit"
    quantization: str = "4bit"

    # Pipeline
    batch_size: int = 1                # vision encoding batch size
    frame_buffer_size: int = 32
    skip_strategy: Literal["latest_n", "uniform", "every_nth"] = "latest_n"

    # Frame Differencing
    diff_enabled: bool = True
    diff_threshold: float = 0.02       # 0.0=analyze all, 1.0=skip all

    # Caching
    vision_cache_enabled: bool = True
    vision_cache_max_mb: int = 512     # LRU eviction limit
    kv_prefix_cache_enabled: bool = True

    # Performance
    warmup_iterations: int = 3
    target_fps: float | None = None    # None = max possible
    max_tokens: int = 256

    # Source
    video_source: str | int = 0        # 0 = webcam, or file path / RTSP URL
```

---

## Implementation Order

1. **`core/engine.py`** + **`core/model_provider.py`** + **`core/instructions.py`** — abstractions first
2. **`backends/mlx_engine.py`** + **`models/fastvlm.py`** — working MLX two-phase inference
3. **`benchmarks/performance.py`** — measure baseline: encode vs decode, per-phase timing
4. **`core/cache.py`** — three-layer cache, measure impact
5. **`core/frame_pipeline.py`** — frame capture + differ + batching
6. **`core/result_bus.py`** — pub/sub timeline
7. **`analyzers/video_analyzer.py`** — wire it all together, both decode strategies
8. **`backends/mps_engine.py`** — MPS for comparison benchmarks
9. **`analyzers/document_analyzer.py`** — reuse engine for documents
10. **Benchmark report** — MLX vs MPS, per-phase breakdown, cache impact, decode strategies

---

## Dependencies

```
mlx >= 0.31
mlx-vlm >= 0.4
opencv-python-headless >= 4.13
Pillow >= 12
numpy >= 2.4
```

Future (when CUDA/training needed):
```
torch
torchvision
```

---

## Key References

- [FastVLM: Efficient Vision Encoding (CVPR 2025)](https://github.com/apple/ml-fastvlm)
- [omlx: Native LLM/MLLM Inference at Scale on Apple Silicon (2026)](https://arxiv.org/html/2601.19139v2) — continuous batching, KV/vision cache benchmarks
- [VideoScan: Frame-level Semantic Carriers (2025)](https://arxiv.org/html/2503.09387v2) — semantic carrier accumulation
- [LiteVLM: Low-Latency VLM Pipeline (2025)](https://arxiv.org/html/2506.07416v1) — patch selection, speculative decoding
- [mlx-vlm Optimization Techniques](https://deepwiki.com/Blaizzy/mlx-vlm/2.5-optimization-techniques) — KV quantization, prefill chunking