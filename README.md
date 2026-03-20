# FlexVision — Real-Time Video Analysis Engine

FlexVision is a high-performance streaming video analysis system built on Apple's FastVLM model. It runs on Apple Silicon using MLX (primary) and PyTorch MPS backends, with a two-phase inference pipeline (vision encoding + LLM decoding), three-layer caching, and frame differencing to skip duplicates.

## Quick Start

```bash
uv sync
python -m src.demo.live_stream
```

## Live Demo

### Webcam (default)

```bash
python -m src.demo.live_stream
```

### Video file

```bash
python -m src.demo.live_stream --source path/to/video.mp4
```

### Custom instruction

```bash
python -m src.demo.live_stream --instruction "Describe any objects and people you see"
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--source` | `0` | Camera index or path to video file |
| `--max-tokens` | `24` | Max output tokens per frame — shorter = faster decode |
| `--instruction` | `"Describe what you see in one short sentence."` | What the model should analyze |
| `--system` | | Optional system prompt, e.g. `"You are a security camera monitor"` |
| `--model` | `apple/FastVLM-0.5B` | Model ID |
| `--diff-threshold` | `10` | Frame diff threshold 0-64 (lower = skip more duplicates) |

### What you'll see on screen

- Live video feed with semi-transparent overlay
- **Top panel**: model name, analysis FPS (color-coded: green >1.5, yellow >0.8, orange <0.8), encode/decode/total timing, frame counters with skip %, current instruction
- **Bottom panel**: latest model description in cyan
- **Top-right**: large FPS badge
- Press **q** or **ESC** to quit

### Terminal output

Every analyzed frame is logged with timing, skip count, and description. Periodic stats summaries print every 5 seconds, and a full session summary prints on exit.

```
[frame    1] enc=  722ms  dec=  570ms  total= 1293ms  skip=0  | A person sitting at a desk with a laptop
[frame    2] enc=  718ms  dec=  565ms  total= 1285ms  skip=14 | The same scene, person is now typing
[stats] analysis=0.78 FPS [###.................]  display=30 FPS  analyzed=2  skipped=14 (87%)  ...
```

## Benchmarks

```bash
python -m src.benchmarks.performance --backend mlx
python -m src.benchmarks.performance --backend both
python -m src.benchmarks.performance --backend mlx --output ./results
```

### MLX vs MPS (FastVLM-0.5B)

| Phase | MLX | MPS | Winner |
|-------|-----|-----|--------|
| Vision encode | 722ms | 569ms | MPS 1.27x |
| Decode 32 tok | 905ms | 1312ms | MLX 1.45x |
| E2E 32 tok | 1535ms | 1989ms | MLX 1.30x |