# blockwise-kmeans

Blocked BLAS-GEMM k-means with **sampled fit**, **exact blocked assignment**, and
**bounded RAM** — built to quantise large tiles / large `N` (millions of rows, `k`
up to ~1024) on CPU without materialising an `N × k` distance matrix.

Pure NumPy; the hot path is a multithreaded `x @ c.T` matmul.

## Why

`‖x − c‖² = ‖x‖² + ‖c‖² − 2·x·cᵀ`, so nearest-centre assignment reduces to a GEMM
plus an argmax. The fit runs on a `k`-scaled subsample (cost independent of tile
area); the assignment is then exact over every row, blocked so the `(block, k)`
score matrix stays cache-resident.

## Install

```bash
pip install git+https://github.com/sk818/blockwise-kmeans
# or, local editable:
uv pip install -e /path/to/blockwise-kmeans
```

## Usage

```python
import numpy as np
from blockwise_kmeans import kmeans_fit, assign_blocked, quantize_tile_large

x = np.random.default_rng(0).standard_normal((1_000_000, 128)).astype(np.float32)
centers = kmeans_fit(x, k=256, seed=42)     # fit on a k-scaled subsample
labels = assign_blocked(x, centers)          # exact, bounded-RAM assignment

# convenience for a spatial (H, W, C) tile -> (centers, (H, W) index map)
tile = x[: 512 * 512].reshape(512, 512, 128)
cb, idx = quantize_tile_large(tile, k=256, seed=42)
```

Euclidean only. Determinism: all randomness flows from `seed`; argmin ties break
to the lowest index.

## Development

```bash
uv venv && uv pip install -e ".[dev]"
uv run pytest
uv run mypy --strict src
uv run ruff check
```

MIT licensed.
