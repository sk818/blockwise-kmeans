"""Blocked BLAS-GEMM k-means: sampled fit, exact blocked assignment, bounded RAM.

Single source of truth for k-means across the Tessera-VQ project (and reusable
standalone). Public API:

- ``kmeans_fit(x, k, ...)`` -- fit ``k`` centres on a k-scaled subsample of ``(N, C)``.
- ``assign_blocked(x, centers)`` -- exact nearest-centre index per row, blocked.
- ``kmeans_plusplus_init(x, k, rng)`` -- k-means++ seeding (GEMV distances).
- ``quantize_tile_large(tile, k, ...)`` -- convenience wrapper for an ``(H, W, C)`` tile.
"""

from __future__ import annotations

from blockwise_kmeans.core import (
    assign_blocked,
    kmeans_fit,
    kmeans_plusplus_init,
    quantize_tile_large,
)

__all__ = [
    "assign_blocked",
    "kmeans_fit",
    "kmeans_plusplus_init",
    "quantize_tile_large",
]
