# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Process-local coordination for in-process Laya play and GPU startup transitions."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

_LOCK = threading.Lock()
_ACTIVE_LAYA_MATCHES = 0
_TRANSITIONS: set[str] = set()


@contextmanager
def laya_match_lease() -> Iterator[None]:
    """Keep a Laya Arena match from overlapping a GPU model or training startup."""
    global _ACTIVE_LAYA_MATCHES
    with _LOCK:
        if _TRANSITIONS:
            owner = ", ".join(sorted(_TRANSITIONS))
            raise ValueError(
                f"GPU is switching to {owner}; wait for it to finish before playing a Laya model"
            )
        _ACTIVE_LAYA_MATCHES += 1
    try:
        yield
    finally:
        with _LOCK:
            _ACTIVE_LAYA_MATCHES = max(0, _ACTIVE_LAYA_MATCHES - 1)


def reserve_gpu_transition(owner: str) -> None:
    """Prevent a GPU consumer from starting while an in-process Laya match is running."""
    with _LOCK:
        if _ACTIVE_LAYA_MATCHES:
            raise ValueError(
                "A Laya Arena match is using the GPU; wait for it to finish before starting GPU work"
            )
        if _TRANSITIONS:
            current = ", ".join(sorted(_TRANSITIONS))
            raise ValueError(f"GPU is already switching for {current}")
        _TRANSITIONS.add(owner)


def release_gpu_transition(owner: str) -> None:
    with _LOCK:
        _TRANSITIONS.discard(owner)


def laya_match_active() -> bool:
    with _LOCK:
        return _ACTIVE_LAYA_MATCHES > 0
