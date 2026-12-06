# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Turn exceptions into short messages that are safe to return from the API."""

from __future__ import annotations

_MAX_LEN = 300


def public_message(exc: BaseException, fallback: str) -> str:
    """The exception's own one-line message, or ``fallback``.

    The lab raises ``ValueError``/``FileNotFoundError`` with plain sentences meant for the user.
    Anything else (multi-line text, tracebacks, very long or non-string payloads) is replaced so
    no stack trace or internal detail reaches an API response.
    """
    first = exc.args[0] if exc.args else None
    if not isinstance(first, str):
        return fallback
    text = first.strip()
    if not text or "\n" in text or "Traceback" in text or len(text) > _MAX_LEN:
        return fallback
    return "".join(ch for ch in text if ch.isprintable())
