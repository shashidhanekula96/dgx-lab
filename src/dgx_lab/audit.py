# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Append-only audit log for catalog and serving changes: ``<lab>/audit.jsonl``."""

from __future__ import annotations

import getpass
import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dgx_lab.paths import data_root, ensure_data_layout

_LOCK = threading.Lock()


def audit_path(root: Path | None = None) -> Path:
    return ensure_data_layout(root or data_root()) / "audit.jsonl"


def _os_user() -> str:
    try:
        return getpass.getuser()
    except (KeyError, OSError):
        return str(os.getuid()) if hasattr(os, "getuid") else "unknown"


def audit(action: str, *, lab_root: Path | None = None, **details: Any) -> dict[str, Any]:
    """Append one line: ``{"ts", "action", "user", "details"}``. Returns the entry."""
    entry = {
        "ts": datetime.now(UTC).isoformat(),
        "action": action,
        "user": _os_user(),
        "details": details,
    }
    line = json.dumps(entry, default=str, sort_keys=False) + "\n"
    path = audit_path(lab_root)
    with _LOCK, path.open("a", encoding="utf-8") as fh:
        fh.write(line)
    return entry


def read_audit(root: Path | None = None, *, limit: int = 100) -> list[dict[str, Any]]:
    """Newest entries first."""
    path = audit_path(root)
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in reversed(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
        if len(out) >= limit:
            break
    return out
