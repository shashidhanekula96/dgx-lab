# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Shared loopback ports for the UI, API, and model server."""

from __future__ import annotations

import os

API_PORT = int(os.environ.get("DGX_LAB_API_PORT") or os.environ.get("PORT") or "8080")
UI_PORT = int(os.environ.get("DGX_LAB_UI_PORT") or "5173")
MODEL_PORT = int(os.environ.get("DGX_LAB_MODEL_PORT") or "8000")
MODEL_HOST = os.environ.get("DGX_LAB_MODEL_HOST") or "127.0.0.1"
MODEL_BASE_URL = os.environ.get("DGX_LAB_MODEL_BASE_URL") or f"http://{MODEL_HOST}:{MODEL_PORT}"
