# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Runtime admit / smoke / lock for pinned ARM64 vLLM container digests."""

from __future__ import annotations

import hashlib
import os
import re
import socket
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from dgx_lab.endpoint import EndpointError, assert_loopback_bind, auth_headers, validate_endpoint
from dgx_lab.paths import data_root, load_config
from dgx_lab.ports import MODEL_BASE_URL
from dgx_lab.tracking import read_lock_record, write_json, write_lock_record

DIGEST_RE = re.compile(r"^sha256:[a-f0-9]{64}$")
IMAGE_DIGEST_RE = re.compile(r"^(?P<ref>.+?)@(?P<digest>sha256:[a-f0-9]{64})$")


class AdmitError(ValueError):
    """Raised when a candidate runtime fails admission preflight."""


def parse_image_pin(image: str) -> tuple[str, str]:
    """Return (repo_ref, digest) from ``name@sha256:...``."""
    match = IMAGE_DIGEST_RE.match(image.strip())
    if not match:
        raise AdmitError(
            "VLLM_IMAGE must be digest-pinned as "
            "'registry/image@sha256:<64hex>' (no floating tags for admit)."
        )
    return match.group("ref"), match.group("digest")


def require_vllm_image_env(env: dict[str, str] | None = None) -> str:
    environ = os.environ if env is None else env
    value = environ.get("VLLM_IMAGE", "").strip()
    if not value:
        raise AdmitError(
            "VLLM_IMAGE is required for admit. Example: export VLLM_IMAGE='vllm/vllm-openai@sha256:<64hex>'"
        )
    parse_image_pin(value)
    return value


def buildx_platform_preflight(image: str, platform: str | None = None) -> dict[str, Any]:
    """Inspect image manifest via Buildx; require ``platform`` (default: this host's, e.g. linux/arm64)."""
    from dgx_lab.host import host_platform

    want = platform or host_platform()
    want_arch = want.split("/", 1)[1]
    aliases = {"arm64": {"arm64", "aarch64"}, "amd64": {"amd64", "x86_64"}}.get(want_arch, {want_arch})
    parse_image_pin(image)
    proc = subprocess.run(
        ["docker", "buildx", "imagetools", "inspect", image],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    text = proc.stdout + proc.stderr
    if proc.returncode != 0:
        raise AdmitError(f"buildx imagetools inspect failed for {image}: {text[:400]}")

    platforms = _parse_platforms(text)
    ok = any(p.get("os") == "linux" and p.get("architecture") in aliases for p in platforms)
    # Single-arch manifests may only show Platform once without Manifests list
    if not ok:
        lowered = text.lower()
        if any(f"linux/{a}" in lowered for a in aliases) or (
            "architecture:" in lowered and any(a in lowered for a in aliases)
        ):
            ok = True
    # A single-arch v2 manifest lists no platform. The local image still does.
    if not ok:
        local = _local_image_platform(image)
        if local in {f"linux/{a}" for a in aliases}:
            ok = True
            platforms = [{"os": "linux", "architecture": want_arch}]
    if not ok:
        raise AdmitError(f"No {want} platform found for {image}. Platforms seen: {platforms or 'none'}")
    return {
        "image": image,
        "platform": want,
        "platforms": platforms,
        "arm64": want_arch == "arm64",
        "inspect_excerpt": "\n".join(text.splitlines()[:40]),
    }


def buildx_arm64_preflight(image: str) -> dict[str, Any]:
    """Preflight for linux/arm64 hosts."""
    return buildx_platform_preflight(image, "linux/arm64")


def _local_image_platform(image: str) -> str | None:
    proc = subprocess.run(
        ["docker", "image", "inspect", image, "--format", "{{.Os}}/{{.Architecture}}"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if proc.returncode != 0:
        return None
    text = proc.stdout.strip().lower()
    return text or None


def _parse_platforms(inspect_text: str) -> list[dict[str, str]]:
    platforms: list[dict[str, str]] = []
    current: dict[str, str] = {}
    for line in inspect_text.splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("platform:"):
            # e.g. Platform: linux/arm64
            value = stripped.split(":", 1)[1].strip()
            if "/" in value:
                os_name, arch = value.split("/", 1)
                platforms.append({"os": os_name, "architecture": arch.split("/")[0]})
            continue
        if "Architecture:" in stripped or stripped.lower().startswith("architecture:"):
            arch = stripped.split(":", 1)[1].strip()
            current["architecture"] = arch
        if stripped.lower().startswith("os:") and "os version" not in stripped.lower():
            current["os"] = stripped.split(":", 1)[1].strip()
        if current.get("os") and current.get("architecture"):
            platforms.append(dict(current))
            current = {}
    return platforms


def admit_candidate(
    candidate_config: Path,
    *,
    env: dict[str, str] | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """
    Preflight a digest-pinned vLLM image.

    Does **not** lock. Records an admit attempt under records/admits/.
    Requires ``VLLM_IMAGE='...@sha256:...'`` matching candidate config when set.
    """
    cfg = load_config(candidate_config)
    image = require_vllm_image_env(env)
    _, digest = parse_image_pin(image)

    cfg_image = (cfg.get("runtime") or {}).get("image") or cfg.get("image")
    if cfg_image and cfg_image != image:
        raise AdmitError(
            f"VLLM_IMAGE ({image}) does not match candidate config image ({cfg_image}). "
            "Update the env or the config so they agree before admit."
        )

    requires = cfg.get("requires") or (cfg.get("runtime") or {}).get("requires") or {}
    if isinstance(requires, dict) and requires:
        from dgx_lab.host import detect_profile, profile_matches_requires

        mismatches = profile_matches_requires(detect_profile(), requires)
        if mismatches:
            raise AdmitError("Host does not satisfy candidate requires: " + "; ".join(mismatches))

    preflight = buildx_platform_preflight(image)
    source = (cfg.get("candidate") or {}).get("source") or cfg.get("source")
    inspected_at = (cfg.get("candidate") or {}).get("inspected_at") or cfg.get("inspected_at")

    record = {
        "status": "admitted_preflight",
        "admitted_at": datetime.now(UTC).isoformat(),
        "image": image,
        "digest": digest,
        "candidate_config": str(candidate_config.resolve()),
        "candidate_source": source,
        "candidate_inspected_at": inspected_at,
        "buildx": {
            "arm64": preflight["arm64"],
            "platform": preflight["platform"],
            "platforms": preflight["platforms"],
        },
        "locked": False,
        "notes": "Preflight only — run smoke on this Spark before lock.",
    }
    root = root or data_root()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = root / "records" / "admits" / f"{stamp}-{digest[7:15]}.json"
    write_json(out, record)
    write_json(root / "records" / "admit.latest.json", record)
    return record


def loopback_bound(host: str, port: int) -> bool:
    """Return True if something is listening on 127.0.0.1:port (not verifying 0.0.0.0)."""
    if host not in {"127.0.0.1", "localhost"}:
        return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1.0)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def assert_loopback_only(bind_host: str) -> None:
    if bind_host not in {"127.0.0.1", "localhost"}:
        raise AdmitError(
            f"Refusing smoke: bind host must be loopback, got {bind_host!r}. "
            "Do not expose the lab API on 0.0.0.0."
        )


def smoke_chat(
    *,
    base_url: str = MODEL_BASE_URL,
    token: str | None = None,
    model: str,
    timeout: float = 120.0,
    bind_host: str = "127.0.0.1",
    allow_remote: bool = False,
) -> dict[str, Any]:
    """POST a tiny chat completion; require token + validated endpoint."""
    token = token if token is not None else os.environ.get("DGX_LAB_API_TOKEN", "")
    try:
        if not allow_remote:
            assert_loopback_bind(bind_host, allow_non_loopback=False)
        endpoint = validate_endpoint(base_url, token=token, require_token=True)
        if not allow_remote and not endpoint.is_loopback:
            raise EndpointError(f"Smoke base_url must be loopback unless allow_remote=True, got {base_url}")
    except EndpointError as exc:
        raise AdmitError(str(exc)) from exc

    headers = auth_headers(token)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with exactly: ok"}],
        "max_tokens": 16,
        "temperature": 0,
    }
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(
            endpoint.api_url("chat/completions"),
            headers=headers,
            json=payload,
        )
    body: Any
    try:
        body = resp.json()
    except Exception:
        body = {"raw": resp.text[:500]}
    ok = resp.status_code == 200 and isinstance(body, dict) and "choices" in body
    return {
        "ok": ok,
        "status_code": resp.status_code,
        "body": body,
        "base_url": endpoint.base_url,
        "model": model,
        "is_loopback": endpoint.is_loopback,
    }


def sha256_file(path: Path, *, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def model_tree_digest(model_dir: Path) -> str:
    """Stable digest over sorted relative paths + file sha256 (for lock records)."""
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model path not found: {model_dir}")
    lines: list[str] = []
    for path in sorted(model_dir.rglob("*")):
        if path.is_file():
            rel = path.relative_to(model_dir).as_posix()
            lines.append(f"{rel}:{sha256_file(path)}")
    blob = "\n".join(lines).encode()
    return hashlib.sha256(blob).hexdigest()


def _served_model_dir(root: Path) -> Path:
    """Weights folder of the model the lab's vLLM server is serving now."""
    from dgx_lab.catalog import model_by_id
    from dgx_lab.model_server import read_serving

    model_id = read_serving(root).get("model_id")
    if not model_id:
        raise AdmitError("No model is being served; serve one first or pass model_dir")
    return Path(str(model_by_id(str(model_id), lab_root=root)["local_dir"]))


def lock_runtime(
    *,
    root: Path | None = None,
    model_dir: Path | None = None,
    require_smoke_ok: bool = True,
    smoke_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Write admitted digest + model tree SHA into records after successful smoke.

    Reads ``records/admit.latest.json``. Refuses to lock if smoke did not pass.
    """
    root = root or data_root()
    admit = None
    latest = root / "records" / "admit.latest.json"
    if latest.exists():
        import json

        admit = json.loads(latest.read_text(encoding="utf-8"))
    if not admit:
        raise AdmitError("No admit.latest.json — run admit before lock")

    if require_smoke_ok:
        if not smoke_result or not smoke_result.get("ok"):
            raise AdmitError("Refusing lock: smoke has not passed on this box")

    if model_dir is None:
        model_dir = _served_model_dir(root)
    model_sha = model_tree_digest(model_dir) if model_dir.exists() else None
    if model_sha is None:
        raise AdmitError(f"Model directory missing for lock: {model_dir}")

    payload = {
        "locked_at": datetime.now(UTC).isoformat(),
        "image": admit["image"],
        "digest": admit["digest"],
        "model_dir": str(model_dir),
        "model_tree_sha256": model_sha,
        "candidate_source": admit.get("candidate_source"),
        "candidate_inspected_at": admit.get("candidate_inspected_at"),
        "smoke": {
            "ok": True,
            "status_code": (smoke_result or {}).get("status_code"),
            "base_url": (smoke_result or {}).get("base_url"),
        },
        "locked": True,
        "compatibility_claim": (
            "Smoke passed on this host for the locked digest+model. "
            "Production claims for other GPUs or models remain operator-owned."
        ),
    }
    path = write_lock_record(payload, root=root)
    payload["lock_path"] = str(path)
    return payload


def current_lock(root: Path | None = None) -> dict[str, Any] | None:
    return read_lock_record(root=root)
