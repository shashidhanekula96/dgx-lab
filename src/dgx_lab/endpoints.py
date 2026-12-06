# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Where a model's chat completions go, and which URLs the lab may call.

Three ways to reach a chat model:

* ``vllm`` / ``jev`` — the lab's own loopback vLLM container. One model at a time, so a
  benchmark swaps between them (``needs_swap``).
* ``ollama`` — an Ollama server (``OLLAMA_HOST``, default ``127.0.0.1:11434``). It loads models
  on demand, so no swap; the lab can pull models into it.
* ``openai`` — any OpenAI-compatible URL: LM Studio, llama.cpp server, a vLLM or TGI server on a
  cloud cluster, OpenAI, OpenRouter. Configured by the card's ``endpoint`` block.

URL policy: loopback URLs are always allowed. A non-loopback URL needs ``allow_remote: true`` on
the card and ``https`` (or ``insecure_http: true`` for a private cluster or SSH tunnel). API keys
are read from the environment variable the card names and never written to disk.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx

from dgx_lab.public_errors import public_message

SWAP_ENGINES = frozenset({"vllm", "jev"})
"""Served by the lab's single loopback vLLM container: one model at a time."""
ENDPOINT_ENGINES = frozenset({"ollama", "openai"})
"""Reached over HTTP without a swap."""
CHAT_ENGINES = frozenset({"vllm", "ollama", "openai"})
"""Chat models: take run settings, prompt templates and the endpoint runner."""
SERVER_KINDS = frozenset({"vllm", "openai", "other"})

DEFAULT_OLLAMA = "http://127.0.0.1:11434"
NO_KEY = "no-key"
"""Bearer placeholder for servers without auth (Ollama, LM Studio); never a secret."""

_LOOPBACK = {"127.0.0.1", "localhost", "::1"}
_APPROVED: set[str] = set()
_PLAIN: set[str] = set()
"""Base URLs whose server is not vLLM: vLLM-only request fields are dropped for them."""


@dataclass(frozen=True)
class Endpoint:
    base_url: str
    token: str
    model: str
    engine: str
    needs_swap: bool
    remote: bool
    vllm_extras: bool
    """Send vLLM-only request fields (``chat_template_kwargs``). Real OpenAI APIs reject them."""


def ollama_base_url() -> str:
    """``OLLAMA_HOST`` as Ollama itself reads it (``host:port`` or a URL), default ``127.0.0.1:11434``."""
    raw = (os.environ.get("OLLAMA_HOST") or "").strip()
    if not raw:
        return DEFAULT_OLLAMA
    if "://" not in raw:
        raw = f"http://{raw}"
    parsed = urlparse(raw)
    host = parsed.hostname or "127.0.0.1"
    if host == "0.0.0.0":  # a bind-all server is reached on loopback
        host = "127.0.0.1"
    return f"{parsed.scheme}://{host}:{parsed.port or 11434}"


def _trusted_hosts() -> set[str]:
    """Hosts treated as this machine, e.g. ``host.docker.internal,ollama`` when the lab runs in Docker."""
    raw = os.environ.get("DGX_LAB_TRUSTED_HOSTS", "")
    return {item.strip().lower() for item in raw.split(",") if item.strip()}


def is_loopback(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in _LOOPBACK or host in _trusted_hosts()


def _norm(url: str) -> str:
    return url.rstrip("/").removesuffix("/v1")


def check_url(url: str, *, allow_remote: bool = False, insecure_http: bool = False) -> str:
    """Return the normalized base URL, or raise when the policy refuses it."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"endpoint base_url must be an http(s) URL, got {url!r}")
    base = _norm(url)
    if is_loopback(base):
        return base
    if not allow_remote:
        raise ValueError(
            f"{parsed.hostname} is not loopback: set endpoint.allow_remote: true on the model card to call it"
        )
    if parsed.scheme != "https" and not insecure_http:
        raise ValueError(
            f"remote endpoint {parsed.hostname} must use https (or set endpoint.insecure_http: true "
            "for a private cluster or SSH tunnel)"
        )
    _APPROVED.add(base)
    return base


def assert_callable(url: str) -> None:
    """Low-level guard for every chat/judge/model-list call: loopback, or approved by a card or the env."""
    base = _norm(url)
    if is_loopback(base) or base in _APPROVED:
        return
    env = os.environ.get("DGX_LAB_MODEL_BASE_URL")
    if env and _norm(env) == base and os.environ.get("DGX_LAB_ALLOW_REMOTE") == "1":
        return
    raise ValueError(
        f"refusing to call {urlparse(base).hostname}: only loopback URLs and model cards with "
        "endpoint.allow_remote: true may be called"
    )


def adapt_payload(base_url: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Drop vLLM-only fields for servers that reject unknown parameters (OpenAI, most gateways)."""
    if _norm(base_url) in _PLAIN:
        payload.pop("chat_template_kwargs", None)
    return payload


def endpoint_block(card: dict[str, Any]) -> dict[str, Any]:
    block = card.get("endpoint")
    return dict(block) if isinstance(block, dict) else {}


def api_key(card: dict[str, Any]) -> str:
    """The bearer token for an endpoint card, from the env var it names. Raises when that var is unset."""
    env_name = str(endpoint_block(card).get("api_key_env") or "").strip()
    if not env_name:
        return NO_KEY
    value = os.environ.get(env_name, "").strip()
    if not value:
        raise ValueError(f"{card.get('id')}: set the {env_name} environment variable (its API key)")
    return value


def endpoint_base(card: dict[str, Any]) -> str:
    """The card's base URL before the policy check."""
    block = endpoint_block(card)
    if str(card.get("engine")) == "ollama":
        return str(block.get("base_url") or ollama_base_url())
    url = str(block.get("base_url") or "").strip()
    if not url:
        raise ValueError(f"{card.get('id')}: endpoint.base_url is required for an openai engine model")
    return url


def resolve(card: dict[str, Any], *, default_base_url: str, default_token: str) -> Endpoint:
    """Where this card's chat completions go. Swap engines use the lab's own server."""
    engine = str(card.get("engine") or "")
    served = str(card.get("served_name") or card.get("id") or "")
    if engine not in ENDPOINT_ENGINES:
        return Endpoint(default_base_url, default_token, served, engine, engine in SWAP_ENGINES, False, True)
    block = endpoint_block(card)
    base = check_url(
        endpoint_base(card),
        allow_remote=bool(block.get("allow_remote")),
        insecure_http=bool(block.get("insecure_http")),
    )
    server = str(block.get("server") or ("other" if engine == "ollama" else "openai"))
    if server == "vllm":
        _PLAIN.discard(base)
    else:
        _PLAIN.add(base)
    return Endpoint(
        base_url=base,
        token=api_key(card),
        model=str(block.get("model") or served),
        engine=engine,
        needs_swap=False,
        remote=not is_loopback(base),
        vllm_extras=server == "vllm",
    )


def resolve_by_name(
    name: str, models: list[dict[str, Any]], *, default_base_url: str, default_token: str
) -> Endpoint:
    """Resolve a model given by id or served name (judges are passed by served name)."""
    for card in models:
        if name in {card.get("id"), card.get("served_name")}:
            return resolve(card, default_base_url=default_base_url, default_token=default_token)
    return Endpoint(default_base_url, default_token, name, "vllm", True, False, True)


# ---- probes -------------------------------------------------------------------------------------

_MODELS_CACHE: dict[tuple[str, str], tuple[float, set[str] | None, str | None]] = {}
_MODELS_TTL_S = 10.0


def list_remote_models(base_url: str, token: str, *, timeout: float = 5.0) -> set[str]:
    """``GET /v1/models`` ids. Raises ``ValueError`` with a readable reason when unreachable."""
    assert_callable(base_url)
    key = (base_url, token)
    now = time.monotonic()
    hit = _MODELS_CACHE.get(key)
    if hit and now - hit[0] < _MODELS_TTL_S:
        if hit[2]:
            raise ValueError(hit[2])
        return set(hit[1] or ())
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        response = httpx.get(f"{_norm(base_url)}/v1/models", headers=headers, timeout=timeout)
        if response.status_code in {401, 403}:
            raise ValueError("the endpoint refused the API key")
        response.raise_for_status()
        names = {str(item.get("id")) for item in response.json().get("data") or [] if isinstance(item, dict)}
    except ValueError as exc:
        _MODELS_CACHE[key] = (now, None, public_message(exc, "the endpoint gave an unexpected answer"))
        raise
    except httpx.HTTPError as exc:
        reason = f"{urlparse(base_url).netloc} is not reachable"
        _MODELS_CACHE[key] = (now, None, reason)
        raise ValueError(reason) from exc
    _MODELS_CACHE[key] = (now, names, None)
    return names


def readiness(card: dict[str, Any]) -> tuple[bool, str | None]:
    """(ready, blocker) for an endpoint card: reachable, key present, model available."""
    try:
        ep = resolve(card, default_base_url="", default_token="")
        names = list_remote_models(ep.base_url, ep.token)
    except ValueError as exc:
        return False, public_message(exc, "the endpoint is not usable")
    if names and ep.model not in names and not _ollama_tag_match(ep.model, names):
        if ep.engine == "ollama":
            return False, f"{ep.model} is not pulled into Ollama yet: download it from Models"
        return False, f"{ep.model} is not offered by {urlparse(ep.base_url).netloc}"
    return True, None


def _ollama_tag_match(model: str, names: set[str]) -> bool:
    """Ollama lists ``qwen3:latest`` for a card that says ``qwen3``."""
    return ":" not in model and f"{model}:latest" in names


_TAGS_CACHE: tuple[float, str, set[str] | None] | None = None


def ollama_models(timeout: float = 1.0) -> set[str] | None:
    """Models pulled into the local Ollama server (``/api/tags``), or None when it is not running."""
    global _TAGS_CACHE
    base = ollama_base_url()
    now = time.monotonic()
    if _TAGS_CACHE and _TAGS_CACHE[1] == base and now - _TAGS_CACHE[0] < _MODELS_TTL_S:
        return _TAGS_CACHE[2]
    try:
        response = httpx.get(f"{base}/api/tags", timeout=timeout)
        response.raise_for_status()
        names: set[str] | None = {
            str(m.get("name")) for m in response.json().get("models") or [] if isinstance(m, dict)
        }
    except (httpx.HTTPError, ValueError):
        names = None
    _TAGS_CACHE = (now, base, names)
    return names


def ollama_has(model: str, names: set[str] | None) -> bool:
    return bool(names) and (model in names or _ollama_tag_match(model, names or set()))


def forget_ollama_tags() -> None:
    global _TAGS_CACHE
    _TAGS_CACHE = None
    _MODELS_CACHE.clear()


def ollama_pull(model: str, *, on_progress: Any = None, cancelled: Any = None) -> dict[str, Any]:
    """Pull ``model`` into the local Ollama server, streaming byte progress to ``on_progress(done, total, msg)``."""
    import json

    base = ollama_base_url()
    assert_callable(base)
    last_status = ""
    try:
        with httpx.stream(
            "POST", f"{base}/api/pull", json={"model": model, "stream": True}, timeout=None
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if cancelled is not None:
                    cancelled()
                if not line.strip():
                    continue
                event = json.loads(line)
                if event.get("error"):
                    raise ValueError(f"ollama pull {model}: {event['error']}")
                last_status = str(event.get("status") or last_status)
                if on_progress is not None:
                    on_progress(int(event.get("completed") or 0), int(event.get("total") or 0), last_status)
    except httpx.HTTPError as exc:
        raise ValueError(f"Ollama is not reachable at {base}: start it with `ollama serve`") from exc
    forget_ollama_tags()
    return {"model": model, "status": last_status or "success", "base_url": base}


def describe(card: dict[str, Any]) -> dict[str, Any]:
    """What the UI shows about an endpoint card. Never includes the key itself."""
    block = endpoint_block(card)
    engine = str(card.get("engine") or "")
    try:
        base = _norm(endpoint_base(card))
    except ValueError:
        base = ""
    env_name = str(block.get("api_key_env") or "")
    return {
        **block,  # the card's own fields, so resolve() reads the same block from a catalog entry
        "base_url": base,
        "model": str(block.get("model") or card.get("served_name") or card.get("id") or ""),
        "api_key_env": env_name,
        "key_set": bool(os.environ.get(env_name)) if env_name else None,
        "remote": bool(base) and not is_loopback(base),
        "allow_remote": bool(block.get("allow_remote")),
        "insecure_http": bool(block.get("insecure_http")),
        "server": str(block.get("server") or ("other" if engine == "ollama" else "openai")),
    }


def probe(card: dict[str, Any]) -> dict[str, Any]:
    """Test connection: list models, then send one tiny chat. Never returns the key."""
    _MODELS_CACHE.clear()
    ep = resolve(card, default_base_url="", default_token="")
    names = sorted(list_remote_models(ep.base_url, ep.token))
    started = time.perf_counter()
    body: dict[str, Any] = {
        "model": ep.model,
        "messages": [{"role": "user", "content": "Reply with the single word: ok"}],
        "max_tokens": 64,  # reasoning models spend a few tokens thinking first
        "temperature": 0,
    }
    failed = {"ok": False, "base_url": ep.base_url, "model": ep.model, "models": names[:50]}
    try:
        response = httpx.post(
            f"{ep.base_url}/v1/chat/completions",
            headers={"Authorization": f"Bearer {ep.token}"},
            json=body,
            timeout=60.0,
        )
    except httpx.TimeoutException:
        return {**failed, "error": "chat request failed: the endpoint did not answer within 60 s"}
    except httpx.HTTPError:
        return {
            **failed,
            "error": f"chat request failed: could not connect to {urlparse(ep.base_url).netloc}",
        }
    if response.status_code >= 400:
        body_text = " ".join(response.text.split())[:300]
        return {**failed, "error": f"chat request failed: HTTP {response.status_code} {body_text}".rstrip()}
    try:
        reply = str(response.json()["choices"][0]["message"].get("content") or "")
    except (KeyError, IndexError, TypeError, AttributeError, ValueError):
        return {**failed, "error": "chat request failed: the reply was not an OpenAI-style chat completion"}
    return {
        "ok": True,
        "base_url": ep.base_url,
        "model": ep.model,
        "remote": ep.remote,
        "models": names[:50],
        "reply": reply.strip()[:80],
        "latency_ms": round((time.perf_counter() - started) * 1000.0, 1),
    }
