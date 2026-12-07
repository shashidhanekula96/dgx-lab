# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Local model-server lifecycle: download weights, swap the served model, stop, status.

One loopback vLLM container serves one model at a time. Python owns the lifecycle:
``scripts/phase1 serve|download-model`` and the ``dgxlab`` CLI call into this module, so the
compose env, the swap order and the records have one source of truth.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dgx_lab.audit import audit
from dgx_lab.catalog import (
    DOWNLOAD_RECORD,
    CatalogLockedError,
    _model_is_locked,
    catalog_serve,
    download_record,
    model_by_id,
)
from dgx_lab.gpu_coordination import release_gpu_transition, reserve_gpu_transition
from dgx_lab.jobs import Job, active_job, list_jobs, submit
from dgx_lab.model_cards import REPO_RE, REVISION_RE
from dgx_lab.paths import assert_under, data_root, ensure_data_layout
from dgx_lab.pipeline import _served_ids, jev_head_ready, model_readiness, pipeline_progress
from dgx_lab.runtime import assert_loopback_only, parse_image_pin, smoke_chat
from dgx_lab.tracking import read_json, read_lock_record, write_json

# Same project as `docker compose -f deployments/<file>` (the directory name), so a swap
# also removes containers started by older qwen3-8b-vllm / jev-vllm runs.
COMPOSE_PROJECT = "deployments"
SERVE_RESOURCE = "serve"
PIPELINE_RESOURCE = "pipeline"
DEFAULT_SERVE_TIMEOUT_S = 900.0
POLL_INTERVAL_S = 5.0
_COMPOSE_TIMEOUT_S = 1800

_LOCK = threading.RLock()
_SWAPPING: dict[str, str | None] = {"model_id": None}
_STATE: dict[str, Any] = {
    "model_id": None,
    "pid": None,
    "started_at": None,
    "job_id": None,
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


RUNTIME_CANDIDATES = {
    "linux/arm64": "configs/runtime-candidates/qwen3-8b-spark.yaml",  # DGX Spark / GB10, the reference box
    "linux/amd64": "configs/runtime-candidates/vllm-x86_64.yaml",
}


def runtime_candidate_path() -> Path:
    """The digest-pinned vLLM runtime candidate for this machine's platform."""
    from dgx_lab.host import host_platform

    return _repo_root() / RUNTIME_CANDIDATES.get(host_platform(), RUNTIME_CANDIDATES["linux/arm64"])


def _default_vllm_image() -> str:
    try:
        import yaml

        candidate = runtime_candidate_path()
        raw = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
        return str((raw.get("runtime") or {}).get("image") or "")
    except (OSError, ValueError):
        return ""


def _configured_image() -> str:
    return os.environ.get("VLLM_IMAGE") or _default_vllm_image()


def _api_token() -> str:
    token = os.environ.get("DGX_LAB_API_TOKEN", "")
    if not token:
        token_path = data_root() / ".api_token"
        if token_path.is_file():
            token = token_path.read_text(encoding="utf-8").strip()
    return token


def _model_port() -> str:
    port = os.environ.get("DGX_LAB_MODEL_PORT") or "8000"
    if not port.isdigit() or not 1024 <= int(port) <= 65535:
        raise ValueError(f"DGX_LAB_MODEL_PORT must be a port number, got {port!r}")
    return port


def _base_url() -> str:
    return f"http://127.0.0.1:{_model_port()}"


def serve_timeout_s() -> float:
    try:
        return float(os.environ.get("DGX_LAB_SERVE_TIMEOUT_S") or DEFAULT_SERVE_TIMEOUT_S)
    except ValueError:
        return DEFAULT_SERVE_TIMEOUT_S


def serving_path(root: Path | None = None) -> Path:
    return ensure_data_layout(root or data_root()) / "serving.json"


def read_serving(root: Path | None = None) -> dict[str, Any]:
    path = serving_path(root)
    if not path.is_file():
        return {"model_id": None}
    try:
        data = read_json(path)
    except (OSError, ValueError):
        return {"model_id": None}
    return data if isinstance(data, dict) else {"model_id": None}


def _now() -> str:
    return datetime.now(UTC).isoformat()


# ----- guards ---------------------------------------------------------------------------


def serving_busy() -> str | None:
    """Reason a score should wait, while a serve swap or stop is in flight. None when free."""
    with _LOCK:
        swapping = _SWAPPING.get("model_id")
    if swapping:
        return f"the model server is switching to {swapping}"
    from dgx_lab.training.store import training_busy

    training = training_busy()
    if training:
        return training
    job = active_job(SERVE_RESOURCE)
    if not job:
        return None
    target = (job.get("params") or {}).get("model_id")
    if job.get("kind") == "serve-stop":
        return f"the model server is stopping (job {job['id']})"
    return f"the model server is switching to {target} (job {job['id']})"


def _refuse_while_training() -> None:
    from dgx_lab.training.store import training_busy

    busy = training_busy()
    if busy:
        raise ValueError(f"{busy}; wait for it or stop it before changing the model server")


_SERVER_OWNERS = {
    "sweep": "sweep",
    "compound-experiment": "vision experiment",
    "vision-smoke": "vision smoke test",
    "eval-suite": "eval suite",
    "rejudge": "judge pass",
}


def _refuse_while_sweeping() -> None:
    """A sweep or vision job owns the model server between its steps; manual serve and stop wait for it."""
    job = active_job(PIPELINE_RESOURCE)
    if job and job.get("kind") in _SERVER_OWNERS:
        raise ValueError(
            f"a {_SERVER_OWNERS[job['kind']]} is running (job {job['id']}); stop it or wait before changing the model server"
        )
    with _LOCK:
        swapping = _SWAPPING.get("model_id")
    if swapping:
        raise ValueError(f"the model server is switching to {swapping}; wait for it to finish")


def _refuse_while_scoring() -> None:
    progress = pipeline_progress()
    if progress.get("active"):
        who = progress.get("model_id") or "a model"
        raise ValueError(f"a score is running on {who}; stop it or wait before changing the model server")


# ----- compose ---------------------------------------------------------------------------


def _compose_env(spec: dict[str, Any] | None = None) -> dict[str, str]:
    """Process env for docker compose. Validated values only; no shell is involved."""
    env = os.environ.copy()
    lab = data_root()
    env["DGX_LAB_ROOT"] = str(lab)
    env["SERVE_PORT"] = _model_port()
    env["DGX_LAB_MODEL_HOST"] = "127.0.0.1"
    env["VLLM_IMAGE"] = _configured_image()
    env["DGX_LAB_API_TOKEN"] = _api_token()
    from dgx_lab.host import host_platform

    env.setdefault("VLLM_PLATFORM", host_platform())
    if spec is not None:
        if not env["VLLM_IMAGE"]:
            raise ValueError("VLLM_IMAGE is missing and no digest-pinned image is configured")
        parse_image_pin(env["VLLM_IMAGE"])
        if not env["DGX_LAB_API_TOKEN"]:
            raise ValueError(
                "DGX_LAB_API_TOKEN is missing; start the app with ./startup.sh to load its local token"
            )
        assert_under(Path(spec["env"]["MODEL_DIR"]), lab / "models")
        env.update(spec["env"])
    else:
        # `down` only needs the file to parse.
        env["VLLM_IMAGE"] = env["VLLM_IMAGE"] or "unused"
        env["DGX_LAB_API_TOKEN"] = env["DGX_LAB_API_TOKEN"] or "unused"
    return env


def _compose(args: list[str], compose: str, env: dict[str, str], job: Job | None) -> None:
    path = assert_under(_repo_root() / compose, _repo_root() / "deployments")
    cmd = ["docker", "compose", "-p", COMPOSE_PROJECT, "-f", str(path), *args]
    if job is not None:
        job.log("$ " + " ".join(cmd))
    proc = subprocess.run(
        cmd,
        cwd=_repo_root(),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
        timeout=_COMPOSE_TIMEOUT_S,
    )
    output = ((proc.stdout or "") + (proc.stderr or "")).strip()
    if job is not None and output:
        for line in output.splitlines()[-40:]:
            job.log(line)
    if proc.returncode != 0:
        raise RuntimeError(f"docker compose {args[0]} failed ({proc.returncode}): {output[-400:]}")


def _compose_down(job: Job | None) -> None:
    # One project, one service: `down` removes whichever compose file started the container.
    _compose(["down", "--remove-orphans"], "deployments/vllm.compose.yaml", _compose_env(), job)


def _compose_up(spec: dict[str, Any], job: Job | None) -> None:
    _compose(["up", "-d"], str(spec["compose"]), _compose_env(spec), job)


def _is_served(served_name: str) -> bool:
    try:
        return served_name in _served_ids(_base_url(), _api_token())
    except ValueError:
        return False


def _wait_until_served(
    served_name: str,
    *,
    timeout_s: float,
    job: Job | None,
    poll_s: float | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> float:
    start = time.monotonic()
    while True:
        if _is_served(served_name):
            return time.monotonic() - start
        elapsed = time.monotonic() - start
        if elapsed >= timeout_s:
            raise TimeoutError(
                f"{served_name} was not served after {int(timeout_s)}s; check `docker logs dgx-lab-vllm`"
            )
        if job is not None:
            job.raise_if_cancelled()
            job.progress(2, 4, f"waiting for {served_name} · {int(elapsed)}s")
        sleep(POLL_INTERVAL_S if poll_s is None else poll_s)


# ----- swap / stop -----------------------------------------------------------------------


def _vision_smoke_passed(model_id: str, model_revision: str | None) -> bool:
    from dgx_lab.vision import smoke_passed

    return smoke_passed(model_id, model_revision, data_root())


def _serve_spec(model_id: str, *, allow_unverified_vision: bool = False) -> dict[str, Any]:
    card = model_by_id(model_id, lab_root=data_root())
    if card.get("modality") == "vision" and not allow_unverified_vision:
        if not _vision_smoke_passed(model_id, card.get("revision")):
            raise ValueError(
                f"{model_id} requires a successful multimodal smoke test on the current ARM64 vLLM image"
            )
    try:
        spec = catalog_serve(model_id, lab_root=data_root())
    except KeyError as exc:
        raise KeyError(f"unknown model: {model_id}") from exc
    if spec["engine"] == "jev" and not jev_head_ready(str(spec["local_dir"])):
        raise ValueError(f"{model_id} decision head is missing; fit the JEV decision head before serving")
    return spec


def swap_model(
    model_id: str,
    job: Job | None = None,
    *,
    timeout_s: float | None = None,
    wait: bool = True,
    sleep: Callable[[float], None] = time.sleep,
    _gpu_transition_reserved: bool = False,
    _allow_unverified_vision: bool = False,
) -> dict[str, Any]:
    """Stop the current container, start ``model_id``, wait until it is served, smoke it."""
    spec = _serve_spec(model_id, allow_unverified_vision=_allow_unverified_vision)
    _refuse_while_scoring()
    if not _gpu_transition_reserved:
        reserve_gpu_transition("model serving")
    with _LOCK:
        if _SWAPPING.get("model_id"):
            if not _gpu_transition_reserved:
                release_gpu_transition("model serving")
            raise ValueError(f"the model server is already switching to {_SWAPPING['model_id']}")
        _SWAPPING["model_id"] = model_id
    try:
        from dgx_lab.pipeline import clear_laya_cache

        clear_laya_cache()
        return _swap(model_id, spec, job, timeout_s=timeout_s, wait=wait, sleep=sleep)
    finally:
        with _LOCK:
            _SWAPPING["model_id"] = None
        if not _gpu_transition_reserved:
            release_gpu_transition("model serving")


def _swap(
    model_id: str,
    spec: dict[str, Any],
    job: Job | None,
    *,
    timeout_s: float | None,
    wait: bool,
    sleep: Callable[[float], None],
) -> dict[str, Any]:
    lab = data_root()
    record = read_serving(lab)
    if wait and record.get("model_id") == model_id and _is_served(spec["served_name"]):
        if job is not None:
            job.progress(4, 4, f"{model_id} is already serving")
        return {**record, "already_serving": True}

    def step(done: int, message: str) -> None:
        if job is not None:
            job.raise_if_cancelled()
            job.progress(done, 4, message)

    step(0, "stopping the current model server")
    _compose_down(job)
    write_json(
        serving_path(lab), {"model_id": None, "stopped_at": _now(), "previous": record.get("model_id")}
    )
    with _LOCK:
        _STATE.update(model_id=model_id, started_at=time.time(), job_id=job.id if job else None)
    step(1, f"starting {model_id}")
    started_at = _now()
    began = time.monotonic()
    _compose_up(spec, job)
    image = _compose_env(spec)["VLLM_IMAGE"]
    result: dict[str, Any] = {
        "model_id": model_id,
        "served_name": spec["served_name"],
        "engine": spec["engine"],
        "compose": spec["compose"],
        "serve": spec["serve"],
        "image": image,
        "image_digest": parse_image_pin(image)[1],
        "model_revision": (download_record(Path(spec["local_dir"])) or {}).get("revision"),
        "started_at": started_at,
        "ready_at": None,
        "load_s": None,
        "smoke_ok": None,
        "job_id": job.id if job else None,
    }
    if not wait:
        write_json(serving_path(lab), result)
        return result
    step(2, f"waiting for {spec['served_name']}")
    _wait_until_served(
        spec["served_name"],
        timeout_s=serve_timeout_s() if timeout_s is None else timeout_s,
        job=job,
        sleep=sleep,
    )
    result["load_s"] = round(time.monotonic() - began, 1)
    result["ready_at"] = _now()
    step(3, "smoke chat")
    chat_name = spec["env"].get("SERVED_CHAT_NAME") or spec["served_name"]
    assert_loopback_only("127.0.0.1")
    smoke = smoke_chat(base_url=_base_url(), token=_api_token(), model=chat_name, bind_host="127.0.0.1")
    write_json(lab / "records" / "smoke.latest.json", smoke)
    result["smoke_ok"] = bool(smoke.get("ok"))
    write_json(serving_path(lab), result)
    if not smoke.get("ok"):
        raise RuntimeError(f"smoke chat failed with HTTP {smoke.get('status_code')}")
    step(4, f"{model_id} ready in {result['load_s']}s")
    return result


def stop_serving(job: Job | None = None) -> dict[str, Any]:
    _refuse_while_scoring()
    reserve_gpu_transition("model server stop")
    lab = data_root()
    try:
        record = read_serving(lab)
        if job is not None:
            job.progress(0, 1, "stopping the model server")
        _compose_down(job)
        from dgx_lab.pipeline import clear_laya_cache

        clear_laya_cache()
        payload = {"model_id": None, "stopped_at": _now(), "previous": record.get("model_id")}
        write_json(serving_path(lab), payload)
        with _LOCK:
            _STATE.update(model_id=None, started_at=None, job_id=job.id if job else None)
        if job is not None:
            job.progress(1, 1, "stopped")
        return payload
    finally:
        release_gpu_transition("model server stop")


def start_model_server(model_id: str, *, timeout_s: float | None = None) -> dict[str, Any]:
    """Submit a ``serve`` job that swaps the loopback server to ``model_id``. Returns the job."""
    _serve_spec(model_id)
    _refuse_while_scoring()
    _refuse_while_training()
    _refuse_while_sweeping()
    running = active_job(SERVE_RESOURCE)
    if (
        running
        and running.get("kind") == "serve"
        and (running.get("params") or {}).get("model_id") == model_id
    ):
        return running
    job = submit(
        "serve",
        SERVE_RESOURCE,
        lambda job: swap_model(model_id, job, timeout_s=timeout_s),
        params={"model_id": model_id, "timeout_s": serve_timeout_s() if timeout_s is None else timeout_s},
    )
    audit("serve", model_id=model_id, job_id=job["id"])
    return job


def stop_model_server() -> dict[str, Any]:
    """Submit a ``serve-stop`` job: ``docker compose down`` for the lab project."""
    _refuse_while_scoring()
    _refuse_while_sweeping()
    current = read_serving().get("model_id")
    job = submit("serve-stop", SERVE_RESOURCE, stop_serving, params={"model_id": current})
    audit("serve.stop", model_id=current, job_id=job["id"])
    return job


# ----- download --------------------------------------------------------------------------


def _job_progress_class(job: Job) -> type:
    """tqdm subclass for snapshot_download that reports the file count to the job, silently."""
    from tqdm import tqdm

    class JobProgress(tqdm):  # type: ignore[misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs.pop("name", None)
            kwargs["file"] = io.StringIO()
            kwargs["disable"] = False
            super().__init__(*args, **kwargs)

        def update(self, n: float | None = 1) -> bool | None:
            shown = super().update(n)
            if self.unit != "B" and self.total:
                job.progress(int(self.n), int(self.total), f"{int(self.n)}/{int(self.total)} files")
            return shown

    return JobProgress


def download_model(model_id: str, job: Job | None = None) -> dict[str, Any]:
    """Fetch the card's repo into ``<lab>/models/<local_dir>`` at a pinned commit sha."""
    lab = ensure_data_layout(data_root())
    card = model_by_id(model_id, lab_root=lab)
    if card.get("engine") == "openai":
        raise ValueError(f"{model_id} is an OpenAI-compatible endpoint: there is nothing to download")
    if card.get("engine") == "ollama":
        return _ollama_download(model_id, card, job, lab)
    repo = str(card.get("repo") or "")
    if not REPO_RE.match(repo):
        raise ValueError(f"{model_id} has no Hugging Face repo (org/name)")
    if _model_is_locked(card, read_lock_record(root=lab)):
        raise CatalogLockedError(f"{model_id} is held by runtime.lock.json")
    local = assert_under(Path(str(card["local_dir"])), lab / "models")
    if read_serving(lab).get("model_id") == model_id:
        raise ValueError(f"{model_id} is being served; stop the model server before downloading its weights")
    pinned = card.get("revision") if REVISION_RE.match(str(card.get("revision") or "")) else None
    from huggingface_hub import HfApi, snapshot_download

    token = os.environ.get("HF_TOKEN") or None
    if job is not None:
        job.progress(0, 0, f"resolving {repo}@{pinned or 'main'}")
    info = HfApi().model_info(repo, revision=pinned, token=token)
    revision = str(info.sha or "")
    if not REVISION_RE.match(revision):
        raise ValueError(f"could not resolve a commit sha for {repo}")
    if job is not None:
        job.log(f"{repo} resolved to {revision}")
        job.raise_if_cancelled()
    local.mkdir(parents=True, exist_ok=True)
    started = _now()
    kwargs: dict[str, Any] = {"repo_id": repo, "revision": revision, "local_dir": str(local), "token": token}
    if job is not None:
        kwargs["tqdm_class"] = _job_progress_class(job)
    snapshot_download(**kwargs)
    files = sorted(
        p.relative_to(local).as_posix()
        for p in local.rglob("*")
        if p.is_file() and p.name != DOWNLOAD_RECORD and ".cache" not in p.relative_to(local).parts
    )
    total = sum((local / name).stat().st_size for name in files)
    record = {
        "repo": repo,
        "revision": revision,
        "files": files,
        "bytes": total,
        "started_at": started,
        "finished_at": _now(),
    }
    (local / DOWNLOAD_RECORD).write_text(json.dumps(record, indent=2), encoding="utf-8")
    audit("model.download", lab_root=lab, model_id=model_id, repo=repo, revision=revision, bytes=total)
    if job is not None:
        job.progress(len(files), len(files), f"{len(files)} files at {revision[:12]}")
    return {
        "model_id": model_id,
        "local_dir": str(local),
        **{k: v for k, v in record.items() if k != "files"},
        "files": len(files),
    }


def _ollama_download(model_id: str, card: dict[str, Any], job: Job | None, lab: Path) -> dict[str, Any]:
    from dgx_lab.endpoints import ollama_pull

    name = str((card.get("endpoint") or {}).get("model") or card.get("served_name") or model_id)
    if job is not None:
        job.progress(0, 0, f"ollama pull {name}")
    result = ollama_pull(
        name,
        on_progress=(lambda done, total, msg: job.progress(done, total, msg)) if job is not None else None,
        cancelled=job.raise_if_cancelled if job is not None else None,
    )
    audit("model.download", lab_root=lab, model_id=model_id, ollama_model=name)
    return {"model_id": model_id, **result}


def start_download(model_id: str) -> dict[str, Any]:
    """Submit a ``model-download`` job on resource ``model:<id>``."""
    model_by_id(model_id)
    return submit(
        "model-download",
        f"model:{model_id}",
        lambda job: download_model(model_id, job),
        params={"model_id": model_id},
    )


# ----- status and provenance -------------------------------------------------------------


def _last_serve_job() -> dict[str, Any] | None:
    jobs = list_jobs(kind="serve", limit=1) + list_jobs(kind="serve-stop", limit=1)
    return max(jobs, key=lambda item: str(item.get("created_at") or ""), default=None)


def _status_locked() -> dict[str, Any]:
    active = active_job(SERVE_RESOURCE)
    job = active or _last_serve_job()
    record = read_serving()
    job_model = ((job or {}).get("params") or {}).get("model_id")
    if active and active.get("kind") == "serve-stop":
        model_id, status = job_model, "stopping"
    elif active:
        message = str((active.get("progress") or {}).get("message") or "")
        model_id, status = job_model, "waiting" if message.startswith("waiting") else "starting"
    elif (
        job
        and job.get("kind") == "serve"
        and job.get("status") in {"failed", "interrupted"}
        and (record.get("model_id") in {None, job_model})
    ):
        model_id, status = job_model, "failed"
    elif record.get("model_id"):
        model_id, status = record["model_id"], "waiting"
    else:
        model_id, status = None, "idle"
    idle = {
        "model_id": None,
        "status": "idle",
        "serving": False,
        "blocker": None,
        "log": "",
        "job": job,
        "serving_record": record,
        "load_s": None,
    }
    if not model_id:
        return {**idle, "status": status}
    readiness = model_readiness(token=_api_token())
    row = next((item for item in readiness["models"] if item["model_id"] == model_id), None)
    serving = bool(row and row["serving"])
    if serving and status == "waiting":
        status = "ready"
    elif status == "waiting" and not active:
        # A recorded model with no job in flight and no answering server: the container is gone
        # (reboot, crash, manual docker stop). Nothing is serving.
        return idle
    log = ""
    if status == "failed" and job:
        log = "\n".join(filter(None, [str(job.get("error") or ""), *list(job.get("log") or [])[-20:]]))
    current = record if record.get("model_id") == model_id else {}
    return {
        "model_id": model_id,
        "pid": None,
        "started_at": current.get("started_at") or _STATE.get("started_at"),
        "status": status,
        "serving": serving,
        "blocker": None if serving else (row or {}).get("blocker"),
        "model_readiness": row,
        "return_code": None,
        "log": log,
        "job": job,
        "serving_record": record,
        "load_s": current.get("load_s"),
    }


def model_server_status() -> dict[str, Any]:
    with _LOCK:
        return _status_locked()


def _git_commit() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_repo_root(),
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = proc.stdout.strip()
    return sha if proc.returncode == 0 and REVISION_RE.match(sha) else None


def lab_provenance(model_id: str) -> dict[str, Any]:
    """``{model_revision, vllm_image, git_commit}`` for run meta. Missing values are None."""
    try:
        card = model_by_id(model_id)
    except KeyError:
        card = {}
    revision = card.get("revision")
    image: str | None = None
    if card.get("engine") in {"vllm", "jev"}:
        record = read_serving()
        image = record.get("image") if record.get("model_id") == model_id else None
        image = image or _configured_image() or None
    return {"model_revision": revision, "vllm_image": image, "git_commit": _git_commit()}
