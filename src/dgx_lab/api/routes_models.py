"""Model catalog, model cards, weight downloads and the local model server."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from dgx_lab.api.common import GenerationBody, _mutate_error
from dgx_lab.catalog import CatalogLockedError, delete_model, list_models, model_by_id
from dgx_lab.endpoints import ENDPOINT_ENGINES
from dgx_lab.endpoints import probe as probe_endpoint
from dgx_lab.jobs import JobBusy
from dgx_lab.model_cards import create_model_card, update_model_card, update_model_settings
from dgx_lab.model_server import (
    model_server_status,
    start_download,
    start_model_server,
    stop_model_server,
)

router = APIRouter()
_ERRORS = (CatalogLockedError, JobBusy, FileNotFoundError, KeyError, ValueError)


class ModelServerBody(BaseModel):
    model_id: str


class ServeSettingsBody(BaseModel):
    max_model_len: int | None = None
    gpu_memory_utilization: float | None = None
    extra_args: list[str] | None = None


class EndpointBody(BaseModel):
    base_url: str | None = None
    model: str | None = None
    api_key_env: str | None = None
    allow_remote: bool | None = None
    insecure_http: bool | None = None
    server: str | None = None


class ModelCardBody(BaseModel):
    id: str | None = None
    name: str
    repo: str | None = None
    family: str | None = None
    modality: str | None = None
    role: str = "serve"
    local_dir: str | None = None
    dtype: str | None = None
    params_b: float | None = None
    alignment: str | None = None
    engine: str = "vllm"
    reasoning: bool = False
    served_name: str | None = None
    license: str | None = None
    tasks: list[str] = Field(default_factory=list)
    revision: str | None = None
    notes: str | None = None
    serve: ServeSettingsBody | None = None
    endpoint: EndpointBody | None = None

    def card(self) -> dict[str, Any]:
        data = self.model_dump(exclude_none=True)
        if self.serve is not None:
            data["serve"] = self.serve.model_dump(exclude_none=True)
        if self.endpoint is not None:
            data["endpoint"] = self.endpoint.model_dump(exclude_none=True)
        return data


class ModelSettingsBody(BaseModel):
    system_prompt: str | None = None
    prompt_id: str | None = None
    generation: GenerationBody | None = None

    def settings(self) -> dict[str, Any]:
        data = self.model_dump(exclude_none=True)
        if self.generation is not None:
            data["generation"] = self.generation.model_dump(exclude_none=True)
        return data


def _card_error(exc: Exception) -> HTTPException:
    if isinstance(exc, FileExistsError):
        return HTTPException(status_code=409, detail=str(exc))
    return _mutate_error(exc)


@router.get("/models")
def models() -> dict[str, Any]:
    return {"models": list_models()}


@router.post("/models")
def model_create(body: ModelCardBody) -> dict[str, Any]:
    try:
        return create_model_card(body.card())
    except (FileExistsError, *_ERRORS) as exc:
        raise _card_error(exc) from exc


@router.put("/models/{model_id}")
def model_update(model_id: str, body: ModelCardBody) -> dict[str, Any]:
    try:
        return update_model_card(model_id, body.card())
    except (FileExistsError, *_ERRORS) as exc:
        raise _card_error(exc) from exc


@router.put("/models/{model_id}/settings")
def model_settings(model_id: str, body: ModelSettingsBody) -> dict[str, Any]:
    try:
        return update_model_settings(model_id, body.settings())
    except _ERRORS as exc:
        raise _mutate_error(exc) from exc


@router.delete("/models/{model_id}")
def model_delete(
    model_id: str,
    preview: bool = False,
    remove_catalog: bool = False,
    remove_weights: bool = True,
) -> dict[str, Any]:
    try:
        return delete_model(
            model_id,
            preview=preview,
            remove_catalog=remove_catalog,
            remove_weights=remove_weights,
        )
    except _ERRORS as exc:
        raise _mutate_error(exc) from exc


@router.post("/models/{model_id}/download")
def model_download(model_id: str) -> dict[str, Any]:
    try:
        return start_download(model_id)
    except _ERRORS as exc:
        raise _mutate_error(exc) from exc


@router.post("/models/{model_id}/probe")
def model_probe(model_id: str) -> dict[str, Any]:
    """Test connection for an Ollama / OpenAI-compatible model: list models, send one tiny chat."""
    try:
        card = model_by_id(model_id)
        if card.get("engine") not in ENDPOINT_ENGINES:
            raise ValueError(f"{model_id} is a {card.get('engine')} model: serve it to test it")
        return probe_endpoint(card)
    except _ERRORS as exc:
        raise _mutate_error(exc) from exc


@router.post("/models/{model_id}/serve")
def model_serve(model_id: str) -> dict[str, Any]:
    try:
        return start_model_server(model_id)
    except _ERRORS as exc:
        raise _mutate_error(exc) from exc


@router.post("/serve/stop")
def serve_stop() -> dict[str, Any]:
    try:
        return stop_model_server()
    except _ERRORS as exc:
        raise _mutate_error(exc) from exc


@router.get("/serve")
def serve_status() -> dict[str, Any]:
    return model_server_status()


# Compatible aliases for PipelinePage.


@router.get("/model-server")
def model_server_status_endpoint() -> dict[str, Any]:
    return model_server_status()


@router.post("/model-server/start")
def model_server_start_endpoint(body: ModelServerBody) -> dict[str, Any]:
    try:
        job = start_model_server(body.model_id)
    except _ERRORS as exc:
        raise _mutate_error(exc) from exc
    return {"model_id": body.model_id, "pid": None, "status": "starting", "job_id": job["id"], "job": job}
