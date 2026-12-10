"""HTTP routes. Thin layer: validation and response shaping only."""
from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse

from app.config import FRONTEND_DIR
from app.models.schemas import AssistantRequest, HealthResponse, IngestResponse, ResolveIncidentRequest
from app.services.incident_service import (
    ALLOWED_UPLOAD_EXTENSIONS,
    AnalysisFailure,
    IncidentService,
    InvalidAssistantContextError,
    InvalidInputError,
    PayloadTooLargeError,
    UnsupportedFileError,
    decode_upload,
    parse_incident_records,
    validate_incident_text,
)
from app.services.llm_service import LLMError

root_router = APIRouter()
api_router = APIRouter(prefix="/api")


def _service(request: Request) -> IncidentService:
    return request.app.state.incident_service


def error_response(message: str, status_code: int, **extra: Any) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"success": False, "error": message, **extra})


def _input_error(exc: InvalidInputError) -> JSONResponse:
    status = 415 if isinstance(exc, UnsupportedFileError) else 413 if isinstance(exc, PayloadTooLargeError) else 400
    return error_response(str(exc), status)


async def _read_payload(request: Request, max_bytes: int,
                        allowed: frozenset[str] = frozenset(ALLOWED_UPLOAD_EXTENSIONS)) -> tuple[str, Any]:
    """Return (kind, data) from either a multipart upload or a JSON body.
    kind is 'file' (data = decoded text) or 'json' (data = parsed JSON)."""
    content_type = request.headers.get("content-type", "")
    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        upload = form.get("file")
        if upload is not None and hasattr(upload, "read"):
            content = await upload.read(max_bytes + 1)
            return "file", decode_upload(upload.filename or "", content, max_bytes, allowed)
        return "form", form
    try:
        return "json", await request.json()
    except ValueError as exc:
        raise InvalidInputError(f"Request body is not valid JSON: {exc}") from exc


# -- root -------------------------------------------------------------------------------------

@root_router.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


@root_router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Reports component state. Never depends on a live Groq call."""
    service = _service(request)
    chroma_up = service.retriever.ping()
    indexed = 0
    if chroma_up:
        try:
            indexed = service.retriever.count()
        except Exception:
            chroma_up = False
    embedder = service.embedder
    embed_state = "loaded" if embedder.is_loaded else ("error" if embedder.last_error else "not_loaded")
    services = {
        "api": "up",
        "chromadb": "up" if chroma_up else "down",
        "embedding_model": embed_state,
        "llm": "configured" if service.llm.is_configured else "not_configured",
    }
    return HealthResponse(status="healthy" if chroma_up and embed_state != "error" else "degraded",
                          services=services, indexed_incidents=indexed)


# -- api --------------------------------------------------------------------------------------

@api_router.post("/analyze")
async def analyze(request: Request) -> JSONResponse:
    """Accepts JSON ``{"text": "..."}`` or multipart with ``file`` (.txt/.log/.json) and/or ``text``."""
    service = _service(request)
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type in {"text/html", "application/xhtml+xml"}:
        return error_response("HTML content is not supported. Submit incident text or logs instead.", 415)
    try:
        kind, data = await _read_payload(request, service.settings.max_upload_bytes)
        if kind == "file":
            text = data
        elif kind == "form":
            text = str(data.get("text") or "")
        else:
            if not isinstance(data, dict):
                raise InvalidInputError('Expected a JSON object like {"text": "..."}.')
            text = data.get("text")
            if text is not None and not isinstance(text, str):
                raise InvalidInputError("'text' must be a string.")
        validate_incident_text(text or "")
        outcome = await run_in_threadpool(service.analyze_text, text or "")
    except InvalidInputError as exc:
        return _input_error(exc)
    except AnalysisFailure as exc:
        return error_response(
            str(exc), exc.status_code, error_code=exc.code,
            similar_incidents=[item.model_dump() for item in exc.similar],
            extracted_signals=exc.signals.model_dump(exclude={"cleaned_text", "retrieval_query"}) if exc.signals else None)
    return JSONResponse({
        "success": True,
        "analysis": outcome.analysis.model_dump(),
        "similar_incidents": [item.model_dump() for item in outcome.similar],
        "extracted_signals": outcome.signals.model_dump(exclude={"cleaned_text", "retrieval_query"}),
        "assistant_context_token": service.create_assistant_context_token(outcome),
    })


@api_router.post("/assistant")
async def assistant(body: AssistantRequest, request: Request) -> JSONResponse:
    """Answer questions about the signed snapshot from a completed incident analysis."""
    service = _service(request)
    try:
        answer = await run_in_threadpool(
            service.answer_question,
            body.context_token,
            body.question,
            [message.model_dump() for message in body.history],
        )
    except InvalidAssistantContextError as exc:
        return error_response(str(exc), 401)
    except LLMError as exc:
        return error_response(str(exc), exc.status_code, error_code=exc.code)
    return JSONResponse({"success": True, "answer": answer})


@api_router.post("/incidents/resolve")
async def resolve_incident(body: ResolveIncidentRequest, request: Request) -> JSONResponse:
    """Persist the analyzed incident only after an explicit resolved confirmation."""
    try:
        incident_id = await run_in_threadpool(
            _service(request).resolve_incident,
            body.context_token,
            body.confirmed_resolved,
            body.resolution_note,
        )
    except InvalidAssistantContextError as exc:
        return error_response(str(exc), 401)
    except InvalidInputError as exc:
        return _input_error(exc)
    except Exception as exc:
        return error_response(f"Could not save resolved incident: {type(exc).__name__}", 503)
    return JSONResponse({"success": True, "incident_id": incident_id, "resolution_confirmed": True})


@api_router.post("/ingest", response_model=IngestResponse)
async def ingest(request: Request) -> JSONResponse:
    """Add historical incidents to the knowledge base (JSON body or .json upload)."""
    service = _service(request)
    try:
        kind, data = await _read_payload(request, service.settings.max_upload_bytes, frozenset({".json"}))
        if kind == "form":
            raise InvalidInputError("Attach a .json file in the 'file' field.")
        if kind == "file":
            data = json.loads(data)  # decode_upload already validated .json syntax
        incidents, errors = parse_incident_records(data)
        if not incidents:
            return error_response("No valid incidents found. " + "; ".join(errors[:5]), 400)
        count = await run_in_threadpool(service.ingest, incidents)
    except InvalidInputError as exc:
        return _input_error(exc)
    except Exception as exc:
        return error_response(f"Ingestion failed: {type(exc).__name__}: {exc}", 503)
    return JSONResponse(IngestResponse(
        success=True, ingested=count, incident_ids=[i.incident_id for i in incidents], errors=errors,
    ).model_dump())


@api_router.get("/incidents/{incident_id}")
def get_incident(incident_id: str, request: Request) -> JSONResponse:
    try:
        incident = _service(request).get_incident(incident_id)
    except Exception as exc:
        return error_response(f"Knowledge base unavailable: {type(exc).__name__}", 503)
    if incident is None:
        return error_response(f"Incident '{incident_id}' not found.", 404)
    return JSONResponse({"success": True, "incident": incident.model_dump()})
