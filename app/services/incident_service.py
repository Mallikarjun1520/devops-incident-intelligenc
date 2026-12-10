"""Orchestrates the pipeline: parse -> retrieve -> reason -> ground the result.

Extension points (not implemented): webhook adapters (n8n, Alertmanager, PagerDuty) can call
``IncidentService.analyze_text`` directly; audit logging, incident history and approval workflows
would wrap the ``analyze_text`` call.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
from pathlib import Path
import secrets
import time
from typing import Any, Optional
from html.parser import HTMLParser

from pydantic import ValidationError

from app.config import Settings
from app.models.schemas import AnalysisResult, Incident, ParsedIncident, SimilarIncident
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMError, LLMService
from app.services.parser import parse_incident
from app.services.retrieval_service import RetrievalService
from app.utils.logger import get_logger

logger = get_logger(__name__)

ALLOWED_UPLOAD_EXTENSIONS = {".txt", ".log", ".json"}

ADVISORY_WARNING = ("Human review required. This analysis is AI-generated and advisory only; "
                    "nothing has been executed. Review every suggested command before running it.")


class InvalidInputError(ValueError):
    """Client sent unusable input (empty incident, malformed JSON, ...)."""


class InvalidAssistantContextError(ValueError):
    """Assistant context is invalid, expired or was issued by another server process."""


class _HTMLDetector(HTMLParser):
    _HTML_TAGS = {
        "a", "article", "body", "br", "button", "div", "footer", "form", "h1", "h2", "h3",
        "h4", "h5", "h6", "head", "header", "html", "iframe", "img", "input", "li", "link",
        "main", "meta", "nav", "ol", "p", "script", "section", "span", "style", "svg", "table",
        "tbody", "td", "th", "title", "tr", "ul",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.is_html = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        if tag.lower() in self._HTML_TAGS:
            self.is_html = True

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in self._HTML_TAGS:
            self.is_html = True

    def handle_comment(self, data: str) -> None:
        self.is_html = True

    def handle_decl(self, decl: str) -> None:
        if decl.strip().lower().startswith("doctype html"):
            self.is_html = True


class UnsupportedFileError(InvalidInputError):
    """Uploaded file has an unsupported extension."""


class PayloadTooLargeError(InvalidInputError):
    """Incident text or upload exceeds the configured limit."""


class AnalysisFailure(Exception):
    """Analysis could not complete; carries whatever evidence was gathered."""

    def __init__(self, message: str, code: str, status_code: int,
                 similar: list[SimilarIncident], signals: Optional[ParsedIncident]) -> None:
        super().__init__(message)
        self.code, self.status_code = code, status_code
        self.similar, self.signals = similar, signals


class AnalysisOutcome:
    def __init__(self, analysis: AnalysisResult, similar: list[SimilarIncident], signals: ParsedIncident):
        self.analysis, self.similar, self.signals = analysis, similar, signals


def validate_incident_text(text: str) -> None:
    if not text.strip():
        raise InvalidInputError("Incident text is empty. Paste logs or an incident description.")
    if "\x00" in text:
        raise InvalidInputError("Incident text contains invalid null characters.")
    detector = _HTMLDetector()
    detector.feed(text)
    if detector.is_html:
        raise InvalidInputError("HTML content is not supported. Submit incident text or logs instead.")


# -- input helpers -----------------------------------------------------------------------------

def decode_upload(filename: str, content: bytes, max_bytes: int,
                  allowed: frozenset[str] = frozenset(ALLOWED_UPLOAD_EXTENSIONS)) -> str:
    """Validate an uploaded file and return its text. For .json the syntax is verified."""
    suffix = Path(filename or "").suffix.lower()
    if suffix not in allowed:
        raise UnsupportedFileError(
            f"Unsupported file type '{suffix or filename}'. Allowed: {', '.join(sorted(allowed))}.")
    if len(content) > max_bytes:
        raise PayloadTooLargeError(f"File is too large (limit {max_bytes // 1000} KB).")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InvalidInputError("File is not valid UTF-8 text.") from exc
    if suffix == ".json":
        try:
            json.loads(text)
        except ValueError as exc:
            raise InvalidInputError(f"Malformed JSON in uploaded file: {exc}") from exc
    return text


def parse_incident_records(payload: Any) -> tuple[list[Incident], list[str]]:
    """Validate historical-incident records (one object, a list, or {"incidents": [...]}).
    Returns (valid incidents deduplicated by ID, human-readable errors)."""
    if isinstance(payload, dict) and isinstance(payload.get("incidents"), list):
        payload = payload["incidents"]
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list):
        raise InvalidInputError("Expected an incident object, a list of incidents, or {'incidents': [...]}.")

    valid: dict[str, Incident] = {}
    errors: list[str] = []
    for position, record in enumerate(payload):
        try:
            incident = Incident(**record) if isinstance(record, dict) else None
            if incident is None:
                raise TypeError("record is not an object")
        except (ValidationError, TypeError) as exc:
            label = record.get("incident_id", f"#{position}") if isinstance(record, dict) else f"#{position}"
            errors.append(f"{label}: invalid record ({type(exc).__name__})")
            continue
        if incident.incident_id in valid:
            errors.append(f"{incident.incident_id}: duplicate ID, kept the last occurrence")
        valid[incident.incident_id] = incident
    return list(valid.values()), errors


def load_incidents_from_directory(directory: Path) -> tuple[list[Incident], list[str]]:
    """Load every *.json file in ``directory`` as historical incidents."""
    records: list[Any] = []
    errors: list[str] = []
    for file in sorted(directory.glob("*.json")):
        try:
            payload = json.loads(file.read_text(encoding="utf-8-sig"))
        except ValueError as exc:
            errors.append(f"{file.name}: malformed JSON ({exc})")
            continue
        records.extend(payload["incidents"] if isinstance(payload, dict) and "incidents" in payload
                       else payload if isinstance(payload, list) else [payload])
    incidents, record_errors = parse_incident_records(records)
    return incidents, errors + record_errors


# -- service -----------------------------------------------------------------------------------

class IncidentService:
    def __init__(self, settings: Settings, embedder: EmbeddingService,
                 retriever: RetrievalService, llm: LLMService) -> None:
        self.settings, self.embedder, self.retriever, self.llm = settings, embedder, retriever, llm
        self._assistant_signing_key = secrets.token_bytes(32)

    def warm_up(self) -> None:
        """Best-effort startup: load the embedding model and open ChromaDB. Never raises."""
        try:
            self.embedder.load()
        except Exception:
            logger.warning("Embedding model not loaded at startup; retrieval will be unavailable.")
        self.retriever.ping()

    def analyze_text(self, text: str) -> AnalysisOutcome:
        text = (text or "").strip()
        validate_incident_text(text)
        if len(text) > self.settings.max_incident_chars:
            raise PayloadTooLargeError(
                f"Incident is too large ({len(text):,} characters; limit {self.settings.max_incident_chars:,}).")

        parsed = parse_incident(text, self.settings.llm_input_chars)
        similar, retrieval_note = self._retrieve(parsed)

        try:
            analysis = self.llm.analyze(parsed, similar)
        except LLMError as exc:
            raise AnalysisFailure(str(exc), exc.code, exc.status_code, similar, parsed) from exc
        except Exception as exc:  # last-resort guard: the API must not crash on LLM trouble
            logger.exception("Unexpected analysis failure")
            raise AnalysisFailure(f"Unexpected analysis error: {type(exc).__name__}",
                                  "analysis_error", 500, similar, parsed) from exc

        analysis = self._ground(analysis, similar, retrieval_note)
        return AnalysisOutcome(analysis, similar, parsed)

    def create_assistant_context_token(self, outcome: AnalysisOutcome) -> str:
        payload = {
            "expires_at": int(time.time()) + 3600,
            "incident": outcome.signals.cleaned_text,
            "analysis": outcome.analysis.model_dump(),
            "signals": outcome.signals.model_dump(exclude={"cleaned_text", "retrieval_query"}),
            "similar_incidents": [item.model_dump() for item in outcome.similar],
        }
        encoded = base64.urlsafe_b64encode(
            json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).decode("ascii").rstrip("=")
        signature = hmac.new(self._assistant_signing_key, encoded.encode("ascii"), hashlib.sha256).digest()
        signature_text = base64.urlsafe_b64encode(signature).decode("ascii").rstrip("=")
        return f"{encoded}.{signature_text}"

    def answer_question(self, context_token: str, question: str,
                        history: list[dict[str, str]]) -> str:
        payload = self._decode_assistant_context(context_token)
        context = {
            "incident": payload["incident"],
            "analysis": payload["analysis"],
            "similar_incidents": payload["similar_incidents"],
        }
        return self.llm.answer_question(question, context, history)

    def resolve_incident(self, context_token: str, confirmed_resolved: bool,
                         resolution_note: str = "") -> str:
        if not confirmed_resolved:
            raise InvalidInputError("Confirm that the incident is resolved before saving it.")
        payload = self._decode_assistant_context(context_token)
        incident_text = payload["incident"]
        if not isinstance(incident_text, str) or not incident_text.strip():
            raise InvalidAssistantContextError("Incident assistant context is invalid. Analyze the incident again.")
        analysis = payload["analysis"]
        signals = payload["signals"]
        incident_id = "RES-" + hashlib.sha256(incident_text.encode("utf-8")).hexdigest()[:20]
        root_cause = str(analysis.get("root_cause") or "").strip()
        if root_cause:
            root_cause = "AI assessment (not independently verified): " + root_cause
        incident = Incident(
            incident_id=incident_id,
            title=str(analysis.get("incident_summary") or incident_text.splitlines()[0])[:200],
            severity=str(analysis.get("severity") or "Unknown"),
            category=str(signals.get("category") or "Unknown"),
            service=str(signals.get("service") or "Unknown"),
            environment=str(signals.get("environment") or "Unknown"),
            description=incident_text,
            symptoms=analysis.get("observed_symptoms") or signals.get("error_types") or [],
            logs=incident_text.splitlines()[:8],
            affected_components=analysis.get("affected_components") or signals.get("affected_components") or [],
            root_cause=root_cause,
            resolution=[resolution_note] if resolution_note else [],
            keywords=signals.get("keywords") or [],
            resolution_confirmed=True,
        )
        self.retriever.index_incidents([incident])
        return incident_id

    def _decode_assistant_context(self, context_token: str) -> dict[str, Any]:
        try:
            encoded, signature_text = context_token.split(".", 1)
            signature = base64.urlsafe_b64decode(signature_text + "=" * (-len(signature_text) % 4))
            expected = hmac.new(self._assistant_signing_key, encoded.encode("ascii"), hashlib.sha256).digest()
            if not hmac.compare_digest(signature, expected):
                raise InvalidAssistantContextError("Incident assistant context is invalid. Analyze the incident again.")
            payload_text = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
            payload = json.loads(payload_text)
            if payload.get("expires_at", 0) <= int(time.time()):
                raise InvalidAssistantContextError("Incident assistant context expired. Analyze the incident again.")
            if not all(key in payload for key in ("incident", "analysis", "signals", "similar_incidents")):
                raise InvalidAssistantContextError("Incident assistant context is invalid. Analyze the incident again.")
            return payload
        except InvalidAssistantContextError:
            raise
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise InvalidAssistantContextError(
                "Incident assistant context is invalid. Analyze the incident again."
            ) from exc

    def _retrieve(self, parsed: ParsedIncident) -> tuple[list[SimilarIncident], Optional[str]]:
        """Retrieval failures degrade the analysis instead of aborting it."""
        try:
            if self.retriever.count() == 0:
                return [], ("The historical knowledge base is empty. Run "
                            "`python scripts/ingest_incidents.py` to enable evidence retrieval.")
            similar = self.retriever.retrieve_similar_incidents(parsed.retrieval_query)
        except Exception as exc:
            logger.error("Retrieval failed: %s", exc)
            return [], f"Historical retrieval is unavailable ({type(exc).__name__}); analysis uses the current incident only."
        if not similar:
            return [], ("No sufficiently similar historical incidents were found; "
                        "this assessment relies on the current incident alone.")
        return similar, None

    @staticmethod
    def _ground(analysis: AnalysisResult, similar: list[SimilarIncident],
                retrieval_note: Optional[str]) -> AnalysisResult:
        """Server-side guarantees that do not depend on the LLM behaving."""
        retrieved_ids = {item.incident_id for item in similar}
        cited = list(dict.fromkeys(analysis.evidence_incidents))
        kept = [incident_id for incident_id in cited if incident_id in retrieved_ids]
        warnings = [ADVISORY_WARNING]
        if retrieval_note:
            warnings.append(retrieval_note)
        if len(kept) != len(cited):
            dropped = ", ".join(i for i in cited if i not in retrieved_ids)
            warnings.append(f"Removed evidence IDs that were not retrieved for this incident: {dropped}.")
        warnings.extend(w for w in analysis.warnings if w != ADVISORY_WARNING)
        return analysis.model_copy(update={"evidence_incidents": kept, "warnings": warnings})

    def ingest(self, incidents: list[Incident]) -> int:
        return self.retriever.index_incidents(incidents)

    def get_incident(self, incident_id: str) -> Optional[Incident]:
        return self.retriever.get_incident(incident_id)


def build_incident_service(settings: Settings) -> IncidentService:
    embedder = EmbeddingService(settings.embedding_model)
    return IncidentService(settings, embedder, RetrievalService(settings, embedder), LLMService(settings))
