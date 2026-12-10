
import json
import re
from types import SimpleNamespace

import groq
import httpx
from fastapi.testclient import TestClient

from app.main import create_app
from app.models.schemas import AnalysisResult
from app.services.llm_service import SYSTEM_PROMPT, extract_json_object
from app.services.parser import parse_incident
from tests.conftest import VALID_ANALYSIS, FakeGroq, build_service

INCIDENT = (
    "orders-api pods in CrashLoopBackOff on prod EKS. Error: required environment variable "
    "PAYMENT_GATEWAY_KEY is not set. Back-off restarting failed container. kubectl get pods shows 503s."
)

_REQUEST = httpx.Request(
    "POST",
    "https://api.groq.com/openai/v1/chat/completions"
)


def _status_error(cls, status):
    return cls(
        "boom",
        response=httpx.Response(status, request=_REQUEST),
        body=None
    )


def _client(tmp_path, curated, reply, api_key="test-key"):
    llm = FakeGroq(reply) if reply is not None else None
    service = build_service(tmp_path, llm, api_key)
    service.ingest(curated)
    return TestClient(create_app(service)), llm


# -- success path ------------------------------------------------------------------------------


def test_analyze_success(client):
    service = client.app.state.incident_service
    before_count = service.retriever.count()
    body = client.post("/api/analyze", json={"text": INCIDENT}).json()
    assert body["success"] is True
    analysis = body["analysis"]
    assert analysis["severity"] == "High" and 0 <= analysis["severity_score"] <= 100
    assert set(AnalysisResult.model_fields) <= set(analysis)
    ids = [s["incident_id"] for s in body["similar_incidents"]]
    assert ids and ids[0] == "CUR-001"
    assert body["extracted_signals"]["error_types"]
    assert "indexed_incident_id" not in body
    assert service.retriever.count() == before_count
    assert body["assistant_context_token"]


def test_hallucinated_evidence_ids_are_removed_and_warned(client):
    analysis = client.post("/api/analyze", json={"text": INCIDENT}).json()["analysis"]
    assert "INC-DOES-NOT-EXIST" not in analysis["evidence_incidents"]
    assert "CUR-001" in analysis["evidence_incidents"]
    assert any("INC-DOES-NOT-EXIST" in w for w in analysis["warnings"])
    assert analysis["warnings"][0].startswith("Human review required")


def test_prompt_contains_rules_and_only_retrieved_context(tmp_path, curated_incidents):
    client, llm = _client(tmp_path, curated_incidents, json.dumps(VALID_ANALYSIS))
    body = client.post("/api/analyze", json={"text": INCIDENT}).json()
    call = llm.calls[0]

    assert call["model"] == "openai/gpt-oss-20b"

    system_prompt = call["messages"][0]["content"]
    user_prompt = call["messages"][1]["content"]

    for rule in (
        "Do not invent facts",
        "Never recommend destructive",
        "cannot and will not execute"
    ):
        assert rule in system_prompt

    assert 'id="CUR-001"' in user_prompt
    assert "PAYMENT_GATEWAY_KEY" in user_prompt

    # The prompt holds exactly the retrieved incidents (<= top_k),
    # not the whole knowledge base.
    in_prompt = re.findall(
        r'<historical_incident id="([^"]+)"',
        user_prompt
    )
    assert in_prompt == [
        s["incident_id"] for s in body["similar_incidents"]
    ]
    assert len(in_prompt) <= 3 < len(curated_incidents)


def test_file_upload_analyze(client):
    response = client.post(
        "/api/analyze",
        files={"file": ("incident.log", INCIDENT.encode(), "text/plain")}
    )
    assert response.status_code == 200 and response.json()["success"] is True


def test_json_file_upload_analyze(client):
    payload = json.dumps({"alert": "OrdersDown", "message": INCIDENT}).encode()
    assert client.post(
        "/api/analyze",
        files={"file": ("alert.json", payload)}
    ).json()["success"] is True


# -- input validation --------------------------------------------------------------------------


def test_empty_incident_rejected(client):
    for payload in ({"text": ""}, {"text": "   \n  "}, {}):
        response = client.post("/api/analyze", json=payload)
        assert response.status_code == 400
        assert response.json()["success"] is False
        assert "empty" in response.json()["error"].lower()


def test_malformed_json_body_rejected(client):
    response = client.post(
        "/api/analyze",
        content="{not json",
        headers={"content-type": "application/json"}
    )
    assert response.status_code == 400
    assert "valid JSON" in response.json()["error"]


def test_wrong_text_type_rejected(client):
    assert client.post("/api/analyze", json={"text": 123}).status_code == 400
    assert client.post("/api/analyze", json=["a"]).status_code == 400


def test_unsupported_file_rejected(client):
    response = client.post(
        "/api/analyze",
        files={"file": ("incident.exe", b"MZ")}
    )
    assert response.status_code == 415
    assert "Unsupported" in response.json()["error"]


def test_malformed_json_file_rejected(client):
    response = client.post(
        "/api/analyze",
        files={"file": ("a.json", b'{"broken": ')}
    )
    assert response.status_code == 400
    assert "Malformed JSON" in response.json()["error"]


def test_oversized_file_rejected(client):
    big = b"x" * (
        client.app.state.incident_service.settings.max_upload_bytes + 10
    )
    assert client.post(
        "/api/analyze",
        files={"file": ("big.log", big)}
    ).status_code == 413


def test_non_utf8_file_rejected(client):
    assert client.post(
        "/api/analyze",
        files={"file": ("a.txt", b"\xff\xfe\x00bad")}
    ).status_code == 400


def test_html_and_invalid_incidents_are_rejected_before_llm(client):
    service = client.app.state.incident_service
    before_calls = len(service.llm._client.calls)
    before_count = service.retriever.count()

    html_body = client.post("/api/analyze", json={
        "text": "<!doctype html><html><body><h1>Server Error</h1></body></html>"
    })
    html_header = client.post(
        "/api/analyze",
        content="<html><body>error</body></html>",
        headers={"content-type": "text/html"},
    )
    null_bytes = client.post("/api/analyze", json={"text": "ERROR\x00database unavailable"})
    html_upload = client.post("/api/analyze", files={"file": ("page.html", b"<html></html>")})

    assert html_body.status_code == 400 and "HTML" in html_body.json()["error"]
    assert html_header.status_code == 415
    assert null_bytes.status_code == 400
    assert html_upload.status_code == 415
    assert len(service.llm._client.calls) == before_calls
    assert service.retriever.count() == before_count


# -- LLM failure handling ----------------------------------------------------------------------


def test_missing_api_key(tmp_path, curated_incidents):
    client, _ = _client(
        tmp_path,
        curated_incidents,
        None,
        api_key=""
    )
    response = client.post("/api/analyze", json={"text": INCIDENT})
    body = response.json()

    assert response.status_code == 503
    assert body["success"] is False
    assert "GROQ_API_KEY" in body["error"]
    assert body["error_code"] == "llm_not_configured"
    assert body["similar_incidents"]  # evidence is still returned
    assert client.app.state.incident_service.retriever.count() == len(curated_incidents)


def test_invalid_api_key(tmp_path, curated_incidents):
    client, _ = _client(
        tmp_path,
        curated_incidents,
        _status_error(groq.AuthenticationError, 401)
    )
    body = client.post("/api/analyze", json={"text": INCIDENT}).json()

    assert body["success"] is False
    assert body["error_code"] == "invalid_api_key"
    assert body["similar_incidents"]


def test_groq_api_failure(tmp_path, curated_incidents):
    errors = [
        (
            groq.APIConnectionError(request=_REQUEST),
            "llm_unavailable"
        ),
        (
            _status_error(groq.InternalServerError, 500),
            "llm_error"
        ),
        (
            _status_error(groq.RateLimitError, 429),
            "rate_limited"
        )
    ]

    for error, code in errors:
        client, _ = _client(tmp_path, curated_incidents, error)
        body = client.post(
            "/api/analyze",
            json={"text": INCIDENT}
        ).json()

        assert body["success"] is False
        assert body["error_code"] == code


def test_malformed_llm_output_does_not_crash_app(tmp_path, curated_incidents):
    client, _ = _client(
        tmp_path,
        curated_incidents,
        "Sorry, I cannot produce JSON today."
    )
    response = client.post("/api/analyze", json={"text": INCIDENT})

    assert response.status_code == 502
    assert response.json()["error_code"] == "malformed_llm_output"
    assert client.get("/health").status_code == 200  # app is still alive


def test_llm_json_in_code_fence_and_sloppy_fields(tmp_path, curated_incidents):
    sloppy = dict(
        VALID_ANALYSIS,
        severity="critical",
        severity_score="150",
        confidence_score=None,
        recommended_resolution="single string step"
    )

    client, _ = _client(
        tmp_path,
        curated_incidents,
        "```json\n" + json.dumps(sloppy) + "\n```"
    )
    analysis = client.post(
        "/api/analyze",
        json={"text": INCIDENT}
    ).json()["analysis"]

    assert analysis["severity"] == "Critical"
    assert analysis["severity_score"] == 100
    assert analysis["confidence_score"] == 0
    assert analysis["recommended_resolution"] == ["single string step"]


# -- retrieval degradation ---------------------------------------------------------------------


def test_zero_retrieval_results_still_analyses_with_warning(client):
    body = client.post(
        "/api/analyze",
        json={"text": "quantum banana xylophone zebra"}
    ).json()

    assert body["success"] is True
    assert body["similar_incidents"] == []
    assert any(
        "No sufficiently similar" in w
        for w in body["analysis"]["warnings"]
    )


def test_empty_knowledge_base_warns(tmp_path):
    service = build_service(
        tmp_path,
        FakeGroq(json.dumps(VALID_ANALYSIS))
    )
    body = TestClient(create_app(service)).post(
        "/api/analyze",
        json={"text": INCIDENT}
    ).json()

    assert body["success"] is True
    assert any(
        "ingest_incidents.py" in w
        for w in body["analysis"]["warnings"]
    )


def test_chromadb_failure_degrades_instead_of_crashing(client):
    def broken(*_args, **_kwargs):
        raise RuntimeError("chroma is down")

    client.app.state.incident_service.retriever.count = broken
    body = client.post(
        "/api/analyze",
        json={"text": INCIDENT}
    ).json()

    assert body["success"] is True
    assert body["similar_incidents"] == []
    assert any(
        "unavailable" in w
        for w in body["analysis"]["warnings"]
    )


def test_incident_is_stored_only_after_explicit_resolved_confirmation(client):
    service = client.app.state.incident_service
    before_count = service.retriever.count()
    analyzed = client.post("/api/analyze", json={"text": INCIDENT}).json()

    assert analyzed["success"] is True
    assert service.retriever.count() == before_count

    rejected = client.post("/api/incidents/resolve", json={
        "context_token": analyzed["assistant_context_token"],
        "confirmed_resolved": False,
    })
    assert rejected.status_code == 400
    assert service.retriever.count() == before_count

    resolution_note = "Corrected the missing payment gateway secret."
    saved = client.post("/api/incidents/resolve", json={
        "context_token": analyzed["assistant_context_token"],
        "confirmed_resolved": True,
        "resolution_note": resolution_note,
    })
    assert saved.status_code == 200
    incident_id = saved.json()["incident_id"]
    assert incident_id.startswith("RES-")
    assert saved.json()["resolution_confirmed"] is True
    assert service.retriever.count() == before_count + 1

    incident = service.get_incident(incident_id)
    assert incident is not None and incident.resolution_confirmed
    assert incident.resolution == [resolution_note]
    assert "not independently verified" in incident.root_cause
    retrieved = service.retriever.retrieve_similar_incidents(parse_incident(INCIDENT).retrieval_query)
    assert incident_id in [item.incident_id for item in retrieved]


# -- ingest + incident lookup ------------------------------------------------------------------


def test_ingest_and_lookup(empty_client):
    record = {
        "incident_id": "T-1",
        "title": "Test incident",
        "description": "d",
        "root_cause": "rc",
        "resolution": "restart the thing",
        "symptoms": ["s1"]
    }

    response = empty_client.post(
        "/api/ingest",
        json=[record, {"title": "missing id"}]
    )
    body = response.json()

    assert response.status_code == 200
    assert body["ingested"] == 1
    assert body["incident_ids"] == ["T-1"]
    assert body["errors"]

    fetched = empty_client.get("/api/incidents/T-1").json()["incident"]
    assert fetched["resolution"] == ["restart the thing"]
    assert fetched["symptoms"] == ["s1"]


def test_ingest_file_upload_and_bad_input(empty_client):
    good = json.dumps({
        "incidents": [{
            "incident_id": "T-2",
            "title": "x",
            "description": "d",
            "root_cause": "r"
        }]
    })

    assert empty_client.post(
        "/api/ingest",
        files={"file": ("i.json", good.encode())}
    ).json()["ingested"] == 1

    assert empty_client.post(
        "/api/ingest",
        files={"file": ("i.txt", b"x")}
    ).status_code == 415

    assert empty_client.post(
        "/api/ingest",
        json=[{"title": "no id"}]
    ).status_code == 400

    assert empty_client.post(
        "/api/ingest",
        content="{bad",
        headers={"content-type": "application/json"}
    ).status_code == 400


def test_assistant_answers_using_signed_incident_snapshot(tmp_path, curated_incidents):
    class SequencedGroq:
        def __init__(self):
            self.replies = [json.dumps(VALID_ANALYSIS), "The logs show the required payment key is missing."]
            self.calls = []
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            self.calls.append(kwargs)
            reply = self.replies.pop(0)
            return type("Response", (), {
                "choices": [type("Choice", (), {
                    "message": type("Message", (), {"content": reply})()
                })()]
            })()

    client, _ = _client(tmp_path, curated_incidents, json.dumps(VALID_ANALYSIS))
    llm_client = SequencedGroq()
    client.app.state.incident_service.llm._client = llm_client
    before_count = client.app.state.incident_service.retriever.count()
    analyzed = client.post("/api/analyze", json={"text": INCIDENT}).json()

    response = client.post("/api/assistant", json={
        "question": "Why are the pods restarting?",
        "context_token": analyzed["assistant_context_token"],
        "history": [],
    })
    assert response.status_code == 200
    assert response.json()["answer"].startswith("The logs show")
    chat_messages = llm_client.calls[1]["messages"]
    assert "current incident" in chat_messages[0]["content"].lower()
    assert "general DevOps" in chat_messages[0]["content"]
    assert "PAYMENT_GATEWAY_KEY" in chat_messages[1]["content"]
    assert "CrashLoopBackOff" in chat_messages[1]["content"]
    assert client.app.state.incident_service.retriever.count() == before_count


def test_assistant_rejects_modified_context_token(client):
    analyzed = client.post("/api/analyze", json={"text": INCIDENT}).json()
    encoded, signature = analyzed["assistant_context_token"].split(".", 1)
    replacement = "A" if encoded[0] != "A" else "B"
    response = client.post("/api/assistant", json={
        "question": "What failed?",
        "context_token": replacement + encoded[1:] + "." + signature,
    })
    assert response.status_code == 401
    assert response.json()["success"] is False


def test_analyzing_incident_repeatedly_does_not_store_it(client):
    service = client.app.state.incident_service
    before_count = service.retriever.count()

    first = client.post("/api/analyze", json={"text": INCIDENT}).json()
    second = client.post("/api/analyze", json={"text": INCIDENT}).json()

    assert first["success"] and second["success"]
    assert service.retriever.count() == before_count


def test_unknown_incident_404(client):
    response = client.get("/api/incidents/NOPE-1")
    assert response.status_code == 404
    assert response.json()["success"] is False


# -- helpers -----------------------------------------------------------------------------------


def test_extract_json_object_variants():
    assert extract_json_object('prefix {"a": 1} suffix') == {"a": 1}
    assert extract_json_object('```json\n{"a": 2}\n```') == {"a": 2}


def test_system_prompt_schema_matches_model():
    for field in AnalysisResult.model_fields:
        assert f'"{field}"' in SYSTEM_PROMPT
