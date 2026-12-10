"""Guards for the n8n integration: importable workflow, advisory-only nodes, and the API contract it relies on."""
import json
import re
from pathlib import Path

N8N_DIR = Path(__file__).resolve().parent.parent / "n8n"
WORKFLOW_PATH = N8N_DIR / "incident-alert-workflow.json"

# Nodes that could run commands or change infrastructure. The workflow must never contain them.
FORBIDDEN_NODE_FRAGMENTS = ("executecommand", "ssh", "kubernetes", "docker", "aws", "azure", "gcp", "google", "terraform", "ansible")


def _workflow() -> dict:
    return json.loads(WORKFLOW_PATH.read_text(encoding="utf-8"))


def test_workflow_is_a_valid_importable_graph():
    workflow = _workflow()
    nodes = workflow["nodes"]
    names = [node["name"] for node in nodes]
    assert len(names) == len(set(names)) and len({node["id"] for node in nodes}) == len(nodes)
    assert workflow["active"] is False  # the user publishes it after importing
    for source, outputs in workflow["connections"].items():
        assert source in names
        for branch in outputs["main"]:
            assert all(link["node"] in names for link in branch)
    types = [node["type"] for node in nodes]
    assert types.count("n8n-nodes-base.webhook") == 1 and "n8n-nodes-base.respondToWebhook" in types
    for node in nodes:  # every Code node must at least be non-empty JavaScript
        if node["type"] == "n8n-nodes-base.code":
            assert node["parameters"]["jsCode"].strip()


def test_workflow_is_orchestration_only_and_secret_free():
    workflow = _workflow()
    for node in workflow["nodes"]:
        assert "credentials" not in node, f"{node['name']} must not embed credentials"
        assert not any(fragment in node["type"].lower() for fragment in FORBIDDEN_NODE_FRAGMENTS), node["type"]
    raw = WORKFLOW_PATH.read_text(encoding="utf-8")
    assert not re.search(r"gsk_[A-Za-z0-9]{10,}|sk-[A-Za-z0-9]{10,}|api[_-]?key\s*[:=]\s*\S{8,}", raw, re.I)
    # The only outbound call is the existing analyze endpoint, configured in the "Settings" node.
    http_nodes = [n for n in workflow["nodes"] if n["type"] == "n8n-nodes-base.httpRequest"]
    assert len(http_nodes) == 1 and http_nodes[0]["parameters"]["method"] == "POST"
    settings = next(n for n in workflow["nodes"] if n["name"] == "Settings")
    assert settings["parameters"]["assignments"]["assignments"][0]["value"].endswith("/api/analyze")


def test_sample_payloads_are_valid_json():
    generic = json.loads((N8N_DIR / "sample_alert.json").read_text(encoding="utf-8"))
    assert generic["title"] and generic["description"] and generic["logs"]
    manager = json.loads((N8N_DIR / "sample_alertmanager.json").read_text(encoding="utf-8"))
    assert manager["alerts"][0]["labels"]["alertname"]


def test_analyze_response_has_the_fields_the_workflow_formats(client):
    """The 'Format Notification' node reads these keys; pin them so API changes surface here."""
    text = "ERROR orders-api: PAYMENT_GATEWAY_KEY is not set\norders-api-6c9d7f8b5-k2m4n 0/1 CrashLoopBackOff"
    body = client.post("/api/analyze", json={"text": text}).json()
    assert body["success"] is True
    assert {"incident_summary", "severity", "severity_score", "confidence_score", "root_cause", "affected_components",
            "recommended_resolution", "verification_steps", "warnings", "evidence_incidents"} <= set(body["analysis"])
    assert {"score", "level", "evidence"} <= set(body["severity_assessment"])
    assert all({"incident_id", "title", "similarity"} <= set(item) for item in body["similar_incidents"])


def test_empty_alert_text_gets_a_json_error_the_workflow_can_report(client):
    response = client.post("/api/analyze", json={"text": ""})
    assert response.status_code == 400
    assert response.json()["success"] is False and response.json()["error"]
