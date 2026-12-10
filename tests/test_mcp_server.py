
"""Tests for the DevOps Incident Intelligence MCP server."""

from __future__ import annotations

import anyio
import json
from dataclasses import replace

import pytest
from mcp import Client
from fastapi.testclient import TestClient

from app.main import create_app
from mcp_server.server import create_mcp_server


EXPECTED_TOOLS = {
    "check_system_health",
    "analyze_incident",
    "search_similar_incidents",
    "get_incident_details",
}


def run_async(coro):
    """Run an async MCP test using AnyIO."""
    return anyio.run(lambda: coro)


async def get_tool_result(server, tool_name, arguments=None):
    """Connect to the MCP server and invoke a tool."""

    async with Client(server) as client:
        result = await client.call_tool(
            tool_name,
            arguments or {},
        )

        assert not result.is_error, (
            f"MCP tool '{tool_name}' returned an error: {result.content}"
        )

        if result.structured_content is not None:
            return result.structured_content

        # Fallback for tools returning JSON as text content.
        for item in result.content:
            if hasattr(item, "text"):
                try:
                    return json.loads(item.text)
                except json.JSONDecodeError:
                    continue

        pytest.fail(f"Tool '{tool_name}' returned no usable JSON result.")


def test_mcp_tool_discovery(service):
    """All four expected tools should be registered."""

    server = create_mcp_server(service)

    async def check():
        async with Client(server) as client:
            result = await client.list_tools()
            discovered = {tool.name for tool in result.tools}

            assert discovered == EXPECTED_TOOLS

    anyio.run(check)


def test_check_system_health(service):
    """Health tool should report the connected test database."""

    server = create_mcp_server(service)

    async def check():
        result = await get_tool_result(
            server,
            "check_system_health",
        )

        assert result["status"] == "healthy"
        assert result["vector_database"] == "connected"
        assert result["indexed_incidents"] > 0

    anyio.run(check)


def test_analyze_incident(service):
    """Analysis tool should return a structured AI analysis."""

    server = create_mcp_server(service)

    incident_text = (
        "Production orders-api pods are restarting continuously. "
        "Logs show PAYMENT_GATEWAY_KEY is not set. "
        "The deployment is stuck in CrashLoopBackOff."
    )

    async def check():
        result = await get_tool_result(
            server,
            "analyze_incident",
            {"incident_text": incident_text},
        )

        assert result["status"] == "success"

        analysis = result["analysis"]

        assert analysis["severity"] == "High"
        assert analysis["root_cause"]
        assert analysis["recommended_resolution"]
        assert "similar_incidents" in result
        assert "extracted_signals" in result

    anyio.run(check)


def test_analyze_incident_rejects_empty_input(service):
    server = create_mcp_server(service)

    async def check():
        result = await get_tool_result(
            server,
            "analyze_incident",
            {"incident_text": "   "},
        )

        assert result["status"] == "invalid_input"

    anyio.run(check)


def test_search_similar_incidents(service):
    """Semantic search should return historical incidents."""

    server = create_mcp_server(service)

    async def check():
        result = await get_tool_result(
            server,
            "search_similar_incidents",
            {
                "query": "Kubernetes pod CrashLoopBackOff missing secret",
                "limit": 5,
            },
        )

        assert result["status"] == "success"
        assert result["results_count"] > 0
        assert len(result["similar_incidents"]) <= 5

        for incident in result["similar_incidents"]:
            assert "incident_id" in incident
            assert "similarity" in incident

    anyio.run(check)


def test_get_incident_details(service):
    """Details tool should retrieve a known curated incident."""

    server = create_mcp_server(service)

    async def check():
        result = await get_tool_result(
            server,
            "get_incident_details",
            {"incident_id": "CUR-001"},
        )

        assert result["status"] == "success"

        incident = result["incident"]

        assert incident["incident_id"] == "CUR-001"
        assert incident["title"]
        assert incident["root_cause"]
        assert incident["symptoms"]
        assert incident["resolution"]

    anyio.run(check)


def test_get_incident_details_not_found(service):
    """Unknown incident IDs should return a not_found response."""

    server = create_mcp_server(service)

    async def check():
        result = await get_tool_result(
            server,
            "get_incident_details",
            {"incident_id": "CUR-9999"},
        )

        assert result["status"] == "not_found"

    anyio.run(check)


def test_search_rejects_invalid_limit(service):
    """Search should reject limits outside the supported range."""

    server = create_mcp_server(service)

    async def check():
        result = await get_tool_result(
            server,
            "search_similar_incidents",
            {
                "query": "Kubernetes pod failure",
                "limit": 20,
            },
        )

        assert result["status"] == "invalid_input"

    anyio.run(check)


def test_search_rejects_empty_query(service):
    """Search should reject empty queries."""

    server = create_mcp_server(service)

    async def check():
        result = await get_tool_result(
            server,
            "search_similar_incidents",
            {
                "query": "   ",
                "limit": 5,
            },
        )

        assert result["status"] == "invalid_input"

    anyio.run(check)


def test_search_rejects_oversized_query(service):
    server = create_mcp_server(service)

    async def check():
        result = await get_tool_result(
            server,
            "search_similar_incidents",
            {"query": "x" * 12_001},
        )

        assert result["status"] == "invalid_input"
        assert "12,000" in result["error"]

    anyio.run(check)


def _authenticated_http_client(monkeypatch, service, token):
    settings = replace(service.settings, mcp_auth_token=token)
    monkeypatch.setattr("app.main.get_settings", lambda: settings)
    return TestClient(create_app(service), base_url="http://localhost:8000")


def test_mcp_http_rejects_missing_authorization(service, monkeypatch):
    client = _authenticated_http_client(monkeypatch, service, "test-mcp-token")

    with client:
        response = client.post("/mcp/", json={"jsonrpc": "2.0"})

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert "test-mcp-token" not in response.text


def test_mcp_http_rejects_incorrect_bearer_token(service, monkeypatch):
    client = _authenticated_http_client(monkeypatch, service, "test-mcp-token")

    with client:
        response = client.post(
            "/mcp/",
            json={"jsonrpc": "2.0"},
            headers={"Authorization": "Bearer incorrect-token"},
        )

    assert response.status_code == 401
    assert "test-mcp-token" not in response.text
    assert "incorrect-token" not in response.text


def test_mcp_http_fails_closed_when_server_token_is_unconfigured(
    service,
    monkeypatch,
):
    client = _authenticated_http_client(monkeypatch, service, "")

    with client:
        response = client.post(
            "/mcp/",
            json={"jsonrpc": "2.0"},
            headers={"Authorization": "Bearer any-token"},
        )

    assert response.status_code == 503
    assert "any-token" not in response.text


def test_mcp_http_accepts_token_and_dispatches_tools_list(service, monkeypatch):
    token = "test-mcp-token"
    client = _authenticated_http_client(monkeypatch, service, token)
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json, text/event-stream",
    }

    with client:
        initialized = client.post(
            "/mcp/",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "auth-test", "version": "1"},
                },
            },
            headers=headers,
        )
        tools = client.post(
            "/mcp/",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/list",
                "params": {},
            },
            headers={
                **headers,
                "MCP-Protocol-Version": "2025-03-26",
            },
        )

    assert initialized.status_code == 200
    assert tools.status_code == 200
    assert {
        tool["name"] for tool in tools.json()["result"]["tools"]
    } == EXPECTED_TOOLS


def test_fastapi_api_routes_do_not_require_mcp_auth(service, monkeypatch):
    client = _authenticated_http_client(service=service, monkeypatch=monkeypatch, token="")

    with client:
        health = client.get("/health")
        incident = client.get("/api/incidents/CUR-001")

    assert health.status_code == 200
    assert incident.status_code == 200


def test_mcp_tool_failures_return_safe_error_details(service):
    def broken(*_args, **_kwargs):
        raise RuntimeError("private database detail")

    service.analyze_text = broken
    service.retriever.retrieve_similar_incidents = broken
    service.get_incident = broken
    server = create_mcp_server(service)

    async def check():
        analysis = await get_tool_result(
            server,
            "analyze_incident",
            {"incident_text": "database unavailable"},
        )
        search = await get_tool_result(
            server,
            "search_similar_incidents",
            {"query": "database unavailable"},
        )
        details = await get_tool_result(
            server,
            "get_incident_details",
            {"incident_id": "CUR-001"},
        )

        assert analysis["status"] == "analysis_failed"
        assert search["status"] == "search_failed"
        assert details["status"] == "retrieval_failed"
        assert all(
            "private database detail" not in str(result)
            for result in (analysis, search, details)
        )

    anyio.run(check)
