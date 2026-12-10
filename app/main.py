"""FastAPI application factory. Run with: uvicorn app.main:app --reload"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import api_router, error_response, root_router
from app.config import FRONTEND_DIR, get_settings
from app.services.incident_service import (
    IncidentService,
    build_incident_service,
)

from mcp_server.auth import MCPAuthMiddleware
from mcp_server.server import create_mcp_server


def create_app(
    incident_service: Optional[IncidentService] = None,
) -> FastAPI:
    """Create FastAPI and authenticated MCP interfaces."""

    settings = get_settings()

    service = incident_service or build_incident_service(settings)

    mcp = create_mcp_server(service)

    mcp_app = mcp.streamable_http_app(
        streamable_http_path="/",
        json_response=True,
        stateless_http=True,
    )

    # Protect only the MCP application.
    protected_mcp_app = MCPAuthMiddleware(
        mcp_app,
        token=settings.mcp_auth_token,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        service.warm_up()

        async with mcp.session_manager.run():
            yield

    app = FastAPI(
        title="DevOps Incident Intelligence Platform",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.state.incident_service = service

    @app.exception_handler(RequestValidationError)
    async def _validation_error(
        _: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        return error_response(
            "Invalid request: "
            + "; ".join(str(e["msg"]) for e in exc.errors()),
            422,
        )

    app.include_router(root_router)
    app.include_router(api_router)

    app.mount(
        "/static",
        StaticFiles(directory=FRONTEND_DIR),
        name="static",
    )

    app.mount("/mcp", protected_mcp_app)

    return app


app = create_app()
