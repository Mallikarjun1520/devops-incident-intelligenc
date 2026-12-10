
"""Bearer token authentication for the MCP HTTP endpoint."""

from __future__ import annotations

import hmac
import json

from starlette.types import ASGIApp, Receive, Scope, Send


class MCPAuthMiddleware:
    """Protect MCP requests using a configured Bearer token."""

    def __init__(self, app: ASGIApp, token: str | None):
        self.app = app
        self.token = token.strip() if isinstance(token, str) else ""

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # Fail closed if authentication has not been configured.
        if not self.token:
            await self._respond(
                send,
                503,
                {
                    "error": "MCP authentication is not configured."
                },
            )
            return

        authorization_headers = [
            value
            for name, value in scope.get("headers", [])
            if name.lower() == b"authorization"
        ]
        if len(authorization_headers) != 1:
            await self._unauthorized(send)
            return

        try:
            authorization = authorization_headers[0].decode("ascii")
        except UnicodeDecodeError:
            await self._unauthorized(send)
            return

        scheme, separator, supplied_token = authorization.partition(" ")
        if (
            scheme.lower() != "bearer"
            or not separator
            or not supplied_token
            or supplied_token != supplied_token.strip()
        ):
            await self._unauthorized(send)
            return

        if not hmac.compare_digest(
            supplied_token.encode("ascii"),
            self.token.encode("utf-8"),
        ):
            await self._unauthorized(send)
            return

        await self.app(scope, receive, send)

    async def _unauthorized(self, send: Send) -> None:
        await self._respond(
            send,
            401,
            {"error": "Missing or invalid MCP authentication token."},
            extra_headers=[
                (b"www-authenticate", b"Bearer"),
            ],
        )

    async def _respond(
        self,
        send: Send,
        status_code: int,
        payload: dict[str, str],
        extra_headers: list[tuple[bytes, bytes]] | None = None,
    ) -> None:
        body = json.dumps(payload).encode("utf-8")

        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
            (b"cache-control", b"no-store"),
        ]

        if extra_headers:
            headers.extend(extra_headers)

        await send({
            "type": "http.response.start",
            "status": status_code,
            "headers": headers,
        })

        await send({
            "type": "http.response.body",
            "body": body,
        })
