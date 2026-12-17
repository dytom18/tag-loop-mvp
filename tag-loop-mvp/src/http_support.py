"""Request data and body limits for the native FastAPI business API."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
import json
from typing import Any

from fastapi import Request
from starlette.datastructures import FormData, QueryParams, UploadFile
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send


@dataclass
class UploadedFile:
    """Expose synchronous reads to the business routes run in worker threads."""

    upload: UploadFile

    @property
    def filename(self) -> str:
        return self.upload.filename or ""

    def read(self, size: int = -1) -> bytes:
        return self.upload.file.read(size)


@dataclass
class RequestData:
    args: QueryParams
    form: FormData | dict
    files: dict[str, UploadedFile]
    method: str
    endpoint: str
    _json: Any = field(default=None, repr=False)

    def get_json(self, silent: bool = True) -> Any:
        return self._json


async def read_request(request: Request) -> AsyncIterator[RequestData]:
    """Parse once per dependency scope and keep uploads alive through the route."""

    parsed_form = None
    form = FormData()
    files = {}
    payload = None
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    try:
        if content_type in {"multipart/form-data", "application/x-www-form-urlencoded"}:
            parsed_form = await request.form()
            form = FormData((key, value) for key, value in parsed_form.multi_items() if not isinstance(value, UploadFile))
            files = {
                key: UploadedFile(value)
                for key, value in parsed_form.multi_items()
                if isinstance(value, UploadFile)
            }
        elif content_type == "application/json" or content_type.endswith("+json"):
            try:
                payload = await request.json()
            except (json.JSONDecodeError, UnicodeDecodeError):
                payload = None
        endpoint = request.scope.get("endpoint")
        yield RequestData(
            args=request.query_params,
            form=form,
            files=files,
            method=request.method,
            endpoint=getattr(endpoint, "__name__", ""),
            _json=payload,
        )
    finally:
        if parsed_form is not None:
            await parsed_form.close()


class RequestSizeLimitMiddleware:
    """Bound request buffering before a business endpoint can have side effects."""

    def __init__(self, app: ASGIApp, max_bytes: int = 8 * 1024 * 1024):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        for name, value in scope.get("headers", []):
            if name.lower() == b"content-length":
                try:
                    declared_size = int(value)
                except ValueError:
                    continue
                if declared_size > self.max_bytes:
                    await self._reject(scope, receive, send)
                    return

        messages: list[Message] = []
        total = 0
        while True:
            message = await receive()
            messages.append(message)
            if message["type"] == "http.disconnect":
                break
            total += len(message.get("body", b""))
            if total > self.max_bytes:
                await self._reject(scope, receive, send)
                return
            if not message.get("more_body", False):
                break

        buffered = iter(messages)

        async def replay() -> Message:
            return next(buffered, None) or await receive()

        await self.app(scope, replay, send)

    async def _reject(self, scope: Scope, receive: Receive, send: Send) -> None:
        await JSONResponse({"error": "文件超过 8 MB"}, status_code=413)(scope, receive, send)
