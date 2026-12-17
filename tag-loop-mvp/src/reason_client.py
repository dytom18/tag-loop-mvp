"""Call the local reason model from the main FastAPI process."""

from __future__ import annotations

import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


class ReasonLearningError(ValueError):
    def __init__(self, message: str, code: str = "unavailable"):
        super().__init__(message)
        self.code = code


class HTTPReasonAdapter:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def _request(self, path: str, payload: dict | None = None, *, timeout: float):
        request = Request(
            self.base_url + path,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8")
            if payload is not None
            else None,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with urlopen(request, timeout=timeout) as response:
                return json.load(response)["result"]
        except HTTPError as exc:
            try:
                with exc:
                    error = json.load(exc)
                message = error.get("error")
                code = error.get("code", "unavailable")
            except (ValueError, AttributeError):
                message, code = None, "unavailable"
            raise ReasonLearningError(message or "理由模型处理失败，请稍后再试。", code) from exc
        except (URLError, TimeoutError, ValueError, KeyError, TypeError) as exc:
            raise ReasonLearningError("暂时连不上理由模型，请检查本地模型服务。") from exc

    def status(self, domain: str) -> dict:
        query = urlencode({"domain": domain})
        return self._request(f"/reason/status?{query}", timeout=5)

    def train(self, domain: str, samples: list[dict]) -> dict:
        return self._request("/reason/train", {"domain": domain, "samples": samples}, timeout=1800)

    def generate(self, domain: str, evidence: dict) -> str:
        return self._request("/reason/generate", {"domain": domain, "evidence": evidence}, timeout=120)

    def reset(self) -> None:
        self._request("/reason/reset", {"confirm": True}, timeout=120)
