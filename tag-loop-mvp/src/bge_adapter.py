"""HTTP clients for BGE embeddings and per-domain SetFit adapters."""

from __future__ import annotations

import json
import urllib.request

import numpy as np


class HTTPBGEAdapter:
    def __init__(self, base_url: str, timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(
        self,
        path: str,
        payload: dict | None = None,
        method: str | None = None,
    ) -> dict:
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers=headers,
            method=method or ("POST" if payload is not None else "GET"),
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def health(self) -> dict | None:
        try:
            payload = self._request("/health")
            return payload if payload.get("running") else None
        except Exception:
            return None

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        payload = self._request("/embed", {"texts": texts})
        return np.asarray(payload["vectors"], dtype="float32")

    def ready(self, domain: str) -> bool:
        status = self.status()
        return any(item.get("domain") == domain for item in status["domains"])

    def predict(self, domain: str, text: str) -> dict:
        return self._request(
            "/predict",
            {"domain": domain, "text": text},
        )["result"]

    def learn(self, domain: str, text: str, label: str) -> dict:
        if not self.ready(domain):
            raise ValueError("该知识库还没有 BGE SetFit 模型")
        return self._request(
            "/adapt",
            {
                "domain": domain,
                "samples": [{"text": text, "label": label}],
            },
        )["result"]

    def fit_domain(
        self,
        domain: str,
        samples: list[tuple[str, str]],
        num_epochs: int = 1,
        batch_size: int = 8,
    ) -> dict:
        return self._request(
            "/fit",
            {
                "domain": domain,
                "samples": [
                    {"text": text, "label": label}
                    for text, label in samples
                ],
                "num_epochs": num_epochs,
                "batch_size": batch_size,
            },
        )["result"]

    def adapt_domain(
        self,
        domain: str,
        samples: list[tuple[str, str]],
    ) -> dict:
        if not samples:
            raise ValueError("没有可用于适配的样本")
        if self.ready(domain):
            return self._request(
                "/adapt",
                {
                    "domain": domain,
                    "samples": [
                        {"text": text, "label": label}
                        for text, label in samples
                    ],
                },
            )["result"]
        labels = {label for _, label in samples}
        if len(samples) < 4 or len(labels) < 2:
            raise ValueError(
                "BGE SetFit 首次训练至少需要4条样本和2个不同标签"
            )
        return self.fit_domain(domain, samples)

    def status(self) -> dict:
        payload = self._request("/health")
        return {
            "name": "BGE SetFit 适配器",
            "available": True,
            "running": True,
            "model": f"bge-base-zh-{payload['embedding_dim']}",
            "device": payload.get("device", "cpu"),
            "domains": payload.get("domains", []),
            "ignored_domains": payload.get("ignored_domains", []),
            "algorithm": payload.get(
                "algorithm",
                "BGE-base + SetFit + calibrated LogisticRegression",
            ),
        }

    def reset(self) -> None:
        for domain in self.status().get("domains", []):
            self._request(
                "/delete-domain",
                {"domain": domain.get("domain")},
            )
