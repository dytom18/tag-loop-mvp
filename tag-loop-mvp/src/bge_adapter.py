"""HTTP clients for BGE embeddings and per-domain SetFit adapters."""

from __future__ import annotations

import json
import urllib.request
from urllib.parse import urlencode
from urllib.error import HTTPError
from pathlib import Path

import numpy as np


ENTERPRISE_HEAD_PROFILES = {
    "general": "通用",
    "crm": "客户 CRM",
    "hr": "人事",
    "fin": "财务",
}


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

    def export_status(self, domain: str) -> dict:
        return self._request('/models/export/status?' + urlencode({'domain': domain}))

    def plan_investigation(self, tools: list[str], context: dict) -> dict:
        return self._request("/experiments/investigation/plan", {"tools": tools, "context": context})

    def enterprise_heads_status(self) -> dict:
        return self._request("/experiments/enterprise-heads")

    def try_enterprise_heads(self, profile: str, text: str) -> dict:
        return self._request("/experiments/enterprise-heads/predict", {"profile": profile, "text": text})["result"]

    def download_export(self, domain: str, destination: Path, *, version: str, rule_version: str, kind: str = 'classification') -> None:
        query = urlencode({'domain': domain, 'model_version': version, 'rule_version': rule_version, 'kind': kind})
        request = urllib.request.Request(self.base_url + '/models/export?' + query, headers={'Accept': 'application/zip'})
        try:
            with urllib.request.urlopen(request, timeout=max(self.timeout, 600)) as response:
                if 'application/zip' not in response.headers.get('Content-Type', ''):
                    raise ValueError('模型服务没有返回有效的导出文件')
                with destination.open('wb') as output:
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
        except HTTPError as exc:
            try:
                message = json.loads(exc.read(8192).decode('utf-8')).get('detail', '模型导出失败')
            except (ValueError, UnicodeError):
                message = '模型导出失败'
            raise ValueError(str(message)) from exc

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
                "首次训练至少要 4 条不同内容，覆盖两种级别"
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
