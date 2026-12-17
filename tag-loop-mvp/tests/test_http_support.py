"""Native HTTP request parsing and bounded ASGI request bodies."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import unittest

from fastapi import Depends, FastAPI
from openpyxl import Workbook, load_workbook
from starlette.testclient import TestClient

from src.http_support import RequestData, RequestSizeLimitMiddleware, read_request


class RequestDataTests(unittest.TestCase):
    def setUp(self):
        self.app = FastAPI()
        self.uploads = []
        self.guarded_requests = []

        def guard(request: RequestData = Depends(read_request)):
            self.guarded_requests.append(request)

        @self.app.api_route("/echo", methods=["GET", "POST"], dependencies=[Depends(guard)])
        def echo(request: RequestData = Depends(read_request)):
            result = {
                "json": request.get_json(silent=True),
                "query": request.args.getlist("tag"),
                "form": dict(request.form),
                "method": request.method,
                "endpoint": request.endpoint,
                "shared_dependency": request is self.guarded_requests[-1],
            }
            upload = request.files.get("file")
            if upload is not None:
                self.uploads.append(upload)
                result["filename"] = upload.filename
                result["cell"] = load_workbook(BytesIO(upload.read())).active["A1"].value
            return result

        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)

    def test_utf8_json_query_metadata_and_cached_dependency(self):
        response = self.client.post(
            "/echo?tag=甲&tag=乙",
            content=json.dumps({"text": "客户邮箱"}, ensure_ascii=False).encode(),
            headers={"content-type": "application/json"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "json": {"text": "客户邮箱"}, "query": ["甲", "乙"], "form": {},
            "method": "POST", "endpoint": "echo", "shared_dependency": True,
        })

    def test_empty_malformed_and_invalid_utf8_json_are_none(self):
        for body in (b"", b"{", b"\xff"):
            with self.subTest(body=body):
                response = self.client.post("/echo", content=body, headers={"content-type": "application/json"})
                self.assertEqual(response.status_code, 200)
                self.assertIsNone(response.json()["json"])

    def test_urlencoded_form_is_available_to_sync_endpoint(self):
        response = self.client.post("/echo", data={"knowledge_base": "客户资料", "header_row": "2"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["form"], {"knowledge_base": "客户资料", "header_row": "2"})

    def test_multipart_xlsx_is_readable_and_closed_after_endpoint(self):
        workbook = Workbook()
        workbook.active["A1"] = "客户邮箱"
        contents = BytesIO()
        workbook.save(contents)
        response = self.client.post(
            "/echo", data={"knowledge_base": "客户资料"},
            files={"file": ("原表.xlsx", contents.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["cell"], "客户邮箱")
        self.assertEqual(response.json()["filename"], "原表.xlsx")
        self.assertEqual(response.json()["form"], {"knowledge_base": "客户资料"})
        with self.assertRaises(ValueError):
            self.uploads[0].read()

    def test_concurrent_request_scopes_keep_json_and_query_separate(self):
        def request(index):
            return self.client.post(f"/echo?tag={index}", json={"index": index}).json()

        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(request, range(24)))
        for index, result in enumerate(results):
            self.assertEqual(result["json"], {"index": index})
            self.assertEqual(result["query"], [str(index)])


class RequestSizeLimitTests(unittest.TestCase):
    def run_request(self, messages, headers=(), limit=8, app=None):
        sent = []
        received = []

        async def echo(scope, receive, send):
            while True:
                message = await receive()
                received.append(message)
                if message["type"] == "http.disconnect":
                    return
                if not message.get("more_body", False):
                    break
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        async def run():
            incoming = iter(messages)

            async def receive():
                return next(incoming)

            async def send(message):
                sent.append(message)

            await RequestSizeLimitMiddleware(app or echo, max_bytes=limit)(
                {"type": "http", "headers": list(headers)}, receive, send,
            )

        asyncio.run(run())
        return sent, received

    def assert_too_large(self, sent):
        self.assertEqual(sent[0]["status"], 413)
        self.assertEqual(json.loads(sent[1]["body"]), {"error": "文件超过 8 MB"})

    def test_declared_oversize_rejected_without_reading_or_calling_endpoint(self):
        sent, received = self.run_request([], headers=[(b"content-length", b"9")])
        self.assert_too_large(sent)
        self.assertEqual(received, [])

    def test_actual_streaming_oversize_without_length_rejected_before_endpoint(self):
        sent, received = self.run_request([
            {"type": "http.request", "body": b"12345", "more_body": True},
            {"type": "http.request", "body": b"6789", "more_body": False},
        ])
        self.assert_too_large(sent)
        self.assertEqual(received, [])

    def test_underreported_content_length_does_not_bypass_actual_limit(self):
        sent, _ = self.run_request(
            [{"type": "http.request", "body": b"123456789"}],
            headers=[(b"content-length", b"1")],
        )
        self.assert_too_large(sent)

    def test_exact_limit_preserves_all_request_messages(self):
        messages = [
            {"type": "http.request", "body": b"1234", "more_body": True},
            {"type": "http.request", "body": b"5678", "more_body": False},
        ]
        sent, received = self.run_request(messages)
        self.assertEqual(sent[0]["status"], 200)
        self.assertEqual(received, messages)

    def test_disconnect_is_forwarded_without_becoming_a_413(self):
        messages = [
            {"type": "http.request", "body": b"123", "more_body": True},
            {"type": "http.disconnect"},
        ]
        sent, received = self.run_request(messages)
        self.assertEqual(sent, [])
        self.assertEqual(received, messages)

    def test_default_limit_is_eight_megabytes(self):
        app = FastAPI()
        app.add_middleware(RequestSizeLimitMiddleware)
        with TestClient(app) as client:
            response = client.post("/", headers={"content-length": str(8 * 1024 * 1024 + 1)})
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.json(), {"error": "文件超过 8 MB"})


if __name__ == "__main__":
    unittest.main()
