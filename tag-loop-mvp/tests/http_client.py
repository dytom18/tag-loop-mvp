"""Run regression requests through FastAPI's ASGI TestClient.

The existing workflow fixtures use file-first upload tuples and query_string.
Normalize those request inputs here; responses remain native httpx responses.
"""

from fastapi.testclient import TestClient


class APIClient(TestClient):
    def request(self, method, url, **kwargs):
        if "query_string" in kwargs:
            kwargs["params"] = kwargs.pop("query_string")
        # HTTPX buffers responses and chooses the multipart boundary itself.
        kwargs.pop("buffered", None)
        content_type = kwargs.pop("content_type", None)
        data = kwargs.get("data")
        if isinstance(data, dict):
            fields, files = {}, {}
            for name, value in data.items():
                if isinstance(value, tuple) and value and hasattr(value[0], "read"):
                    stream, filename, *media_type = value
                    files[name] = (filename, stream, *media_type)
                else:
                    fields[name] = value
            if files:
                kwargs["data"] = fields
                kwargs["files"] = files
        if content_type and content_type != "multipart/form-data":
            kwargs.setdefault("headers", {})["Content-Type"] = content_type
        return super().request(method, url, **kwargs)

    def get(self, url, **kwargs):
        return self.request("GET", url, **kwargs)

    def post(self, url, **kwargs):
        return self.request("POST", url, **kwargs)
