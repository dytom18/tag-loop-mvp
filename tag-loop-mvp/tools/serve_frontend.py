"""Serve the built Vue frontend and proxy its API calls to a separate Flask process."""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "frontend" / "dist"
MAX_UPLOAD_BYTES = 9 * 1024 * 1024  # Includes multipart headers around the backend's 8 MiB file limit.


class FrontendHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, backend, directory, **kwargs):
        self.backend = backend.rstrip("/")
        super().__init__(*args, directory=str(directory), **kwargs)

    def is_api(self):
        path = urlsplit(self.path).path
        return path.startswith("/api/") or path == "/health"

    def proxy(self):
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_error(400, "Invalid Content-Length")
            return
        if size < 0 or size > MAX_UPLOAD_BYTES:
            self.send_error(413)
            return
        body = self.rfile.read(size) if size else None
        headers = {key: self.headers[key] for key in ("Content-Type", "Accept", "Authorization", "Cookie") if key in self.headers}
        request = Request(self.backend + self.path, data=body, headers=headers, method=self.command)
        try:
            response = urlopen(request, timeout=180)
        except HTTPError as error:
            response = error
        except (URLError, TimeoutError, OSError):
            self.send_error(502, "Backend API unavailable")
            return
        with response:
            payload = response.read()
            self.send_response(response.status)
            for key in ("Content-Type", "Content-Disposition", "Set-Cookie"):
                if key in response.headers:
                    self.send_header(key, response.headers[key])
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

    def do_GET(self):
        if self.is_api():
            self.proxy()
        else:
            super().do_GET()

    def do_POST(self):
        if self.is_api():
            self.proxy()
        else:
            self.send_error(404)

    do_DELETE = do_POST

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()


def create_server(host="127.0.0.1", port=4173, backend="http://127.0.0.1:4174", directory=DIST):
    parts = urlsplit(backend)
    if parts.scheme != "http" or parts.hostname != "127.0.0.1" or parts.path not in ("", "/"):
        raise ValueError("Use a local loopback backend URL")
    directory = Path(directory).resolve()
    if not (directory / "index.html").is_file():
        raise ValueError("Frontend build missing. Run npm ci and npm run build in frontend first.")
    return ThreadingHTTPServer((host, port), partial(FrontendHandler, backend=backend, directory=directory))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=4173)
    parser.add_argument("--backend", default="http://127.0.0.1:4174")
    args = parser.parse_args()
    with create_server(port=args.port, backend=args.backend) as server:
        print(f"Vue frontend http://127.0.0.1:{args.port} -> {args.backend}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
