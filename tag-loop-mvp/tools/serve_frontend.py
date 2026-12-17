"""Serve the built Vue frontend and proxy its API calls to a separate FastAPI process."""

import argparse
from datetime import datetime
from functools import partial
from http.client import HTTPConnection, HTTPException
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "frontend" / "dist"
MAX_UPLOAD_BYTES = 9 * 1024 * 1024  # Includes multipart headers around the backend's 8 MiB file limit.
DEFAULT_BACKEND = "http://127.0.0.1:4174"
START_BACKEND_PATH = "/_local/backend-start"
START_BGE_PATH = "/_local/bge-start"


class LocalServiceStarter:
    """Own at most one launch of the configured project service."""

    def __init__(self, root, python):
        self.root = root
        self.python = python
        self.process = None
        self.lock = Lock()

    def probe(self):
        # Windows may take about two seconds to return connection refused.
        connection = HTTPConnection("127.0.0.1", self.port, timeout=3)
        try:
            connection.request("GET", "/health")
            response = connection.getresponse()
            if response.status == 200:
                health = json.loads(response.read(4096))
                if isinstance(health, dict) and self.is_ready(health):
                    return "ready"
        except ConnectionRefusedError:
            return "stopped"
        except (OSError, HTTPException, ValueError):
            pass
        finally:
            connection.close()
        return "occupied"

    def status(self):
        with self.lock:
            state = self.probe()
            if state == "ready":
                return {"state": "ready"}
            if self.process is not None:
                if self.process.poll() is None:
                    return {"state": "starting"}
                return {"state": "failed", "message": f"{self.label}启动失败，请查看 logs/{self.log_name}.err.log 后重试。"}
            return {"state": state}

    def start(self):
        with self.lock:
            state = self.probe()
            if state == "ready":
                return 200, {"state": "ready"}
            if self.process is not None and self.process.poll() is None:
                return 202, {"state": "starting"}
            if state == "occupied":
                return 409, {"error": f"{self.label}端口 {self.port} 已被占用或正在启动，请稍候再试。"}
            try:
                logs = self.root / "logs"
                logs.mkdir(exist_ok=True)
                with (logs / f"{self.log_name}.out.log").open("ab") as output, (logs / f"{self.log_name}.err.log").open("ab") as errors:
                    self.process = subprocess.Popen(
                        [str(self.python), "-m", self.module, "--port", str(self.port)],
                        cwd=self.root, stdin=subprocess.DEVNULL, stdout=output, stderr=errors,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                        env=self.environment(),
                    )
            except OSError:
                return 503, {"error": self.launch_error}
            try:
                (self.root / self.marker).write_text(json.dumps({
                    "pid": self.process.pid, "url": f"http://127.0.0.1:{self.port}", "started_at": datetime.now().astimezone().isoformat(),
                }), encoding="utf-8")
            except OSError as error:
                print(f"Could not write backend runtime marker: {error}", file=sys.stderr, flush=True)
            return 202, {"state": "starting"}

    def environment(self):
        return None


class BackendStarter(LocalServiceStarter):
    port = 4174
    label = "后端"
    module = "src.app"
    log_name = "mvp"
    marker = ".runtime.json"
    launch_error = "后端未能正常启动，请查看 logs/mvp.err.log，或双击 start.bat。"

    @staticmethod
    def is_ready(health):
        return (health.get("status") == "ok"
                and isinstance(health.get("model_ready"), bool)
                and isinstance(health.get("jev_running"), bool))


class BGEStarter(LocalServiceStarter):
    port = 4182
    label = "BGE 服务"
    module = "src.services.bge_service"
    log_name = "bge"
    marker = "data/bge.runtime.json"
    launch_error = "BGE 服务未能启动，请检查本机的 BGE 环境和 logs/bge.err.log。"

    @staticmethod
    def is_ready(health):
        return health.get("running") is True and health.get("embedding_dim") == 768 and bool(health.get("base_model"))

    def environment(self):
        return dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")


class FrontendHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, backend, directory, backend_starter, bge_starter, **kwargs):
        self.backend = backend.rstrip("/")
        self.local_services = {
            START_BACKEND_PATH: (backend_starter, "start-backend"),
            START_BGE_PATH: (bge_starter, "start-bge"),
        }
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
        except (URLError, OSError, HTTPException):
            self.json_response(502, {"code": "backend_unavailable", "error": "暂时无法连接后端"})
            return
        with response:
            try:
                payload = response.read()
            except (OSError, HTTPException):
                self.json_response(502, {"code": "backend_unavailable", "error": "暂时无法连接后端"})
                return
            self.send_response(response.status)
            for key in ("Content-Type", "Content-Disposition", "Set-Cookie"):
                if key in response.headers:
                    self.send_header(key, response.headers[key])
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

    def do_GET(self):
        if self.path in self.local_services:
            self.local_service_start()
        elif self.is_api():
            self.proxy()
        else:
            super().do_GET()

    def do_POST(self):
        if self.path in self.local_services:
            self.local_service_start()
        elif self.is_api():
            self.proxy()
        else:
            self.send_error(404)

    def do_DELETE(self):
        if self.is_api():
            self.proxy()
        else:
            self.send_error(404)

    def json_response(self, status, data):
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def local_service_start(self):
        starter, token = self.local_services[self.path]
        if starter is None:
            self.json_response(404, {"available": False})
            return
        host = self.headers.get("Host")
        port = self.server.server_port
        if self.client_address[0] != "127.0.0.1" or host not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
            self.json_response(403, {"error": "请从本机分级台页面启动服务。"})
            return
        if self.command == "GET":
            self.json_response(200, {"available": True, **starter.status()})
            return
        if self.headers.get("Origin") != f"http://{host}" or self.headers.get("X-TagLoop-Local") != token:
            self.json_response(403, {"error": "请从本机分级台页面启动服务。"})
            return
        status, body = starter.start()
        self.json_response(status, body)

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()


def create_server(host="127.0.0.1", port=4173, backend=DEFAULT_BACKEND, directory=DIST,
                  backend_starter=None, bge_starter=None):
    parts = urlsplit(backend)
    if parts.scheme != "http" or parts.hostname != "127.0.0.1" or parts.path not in ("", "/"):
        raise ValueError("Use a local loopback backend URL")
    directory = Path(directory).resolve()
    if not (directory / "index.html").is_file():
        raise ValueError("Frontend build missing. Run npm ci and npm run build in frontend first.")
    return ThreadingHTTPServer((host, port), partial(
        FrontendHandler, backend=backend, directory=directory, backend_starter=backend_starter, bge_starter=bge_starter,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=4173)
    parser.add_argument("--backend", default=DEFAULT_BACKEND)
    args = parser.parse_args()
    python = Path(sys.executable)
    # The standalone portable runtime has its own service registry and controls.
    managed = python.parent in {ROOT / ".venv/Scripts", ROOT / ".venv/bin"}
    starter = BackendStarter(ROOT, python) if managed and args.backend.rstrip("/") == DEFAULT_BACKEND else None
    pilot = os.getenv("TAGLOOP_PILOT") == "1" or (ROOT / "RELEASE-MANIFEST.json").is_file()
    bge_python = ROOT / (".venv-ml/Scripts/python.exe" if os.name == "nt" else ".venv-ml/bin/python")
    bge_starter = BGEStarter(ROOT, bge_python) if starter and not pilot and bge_python.is_file() else None
    with create_server(port=args.port, backend=args.backend, backend_starter=starter, bge_starter=bge_starter) as server:
        print(f"Vue frontend http://127.0.0.1:{args.port} -> {args.backend}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
