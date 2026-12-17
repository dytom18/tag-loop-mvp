from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import json
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from tools.serve_frontend import BackendStarter, create_server


class FakeApi(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers['Content-Length']))
        self.send_response(400)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.send_response(200)
        self.send_header('Content-Type', 'text/csv; charset=utf-8')
        self.send_header('Content-Disposition', 'attachment; filename="results.csv"')
        self.end_headers()
        self.wfile.write(b'external_id\nCRM-001\n')

    def log_message(self, *_args):
        pass


class FrontendServerTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        (root / 'index.html').write_text('<div id="app">Vue</div>', encoding='utf-8')
        self.backend = ThreadingHTTPServer(('127.0.0.1', 0), FakeApi)
        self.frontend = create_server(port=0, backend=f'http://127.0.0.1:{self.backend.server_port}', directory=root)
        for server in (self.backend, self.frontend):
            Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
        self.url = f'http://127.0.0.1:{self.frontend.server_port}'

    def test_built_frontend_is_served_independently(self):
        with urlopen(self.url) as response:
            self.assertIn(b'id="app"', response.read())

    def test_api_error_and_request_body_survive_proxy(self):
        payload = b'{"error":"test"}'
        with self.assertRaises(HTTPError) as raised:
            urlopen(Request(self.url + '/api/batches/import', data=payload, headers={'Content-Type': 'application/json'}))
        with raised.exception as response:
            self.assertEqual(response.code, 400)
            self.assertEqual(response.read(), payload)

    def test_export_keeps_download_headers_and_data(self):
        with urlopen(self.url + '/api/batches/test/export.csv') as response:
            self.assertEqual(response.headers['Content-Disposition'], 'attachment; filename="results.csv"')
            self.assertIn(b'CRM-001', response.read())


class LocalBackendStartTests(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        (directory / "index.html").write_text("<div id='app'></div>", encoding="utf-8")
        self.starter = Mock()
        self.starter.status.return_value = {"state": "stopped"}
        self.starter.start.return_value = (202, {"state": "starting"})
        server = create_server(port=0, directory=directory, backend_starter=self.starter)
        Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.origin = f"http://127.0.0.1:{server.server_port}"
        self.path = self.origin + "/_local/backend-start"

    def test_local_page_can_start_backend_before_api_is_available(self):
        with urlopen(self.path) as response:
            self.assertEqual(json.load(response), {"available": True, "state": "stopped"})
        self.starter.start.assert_not_called()
        request = Request(self.path, method="POST",
                          headers={"Origin": self.origin, "X-TagLoop-Local": "start-backend"})
        with urlopen(request) as response:
            self.assertEqual(response.status, 202)
            self.assertEqual(json.load(response)["state"], "starting")
        self.starter.start.assert_called_once()

    def test_nonlocal_host_or_page_cannot_start_the_backend(self):
        for headers in (
            {"Origin": "https://another-site.example", "X-TagLoop-Local": "start-backend"},
            {"Origin": self.origin},
            {"Host": "another-site.example", "Origin": "http://another-site.example",
             "X-TagLoop-Local": "start-backend"},
        ):
            with self.subTest(headers=headers), self.assertRaises(HTTPError) as raised:
                urlopen(Request(self.path, method="POST", headers=headers))
            self.assertEqual(raised.exception.code, 403)
            raised.exception.close()
        self.starter.start.assert_not_called()

    def test_bge_endpoint_uses_its_own_local_launcher(self):
        bge = Mock()
        bge.start.return_value = (202, {"state": "starting"})
        directory = Path(self.enterContext(TemporaryDirectory()))
        (directory / "index.html").touch()
        server = create_server(port=0, directory=directory, backend_starter=self.starter, bge_starter=bge)
        Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        origin = f"http://127.0.0.1:{server.server_port}"
        path = origin + "/_local/bge-start"
        with self.assertRaises(HTTPError) as raised:
            urlopen(Request(path, method="POST", headers={"Origin": origin, "X-TagLoop-Local": "start-backend"}))
        self.assertEqual(raised.exception.code, 403)
        raised.exception.close()
        with urlopen(Request(path, method="POST", headers={"Origin": origin, "X-TagLoop-Local": "start-bge"})) as response:
            self.assertEqual(response.status, 202)
        bge.start.assert_called_once()
        self.starter.start.assert_not_called()


class BackendStarterTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.starter = BackendStarter(self.root, self.root / "python.exe")
        self.probe = self.enterContext(patch.object(self.starter, "probe", return_value="stopped"))
        self.spawn = self.enterContext(patch("tools.serve_frontend.subprocess.Popen"))
        self.spawn.return_value.pid = 123
        self.spawn.return_value.poll.return_value = None

    def test_repeated_start_uses_same_process_and_reports_exit(self):
        self.assertEqual(self.starter.start(), (202, {"state": "starting"}))
        self.assertEqual(self.starter.start(), (202, {"state": "starting"}))
        self.spawn.assert_called_once()
        self.assertEqual(self.spawn.call_args.args[0], [str(self.starter.python), "-m", "src.app", "--port", "4174"])
        self.assertEqual(self.starter.status()["state"], "starting")
        self.spawn.return_value.poll.return_value = 1
        self.assertEqual(self.starter.status()["state"], "failed")

    def test_existing_service_is_never_started_twice(self):
        self.probe.return_value = "occupied"
        self.assertEqual(self.starter.start()[0], 409)
        self.probe.return_value = "ready"
        self.assertEqual(self.starter.start(), (200, {"state": "ready"}))
        self.spawn.assert_not_called()


if __name__ == '__main__':
    unittest.main()
