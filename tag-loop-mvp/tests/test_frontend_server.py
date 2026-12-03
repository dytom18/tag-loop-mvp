from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from tools.serve_frontend import create_server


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


if __name__ == '__main__':
    unittest.main()
