"""Exercise the actual Windows PowerShell startup probe against a local page."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import base64
import shutil
import subprocess
import sys
import tempfile
from threading import Thread
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ReadyPage(BaseHTTPRequestHandler):
    def do_GET(self):
        body = b'<html><script src="/assets/app.js"></script></html>'
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


@unittest.skipUnless(sys.platform == 'win32' and shutil.which('powershell.exe'), 'Windows PowerShell required')
class StartupTests(unittest.TestCase):
    def test_ready_frontend_is_reused_by_windows_powershell(self):
        source = (ROOT / 'ops/start.ps1').read_text(encoding='utf-8-sig')
        start = source.index('function Start-TagLoopFrontend {')
        function = source[start:source.index('\n}\n', start) + 3]
        server = ThreadingHTTPServer(('127.0.0.1', 0), ReadyPage)
        Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / 'frontend/dist').mkdir(parents=True)
            (root / 'frontend/dist/index.html').write_text('ready', encoding='utf-8')
            quoted = str(root).replace("'", "''")
            script = (
                "$ErrorActionPreference='Stop'\n"
                f"$mvpRoot='{quoted}'\n"
                f"$frontendUrl='http://127.0.0.1:{server.server_port}'\n"
                "$python='unused'; $logDir=Join-Path $mvpRoot 'logs'\n"
                "function Start-Process { throw 'A ready frontend must not be restarted' }\n"
                + function + "\nStart-TagLoopFrontend\nWrite-Output 'READY_FRONTEND_REUSED'\n"
            )
            encoded = base64.b64encode(script.encode('utf-16le')).decode('ascii')
            result = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-EncodedCommand', encoded],
                                    capture_output=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr.decode(errors='replace'))
            self.assertIn(b'READY_FRONTEND_REUSED', result.stdout)


if __name__ == '__main__':
    unittest.main()

