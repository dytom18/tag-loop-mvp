"""Local-only portable startup. Uses bundled Python and models; never trains."""
import argparse
import base64
from contextlib import contextmanager
import importlib
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import traceback
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
MARKER = ROOT / 'data/portable.runtime.json'
PORTS = (4173, 4174, 4182, 8017)


class StartupBusy(RuntimeError):
    pass


@contextmanager
def control_lock(root=None):
    import msvcrt
    directory = Path(root or ROOT) / 'data'
    directory.mkdir(exist_ok=True)
    with (directory / 'portable-control.lock').open('a+b') as handle:
        if handle.seek(0, 2) == 0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise StartupBusy('另一个窗口正在启动或停止服务，请等待完成。') from exc
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def log(message):
    print(message, flush=True)
    (ROOT / 'logs').mkdir(exist_ok=True)
    with (ROOT / 'logs/portable-startup.log').open('a', encoding='utf-8') as stream:
        stream.write(time.strftime('%Y-%m-%d %H:%M:%S ') + message + '\n')


def get_json(url, timeout=2):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def owns_service(root, entry, actual):
    allowed = {(Path(root) / 'runtime/python.exe').resolve(),
               (Path(root) / 'vendor/jev/bin/jev/jev.exe').resolve()}
    executable = Path(entry.get('exe', '')).resolve()
    return (executable in allowed and int(actual.get('ProcessId', -1)) == entry.get('pid')
            and str(Path(actual.get('ExecutablePath') or '').resolve()).casefold() == str(executable).casefold()
            and (actual.get('CommandLine') or '').strip() == entry.get('command_line', '').strip())


def process_info(pid):
    script = ("$ErrorActionPreference = 'Stop'; "
              '[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); '
              f'Get-CimInstance Win32_Process -ErrorAction Stop -Filter "ProcessId = {int(pid)}" | Select-Object ProcessId,ExecutablePath,CommandLine | ConvertTo-Json -Compress')
    encoded = base64.b64encode(script.encode('utf-16le')).decode('ascii')
    powershell = Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32/WindowsPowerShell/v1.0/powershell.exe'
    result = subprocess.run([str(powershell), '-NoProfile', '-NonInteractive', '-EncodedCommand', encoded],
                            capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW, timeout=15)
    if result.returncode != 0:
        raise OSError('无法查询Windows进程状态，运行记录将保留。')
    return json.loads(result.stdout.decode('utf-8-sig', errors='replace').strip() or '{}')


def read_marker():
    if not MARKER.exists():
        return None
    data = json.loads(MARKER.read_text(encoding='utf-8'))
    if Path(data.get('root', '')).resolve() != ROOT.resolve():
        raise ValueError('运行记录属于另一个目录，请先停止旧目录的软件，再启动新目录。')
    return data


def stop():
    data = read_marker()
    if not data:
        log('这份分级台没有运行记录。')
        return
    remaining = []
    for entry in reversed(data.get('services', [])):
        try:
            actual = process_info(entry['pid'])
            if not actual:
                continue
            if not actual.get('ExecutablePath') or not actual.get('CommandLine'):
                remaining.append(entry)
                continue
            if owns_service(ROOT, entry, actual):
                result = subprocess.run(['taskkill.exe', '/PID', str(entry['pid']), '/T', '/F'],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=subprocess.CREATE_NO_WINDOW, timeout=20)
                after = process_info(entry['pid'])
                deadline = time.monotonic() + 5
                while (result.returncode == 0 and after
                       and (not after.get('ExecutablePath') or owns_service(ROOT, entry, after))
                       and time.monotonic() < deadline):
                    time.sleep(0.2)
                    after = process_info(entry['pid'])
                if after and (not after.get('ExecutablePath') or owns_service(ROOT, entry, after)):
                    remaining.append(entry)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            remaining.append(entry)
    if remaining:
        MARKER.write_text(json.dumps({'root': str(ROOT), 'services': list(reversed(remaining))},
                                    ensure_ascii=False, indent=2), encoding='utf-8')
        raise RuntimeError('部分服务未能停止，运行记录已保留。请使用与启动时相同的Windows权限重试。')
    MARKER.unlink(missing_ok=True)
    log('这份分级台的后台服务已停止。')


def preflight():
    from tools.build_portable_release import MANIFEST, file_info
    manifest = json.loads((ROOT / MANIFEST).read_text(encoding='utf-8'))
    if sys.version_info[:2] != (3, 12) or struct.calcsize('P') != 8:
        raise ValueError('请使用包内的 Windows x64 Python 3.12 启动。')
    if Path(sys.executable).resolve() != (ROOT / 'runtime/python.exe').resolve():
        raise ValueError('启动程序没有使用包内Python。')
    for name in ['runtime/python.exe', 'src/app.py', 'src/services/bge_service.py',
                 'frontend/dist/index.html', 'tools/portable_runtime.py']:
        if file_info(ROOT / name) != manifest['files'][name]:
            raise ValueError(f'文件缺失或版本不符：{name}，请完整重新解压。')
    probes = {}
    for name in ['python_multipart', 'fastapi', 'uvicorn', 'jieba', 'openpyxl', 'numpy',
                 'sklearn', 'torch', 'transformers', 'setfit', 'sentence_transformers', 'safetensors',
                 'langgraph.graph']:
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve()
        if not path.is_relative_to(ROOT / 'runtime'):
            raise ValueError(f'依赖来自包外：{name}')
        probes[name] = str(path.relative_to(ROOT))
    return {'python': sys.version, 'executable': str(sys.executable), 'dependencies': probes,
            'demo_domain': manifest['demo_domain'], 'training_started': False}


def initialize_demo(domain):
    database = ROOT / 'data/tagloop.sqlite3'
    if database.exists():
        return
    from src.app import TagStore
    from src.bge_adapter import HTTPBGEAdapter
    from src.retrieval import RAGKnowledgeService
    from src import asset_governance as governance
    database.parent.mkdir(parents=True, exist_ok=True)
    encoder = HTTPBGEAdapter('http://127.0.0.1:4182')
    with TemporaryDirectory(prefix='demo-seed-', dir=database.parent) as scratch:
        pending = Path(scratch) / database.name
        store = TagStore(pending, Path(scratch) / 'model.joblib')
        rag = RAGKnowledgeService(store.db_path, encoder.embed_texts, encoder_id='bge-base-zh-768',
                                  bm25_url='', dense_url='')
        fixtures = ROOT / 'examples/retail-crm-demo'
        rag.add_document(title='澄禾零售 CRM 数据分类分级制度', version='v1',
                         knowledge_base=domain, content=(fixtures / '01-分级制度.txt').read_text(encoding='utf-8-sig'))
        with store.database() as connection:
            governance.save_rules(connection, domain, 'CRM-portable-v1',
                                  (fixtures / '02-企业规则.csv').read_text(encoding='utf-8-sig'), store.labels())
        # Commit the completed demo in one step without replacing a database
        # that appeared while the model was indexing the fixture.
        try:
            if sys.platform == 'win32':
                pending.rename(database)
            else:
                database.hardlink_to(pending)
        except FileExistsError:
            pass


def wait_ready(url, timeout, process):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'服务退出：{url}。请查看logs里的错误日志。')
        try:
            get_json(url)
            return
        except (OSError, ValueError):
            time.sleep(0.5)
    raise RuntimeError(f'服务准备超时：{url}。请查看logs里的错误日志。')


def open_page(no_browser):
    if not no_browser and os.getenv('TAGLOOP_SKIP_BROWSER', '').lower() != 'true':
        webbrowser.open('http://127.0.0.1:4173/')
    log('已就绪：http://127.0.0.1:4173/')


def start(no_browser=False):
    marker = read_marker()
    if marker:
        alive = all(owns_service(ROOT, entry, process_info(entry['pid'])) for entry in marker.get('services', []))
        try:
            health = get_json('http://127.0.0.1:4174/health')
            if alive and health.get('status') == 'ok':
                with urllib.request.urlopen('http://127.0.0.1:4173/', timeout=3):
                    pass
                open_page(no_browser)
                return
        except (OSError, ValueError):
            pass
        stop()
    for port in PORTS:
        with socket.socket() as probe:
            try:
                probe.bind(('127.0.0.1', port))
            except OSError as exc:
                raise ValueError(f'端口{port}正被其他程序使用。请先停止另一份分级台，再重试；不会自动结束其他程序。') from exc
    log('正在检查内置运行环境，请稍候…')
    checks = preflight()
    (ROOT / 'data').mkdir(exist_ok=True)
    (ROOT / 'data/portable-preflight.json').write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding='utf-8')
    env = os.environ.copy()
    for name in ['PYTHONHOME', 'PYTHONPATH', 'VIRTUAL_ENV', 'TAGLOOP_PILOT', 'TAGLOOP_BM25_URL', 'TAGLOOP_MILVUS_URL']:
        env.pop(name, None)
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_SYMLINKS_WARNING='1',
               PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1', TAGLOOP_BGE_URL='http://127.0.0.1:4182',
               NO_PROXY='127.0.0.1,localhost')
    windows = Path(os.environ.get('SystemRoot', r'C:\Windows'))
    env['PATH'] = os.pathsep.join(map(str, [ROOT / 'runtime', ROOT / 'runtime/DLLs', windows / 'System32', windows]))
    python = ROOT / 'runtime/python.exe'
    started, entries = [], []
    def launch(name, executable, arguments, cwd=ROOT):
        output = (ROOT / f'logs/{name}.out.log').open('ab')
        errors = (ROOT / f'logs/{name}.err.log').open('ab')
        command = [str(executable), *arguments]
        try:
            process = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                       stdout=output, stderr=errors, creationflags=subprocess.CREATE_NO_WINDOW)
        finally:
            output.close(); errors.close()
        started.append(process)
        entries.append({'name': name, 'pid': process.pid, 'exe': str(executable),
                        'command_line': subprocess.list2cmdline(command)})
        MARKER.write_text(json.dumps({'root': str(ROOT), 'services': entries}, ensure_ascii=False, indent=2), encoding='utf-8')
        return process
    try:
        log('正在启动JEV…')
        jev = launch('jev', ROOT / 'vendor/jev/bin/jev/jev.exe',
                     ['serve', '--host', '127.0.0.1', '--port', '8017', '--model-dir',
                      '../../model/model', '--threads', '4'], ROOT / 'vendor/jev/bin/jev')
        wait_ready('http://127.0.0.1:8017/health', 120, jev)
        log('正在加载本地BGE模型（不会训练）…')
        bge = launch('bge', python, ['-B', '-m', 'src.services.bge_service', '--port', '4182'])
        wait_ready('http://127.0.0.1:4182/health', 240, bge)
        initialize_demo(checks['demo_domain'])
        log('正在启动业务服务和页面…')
        api = launch('app', python, ['-B', '-m', 'src.app', '--port', '4174'])
        wait_ready('http://127.0.0.1:4174/health', 120, api)
        frontend = launch('frontend', python, ['-B', '-m', 'tools.serve_frontend', '--port', '4173'])
        # The proxy forwards this health check to the already-ready API.
        wait_ready('http://127.0.0.1:4173/health', 60, frontend)
        open_page(no_browser)
    except BaseException:
        for process in reversed(started):
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
        MARKER.unlink(missing_ok=True)
        raise


def main():
    for stream in [sys.stdout, sys.stderr]:
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['start', 'stop', 'preflight', 'verify'])
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    try:
        if args.action in ('start', 'stop'):
            with control_lock():
                if args.action == 'start':
                    start(args.no_browser)
                else:
                    stop()
        elif args.action == 'verify':
            from tools.build_portable_release import verify_directory
            result = verify_directory(ROOT)
            print(json.dumps({'verified': True, 'files': len(result['files'])}))
        else:
            print(json.dumps(preflight(), ensure_ascii=False, indent=2))
        return 0
    except StartupBusy as exc:
        log(str(exc))
        return 0 if args.action == 'start' else 1
    except Exception as exc:
        log(f'启动/检查未完成：{exc}')
        with (ROOT / 'logs/portable-startup.log').open('a', encoding='utf-8') as file:
            traceback.print_exc(file=file)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

