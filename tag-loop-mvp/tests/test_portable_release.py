from contextlib import closing
from pathlib import Path
import hashlib
import json
import shutil
import sqlite3
import tempfile
import unittest
from unittest.mock import patch, Mock

from tools import build_portable_release as portable


class PortableReleaseTests(unittest.TestCase):
    @unittest.skipUnless(__import__('sys').platform == 'win32', 'Windows process control')
    def test_failed_process_query_preserves_the_runtime_marker(self):
        from tools import portable_runtime as launcher
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); marker = root / 'running.json'
            entry = {'pid':123, 'exe':str(root / 'runtime/python.exe'), 'command_line':'expected'}
            marker.write_text(json.dumps({'root':str(root), 'services':[entry]}))
            with patch.object(launcher, 'ROOT', root), patch.object(launcher, 'MARKER', marker), \
                 patch.object(launcher.subprocess, 'run') as run:
                run.return_value.returncode = 1
                run.return_value.stdout = b''
                with self.assertRaises(RuntimeError):
                    launcher.stop()
            self.assertEqual(json.loads(marker.read_text())['services'], [entry])

    @unittest.skipUnless(__import__('sys').platform == 'win32', 'Windows process control')
    def test_stop_waits_for_successfully_killed_process_to_exit(self):
        from tools import portable_runtime as launcher
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); marker = root / 'running.json'
            entry = {'pid':123, 'exe':str(root / 'runtime/python.exe'), 'command_line':'expected'}
            marker.write_text(json.dumps({'root':str(root), 'services':[entry]}))
            actual = {'ProcessId':123, 'ExecutablePath':entry['exe'], 'CommandLine':'expected'}
            with patch.object(launcher, 'ROOT', root), patch.object(launcher, 'MARKER', marker), \
                 patch.object(launcher, 'process_info', side_effect=[actual, actual, {}]), \
                 patch.object(launcher.subprocess, 'run') as run, patch.object(launcher.time, 'sleep'):
                run.return_value.returncode = 0
                launcher.stop()
            self.assertFalse(marker.exists())

    def test_native_jev_model_argument_stays_ascii_in_a_chinese_install_directory(self):
        from tools import portable_runtime as launcher
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / '中文 folder'; root.mkdir(); (root / 'logs').mkdir()
            process = Mock(pid=123); process.poll.return_value = 0
            with patch.object(launcher, 'ROOT', root), patch.object(launcher, 'MARKER', root / 'data/running.json'), \
                 patch.object(launcher, 'read_marker', return_value=None), \
                 patch.object(launcher, 'preflight', return_value={'demo_domain':'demo'}), \
                 patch.object(launcher, 'log'), patch.object(launcher.socket, 'socket'), \
                 patch.object(launcher.subprocess, 'Popen', return_value=process) as launch, \
                 patch.object(launcher, 'wait_ready', side_effect=RuntimeError('stop after native launch')):
                with self.assertRaisesRegex(RuntimeError, 'stop after native launch'):
                    launcher.start(True)
            command = launch.call_args.args[0]
            model_argument = command[command.index('--model-dir') + 1]
            self.assertTrue(model_argument.isascii())
            self.assertFalse(Path(model_argument).is_absolute())
            self.assertEqual((launch.call_args.kwargs['cwd'] / model_argument).resolve(),
                             (root / 'vendor/jev/model/model').resolve())

    def test_existing_business_database_is_not_seeded_or_rewritten(self):
        from tools import portable_runtime as launcher
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); (root / 'data').mkdir()
            database = root / 'data/tagloop.sqlite3'
            database.write_bytes(b'leave existing user data alone')
            with patch.object(launcher, 'ROOT', root):
                launcher.initialize_demo('demo')
            self.assertEqual(database.read_bytes(), b'leave existing user data alone')

    def test_demo_rule_failure_leaves_no_partial_database_and_can_retry(self):
        import numpy as np
        from src.bge_adapter import HTTPBGEAdapter
        from tools import portable_runtime as launcher

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            demo = 'examples/retail-crm-demo'
            shutil.copytree(portable.ROOT / demo, root / demo)
            database = root / 'data/tagloop.sqlite3'
            with patch.object(launcher, 'ROOT', root), patch.object(
                HTTPBGEAdapter, 'embed_texts', side_effect=lambda texts: np.ones((len(texts), 768), dtype='float32'),
            ):
                with patch('src.asset_governance.save_rules', side_effect=RuntimeError('rules unavailable')):
                    with self.assertRaisesRegex(RuntimeError, 'rules unavailable'):
                        launcher.initialize_demo('demo')
                self.assertFalse(database.exists())
                self.assertEqual(list(database.parent.iterdir()), [])
                launcher.initialize_demo('demo')

            with closing(sqlite3.connect(database)) as connection:
                self.assertEqual(connection.execute('SELECT knowledge_base FROM knowledge_documents').fetchall(), [('demo',)])
                self.assertEqual(connection.execute('SELECT knowledge_base, version FROM asset_rule_sets').fetchall(),
                                 [('demo', 'CRM-portable-v1')])

    @unittest.skipUnless(__import__('sys').platform == 'win32', 'Windows process control')
    def test_failed_stop_preserves_service_marker(self):
        from tools import portable_runtime as launcher
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); marker = root / 'running.json'
            entry = {'pid': 123, 'exe': str(root / 'runtime/python.exe'), 'command_line': 'expected'}
            marker.write_text(json.dumps({'root':str(root),'services':[entry]}))
            actual = {'ProcessId':123,'ExecutablePath':entry['exe'],'CommandLine':'expected'}
            with patch.object(launcher, 'ROOT', root), patch.object(launcher, 'MARKER', marker), \
                 patch.object(launcher, 'process_info', return_value=actual), \
                 patch.object(launcher.subprocess, 'run') as run:
                run.return_value.returncode = 1
                with self.assertRaises(RuntimeError):
                    launcher.stop()
            self.assertEqual(json.loads(marker.read_text())['services'], [entry])

    @unittest.skipUnless(__import__('sys').platform == 'win32', 'Windows file lock')
    def test_overlapping_start_or_stop_cannot_take_control(self):
        from tools.portable_runtime import control_lock, StartupBusy
        with tempfile.TemporaryDirectory() as temp:
            with control_lock(Path(temp)):
                with self.assertRaises(StartupBusy):
                    with control_lock(Path(temp)):
                        pass
            with control_lock(Path(temp)):
                pass

    def test_process_ownership_never_accepts_a_different_installation(self):
        from tools.portable_runtime import owns_service
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            entry = {'pid': 123, 'exe': str(root / 'runtime/python.exe'), 'command_line': 'expected'}
            actual = {'ProcessId': 123, 'ExecutablePath': entry['exe'], 'CommandLine': 'expected'}
            self.assertTrue(owns_service(root, entry, actual))
            self.assertFalse(owns_service(root, entry, {**actual, 'ExecutablePath': str(root / 'other/python.exe')}))
            self.assertFalse(owns_service(root, entry, {**actual, 'CommandLine': 'another command'}))
            self.assertFalse(owns_service(root, {**entry, 'exe': str(root / '../python.exe')}, actual))

    def test_interpreter_paths_are_relative_and_ignore_external_environment(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime = Path(temp)
            portable.write_pth(runtime)
            paths = (runtime / 'python312._pth').read_text().splitlines()
            self.assertEqual(paths, ['.', 'Lib', 'DLLs', 'Lib/site-packages', '..', 'import site'])
            self.assertFalse((runtime / 'pyvenv.cfg').exists())

    def test_copy_tree_excludes_caches_and_refuses_existing_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); source = root / 'source'; source.mkdir()
            (source / 'module.py').write_text('ok')
            (source / '__pycache__').mkdir()
            (source / '__pycache__/module.pyc').write_bytes(b'cache')
            portable.copy_tree(source, root / 'target')
            self.assertEqual((root / 'target/module.py').read_text(), 'ok')
            self.assertFalse((root / 'target/__pycache__').exists())
            with self.assertRaises(FileExistsError):
                portable.copy_tree(source, root / 'target')

    def test_verification_rejects_modified_release_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); (root / 'entry.py').write_bytes(b'original')
            manifest = {'format': 1, 'version': '1.0.0', 'files': {'entry.py': portable.file_info(root / 'entry.py')}}
            (root / portable.MANIFEST).write_text(json.dumps(manifest))
            self.assertEqual(portable.verify_directory(root)['version'], '1.0.0')
            (root / 'entry.py').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                portable.verify_directory(root)

    def test_verification_rejects_manifest_path_escape(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / portable.MANIFEST).write_text(json.dumps({'format':1,'version':'1.0.0','files':{'../private':{}}}))
            with self.assertRaises(ValueError):
                portable.verify_directory(root)


if __name__ == '__main__':
    unittest.main()

