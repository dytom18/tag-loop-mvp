"""Build a separate, relocatable Windows distribution; never copy operator data."""
import argparse
from hashlib import file_digest
import importlib.metadata as metadata
import json
import os
from pathlib import Path, PurePosixPath
from collections import deque
import shutil
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = 'PORTABLE-MANIFEST.json'


def file_info(path):
    with Path(path).open('rb') as stream:
        digest = file_digest(stream, 'sha256').hexdigest()
    return {'bytes': Path(path).stat().st_size, 'sha256': digest}


def copy_file(source, target):
    source, target = Path(source), Path(target)
    if source.is_symlink() or not source.is_file():
        raise ValueError(f'Not an ordinary source file: {source}')
    before = source.stat()
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open('rb') as incoming, target.open('xb') as outgoing:
        shutil.copyfileobj(incoming, outgoing, length=4 * 1024 * 1024)
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f'Source changed while copying: {source}')


def copy_tree(source, target, skip_dirs=()):
    source, target = Path(source), Path(target)
    target.mkdir(parents=True, exist_ok=True)
    ignored = {'__pycache__', *skip_dirs}
    for item in sorted(source.iterdir()):
        if item.name in ignored or item.suffix in {'.pyc', '.pyo'}:
            continue
        if item.is_symlink():
            raise ValueError(f'Source links are not portable: {item}')
        if item.is_dir():
            copy_tree(item, target / item.name, skip_dirs)
        elif item.is_file():
            copy_file(item, target / item.name)


def write_pth(runtime):
    (Path(runtime) / 'python312._pth').write_text(
        '.\nLib\nDLLs\nLib/site-packages\n..\nimport site\n', encoding='ascii')


def copy_vc_runtime(runtime):
    windows = Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32'
    names = ['msvcp140.dll', 'msvcp140_1.dll', 'msvcp140_2.dll', 'msvcp140_atomic_wait.dll',
             'msvcp140_codecvt_ids.dll', 'concrt140.dll', 'vcomp140.dll',
             'vcruntime140.dll', 'vcruntime140_1.dll', 'vcruntime140_threads.dll']
    for name in names:
        source, target = windows / name, Path(runtime) / name
        if source.is_file():
            if target.exists():
                target.unlink()
            copy_file(source, target)
    (Path(runtime) / 'VC-RUNTIME-NOTICE.txt').write_text(
        'Microsoft Visual C++ runtime libraries. Copyright Microsoft Corporation.\n'
        'https://learn.microsoft.com/cpp/windows/redistributing-visual-cpp-files\n', encoding='ascii')


def distributions(site):
    return {dist.metadata['Name'].lower().replace('_', '-'): dist
            for dist in metadata.distributions(path=[str(site)]) if dist.metadata['Name']}


def copy_distribution(dist, site, target):
    site = Path(site).resolve()
    for relative in dist.files or []:
        # Console-script wrappers point outside site-packages and contain
        # build-machine paths. We always invoke python -m, never those wrappers.
        parts = PurePosixPath(str(relative).replace('\\', '/')).parts
        if '..' in parts or '__pycache__' in parts or str(relative).endswith(('.pyc', '.pyo')):
            continue
        source = dist.locate_file(relative)
        if source.is_file() and source.resolve().is_relative_to(site):
            destination = Path(target).joinpath(*parts)
            if not destination.exists():
                copy_file(source, destination)


def add_web_dependencies(names, web, installed, web_site, target):
    from packaging.requirements import Requirement
    queue = deque(names)
    checked = set()
    while queue:
        name = queue.popleft().lower().replace('_', '-')
        if name in checked:
            continue
        checked.add(name)
        if name not in installed:
            copy_distribution(web[name], web_site, target)
            installed[name] = web[name]
        for requirement in map(Requirement, installed[name].requires or []):
            if requirement.marker is None or requirement.marker.evaluate({'extra': ''}):
                queue.append(requirement.name)


def verify_directory(directory):
    directory = Path(directory).resolve()
    manifest = json.loads((directory / MANIFEST).read_text(encoding='utf-8'))
    if manifest.get('format') != 1 or not isinstance(manifest.get('files'), dict):
        raise ValueError('Invalid portable manifest')
    for name, expected in manifest['files'].items():
        parts = PurePosixPath(name).parts
        if not parts or '..' in parts or PurePosixPath(name).is_absolute() or '\\' in name or ':' in name:
            raise ValueError('Unsafe manifest path')
        path = directory.joinpath(*parts)
        if path.is_symlink() or not path.resolve().is_relative_to(directory) or not path.is_file():
            raise ValueError(f'Missing or unsafe file: {name}')
        if file_info(path) != expected:
            raise ValueError(f'Integrity check failed: {name}')
    return manifest


def build(output, *, version, python_home, ml_site, web_site, demo_domain):
    from tools.build_pilot_release import FILES
    output = Path(output).absolute()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    print('Copying public application files...', flush=True)
    extra = {'tools/build_portable_release.py', 'tools/portable_runtime.py'}
    for name in sorted(set(FILES) | extra):
        if name.startswith(('examples/seed/', 'examples/manual_', 'docs/验收记录/')) or name == 'docs/完整版免安装包验收记录.md':
            continue
        copy_file(ROOT / name, output / name)
    print('Copying relocatable Python and ML dependencies...', flush=True)
    runtime = output / 'runtime'
    copy_tree(python_home, runtime, {'site-packages', 'include', 'libs', 'tcl', 'Scripts', 'test', 'tests', 'ensurepip'})
    site = runtime / 'Lib/site-packages'
    copy_tree(ml_site, site)
    installed = distributions(ml_site)
    web = distributions(web_site)
    add_web_dependencies(['python-multipart', 'openpyxl', 'jieba', 'langgraph'], web, installed, web_site, site)
    write_pth(runtime)
    copy_vc_runtime(runtime)
    (output / 'runtime-dependencies.txt').write_text(
        ''.join(f'{d.metadata["Name"]}=={d.version}\n' for d in sorted(installed.values(), key=lambda d: d.metadata['Name'].lower())),
        encoding='utf-8')
    print('Copying local model bases and public experimental classifiers...', flush=True)
    copy_tree(ROOT / 'vendor/jev', output / 'vendor/jev')
    for name in ['bge', 'reason_base']:
        copy_tree(ROOT / 'models' / name, output / 'models' / name)
    profile = Path('models/experiments/public-enterprise-heads-20261210/bundle-hr-recruitment-v4')
    bundle = json.loads((ROOT / profile / 'manifest.json').read_text(encoding='utf-8'))
    bundle['files'] = {name: digest for name, digest in bundle['files'].items()
                       if name.startswith(('encoder/', 'heads/'))}
    for name, digest in bundle['files'].items():
        source = ROOT / profile / name
        if file_info(source)['sha256'] != digest:
            raise ValueError(f'Public classifier failed integrity check: {name}')
        copy_file(source, output / profile / name)
    (output / profile / 'manifest.json').write_text(json.dumps(bundle, indent=2), encoding='utf-8')
    start = '@echo off\r\nsetlocal\r\ncd /d "%~dp0"\r\n"runtime\\python.exe" -B -m tools.portable_runtime start\r\nif errorlevel 1 pause\r\n'
    stop = '@echo off\r\nsetlocal\r\ncd /d "%~dp0"\r\n"runtime\\python.exe" -B -m tools.portable_runtime stop\r\nif errorlevel 1 pause\r\n'
    (output / 'start.bat').write_bytes(start.encode('ascii'))
    (output / 'stop.bat').write_bytes(stop.encode('ascii'))
    (output / '双击启动分级台.bat').write_bytes(start.encode('ascii'))
    (output / '停止分级台.bat').write_bytes(stop.encode('ascii'))
    (output / '验证完整性.bat').write_bytes(
        b'@echo off\r\ncd /d "%~dp0"\r\n"runtime\\python.exe" -B -m tools.portable_runtime verify\r\npause\r\n')
    readme = (
        '分级台 Windows x64 完整免安装版\n\n'
        '1. 完整解压到一个可写的本地文件夹；请勿在压缩包预览窗口运行。\n'
        '2. 双击“双击启动分级台.bat”，首次加载模型需要等待，网页会自动打开。\n'
        '3. 使用结束后双击“停止分级台.bat”。关闭网页本身不会停止后台。\n\n'
        '不需要安装Python、Node.js、Docker或运行pip。已有桌面浏览器即可。'
        '模型和依赖均在包内，运行不下载模型。解压和使用建议至少15GB可用空间、16GB内存；'
        '没有兼容显卡时使用CPU，理由生成可能较慢。目标是Windows x64，不适用于macOS/ARM。\n'
        '若提示端口占用，请先停止电脑上另一份分级台，不会自动结束其他程序。\n\n'
        '数据保存在本包data/。首次启动只预置虚构CRM演示制度与规则，训练样本为零。'
        '包内有基础模型和公开演示用的行业分类器。没有复制开发机的业务库、本库训练模型或理由适配器。\n\n'
        f'演示时进入「分类分级」，选择「{demo_domain}」，勾选「AI 分级助手」。\n'
        '上传 examples/retail-crm-demo/07-企业原表导入示例.xlsx，选「CRM资产清单」。如修改盘点期，先点「重新检查」。\n'
        '预览会问官网客服热线是否获批、是否公示。练习时可保留「不确定，稍后核对」，观察它进入逐条核对。'
        '模拟已查到两项证据时，可以两项选「是，已核实」，再观察它是否进入常规项。\n'
        '点「确认导入并生成建议」。先核对高风险和有冲突的记录，再填写审核人，一起确认剩余常规项，下载最终 CSV。'
        '改等级才需要写改判理由。导出后可以按资产编号回填。\n'
        '想试第二期，回到上传入口，使用 04-第二期资产清单.csv。保持使用同一知识库、同一模式。'
        '只有满足沿用条件的记录会沿用。完整操作参见 docs/分级台使用说明.md。\n'
        '启动和保存审核不触发训练。训练是单独的手动操作；本包验收没有训练。\n\n'
        '打不开时查看logs/portable-startup.log以及各服务err日志。运行“验证完整性.bat”可以核对完整文件。\n'
        '需要换电脑时，把整份ZIP复制过去解压。要迁移自己后续的操作记录，请先停止旧包，再备份data。'
        '历史文件的备份与恢复参见 docs/交付与验收.md 的「备份、升级和恢复」。\n'
        'Python许可保存在runtime/LICENSE.txt；第三方依赖许可保留在各dist-info目录；'
        'JEV和BGE许可在vendor/jev/、ops/licenses/；Qwen来源为Qwen2.5-0.5B-Instruct，Apache-2.0。\n'
        '本版本只在本机提供服务，多人联网使用另需登录、权限和部署方案。\n')
    (output / '先看这里.txt').write_text(readme, encoding='utf-8-sig')
    print('Writing release inventory and SHA256...', flush=True)
    files = {p.relative_to(output).as_posix(): file_info(p)
             for p in sorted(output.rglob('*')) if p.is_file()}
    manifest = {'format': 1, 'version': version, 'platform': 'Windows x64',
                'python': '3.12', 'demo_domain': demo_domain, 'training_started': False,
                'files': files}
    (output / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    parser.add_argument('--verify', type=Path)
    parser.add_argument('--version', default='0.2.0-portable-full.1')
    parser.add_argument('--python-home', type=Path, default=Path(sys.base_prefix))
    parser.add_argument('--ml-site', type=Path, default=ROOT / '.venv-ml/Lib/site-packages')
    parser.add_argument('--web-site', type=Path, default=ROOT / '.venv/Lib/site-packages')
    parser.add_argument('--demo-domain', default='澄禾零售 CRM 演示库')
    args = parser.parse_args()
    if args.verify:
        data = verify_directory(args.verify)
        print(json.dumps({'verified': True, 'version': data['version'], 'files': len(data['files'])}))
        return
    if not args.output:
        parser.error('--output or --verify required')
    target = args.output.absolute()
    archive = Path(str(target) + '.zip')
    if archive.exists():
        raise FileExistsError(archive)
    data = build(target, version=args.version, python_home=args.python_home, ml_site=args.ml_site,
                 web_site=args.web_site, demo_domain=args.demo_domain)
    verify_directory(target)
    print('Compressing full portable ZIP...', flush=True)
    with ZipFile(archive, 'x', compression=ZIP_DEFLATED, compresslevel=1, allowZip64=True) as zipfile:
        for name in sorted([*data['files'], MANIFEST]):
            zipfile.write(target / name, name)
    print(json.dumps({'folder': str(target), 'zip': str(archive), 'files': len(data['files']),
                      'zip_bytes': archive.stat().st_size}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

