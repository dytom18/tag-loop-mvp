"""Export a trusted local SetFit model as an inference-only directory."""

import argparse
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from src.services.inference_service import (
    BASE_MODEL, EMBEDDING_DIMENSION, ENCODER_FILES, OPTIONAL_ENCODER_FILES,
    VERSION_PATTERN, BundleError, check_modules, measure, read_json, runtime_versions,
    validate_bundle,
)


def _publish_verified(staged: Path, output: Path) -> None:
    """Publish into a new, exclusively owned directory without renaming it.

    Windows can deny renaming a directory while scanners hold its freshly
    written files. A reserved destination plus verified copies avoids that
    platform requirement. The manifest is copied last, then validated again.
    """
    destination = output.absolute()
    intended_parent = destination.parent.resolve()
    destination.mkdir()  # Atomic ownership claim; never touch an existing path.
    identity = destination.stat()
    owner = (identity.st_dev, identity.st_ino)
    try:
        entries = sorted(staged.rglob('*'), key=lambda path: (path == staged / 'manifest.json', path.as_posix()))
        for source in entries:
            relative = source.relative_to(staged)
            target = destination / relative
            if source.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            expected = measure(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open('rb') as incoming, target.open('xb') as outgoing:
                shutil.copyfileobj(incoming, outgoing, length=1024 * 1024)
            if measure(target) != expected:
                raise BundleError('模型发布后的文件校验失败')
        validate_bundle(destination)
    except BaseException:
        # Only remove the precise directory created by this invocation. Verify
        # its absolute boundary and identity before any recursive deletion.
        if destination.exists() and not destination.is_symlink() and not destination.is_junction():
            current = destination.stat()
            if (destination.resolve().parent == intended_parent
                    and (current.st_dev, current.st_ino) == owner):
                shutil.rmtree(destination)
        raise


def build_bundle(source: Path, output: Path, *, version: str, rule_version: str) -> dict:
    if output.exists():
        raise FileExistsError(output)
    if not re.fullmatch(VERSION_PATTERN, version) or not rule_version.strip():
        raise BundleError("请填写模型版本和制度版本")
    source = source.resolve()
    metadata_path = source / "metadata.json"
    metadata_before = measure(metadata_path)
    metadata = read_json(metadata_path)
    if not isinstance(metadata, dict) or metadata.get("base_model") != BASE_MODEL or metadata.get("embedding_dim") != EMBEDDING_DIMENSION:
        raise BundleError("只支持当前 768 维 BGE-base 适配器")
    encoder = source / "encoder"
    if not encoder.is_dir():
        raise BundleError("缺少 encoder")
    check_modules(encoder / "modules.json")
    paths = {"head.joblib"} | {f"encoder/{name}" for name in ENCODER_FILES}
    for name in OPTIONAL_ENCODER_FILES:
        if (encoder / name).is_file():
            paths.add(f"encoder/{name}")
    for name in paths:
        path = source / name
        if not path.is_file() or path.resolve() != path:
            raise BundleError(f"模型源文件缺失或含链接：{name}")
    fingerprints = {name: measure(source / name) for name in paths}

    dependencies = runtime_versions()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".setfit-package-", dir=output.parent) as temporary:
        staged = Path(temporary) / "bundle"
        for name in sorted(paths):
            path = staged / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, path)
            if measure(path) != fingerprints[name]:
                raise BundleError("模型在打包时发生变化，请在停止训练后重试")
        if len(read_json(encoder / "modules.json")) == 3:
            (staged / "encoder/2_Normalize").mkdir()
        shutil.copyfile(Path(__file__).resolve().parents[1] / "ops/licenses/BGE-LICENSE.txt",
                        staged / "BGE-LICENSE.txt")
        (staged / "labels.json").write_text(
            json.dumps(metadata["classes"], ensure_ascii=False, indent=2), encoding="utf-8",
        )
        (staged / "dependencies.txt").write_text(
            "".join(f"{name}=={required}\n" for name, required in dependencies.items()), encoding="utf-8",
        )
        shutil.copyfile(staged / "dependencies.txt", staged / "requirements.txt")
        shutil.copyfile(Path(__file__).resolve().parents[1] / "src/services/inference_service.py",
                        staged / "inference.py")
        (staged / "example_client.py").write_text(
            '"""Run inside this extracted bundle, or add its folder to sys.path."""\n'
            'from pathlib import Path\nfrom inference import load_bundle\n\n'
            'if __name__ == "__main__":\n'
            '    model = load_bundle(Path(__file__).resolve().parent, device="cpu")\n'
            '    print(model.predict("客户个人电子邮箱，用于售后回访"))\n', encoding="utf-8",
        )
        (staged / "start.bat").write_text(
            '@echo off\r\ncd /d "%~dp0"\r\n'
            'if not defined TAGLOOP_INFERENCE_TOKEN (echo Set TAGLOOP_INFERENCE_TOKEN first. & exit /b 1)\r\n'
            'python inference.py --bundle . --port 4183 --device cpu\r\n', encoding="ascii",
        )
        (staged / "README.md").write_text(
            "# 分级模型推理包\n\n仅从你信任的发布者加载此包。\n"
            f"模型版本 {version}，适用制度 {rule_version}。基础编码器为 {BASE_MODEL}。\n"
            "BGE 的 MIT 授权和归属见 BGE-LICENSE.txt。\n"
            "\n这是独立推理包，不需要原分级台源码。需要 Python 3.12 和 requirements.txt 中的精确依赖。"
            "建议新建虚拟环境，使用发布者验过的轮子或包源安装：`python -m pip install -r requirements.txt`。"
            "torch 的 CUDA 版本需对应 PyTorch 包源；CPU 环境也应使用验过的依赖版本。离线安装要事先准备全部轮子。\n\n"
            "## 在其他 Python 项目调用\n\n将本目录加入模块搜索路径，或将调用脚本放在本目录：\n"
            "```python\nfrom pathlib import Path\nfrom inference import load_bundle\n"
            "model = load_bundle(Path(r'C:/Models/CRM'), device='cpu')\n"
            "result = model.predict('客户个人电子邮箱，用于售后回访')\nprint(result)\n```\n\n"
            "也可运行 `python example_client.py`。返回 label、confidence、margin、abstain；"
            "分数不是实际正确率，abstain 为 true 表示需要人工核对。\n\n"
            "## 通过 HTTP 调用\n\n设置至少 16 字符的 TAGLOOP_INFERENCE_TOKEN，运行：\n"
            "`python inference.py --bundle . --device cpu --port 4183`\n\n"
            "POST http://127.0.0.1:4183/predict，头部 Authorization: Bearer 你的令牌，"
            'JSON 内容为 `{"text":"客户个人电子邮箱，用于售后回访"}`。\n\n'
            "服务只监听本机。它只做等级预测，不包含原工作台的制度检索、业务审核、类别管理或保护措施。"
            "移到其他项目仍需核对适用制度与标签含义，不能据此套用到另一家企业。\n\n"
            "模型和运行脚本的文件指纹见 manifest.json；加载前会校验。包不含训练样本、审核理由和业务数据库。"
            "保留整个目录，不要只复制 head.joblib。\n",
            encoding="utf-8",
        )
        manifest = {
            "format": 1, "version": version, "rule_version": rule_version,
            "base_model": BASE_MODEL, "embedding_dim": EMBEDDING_DIMENSION,
            "dependencies": dependencies,
            "files": {p.relative_to(staged).as_posix(): measure(p)
                      for p in sorted(staged.rglob("*")) if p.is_file()},
        }
        (staged / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        validate_bundle(staged)
        if measure(metadata_path) != metadata_before or any(
            measure(source / name) != expected for name, expected in fingerprints.items()
        ):
            raise BundleError("模型在打包时发生变化，请在停止训练后重试")
        _publish_verified(staged, output)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--rule-version", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        build_bundle(args.source, args.output, version=args.version, rule_version=args.rule_version)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
