"""Build and verify the source-only Windows pilot ZIP."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import stat
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "RELEASE-MANIFEST.json"
VERSION_PATTERN = r"[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?"
RELEASE_FORMAT = 3
# Keep the previous Vue inventory fixed so its existing archives can be verified.
LEGACY_VUE_FILES = """
README.md
start.bat
stop.bat
docs/分级台使用说明.md
docs/企业原表导入.md
docs/怎么训练模型.md
docs/交付与验收.md
docs/enterprise-demo/技术架构图.png
docs/enterprise-demo/演示讲稿.md
examples/seed/sample_training.json
examples/seed/sample_records.json
examples/seed/sample_long_training.json
examples/seed/sample_long_records.json
examples/manual_20261116/README.md
examples/manual_20261116/manifest.json
examples/manual_20261116/knowledge_docs.json
examples/manual_20261116/training.csv
examples/manual_20261116/review.csv
examples/manual_20261116/spot_check_20.csv
examples/retail-crm-demo/README.md
examples/retail-crm-demo/01-分级制度.txt
examples/retail-crm-demo/02-企业规则.csv
examples/retail-crm-demo/03-第一期资产清单.csv
examples/retail-crm-demo/04-第二期资产清单.csv
examples/retail-crm-demo/05-第一期已发布台账.csv
examples/retail-crm-demo/06-第二期已发布台账.csv
examples/retail-crm-demo/07-企业原表导入示例.xlsx
ops/install_pilot.ps1
ops/licenses/BGE-LICENSE.txt
ops/start.ps1
ops/stop.ps1
ops/service_stop.ps1
ops/start_bge.ps1
ops/stop_bge.ps1
ops/start_milvus_lite.ps1
ops/stop_milvus_lite.ps1
ops/start_milvus.ps1
ops/stop_milvus.ps1
ops/setup_milvus.ps1
ops/docker-compose.milvus.yml
ops/setup_bge.ps1
ops/setup_reason_model.ps1
ops/requirements/requirements-pilot.lock
ops/requirements/requirements.txt
ops/requirements/requirements-bge.txt
ops/requirements/requirements-milvus.txt
src/__init__.py
src/app.py
src/asset_governance.py
src/bge_adapter.py
src/sensitive_rules.py
src/fusion.py
src/human_tuning_experiment.py
src/local_engine.py
src/neural_learning.py
src/online_learning.py
src/reason_client.py
src/reason_learning.py
src/retrieval.py
src/table_import.py
src/services/__init__.py
src/services/bge_service.py
src/services/bm25_service.py
src/services/inference_service.py
src/services/milvus_service.py
frontend/dist/assets/app.js
frontend/dist/assets/index.css
frontend/dist/index.html
frontend/README.md
frontend/index.html
frontend/package-lock.json
frontend/package.json
frontend/src/App.vue
frontend/src/api/client.js
frontend/src/components/BgeServiceStart.vue
frontend/src/components/ImportPreviewDialog.vue
frontend/src/components/RecordEvidence.vue
frontend/src/components/ReviewDetail.vue
frontend/src/components/ReviewQueue.vue
frontend/src/composables/useReview.js
frontend/src/composables/useTableImport.js
frontend/src/main.js
frontend/src/stores/workspace.js
frontend/src/styles.css
frontend/src/views/HomeView.vue
frontend/src/views/KnowledgeView.vue
frontend/src/views/ReviewView.vue
frontend/src/views/RulesView.vue
frontend/vite.config.js
tools/serve_frontend.py
tools/build_pilot_release.py
tools/crm_release_smoke.py
tools/evaluate_model_release.py
tools/package_setfit.py
tools/pilot_backup.py
tools/manual_test_kit.py
tools/migrate_bge_768.py
""".split()

# Historical static UI inventories shipped before the Vue migration.
LEGACY_STATIC_FILES = ({path for path in LEGACY_VUE_FILES if not path.startswith('frontend/')} - {
    'docs/企业原表导入.md', 'examples/retail-crm-demo/07-企业原表导入示例.xlsx',
    'src/table_import.py', 'tools/serve_frontend.py',
}) | {'static/app.js', 'static/index.html', 'static/styles.css'}
LEGACY_UIE_FILES = (LEGACY_STATIC_FILES - {'src/sensitive_rules.py'}) | {
    'ops/requirements/requirements-uie.txt', 'ops/setup_uie.ps1',
    'src/entity_extractor.py', 'tools/download_uie_model.py',
}

# Keep the pre-FastAPI inventory fixed for verification of format 2 archives.
LEGACY_V2_FILES = LEGACY_VUE_FILES + """
docs/工程结构与修改验证.md
docs/完整版免安装包验收记录.md
docs/验收记录/2026-12-03-CRM与千问对比/dataset.json
docs/验收记录/2026-12-03-CRM与千问对比/measurements.json
docs/验收记录/2026-12-03-CRM与千问对比/qwen-prompts.json
docs/验收记录/2026-12-03-CRM与千问对比/summary.json
docs/验收记录/2026-12-03-CRM与千问对比/verification.json
docs/验收记录/2026-12-03-CRM与千问对比/对比说明.txt
docs/验收记录/2026-12-03-CRM与千问对比/逐条结果.csv
frontend/src/views/ClassificationView.vue
frontend/src/views/TrainingView.vue
src/background_tasks.py
src/model_export.py
src/reason_export.py
""".split()

# List each distributable file so operator data cannot follow a directory copy.
FASTAPI_FILES = LEGACY_V2_FILES + ["src/http_support.py"]
EXPERIMENT_FILES = FASTAPI_FILES + ["frontend/src/views/EnterpriseExperimentView.vue"]
INVESTIGATION_FILES = EXPERIMENT_FILES + [
    "src/investigation.py", "src/services/tool_planner.py",
    "frontend/src/components/InvestigationPanel.vue",
    "frontend/src/components/Icon.vue", "frontend/src/components/UploadArt.vue",
]
EVIDENCE_FILES = INVESTIGATION_FILES + ["src/investigation_evidence.py"]
INVENTORY_FILES = EVIDENCE_FILES + [
    "src/field_inventory.py", "frontend/src/components/FieldInventory.vue",
    "examples/retail-crm-demo/08-数据库字段清单示例.xlsx",
]
AGENT_FILES = INVENTORY_FILES + ["src/batch_agent.py", "frontend/src/components/BatchAgent.vue"]
FILES = AGENT_FILES + ["src/investigation_graph.py"]


def _info(data: bytes) -> dict:
    return {"bytes": len(data), "sha256": sha256(data).hexdigest()}


def _write(archive: ZipFile, path: str, data: bytes) -> None:
    member = ZipInfo(path)
    member.compress_type = ZIP_DEFLATED
    archive.writestr(member, data)


def _manifest(data: dict) -> dict:
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("version"), str)
        or not re.fullmatch(VERSION_PATTERN, data["version"])
        or not isinstance(data.get("files"), dict)
    ):
        raise ValueError("Invalid release inventory or version")
    names = set(data["files"])
    release_format = data.get("format")
    if release_format == RELEASE_FORMAT and names in (
        set(FILES), set(AGENT_FILES), set(INVENTORY_FILES), set(EVIDENCE_FILES),
        set(INVESTIGATION_FILES), set(EXPERIMENT_FILES), set(FASTAPI_FILES)
    ):
        return data
    if release_format == 2 and names == set(LEGACY_V2_FILES):
        return data
    if release_format == 1 and names in (set(LEGACY_VUE_FILES), LEGACY_STATIC_FILES, LEGACY_UIE_FILES):
        return data
    raise ValueError("Invalid release inventory or version")


def _read_file(root: Path, rel: str) -> bytes:
    path = root / rel
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"Missing or linked release source: {rel}")
    return path.read_bytes()


def build_release(source: Path, output: Path, version: str) -> dict:
    if not re.fullmatch(VERSION_PATTERN, version):
        raise ValueError("Specify a release version such as 0.1.0-pilot.1")
    if output.exists():
        raise FileExistsError(output)
    root = source.resolve()
    payload = {path: _read_file(root, path) for path in sorted(FILES)}
    manifest = {"format": RELEASE_FORMAT, "version": version, "files": {k: _info(v) for k, v in payload.items()}}
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for path, data in payload.items():
            _write(archive, path, data)
        _write(archive, MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(buffer.getbuffer())
    return manifest


def verify_archive(path: Path) -> dict:
    with ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or MANIFEST not in names:
            raise ValueError("ZIP inventory does not match the release allowlist")
        if any(stat.S_ISLNK(info.external_attr >> 16) for info in archive.infolist()):
            raise ValueError("ZIP inventory contains a link")
        manifest = _manifest(json.loads(archive.read(MANIFEST)))
        if set(names) != {*manifest["files"], MANIFEST}:
            raise ValueError("ZIP inventory does not match the release allowlist")
        for name, expected in manifest["files"].items():
            if _info(archive.read(name)) != expected:
                raise ValueError(f"Integrity check failed: {name}")
        return manifest


def verify_source(archive: Path, source: Path) -> dict:
    """Check that an intact archive also carries the currently reviewed sources."""
    manifest = verify_archive(archive)
    if manifest["format"] != RELEASE_FORMAT:
        raise ValueError("ZIP has an older release inventory; build a new archive to compare current source")
    root = source.resolve()
    for name, expected in manifest["files"].items():
        if _info(_read_file(root, name)) != expected:
            raise ValueError(f"Release differs from current source: {name}")
    return manifest


def verify_directory(directory: Path) -> dict:
    root = directory.resolve()
    manifest = _manifest(json.loads(_read_file(root, MANIFEST)))
    for name, expected in manifest["files"].items():
        if _info(_read_file(root, name)) != expected:
            raise ValueError(f"Integrity check failed: {name}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path)
    action.add_argument("--verify", type=Path)
    action.add_argument("--verify-dir", type=Path)
    parser.add_argument("--version")
    parser.add_argument("--check-source", action="store_true",
                        help="with --verify, compare the ZIP with the current source tree")
    args = parser.parse_args()
    if args.check_source and not args.verify:
        parser.error("--check-source requires --verify")
    try:
        if args.verify:
            result = verify_source(args.verify, ROOT) if args.check_source else verify_archive(args.verify)
        elif args.verify_dir:
            result = verify_directory(args.verify_dir)
        else:
            if not args.version:
                parser.error("--output requires --version")
            result = build_release(ROOT, args.output, args.version)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps({"version": result["version"], "files": len(result["files"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
