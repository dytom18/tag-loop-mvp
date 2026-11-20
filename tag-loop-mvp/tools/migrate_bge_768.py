"""Rebuild legacy SetFit domains with the unified 768-dimensional encoder."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.services.bge_service import (
    BASE_MODEL,
    EMBEDDING_DIMENSION,
    metadata_is_compatible,
)


MODEL_ROOT = ROOT / "models" / "setfit"


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _request(base_url: str, path: str, payload: dict | None = None) -> dict:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}{path}",
        data=data,
        headers=headers,
        method="POST" if payload is not None else "GET",
    )
    with urllib.request.urlopen(request, timeout=1800) as response:
        return json.loads(response.read().decode("utf-8"))


def migrate(base_url: str, backup_root: Path) -> list[dict]:
    health = _request(base_url, "/health")
    if int(health.get("embedding_dim") or 0) != EMBEDDING_DIMENSION:
        raise RuntimeError(
            f"BGE service must expose {EMBEDDING_DIMENSION} dimensions, "
            f"got {health.get('embedding_dim')}"
        )

    backup_root.mkdir(parents=True, exist_ok=True)
    migrated = []
    for metadata_path in sorted(MODEL_ROOT.glob("*/metadata.json")):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_is_compatible(
            metadata,
            BASE_MODEL,
            EMBEDDING_DIMENSION,
        ):
            migrated.append(
                {
                    "domain": metadata.get("domain"),
                    "status": "already_unified",
                }
            )
            continue

        samples_path = metadata_path.parent / "samples.json"
        samples = (
            json.loads(samples_path.read_text(encoding="utf-8"))
            if samples_path.exists()
            else []
        )
        if not samples:
            raise RuntimeError(
                f"Legacy domain has no replay samples: {metadata_path.parent}"
            )

        stamp = _timestamp()
        backup_path = backup_root / f"{metadata_path.parent.name}-{stamp}"
        shutil.move(str(metadata_path.parent), str(backup_path))
        try:
            result = _request(
                base_url,
                "/fit",
                {
                    "domain": metadata["domain"],
                    "samples": samples,
                    "num_epochs": 1,
                    "batch_size": 8,
                    "max_length": 256,
                },
            )["result"]
        except Exception:
            failed_path = backup_root / f"{metadata_path.parent.name}-failed-{stamp}"
            current_root = MODEL_ROOT / metadata_path.parent.name
            if current_root.exists():
                shutil.move(str(current_root), str(failed_path))
            shutil.move(str(backup_path), str(current_root))
            raise

        migrated.append(
            {
                "domain": metadata["domain"],
                "status": "migrated",
                "samples": len(samples),
                "backup": str(backup_path),
                "embedding_dim": result.get("embedding_dim"),
            }
        )
    return migrated


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:4182")
    parser.add_argument(
        "--backup-root",
        type=Path,
        default=ROOT / "models" / "setfit-legacy-512",
    )
    args = parser.parse_args()
    result = migrate(args.url, args.backup_root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
