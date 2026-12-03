"""Back up or restore a TagLoop database to a new SQLite file."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory


def _check_database(connection: sqlite3.Connection) -> None:
    tables = {row[0] for row in connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'"
    )}
    if not {"records", "settings", "review_events", "asset_batches"}.issubset(tables):
        raise ValueError("这份文件缺少分级台数据库表。")
    if connection.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
        raise ValueError("数据库完整性检查失败。")


def copy_database(source: Path, output: Path) -> None:
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"目标文件已经存在，请换一个新路径：{output}")
    if not source.is_file():
        raise FileNotFoundError(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(prefix=".tagloop-backup-", dir=output.parent) as temp:
            staged = Path(temp) / "snapshot.sqlite3"
            with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src:
                _check_database(src)
                with closing(sqlite3.connect(staged)) as snapshot:
                    src.backup(snapshot)
                    _check_database(snapshot)
            # Publish a complete file atomically without replacing another backup.
            os.link(staged, output)
    except sqlite3.Error as exc:
        raise ValueError("无法核对或复制这份 SQLite 数据库。") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("backup", "restore"))
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        copy_database(args.source, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps({"action": args.action, "database": str(args.output.resolve())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
