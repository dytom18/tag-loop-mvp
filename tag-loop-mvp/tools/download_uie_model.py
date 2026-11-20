"""Download the uie-tiny model assets used by entity_extractor.py."""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TARGET = (
    ROOT
    / ".paddlenlp_home"
    / "taskflow"
    / "information_extraction"
    / "uie-tiny"
)
BASE = "https://bj.bcebos.com/paddlenlp/taskflow/information_extraction"
FILES = {
    "model_state.pdparams": f"{BASE}/uie_medium_v1.1/model_state.pdparams",
    "config.json": f"{BASE}/uie_medium/config.json",
    "vocab.txt": f"{BASE}/uie_base/vocab.txt",
    "special_tokens_map.json": f"{BASE}/uie_base/special_tokens_map.json",
    "tokenizer_config.json": f"{BASE}/uie_base/tokenizer_config.json",
}


def download(url: str, target: Path) -> None:
    if target.exists() and target.stat().st_size > 0:
        print(f"exists: {target.name}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    print(f"download: {target.name}")
    with urllib.request.urlopen(url, timeout=120) as response:
        total = int(response.headers.get("Content-Length") or 0)
        received = 0
        with temporary.open("wb") as output:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                output.write(block)
                received += len(block)
                if total:
                    print(
                        f"\r  {received / total:6.1%}",
                        end="",
                        flush=True,
                    )
    temporary.replace(target)
    print()


def main() -> int:
    for filename, url in FILES.items():
        download(url, TARGET / filename)
    print(f"UIE model ready: {TARGET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
