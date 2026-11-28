"""Fetch pinned JMicro research assets into ignored cache, preserving notices."""
import hashlib
from pathlib import Path
import urllib.request

REPO = "japanese-data-analyze/JMicro-10M-chat-research-20261018"
REVISION = "c0f963dbce4dbd658ad0004246708b17172e76ae"
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / ".cache/jmicro"
BASE = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"
# This pinned commit updated the README after creating its archive manifest.
# Keep the actual pinned document hash explicit; weight/code checks stay strict.
DOCUMENT_HASHES = {"README.md": "7e052381aa2a1b6b0332d894cc897e8684d51c38cbb9618c3a21ff34963538ce"}

def fetch(name):
    target = DEST / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with urllib.request.urlopen(BASE + name, timeout=120) as response:
            target.write_bytes(response.read())
    return target

def main():
    sums = fetch("SHA256SUMS").read_text()
    count = 0
    for line in sums.splitlines():
        checksum, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        if name not in ("README.md", "LICENSE", "NOTICE", "inspect_model.py",
                        "model.safetensors", "jmicro_config.json", "provenance.json") \
                and not name.startswith(("src/", "tokenizer/")):
            continue
        # The remote manifest may name files, never paths outside this cache.
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Unsafe upstream manifest path")
        path = fetch(name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != DOCUMENT_HASHES.get(name, checksum):
            raise ValueError(f"Invalid downloaded asset: {name}")
        count += 1
    print(f"Verified {count} assets from {REPO}@{REVISION}")

if __name__ == "__main__":
    main()
