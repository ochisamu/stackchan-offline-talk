"""Fetch a pinned Ralomi release into the ignored cache; never fetch board firmware."""
import hashlib
import json
from pathlib import Path
import urllib.request

REVISION = "2f9f750bea1009a6766b93a1e03318213245a2f6"
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / ".cache/ralomi"
BASE = f"https://huggingface.co/ayousanz/ralomi/resolve/{REVISION}/"

def fetch(name, expected=None):
    dest = DEST / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with urllib.request.urlopen(BASE + name, timeout=120) as response:
            data = response.read()
        if expected and (len(data) != expected["bytes"] or
                         hashlib.sha256(data).hexdigest() != expected["SHA256"]):
            raise ValueError(f"Invalid download: {name}")
        dest.write_bytes(data)
    data = dest.read_bytes()
    if expected and (len(data) != expected["bytes"] or
                     hashlib.sha256(data).hexdigest() != expected["SHA256"]):
        raise ValueError(f"Invalid cached file: {name}")
    return data

def main():
    metadata = json.loads(fetch("release_metadata.json"))
    files = ["LICENSE", "NOTICE", "README.md",
             "esp32s3/README.md", "esp32s3/ralomi_w16a16_stream100.espdl",
             "esp32s3/firmware/main/features.cpp",
             "esp32s3/firmware/main/features.h",
             "esp32s3/firmware/main/vocabulary.inc"]
    for name in files:
        fetch(name, metadata["files"][name])
        print("verified", name)
    print("revision", REVISION)

if __name__ == "__main__":
    main()
