"""Validate v0.10.0 model files and recover the two inputs to ESP-IDF."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

SHA256 = {
    "210000.bin": "91b91abcf77cd749abd8e3d938507a78d1154f08dc7fc199427d9af99b1e3b9a",
    "230000.bin": "06fe662350403c047178eb477757870fe9d5554b9516735857d616a136921fd7",
    "290000.bin": "94d5dbe77ae34fbed5d1fe3264192a42ebe592a2a2bf0b17b734111b6f6e9191",
    "399000.bin": "8d2fbabcf8b4f37c0ec37ea5efbdefae260598c873940cb87a109dd1569bff14",
    "3e0000.bin": "3c3bcece2cc3d3e9a890f0ac54a58de144e7b4a8b65451c0ae0ba3e4b158232c",
    "410000.bin": "faa21ad0ad62caa7caddd94f6331408bb31c545d54250ab3da51c03f28523fa6",
    "9b0000.bin": "2398cbb6ffcc97b907aeba3ac730dbe238cabee033800c902a7fe4f15382e9f8",
    "a10000.bin": "92655fbc37e279952aacf0f9b8e554482816688d1b1441e487bba74c84f5f1bb",
    "a50000.bin": "74c9e58d4b6cd9cd8bb3f03272ba760c693f608c2b952545e50f53b85e8503f4",
    "build-inputs/c105.bin": "f06b0faa7a1b6501c39fc261b2aad9fdb0a5d72d625cc1c8897e87b941fd29c0",
    "e10000.bin": "88c3f588c085285d67afee744fe8208032c421ee987fbebd266ad87dbe67f4cd",
    "e3b000.bin": "36be9ddebaa59ceab3c06b3a3f549374ce631e62b4c851667b31c7e38d904c56",
    "ea0000.bin": "03b88869bf5264b135b51decd45bcc3a3a340b7e7bf622a54037b7c141fdfea9",
    "model.bin": "92abdd71cea3bde740b824a12031cdb3cdd0b9ff7e4a1b4edbac8ef30cf4672a",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="StackChan K151 v0.10.0 release ZIP")
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        # Only read named model files. Never extract arbitrary archive members.
        parts = {}
        for name, expected in SHA256.items():
            if archive.getinfo(name).file_size > 0x800000:
                parser.error(f"Unexpected size for {name}")
            data = archive.read(name)
            if hashlib.sha256(data).hexdigest() != expected:
                parser.error(f"Wrong model in {name}. Use the v0.10.0 ZIP.")
            parts[name] = data
    asr = b"".join(parts[n + ".bin"] for n in ("410000", "ea0000", "a50000", "3e0000"))
    if hashlib.sha256(asr).hexdigest() != "6df2da097e46be9325113567fcc9006960184fe6e1936afb2997c5f4e40ab7a7":
        parser.error("ASR reconstruction failed")
    folder = Path(__file__).resolve().parent / "models"
    folder.mkdir(exist_ok=True)
    (folder / "asr.bin").write_bytes(asr)
    (folder / "c105.bin").write_bytes(parts["build-inputs/c105.bin"])
    print("Verified v0.10.0 model files. Build inputs are in", folder)


if __name__ == "__main__":
    main()
