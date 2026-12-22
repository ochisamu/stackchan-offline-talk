"""Stage a K151 v0.4.0 upgrade and recovery files locally. No serial or flash access."""
import argparse
from hashlib import sha256
from pathlib import Path
import struct
import zlib

APP = 'stackchan_offline_voice.bin'
LEX = '833000.bin'
BASE_ASR = 'ralomi_w16a16_stream100.espdl'
TABLE = 'partition-table.bin'
COMMON = {0x210000: '210000.bin', 0x9b0000: '9b0000.bin', 0xb10000: 'model.bin'}
HASHES = {
    TABLE: 'fae3b9d8092c133cdd8e7e7f0d64979823a62d30d2d77681db1d1b9a26dfb86c',
    LEX: '3abfb7b5e4fcec0fc4b0f5055d430648adff91acd0a0bab6438ed2608d0c8934',
    BASE_ASR: '80db75b2ed89e74948eeac0259919ea5a49cd684d5f14c7c94d5aee5a0c4323c',
    '210000.bin': 'da208e9225638b76d7bdc5056d11d458ac6b14eb6b503d11599ce79047740392',
    '9b0000.bin': 'fca790197b27c8ca6ae9df888d1e93933febafb00314cf4a83e9dbe07cbd0e34',
    'model.bin': 'ff6c4c0c39f943d1fbd782f4acc329ae38ee9f558a1975768ba014af38f9aed7',
}


def require(ok, name):
    if not ok:
        raise ValueError(name)


def stage(folder, regions):
    # Model ranges share partitions with other data. Check actual erase sectors.
    ranges = []
    for start, limit, data in regions:
        end = start + ((len(data) + 4095) & ~4095)
        require(start % 4096 == 0 and start < end <= limit <= 0x1000000, hex(start))
        require(not ranges or start >= ranges[-1][1], 'overlap')
        ranges.append((start, end))
    folder.mkdir(parents=True, exist_ok=False)
    with (folder/'SHA256SUMS').open('w') as sums, (folder/'segments.txt').open('w') as plan:
        for start, _, data in regions:
            name = f'{start:06x}.bin'
            (folder/name).write_bytes(data)
            print(sha256(data).hexdigest(), name, sep='  ', file=sums)
            print(hex(start), name, file=plan)
    return ranges


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ['build', 'asr', 'base', 'out']:
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--old-app', type=Path)
    p.add_argument('--backup', type=Path, help='optional fresh 16 MiB local flash dump')
    a = p.parse_args()
    base = {name: (a.base/name).read_bytes() for name in HASHES}
    for name, data in base.items():
        require(sha256(data).hexdigest() == HASHES[name], name)
    require((a.build/'partition_table'/TABLE).read_bytes() == base[TABLE], TABLE)
    app = (a.build/APP).read_bytes()
    old = (a.old_app or a.base/APP).read_bytes()
    for data in [app, old]:
        require(data[:1] == b'\xe9' and data[12:14] == b'\x09\x00', 'ESP32-S3 app')
    require(any(v in app[:512] for v in (b'0.4.0-asr6', b'0.5.0-asr6')), 'ASR6 app')
    model = a.asr.read_bytes()
    require(len(model) == 5518576 and struct.unpack_from('<4s4I', model) ==
            (b'CHB1', 0, 5518544, 5518544, 0xf07466fb) and
            zlib.crc32(model[32:]) == 0xf07466fb and
            struct.unpack_from('<4sI', model, 32) == (b'CHAS', 2), 'ASR6 weights')
    if a.backup:
        dump = a.backup.read_bytes()
        require(len(dump) == 0x1000000, '16 MiB backup')
        for start, name in {0x8000: TABLE, **COMMON}.items():
            require(dump[start:start+len(base[name])] == base[name], 'backup mismatch '+name)
    a.out.mkdir(parents=True, exist_ok=False)
    ranges = stage(a.out/'asr6', [(0x10000, 0x210000, app), (0x410000, 0x9b0000, model),
                                   (0xe10000, 0x1000000, base[LEX])])
    stage(a.out/'ralomi', [(0x10000, 0x210000, old), (0x410000, 0x833000, base[BASE_ASR]),
                            (0x833000, 0x910000, base[LEX])])
    if a.backup:
        # Revert every sector erased by the experiment, including unused tails.
        stage(a.out/'restore-sectors', [(i, j, dump[i:j]) for i, j in ranges])
    print('K151 local files only', a.out)


if __name__ == '__main__':
    main()
