"""Acquire bounded KAIST and VTUAV test windows for local research."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import struct
import time
import zipfile
import zlib

import requests

KAIST = 'https://huggingface.co/datasets/koifisharriet/KAIST-Multispectral-Pedestrian-Benchmark'
KAIST_REVISION = 'e0b3fec736a317101174e1e84d076095eae7be14'
VTUAV_REVISION = '0c3198e110a5b58f3bc83c2abf62c49d4cae9abc'
VTUAV = f'https://huggingface.co/datasets/jz-fan/RefRT/resolve/{VTUAV_REVISION}/origin.zip'
VTUAV_SIZE = 33826500193
SUFFIXES = {'.jpg', '.jpeg', '.png'}


def request(url, *, byte_range=None):
    headers = {}
    if byte_range:
        start, end = byte_range
        headers['Range'] = f'bytes={start}-{end}'
    for attempt in range(3):
        try:
            with requests.get(url, headers=headers, timeout=(8, 30), stream=True) as response:
                response.raise_for_status()
                if byte_range and response.headers.get('Content-Range') != f'bytes {start}-{end}/{VTUAV_SIZE}':
                    raise ValueError('The VTUAV server did not return the exact requested byte range')
                limit = end-start+1 if byte_range else 2*1024**2
                content = response.raw.read(limit+1, decode_content=True)
                if len(content) > limit or (byte_range and len(content) != limit):
                    raise ValueError('Unexpected download length')
                return content
        except (requests.RequestException, OSError) as error:
            if attempt == 2 or (isinstance(error, requests.HTTPError) and error.response.status_code == 404):
                raise
            time.sleep(attempt+1)


class VTUAVArchive(io.RawIOBase):
    offset = 0

    def tell(self):
        return self.offset

    def seek(self, offset, whence=0):
        self.offset = max(0, {0: 0, 1: self.offset, 2: VTUAV_SIZE}[whence] + offset)
        return self.offset

    def read(self, size=-1):
        size = min(size if size >= 0 else VTUAV_SIZE, VTUAV_SIZE-self.offset)
        if size <= 0:
            return b''
        if size > 72*1024**2:
            raise ValueError('Refusing an oversized VTUAV ZIP index read')
        result = self.fetch(self.offset, size)
        self.offset += size
        return result

    @staticmethod
    def fetch(start, size):
        return request(f'{VTUAV}?range_start={start}&range_size={size}',
                       byte_range=(start, start+size-1))


def vtuav_records(root, frames):
    with zipfile.ZipFile(VTUAVArchive()) as archive:
        entries = {item.filename: item for item in archive.infolist()}
    sequences = {}
    for name in entries:
        path = Path(name)
        if path.suffix.lower() in SUFFIXES and path.stem.isdigit() and path.parent.name.lower() == 'rgb' and 'VTUAV/test/' in name:
            ir = next((str(path.parent.with_name(mode) / path.name)
                       for mode in ('ir', 'infrared', 'thermal')
                       if str(path.parent.with_name(mode) / path.name) in entries), None)
            if ir:
                sequences.setdefault(str(path.parent.parent), []).append((int(path.stem), name, ir))
    eligible = [(name, sorted(pairs)) for name, pairs in sorted(sequences.items()) if len(pairs) >= 4*frames]
    if len(eligible) < 4:
        (root / 'zip-index-sample.json').write_text(json.dumps([n for n in entries if 'VTUAV/test/' in n][::100], indent=2))
        raise ValueError(f'Too few matching VTUAV sequences. ZIP prefix: {list(entries)[:12]}')
    records, jobs = [], []
    for k in range(6):
        if k >= len(eligible):
            break
        name, available = eligible[k*len(eligible)//min(6, len(eligible))]
        pairs = []
        for index, rgb, ir in available[:4*frames:4]:
            paths = [root / f'clip-{k:02}' / modality / Path(member).name
                     for modality, member in [('rgb', rgb), ('thermal', ir)]]
            jobs.extend(zip(paths, [rgb, ir]))
            pairs.append(dict(index=index, rgb=str(paths[0]), thermal=str(paths[1]),
                              source_members=[rgb, ir]))
        records.append(dict(clip=name, split='vtuav_refrt_test',
                            source=VTUAV, revision=VTUAV_REVISION, fps=None, radiometric=False, pairs=pairs))

    def download(member):
        entry = entries[member]
        # Extract a member using its local header and verify against the central directory.
        blob = VTUAVArchive.fetch(entry.header_offset, entry.compress_size+1024)
        signature, = struct.unpack_from('<I', blob)
        if signature != 0x04034b50:
            raise ValueError(f'Bad ZIP header for {member}')
        name_size, extra_size = struct.unpack_from('<HH', blob, 26)
        start = 30+name_size+extra_size
        compressed = blob[start:start+entry.compress_size]
        if entry.compress_type == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(compressed, -15)
        elif entry.compress_type == zipfile.ZIP_STORED:
            data = compressed
        else:
            raise ValueError(f'Unsupported ZIP compression for {member}')
        if len(data) != entry.file_size or zlib.crc32(data) != entry.CRC:
            raise ValueError(f'ZIP CRC mismatch for {member}')
        return data

    if sum(entries[member].compress_size+1024 for _, member in jobs) > 512*1024**2:
        raise ValueError('VTUAV frame payload exceeds 512 MiB')
    return records, jobs, download


def kaist_records(root, frames):
    records, jobs = [], []
    for set_id in ('06', '07', '08', '09', '10', '11'):
        clip = f'set{set_id}_V000'
        pairs = []
        for index in range(19, 20*frames, 20):
            paths = []
            for mode in ('visible', 'lwir'):
                name = f'{clip}_I{index:05}_{mode}.png'
                path = root / clip / mode / name
                jobs.append((path, f'kaist_test/kaist_test_{mode}/{name}'))
                paths.append(str(path))
            pairs.append(dict(index=index, rgb=paths[0], thermal=paths[1]))
        records.append(dict(clip=clip, split='kaist_official_test_1hz_mirror',
                            source=KAIST, revision=KAIST_REVISION,
                            fps=20, radiometric=False, pairs=pairs))
    return records, jobs, lambda name: request(f'{KAIST}/resolve/{KAIST_REVISION}/{name}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=['vtuav', 'kaist'])
    parser.add_argument('--frames', type=int, choices=range(8,31), default=16)
    args = parser.parse_args()
    root = Path('data') / f'{args.dataset}-temporal'
    root.mkdir(parents=True, exist_ok=True)
    records, jobs, download = {'vtuav': vtuav_records, 'kaist': kaist_records}[args.dataset](root, args.frames)

    def save(job):
        path, member = job
        if not path.is_file():
            data = download(member)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix('.partial')
            temporary.write_bytes(data)
            temporary.replace(path)
        return path.stat().st_size

    with ThreadPoolExecutor(max_workers=10) as pool:
        total = sum(pool.map(save, jobs))
    manifest = root / f'windows-{args.frames}.json'
    manifest.write_text(json.dumps(records, indent=2)+'\n')
    print(f'{manifest}: {len(records)} sequences, {len(jobs)//2} pairs, {total} bytes on disk')


if __name__ == '__main__':
    main()
