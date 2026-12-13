"""List or extract selected public ZIP members via strictly verified byte ranges."""
import argparse
import io
import json
from pathlib import Path
import re
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

import requests

from src.records import digest, dump


class RemoteZip(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.position = 0
        probe = self.fetch(0, 0)
        if len(probe) != 1:
            raise ValueError('Expected one-byte archive probe')

    def fetch(self, start, end):
        for attempt in range(4):
            try:
                return self._fetch(start, end)
            except (OSError, requests.RequestException):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)

    def _fetch(self, start, end):
        with requests.get(self.url, headers={'Range': f'bytes={start}-{end}',
                                              'Accept-Encoding': 'identity'},
                          stream=True, timeout=(15, 120)) as response:
            m = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',
                             response.headers.get('Content-Range', ''))
            if response.status_code != 206 or not m or tuple(map(int, m.groups()[:2])) != (start, end):
                raise OSError(f'Server did not return exact range {start}-{end}: HTTP {response.status_code}')
            self.size = int(m[3])
            data = response.raw.read(end-start+2)
            if len(data) != end-start+1:
                raise OSError('Incorrect HTTP range length')
            return data

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def tell(self):
        return self.position

    def read(self, count=-1):
        end = self.size if count < 0 else min(self.size, self.position+count)
        if end <= self.position:
            return b''
        result = self.fetch(self.position, end-1)
        self.position = end
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('url')
    p.add_argument('output', type=Path)
    p.add_argument('--select', action='append', default=[])
    p.add_argument('--budget-mib', type=int, default=1500)
    p.add_argument('--first-fff', action='store_true',
                   help='Fetch and decode the first complete FFF frame only; no whole-member CRC')
    a = p.parse_args()
    a.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    archive = RemoteZip(a.url)
    with zipfile.ZipFile(archive) as z:
        members = [i for i in z.infolist() if not i.is_dir()]
    dump(a.output/'members.json', [dict(name=i.filename, size=i.file_size, compressed=i.compress_size,
                                        offset=i.header_offset, crc32=f'{i.CRC:08x}') for i in members])
    print(f'{len(members)} members in {archive.size} bytes', flush=True)
    selected = [i for i in members if any(re.search(pat, i.filename) for pat in a.select)]
    if a.select and not selected:
        raise ValueError('No ZIP members match selection')
    if sum(2**20 if a.first_fff else i.compress_size+8192 for i in selected) > a.budget_mib*2**20:
        raise ValueError('Selection exceeds archive download budget')

    def extract(i):
        name = Path(i.filename).name
        output = a.output/name
        if output.exists():
            raise FileExistsError(output)
        stop = min(archive.size, i.header_offset+(2**20 if a.first_fff else i.compress_size+8192))
        chunk = 12*2**20
        data = b''.join(archive.fetch(start, min(stop,start+chunk)-1)
                        for start in range(i.header_offset, stop, chunk))
        if data[:4] != b'PK\x03\x04':
            raise ValueError('Invalid local ZIP header')
        start = 30 + sum(struct.unpack_from('<HH', data, 26))
        packed = data[start:start+i.compress_size]
        if a.first_fff:
            if i.compress_type != zipfile.ZIP_DEFLATED:
                raise ValueError('FFF prefix acquisition expects ZIP deflate')
            raw = zlib.decompressobj(-15).decompress(packed)
            end = raw.find(b'FFF\0', 4)
            if not raw.startswith(b'FFF\0') or end < 100_000:
                raise ValueError(f'Incomplete FFF frame: {i.filename}')
            payload = raw[:end]
        elif i.compress_type == zipfile.ZIP_DEFLATED:
            payload = zlib.decompress(packed, -15)
        elif i.compress_type == zipfile.ZIP_STORED:
            payload = packed
        else:
            raise ValueError(f'Unsupported compression {i.compress_type}')
        if not a.first_fff and (len(payload) != i.file_size or zlib.crc32(payload) != i.CRC):
            raise ValueError(f'ZIP member failed length or CRC check: {i.filename}')
        temp = output.with_suffix(output.suffix+'.partial')
        temp.write_bytes(payload)
        temp.replace(output)
        print(name, flush=True)
        return dict(member=i.filename, path=str(output), sha256=digest(output),
                    whole_member_crc32=None if a.first_fff else f'{i.CRC:08x}')

    if selected:
        if len({Path(i.filename).name for i in selected}) != len(selected):
            raise ValueError('Duplicate selected output filenames')
        with ThreadPoolExecutor(max_workers=3) as pool:
            result = list(pool.map(extract, selected))
        dump(a.output/'download.json', dict(url=a.url, members=result))


if __name__ == '__main__':
    main()
