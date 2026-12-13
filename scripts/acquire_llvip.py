"""Read selected registered LLVIP ZIP members via anonymous HTTP ranges."""
import argparse
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
import zipfile
import zlib

import requests

URL = ('https://drive.usercontent.google.com/download'
       '?id=1VTlT3Y7e1h-Zsne4zahjx5q0TK2ClMVv&export=download&confirm=t')
SIZE = 4003858172
ROOT = Path('data/llvip')


def get_range(start, size):
    end = min(SIZE,start+size)-1
    response = requests.get(URL,params={'range_start':start},
                            headers={'Range':f'bytes={start}-{end}'},timeout=35,stream=True)
    with response:
        if response.status_code != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{SIZE}':
            raise IOError(f'Expected HTTP 206 range {start}-{end}, got {response.status_code}')
        return response.content


class RangeReader(io.RawIOBase):
    def __init__(self):
        self.offset = 0

    def tell(self):
        return self.offset

    def seek(self, offset, whence=os.SEEK_SET):
        base = {os.SEEK_SET:0,os.SEEK_CUR:self.offset,os.SEEK_END:SIZE}[whence]
        self.offset = base+offset
        return self.offset

    def read(self, size=-1):
        size = SIZE-self.offset if size < 0 else min(size,SIZE-self.offset)
        if size <= 0:
            return b''
        data = get_range(self.offset,size)
        self.offset += len(data)
        return data


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--split',choices=['train','test'],default='test')
    parser.add_argument('--limit',type=int,default=48)
    args=parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(RangeReader()) as archive:
        entries = {item.filename:item for item in archive.infolist()}
    names = sorted(p for p in entries if p.startswith(f'LLVIP/visible/{args.split}/') and p.endswith('.jpg'))
    if not names:
        raise ValueError('Official visible split directory empty')
    selected = names[::max(1,len(names)//args.limit)][:args.limit]

    def fetch(name):
        item = entries[name]
        path = ROOT/Path(name).relative_to('LLVIP')
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and zlib.crc32(path.read_bytes()) == item.CRC:
            return str(path)
        blob = get_range(item.header_offset,item.compress_size+512)
        signature, = struct.unpack_from('<I',blob)
        if signature != 0x04034b50:
            raise ValueError(f'Bad local ZIP header at {name}')
        n, m = struct.unpack_from('<HH',blob,26)
        start = 30+n+m
        compressed = blob[start:start+item.compress_size]
        if item.compress_type not in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED):
            raise ValueError(f'Unsupported compression at {name}')
        raw = compressed if item.compress_type == zipfile.ZIP_STORED else zlib.decompress(compressed,-15)
        if len(raw)!=item.file_size or zlib.crc32(raw)!=item.CRC:
            raise ValueError(f'Failed ZIP CRC at {name}')
        path.write_bytes(raw)
        return str(path)

    def pair(name):
        stem = Path(name).stem
        return dict(id=stem,rgb=fetch(name), ir=fetch(name.replace('/visible/','/infrared/')),
                    label=fetch(f'LLVIP/Annotations/{stem}.xml'))

    with ThreadPoolExecutor(max_workers=12) as pool:
        records = list(pool.map(pair,selected))
    index = 'index.json' if args.split=='test' else 'train-index.json'
    (ROOT/index).write_text(json.dumps(records,indent=2)+'\n')
    print(f'CRC-verified {len(records)} pairs and annotations from official ZIP')


if __name__=='__main__':
    main()
