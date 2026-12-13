"""Acquire sampled MSRS files from the author's pinned Git revision."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

REVISION = '5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5'
SOURCE = 'https://github.com/Linfeng-Tang/MSRS'
RAW = f'https://raw.githubusercontent.com/Linfeng-Tang/MSRS/{REVISION}/'


def acquire(path, url):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        partial = path.with_suffix(path.suffix+'.part')
        subprocess.run(['curl','-fLsS','--retry','2','--max-time','60','-C','-',
                        url,'-o',str(partial)],check=True)
        partial.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('data/msrs'))
    parser.add_argument('--stride', type=int, default=5)
    args = parser.parse_args()
    root = args.root
    index = root/'git-tree.json'
    acquire(index,f'https://api.github.com/repos/Linfeng-Tang/MSRS/git/trees/{REVISION}?recursive=1')
    tree = json.loads(index.read_text())
    if tree['truncated']:
        raise ValueError('Git tree was truncated')
    blobs = {f['path']: f for f in tree['tree'] if f['type']=='blob'}
    selected = set()
    for split in ('train','test'):
        for phase in ('D','N'):
            names = sorted(Path(p).name for p in blobs
                           if p.startswith(f'{split}/vi/') and p.endswith(phase+'.png'))
            selected.update(f'{split}/{folder}/{name}' for name in names[::args.stride]
                            for folder in ('vi','ir','Segmentation_labels')
                            if f'{split}/{folder}/{name}' in blobs)

    def fetch(name):
        path = root/name
        item = blobs[name]
        acquire(path, RAW+name)
        raw = path.read_bytes()
        git_hash = hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
        if git_hash != item['sha']:
            raise ValueError(f'Git blob checksum mismatch for {name}')

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(fetch,sorted(selected)))
    print(f'Verified {len(selected)} files at {REVISION}')


if __name__ == '__main__':
    main()
