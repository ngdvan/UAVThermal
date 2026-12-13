"""Download required files at a pinned public Hub revision and validate LFS SHA-256."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import shutil
from pathlib import Path
import subprocess

import requests


def range_download(url, partial, size):
    start = partial.stat().st_size if partial.exists() else 0
    ranges = [(left,min(left+256*1024**2,size)-1) for left in range(start,size,256*1024**2)]

    def piece(bounds):
        left,right = bounds
        path = partial.with_suffix(f'.range-{left}')
        offset = path.stat().st_size if path.exists() else 0
        if offset == right-left+1:
            return path
        with requests.get(url,params={'range_start':left},headers={'Range':f'bytes={left+offset}-{right}'},
                          stream=True,timeout=60) as response:
            if response.status_code != 206 or response.headers.get('Content-Range') != f'bytes {left+offset}-{right}/{size}':
                raise IOError(f'Unexpected response for byte range {left+offset}-{right}: {response.status_code}')
            with path.open('ab') as stream:
                for block in response.iter_content(1024**2):
                    stream.write(block)
        if path.stat().st_size != right-left+1:
            raise IOError(f'Incomplete range {left}-{right}')
        return path

    with ThreadPoolExecutor(max_workers=8) as workers:
        files = list(workers.map(piece,ranges))
    with partial.open('ab') as combined:
        for path in files:
            with path.open('rb') as stream:
                shutil.copyfileobj(stream,combined)
            path.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('repo')
    parser.add_argument('revision')
    parser.add_argument('directory',type=Path)
    parser.add_argument('files',nargs='+')
    parser.add_argument('--parallel-large',action='store_true')
    args = parser.parse_args()
    endpoint = f'https://huggingface.co/api/models/{args.repo}/revision/{args.revision}'
    response = requests.get(endpoint,params={'blobs':'true'},timeout=30)
    response.raise_for_status()
    data = response.json()
    if data.get('gated') or data['sha']!=args.revision:
        raise ValueError('Expected a pinned, ungated checkpoint')
    metadata = {item['rfilename']:item for item in data['siblings']}

    def fetch(name):
        item = metadata[name]
        path = args.directory/name
        path.parent.mkdir(parents=True,exist_ok=True)
        partial = path.with_suffix(path.suffix+'.part')
        if not path.exists():
            url = f'https://huggingface.co/{args.repo}/resolve/{args.revision}/{name}'
            if args.parallel_large and item.get('size',0) > 1024**3:
                range_download(url,partial,item['size'])
            else:
                subprocess.run(['curl','-fLsS','--retry','2','-C','-',url,'-o',str(partial)],check=True)
            partial.replace(path)
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream,'sha256').hexdigest()
        if item.get('size',path.stat().st_size)!=path.stat().st_size or (
                'lfs' in item and item['lfs']['sha256']!=digest):
            raise ValueError(f'Checksum or size mismatch for {name}')
        print(digest,path,flush=True)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch,args.files))


if __name__=='__main__':
    main()
