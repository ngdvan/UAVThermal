"""Inspect the public M3SVD archive and extract paired video members if addressable."""
import argparse
import io
import json
import os
from pathlib import Path

import py7zr
import requests

URL='https://drive.usercontent.google.com/download?id=1bRoNhQBzWtj0y8CMGdXQvjbQCGAVddPX&export=download&confirm=t'
SIZE=5370180245
ROOT=Path('data/m3svd')


class RemoteArchive(io.RawIOBase):
    def __init__(self,limit):
        self.offset=0
        self.cached_offset=-1
        self.cached=b''
        self.downloaded=0
        self.limit=limit
        self.session=requests.Session()

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self,offset,whence=os.SEEK_SET):
        base={os.SEEK_SET:0,os.SEEK_CUR:self.offset,os.SEEK_END:SIZE}[whence]
        self.offset=base+offset
        return self.offset

    def read(self,n=-1):
        n=SIZE-self.offset if n<0 else min(n,SIZE-self.offset)
        if n<=0:
            return b''
        left=self.offset-self.cached_offset
        if left<0 or left+n>len(self.cached):
            start=self.offset
            size=max(n,min(4*1024**2,SIZE-start))
            if self.downloaded+size>self.limit:
                raise IOError('Requested range exceeds this subset byte budget')
            end=start+size-1
            with self.session.get(URL,params={'range_start':start},stream=True,timeout=45,
                                  headers={'Range':f'bytes={start}-{end}'}) as response:
                if response.status_code!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{SIZE}':
                    raise IOError(f'Unexpected range response {response.status_code}')
                self.cached=response.content
            self.downloaded+=len(self.cached)
            self.cached_offset=start
            left=0
        self.offset+=n
        return self.cached[left:left+n]

    def close(self):
        self.session.close()
        super().close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--members',nargs='*')
    parser.add_argument('--budget-mib',type=int,default=256)
    args=parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    with RemoteArchive(args.budget_mib*1024**2) as remote:
        with py7zr.SevenZipFile(remote,mode='r') as archive:
            names=archive.getnames()
            entries=[dict(path=f.filename,size=f.uncompressed,compressed=f.compressed)
                     for f in archive.list() if not f.is_directory]
            solid=archive._is_solid()
            blocks=archive.header.main_streams.unpackinfo.numfolders
            (ROOT/'archive.json').write_text(json.dumps(dict(solid=solid,blocks=blocks,
                                                            members=entries),indent=2)+'\n')
            print('solid',solid,'blocks',blocks,'files',len(entries),flush=True)
            if args.members:
                if any(x not in names or '..' in Path(x).parts or Path(x).is_absolute() for x in args.members):
                    raise ValueError('Invalid archive member selection')
                archive.extract(path=ROOT/'video',targets=args.members)
        print('Downloaded bytes',remote.downloaded,flush=True)


if __name__=='__main__':
    main()
