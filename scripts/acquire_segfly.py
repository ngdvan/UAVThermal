"""Fetch a scene 09 preview through the publisher's pinned dataset viewer assets."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from urllib.parse import urlencode

REVISION = '3b8fd22435d3cbc9df1e208ecba2e05d231c9c4b'
ROOT = Path('data/segfly')
DATASET = 'markus-42/SegFly'


def download(url, path):
    if path.exists():
        return
    partial = path.with_suffix('.part')
    subprocess.run(['curl','-fLsS','--retry','2','--max-time','45','-C','-',url,'-o',str(partial)],
                   check=True)
    partial.replace(path)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    selected = []
    for offset in range(19800,20000,50):
        params = urlencode(dict(dataset=DATASET,config='default',split='train',offset=offset,length=50))
        page = ROOT/f'rows-{offset}.json'
        download('https://datasets-server.huggingface.co/rows?'+params,page)
        for item in json.loads(page.read_text())['rows'][::4]:
            row = item['row']
            if row['modality']=='thermal' and row['scene']=='scene_09' and row['RGB_aligned']:
                selected.append(item)
        if len(selected)>=40:
            break

    def fetch(item):
        i, row = item['row_idx'], item['row']
        paths = {}
        for field, suffix in [('image','ir'),('RGB_aligned','rgb')]:
            url = row[field]['src']
            if f'/--/{REVISION}/--/' not in url:
                raise ValueError('Unexpected asset revision')
            path = ROOT/f'{i}-{suffix}.image'
            download(url,path)
            paths[field] = str(path)
        return dict(id=str(i), scene=row['scene'], altitude=row['altitude'], paths=paths)

    with ThreadPoolExecutor(max_workers=10) as pool:
        rows = list(pool.map(fetch,selected[:40]))
    if not rows:
        raise ValueError('No paired test-scene assets')
    (ROOT/'index.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(f'Downloaded {len(rows)} matched viewer pairs from {REVISION}')


if __name__ == '__main__':
    main()
