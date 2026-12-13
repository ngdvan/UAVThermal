import csv
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import time

import numpy as np
from PIL import Image


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def image(array):
    return Image.fromarray(np.round(np.clip(array, 0, 1)*255).astype('uint8'))


def grid(path, rows):
    h, w = rows[0][0].shape[:2]
    canvas = Image.new('RGB', (w*len(rows[0]), h*len(rows)))
    for y, row in enumerate(rows):
        for x, array in enumerate(row):
            canvas.paste(image(array).convert('RGB'), (x*w, y*h))
    canvas.save(path)


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def finish(root, rows, config, start):
    write_csv(root/'per_image.csv', rows)
    summary = []
    rng = np.random.default_rng(777)
    for model, split in sorted({(r['model'], r['split']) for r in rows}):
        selected = [r for r in rows if r['model'] == model and r['split'] == split]
        baseline = {(r['id'],r['seed']):r for r in rows if r['model'] == config['reference'] and r['split'] == split}
        output = {'model': model, 'split': split, 'n': len({r['id'] for r in selected})}
        for key in sorted(set(selected[0]) - {'model', 'split', 'id', 'seed'}):
            by_id, deltas = {}, {}
            for r in selected:
                if key in r and np.isfinite(r[key]):
                    by_id.setdefault(r['id'], []).append(r[key])
                    ref = baseline.get((r['id'],r['seed']), {}).get(key, np.nan)
                    if np.isfinite(ref):
                        deltas.setdefault(r['id'], []).append(r[key]-ref)
            for suffix, groups in [('', by_id), ('_delta', deltas)]:
                values = np.array([np.mean(v) for v in groups.values()])
                output[key+suffix+'_n'] = len(values)
                if len(values):
                    draws = rng.choice(values, (1000, len(values)), replace=True).mean(1)
                    output[key+suffix] = float(values.mean())
                    output[key+suffix+'_lo'], output[key+suffix+'_hi'] = np.quantile(draws, [.025,.975])
        summary.append(output)
    write_csv(root/'aggregate.csv', summary)
    git = subprocess.run(['git', 'rev-parse', '--verify', 'HEAD'], capture_output=True, text=True)
    config['git_commit'] = git.stdout.strip() or None
    config['sources'] = {str(path):digest(path) for path in sorted(Path('src').glob('*.py'))}
    config['platform'] = platform.platform()
    config['elapsed_seconds'] = time.monotonic()-start
    config['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    config['peak_vram_mib'] = None
    dump(root/'run.json', config)
    print(root, round(config['elapsed_seconds'], 2), 'seconds', flush=True)
