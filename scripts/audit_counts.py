"""Compute public aggregate counts from the local private manifest."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from src.datasets import masks
from src.records import dump
import argparse


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    rows=json.loads(args.manifest.read_text())
    counts=Counter()
    for r in rows:
        official=r['official_split']
        state='clean' if r['clean'] else 'excluded'
        key='/'.join(str(k) for k in (r['dataset'],official,r['split'],r['day_night'],state))
        counts[key]+=1
        if r['annotation_path']:
            for cls,mask in zip(('person','vehicle'),masks(r)):
                ids,n=label(mask)
                for pixels in np.bincount(ids.ravel(),minlength=n+1)[1:]:
                    bucket='1-2' if pixels<3 else '3-14' if pixels<15 else '15+'
                    counts[f'{key}/{cls}/{bucket}']+=1
    dump(args.output,dict(sorted(counts.items())))

if __name__=='__main__':
    main()
