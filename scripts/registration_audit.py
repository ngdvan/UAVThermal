"""Compare paired edge correspondence with deliberately shifted edges."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation
from skimage.feature import canny

from src.datasets import load_pair
from src.records import write_csv


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    rows=[]
    for item in json.loads(args.manifest.read_text()):
        rgb,thermal=load_pair(item,(192,144))
        rgb_edge=canny(rgb.mean(2),sigma=1.2,use_quantiles=True,low_threshold=.75,high_threshold=.92)
        ir_edge=canny(thermal,sigma=1.2,use_quantiles=True,low_threshold=.75,high_threshold=.92)
        central=np.s_[12:-12,12:-12]
        tolerance=binary_dilation(ir_edge,iterations=2)
        denom=rgb_edge[central].sum()
        if denom:
            score=lambda x: (x[central]&rgb_edge[central]).sum()/denom
            aligned=score(tolerance)
            shifted=np.mean([score(np.roll(tolerance,p,axis=j)) for p in [-8,8] for j in [0,1]])
            rows.append(dict(dataset=item['dataset'],sample_id=item['sample_id'],
                             edge_support=aligned,shifted_support=shifted,delta=aligned-shifted))
    write_csv(args.output,rows)


if __name__=='__main__':
    main()
