"""Native-grid evaluation of the trained 96×72 paired baseline, seed 42."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from skimage.metrics import structural_similarity

from src.datasets import load_pair
from src.records import digest, finish
from src.translation import Translator, infer, tensor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    start=time.monotonic()
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    model=Translator().eval()
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model.load_state_dict(state['model'])
    rows=json.loads(args.manifest.read_text())
    test=[r for r in rows if r['split']=='test' and r['clean'] and
          (r['dataset']!='msrs' or r['day_night']=='night')]
    low=[load_pair(r)[0] for r in test]
    predicted=infer(model,tensor(low))
    results=[]
    for r,pred in zip(test,predicted):
        w,h=r['width'],r['height']
        rgb,truth=load_pair(r,(w,h))
        enlarged=np.asarray(Image.fromarray(pred).resize((w,h),Image.Resampling.BILINEAR))
        for name,estimate in [('night',enlarged),('grayscale',rgb@np.array([.2126,.7152,.0722],dtype='float32'))]:
            delta=estimate-truth
            results.append(dict(model=name,split=r['dataset'],id=r['sample_id'],seed=state['seed'],
                                mae=np.abs(delta).mean(),psnr=-10*np.log10(max(np.mean(delta**2),1e-12)),
                                ssim=structural_similarity(truth,estimate,data_range=1.)))
    finish(args.output,results,dict(reference='grayscale',checkpoint_sha256=digest(args.checkpoint),
                                  split_hash=digest(args.manifest),inference_resolution=[96,72],
                                  evaluation_resolution='native per input grid, bilinear prediction upsample'),start)


if __name__=='__main__':
    main()
