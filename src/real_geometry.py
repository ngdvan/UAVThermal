"""A small real-data RGB versus estimated relative-depth ablation."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from src.datasets import load_pair
from src.metrics import evaluate
from src.records import digest, finish, grid
from src.translation import choose, ridge_features


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    torch.set_num_threads(2)
    checkpoint=Path('checkpoints/depthv2')
    processor=AutoImageProcessor.from_pretrained(checkpoint,trust_remote_code=False,local_files_only=True)
    processor.size={'height':168,'width':168}
    model=AutoModelForDepthEstimation.from_pretrained(checkpoint,trust_remote_code=False,local_files_only=True).eval()
    manifest=json.loads(args.manifest.read_text())
    train=choose(manifest,'night',12 if args.smoke else 40)
    dev=[r for r in manifest if r['dataset']=='msrs' and r['split']=='dev'
         and r['day_night']=='night' and r['clean']]
    threshold=float(np.quantile([load_pair(r)[1] for r in dev],.97))
    test=[]
    for dataset in ('msrs','llvip','segfly'):
        candidates=[r for r in manifest if r['dataset']==dataset and r['split']=='test'
                    and r['clean'] and (dataset!='msrs' or r['day_night']=='night')]
        test.extend(candidates[:8] if args.smoke else candidates)
    depth, designs, colors, targets = [],[],[],[]
    for row in train+test:
        rgb,target=load_pair(row)
        cache=args.output/f'{row["dataset"]}-{row["sample_id"]}-depth.npy'
        if cache.exists():
            estimate=np.load(cache,allow_pickle=False)
        else:
            with Image.open(row['rgb_path']) as im:
                photo=im.convert('RGB')
            with torch.inference_mode():
                outputs=model(**processor(images=photo,return_tensors='pt'))
                estimate=torch.nn.functional.interpolate(outputs.predicted_depth[:,None],size=target.shape,
                                                           mode='bilinear',align_corners=False)[0,0].numpy()
            low,high=np.quantile(estimate,[.02,.98])
            estimate=np.clip((estimate-low)/max(high-low,1e-6),0,1)
            np.save(cache,estimate)
        depth.append(estimate)
        designs.append(ridge_features(rgb))
        colors.append(rgb)
        targets.append(target)
    depth=np.stack(depth)
    designs=np.stack(designs)
    targets=np.stack(targets)
    results,pictures=[],[]
    seeds=[42] if args.smoke else [42,123,2026]
    nt=len(train)
    for seed in seeds:
        rng=np.random.default_rng(seed)
        pixel_indices=np.stack([rng.choice(targets[0].size,800,replace=False) for _ in train])
        shuffled=np.concatenate([np.roll(depth[:nt],1,axis=0),np.roll(depth[nt:],1,axis=0)])
        estimates={}
        for name,maps in [('rgb',None),('estimated_depth',depth),('shuffled_depth',shuffled)]:
            features=designs
            if maps is not None:
                features=np.concatenate([features,maps[...,None],(maps**2)[...,None]],axis=-1)
            tr=features[:nt].reshape(nt,-1,features.shape[-1])
            x=tr[np.arange(nt)[:,None],pixel_indices].reshape(-1,features.shape[-1]).astype('float64')
            y=targets[:nt].reshape(nt,-1)[np.arange(nt)[:,None],pixel_indices].reshape(-1)
            penalty=np.eye(x.shape[1])*.0001*len(x)
            penalty[0,0]=0
            coefficients=np.linalg.solve(x.T@x+penalty,x.T@y)
            np.save(args.output/f'{name}-{seed}.npy',coefficients)
            pred=np.clip(features[nt:]@coefficients,0,1)
            estimates[name]=pred
            for i,(row,p) in enumerate(zip(test,pred)):
                results.append(dict(model=name,split=row['dataset'],id=row['sample_id'],seed=seed,
                                    **evaluate(p,targets[nt+i],colors[nt+i],threshold)))
        if seed==42:
            pictures=[[colors[nt+i],targets[nt+i],depth[nt+i],*(p[i] for p in estimates.values())]
                      for i in range(len(test)) if i in [0,1,nt-1,len(test)//2,len(test)-1]]
    grid(args.output/'predictions_private.png',pictures)
    finish(args.output,results,dict(reference='rgb',seeds=seeds,split_hash=digest(args.manifest),
                                   depth_revision='5426e4f0f36572d16453bbda7a8389317b1bef99',
                                   checkpoint_sha256=digest(checkpoint/'model.safetensors'),
                                   train_ids=[r['sample_id'] for r in train],threshold=threshold,
                                   depth_type='per-image 2nd–98th percentile normalized relative inverse depth'),start)


if __name__=='__main__':
    main()
