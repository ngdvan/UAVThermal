"""Rescore cached pretrained predictions on one paired grid and threshold."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from src.datasets import load_pair, masks
from src.metrics import evaluate
from src.records import digest, finish, grid
from src.translation import region_scores


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path)
    parser.add_argument('thera_run',type=Path)
    parser.add_argument('thermalgen_run',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    start=time.monotonic()
    args.output.mkdir(parents=True,exist_ok=True)
    thermalgen=json.loads((args.thermalgen_run/'run.json').read_text())
    thera=json.loads((args.thera_run/'run.json').read_text())
    if thermalgen['split_hash']!=thera['split_hash'] or thera['split_hash']!=digest(args.manifest):
        raise ValueError('Both cached runs must share the requested frozen manifest')
    index={sample:i for i,sample in enumerate(thermalgen['test_ids'])}
    dataset={r['sample_id']:r for r in json.loads(args.manifest.read_text()) if r['dataset']=='msrs'}
    records,examples=[],[]
    common=(96,72)
    dev=[load_pair(r,common)[1] for r in dataset.values() if r['split']=='dev'
         and r['day_night']=='night' and r['clean']]
    threshold=float(np.quantile(dev,.97))
    for sample,i in index.items():
        row=dataset[sample]
        if not (args.thera_run/f'{sample}-dark_init.npz').exists():
            continue
        rgb,truth=load_pair(row,common)
        annotation=masks(row,common)
        original=np.load(args.thera_run/f'{sample}-original.npz',allow_pickle=False)['prediction']
        dark=np.load(args.thera_run/f'{sample}-dark_init.npz',allow_pickle=False)['prediction']
        corrected=np.clip(original+thera['brightness_target']-original.mean(),0,1)
        gen=np.load(args.thermalgen_run/f'prediction-{i:03}.npy',allow_pickle=False)
        predictions={'grayscale':rgb@np.array([.2126,.7152,.0722]),
                     'TherA':original,'TherA_dark':dark,'TherA_brightness':corrected,
                     'ThermalGen_B2':gen}
        for name,cached in predictions.items():
            p=cached if name=='grayscale' else np.asarray(Image.fromarray(cached).resize(common,Image.Resampling.BILINEAR))
            predictions[name]=p
            ranks=p >= np.quantile(p,.97)
            truth_ranks=truth >= np.quantile(truth,.97)
            records.append(dict(model=name,id=sample,split='msrs',seed=42,
                                **evaluate(p,truth,rgb,threshold),**region_scores(p,truth,annotation,threshold),
                                mean_intensity_ratio=p.mean()/max(1e-8,truth.mean()),
                                top3pct_recall=(ranks&truth_ranks).sum()/truth_ranks.sum()))
        if i < 8:
            examples.append([rgb,truth,*predictions.values()])
    if len(records)!=len(index)*5:
        raise ValueError(f'Expected matched predictions for every input; scored {len(records)//5}/{len(index)}')
    grid(args.output/'predictions_private.png',examples)
    finish(args.output,records,dict(reference='TherA',seeds=[42],split_hash=digest(args.manifest),
                                    resolution=common,threshold=threshold,
                                    checkpoints={'TherA':thera['checkpoint_revision'],
                                                 'ThermalGen':thermalgen['checkpoint_revision']},
                                    upstream_resolutions={'TherA':thera['size'],
                                                          'ThermalGen':thermalgen['resolution']}),start)


if __name__=='__main__':
    main()
