"""Compare small, disjoint LLVIP training budgets on the same frozen test pairs."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from src.datasets import inspect, load_pair, masks
from src.metrics import evaluate
from src.records import digest, dump, finish, grid
from src.translation import choose, fit_ridge, region_scores, ridge_features


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path)
    parser.add_argument('training_index',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    source=json.loads(args.manifest.read_text())
    tests=[r for r in source if r['dataset']=='llvip' and r['split']=='test' and r['clean']]
    prefixes={r['sample_id'][:2] for r in tests}
    adaptation=[]
    for item in json.loads(args.training_index.read_text()):
        if item['id'][:2] in prefixes:
            continue
        row=inspect('llvip',item['id'],item['rgb'],item['ir'],item['label'],'train','train',None,
                    'https://github.com/bupt-ai-cz/LLVIP/blob/main/download_dataset.md',
                    'LLVIP noncommercial research terms')
        overlap=any(row['rgb_sha256']==r['rgb_sha256'] or row['thermal_sha256']==r['thermal_sha256'] or
                    max((row[k]^r[k]).bit_count() for k in ('phash_rgb','phash_ir'))<=5 for r in tests)
        if not overlap:
            adaptation.append(row)
    if len(adaptation)<16:
        raise ValueError('Need 16 disjoint, validated train pairs')
    dump(args.output/'adapt_manifest.json',adaptation)
    night=choose(source,'night',80)
    train_pairs=[load_pair(r) for r in night]
    dev=[r for r in source if r['dataset']=='msrs' and r['split']=='dev'
         and r['day_night']=='night' and r['clean']]
    threshold=float(np.quantile([load_pair(r)[1] for r in dev],.97))
    # A common source-tuned threshold is frozen across all four adaptation modes.
    rgb,truth=zip(*(load_pair(r) for r in tests))
    design=np.stack([ridge_features(photo) for photo in rgb])
    labels=[masks(r) for r in tests]
    output,chosen=[],{}
    for seed in [42,123,2026]:
        rng=np.random.default_rng(seed)
        index=rng.choice(len(adaptation),16,replace=False)
        selected=[adaptation[i] for i in index]
        chosen[str(seed)]=[r['sample_id'] for r in selected]
        pairs=[load_pair(r) for r in selected]
        inputs={'zero_shot':train_pairs,'mixed_4':train_pairs[:-4]+pairs[:4],
                'mixed_16':train_pairs[:-16]+pairs,'external_16':pairs}
        predictions={}
        for model,training in inputs.items():
            coeff=fit_ridge(training,seed)
            np.save(args.output/f'{model}-{seed}.npy',coeff)
            pred=np.clip(design@coeff,0,1)
            predictions[model]=pred
            for i,(r,p) in enumerate(zip(tests,pred)):
                rank_pred=p >= np.quantile(p,.97)
                rank_truth=truth[i] >= np.quantile(truth[i],.97)
                rank_overlap=(rank_pred & rank_truth).sum()
                output.append(dict(model=model,split='llvip_clean',id=r['sample_id'],seed=seed,
                                   **evaluate(p,truth[i],rgb[i],threshold),
                                   **region_scores(p,truth[i],labels[i],threshold),
                                   top3pct_recall=rank_overlap/rank_truth.sum(),
                                   top3pct_precision=rank_overlap/rank_pred.sum()))
        if seed==42:
            grid(args.output/'adaptation_private.png',
                 [[rgb[i],truth[i],*(p[i] for p in predictions.values())] for i in range(min(8,len(tests)))])
    finish(args.output,output,dict(reference='zero_shot',split_hash=digest(args.manifest),
                                  train_manifest_sha256=digest(args.output/'adapt_manifest.json'),
                                  adapted_ids=chosen,threshold=threshold,
                                  train_site_filter='Different two-digit filename prefix; site identity unverified'),start)


if __name__=='__main__':
    main()
