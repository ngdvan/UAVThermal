"""Compare prompt encodings through one frozen paired thermal translator."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from src.datasets import load_pair, masks
from src.metrics import evaluate
from src.records import digest, finish, grid
from src.translation import choose, fit, infer, region_scores, tensor


CLASSES = ('person','vehicle')
REGIONS = ('left','center','right')


def object_planes(objects, shape):
    h,w = shape
    planes = np.zeros((h,w,2),dtype='float32')
    for item in objects:
        index = CLASSES.index(item['class'])
        region = item['bbox_or_region']
        if region=='all':
            planes[:,:,index] = 1
        else:
            col = REGIONS.index(region)
            planes[:,w*col//3:w*(col+1)//3,index] = 1
    return planes


def oracle_objects(mask):
    regions = np.array_split(mask,3,axis=2)
    return [{'class':cls,'bbox_or_region':region}
            for k,cls in enumerate(CLASSES) for regionset,region in zip(regions,REGIONS)
            if regionset[k].sum()>=3]


def features(rgb, objects, night=True):
    return np.concatenate([rgb,object_planes(objects,rgb.shape[:2]),
                           np.full((*rgb.shape[:2],1),night,dtype='float32')],axis=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('captions',type=Path,nargs='+')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--steps',type=int,default=60)
    parser.add_argument('--hot-weight',type=float,default=1.)
    parser.add_argument('--calibrated-init',action='store_true')
    parser.add_argument('--limit',type=int,default=None)
    args = parser.parse_args()
    start = time.monotonic()
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    manifest = json.loads(args.manifest.read_text())
    train = choose(manifest,'night',12 if args.smoke else 80)
    dev = [r for r in manifest if r['dataset']=='msrs' and r['split']=='dev'
           and r['day_night']=='night' and r['clean']]
    threshold = float(np.quantile([load_pair(r)[1] for r in dev],.97))
    captions = {p.stem:{(r['path'],r['mode']):r for r in map(json.loads,p.read_text().splitlines())}
                for p in args.captions}
    testing = [r for r in manifest if r['dataset']=='msrs' and r['split']=='test' and r['clean']
               and all((r['rgb_path'],mode) in mapping for mapping in captions.values()
                       for mode in ('free','structured'))]
    testing = testing[:args.limit]
    if not testing:
        raise ValueError('No images with complete matched captions')
    rgb,ir,annotations = zip(*[(*load_pair(r),masks(r)) for r in testing])
    oracle = [oracle_objects(a) for a in annotations]
    variants = {'no_text':[[] for _ in testing], 'fixed_NIGHT':[[] for _ in testing],
                'oracle_region':oracle}
    raw = {}
    for family, mapping in captions.items():
        for mode in ('free','structured'):
            values = [mapping[r['rgb_path'],mode] for r in testing]
            raw[f'{family}_{mode}'] = values
            variants[f'{family}_{mode}'] = [v['objects'] for v in values]
            if mode=='structured':
                objects = variants[f'{family}_{mode}']
                variants[f'{family}_shuffled'] = objects[1:]+objects[:1]
    inputs = {name:tensor([features(photo,obj,night=name!='no_text') for photo,obj in zip(rgb,objects)])
              for name,objects in variants.items()}
    train_x, train_y = [],[]
    for row in train:
        photo,target = load_pair(row)
        train_x.append(features(photo,oracle_objects(masks(row))))
        train_y.append(target[...,None])
    result = []
    seeds = [42] if args.smoke else [42,123,2026]
    for seed in seeds:
        model,state = fit(tensor(train_x),tensor(train_y),seed,12 if args.smoke else args.steps,
                          condition_dropout=True,hot_threshold=threshold,hot_weight=args.hot_weight, calibrated_init=args.calibrated_init)
        torch.save(state,args.output/f'conditioned-{seed}.pt')
        preds = {name:infer(model,x) for name,x in inputs.items()}
        for name,images in preds.items():
            for i,(record,pred,truth) in enumerate(zip(testing,images,ir)):
                objects = variants[name][i]
                expected = {(v['class'],v['bbox_or_region']) for v in oracle[i]}
                found = {(o['class'],o['bbox_or_region']) for o in objects}
                expected_class = {cls for cls,_ in expected}
                found_class = {cls for cls,_ in found}
                row = dict(model=name,split='msrs_clean',id=record['sample_id'],seed=seed,
                           **evaluate(pred,truth,rgb[i],threshold),
                           **region_scores(pred,truth,annotations[i],threshold),
                           class_recall=len(found_class&expected_class)/len(expected_class) if expected_class else np.nan,
                           unsupported_classes=len(found_class-expected_class),
                           region_recall=len(expected&found)/len(expected) if expected else np.nan,
                           unsupported_localizations=sum(region!='all' and (cls,region) not in expected for cls,region in found))
                if name in raw:
                    row.update(schema_valid=int(raw[name][i]['schema_valid']),vlm_seconds=raw[name][i]['elapsed'])
                result.append(row)
        if seed==seeds[0]:
            grid(args.output/'predictions_private.png',
                 [[rgb[i],ir[i],*(v[i] for v in preds.values())] for i in range(min(8,len(ir)))])
    finish(args.output,result,
           dict(reference='no_text',seeds=seeds,steps=12 if args.smoke else args.steps,split_hash=digest(args.manifest),threshold=threshold,
                hot_weight=args.hot_weight,calibrated_init=args.calibrated_init,caption_hashes={str(p):digest(p) for p in args.captions},
                train_ids=[r['sample_id'] for r in train],test_ids=[r['sample_id'] for r in testing],
                checkpoint_sha256={name:digest(Path('checkpoints')/name/'model.safetensors')
                                   for name in captions if (Path('checkpoints')/name/'model.safetensors').exists()}),start)


if __name__=='__main__':
    main()
