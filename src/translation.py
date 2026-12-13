"""A matched-capacity CPU RGB-to-relative-thermal baseline."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, label
import torch
from torch import nn

from src.datasets import load_pair, masks
from src.metrics import evaluate
from src.records import digest, dump, finish, grid


class Translator(nn.Module):
    def __init__(self, channels=3):
        super().__init__()
        self.full = nn.Sequential(nn.Conv2d(channels,16,3,padding=1),nn.SiLU(),
                                  nn.Conv2d(16,16,3,padding=1),nn.SiLU())
        self.context = nn.Sequential(nn.AvgPool2d(2),nn.Conv2d(16,24,3,padding=1),nn.SiLU(),
                                     nn.Conv2d(24,24,3,padding=1),nn.SiLU(),
                                     nn.Upsample(scale_factor=2,mode='bilinear',align_corners=False))
        self.decoder = nn.Sequential(nn.Conv2d(40,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,1,1))

    def forward(self, image):
        features = self.full(image)
        return torch.sigmoid(self.decoder(torch.cat([features,self.context(features)],1)))


def tensor(array):
    return torch.from_numpy(np.asarray(array,dtype='float32')).permute(0,3,1,2).contiguous(memory_format=torch.channels_last)


def fit(x, y, seed, steps, condition_dropout=False, hot_threshold=None, hot_weight=1., calibrated_init=False):
    torch.manual_seed(seed)
    model = Translator(x.shape[1]).to(memory_format=torch.channels_last)
    if calibrated_init:
        with torch.no_grad():
            weights = 1+(hot_weight-1)*(y >= hot_threshold) if hot_threshold is not None else torch.ones_like(y)
            center = (weights*y).sum()/weights.sum()
            model.decoder[-1].bias.fill_(torch.logit(center.clamp(.01,.99)))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001 if calibrated_init else .003)
    for _ in range(steps):
        index = torch.randint(len(x),(12,))
        features = x[index].clone()
        if condition_dropout:
            decisions = torch.rand(len(index))
            features[decisions < .35,3:5] = 0
            features[decisions > .7,5:] = 0
        p = model(features)
        error = (p-y[index]).abs()
        if hot_threshold is not None:
            weights = 1+(hot_weight-1)*(y[index] >= hot_threshold)
            loss = (weights*error).sum()/weights.sum()
        else:
            loss = error.mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model, {'model':model.state_dict(),'optimizer':optimizer.state_dict(),'seed':seed,
                   'steps':steps,'rng':torch.get_rng_state()}


def infer(model, x):
    with torch.inference_mode():
        return np.concatenate([model(batch)[:,0].numpy() for batch in x.split(12)])


def ridge_features(rgb):
    gray = rgb.mean(2)
    local = [gaussian_filter(gray,sigma) for sigma in (1.,3.,9.)]
    dx,dy = np.gradient(gray)
    return np.stack([np.ones_like(gray),*np.moveaxis(rgb,2,0),gray**2,
                     *local,gray-local[1],np.hypot(dx,dy)],axis=-1)


def fit_ridge(pairs, seed):
    rng = np.random.default_rng(seed)
    features,targets = [],[]
    for rgb,thermal in pairs:
        chosen = rng.choice(thermal.size,800,replace=False)
        design = ridge_features(rgb)
        features.append(design.reshape(-1,design.shape[-1])[chosen])
        targets.append(thermal.ravel()[chosen])
    x,y = np.concatenate(features).astype('float64'),np.concatenate(targets)
    regularizer = np.eye(x.shape[1]) * .0001 * len(x)
    regularizer[0,0] = 0
    return np.linalg.solve(x.T@x+regularizer,x.T@y)


def region_scores(pred, target, annotation, threshold):
    result = {}
    for name, mask in zip(('person','vehicle'),annotation):
        ids, count = label(mask)
        hit, total = 0,0
        for k in range(1,count+1):
            region = ids==k
            size = region.sum()
            if size < 3 or np.sum(region & (target >= threshold)) < max(1,.1*size):
                continue
            total += 1
            hit += np.sum(region & (pred >= threshold)) >= max(1,.1*size)
        if total:
            result[f'{name}_region_recall'] = hit/total
        result[f'{name}_regions'] = total
    return result


def choose(rows, phase, size):
    pool = [r for r in rows if r['dataset']=='msrs' and r['split']=='train'
            and r['day_night']==phase and r['clean']]
    return [pool[i] for i in np.linspace(0,len(pool)-1,min(size,len(pool)),dtype=int)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--steps',type=int,default=280)
    parser.add_argument('--ridge',action='store_true')
    parser.add_argument('--calibrated-init',action='store_true')
    parser.add_argument('--hot-weight',type=float,default=1.)
    args = parser.parse_args()
    start = time.monotonic()
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    rows = json.loads(args.manifest.read_text())
    day = choose(rows,'day',12 if args.smoke else 80)
    night = choose(rows,'night',len(day))
    day = day[:len(night)]
    dev = [r for r in rows if r['dataset']=='msrs' and r['split']=='dev'
           and r['day_night']=='night' and r['clean']]
    if not dev or not night:
        raise ValueError('Need clean night train and dev samples')
    dev_ir = np.stack([load_pair(r)[1] for r in dev])
    threshold = float(np.quantile(dev_ir,.97))
    testing = [r for r in rows if r['split']=='test' and
               (r['dataset']!='msrs' or r['day_night']=='night')]
    if args.smoke:
        testing = [r for r in testing if r['dataset']=='msrs'][:8]
    split_groups = {}
    for row in testing:
        split_groups.setdefault(row['dataset']+'_official',[]).append(row)
        if row['clean']:
            split_groups.setdefault(row['dataset']+'_clean',[]).append(row)
    train_sets = {'day':day,'night':night,'mixed':day[::2]+night[1::2]}
    data = {name:[load_pair(r) for r in group] for name,group in train_sets.items()}
    night_rgb,night_ir = map(np.stack,zip(*data['night']))
    percentile = np.linspace(0,1,257)
    xq = np.quantile(night_rgb.mean(3),percentile)
    yq = np.quantile(night_ir,percentile)
    ux,ix = np.unique(xq,return_index=True)
    seeds = [42] if args.smoke else [42,123,2026]
    steps = 12 if args.smoke else args.steps
    result = []
    for seed in seeds:
        models = {}
        for name,pairs in data.items():
            if args.ridge:
                models[name] = fit_ridge(pairs,seed)
                np.save(args.output/f'{name}-{seed}.npy',models[name])
            else:
                rgb, ir = zip(*pairs)
                model, state = fit(tensor(rgb),tensor(np.array(ir)[...,None]),seed,steps,
                                   hot_threshold=threshold if args.hot_weight!=1 else None,
                                   hot_weight=args.hot_weight,calibrated_init=args.calibrated_init)
                models[name] = model
                torch.save(state,args.output/f'{name}-{seed}.pt')
        for split,group in split_groups.items():
            rgb, ir = map(np.stack,zip(*(load_pair(r) for r in group)))
            gray = rgb@np.array([.2126,.7152,.0722])
            preds = {'constant':np.full_like(ir,night_ir.mean()),'grayscale':gray,
                     'histogram':np.interp(rgb.mean(3),ux,yq[ix])}
            if args.ridge:
                designs = np.stack([ridge_features(photo) for photo in rgb])
                preds.update({name:np.clip(designs@weights,0,1) for name,weights in models.items()})
            else:
                preds.update({name:infer(model,tensor(rgb)) for name,model in models.items()})
            annotations = [masks(r) for r in group]
            for name,values in preds.items():
                for index,(pred,truth) in enumerate(zip(values,ir)):
                    row = dict(model=name,split=split,id=group[index]['sample_id'],seed=seed,
                               **evaluate(pred,truth,rgb[index],threshold),
                               **region_scores(pred,truth,annotations[index],threshold))
                    result.append(row)
            if seed==seeds[0] and split.endswith('_clean'):
                worst = int(np.argmax(np.abs(preds['night']-ir).mean(axis=(1,2))))
                indices = list(range(min(6,len(group))))+[worst]
                grid(args.output/f'{split}_private.png',
                     [[rgb[i],ir[i],*(v[i] for v in preds.values())] for i in indices])
    config = dict(reference='grayscale',seeds=seeds,steps=None if args.ridge else steps,threshold=threshold,
                  model_family='ridge' if args.ridge else 'two-scale CNN',
                  calibrated_init=args.calibrated_init,hot_weight=args.hot_weight,
                  split_hash=digest(args.manifest),resolution=[96,72],pretrained_checkpoint=None,
                  splits={k:[r['sample_id'] for r in group] for k,group in split_groups.items()},
                  train_ids={k:[r['sample_id'] for r in group] for k,group in train_sets.items()},
                  dev_ids=[r['sample_id'] for r in dev])
    finish(args.output,result,config,start)


if __name__=='__main__':
    main()
