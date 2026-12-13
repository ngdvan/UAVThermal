"""Train matched conditional flow models on held-out procedural scenes."""
import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.metrics import evaluate
from src.records import dump, finish, grid, image
from src.scene import render


class Flow(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Conv2d(12, 24, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(24, 1, 3, padding=1))

    def forward(self, condition, state, t):
        return self.network(torch.cat([condition, state, t.expand_as(state)], 1))


def condition(frame, kind):
    depth = np.minimum(frame['depth']/20, 1)[...,None]
    semantic = np.eye(5)[frame['ids']]
    prior = frame['proxy'][...,None]
    return np.concatenate([frame['rgb'], depth if 'depth' in kind else depth*0,
                           semantic if 'semantic' in kind else semantic*0,
                           prior if 'prior' in kind else prior*0], axis=-1)


def tensor(array):
    return torch.tensor(np.array(array), dtype=torch.float32).permute(0,3,1,2).contiguous()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    start = time.monotonic()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    reference = render(1000)
    changes = {'reference': reference, 'dim_light': render(1000, lighting=.25),
               'heat_prior': render(1000, heat=14), 'angle': render(1000, azimuth=.8),
               'distance': render(1000, distance=12)}
    for name, frame in changes.items():
        folder = root/'scene'/name
        folder.mkdir(parents=True, exist_ok=True)
        keys = ['rgb','depth','normals','ids','proxy','thermal']
        np.savez_compressed(folder/'channels.npz', **{k:frame[k] for k in keys})
        image(frame['rgb']).save(folder/'rgb.png')
        image(frame['proxy']).save(folder/'thermal_proxy.png')
        dump(folder/'metadata.json', {k:v for k,v in frame.items() if k not in keys})
    grid(root/'scene_grid.png', [[f['rgb'],f['depth']/20, f['ids']/4, f['proxy'],f['thermal']]
                                 for f in changes.values()])

    rng = np.random.default_rng(2026)
    train_n, test_n, steps = (12, 8, 6) if args.smoke else (80, 40, 220)
    train = [render(i, azimuth=rng.uniform(-.6,.6), lighting=rng.uniform(.35,1.2),
                    heat=rng.uniform(-10,10), size=48) for i in range(train_n)]
    test = [render(1000+i, azimuth=rng.choice([-.85,.85]), lighting=rng.uniform(.35,1.2),
                   heat=rng.uniform(-10,10), size=48) for i in range(test_n)]
    counter = [render(1001, azimuth=.85, size=48, **settings) for settings in
               [{},{'lighting':.25},{'heat':14},{'distance':12}]]
    truth = tensor([f['thermal'][...,None] for f in train])
    threshold = float(torch.quantile(truth.flatten(),.96))
    modes = ['rgb', 'rgb_depth', 'rgb_semantic', 'rgb_depth_semantic_prior']
    seeds = [42] if args.smoke else [42,123,2026]
    rows, visuals = [], []
    for seed in seeds:
        predictions = {}
        for mode in modes:
            torch.manual_seed(seed)
            model = Flow()
            optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
            x = tensor([condition(frame,mode) for frame in train])
            for _ in range(steps):
                index = torch.randint(train_n,(8,))
                target = truth[index]
                noise = torch.randn_like(target)
                t = torch.rand(len(index),1,1,1)
                state = (1-t)*noise + t*target
                loss = (model(x[index],state,t)-(target-noise)).square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            torch.save({'weights':model.state_dict(),'optimizer':optimizer.state_dict(),
                        'steps':steps,'seed':seed,'rng':torch.get_rng_state()},root/f'{mode}-{seed}.pt')
            torch.manual_seed(seed+1)
            state = torch.randn(len(test)+len(counter),1,48,48)
            state[test_n:] = state[test_n].clone()
            features = tensor([condition(frame,mode) for frame in test+counter])
            with torch.inference_mode():
                for i in range(16):
                    t = torch.full((len(state),1,1,1),i/16)
                    state += model(features,state,t)/16
            predictions[mode] = state[:,0].clamp(0,1).numpy()
        predictions['physics_proxy'] = [f['proxy'] for f in test+counter]
        for mode, images in predictions.items():
            for i, (frame, prediction) in enumerate(zip(test+counter,images)):
                rows.append(dict(model=mode, split='test' if i < test_n else 'counterfactual',
                                 id=i, seed=seed, **evaluate(prediction, frame['thermal'],frame['rgb'],threshold)))
        if seed == seeds[0]:
            visuals = [[frame['rgb'], frame['thermal'], *(images[i] for images in predictions.values())]
                       for i, frame in enumerate(test[:6])]
    grid(root/'predictions.png', visuals)
    split = {'train_ids':list(range(train_n)), 'test_ids':list(range(1000,1000+test_n)),
             'test_azimuths':[-.85,.85], 'scene_rng':2026}
    dump(root/'split.json', split)
    finish(root,rows,dict(reference='rgb',seeds=seeds,steps=steps,resolution=48,
                          hot_threshold=threshold,split_hash=hashlib.sha256((root/'split.json').read_bytes()).hexdigest()),start)


if __name__ == '__main__':
    main()
