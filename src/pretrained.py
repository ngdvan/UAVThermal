"""Evaluate the author's ThermalGen-B/2 checkpoint with its CPU ODE path."""
import argparse
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from src.datasets import load_pair, masks
from src.metrics import evaluate
from src.records import digest, finish, grid
from src.translation import region_scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--n',type=int,default=8)
    parser.add_argument('--resolution',type=int,default=128)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    start = time.monotonic()
    torch.set_num_threads(4)
    code = Path('checkpoints/thermalgen-code')
    sys.path.insert(0,str(code.resolve()))
    from thermalgen_demo import ThermalGenSIT, AutoencoderKL
    from safetensors.torch import load_model
    checkpoint = Path('checkpoints/thermalgen-b')
    config = json.loads((checkpoint/'config.json').read_text())['model_config']
    vae = Path('checkpoints/sd-vae-ema')
    local_vae = AutoencoderKL.from_pretrained(vae,local_files_only=True,use_safetensors=True)
    with patch.object(AutoencoderKL,'from_pretrained',return_value=local_vae):
        model = ThermalGenSIT(config).eval()
    load_model(model,checkpoint/'model.safetensors',strict=True,device='cpu')
    rows = json.loads(args.manifest.read_text())
    dev = [load_pair(r)[1] for r in rows if r['dataset']=='msrs' and r['split']=='dev'
           and r['day_night']=='night' and r['clean']]
    threshold = float(np.quantile(dev,.97))
    tests = [r for r in rows if r['dataset']=='msrs' and r['split']=='test'
             and r['day_night']=='night' and r['clean']][:args.n]
    results, pictures = [], []
    resolution = (args.resolution,args.resolution)
    for index,row in enumerate(tests):
        rgb,truth = load_pair(row,resolution)
        seed = 42
        torch.manual_seed(seed)
        x = torch.from_numpy(rgb).permute(2,0,1)[None]*2-1
        begin = time.monotonic()
        pred = (model(x,torch.tensor([1000]))[0,0]*.5+.5).clamp(0,1).numpy()
        elapsed = time.monotonic()-begin
        print(row['sample_id'],round(elapsed,2),flush=True)
        gray = rgb @ np.array([.2126,.7152,.0722])
        for name, image in [('thermalgen',pred),('grayscale',gray)]:
            results.append(dict(model=name,split='msrs_clean_prefix',id=row['sample_id'],seed=seed,
                                **evaluate(image,truth,rgb,threshold),
                                **region_scores(image,truth,masks(row,resolution),threshold),
                                latency_seconds=elapsed if name=='thermalgen' else 0.))
        pictures.append([rgb,truth,gray,pred])
        # Preserve completed evaluations if a later frame fails.
        np.save(args.output/f'prediction-{index:03}.npy',pred)
    grid(args.output/'predictions_private.png',pictures[:8])
    finish(args.output,results,dict(reference='grayscale',split_hash=digest(args.manifest),
                                  test_ids=[r['sample_id'] for r in tests],seed=42,
                                  checkpoint_revision='8df3bbd9e396a4667202b850414711195f2634d5',
                                  checkpoint_sha256=digest(checkpoint/'model.safetensors'),
                                  vae_sha256=digest(vae/'diffusion_pytorch_model.safetensors'),
                                  source_revision='681f8f96be1bb55779b49e10af0a273ff8e74895',
                                  ode='author adaptive Dopri5',condition='unconditional class 1000',
                                  resolution=args.resolution,threshold=threshold),start)


if __name__=='__main__':
    main()
