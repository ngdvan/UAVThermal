"""CPU audit of released TherA NIGHT features and training-derived dark initialization."""
import argparse
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import torch
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel



def text_adapter_class(path):
    # This pinned upstream module contains adapter layers only. Its SHA is recorded.
    spec = importlib.util.spec_from_file_location('thera_textadapter',path)
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.TextAdapter


def make_scheduler(path, variant, steps):
    config = json.loads(path.read_text())
    scheduler = DDIMScheduler.from_config(config)
    scheduler.set_timesteps(steps)
    if variant=='shifted_start':
        # Original betas and epsilon model. Start closer to the end of training
        # with nonzero alpha; this is a timestep sensitivity, not zero-SNR retraining.
        scheduler.timesteps = torch.from_numpy(np.arange(steps,0,-1)*(config['num_train_timesteps']//steps)-1)
    return scheduler


@torch.inference_mode()
def main():
    from src.datasets import load_pair, masks
    from src.metrics import evaluate
    from src.records import digest, dump, finish, grid
    from src.translation import choose, region_scores

    parser=argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--n',type=int,default=8)
    parser.add_argument('--steps',type=int,default=8)
    parser.add_argument('--third-mode',choices=['shifted_start','none'],default='shifted_start')
    args=parser.parse_args()
    root=Path('checkpoints/thera')
    start=time.monotonic()
    args.output.mkdir(parents=True,exist_ok=True)
    identity=dict(manifest=digest(args.manifest),n=args.n,steps=args.steps,third_mode=args.third_mode)
    config_file=args.output/'settings.json'
    if config_file.exists() and json.loads(config_file.read_text()) != identity:
        raise ValueError('Use a new output directory for changed settings')
    dump(config_file,identity)
    torch.set_num_threads(6)
    checkpoint=torch.load(root/'model.pt',weights_only=True,mmap=True,map_location='cpu')
    device='cpu'
    with torch.device('meta'):
        unet=UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(root/'merged_models/unet'),in_channels=8)
        adapter_type=text_adapter_class(Path('data/thera-textadapter.py'))
        adapter=adapter_type.from_config(adapter_type.load_config(root/'merged_models/adapter'))
    unet.load_state_dict(checkpoint['unet'],strict=True,assign=True)
    weights=checkpoint['llava_adapter']
    adapter.load_state_dict({k.removeprefix('adapter.'):v for k,v in weights.items() if k.startswith('adapter.')},
                            strict=True,assign=True)
    unet.eval()
    adapter.eval()
    vae=AutoencoderKL.from_pretrained(root/'stable-diffusion/vae',local_files_only=True,use_safetensors=True).eval()
    night=torch.load(root/'palettes/NIGHT.pt',weights_only=True,map_location=device)
    token=adapter(night.float().reshape(1,-1,4096)).sample
    empty_token=torch.zeros_like(token)
    rows=json.loads(args.manifest.read_text())
    size=(96,96)
    night_train=choose(rows,'night',10)
    dev=[r for r in rows if r['dataset']=='msrs' and r['split']=='dev' and r['day_night']=='night' and r['clean']]
    train_thermal=[load_pair(r,size)[1] for r in night_train]
    intensity_mean=float(np.mean(train_thermal))
    batch=torch.from_numpy(np.array(train_thermal))[:,None].expand(-1,3,-1,-1)*2-1
    dark=vae.encode(batch).latent_dist.mode().mean((0,2,3),keepdim=True)*vae.config.scaling_factor
    threshold=float(np.quantile([load_pair(r)[1] for r in dev],.97))
    test=[r for r in rows if r['dataset']=='msrs' and r['split']=='test' and r['day_night']=='night' and r['clean']][:args.n]
    result,pictures=[],[]
    schedule_file=root/'stable-diffusion/scheduler/scheduler_config.json'
    for r in test:
        rgb,truth=load_pair(r,size)
        annotation=masks(r,size)
        image=torch.from_numpy(rgb).permute(2,0,1)[None]*2-1
        rgb_latents=vae.encode(image).latent_dist.mode()*vae.config.scaling_factor
        noise=torch.randn(rgb_latents.shape,generator=torch.Generator().manual_seed(42))
        outputs={}
        variants=['original','dark_init']+([] if args.third_mode=='none' else [args.third_mode])
        for name in variants:
            cache=args.output/f'{r["sample_id"]}-{name}.npz'
            if cache.exists():
                with np.load(cache,allow_pickle=False) as saved:
                    outputs[name]=saved['prediction'],float(saved['seconds'])
                continue
            begin=time.monotonic()
            scheduler=make_scheduler(schedule_file,name,args.steps)
            state=noise.clone()
            if name=='dark_init':
                state=scheduler.add_noise(dark.expand_as(noise),noise,scheduler.timesteps[:1])
            for t in scheduler.timesteps:
                inputs=torch.cat([state,rgb_latents],1)
                without_rgb=torch.cat([state,torch.zeros_like(rgb_latents)],1)
                full=unet(inputs,t,encoder_hidden_states=token).sample
                no_text=unet(inputs,t,encoder_hidden_states=empty_token).sample
                no_img=unet(without_rgb,t,encoder_hidden_states=token).sample
                eps=(full+3.5*(full-no_text)+1.5*(full-no_img)).clamp(-5,5)
                state=scheduler.step(eps,t,state,eta=0.).prev_sample
            output=(vae.decode(state/vae.config.scaling_factor).sample/2+.5).clamp(0,1)
            pred=(output[0]*torch.tensor([.2126,.7152,.0722])[:,None,None]).sum(0).numpy()
            if not np.isfinite(pred).all():
                raise ValueError('Nonfinite predictions')
            outputs[name]=pred,time.monotonic()-begin
            partial=cache.with_suffix('.part.npz')
            np.savez_compressed(partial,prediction=pred,seconds=outputs[name][1])
            partial.replace(cache)
        base=outputs['original'][0]
        outputs['brightness_control'] = np.clip(base+intensity_mean-base.mean(),0,1),0.
        for name,(pred,timing) in outputs.items():
            result.append(dict(model=name,split='msrs_clean_prefix',id=r['sample_id'],seed=42,
                               **evaluate(pred,truth,rgb,threshold),**region_scores(pred,truth,annotation,threshold),
                               mean_intensity_ratio=pred.mean()/max(truth.mean(),1e-8),latency_seconds=timing))
        pictures.append([rgb,truth,*(x[0] for x in outputs.values())])
        print(r['sample_id'],[(k,round(v[1],2)) for k,v in outputs.items()],flush=True)
    grid(args.output/'predictions_private.png',pictures)
    finish(args.output,result,dict(reference='original',split_hash=digest(args.manifest),seeds=[42],
                                   checkpoint_revision='f06978ac1f99b167ecfa6d0b8a67a397fa7a6ce8',
                                   checkpoint_sha256=digest(root/'model.pt'),
                                   adapter_source_sha256=digest(Path('data/thera-textadapter.py')),
                                   steps=args.steps,size=size,threshold=threshold,
                                   brightness_target=intensity_mean,
                                   dark_train_ids=[r['sample_id'] for r in night_train]),start)


if __name__=='__main__':
    main()
