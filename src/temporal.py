"""Synthetic reprojection test using the C checkpoint and exact camera geometry."""
import argparse
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import map_coordinates
import torch

from src.geometry import Flow, condition, tensor
from src.records import digest, finish, grid
from src.scene import normalize, render


def reproject(old, new, values):
    size = len(new['depth'])
    y,x = np.indices((size,size))+.5
    pose = new['pose']
    focal = pose['intrinsics'][0][0]
    rays = normalize(np.stack([(x-size/2)/focal,(y-size/2)/focal,np.ones_like(x)],-1))
    world = (rays @ np.array(pose['camera_to_world_rotation']).T)*new['depth'][...,None]
    world += pose['position_m']
    old_pose = old['pose']
    camera = (world-old_pose['position_m']) @ np.array(old_pose['camera_to_world_rotation'])
    denom = np.maximum(camera[...,2],1e-9)
    u = camera[...,0]*focal/denom + size/2 - .5
    v = camera[...,1]*focal/denom + size/2 - .5
    sampled_depth = map_coordinates(old['depth'],[v,u],order=1,mode='constant',cval=0)
    sampled_id = map_coordinates(old['ids'],[v,u],order=0,mode='constant',cval=0)
    valid = ((camera[...,2] > 0) & (sampled_id == new['ids']) & (new['ids'] != 0)
             & (np.abs(sampled_depth-np.linalg.norm(camera,axis=-1))<.13))
    return map_coordinates(values,[v,u],order=1,mode='constant',cval=0),valid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True,exist_ok=True)
    model = Flow().eval()
    with torch.serialization.safe_globals([]):
        state = torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    model.load_state_dict(state['weights'])
    rows = []
    for sequence in range(8):
        frames = [render(2000+sequence,azimuth=-.58+i*.085,heat=12. if i>=6 else 0.,size=48)
                  for i in range(12)]
        features = tensor([condition(f,'rgb_depth_semantic_prior') for f in frames])
        generator = torch.Generator().manual_seed(42+sequence)
        independent = torch.randn(12,1,48,48,generator=generator)
        results = {}
        with torch.inference_mode():
            for name,noise in [('independent',independent),('shared_seed',independent[:1].expand_as(independent))]:
                latent = noise.clone()
                for i in range(16):
                    latent += model(features,latent,torch.full((12,1,1,1),i/16))/16
                results[name] = latent[:,0].clamp(0,1).numpy()
        corrected = results['independent'].copy()
        for i in range(1,len(frames)):
            previous, valid = reproject(frames[i-1],frames[i],corrected[i-1])
            corrected[i][valid] = .5*(corrected[i][valid]+previous[valid])
        results['pose_blend'] = corrected
        results['physical_proxy'] = np.stack([f['proxy'] for f in frames])
        if sequence==0:
            grid(args.output/'sequence.png',[[f['rgb'],f['thermal'],*(p[i] for p in results.values())]
                                             for i,f in enumerate(frames)])
        for name,predictions in results.items():
            stable, changes, persist, coverage = [], [], [], []
            for i in range(1,len(frames)):
                old,target = frames[i-1],frames[i]
                old_pred,valid = reproject(old,target,predictions[i-1])
                truth_old,_ = reproject(old,target,old['thermal'])
                true_change = target['thermal']-truth_old
                pred_change = predictions[i]-old_pred
                coverage.append(valid.mean())
                still = valid & (np.abs(true_change)<.015)
                jump = valid & (target['ids']==2) & (i==6)
                stable.append(np.abs(pred_change[still]).mean())
                hot = still & (truth_old >= .48) & (target['thermal'] >= .48)
                if hot.any():
                    persist.append(((old_pred[hot]>=.48)&(predictions[i][hot]>=.48)).mean())
                if jump.any():
                    changes.append(np.mean(pred_change[jump])-np.mean(true_change[jump]))
            truth=np.stack([f['thermal'] for f in frames])
            rows.append(dict(model=name,split='procedural',id=sequence,seed=state['seed'],
                             mae=float(np.abs(predictions-truth).mean()),warp_flicker=np.mean(stable),
                             heat_jump_bias=np.mean(changes) if changes else np.nan,
                             hot_persistence=np.mean(persist) if persist else np.nan,coverage=np.mean(coverage)))
    finish(args.output,rows,dict(reference='independent',checkpoint_sha256=digest(args.checkpoint),
                                sequences=8,frames=12,source='procedural; 12 K prior step at frame 6',
                                split_hash=None),start)


if __name__=='__main__':
    main()
