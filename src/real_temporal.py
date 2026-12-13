"""Test recursive RGB-flow smoothing on paired thermal video sequences."""
import argparse
import itertools
import json
from pathlib import Path
import time

import imageio_ffmpeg
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from skimage.registration import optical_flow_tvl1
import torch

from src.records import digest, dump, finish, grid, write_csv
from src.translation import Translator, infer, tensor


def read_video(path, frames):
    reader=imageio_ffmpeg.read_frames(str(path),pix_fmt='rgb24',output_params=['-vf','scale=96:72:flags=bilinear'])
    try:
        meta=next(reader)
        arrays=[np.frombuffer(frame,np.uint8).reshape(72,96,3)
                for i,frame in enumerate(itertools.islice(reader,16+4*frames))
                if i>=16 and (i-16)%4==0]
    finally:
        reader.close()
    return np.asarray(arrays,dtype='float32')/255,meta


def warp_coordinates(previous,current):
    # Backward flow indexes the previous frame at each current-frame pixel.
    back=optical_flow_tvl1(current,previous,num_warp=3,num_iter=5)
    forward=optical_flow_tvl1(previous,current,num_warp=3,num_iter=5)
    grid_y,grid_x=np.indices(current.shape)
    grid_y,grid_x=grid_y+back[0],grid_x+back[1]
    coords=[grid_y,grid_x]
    closure=np.stack([map_coordinates(layer,coords,order=1,mode='nearest') for layer in forward])+back
    valid=((grid_y>=1)&(grid_y<current.shape[0]-1)&(grid_x>=1)&(grid_x<current.shape[1]-1)
           &(np.linalg.norm(closure,axis=0)<.8))
    return coords,valid


def read_frame_sequence(record, frame_limit):
    pairs = record['pairs'][:frame_limit]
    if len(pairs) < 2 or any(a['index'] >= b['index'] for a, b in zip(pairs, pairs[1:])):
        raise ValueError(f"Expected at least two ordered pairs for {record['clip']}")
    rgb, thermal, verified = [], [], []
    for pair in pairs:
        with Image.open(pair['rgb']) as visible, Image.open(pair['thermal']) as infrared:
            if visible.size != infrared.size:
                raise ValueError(f"Paired frame dimensions differ for {pair['rgb']}")
            if infrared.mode not in {'L', 'RGB', 'YCbCr'}:
                raise ValueError(f"Unsupported thermal encoding: {infrared.mode}")
            for image, frames in [(visible, rgb), (infrared, thermal)]:
                frames.append(np.asarray(image.convert('RGB').resize((96,72), Image.Resampling.BILINEAR)))
            verified.append(dict(pair, source_size=list(visible.size),
                                 rgb_sha256=digest(pair['rgb']), thermal_sha256=digest(pair['thermal'])))
    metadata = dict(record, pairs=verified, frame_indices=[pair['index'] for pair in pairs])
    return np.asarray(rgb,dtype='float32')/255, np.asarray(thermal,dtype='float32')/255, metadata


def read_m3svd(clip, frame_limit):
    mate=clip.parents[1]/'infrared_Enhance'/clip.name
    rgb,rgb_meta=read_video(clip,frame_limit)
    thermal,thermal_meta=read_video(mate,frame_limit)
    if (len(rgb)!=len(thermal) or len(rgb)<frame_limit or
            rgb_meta['fps']!=thermal_meta['fps'] or rgb_meta['source_size']!=thermal_meta['source_size']):
        raise ValueError(f'Pair metadata or decode length mismatch for {clip.name}')
    metadata = dict(clip=clip.stem,visible=str(clip),thermal=str(mate),
                    split='m3svd_author_test',rgb_sha256=digest(clip),thermal_sha256=digest(mate),
                    fps=rgb_meta['fps'],source_size=rgb_meta['source_size'],
                    frame_indices=list(range(16,16+4*frame_limit,4)),
                    source='https://github.com/Linfeng-Tang/M3SVD',radiometric=False)
    return rgb, thermal, metadata


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--frame-manifest',type=Path,help='JSON list of ordered paired image sequences')
    args=parser.parse_args()
    start=time.monotonic()
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    state=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    generator=Translator().to(memory_format=torch.channels_last).eval()
    generator.load_state_dict(state['model'])
    if args.frame_manifest:
        clips=json.loads(args.frame_manifest.read_text())
        read_clip=read_frame_sequence
    else:
        clips=sorted(Path('data/m3svd/video/test/visible_Enhance').glob('*.mp4'))
        read_clip=read_m3svd
    if args.smoke:
        clips=clips[:2]
    frame_limit=8 if args.smoke else 30
    per_clip,per_pair,manifest,pictures=[],[],[],[]
    for clip in clips:
        rgb,thermal,metadata=read_clip(clip,frame_limit)
        visible=rgb.mean(axis=3)
        truth=thermal@np.array([.2126,.7152,.0722],dtype='float32')
        per_frame=infer(generator,tensor(rgb))
        variants=dict(independent=per_frame,unwarped_ema=per_frame.copy(),flow_ema=per_frame.copy(),
                      reference_observed=truth)
        warps=[]
        for i in range(1,len(visible)):
            coords,valid=warp_coordinates(visible[i-1],visible[i])
            warps.append((coords,valid))
            variants['unwarped_ema'][i]=.5*(per_frame[i]+variants['unwarped_ema'][i-1])
            warped=map_coordinates(variants['flow_ema'][i-1],coords,order=1,mode='nearest')
            variants['flow_ema'][i][valid]=.5*(per_frame[i][valid]+warped[valid])
        for name,frames in variants.items():
            flicker,change_error,coverage=[],[],[]
            indices = metadata['frame_indices']
            frame_mae = np.abs(frames-truth).mean(axis=(1,2))
            per_pair.append(dict(model=name, clip=metadata['clip'], frame_index=indices[0],
                                 mae=frame_mae[0]))
            for i,(coords,valid) in enumerate(warps,1):
                old=map_coordinates(frames[i-1],coords,order=1,mode='nearest')
                true_old=map_coordinates(truth[i-1],coords,order=1,mode='nearest')
                actual=truth[i]-true_old
                predicted=frames[i]-old
                stable=valid&(np.abs(actual)<.02)
                dynamic=valid&(np.abs(actual)>.04)
                stable_error = np.abs(predicted[stable]).mean() if stable.any() else np.nan
                dynamic_error = np.abs(actual[dynamic]-predicted[dynamic]).mean() if dynamic.any() else np.nan
                if np.isfinite(stable_error):
                    flicker.append(stable_error)
                if np.isfinite(dynamic_error):
                    change_error.append(dynamic_error)
                coverage.append(valid.mean())
                per_pair.append(dict(model=name, clip=metadata['clip'], frame_index=indices[i],
                                     previous_index=indices[i-1], mae=frame_mae[i],
                                     coverage=coverage[-1], warp_flicker=stable_error,
                                     thermal_change_mae=dynamic_error, stable_pixels=stable.sum(),
                                     dynamic_pixels=dynamic.sum()))
            per_clip.append(dict(model=name,split=metadata['split'],id=metadata['clip'],seed=state['seed'],
                                 mae=np.abs(frames-truth).mean(),
                                 warp_flicker=np.mean(flicker) if flicker else np.nan,
                                 thermal_change_mae=np.mean(change_error) if change_error else np.nan,
                                 coverage=np.mean(coverage)))
        manifest.append(metadata)
        middle = len(rgb)//2
        pictures.append([rgb[middle],truth[middle],
                         *(frames[middle] for frames in list(variants.values())[:3])])
        print(metadata['clip'],len(rgb),flush=True)
    if not manifest:
        raise ValueError('No extracted video pairs')
    grid(args.output/'clips_private.png',pictures)
    dump(args.output/'manifest.json',manifest)
    write_csv(args.output/'per_frame.csv',per_pair)
    finish(args.output,per_clip,dict(reference='independent',split_hash=digest(args.output/'manifest.json'),
                                     checkpoint_sha256=digest(args.checkpoint),resolution=[96,72],seed=state['seed'],
                                     frame_count=sum(len(r['frame_indices']) for r in manifest),
                                     flow='RGB TV-L1 with forward/backward check'),start)


if __name__=='__main__':
    main()
