"""Validate and freeze paired data while preserving source bytes."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from scipy.fft import dctn

from src.records import digest, dump, grid

MSRS_REV = '5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5'
SEGFLY_REV = '3b8fd22435d3cbc9df1e208ecba2e05d231c9c4b'


def phash(path):
    with Image.open(path) as im:
        low = dctn(np.asarray(im.convert('L').resize((32,32)),float))[:8,:8].ravel()[1:]
    return int(''.join('1' if x else '0' for x in low>np.median(low)),2)


def inspect(dataset, sample, rgb, ir, annotation, official, split, day_night,
            source, license_status, scene=None, altitude=None):
    with Image.open(rgb) as vis, Image.open(ir) as thermal:
        vis.load()
        thermal.load()
        if vis.size != thermal.size:
            raise ValueError(f'Dimensions differ for {sample}: {vis.size} and {thermal.size}')
        bits = 16 if thermal.mode.startswith('I;16') else 8 if thermal.mode in ('L','RGB','P') else None
        if bits is None:
            raise ValueError(f'Unhandled thermal image mode {thermal.mode}')
        row = dict(dataset=dataset,sample_id=sample,sequence_site=scene,timestamp=None,
                   rgb_path=str(rgb),thermal_path=str(ir),annotation_path=str(annotation) if annotation else None,
                   official_split=official,split=split,day_night=day_night,
                   domain='aerial' if dataset=='segfly' else 'ground',camera_sensor=None,
                   width=vis.width,height=vis.height,thermal_mode=thermal.mode,thermal_format=thermal.format,
                   thermal_bit_depth=bits,radiometric=False,alignment_quality='publisher_registered',
                   pose_environment={'altitude':altitude} if altitude else None,
                   source=source,license=license_status,rgb_sha256=digest(rgb),thermal_sha256=digest(ir),
                   annotation_sha256=digest(annotation) if annotation else None,
                   phash_rgb=phash(rgb),phash_ir=phash(ir))
    return row


def load_pair(row, size=(96,72)):
    # Bilinear common-resolution, dimensions selected for MSRS 4:3.
    with Image.open(row['rgb_path']) as rgb, Image.open(row['thermal_path']) as ir:
        color = np.asarray(rgb.convert('RGB').resize(size,Image.Resampling.BILINEAR),dtype=np.float32)/255
        scale = 65535 if row['thermal_bit_depth'] == 16 else 255
        if scale == 255:
            ir = ir.convert('L')
        else:
            ir = ir.convert('F')
        thermal = np.asarray(ir.resize(size,Image.Resampling.BILINEAR),dtype=np.float32)/scale
    return color,thermal


def masks(row, size=(96,72)):
    output = np.zeros((2,size[1],size[0]),dtype=bool)
    if not row['annotation_path']:
        return output
    if row['dataset']=='msrs':
        with Image.open(row['annotation_path']) as mask:
            ids = np.asarray(mask.resize(size,Image.Resampling.NEAREST))
        output[0],output[1] = ids==2,ids==1
    elif row['dataset']=='llvip':
        for obj in ET.parse(row['annotation_path']).iterfind('object'):
            b = obj.find('bndbox')
            x1,y1,x2,y2 = (float(b.findtext(k)) for k in ('xmin','ymin','xmax','ymax'))
            left,right = round(x1*size[0]/row['width']),round(x2*size[0]/row['width'])
            top,bottom = round(y1*size[1]/row['height']),round(y2*size[1]/row['height'])
            output[0,max(0,top):max(0,bottom),max(0,left):max(0,right)] = True
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    rows, failures = [], []
    root = Path('data/msrs')
    for rgb in sorted(root.glob('*/vi/*.png')):
        official = rgb.parent.parent.name
        ir = root/official/'ir'/rgb.name
        annotation = root/official/'Segmentation_labels'/rgb.name
        block = int(rgb.stem[:-1])//60
        split = 'dev' if official=='train' and block%5==1 else official
        row = inspect('msrs',rgb.stem,rgb,ir,annotation,official,split,
                      'night' if rgb.stem.endswith('N') else 'day',
                      f'https://github.com/Linfeng-Tang/MSRS/tree/{MSRS_REV}',
                      'public author release; no explicit dataset license located')
        row['filename_block_proxy'] = block
        rows.append(row)
    if not rows:
        raise ValueError('No MSRS data found')
    for dataset in ('llvip','segfly'):
        index = Path('data')/dataset/'index.json'
        if not index.exists():
            continue
        for item in json.loads(index.read_text()):
            try:
                if dataset=='llvip':
                    row = inspect(dataset,item['id'],item['rgb'],item['ir'],item['label'],'test','test',None,
                                  'https://github.com/bupt-ai-cz/LLVIP/blob/main/download_dataset.md',
                                  'LLVIP noncommercial research terms')
                    row['filename_block_proxy'] = item['id'][:2]
                else:
                    row = inspect(dataset,item['id'],item['paths']['RGB_aligned'],item['paths']['image'],
                                  None,'publisher scene_09 val/test','test',None,
                                  f'https://huggingface.co/datasets/markus-42/SegFly/tree/{SEGFLY_REV}',
                                  'CC BY-NC-SA 4.0',item['scene'],item['altitude'])
                rows.append(row)
            except (ValueError,OSError) as error:
                failures.append({'dataset':dataset,'id':item['id'],'reason':str(error)})
    priority = {'train':0,'dev':1,'test':2}
    matches, excluded = [], set()
    for a,b in combinations(rows,2):
        if a['dataset']!=b['dataset']:
            continue
        distances = [(a[k]^b[k]).bit_count() for k in ('phash_rgb','phash_ir')]
        exact = any(a[k]==b[k] for k in ('rgb_sha256','thermal_sha256'))
        if exact or max(distances)<=5:
            matches.append(dict(dataset=a['dataset'],a=a['sample_id'],b=b['sample_id'],
                                splits=[a['split'],b['split']],exact=exact,distances=distances))
            if a['split']!=b['split'] or a['split']=='test':
                loser = max((a,b),key=lambda r:(priority[r['split']],r['sample_id']))
                excluded.add((loser['dataset'],loser['sample_id']))
    for row in rows:
        row['clean'] = (row['dataset'],row['sample_id']) not in excluded
    dump(args.output/'manifest.json',rows)
    dump(args.output/'leakage.json',{'matches':matches,'exclusions':sorted(excluded),'decoding_failures':failures})
    for dataset in sorted({r['dataset'] for r in rows}):
        examples = [r for r in rows if r['dataset']==dataset and r['split']=='test'][:12]
        if examples:
            grid(args.output/f'{dataset}_contact.png',[list(load_pair(r,(224,168))) for r in examples])
    print(Counter((r['dataset'],r['split'],r['day_night'],r['clean']) for r in rows))
    print(f'Manifest SHA-256 {digest(args.output/"manifest.json")}')


if __name__=='__main__':
    main()
