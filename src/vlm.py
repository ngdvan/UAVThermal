"""Offline caption generation and conservative structured-output parsing."""
import argparse
import json
from pathlib import Path
import re
import time

from PIL import Image


PROMPTS = {
    'free': 'Briefly describe the visible road scene, including any visible person or vehicle and their locations. Do not infer hidden objects.',
    'structured': ('Return only compact JSON with keys objects, environment, unknowns. List at most two visible objects of class person or vehicle. '
                   'Each object has class, bbox_or_region (left, center or right), visible_evidence, relative_heat_hypothesis (warmer, cooler or unknown), '
                   'and confidence (0 to 1). No temperatures or hidden objects. Use objects: [] when none are visible.'),
}


def one_caption(model, processor, photo, mode):
    import torch
    content = [{'type':'image'}, {'type':'text','text':PROMPTS[mode]}]
    rendered = processor.apply_chat_template([{'role':'user','content':content}],add_generation_prompt=True)
    inputs = processor(text=rendered,images=[photo],return_tensors='pt')
    with torch.inference_mode():
        tokens = model.generate(**inputs, do_sample=False, max_new_tokens=125 if mode=='structured' else 55)
    return processor.decode(tokens[0,inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()


def parse_caption(text, mode):
    if mode == 'free':
        classes = {'person':r'\b(?:persons?|people|pedestrians?|man|men|woman|women)\b',
                   'vehicle':r'\b(?:vehicles?|cars?|trucks?|buses|bus|vans?)\b'}
        positive = ' '.join(part for part in re.split(r'[.!?;]',text.lower())
                            if not re.search(r'\b(?:no|not|none|without)\b',part))
        return [dict(zip(('class','bbox_or_region'),(cls,'all'))) for cls,pattern in classes.items()
                if re.search(pattern,positive)], True
    try:
        payload = json.loads(text[text.index('{'):text.rindex('}')+1])
        objects = payload['objects']
        required = {'class','bbox_or_region','visible_evidence','relative_heat_hypothesis','confidence'}
        valid = (isinstance(objects,list) and len(objects)<=2 and {'environment','unknowns'}<=payload.keys()
                 and all(
                     isinstance(x,dict) and required<=x.keys()
                     and x['class'] in ('person','vehicle')
                     and x['bbox_or_region'] in ('left','center','right')
                     and isinstance(x['visible_evidence'],str)
                     and x['relative_heat_hypothesis'] in ('warmer','cooler','unknown')
                     and type(x['confidence']) in (int,float) and 0<=x['confidence']<=1 for x in objects
                 ))
        return (objects,True) if valid else ([],False)
    except (ValueError, KeyError, TypeError, AttributeError):
        return [],False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('paths',nargs='*')
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--limit',type=int,default=40)
    parser.add_argument('--offset',type=int,default=0)
    args = parser.parse_args()
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    torch.set_num_threads(4)
    processor = AutoProcessor.from_pretrained(args.checkpoint,trust_remote_code=False,local_files_only=True)
    processor.image_processor.do_image_splitting = False
    processor.image_processor.size = {'longest_edge':512}
    model = AutoModelForImageTextToText.from_pretrained(
        args.checkpoint,trust_remote_code=False,local_files_only=True,dtype=torch.float32).eval()
    paths = args.paths
    if args.manifest:
        rows = json.loads(args.manifest.read_text())
        paths = [r['rgb_path'] for r in rows if r['split']=='test' and r['day_night']=='night'][args.offset:args.offset+args.limit]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    completed = set()
    if args.output.exists():
        completed = {(r['path'],r['mode']) for r in map(json.loads,args.output.read_text().splitlines())}
    with args.output.open('a') as stream:
        for path in paths:
            with Image.open(path) as raw:
                photo = raw.convert('RGB')
                photo.thumbnail((384,384))
            for mode in PROMPTS:
                if (path,mode) in completed:
                    continue
                start = time.monotonic()
                caption = one_caption(model,processor,photo,mode)
                objects,valid = parse_caption(caption,mode)
                stream.write(json.dumps(dict(path=path,mode=mode,output=caption,objects=objects,
                                             schema_valid=valid,elapsed=time.monotonic()-start))+'\n')
                stream.flush()


if __name__ == '__main__':
    main()
