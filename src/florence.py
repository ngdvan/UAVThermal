"""Local Florence-2 caption and object-region baseline for direction B."""
import argparse
import json
from pathlib import Path
import time

from PIL import Image
import torch
from transformers import Florence2ForConditionalGeneration, Florence2Processor

from src.vlm import parse_caption


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--limit',type=int,default=37)
    args = parser.parse_args()
    torch.set_num_threads(4)
    processor = Florence2Processor.from_pretrained(args.checkpoint,local_files_only=True)
    model = Florence2ForConditionalGeneration.from_pretrained(args.checkpoint,local_files_only=True).eval()
    rows = json.loads(args.manifest.read_text())
    test = [r for r in rows if r['dataset']=='msrs' and r['split']=='test'
            and r['day_night']=='night' and r['clean']][:args.limit]
    complete = set()
    if args.output.exists():
        complete = {(r['path'],r['mode']) for r in map(json.loads,args.output.read_text().splitlines())}
    with args.output.open('a') as stream, torch.inference_mode():
        for row in test:
            path = row['rgb_path']
            with Image.open(path) as im:
                photo = im.convert('RGB')
            for mode,task in [('free','<CAPTION>'),('structured','<OD>')]:
                if (path,mode) in complete:
                    continue
                start=time.monotonic()
                inputs=processor(text=task,images=photo,return_tensors='pt')
                ids=model.generate(**inputs,max_new_tokens=90,num_beams=1,do_sample=False)
                text=processor.batch_decode(ids,skip_special_tokens=False)[0]
                parsed=processor.post_process_generation(text,task=task,image_size=photo.size)[task]
                if mode=='free':
                    objects,valid=parse_caption(parsed,mode)
                else:
                    objects = []
                    for box,name in zip(parsed['bboxes'],parsed['labels']):
                        found,_ = parse_caption(name,'free')
                        region = ('left','center','right')[min(2,max(0,int(3*(box[0]+box[2])/2/photo.width)))]
                        for item in found:
                            objects.append(dict(class_name=item['class'],bbox_or_region=region,
                                                visible_evidence=f'Florence OD label {name}',
                                                relative_heat_hypothesis='unknown',confidence=None))
                    for item in objects:
                        item['class']=item.pop('class_name')
                    valid=True
                stream.write(json.dumps(dict(path=path,mode=mode,output=text,objects=objects,
                                             schema_valid=valid,elapsed=time.monotonic()-start))+'\n')
                stream.flush()


if __name__=='__main__':
    main()
