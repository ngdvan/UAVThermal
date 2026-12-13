"""Pilot RGB object and edge conditioning on frozen ThermalGen predictions."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import time
from xml.etree import ElementTree

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, gaussian_filter
import torch
from transformers import Florence2ForConditionalGeneration, Florence2Processor

from src.metrics import evaluate
from src.records import digest, dump, finish, grid
from scripts.transfer_dronevehicle import CROP

CLASSES = (
    ('car', r'\b(car|cars|sedan|suv|automobile|vehicle|vehicles)\b'),
    ('heavy_vehicle', r'\b(truck|trucks|bus|buses|van|vans|trailer|freight)\b'),
    ('person', r'\b(person|people|pedestrian|man|woman)\b'),
)
VARIANTS = {
    'thermalgen': (),
    'calibrated': ('base',),
    'rgb_edges': ('base', 'edges'),
    'object_context': ('base', 'objects'),
    'objects_and_edges': ('base', 'edges', 'objects'),
    'hot_weighted_objects_and_edges': ('base', 'edges', 'objects'),
    'shuffled_objects_and_edges': ('base', 'edges', 'shuffled'),
}
LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)


def prediction_index(folder):
    index = {}
    for path in sorted(folder.glob('*.npz')):
        with np.load(path, allow_pickle=False) as batch:
            for i, sample in enumerate(batch['ids'].tolist()):
                if sample in index:
                    raise ValueError(f'Duplicate prediction for {sample}')
                index[sample] = (path, i)
    return index


def evenly_spaced(ids, count):
    return [ids[i] for i in np.linspace(0, len(ids) - 1, count, dtype=int)]


def recognize(model, processor, rgb):
    image = Image.fromarray(rgb)
    task = '<OD>'
    inputs = processor(text=task, images=image, return_tensors='pt')
    token_ids = model.generate(**inputs, max_new_tokens=192, num_beams=1, do_sample=False)
    text = processor.batch_decode(token_ids, skip_special_tokens=False)[0]
    parsed = processor.post_process_generation(text, task=task, image_size=image.size)[task]
    return recognized_boxes(parsed)


def recognized_boxes(parsed):
    boxes = []
    for box, label in zip(parsed['bboxes'], parsed['labels']):
        for category, pattern in CLASSES:
            if re.search(pattern, label.lower()):
                boxes.append(dict(category=category, label=label, xyxy=list(box)))
                break
    return boxes


def spatial_planes(boxes, shape):
    h, w = shape
    planes = np.zeros((len(CLASSES), h, w), dtype=np.float32)
    names = [category for category, _ in CLASSES]
    for box in boxes:
        x0, y0, x1, y1 = (round(value) for value in box['xyxy'])
        x0, x1 = np.clip([x0, x1], 0, w)
        y0, y1 = np.clip([y0, y1], 0, h)
        planes[names.index(box['category']), y0:y1, x0:x1] = 1
    return gaussian_filter(planes, sigma=(0, .8, .8))


def design(rgb, thermal, boxes, variant):
    groups = VARIANTS[variant]
    lum = rgb @ LUMA
    thermal_low = gaussian_filter(thermal, 2.)
    base = [np.ones_like(thermal), thermal - .5, thermal_low - .5,
            np.full_like(thermal, lum.mean() - .5)]
    if 'edges' in groups:
        detail = lum - gaussian_filter(lum, 1.3)
        dy, dx = np.gradient(thermal_low)
        # Allow a separate coefficient at locations with thermal edge evidence.
        support = np.clip(np.hypot(dx, dy) * 20, 0, 1)
        base.extend([detail, detail * support])
    if 'objects' in groups or 'shuffled' in groups:
        for mask in spatial_planes(boxes, thermal.shape):
            base.extend([mask, mask * (thermal_low - .5)])
    return np.stack(base, axis=-1)


def fit(samples, variant, threshold, hot_weight=5.):
    xtx, xty = None, None
    for rgb, truth, thermal, boxes in samples:
        matrix = design(rgb, thermal[0], boxes, variant).reshape(truth.size, -1)[::4].astype(np.float64)
        target = (truth - thermal[0]).ravel()[::4]
        if variant == 'hot_weighted_objects_and_edges':
            weights = np.where(truth.ravel()[::4] >= threshold, hot_weight, 1.)
            gram, rhs = matrix.T @ (matrix * weights[:, None]), matrix.T @ (target * weights)
        else:
            gram, rhs = matrix.T @ matrix, matrix.T @ target
        xtx = gram if xtx is None else xtx + gram
        xty = rhs if xty is None else xty + rhs
    penalty = np.eye(len(xty)) * 12
    penalty[0, 0] = 0
    return np.linalg.solve(xtx + penalty, xty)


def vehicle_mask(split, sample, shape):
    h, w = shape
    mask = Image.new('L', (w, h))
    draw = ImageDraw.Draw(mask)
    path = Path('data/droneVehicle') / split / f'{split}labelr' / f'{sample}.xml'
    left, top, right, bottom = CROP
    for obj in ElementTree.parse(path).getroot().findall('object'):
        if obj.find('polygon') is not None:
            points = [(float(obj.findtext(f'polygon/x{i}')), float(obj.findtext(f'polygon/y{i}')))
                      for i in range(1, 5)]
        elif obj.find('bndbox') is not None:
            xmin, ymin, xmax, ymax = (float(obj.findtext(f'bndbox/{key}'))
                                      for key in ('xmin', 'ymin', 'xmax', 'ymax'))
            points = [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]
        else:
            continue
        draw.polygon([((x-left)*w/(right-left), (y-top)*h/(bottom-top)) for x, y in points], fill=1)
    return np.asarray(mask, dtype=bool)


def region_error(pred, truth, mask, ring):
    region = float(np.abs(pred[mask] - truth[mask]).mean()) if mask.any() else np.nan
    contrast = (float(abs((pred[mask].mean() - pred[ring].mean()) -
                          (truth[mask].mean() - truth[ring].mean())))
                if mask.any() and ring.any() else np.nan)
    return dict(vehicle_mae=region, vehicle_contrast_error=contrast)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    start = time.monotonic()
    args.output.mkdir(mode=0o700, parents=True)
    torch.set_num_threads(4)
    config = json.loads((args.run / 'config.json').read_text())
    summary = json.loads((args.run / 'summary.json').read_text())
    index = {split: prediction_index(args.run / folder) for split, folder in
             [('val', f"val-epoch-{summary['best_epoch']}"), ('test', 'test')]}
    for split, items in index.items():
        if set(items) != set(config['selected_ids'][split]):
            raise ValueError(f'{split} predictions differ from frozen split')
    # Calibration and development sets are disjoint. Avoid adjacent sampled
    # validation frames by placing calibration and development on opposite halves.
    validation = sorted(index['val'])
    midpoint = len(validation) // 2
    counts = (8, 8, 8) if args.smoke else (64, 32, 96)
    selection = {'calibration': evenly_spaced(validation[:midpoint], counts[0]),
                 'dev': evenly_spaced(validation[midpoint:], counts[1]),
                 'test': evenly_spaced(sorted(index['test']), counts[2])}
    dump(args.output / 'selection.json', selection)
    detector = Path('checkpoints/florence-native')
    processor = Florence2Processor.from_pretrained(detector, local_files_only=True)
    model = Florence2ForConditionalGeneration.from_pretrained(detector, local_files_only=True).eval()
    samples = {}
    with (args.output / 'detections.jsonl').open('w') as log, torch.inference_mode():
        for group, ids in selection.items():
            samples[group] = []
            for count, sample in enumerate(ids, 1):
                path, i = index['test' if group == 'test' else 'val'][sample]
                with np.load(path, allow_pickle=False) as batch:
                    rgb = batch['rgb'][i]
                    truth = batch['truth'][i].astype(np.float32) / 255
                    thermal = batch['transfer'][i].astype(np.float32) / 255
                boxes = recognize(model, processor, rgb)
                log.write(json.dumps(dict(split=group, id=sample, boxes=boxes)) + '\n')
                log.flush()
                samples[group].append((rgb.astype(np.float32) / 255, truth, thermal, boxes))
                if count == 1 or count % 8 == 0:
                    print(f'{group} {count}/{len(ids)} ({time.monotonic()-start:.1f}s)', flush=True)

    threshold = float(np.quantile([sample[1] for sample in samples['calibration']], .97))
    positive = {name: fit(samples['calibration'], name, threshold) for name in VARIANTS
                if name not in ('thermalgen', 'shuffled_objects_and_edges')}
    positive['shuffled_objects_and_edges'] = positive['objects_and_edges']
    dump(args.output / 'coefficients.json', {key: val.tolist() for key, val in positive.items()})
    rows, examples = [], []
    for group in ('dev', 'test'):
        subset = samples[group]
        shifted_boxes = [sample[3] for sample in subset[1:] + subset[:1]]
        for i, ((rgb, truth, thermal, boxes), sample) in enumerate(zip(subset, selection[group])):
            example = [rgb, truth]
            mask = vehicle_mask('test' if group == 'test' else 'val', sample, truth.shape)
            ring = binary_dilation(mask, iterations=3) & ~mask
            for j, seed in enumerate(config['inference_seeds']):
                for variant in VARIANTS:
                    pred = thermal[j]
                    if variant != 'thermalgen':
                        cue = shifted_boxes[i] if variant == 'shuffled_objects_and_edges' else boxes
                        residual = design(rgb, pred, cue, variant) @ positive[variant]
                        pred = np.clip(pred + residual, 0, 1)
                    rows.append(dict(model=variant, split=group, id=sample, seed=seed,
                                     **evaluate(pred, truth, rgb, threshold),
                                     **region_error(pred, truth, mask, ring)))
                    if j == 0 and variant != 'shuffled_objects_and_edges':
                        example.append(pred)
            if group == 'test' and i < 8:
                examples.append(example)
    grid(args.output / 'comparison_private.png', examples)
    counts = {group: dict(Counter(box['category'] for sample in values for box in sample[3]))
              for group, values in samples.items()}
    finish(args.output, rows, dict(reference='thermalgen', threshold=threshold,
           split_hash=digest(args.output / 'selection.json'), source_manifest_hashes=config['hashes'],
           base_adapter_sha256=summary['adapter_sha256'], detector_sha256=digest(detector/'model.safetensors'),
           evaluator_sha256=digest(Path(__file__)), object_counts=counts, inference_seeds=config['inference_seeds']),
           start)


if __name__ == '__main__':
    main()
