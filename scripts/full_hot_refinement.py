"""Select stronger hot weighting, fuse all test images, and score aligned pairs."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib.util import find_spec
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

# Reuse the pinned detector already installed in the CPU research environment.
# Keep the CUDA environment's torch, torchvision and core packages first.
if find_spec('transformers') is None:
    version = f'{sys.version_info.major}.{sys.version_info.minor}'
    sys.path.append(str(Path(__file__).resolve().parents[1] / '.venv' / 'lib'
                        / f'python{version}' / 'site-packages'))

from scipy.ndimage import binary_dilation
from transformers import Florence2ForConditionalGeneration, Florence2Processor

from scripts.refine_dronevehicle import (
    design, fit, prediction_index, recognized_boxes, region_error, vehicle_mask,
)
from scripts.transfer_dronevehicle import Pairs, SIZE, encode, load_adapters, network, sample
from src.metrics import evaluate
from src.records import digest, dump, finish, grid, write_csv

BASE = Path('runs/dronevehicle-transfer-full')
PILOT = Path('runs/rgb-refinement-pilot')
MANIFEST = Path('runs/dronevehicle-transfer-manifest/test.json')
DETECTOR = Path('checkpoints/florence-native')
VARIANT = 'hot_weighted_objects_and_edges'
SEEDS = (42, 123, 2026)


def refined(rgb, thermal, boxes, weights):
    return np.clip(thermal + design(rgb, thermal, boxes, VARIANT) @ weights, 0, 1)


def calibration(args):
    args.output.mkdir(mode=0o700, parents=True)
    selection = json.loads((PILOT / 'selection.json').read_text())
    detections = {(r['split'], r['id']): r['boxes'] for r in
                  map(json.loads, (PILOT / 'detections.jsonl').read_text().splitlines())}
    summary = json.loads((BASE / 'summary.json').read_text())
    index = prediction_index(BASE / f"val-epoch-{summary['best_epoch']}")
    sets = defaultdict(list)
    for split in ('calibration', 'dev'):
        for key in selection[split]:
            path, i = index[key]
            with np.load(path, allow_pickle=False) as data:
                sets[split].append((data['rgb'][i] / np.float32(255),
                                   data['truth'][i] / np.float32(255),
                                   data['transfer'][i] / np.float32(255), detections[split, key]))
    threshold = float(np.quantile([item[1] for item in sets['calibration']], .97))
    results, coefficients = [], {}
    for weight in (5, 10, 20, 40):
        beta = fit(sets['calibration'], VARIANT, threshold, weight)
        coefficients[weight] = beta.tolist()
        rows = [evaluate(refined(rgb, pred, boxes, beta), truth, rgb, threshold)
                for rgb, truth, thermal, boxes in sets['dev'] for pred in thermal]
        metrics = {key: float(np.nanmean([r[key] for r in rows])) for key in
                   ('hot_recall', 'hot_precision', 'ssim', 'psnr', 'false_hot', 'predicted_hot_fraction')}
        results.append(dict(weight=weight, **metrics))
        print(results[-1], flush=True)
    stronger = [row for row in results if row['weight'] > 5]
    selected = max(stronger, key=lambda row: (row['hot_recall'], row['ssim']))
    write_csv(args.output / 'development_weight_sweep.csv', results)
    dump(args.output / 'fusion_config.json', dict(
        selected_hot_weight=selected['weight'], threshold=threshold,
        coefficients=coefficients, calibration_ids=selection['calibration'], dev_ids=selection['dev'],
        test_manifest_sha256=digest(MANIFEST), base_adapter_sha256=digest(BASE/'best.pt'),
        detector_sha256=digest(DETECTOR/'model.safetensors'),
        evaluator_sha256=digest(Path(__file__)), inference_seeds=list(SEEDS)))


def detect(model, processor, rgb):
    images = [Image.fromarray(image) for image in rgb]
    task = '<OD>'
    inputs = processor(text=[task] * len(images), images=images, return_tensors='pt')
    inputs = {key: value.to('cuda', dtype=torch.float16) if value.is_floating_point()
              else value.to('cuda') for key, value in inputs.items()}
    tokens = model.generate(**inputs, max_new_tokens=192, num_beams=1, do_sample=False)
    texts = processor.batch_decode(tokens, skip_special_tokens=False)
    return [recognized_boxes(processor.post_process_generation(
        text, task=task, image_size=image.size)[task]) for text, image in zip(texts, images)]


def atomic_npz(path, **arrays):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez(stream, **arrays)
    temporary.replace(path)


def infer(args):
    start = time.monotonic()
    out = args.output
    config = json.loads((out/'fusion_config.json').read_text())
    if digest(MANIFEST) != config['test_manifest_sha256']:
        raise ValueError('Test manifest changed since the weight sweep')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the full detector run')
    prediction_folder = out / args.stage
    prediction_folder.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    rows = json.loads(MANIFEST.read_text())
    if args.stage == 'smoke':
        rows = [next(row for row in rows if row['eligible']),
                *[row for row in rows if not row['eligible']][:args.batch-1]]
    index = prediction_index(BASE/'test')
    if set(index) != {r['id'] for r in json.loads(MANIFEST.read_text()) if r['eligible']}:
        raise ValueError('Existing scored predictions do not match the test manifest')
    processor = Florence2Processor.from_pretrained(DETECTOR, local_files_only=True)
    detector = Florence2ForConditionalGeneration.from_pretrained(
        DETECTOR, local_files_only=True, dtype=torch.float16).eval().cuda()
    thermal, adapters = network()
    load_adapters(adapters, torch.load(BASE/'best.pt', weights_only=True, map_location='cpu')['adapters'])
    betas = [np.array(config['coefficients'][str(weight)])
             for weight in (5, config['selected_hot_weight'])]

    batch_times = []
    with torch.inference_mode():
        for offset in range(0, len(rows), args.batch):
            records = rows[offset:offset+args.batch]
            ids = [row['id'] for row in records]
            target = prediction_folder/f'{ids[0]}.npz'
            if target.exists():
                with np.load(target, allow_pickle=False) as saved:
                    if saved['ids'].tolist() != ids:
                        raise ValueError('Existing batch has a different sample selection')
                continue
            begin = time.monotonic()
            rgb, truth, base, fresh = [], [], [], []
            for row in records:
                key = row['id']
                if key in index:
                    path, i = index[key]
                    with np.load(path, allow_pickle=False) as cache:
                        rgb.append(cache['rgb'][i])
                        truth.append(cache['truth'][i])
                        base.append(cache['transfer'][i])
                else:
                    _, image, reference = Pairs([row])[0]
                    fresh.append(len(rgb))
                    rgb.append(image)
                    truth.append(reference)
                    base.append(None)
            rgb = np.stack(rgb)
            if fresh:
                latent = encode(thermal.model, torch.from_numpy(rgb[fresh]))
                generated = sample(thermal, latent, SEEDS[0])
                for i, pred in zip(fresh, generated):
                    base[i] = np.broadcast_to(pred, (len(SEEDS), *pred.shape))
            boxes = detect(detector, processor, rgb)
            results = np.empty((2, len(rgb), len(SEEDS), rgb.shape[1], rgb.shape[2]),
                               dtype=np.uint8)
            for i, (image, generated, b, record) in enumerate(zip(rgb, base, boxes, records)):
                seeds_to_process = len(SEEDS) if record['eligible'] else 1
                normalized = image / np.float32(255)
                for j in range(seeds_to_process):
                    pred = generated[j] / np.float32(255)
                    matrix = design(normalized, pred, b, VARIANT)
                    for k, beta in enumerate(betas):
                        results[k, i, j] = np.round(np.clip(pred + matrix @ beta, 0, 1)*255)
                if seeds_to_process == 1:
                    results[:, i, 1:] = results[:, i, :1]
            atomic_npz(target, ids=ids, rgb=rgb, truth=np.stack(truth), thermalgen=np.stack(base),
                       weight5=results[0], strong=results[1], boxes=json.dumps(boxes),
                       eligible=[row['eligible'] for row in records])
            batch_times.append(time.monotonic()-begin)
            if offset == 0 or offset//args.batch % 10 == 0 or offset+args.batch >= len(rows):
                print(f'{args.stage} {offset+len(ids)}/{len(rows)}; batch {batch_times[-1]:.2f}s; '
                      f'elapsed {time.monotonic()-start:.1f}s', flush=True)
    dump(out/f'{args.stage}_runtime.json', dict(elapsed_seconds=time.monotonic()-start,
         new_batches=len(batch_times), batch_size=args.batch, torch_version=torch.__version__,
         peak_cuda_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
         evaluator_sha256=digest(Path(__file__))))


def score_batch(path, *, target, threshold, strong_weight, example_ids):
    examples, records = [], []
    with np.load(path, allow_pickle=False) as batch:
        ids = batch['ids'].tolist()
        eligibility = batch['eligible'].tolist()
        rgb, truth, baseline, weight5, strong = (
            batch[name] for name in ('rgb', 'truth', 'thermalgen', 'weight5', 'strong'))
    for i, key in enumerate(ids):
        Image.fromarray(strong[i, 0]).save(target/f'{key}.png')
        if not eligibility[i]:
            continue
        image, reference = rgb[i]/255, truth[i]/255
        mask = vehicle_mask('test', key, reference.shape)
        ring = binary_dilation(mask, iterations=3) & ~mask
        base, weak, fused = baseline[i]/255, weight5[i]/255, strong[i]/255
        if key in example_ids:
            examples.append([image, reference, base[0], weak[0], fused[0]])
        for j, seed in enumerate(SEEDS):
            for name, prediction in [('thermalgen', base[j]), ('hot_5x', weak[j]),
                                     (f'hot_{strong_weight}x', fused[j])]:
                records.append(dict(model=name, split='test', id=key, seed=seed,
                                    **evaluate(prediction, reference, image, threshold),
                                    **region_error(prediction, reference, mask, ring)))
    return list(zip(ids, eligibility)), records, examples


def score(args):
    start = time.monotonic()
    out = args.output
    cfg = json.loads((out/'fusion_config.json').read_text())
    canonical = {r['id']: r['eligible'] for r in json.loads(MANIFEST.read_text())}
    target = out/'refined_seed42'
    target.mkdir(exist_ok=True)
    example_ids = [key for key, eligible in sorted(canonical.items()) if eligible][:8]
    examples, ids, records = [], [], []
    worker = partial(score_batch, target=target, threshold=cfg['threshold'],
                     strong_weight=cfg['selected_hot_weight'], example_ids=set(example_ids))
    with ProcessPoolExecutor(max_workers=8) as pool:
        for batch_ids, batch_records, batch_examples in pool.map(
                worker, sorted((out/'infer').glob('*.npz'))):
            for key, eligible in batch_ids:
                if eligible != canonical[key]:
                    raise ValueError(f'Alignment status changed for {key}')
                ids.append(key)
            records.extend(batch_records)
            examples.extend(batch_examples)
    if sorted(ids) != sorted(canonical):
        raise ValueError('Full prediction batch IDs do not match the test manifest')
    if len(records) != sum(canonical.values()) * len(SEEDS) * 3:
        raise ValueError('Incomplete paired evaluation')
    grid(out/'comparison_private.png', examples)
    with Image.open(out/'comparison_private.png') as panels:
        labeled = Image.new('RGB', (panels.width, panels.height+30), '#202730')
        labeled.paste(panels, (0, 30))
        headings = ('RGB input', 'Recorded infrared', 'Fine-tuned ThermalGen',
                    'Hot-weighted 5x', f"Hot-weighted {cfg['selected_hot_weight']}x")
        draw = ImageDraw.Draw(labeled)
        for i, name in enumerate(headings):
            draw.text((i*SIZE[0]+SIZE[0]//2, 15), name, anchor='mm', fill='white')
        labeled.save(out/'comparison_labeled.png')
    finish(out, records, dict(reference='hot_5x', num_outputs=len(ids),
           scored_pairs=sum(canonical.values()), threshold=cfg['threshold'],
           selected_hot_weight=cfg['selected_hot_weight'], split_hash=digest(MANIFEST),
           fusion_config_sha256=digest(out/'fusion_config.json')), start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('calibrate', 'smoke', 'infer', 'score'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--batch', type=int, default=24)
    args = parser.parse_args()
    if args.batch < 2:
        parser.error('batch must be at least 2')
    {'calibrate': calibration, 'infer': infer, 'smoke': infer, 'score': score}[args.stage](args)


if __name__ == '__main__':
    main()
