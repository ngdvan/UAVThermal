"""Score pretrained and fine-tuned ThermalGen against matched RGB and IR."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import time

import numpy as np

from scripts.test_recent_datasets import LUMA
from src.metrics import evaluate
from src.records import digest, finish, grid


def result_batches(path):
    for file in sorted(path.glob('*.npz')):
        with np.load(file, allow_pickle=False) as batch:
            yield batch


def score_batch(job, *, split, seeds, threshold):
    file, include_examples = job
    rows = []
    with np.load(file, allow_pickle=False) as batch:
        ids = batch['ids'].tolist()
        reference_rgb, reference_ir = batch['rgb'] / 255, batch['truth'] / 255
        pretrained, transfer = batch['pretrained'] / 255, batch['transfer'] / 255
        examples = []
        for i, sample in enumerate(ids):
            rgb, truth = reference_rgb[i], reference_ir[i]
            gray = rgb @ LUMA
            grayscale_scores = evaluate(gray, truth, rgb, threshold)
            for j, seed in enumerate(seeds):
                common = dict(id=sample, split=split, seed=seed)
                rows.append(dict(**common, model='grayscale', **grayscale_scores))
                for name, prediction in [('pretrained', pretrained), ('transfer', transfer)]:
                    rows.append(dict(**common, model=name,
                                     **evaluate(prediction[i, j], truth, rgb, threshold)))
            if include_examples:
                examples.append([rgb, truth, gray, pretrained[i, 0], transfer[i, 0]])
    return ids, rows, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    start = time.monotonic()
    run = args.run
    summary = json.loads((run / 'summary.json').read_text())
    config = json.loads((run / 'config.json').read_text())
    folders = {'val': run / f"val-epoch-{summary['best_epoch']}", 'test': run / 'test'}
    threshold = float(np.quantile(np.concatenate(
        [batch['truth'].ravel() for batch in result_batches(folders['val'])]), .97) / 255)
    for split, folder in folders.items():
        examples, rows, ids = [], [], []
        output = run / f'{split}-metrics'
        output.mkdir(mode=0o700)
        score = partial(score_batch, split=split, seeds=config['inference_seeds'],
                        threshold=threshold)
        files = sorted(folder.glob('*.npz'))
        jobs = [(file, i * config['batch'] < 8) for i, file in enumerate(files)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for batch_ids, batch_rows, batch_examples in pool.map(score, jobs):
                ids.extend(batch_ids)
                rows.extend(batch_rows)
                examples.extend(batch_examples[:max(0, 8 - len(examples))])
        if sorted(ids) != sorted(config['selected_ids'][split]):
            raise ValueError(f'Prediction IDs do not match frozen {split} selection')
        grid(output / 'comparison_private.png', examples)
        finish(output, rows, dict(reference='pretrained', split_hash=config['hashes'][split],
                                  threshold=threshold, training_config_sha256=digest(run/'config.json'),
                                  **summary), start)


if __name__ == '__main__':
    main()
