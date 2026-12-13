"""Run local ThermalGen on recent aerial downloads from the repository root."""

import argparse
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
import time
from types import SimpleNamespace
from xml.etree import ElementTree
from zipfile import ZipFile
from zlib import crc32

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch

from src.metrics import evaluate
from src.night_thermal import MODEL_REVISION, SOURCE_REVISION, ThermalGenerator
from src.records import digest, dump, finish, grid, write_csv

SIZE = (160, 128)
CROP = (100, 100, 740, 612)
LUMA = np.array([.2126, .7152, .0722])


class ExtractedSplit:
    def __init__(self, root, split):
        self.root = root
        self.filename = root / split

    def namelist(self):
        return [path.relative_to(self.root).as_posix()
                for path in self.filename.rglob('*') if path.is_file()]

    def read(self, name):
        return (self.root / name).read_bytes()

    def getinfo(self, name):
        return SimpleNamespace(CRC=crc32(self.read(name)))


def open_split(root, split):
    if (root / split).is_dir():
        return nullcontext(ExtractedSplit(root, split))
    return ZipFile(root / f'{split}.zip')


def split_members(archive, split):
    members = []
    for suffix, extension in (('img', '.jpg'), ('imgr', '.jpg'),
                              ('label', '.xml'), ('labelr', '.xml')):
        folder = f'{split}/{split}{suffix}/'
        names = {Path(name).stem: name for name in archive.namelist()
                 if name.startswith(folder) and name.endswith(extension)}
        members.append(names)
    paired = set.intersection(*(set(group) for group in members))
    if isinstance(archive, ZipFile) and any(set(group) != paired for group in members):
        raise ValueError(f'Unpaired files in {archive.filename}')
    return [{key: group[key] for key in paired} for group in members]


def paired_image(archive, path, mode):
    with Image.open(BytesIO(archive.read(path))) as image:
        if image.size != (840, 712):
            raise ValueError(f'Unexpected dimensions for {path}: {image.size}')
        return np.array(image.convert(mode).crop(CROP).resize(SIZE, Image.Resampling.BILINEAR))


def centers(xml):
    objects = []
    for obj in ElementTree.fromstring(xml).findall('object'):
        if obj.find('polygon') is not None:
            points = [[float(obj.findtext(f'polygon/{axis}{i}')) for axis in 'xy']
                      for i in range(1, 5)]
        elif obj.find('bndbox') is not None:
            points = [[float(obj.findtext(f'bndbox/{axis}{bound}')) for axis in 'xy']
                      for bound in ('min', 'max')]
        else:
            points = [[float(obj.findtext(f'point/{axis}')) for axis in 'xy']]
        center = np.mean(points, axis=0)
        if CROP[0] <= center[0] < CROP[2] and CROP[1] <= center[1] < CROP[3]:
            objects.append((obj.findtext('name').strip().lower(), center))
    return objects


def alignment(rgb, thermal):
    # Same-class annotations are a registration screen, not identity matches.
    matched = 0
    for name in {label for label, center in rgb} & {label for label, center in thermal}:
        distances = cdist([center for label, center in rgb if label == name],
                          [center for label, center in thermal if label == name])
        rows, cols = linear_sum_assignment(np.where(distances <= 8, distances, 1e6))
        matched += int(np.sum(distances[rows, cols] <= 8))
    return matched, matched / max(1, len(rgb), len(thermal))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--n', type=int, choices=(8, 64), default=8)
    args = parser.parse_args()
    start = time.monotonic()
    args.output.mkdir(mode=0o700, parents=True)
    torch.set_num_threads(4)
    model = ThermalGenerator(device='cpu')
    data = Path('data')
    drone = data / 'droneVehicle'
    manifest, records, examples = [], [], []
    split_counts = {}
    for split in ('train', 'val', 'test'):
        with open_split(drone, split) as archive:
            split_counts[split] = len(split_members(archive, split)[0])

    with open_split(drone, 'val') as archive:
        _, ir, _, _ = split_members(archive, 'val')
        keys = sorted(ir)
        dev = [paired_image(archive, ir[keys[i]], 'L')
               for i in np.linspace(0, len(keys) - 1, 64, dtype=int)]
        threshold = float(np.quantile(np.asarray(dev) / 255, .97))

    with open_split(drone, 'test') as archive:
        members = split_members(archive, 'test')
        keys = sorted(members[0])
        # Keep the eight smoke samples in the expanded pilot.
        indices = set(np.linspace(0, len(keys) - 1, 8, dtype=int))
        candidates = [index for index in np.linspace(0, len(keys) - 1, args.n, dtype=int)
                      if index not in indices]
        if args.n > len(indices):
            indices.update(candidates[i] for i in
                           np.linspace(0, len(candidates) - 1, args.n - len(indices), dtype=int))
        for i in sorted(indices):
            sample = keys[i]
            rgb_path, ir_path, rgb_xml, ir_xml = (group[sample] for group in members)
            rgb = paired_image(archive, rgb_path, 'RGB')
            truth = paired_image(archive, ir_path, 'L') / 255
            rgb_objects = centers(archive.read(rgb_xml))
            ir_objects = centers(archive.read(ir_xml))
            matched, fraction = alignment(rgb_objects, ir_objects)
            screened = matched >= 3 and fraction >= .8
            manifest.append(dict(id=sample, rgb=rgb_path, thermal=ir_path,
                                 rgb_label=rgb_xml, thermal_label=ir_xml,
                                 member_crc32={path: archive.getinfo(path).CRC
                                               for path in (rgb_path, ir_path, rgb_xml, ir_xml)},
                                 rgb_objects=len(rgb_objects), thermal_objects=len(ir_objects),
                                 matched_within_8px=matched, match_fraction=fraction,
                                 registration_screen=screened))
            begin = time.monotonic()
            pred = model(rgb) / 255
            elapsed = time.monotonic() - begin
            if pred.std() == 0:
                raise ValueError(f'Constant generated output for {sample}')
            rgb = rgb / 255
            gray = rgb @ LUMA
            print(sample, f'{elapsed:.2f}s', f'{matched}/{max(len(rgb_objects), len(ir_objects))}',
                  flush=True)
            if screened:
                for name, image in [('grayscale', gray), ('thermalgen', pred)]:
                    records.append(dict(id=sample, split='test_registration_screen', model=name,
                                        seed=42, **evaluate(image, truth, rgb, threshold),
                                        latency_seconds=elapsed if name == 'thermalgen' else 0.))
            if len(examples) < 8:
                examples.append([rgb, truth, gray, pred])
    dump(args.output / 'manifest.json', manifest)
    grid(args.output / 'dronevehicle_private.png', examples)

    vis_splits = {}
    vis_records, vis_examples = [], []
    for split_dir in sorted((data / 'visDrone').glob('VisDrone2019-DET-*')):
        images_dir = split_dir / split_dir.name / 'images'
        images = sorted(images_dir.glob('*.jpg'))
        labels = {p.stem for p in (images_dir.parent / 'annotations').glob('*.txt')}
        vis_splits[split_dir.name] = dict(images=len(images),
                                         matching_labels=sum(p.stem in labels for p in images))
        if args.n == 8 and split_dir.name.endswith('test-dev'):
            for i in np.linspace(0, len(images) - 1, 8, dtype=int):
                path = images[i]
                with Image.open(path) as image:
                    rgb = np.array(image.convert('RGB').resize(SIZE, Image.Resampling.BILINEAR))
                begin = time.monotonic()
                pred = model(rgb)
                vis_records.append(dict(image=str(path), latency_seconds=time.monotonic()-begin,
                                        min=int(pred.min()), max=int(pred.max()),
                                        input_sha256=digest(path)))
                if pred.std() == 0:
                    raise ValueError(f'Constant generated output for {path}')
                vis_examples.append([rgb / 255, pred / 255])
    if vis_records:
        write_csv(args.output / 'visdrone_smoke.csv', vis_records)
        grid(args.output / 'visdrone_private.png', vis_examples)
    dump(args.output / 'download_inventory.json', dict(
        dronevehicle_pairs=split_counts, visdrone=vis_splits,
        caltech_partial_bytes=[p.stat().st_size for p in sorted((data / 'caltech').glob('*.crdownload'))]))
    finish(args.output, records, dict(
        reference='grayscale', device='cpu', checkpoint_revision=MODEL_REVISION,
        source_revision=SOURCE_REVISION, seed=42, steps=8, resolution=SIZE, crop=CROP,
        checkpoint_sha256=digest(Path('checkpoints/thermalgen-b/model.safetensors')),
        vae_sha256=digest(Path('checkpoints/sd-vae-ema/diffusion_pytorch_model.safetensors')),
        evaluator_sha256=digest(Path(__file__)), threshold=threshold,
        split_hash=digest(args.output / 'manifest.json'),
        sampled_pairs=len(manifest), scored_pairs=len(records) // 2,
        metric_limit='Annotation-screened display-intensity diagnostic; residual registration unknown',
    ), start)


if __name__ == '__main__':
    main()
