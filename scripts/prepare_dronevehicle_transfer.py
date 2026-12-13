"""Freeze complete DroneVehicle pairs and screen annotation registration."""
import argparse
from pathlib import Path

from PIL import Image

from scripts.test_recent_datasets import alignment, centers
from src.records import digest, dump


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(mode=0o700, parents=True)
    seen = set()
    root = Path('data/droneVehicle')
    for split in ('train', 'val', 'test'):
        base = root / split
        files = [{p.stem: p for p in (base / f'{split}{suffix}').glob(f'*.{ext}')}
                 for suffix, ext in (('img', 'jpg'), ('imgr', 'jpg'),
                                     ('label', 'xml'), ('labelr', 'xml'))]
        rows = []
        for key in sorted(set.union(*(set(group) for group in files))):
            row = dict(id=key)
            rows.append(row)
            if not all(key in group for group in files):
                row.update(eligible=False, reason='missing archive member')
                continue
            rgb, ir, rgb_xml, ir_xml = (group[key] for group in files)
            matched, fraction = alignment(centers(rgb_xml.read_bytes()), centers(ir_xml.read_bytes()))
            row.update(rgb=str(rgb), thermal=str(ir), matched=matched, agreement=fraction,
                       eligible=matched >= 3 and fraction >= .8)
            if not row['eligible']:
                row['reason'] = 'insufficient annotation agreement'
                continue
            hashes = []
            try:
                for path in (rgb, ir):
                    with Image.open(path) as image:
                        if image.size != (840, 712):
                            raise ValueError(f'unexpected image size {image.size}')
                        image.load()
                    hashes.append(digest(path))
            except (OSError, ValueError) as error:
                row.update(eligible=False, reason=str(error))
                continue
            row.update(rgb_sha256=hashes[0], thermal_sha256=hashes[1])
            if any(h in seen for h in hashes):
                row.update(eligible=False, reason='exact duplicate within or across splits')
            seen.update(hashes)
        if not any(row['eligible'] for row in rows):
            raise ValueError(f'No eligible {split} pairs')
        dump(args.output / f'{split}.json', rows)
        print(split, len(rows), sum(row['eligible'] for row in rows), flush=True)


if __name__ == '__main__':
    main()
