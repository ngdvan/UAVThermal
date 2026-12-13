"""Build a compact run index without copying private per-image artifacts."""
import argparse
import csv
import json
from pathlib import Path

from src.records import write_csv


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('runs',nargs='+')
    args=parser.parse_args()
    fields=('pearson','psnr','ssim','mae','hot_recall','hot_precision','false_hot',
            'person_region_recall','vehicle_region_recall','edge_precision','edge_recall',
            'rgb_edge_leakage','predicted_hot_fraction','latency_seconds')
    rows=[]
    for name in args.runs:
        path=Path('runs')/name
        config=json.loads((path/'run.json').read_text())
        with (path/'aggregate.csv').open() as stream:
            for item in csv.DictReader(stream):
                row=dict(run_id=name,condition=item['model'],split=item['split'],n=item['n'],
                         split_hash=config.get('split_hash'),seed=config.get('seeds',config.get('seed')),
                         model_revision=config.get('checkpoint_revision') or config.get('depth_revision') or config.get('checkpoints'),
                         status='DONE',artifact_path=str(path),
                         elapsed_seconds=config['elapsed_seconds'],peak_rss_mib=config['peak_rss_kib']/1024,
                         peak_vram_mib='NA CPU',DISTS='NA not measured',LPIPS='NA not measured',
                         detector_mAP='NA not measured')
                for key in fields:
                    row[key]=item.get(key) or 'NA'
                    for suffix in ('_n','_lo','_hi','_delta','_delta_lo','_delta_hi'):
                        if item.get(key+suffix):
                            row[key+suffix]=item[key+suffix]
                rows.append(row)
    write_csv(args.output,rows)


if __name__=='__main__':
    main()
