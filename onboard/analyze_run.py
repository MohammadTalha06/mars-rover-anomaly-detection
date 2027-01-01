"""Prints exact counts from a finished run.

    python3 analyze_run.py criss_output
"""
import argparse
import glob
import json
import os
from collections import Counter


def main():
    p = argparse.ArgumentParser()
    p.add_argument('output_dir')
    args = p.parse_args()

    paths = sorted(glob.glob(os.path.join(args.output_dir, '*_results.json')))
    if not paths:
        print(f'[Error] no *_results.json files in {args.output_dir}')
        return

    records = []
    marker_ids = set()
    for path in paths:
        with open(path) as f:
            frame_records = json.load(f)
        records.extend(frame_records)
        for rec in frame_records:
            for m in rec.get('frame_markers', []):
                marker_ids.add(m['id'])

    ratios = [r.get('aspect_ratio') for r in records if r.get('aspect_ratio')]
    buckets = Counter()
    for ar in ratios:
        if ar < 2:
            buckets['<2 (normal)'] += 1
        elif ar < 4:
            buckets['2-4 (elongated)'] += 1
        elif ar < 6:
            buckets['4-6 (suspicious)'] += 1
        else:
            buckets['>=6 (likely strip)'] += 1

    flags = records[0].get('config', {}) if records else {}

    print('=' * 60)
    print(f'RUN: {args.output_dir}')
    print('=' * 60)
    print(f'frames_processed     : {len(paths)}')
    print(f'total_detections     : {len(records)}')
    print(f'unique_aruco_ids     : {len(marker_ids)}  {sorted(marker_ids)}')
    print()
    print('aspect_ratio_histogram:')
    for k in ('<2 (normal)', '2-4 (elongated)', '4-6 (suspicious)', '>=6 (likely strip)'):
        n = buckets.get(k, 0)
        pct = 100 * n / len(ratios) if ratios else 0
        print(f'  {k:22s} {n:5d}  ({pct:5.1f}%)')
    print()
    print('config (from the first record, so this is what actually ran):')
    for k, v in flags.items():
        print(f'  {k:20s} = {v}')
    print('=' * 60)


if __name__ == '__main__':
    main()
