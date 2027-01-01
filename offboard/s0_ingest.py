"""Stage 0: collect the rover's output into one manifest.

Crops are matched to their records, and the driven path and the onboard run log
are copied in. A record without its crop is kept and marked, not hidden.
"""
import glob
import json
import os

from config import cfg


def run_dir(run_name):
    d = os.path.join(cfg.work_dir, run_name)
    os.makedirs(d, exist_ok=True)
    return d


def write_json(obj, path):
    """Write to a temporary file first, so a crash can't leave half a file."""
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)
    return path


def read_json(path):
    with open(path) as f:
        return json.load(f)


def manifest_path(run_name):
    return os.path.join(run_dir(run_name), 'manifest.json')


def load_manifest(run_name):
    return read_json(manifest_path(run_name))


def save_manifest(rows, run_name):
    return write_json(rows, manifest_path(run_name))


def load_trail(run_name):
    p = os.path.join(run_dir(run_name), 'trail.json')
    return read_json(p) if os.path.isfile(p) else []


def _read_jsonl(path):
    """Returns (rows, number of unreadable lines)."""
    rows, bad = [], 0
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
    return rows, bad


def ingest_trail(onboard_dir, run_name):
    src = os.path.join(onboard_dir, 'trail.jsonl')
    pts, bad = [], 0
    if os.path.isfile(src):
        rows, bad = _read_jsonl(src)
        for d in rows:
            try:
                pts.append({'x': float(d['x']), 'y': float(d['y']),
                            't': d.get('t')})
            except (KeyError, TypeError, ValueError):
                bad += 1
        print(f'[ingest] path: {len(pts)} points'
              + (f', {bad} broken line(s) skipped' if bad else ''))
    else:
        print('[ingest] no trail.jsonl, so the map will have no path '
              '(normal for a folder of photos)')
    write_json(pts, os.path.join(run_dir(run_name), 'trail.json'))
    return pts


def onboard_header(onboard_dir):
    """Settings and version of the onboard run, if it kept a log."""
    src = os.path.join(onboard_dir, 'run_log.jsonl')
    if not os.path.isfile(src):
        return None
    rows, _ = _read_jsonl(src)
    return next((r for r in rows if r.get('kind') == 'run_header'), None)


def ingest(onboard_dir, run_name):
    files = sorted(glob.glob(os.path.join(onboard_dir, '*_results.json')))
    if not files:
        raise SystemExit(f'[ingest] no *_results.json in {onboard_dir}. '
                         f'Is this an onboard output folder?')

    rows, n_missing = [], 0
    for path in files:
        for rec in read_json(path):
            frame, det_id = rec['frame'], rec['id']
            # Look next to the results. The path in the record is the rover's.
            crop = os.path.join(onboard_dir,
                                f'{frame}_landmark_{det_id:02d}.jpg')
            missing = not os.path.isfile(crop)
            n_missing += missing
            rows.append({
                'crop_id': f'{frame}_{det_id:02d}',
                'crop_path': None if missing else crop,
                'status': 'missing_crop' if missing else 'ok',
                'frame': frame,
                'camera': rec.get('camera'),
                'timestamp': rec.get('timestamp'),
                'bbox': rec.get('bbox'),
                'onboard_score': rec.get('rejection_score'),
                'group': rec.get('group'),
                'sky_overlap': rec.get('sky_overlap'),
                'evidence': rec.get('evidence', {}),
                'pose': rec.get('pose'),
                'object_pos': rec.get('object_pos'),
                'record_schema': rec.get('record_schema') or rec.get('source'),
                'package_version': rec.get('package_version'),
            })

    save_manifest(rows, run_name)
    ingest_trail(onboard_dir, run_name)
    n_pos = sum(1 for r in rows if r['object_pos'])
    print(f'[ingest] {len(rows)} crops from {len(files)} frames, '
          f'{n_pos} with an object position')
    if n_missing:
        print(f'[ingest] WARNING: {n_missing} records have no crop file. '
              f'Many of these usually means the copy was incomplete.')
    return rows
