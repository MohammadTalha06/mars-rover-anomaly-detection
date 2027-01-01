"""Onboard detector: finds what doesn't belong and saves it for the offboard half.

    python3 main.py --folder frames/
    python3 main.py --image photo.jpg
    python3 main.py --live --all-cameras --duration 1800

All settings are in config.py.
"""
import argparse
import glob
import os

import cv2
import numpy as np
from PIL import Image

from config import cfg
from models import load_models
from terrain_bank import TerrainBank
from evidence_temporal import TemporalTracker
from score_calibration import ScoreCalibrator
from pipeline import process_frame
from visualize import draw_detections
import io_utils
import object_position
import reject_gate
import run_log


def _new_bank(models):
    return TerrainBank(models.dino.config.hidden_size, models.device)


def _save_debug_heat(image_np, heat, dets, name):
    H, W = image_np.shape[:2]
    g = np.clip(heat / max(cfg.candidate_thresh * 2, 1e-6), 0, 1)
    g = cv2.resize((g * 255).astype(np.uint8), (W, H),
                   interpolation=cv2.INTER_NEAREST)
    hm = cv2.cvtColor(cv2.applyColorMap(g, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    vis = cv2.addWeighted(image_np, 0.6, hm, 0.4, 0)
    vis = draw_detections(vis, dets)
    path = os.path.join(cfg.output_dir, f'{name}_debug_heat.jpg')
    cv2.imwrite(path, cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))


def _print_evidence(records):
    for r in records:
        ev = r['evidence']
        parts = [f"app={ev['appearance']}"]
        for k in ('geometry', 'texture', 'temporal', 'context', 'colour'):
            if ev.get(k) is not None:
                parts.append(f'{k[:4]}={ev[k]}')
        if ev.get('sky_overlap') is not None:
            parts.append(f"sky={ev['sky_overlap']}")
        print(f"  #{r['id']} {r['label']} score={r['rejection_score']:.2f} "
              f"[{' '.join(parts)}] bbox={r['bbox']}")


def _startup_checks(models, log):
    if cfg.object_pos_enabled:
        problems = object_position.check_geometry()
        for p in problems:
            log.warn('object_position', p)
        if not problems:
            log.note('object_position',
                     f'geometry ok (hfov={cfg.camera_hfov_deg} deg, '
                     f'h={cfg.camera_height_m} m, '
                     f'pitch={cfg.camera_pitch_deg} deg)')
    if cfg.reject_gate_enabled:
        ok = reject_gate.load(device=models.device, log=log)
        log.note('reject_gate', 'ACTIVE' if ok else 'requested but OFF')


def _dump_bank(bank, camera, log):
    if not cfg.save_terrain_bank:
        return
    try:
        path = os.path.join(cfg.output_dir, f'terrain_bank_{camera}.npz')
        written = bank.dump(path, camera=camera)
        if written:
            log.event('terrain_bank_dumped', path=written, camera=camera,
                      vectors=min(bank.count, cfg.bank_dump_max))
            print(f'[Bank] dumped {camera} -> {written}')
    except Exception as exc:
        log.warn('terrain_bank', f'dump failed for {camera}: {exc}')


def run_image(models, path, debug=False):
    io_utils.ensure_output_dir()
    name = os.path.splitext(os.path.basename(path))[0]
    pil = Image.open(path).convert('RGB')
    bank = _new_bank(models)
    calibrator = ScoreCalibrator()
    _img_log = run_log.RunLog()
    _img_log.header(name, mode='image')
    _startup_checks(models, _img_log)
    dets, records, heat, markers = process_frame(
        pil, bank, models, name, camera='mono', save=True,
        return_heat=True, tracker=None,
        calibrator=calibrator, log=_img_log)
    if debug:
        _save_debug_heat(np.array(pil), heat, dets, name)
    print(f'[Image] {name}: {len(dets)} landmarks, '
          f'{len(markers)} ArUco markers (bank={bank.count})')
    _print_evidence(records)


def run_folder(models, folder, debug=False):
    io_utils.ensure_output_dir()
    paths = []
    for ext in ('*.jpg', '*.jpeg', '*.png', '*.JPG', '*.PNG'):
        paths += glob.glob(os.path.join(folder, ext))
    paths = sorted(paths)
    if not paths:
        print(f'[Error] No images in {folder}')
        return

    bank = _new_bank(models)
    tracker = None
    calibrator = ScoreCalibrator()
    total, marker_ids = 0, set()
    log = run_log.RunLog()
    log.header(os.path.basename(folder.rstrip('/')) or 'folder',
               mode='folder', n_frames=len(paths))
    _startup_checks(models, log)
    print(f'[Folder] {len(paths)} frames '
          f'(bank warms up for {cfg.bank_warmup_frames} frames, '
          f'trickles below {cfg.bank_trickle_max} after that)')
    for idx, path in enumerate(paths):
        name = os.path.splitext(os.path.basename(path))[0]
        pil = Image.open(path).convert('RGB')
        if tracker is None:
            W, H = pil.size
            tracker = TemporalTracker(frame_diag=(W ** 2 + H ** 2) ** 0.5)
        dets, records, heat, markers = process_frame(
            pil, bank, models, name, camera='mono', save=True,
            return_heat=True, tracker=tracker, calibrator=calibrator,
            log=log)
        if debug:
            _save_debug_heat(np.array(pil), heat, dets, name)
            _print_evidence(records)
        total += len(dets)
        marker_ids.update(m['id'] for m in markers)
        print(f'[{idx+1}/{len(paths)}] {name}  bank={bank.count}'
              f'{"(frozen)" if bank.frozen else ""}  '
              f'markers={len(markers)}  -> {len(dets)} landmarks')
    print(f'[Folder] done -- {total} landmarks across {len(paths)} frames; '
          f'unique ArUco ids seen: {sorted(marker_ids) or "none"}')
    _dump_bank(bank, 'mono', log)
    log.summary(total_landmarks=total, n_frames=len(paths),
                unique_aruco=sorted(marker_ids), bank_count=bank.count,
                bank_frozen=bank.frozen)


def main():
    p = argparse.ArgumentParser(
        description='Find things that do not belong on the terrain')
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--image', help='single image')
    mode.add_argument('--folder', help='folder of frames (bank + tracker + calibrator persist)')
    mode.add_argument('--live', action='store_true', help='ROS2 live feed')

    p.add_argument('--topic', default=cfg.default_topic)
    p.add_argument('--all-cameras', action='store_true')
    p.add_argument('--save-every', type=int, default=cfg.live_save_every,
                   help='live: save every Nth processed frame')
    p.add_argument('--duration', type=float, default=None,
                   help='live: stop after this many seconds')
    p.add_argument('--preview', action='store_true',
                   help='live: show windows (Q quits)')
    p.add_argument('--debug', action='store_true',
                   help='heatmap overlays + per-detection evidence dump')
    p.add_argument('--output', help='output dir override')
    args = p.parse_args()

    if args.output:
        cfg.output_dir = args.output

    models = load_models()
    if args.image:
        run_image(models, args.image, debug=args.debug)
    elif args.folder:
        run_folder(models, args.folder, debug=args.debug)
    elif args.live:
        from live import run_live
        run_live(models, args)


if __name__ == '__main__':
    main()
