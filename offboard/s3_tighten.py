"""Stage 3: cut each chosen crop closer to the object.

Onboard boxes are loose. EdgeSAM or SAM 2 outlines the object so the naming
step sees less ground. Without either, the loose crops are used.
"""
import os

import numpy as np

from config import cfg
import s0_ingest

_STATE = {}


def _edgesam(device):
    from edge_sam import SamPredictor, sam_model_registry
    sam = sam_model_registry[cfg.edgesam_model_type](
        checkpoint=cfg.edgesam_checkpoint)
    return SamPredictor(sam.to(device=device))


def _sam2(device):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    return SAM2ImagePredictor(build_sam2(cfg.sam2_model_cfg,
                                         cfg.sam2_checkpoint, device=device))


def _load_predictor():
    """Returns (predictor, backend name), or (None, None)."""
    if 'predictor' not in _STATE:
        _STATE.update(predictor=None, backend=None)
        choices = {'edgesam': _edgesam, 'sam2': _sam2}
        names = (list(choices) if cfg.tighten_backend == 'auto'
                 else [cfg.tighten_backend])
        for name in names:
            try:
                import torch
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
                _STATE.update(predictor=choices[name](device), backend=name)
                break
            except Exception as exc:
                print(f'[tighten] {name} not available: {exc!r}')
    return _STATE['predictor'], _STATE['backend']


def _tighten_one(predictor, crop_path, out_path):
    import cv2
    img = cv2.imread(crop_path)
    if img is None:
        return False
    H, W = img.shape[:2]
    predictor.set_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    masks, _, _ = predictor.predict(box=np.array([0, 0, W, H]),
                                    multimask_output=False)
    ys, xs = np.where(masks[0].astype(bool))
    if len(xs) < 16:
        return False
    px = int(cfg.tighten_pad_frac * (xs.max() - xs.min() + 1))
    py = int(cfg.tighten_pad_frac * (ys.max() - ys.min() + 1))
    return bool(cv2.imwrite(out_path, img[
        max(0, ys.min() - py):ys.max() + py + 1,
        max(0, xs.min() - px):xs.max() + px + 1]))


def run(run_name):
    """Returns the backend that was really used, or None."""
    rows = s0_ingest.load_manifest(run_name)
    out = s0_ingest.run_dir(run_name)
    clusters = s0_ingest.read_json(os.path.join(out, 'clusters.json'))
    by_id = {r['crop_id']: r for r in rows}
    for r in rows:
        r.update(tightened=False, tight_path=None)

    predictor, backend = (_load_predictor() if cfg.tighten_enabled and clusters
                          else (None, None))
    chosen = [cid for c in clusters
              for cid in [c['representative'], *c['alternates']]]
    if predictor is not None:
        folder = os.path.join(out, 'tightened')
        os.makedirs(folder, exist_ok=True)
        for crop_id in chosen:
            path = os.path.join(folder, f'{crop_id}_tight.jpg')
            if _tighten_one(predictor, by_id[crop_id]['crop_path'], path):
                by_id[crop_id].update(tightened=True, tight_path=path)

    s0_ingest.save_manifest(rows, run_name)
    print(f'[tighten] {sum(r["tightened"] for r in rows)} of {len(chosen)} '
          f'crops tightened ({backend or "no backend, using loose crops"})')
    return backend
