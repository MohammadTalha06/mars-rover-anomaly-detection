"""Finds the sky in each frame, using SegFormer.

Used three times: to choose safe patches to learn from during warm-up, to drop
boxes that are only sky, and to find objects sticking up into the sky.

The yard is a slope, so "the top 15% is sky" is often wrong. Segmenting the
actual sky also keeps a dish that stands against it, which a simple horizon
line would delete.

If the model can't load, warm-up falls back to fixed bands and nothing is
dropped.
"""
import numpy as np
import torch
import torch.nn.functional as F

from config import cfg

_WARNED = False
_STATE = {}
_CACHE = {}

_LIVE_MODE = False


def needed():
    return cfg.trusted_region_mode == 'horizon_model' or cfg.horizon_suppression


def _cache_key(cam):
    return cam if cam is not None else '_default'


def load_horizon_model(device):
    global _WARNED
    if not needed():
        return False
    try:
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
    except ImportError:
        if not _WARNED:
            print('[Horizon] WARNING: SegFormer classes not available in this '
                  'transformers install -- warmup falls back to fixed_bands, '
                  'suppression disabled.')
            _WARNED = True
        return False
    try:
        proc = SegformerImageProcessor.from_pretrained(cfg.horizon_model_id)
        model = SegformerForSemanticSegmentation.from_pretrained(
            cfg.horizon_model_id).to(device).eval()
        _STATE[device] = {'model': model, 'proc': proc}
        print(f'[Horizon] sky/ground model ready ({cfg.horizon_model_id}), '
              f'sky class index {cfg.horizon_sky_class_index}, '
              f'stride {cfg.horizon_stride}.')
        return True
    except Exception as e:
        if not _WARNED:
            print(f'[Horizon] WARNING: failed to load ({e!r}) -- warmup falls '
                  'back to fixed_bands, suppression disabled.')
            _WARNED = True
        return False


def is_active(device):
    return device in _STATE


def set_live_mode(live=True):
    """Allow the sky map to be reused for a few frames.

    Only safe live, where frames are milliseconds apart. In a folder of separate
    photos it means judging one photo with another photo's sky.
    """
    global _LIVE_MODE
    _LIVE_MODE = bool(live)
    _CACHE.clear()


def sky_fraction(image_pil, device, cam=None):
    """Share of sky in each grid cell, 0 to 1. None if there is no model."""
    state = _STATE.get(device)
    if state is None:
        return None

    key = _cache_key(cam)
    stride = max(1, cfg.horizon_stride) if _LIVE_MODE else 1
    idx, cached = _CACHE.get(key, (0, None))

    if cached is not None and (idx % stride != 0):
        _CACHE[key] = (idx + 1, cached)
        return cached.to(device)

    global _WARNED
    try:
        g = cfg.grid
        inputs = state['proc'](images=image_pil.convert('RGB'),
                               return_tensors='pt').to(device)
        with torch.no_grad():
            logits = state['model'](**inputs).logits
        pred = logits.argmax(dim=1)
        is_sky = (pred == cfg.horizon_sky_class_index).float().unsqueeze(1)
        frac = F.interpolate(is_sky, size=(g, g), mode='area')[0, 0]
        _CACHE[key] = (idx + 1, frac)
        return frac
    except Exception as e:
        if not _WARNED:
            print(f'[Horizon] WARNING: inference failed ({e!r}) on a frame -- '
                  'warmup falls back to fixed_bands, nothing suppressed.')
            _WARNED = True
        _CACHE[key] = (idx + 1, cached)
        return None


def trusted_mask(sky_frac):
    """Cells that are clearly sky or clearly ground. The blurry band between is skipped."""
    if sky_frac is None:
        return None
    return ((sky_frac >= cfg.horizon_sky_confidence)
            | (sky_frac <= cfg.horizon_ground_confidence)).reshape(-1)


def _confident_sky(sky_frac):
    return sky_frac >= cfg.horizon_sky_confidence


def box_sky_overlap(bbox, sky_frac, image_size):
    g = cfg.grid
    W, H = image_size
    x1, y1, x2, y2 = bbox
    gx1 = int(np.clip(x1 / W * g, 0, g - 1))
    gx2 = int(np.clip(np.ceil(x2 / W * g), gx1 + 1, g))
    gy1 = int(np.clip(y1 / H * g, 0, g - 1))
    gy2 = int(np.clip(np.ceil(y2 / H * g), gy1 + 1, g))
    region = _confident_sky(sky_frac)[gy1:gy2, gx1:gx2]
    if region.numel() == 0:
        return 0.0
    return float(region.float().mean().item())


def suppress_sky_boxes(dets, sky_frac, image_size):
    if sky_frac is None:
        return dets, 0
    kept, n = [], 0
    for det in dets:
        frac = box_sky_overlap(det['bbox'], sky_frac, image_size)
        det['sky_overlap'] = round(frac, 3)
        if cfg.horizon_suppression and frac >= cfg.horizon_sky_overlap:
            n += 1
            continue
        kept.append(det)
    return kept, n
