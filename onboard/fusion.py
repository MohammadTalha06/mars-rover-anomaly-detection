"""Combines the six checks into one score.

It is a weighted average, not a product, so one zero can't delete a real
object. A check that couldn't measure anything is left out and the others share
its weight.
"""
import numpy as np

from config import cfg


def normalise_appearance(raw_distance):
    t = max(cfg.candidate_thresh, 1e-6)
    return float(np.clip(raw_distance / (2.0 * t), 0.0, 1.0))


def _temporal_eligible(geometry, temporal_age):
    """Being seen again only counts if the shape also looks unusual.

    Otherwise a rock or a rendering glitch confirms itself just by staying put.
    """
    if temporal_age < cfg.temporal_grace:
        return False, 'in_grace_period'
    if geometry is None:
        return True, 'geometry_unavailable_ungated'
    if geometry < cfg.temporal_geometry_gate:
        return False, f'geometry_gate_failed ({geometry:.2f} < {cfg.temporal_geometry_gate})'
    return True, f'geometry_gate_passed ({geometry:.2f})'


def fuse(appearance, geometry, temporal, texture, context, colour,
         temporal_age=0, calibrator=None):
    temporal_on, gate_reason = _temporal_eligible(geometry, temporal_age)

    raw = {
        'appearance': appearance,
        'geometry': geometry,
        'temporal': temporal,
        'texture': texture,
        'context': context,
        'colour': colour,
    }
    if calibrator is not None:
        calibrated = {k: calibrator.calibrate(k, v) for k, v in raw.items()}
        # Calibration may lift a detection some check already liked. It may not
        # invent one: a plain patch of sky once became the top result of a run.
        raw_measured = [v for v in raw.values() if v is not None]
        if raw_measured and max(raw_measured) < cfg.calib_guard_raw_floor:
            calibrated = dict(raw)
    else:
        calibrated = dict(raw)

    modules = {
        'appearance': (calibrated['appearance'], cfg.w_appearance, True),
        'geometry':   (calibrated['geometry'], cfg.w_geometry, True),
        'temporal':   (calibrated['temporal'], cfg.w_temporal, temporal_on),
        'texture':    (calibrated['texture'], cfg.w_texture, True),
        'context':    (calibrated['context'], cfg.w_context, True),
        'colour':     (calibrated['colour'], cfg.w_colour, True),
    }

    active = {k: (s, w) for k, (s, w, on) in modules.items()
              if on and s is not None}
    total_w = sum(w for (_, w) in active.values())
    if total_w <= 0:
        return (float(appearance or 0.0), {}, {'temporal_gate': gate_reason},
               calibrated)

    score = sum(s * w for (s, w) in active.values()) / total_w

    weights_used = {k: round(w / total_w, 3) for k, (_, w) in active.items()}
    return (float(np.clip(score, 0.0, 1.0)), weights_used,
           {'temporal_gate': gate_reason}, calibrated)
