"""What happens to one frame, in order:

    propose boxes -> drop markers -> drop empty sky -> score with six checks
    -> keep or reject -> estimate position -> save
"""
import numpy as np

from anomaly_detector import detect
from aruco_filter import detect_markers, filter_aruco
from evidence_geometry import geometry_evidence
from evidence_texture import texture_evidence
from evidence_temporal import temporal_evidence
from evidence_context import context_evidence
from evidence_colour import colour_evidence
from fusion import fuse, normalise_appearance
from visualize import draw_detections
import object_position
import reject_gate
from config import cfg
import horizon_model
import io_utils


def process_frame(image_pil, bank, models, frame_name, camera='mono',
                  save=True, return_heat=False, tracker=None,
                  calibrator=None, pose=None, log=None):
    """Run one frame. bank, tracker and calibrator carry over between frames.

    pose is the rover's {x, y, yaw} when the frame was taken, or None for photos.
    """
    image_pil = image_pil.convert('RGB')
    image_np = np.array(image_pil)

    need_for_warmup = (not bank.frozen
                       and cfg.trusted_region_mode == 'horizon_model')
    sky_frac = None
    if cfg.horizon_suppression or need_for_warmup:
        sky_frac = horizon_model.sky_fraction(image_pil, models.device, camera)

    dets, heat = detect(image_pil, bank, models, return_heat=True,
                        camera=camera, sky_frac=sky_frac)
    bank.end_frame()

    markers = detect_markers(image_np)
    dets = filter_aruco(dets, markers)

    dets, _n_suppressed = horizon_model.suppress_sky_boxes(
        dets, sky_frac, image_pil.size)

    temporal_scores = temporal_evidence(tracker, dets)
    kept = []
    for det, (t_score, t_age) in zip(dets, temporal_scores):
        g_score, g_detail = geometry_evidence(image_np, det['bbox'])
        x_score, x_detail = texture_evidence(image_np, det['bbox'])
        c_score, c_detail = context_evidence(heat, det['bbox'], image_pil.size)
        col_score, col_detail = colour_evidence(image_np, det['bbox'])
        a_score = normalise_appearance(det['appearance_raw'])

        rejection, weights, gate_info, calibrated = fuse(
            a_score, g_score, t_score, x_score, c_score, col_score,
            temporal_age=t_age, calibrator=calibrator)

        det['confidence'] = round(rejection, 3)
        det['evidence'] = {
            'appearance': round(a_score, 3),
            'appearance_raw': det['appearance_raw'],
            'geometry': None if g_score is None else round(g_score, 3),
            'geometry_detail': g_detail,
            'texture': None if x_score is None else round(x_score, 3),
            'texture_detail': x_detail,
            'temporal': round(t_score, 3),
            'temporal_age': t_age,
            'temporal_gate': gate_info.get('temporal_gate'),
            'context': None if c_score is None else round(c_score, 3),
            'context_detail': c_detail,
            'colour': None if col_score is None else round(col_score, 3),
            'colour_detail': col_detail,
            'calibrated': {k: (None if v is None else round(v, 3))
                          for k, v in calibrated.items()},
            'sky_overlap': det.get('sky_overlap'),
            'weights': weights,
        }
        if rejection >= cfg.rejection_thresh:
            kept.append(det)
    dets = kept

    dets, gate_dropped = reject_gate.filter_detections(dets, image_pil,
                                                       log=log)

    n_pos_ok = 0
    if cfg.object_pos_enabled:
        for det in dets:
            est = object_position.estimate(det['bbox'], image_pil.size,
                                           pose, camera)
            det['object_pos'] = est
            if est is not None:
                n_pos_ok += 1

    if log is not None:
        groups = {}
        for det in dets:
            k = det.get('group') or 'unknown'
            groups[k] = groups.get(k, 0) + 1
        log.frame(frame_name, camera, n_candidates=len(temporal_scores),
                  n_kept=len(dets), groups=groups,
                  n_gate_dropped=len(gate_dropped), n_pos_ok=n_pos_ok)

    records = []
    for i, det in enumerate(dets):
        det_id = i + 1
        crop_path = (io_utils.save_crop(image_pil, det['bbox'], frame_name,
                                        det_id) if save else None)
        records.append(io_utils.build_record(det, det_id, frame_name,
                                             crop_path, camera, markers,
                                             pose=pose))
    if save:
        vis = draw_detections(image_np, dets)
        io_utils.save_visualization(vis, frame_name)
        io_utils.save_json(records, frame_name)

    if return_heat:
        return dets, records, heat, markers
    return dets, records, markers
