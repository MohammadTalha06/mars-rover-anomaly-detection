"""Writes crops, annotated frames and detection records to the output folder.
"""
import json
import os
from datetime import datetime

import cv2

import run_log
from config import cfg


def ensure_output_dir():
    os.makedirs(cfg.output_dir, exist_ok=True)
    return cfg.output_dir


def save_crop(image_pil, bbox, frame_name, det_id):
    x1, y1, x2, y2 = bbox
    crop = image_pil.crop((x1, y1, x2, y2))
    path = os.path.join(cfg.output_dir, f'{frame_name}_landmark_{det_id:02d}.jpg')
    crop.save(path)
    return path


def build_record(det, det_id, frame_name, crop_path, camera, markers=None,
                 pose=None):
    """Everything known about one detection.

    It includes each check's score and the settings used, so you can see why
    something was kept without running it again.
    """
    x1, y1, x2, y2 = det['bbox']
    w, h = max(x2 - x1, 1), max(y2 - y1, 1)
    return {
        'frame': frame_name,
        'id': det_id,
        'bbox': list(det['bbox']),
        'aspect_ratio': round(max(w, h) / min(w, h), 2),
        'rejection_score': round(det['confidence'], 4),
        'label': det['label'],
        'group': det.get('group'),
        'sky_overlap': det.get('sky_overlap'),
        'evidence': det.get('evidence', {}),
        'crop_path': crop_path,
        'camera': camera,
        'timestamp': datetime.now().isoformat(),
        'pose': pose,
        'object_pos': det.get('object_pos'),
        'reject_gate': det.get('reject_gate'),
        'source': run_log.SCHEMA['record'],
        'record_schema': run_log.SCHEMA['record'],
        'package_version': run_log.SCHEMA['package'],
        'config': {
            'candidate_thresh': cfg.candidate_thresh,
            'rejection_thresh': cfg.rejection_thresh,
            'temporal_geometry_gate': cfg.temporal_geometry_gate,
            'bank_warmup_frames': cfg.bank_warmup_frames,
            'bank_trickle_max': cfg.bank_trickle_max,
            'trusted_region_mode': cfg.trusted_region_mode,
            'horizon_suppression': cfg.horizon_suppression,
            'w_colour': cfg.w_colour,
            'geometry_sharpen_high': cfg.geometry_sharpen_high,
            'geometry_sharpen_low': cfg.geometry_sharpen_low,
            'calib_window': cfg.calib_window,
            'calib_min_samples': cfg.calib_min_samples,
            'calib_guard_raw_floor': cfg.calib_guard_raw_floor,
            'no_contour_confidence': cfg.no_contour_confidence,
            'merge_max_expansion': cfg.merge_max_expansion,
            'min_box_area': cfg.min_box_area,
            'w_geometry': cfg.w_geometry,
            'w_context': cfg.w_context,
            'object_pos_enabled': cfg.object_pos_enabled,
            'camera_hfov_deg': cfg.camera_hfov_deg,
            'camera_height_m': cfg.camera_height_m,
            'camera_pitch_deg': cfg.camera_pitch_deg,
            'reject_gate_enabled': cfg.reject_gate_enabled,
            'reject_gate_backend': cfg.reject_gate_backend,
            'reject_gate_margin': cfg.reject_gate_margin,
            'sky_silhouette_min_area_frac': cfg.sky_silhouette_min_area_frac,
            'sky_silhouette_max_aspect': cfg.sky_silhouette_max_aspect,
            'sky_silhouette_min_enclosed_sides':
                cfg.sky_silhouette_min_enclosed_sides,
        },
        'frame_markers': [
            {'id': m['id'], 'centre': m['centre'],
             'distance_m': (m['pose']['distance_m']
                            if m.get('pose') else None)}
            for m in (markers or [])
        ],
    }


def save_markers_json(markers, frame_name):
    path = os.path.join(cfg.output_dir, f'{frame_name}_markers.json')
    with open(path, 'w') as f:
        json.dump({'frame': frame_name,
                   'timestamp': datetime.now().isoformat(),
                   'markers': markers}, f, indent=2)
    return path


def save_visualization(vis_rgb, frame_name):
    path = os.path.join(cfg.output_dir, f'{frame_name}_detected.jpg')
    cv2.imwrite(path, cv2.cvtColor(vis_rgb, cv2.COLOR_RGB2BGR))
    return path


def save_json(records, name):
    path = os.path.join(cfg.output_dir, f'{name}_results.json')
    with open(path, 'w') as f:
        json.dump(records, f, indent=2)
    return path
