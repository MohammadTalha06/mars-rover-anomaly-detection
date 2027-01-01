"""Estimates where an object is, from one camera and no depth sensor.

Assume the bottom of the box touches flat ground. The height of that point in
the image gives the distance, its left-right position gives the direction, and
the rover's own position does the rest.

The cameras are level, so the horizon is in the middle of the image. A box that
ends above the middle never meets the ground and gets no position. No answer is
better than a wrong one.
"""
import math

from config import cfg


def _cam_yaw_offset(camera):
    if not camera:
        return None
    key = str(camera).strip().lower()
    if key.startswith('cam_'):
        key = key[4:]
    deg = cfg.camera_yaw_offsets_deg.get(key)
    return None if deg is None else math.radians(deg)


def check_geometry():
    """Catch impossible camera settings at start-up. Returns a list of problems."""
    problems = []
    if not (10.0 < cfg.camera_hfov_deg < 180.0):
        problems.append(
            f'camera_hfov_deg={cfg.camera_hfov_deg} is outside 10-180 deg')
    if not (0.05 < cfg.camera_height_m < 5.0):
        problems.append(
            f'camera_height_m={cfg.camera_height_m} is outside 0.05-5 m '
            f'(this is the camera lens height above ground, not the '
            f'rover body height)')
    if not (-45.0 <= cfg.camera_pitch_deg <= 45.0):
        problems.append(
            f'camera_pitch_deg={cfg.camera_pitch_deg} is outside +-45 deg '
            f'(negative = angled down toward the ground, which is normal)')
    if cfg.object_pos_max_range_m <= 0:
        problems.append('object_pos_max_range_m must be > 0')
    for name in ('front', 'left', 'rear', 'right'):
        if name not in cfg.camera_yaw_offsets_deg:
            problems.append(f'camera_yaw_offsets_deg is missing "{name}"')
    return problems


def estimate(bbox, image_size, pose, camera):
    if not pose or not isinstance(pose, dict):
        return None
    if pose.get('x') is None or pose.get('y') is None \
            or pose.get('yaw') is None:
        return None

    cam_yaw = _cam_yaw_offset(camera)
    if cam_yaw is None:
        return None

    W, H = image_size
    if not W or not H:
        return None
    x1, y1, x2, y2 = bbox
    cx = 0.5 * (x1 + x2)
    y_bottom = max(y1, y2)

    hfov = math.radians(cfg.camera_hfov_deg)
    dx_norm = (cx - 0.5 * W) / (0.5 * W)
    bearing_cam = math.atan(dx_norm * math.tan(0.5 * hfov))
    bearing = pose['yaw'] + cam_yaw - bearing_cam

    vfov = 2.0 * math.atan(math.tan(0.5 * hfov) * (H / float(W)))
    pitch = math.radians(cfg.camera_pitch_deg)
    dy_norm = (y_bottom - 0.5 * H) / (0.5 * H)
    ray_below_axis = math.atan(dy_norm * math.tan(0.5 * vfov))
    depression = ray_below_axis - pitch
    if depression <= 1e-4:
        return None
    rng = cfg.camera_height_m / math.tan(depression)
    if not math.isfinite(rng) or rng <= 0:
        return None
    if rng > cfg.object_pos_max_range_m:
        return None

    # The object runs off the bottom of the image, so it is closer than this.
    truncated = bool(y_bottom >= H - cfg.object_pos_edge_margin_px)

    return {
        'x': round(pose['x'] + rng * math.cos(bearing), 3),
        'y': round(pose['y'] + rng * math.sin(bearing), 3),
        'range_m': round(rng, 3),
        'bearing_rad': round(bearing, 4),
        'method': 'ground_plane_v1',
        'truncated': truncated,
    }
