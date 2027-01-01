"""Tests for the onboard half. Run with: pytest

No model downloads are needed. A tiny random DINOv3 stands in for the real one,
so these prove the code runs and the rules hold. They don't prove it finds
real objects, which needs the real weights and real frames.
"""
import json
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

import box_utils
import io_utils
import object_position
import reject_gate
import run_log
from config import Config, cfg
from evidence_geometry import geometry_evidence
from evidence_temporal import TemporalTracker
from fusion import fuse
from score_calibration import ScoreCalibrator

IMAGES = Path(__file__).parent.parent / 'images'


@pytest.fixture(autouse=True)
def fresh_settings(tmp_path):
    for k, v in vars(Config()).items():
        setattr(cfg, k, v)
    cfg.output_dir = str(tmp_path / 'out')


@pytest.fixture
def models():
    pytest.importorskip('torch')
    tf = pytest.importorskip('transformers')
    import torch
    from models import Models
    torch.manual_seed(0)
    small = tf.DINOv3ViTConfig(
        hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=64, patch_size=16, image_size=608,
        num_register_tokens=4)
    return Models(tf.DINOv3ViTModel(small).eval(), 'cpu')


# ── Fusion ────────────────────────────────────────────────────────────────

def test_wrench_is_kept_because_of_context():
    # These are the scores the real wrench got.
    wrench = dict(appearance=0.456, geometry=0.176, temporal=None,
                  texture=0.548, colour=0.169)
    with_context, *_ = fuse(**wrench, context=1.0)
    without, *_ = fuse(**wrench, context=None)
    assert with_context >= cfg.rejection_thresh
    assert without < with_context


def test_a_check_that_could_not_measure_has_no_vote():
    score, weights, *_ = fuse(0.8, None, None, 0.8, None, 0.8)
    assert score == pytest.approx(0.8)
    assert set(weights) == {'appearance', 'texture', 'colour'}


def test_persistence_only_helps_object_like_shapes():
    def score(geometry, age):
        return fuse(0.55, geometry, 0.9, 0.4, 0.6, 0.5, temporal_age=age)[0]
    assert score(0.15, 1) == score(0.15, 10)
    assert score(0.75, 10) > score(0.75, 1)


class _Lift:
    def calibrate(self, name, raw):
        return None if raw is None else 1.0


def test_calibration_cannot_invent_evidence():
    dull = dict(appearance=0.55, geometry=0.3, temporal=None, texture=0.48,
                context=0.4, colour=0.45)
    assert fuse(**dull, calibrator=_Lift())[0] == fuse(**dull)[0]
    real = {**dull, 'context': 1.0}
    assert fuse(**real, calibrator=_Lift())[0] > fuse(**real)[0]


def test_calibrator_ranks_against_recent_scores():
    cal = ScoreCalibrator()
    assert cal.calibrate('a', 0.73) == 0.73
    for v in np.linspace(0, 0.6, cfg.calib_min_samples + 5):
        cal.calibrate('a', float(v))
    assert cal.calibrate('a', 0.99) > 0.9
    assert cal.calibrate('a', None) is None


# ── Single checks ─────────────────────────────────────────────────────────

def test_shape_check_has_no_opinion_without_an_outline():
    rng = np.random.default_rng(0)
    flat = 140 + rng.integers(0, 12, (120, 120, 3))
    score, _ = geometry_evidence(flat.astype(np.uint8), (10, 10, 110, 110))
    assert 0.3 <= score <= 0.7


def test_drifting_box_stays_one_track():
    tracker = TemporalTracker(frame_diag=860)
    box, ages, scores = (100, 100, 200, 200), [], []
    for _ in range(7):
        (score, age), = tracker.update([{'bbox': box}])
        ages.append(age)
        scores.append(score)
        box = tuple(v + 15 for v in box)
    assert ages == [1, 2, 3, 4, 5, 6, 7]
    assert scores[0] == 0 and scores[-1] > 0.8


def test_boxes_merge_only_when_they_are_one_object():
    total = 1280 * 720
    assert box_utils.merge_ok((100, 100, 160, 160), (170, 100, 230, 160), total)[0]
    assert not box_utils.merge_ok((100, 100, 160, 160), (185, 185, 245, 245), total)[0]
    # Two big boxes used to merge, become too large, and both get deleted.
    big = [(0, 0, 700, 600), (720, 620, 1270, 715)]
    assert len(box_utils.merge_nearby_boxes(big, total)) == 2


# ── Sky ───────────────────────────────────────────────────────────────────

def test_empty_sky_is_dropped_but_a_dish_against_it_is_kept():
    torch = pytest.importorskip('torch')
    import horizon_model
    g, size = cfg.grid, (720, 480)
    sky = torch.zeros(g, g)
    sky[:int(0.4 * g)] = 1
    sky[:int(0.3 * g), int(0.3 * g):int(0.6 * g)] = 0
    dets = [{'bbox': b} for b in [(504, 0, 612, 120), (230, 0, 417, 134),
                                  (144, 336, 252, 432), (504, 144, 612, 240)]]
    kept, dropped = horizon_model.suppress_sky_boxes(dets, sky, size)
    assert dropped == 1 and len(kept) == 3
    assert horizon_model.suppress_sky_boxes(dets, None, size) == (dets, 0)


def test_silhouettes_are_found_without_any_model():
    torch = pytest.importorskip('torch')
    import sky_silhouette
    sky = torch.ones(20, 20)
    sky[3:6, 8:10] = 0
    sky[10:13, 14:17] = 0
    assert len(sky_silhouette.propose(None, sky, (400, 400))) == 2
    assert sky_silhouette.propose(None, torch.zeros(20, 20), (400, 400)) == []


def test_sky_map_is_reused_only_in_live_mode():
    pytest.importorskip('torch')
    import horizon_model
    assert horizon_model._LIVE_MODE is False


# ── Position ──────────────────────────────────────────────────────────────

SIZE = (640, 480)
ORIGIN = {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
BOX = (310, 300, 330, 420)


def test_object_position_follows_camera_and_rover():
    front = object_position.estimate(BOX, SIZE, ORIGIN, 'cam_front')
    left = object_position.estimate(BOX, SIZE, ORIGIN, 'cam_left')
    turned = object_position.estimate(BOX, SIZE, {**ORIGIN, 'yaw': math.pi / 2},
                                      'cam_front')
    assert front['x'] > 0 and abs(front['y']) < 0.05
    assert left['y'] > 0 and abs(left['x']) < 0.05
    assert turned['y'] == pytest.approx(front['x'], abs=0.01)


def test_lower_in_the_image_means_closer():
    near = object_position.estimate((310, 380, 330, 440), SIZE, ORIGIN, 'cam_front')
    far = object_position.estimate((310, 250, 330, 270), SIZE, ORIGIN, 'cam_front')
    assert near['range_m'] < far['range_m']
    # Checked by hand: depression = atan((440-240)/240 * tan(vfov/2))
    f = 320 / math.tan(math.radians(69) / 2)
    assert near['range_m'] == pytest.approx(0.4155 / (200 / f), abs=0.002)


@pytest.mark.parametrize('box, pose, camera', [
    (BOX, None, 'cam_front'),
    (BOX, {'x': 1.0, 'y': 2.0, 'yaw': None}, 'cam_front'),
    (BOX, ORIGIN, 'cam_unknown'),
    ((300, 10, 340, 60), ORIGIN, 'cam_front'),
])
def test_no_position_is_better_than_a_guess(box, pose, camera):
    assert object_position.estimate(box, SIZE, pose, camera) is None


def test_shipped_camera_settings_are_possible():
    assert object_position.check_geometry() == []


# ── Ground filter ─────────────────────────────────────────────────────────

def test_ground_filter_keeps_everything_when_off():
    dets = [{'bbox': (0, 0, 9, 9), 'confidence': 0.5}]
    kept, dropped = reject_gate.filter_detections(dets, None)
    assert len(kept) == 1 and dropped == []


def test_ground_filter_margin_and_protection(monkeypatch):
    scores = {1: (0.20, 0.30), 2: (0.10, 0.40), 3: (0.10, 0.40)}
    monkeypatch.setattr(reject_gate, 'available', lambda: True)
    monkeypatch.setattr(reject_gate, 'score_crop', lambda im, b: scores[b])
    dets = [{'bbox': 1, 'confidence': 0.5}, {'bbox': 2, 'confidence': 0.5},
            {'bbox': 3, 'confidence': 0.9}]
    kept, dropped = reject_gate.filter_detections(dets, None)
    assert [d['bbox'] for d in kept] == [1, 3]
    assert [d['bbox'] for d in dropped] == [2]


# ── Markers, on a real simulator frame ────────────────────────────────────

def test_markers_in_a_real_frame():
    """Two posts (5 and 6) are visible, but they are small. One pass reads only
    one of them. Posts that aren't read slip through as "objects"."""
    import aruco_tools

    def read(image):
        return {m['id'] for m in aruco_tools.detect_in_image(image)}
    frame = cv2.imread(str(IMAGES / 'camera-view-shapes.jpg'))
    double = cv2.resize(frame, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    assert len(read(frame)) == 1
    assert read(frame) | read(double) == {5, 6}


def test_marker_distance_uses_the_real_field_of_view():
    import aruco_tools
    K = aruco_tools.default_camera_matrix((720, 1280))
    half_width = math.degrees(math.atan(640 / K[0, 0]))
    assert half_width * 2 == pytest.approx(69.0)
    assert (K[0, 2], K[1, 2]) == (640, 360)


# ── Whole runs ────────────────────────────────────────────────────────────

def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def test_folder_mode_runs_from_start_to_end(models, tmp_path):
    """This crashed in v21 and v22: the run log rejected its own arguments."""
    import main
    frames = tmp_path / 'frames'
    frames.mkdir()
    for i, name in enumerate(['camera-view-shapes.jpg', 'camera-view-helmet.jpg']):
        (frames / f'f{i}.jpg').write_bytes((IMAGES / name).read_bytes())
    main.run_folder(models, str(frames), debug=True)

    out = Path(cfg.output_dir)
    log = read_jsonl(out / 'run_log.jsonl')
    assert log[0]['kind'] == 'run_header' and log[0]['n_frames'] == 2
    assert log[-1]['kind'] == 'run_summary'
    for i in range(2):
        for rec in json.loads((out / f'f{i}_results.json').read_text()):
            assert Path(rec['crop_path']).exists()
            assert rec['record_schema'] == 'v21'
            assert rec['object_pos'] is None


def test_single_image_mode(models):
    import main
    main.run_image(models, str(IMAGES / 'camera-view-helmet.jpg'))
    assert (Path(cfg.output_dir) / 'camera-view-helmet_results.json').exists()


def test_an_object_in_view_is_not_learned_as_ground(models):
    torch = pytest.importorskip('torch')
    from terrain_bank import TerrainBank
    bank = TerrainBank(2, 'cpu')
    bank.add(torch.tensor([[1.0, 0.0]] * 200))
    for _ in range(cfg.bank_warmup_frames):
        bank.end_frame()
    strange = torch.tensor([[0.0, 1.0]])
    bank.maybe_add(strange, bank.score(strange))
    assert bank.count == 200 and float(bank.score(strange)) > 0.9


def odometry(x, y, yaw):
    q = NS(w=math.cos(yaw / 2), x=0.0, y=0.0, z=math.sin(yaw / 2))
    return NS(pose=NS(pose=NS(position=NS(x=x, y=y), orientation=q)))


def test_live_mode_saves_detections_path_and_log(models):
    import live
    topics = cfg.camera_topics[:2]
    frame = cv2.cvtColor(cv2.imread(str(IMAGES / 'camera-view-shapes.jpg')),
                         cv2.COLOR_BGR2RGB)
    det = live.LiveDetector(models, topics, save_every=2)
    for i in range(12):
        det.on_odometry(odometry(i * 0.1, 0.0, math.pi / 2))
        for t in topics:
            assert det.on_frame(frame, t) is True
    det.on_frame(np.zeros((0, 0, 3), np.uint8), topics[0])      # broken frame
    det.on_frame(frame, topics[1])
    det.close()

    out = Path(cfg.output_dir)
    assert det.pose == {'x': 1.1, 'y': 0.0, 'yaw': round(math.pi / 2, 4)}
    assert len(det.errors) == 1, 'a broken frame is logged, not fatal'
    assert len(read_jsonl(out / 'trail.jsonl')) == 2
    assert list(out.glob('cam_front_*_results.json'))
    assert (out / 'terrain_bank_cam_rear.npz').exists()
    kinds = [e['kind'] for e in read_jsonl(out / 'run_log.jsonl')]
    assert kinds[0] == 'run_header' and kinds[-1] == 'run_summary'


def test_live_mode_with_stand_in_ros(models, monkeypatch):
    """Runs the ROS loop itself against a fake rclpy."""
    import live
    frame = cv2.imread(str(IMAGES / 'camera-view-helmet.jpg'))
    subs, spins = [], []

    class Node:
        def create_subscription(self, kind, topic, callback, depth):
            subs.append((topic, callback))

        def destroy_node(self):
            pass

    def spin_once(node, timeout_sec):
        spins.append(1)
        if len(spins) > 4:
            raise KeyboardInterrupt
        for topic, callback in subs:
            callback(odometry(1, 2, 0) if topic == cfg.odom_topic else frame)

    def module(name, **attrs):
        m = types.ModuleType(name)
        vars(m).update(attrs)
        monkeypatch.setitem(sys.modules, name, m)

    module('rclpy', init=lambda: None, ok=lambda: True, shutdown=lambda: None,
           create_node=lambda name: Node(), spin_once=spin_once)
    module('cv_bridge', CvBridge=lambda: NS(
        imgmsg_to_cv2=lambda m, desired_encoding: m))
    module('nav_msgs')
    module('nav_msgs.msg', Odometry=object)
    module('sensor_msgs')
    module('sensor_msgs.msg', Image=object)

    live.run_live(models, NS(all_cameras=True, topic=None, save_every=1,
                             preview=False, duration=None))
    assert len(subs) == 5
    log = read_jsonl(Path(cfg.output_dir) / 'run_log.jsonl')
    assert log[-1]['frames_saved']['cam_right'] == 2


def test_records_say_which_code_made_them():
    det = {'bbox': (10, 10, 60, 70), 'confidence': 0.5, 'label': 'anomaly'}
    pose = {'x': 1.2, 'y': -0.5, 'yaw': 0.9}
    rec = io_utils.build_record(det, 1, 'f', None, 'cam_front', pose=pose)
    assert rec['pose'] == pose and rec['object_pos'] is None
    assert rec['package_version'] == run_log.SCHEMA['package']
