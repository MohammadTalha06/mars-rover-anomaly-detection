"""Tests for the offboard half. Run with: pytest

MobileCLIP and Gemini are replaced by simple stand-ins, so no downloads or API
key are needed.
"""
import io
import json
import urllib.error

import cv2
import numpy as np
import pytest

import run_offboard
import s0_ingest
import s1_encode_reject
import s2_dedup
import s4_report
import s5_maps
from config import OffboardConfig, cfg

COLOURS = {'dish': (230, 230, 230), 'hammer': (30, 30, 160),
           'sky': (240, 180, 120)}
KINDS = list(COLOURS)


@pytest.fixture(autouse=True)
def setup(tmp_path, monkeypatch):
    for k, v in vars(OffboardConfig()).items():
        setattr(cfg, k, v)
    cfg.work_dir = str(tmp_path / 'work')
    cfg.pacing_start_s = cfg.pacing_min_s = 0.0
    monkeypatch.setenv('OFFBOARD_VLM_API_KEY', 'test-key')

    def encode_images(images):
        # Close to one axis per kind of object, with a little noise.
        out = []
        for im in images:
            rgb = np.asarray(im).reshape(-1, 3).mean(0)[::-1]
            d = [np.abs(rgb - c).sum() for c in COLOURS.values()]
            v = np.eye(4)[int(np.argmin(d))] + 0.05 * np.sin(rgb[0] + np.arange(4))
            out.append(v / np.linalg.norm(v))
        return np.array(out, np.float32)
    concepts = np.zeros((len(cfg.reject_concepts), 4), np.float32)
    concepts[0, KINDS.index('sky')] = 1
    monkeypatch.setattr(s1_encode_reject, 'encode_images', encode_images)
    monkeypatch.setattr(s1_encode_reject, 'encode_texts', lambda t: concepts)
    monkeypatch.setattr(s2_dedup, '_sharpness', lambda p: 1.0)


@pytest.fixture
def onboard(tmp_path):
    """A fake drive: a dish seen 6 times, a hammer seen once, sky twice."""
    folder = tmp_path / 'onboard'
    folder.mkdir()
    rng = np.random.default_rng(0)
    shots = [('dish', 5, 5)] * 6 + [('hammer', 5.5, 5)] + [('sky', 0, 9)] * 2
    for i, (kind, x, y) in enumerate(shots):
        frame = f'cam_front_{i:03d}'
        rec = {'frame': frame, 'id': 1, 'camera': 'cam_front',
               'rejection_score': 0.5 + i / 100, 'group': 'dino_candidate',
               'pose': {'x': i * 1.0, 'y': 0.0, 'yaw': 0.0},
               'object_pos': {'x': x + rng.normal(0, 0.3), 'y': y,
                              'range_m': 4.0, 'truncated': False},
               'record_schema': 'v21', 'package_version': 'detection_v23'}
        (folder / f'{frame}_results.json').write_text(json.dumps([rec]))
        img = np.clip(np.array(COLOURS[kind]) + rng.integers(
            -9, 9, (60, 80, 3)), 0, 255).astype(np.uint8)
        cv2.imwrite(str(folder / f'{frame}_landmark_01.jpg'), img)
    (folder / 'trail.jsonl').write_text(
        ''.join(json.dumps({'x': i, 'y': 0}) + '\n' for i in range(9)) + '{"x": 9')
    (folder / 'run_log.jsonl').write_text(
        json.dumps({'kind': 'run_header', 'package_version': 'detection_v23'}) + '\n')
    return str(folder)


def answer(*objects):
    return [dict(verdict=v, name=n, description=f'A {n} <b>& more',
                 confidence=0.9) for v, n in objects]


@pytest.fixture
def gemini(monkeypatch):
    """Answers each question with the next item of .replies."""
    class Fake:
        replies, asked = [], 0

        def __call__(self, images, key, pacer, deadline=None):
            self.asked += 1
            reply = self.replies.pop(0) if self.replies else answer(
                ('object', 'thing'))
            if isinstance(reply, Exception):
                raise reply
            pacer.on_success()
            return reply
    fake = Fake()
    monkeypatch.setattr(s4_report, 'ask', fake)
    return fake


def go(onboard_dir, *extra):
    run_offboard.main(['--run', 'r', '--onboard-dir', onboard_dir, *extra])


def load(name):
    return s0_ingest.read_json(f'{cfg.work_dir}/r/{name}')


def n_pages(path):
    with open(path, 'rb') as f:
        data = f.read()
    return data.count(b'/Type /Page\n') + data.count(b'/Type /Page ')


# ── The whole thing ───────────────────────────────────────────────────────

def test_crops_become_a_pdf(onboard, gemini):
    gemini.replies = [answer(('object', 'satellite dish')),
                      answer(('object', 'hammer'), ('marker_post', None))]
    go(onboard)
    clusters = load('clusters.json')
    assert [c['size'] for c in clusters] == [6, 1]
    assert clusters[1]['object_pos']['n'] == 1, 'seen once is still a find'
    assert n_pages(f'{cfg.work_dir}/r/report_r.pdf') == 3
    assert set(load('maps.json')['per_landmark']) == {'1', '2'}

    with open(f'{cfg.work_dir}/r/provenance.jsonl') as f:
        log = [json.loads(line) for line in f]
    onb = next(e for e in log if e['kind'] == 'onboard')
    rep = next(e for e in log if e.get('stage') == 'report')
    assert onb['packages'] == ['detection_v23'] and onb['header']
    assert rep['n_calls'] == 2 and rep['n_429'] == 0
    assert 'test-key' not in json.dumps(log)


def test_reject_stage_can_run_twice(onboard, gemini):
    """This crashed in v5 on answers left from the first run."""
    go(onboard)
    first = load('manifest.json')
    run_offboard.main(['--run', 'r', '--from-stage', 'reject'])
    again = load('manifest.json')
    assert [r['reject'] for r in first] == [r['reject'] for r in again]
    assert sum(r['reject'] for r in again) == 2


def test_missing_and_broken_crops_are_kept_and_marked(onboard, tmp_path, gemini):
    (tmp_path / 'onboard/cam_front_000_landmark_01.jpg').unlink()
    (tmp_path / 'onboard/cam_front_001_landmark_01.jpg').write_bytes(b'junk')
    go(onboard)
    rows = load('manifest.json')
    assert rows[0]['status'] == 'missing_crop' and rows[0]['reject'] is None
    assert rows[1]['reject_reason'].startswith('unreadable_crop')
    assert load('clusters.json')[0]['size'] == 4


# ── Merging ───────────────────────────────────────────────────────────────

def crop(x=None, y=0.0, pose=(0, 0), range_m=3.0, truncated=False):
    return {'pose': {'x': pose[0], 'y': pose[1], 'yaw': 0.0},
            'object_pos': None if x is None else {
                'x': x, 'y': y, 'range_m': range_m, 'truncated': truncated}}


def groups(embs, rows):
    embs = np.array(embs, np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    return s2_dedup.group(s2_dedup.pair_scores(embs, rows)[0])


def test_a_chain_of_lookalikes_is_not_one_object():
    """Each crop is like its neighbour, but the ends have nothing in common.
    Joining in chains made one group of these."""
    angles = np.linspace(0, np.pi, 9)
    embs = np.stack([np.cos(angles), np.sin(angles)], 1)
    assert np.all((embs[:-1] * embs[1:]).sum(1) > cfg.dedup_confirm_threshold)
    found = groups(embs, [crop(5)] * 9)
    assert len(found) > 1
    for g in found:
        assert not {0, 8} <= set(g)


def test_same_object_from_far_apart_rover_positions_is_one():
    rows = [crop(5 + d, pose=(d * 20, 0)) for d in (0, 0.3, 0.6)]
    assert len(groups([[1, 0]] * 3, rows)) == 1


def test_identical_things_in_different_places_stay_apart():
    rows = [crop(0), crop(0.2), crop(30), crop(30.2)]
    assert sorted(map(sorted, groups([[1, 0]] * 4, rows))) == [[0, 1], [2, 3]]


def test_different_things_in_one_place_stay_apart():
    assert len(groups([[1, 0], [0.4, 1]], [crop(2), crop(2.3)])) == 2


def test_without_positions_the_rover_distance_decides():
    near = [crop(pose=(0, 0)), crop(pose=(1, 0))]
    far = [crop(pose=(0, 0)), crop(pose=(9, 0))]
    assert len(groups([[1, 0]] * 2, near)) == 1
    assert len(groups([[1, 0]] * 2, far)) == 2
    no_pose = [{'pose': None, 'object_pos': None}] * 2
    assert len(groups([[1, 0]] * 2, no_pose)) == 1


def test_allowed_distance_grows_with_range():
    r = s2_dedup.match_radius(np.array([1.0, 15.0, 15.0]),
                              np.array([False, False, True]))
    assert r[0, 0] < r[1, 1] < r[2, 2]


# ── Naming ────────────────────────────────────────────────────────────────

def test_failed_answers_are_asked_again_and_good_ones_are_not(onboard, gemini):
    gemini.replies = [answer(('object', 'dish')), OSError('no network')]
    go(onboard)
    assert [e['pending'] for e in load('report.json')] == [False, True]
    assert gemini.asked == 2
    gemini.replies = [answer(('object', 'hammer'))]
    run_offboard.main(['--run', 'r', '--from-stage', 'report'])
    assert gemini.asked == 3
    assert [e['name'] for e in load('report.json')] == ['dish', 'hammer']


def test_old_answers_are_dropped_when_the_groups_changed(onboard, gemini):
    go(onboard)
    asked = gemini.asked
    cfg.dedup_confirm_threshold = 1.01      # nothing may merge any more
    run_offboard.main(['--run', 'r', '--from-stage', 'dedup'])
    assert len(load('clusters.json')) == 7
    report = load('report.json')
    assert len(report) == 7 and gemini.asked > asked
    sizes = {c['cluster_id']: c['size'] for c in load('clusters.json')}
    assert all(e['sightings'] == sizes[e['cluster_id']] for e in report)


def test_dismissed_things_get_a_second_look(onboard, gemini):
    gemini.replies = [answer(('terrain', None)), answer(('object', 'dish')),
                      answer(('terrain', None)), answer(('unsure', None))]
    go(onboard)
    assert [e['verdict'] for e in load('report.json')] == ['object', 'terrain']
    assert gemini.asked == 4


def test_time_budget_leaves_the_rest_for_later(onboard, gemini):
    go(onboard, '--time-budget', '0.000001')
    assert gemini.asked == 0
    assert all(e['pending'] for e in load('report.json'))


def test_missing_key_stops_at_once(onboard, monkeypatch, capsys):
    """This used to finish with every object "unsure" and no error."""
    monkeypatch.delenv('OFFBOARD_VLM_API_KEY')
    with pytest.raises(SystemExit):
        go(onboard)
    assert 'OFFBOARD_VLM_API_KEY' in capsys.readouterr().err
    go(onboard, '--no-vlm')
    assert n_pages(f'{cfg.work_dir}/r/report_r.pdf') == 1


def test_marker_posts_named_as_objects_are_caught():
    text = json.dumps({'objects': [
        {'verdict': 'object', 'name': 'ArUco marker post (left)'},
        {'verdict': 'Object ', 'name': 'hammer'},
        {'verdict': 'banana', 'name': None}]})
    got = [o['verdict'] for o in s4_report.parse_answer(f'```json\n{text}\n```')]
    assert got == ['marker_post', 'object', 'unsure']
    assert s4_report.parse_answer('sorry, no')[0]['verdict'] == 'unsure'


def test_too_many_requests_slows_down_then_works(monkeypatch):
    sent, slept = [], []

    def urlopen(req, timeout):
        sent.append(req)
        if len(sent) == 1:
            raise urllib.error.HTTPError(
                req.full_url, 429, 'slow down', {},
                io.BytesIO(b'"retryDelay": "7s"'))
        return io.BytesIO(b'{"ok": 1}')
    monkeypatch.setattr(s4_report.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(s4_report.time, 'sleep', slept.append)
    cfg.pacing_start_s = 4.0
    pacer = s4_report.Pacer()
    assert s4_report._post(b'{}', 'secret', pacer, None) == {'ok': 1}
    assert slept == [9] and pacer.n_429 == 1 and pacer.wait_s > 4.0
    assert 'secret' not in sent[0].full_url


# ── Report ────────────────────────────────────────────────────────────────

def test_two_objects_in_one_crop_get_their_own_maps(onboard, gemini):
    """Maps were stored per group, so the second object's map replaced the
    first one's and a dish was labelled "marker_post"."""
    gemini.replies = [answer(('object', 'dish'), ('object', 'panel')),
                      answer(('object', 'hammer'))]
    go(onboard)
    assert set(load('maps.json')['per_landmark']) == {'1', '2', '3'}
    assert n_pages(f'{cfg.work_dir}/r/report_r.pdf') == 4


def test_long_text_still_fits_on_one_page(onboard, gemini):
    long = answer(('object', 'dish'))
    long[0].update(description='word ' * 700, mars_plausibility='no ' * 300)
    gemini.replies = [long, answer(('terrain', None)), answer(('terrain', None))]
    go(onboard)
    assert n_pages(f'{cfg.work_dir}/r/report_r.pdf') == 2


def test_object_position_is_preferred_over_the_rovers():
    e = {'object_pos': {'x': 1, 'y': 2}, 'pose': {'x': 8, 'y': 9}}
    assert s5_maps.position(e) == (1, 2, True)
    assert s5_maps.position({'pose': {'x': 8, 'y': 9}}) == (8, 9, False)
    assert s5_maps.position({}) is None
