"""Stage 4: ask Gemini what each object is.

Only one crop per object is sent, with up to two other views. The answer has a
verdict: object, marker_post, terrain or unsure. Only "object" becomes a
landmark, everything else is listed as dismissed.

Needs OFFBOARD_VLM_API_KEY. Progress is saved as it goes, so a stopped run
continues where it was.
"""
import base64
import json
import os
import re
import time
import urllib.error
import urllib.request

from config import cfg
import s0_ingest

VERDICTS = ('object', 'marker_post', 'terrain', 'unsure')

_PROMPT = (
    'You are analysing image crops taken by a rover on a Mars-yard '
    'course. Each crop was flagged as possibly containing something that '
    'is not part of the natural terrain. Look carefully at the image(s) '
    '-- multiple images, if present, are different views of the SAME '
    'candidate region (they may show the same object from different '
    'angles, or the same crop may happen to contain more than one '
    'distinct object -- describe every distinct object you actually '
    'see, do not pick just one).\n\n'
    'IMPORTANT GENERAL CAUTIONS (apply these to every photo equally -- '
    'they are not a guess about what THIS specific photo contains):\n'
    '- This course has grey ArUco navigation marker posts (a thin metal '
    'post with a flat grey face showing a black-and-white square '
    'barcode-like pattern). These are NOT tool boxes, panels, or '
    'equipment -- verdict "marker_post" for these, never a landmark '
    'name.\n'
    '- A marker post visible in the photo does NOT rule out a real '
    'object also being present. If BOTH a marker post AND a genuine '
    'distinct object (a tool, equipment, anything clearly man-made and '
    'not course infrastructure) are visible -- even overlapping -- '
    'report BOTH as separate entries in "objects" below: one with '
    'verdict "marker_post", one with verdict "object" and its name.\n'
    '- Before naming anything, ask yourself: could this equally be a '
    'plain rock, a shadow, a dune ridge, or blank terrain? If there is '
    'real doubt, use verdict "terrain" or "unsure" over inventing a '
    'specific name. Under-calling is better than a confident wrong '
    'name.\n\n'
    'Respond in JSON with exactly this shape:\n'
    '{\n'
    '  "objects": [\n'
    '    {\n'
    '      "verdict": "object" (a distinct foreign/man-made/out-of-place '
    'object, not a marker post) | "marker_post" | "terrain" | "unsure",\n'
    '      "name": your best short name (null unless verdict is '
    '"object"),\n'
    '      "description": 2-3 sentences: what it is, its apparent '
    'material/colour/condition, and anything notable. For "terrain"/'
    '"unsure"/"marker_post", briefly state what you actually see '
    'instead.,\n'
    '      "mars_plausibility": 1-2 sentences -- could an object like '
    'this plausibly occur naturally on Mars, or does its presence imply '
    'human/robotic activity? Say which and why briefly. Null unless '
    'verdict is "object".,\n'
    '      "mission_relevance": 1-2 sentences -- would this be useful to '
    'a Mars mission (a tool that could be retrieved or used, equipment '
    'worth investigating, a hazard worth avoiding), or is it incidental? '
    'Null unless verdict is "object".,\n'
    '      "confidence": 0-1\n'
    '    }\n'
    '    // one entry per DISTINCT thing visible. If the crop shows '
    'nothing but terrain, "objects" has exactly one entry with verdict '
    '"terrain".\n'
    '  ]\n'
    '}\n'
    'Base everything only on what is visible. Do not guess beyond the '
    'image evidence.'
)


class Pacer:
    """Waits between calls. Speeds up while it works, backs off on HTTP 429."""

    def __init__(self):
        self.wait_s = cfg.pacing_start_s
        self.streak = self.n_calls = self.n_429 = 0
        self.slept = 0.0

    def wait(self, deadline=None):
        if self.n_calls + self.n_429 == 0:
            return
        d = self.wait_s
        if deadline is not None:
            d = min(d, max(0.0, deadline - time.time()))
        time.sleep(d)
        self.slept += d

    def on_success(self):
        self.n_calls += 1
        self.streak += 1
        if self.streak >= cfg.pacing_decay_after:
            self.streak = 0
            self.wait_s = max(cfg.pacing_min_s, self.wait_s * cfg.pacing_decay)

    def on_429(self):
        self.n_429 += 1
        self.streak = 0
        self.wait_s = min(cfg.pacing_max_s, self.wait_s * cfg.pacing_backoff)

    def stats(self):
        return {'n_calls': self.n_calls, 'n_429': self.n_429,
                'final_wait_s': round(self.wait_s, 2),
                'total_sleep_s': round(self.slept, 1)}


def _post(body, key, pacer, deadline, tries=3):
    url = ('https://generativelanguage.googleapis.com/v1beta/models/'
           f'{cfg.vlm_model}:generateContent')
    for attempt in range(tries):
        if deadline is not None and time.time() >= deadline:
            raise TimeoutError('time budget used up')
        # The key goes in a header. In the URL it could end up in a log.
        req = urllib.request.Request(url, data=body, headers={
            'content-type': 'application/json', 'x-goog-api-key': key})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                out = json.load(r)
            pacer.on_success()
            return out
        except urllib.error.HTTPError as e:
            busy = e.code in (500, 502, 503)
            if (e.code != 429 and not busy) or attempt == tries - 1:
                raise
            delay = 5
            if e.code == 429:
                pacer.on_429()
                m = re.search(r"retryDelay['\"]?:\s*['\"]?(\d+)",
                              e.read().decode(errors='replace'))
                delay = int(m.group(1)) + 2 if m else 15
            if deadline is not None:
                delay = min(delay, max(0.0, deadline - time.time()))
            time.sleep(delay)


def parse_answer(text):
    """Gemini's JSON as a list of objects. Anything odd becomes "unsure"."""
    text = text.strip()
    text = text.removeprefix('```json').removeprefix('```').removesuffix('```')
    try:
        objects = json.loads(text)['objects']
        assert isinstance(objects, list) and objects
        assert all(isinstance(o, dict) for o in objects)
    except (ValueError, KeyError, TypeError, AssertionError):
        return [{'verdict': 'unsure', 'name': None, 'confidence': 0.0,
                 'description': f'[unreadable answer] {text[:500]}'}]
    for o in objects:
        v = str(o.get('verdict') or '').strip().lower()
        o['verdict'] = v if v in VERDICTS else 'unsure'
        # The model sometimes calls a marker post an object and then names it
        # "ArUco marker post". Three of those reached the July report.
        if o['verdict'] == 'object' and re.search(
                r'aruco|fiducial|marker post|navigation marker',
                str(o.get('name') or ''), re.I):
            o['verdict'] = 'marker_post'
    return objects


def ask(image_paths, key, pacer, deadline=None):
    pacer.wait(deadline)
    parts = []
    for p in image_paths:
        with open(p, 'rb') as f:
            data = base64.standard_b64encode(f.read()).decode()
        parts.append({'inline_data': {'mime_type': 'image/jpeg', 'data': data}})
    parts.append({'text': _PROMPT})
    out = _post(json.dumps({'contents': [{'parts': parts}]}).encode(),
                key, pacer, deadline)
    return parse_answer(out['candidates'][0]['content']['parts'][0]['text'])


def _entry(cluster, rep, answer, index, total, pending=False):
    return {
        'cluster_id': cluster['cluster_id'],
        'object_index': index,
        'objects_in_crop': total,
        'verdict': answer['verdict'],
        'name': answer.get('name'),
        'description': answer.get('description'),
        'mars_plausibility': answer.get('mars_plausibility'),
        'mission_relevance': answer.get('mission_relevance'),
        'vlm_confidence': answer.get('confidence'),
        'sightings': cluster['size'],
        'cameras': cluster['cameras'],
        'representative_crop': cluster['representative'],
        'members': cluster['members'],
        'min_internal_sim': cluster['min_internal_sim'],
        'pose': cluster['pose'],
        'object_pos': cluster['object_pos'],
        'groups': cluster['groups'],
        'onboard_evidence': rep.get('evidence'),
        'tightened': bool(rep.get('tightened')),
        'pending': pending,
    }


def _finished_entries(path, clusters):
    """Answers from an earlier run that are still valid.

    Failed and skipped objects are asked again. So is any group whose members
    changed, because stage 2 may have been run again since.
    """
    if not os.path.isfile(path):
        return []
    try:
        old = s0_ingest.read_json(path)
    except ValueError:
        return []
    members = {c['cluster_id']: c['members'] for c in clusters}
    return [e for e in old if not e.get('pending')
            and members.get(e['cluster_id']) == e.get('members')]


def run(run_name, time_budget_s=None, use_vlm=True):
    """Returns (entries, call statistics)."""
    key = os.environ.get('OFFBOARD_VLM_API_KEY')
    if use_vlm and not key:
        raise SystemExit(
            '[report] OFFBOARD_VLM_API_KEY is not set. Set it, or use --no-vlm '
            'to get a report where every object is "unsure".')

    rows = s0_ingest.load_manifest(run_name)
    out = s0_ingest.run_dir(run_name)
    clusters = s0_ingest.read_json(os.path.join(out, 'clusters.json'))
    by_id = {r['crop_id']: r for r in rows}
    path = os.path.join(out, 'report.json')
    pacer = Pacer()
    deadline = time.time() + time_budget_s if time_budget_s else None

    entries = _finished_entries(path, clusters)
    done = {e['cluster_id'] for e in entries}
    if done:
        print(f'[report] continuing, {len(done)} of {len(clusters)} done')

    def skipped(reason):
        return [{'verdict': 'unsure', 'name': None, 'confidence': 0.0,
                 'description': f'[{reason}]'}]

    for n, c in enumerate(clusters, 1):
        if c['cluster_id'] in done:
            continue
        rep = by_id[c['representative']]
        views = [c['representative']]
        if cfg.vlm_send_alternates:
            views += c['alternates']
        images = [by_id[v].get('tight_path') or by_id[v]['crop_path']
                  for v in views]
        pending = True
        if not use_vlm:
            answers = skipped('not described: naming was turned off')
        elif deadline is not None and time.time() >= deadline:
            answers = skipped('not described: time budget used up')
        else:
            print(f'[report] {n}/{len(clusters)}', flush=True)
            try:
                answers = ask(images, key, pacer, deadline)
                pending = False
                if cfg.report_reverify_dismissed and not any(
                        a['verdict'] in ('object', 'marker_post')
                        for a in answers):
                    try:
                        second = ask(images, key, pacer, deadline)
                    except Exception as exc:
                        print(f'[report] second look failed: {exc!r}')
                    else:
                        if any(a['verdict'] in ('object', 'marker_post')
                               for a in second):
                            answers = second
            except Exception as exc:
                answers = skipped(f'call failed: {exc!r}')
        entries += [_entry(c, rep, a, i, len(answers), pending)
                    for i, a in enumerate(answers)]
        if n % cfg.report_checkpoint_every == 0:
            s0_ingest.write_json(entries, path)

    entries.sort(key=lambda e: (e['cluster_id'], e['object_index']))
    s0_ingest.write_json(entries, path)

    counts = {v: sum(e['verdict'] == v for e in entries) for v in VERDICTS}
    print('[report] ' + ', '.join(f'{n} {v}' for v, n in counts.items()))
    n_pending = sum(e['pending'] for e in entries)
    if n_pending and use_vlm:
        print(f'[report] {n_pending} not answered. Run again with '
              f'--from-stage report to try only those.')
    return entries, pacer.stats()
