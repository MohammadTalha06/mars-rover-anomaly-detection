"""Stage 6: the PDF. One page of findings, then one page per landmark.

It only lays out what earlier stages worked out. Missing data is shown as
missing.
"""
import os
from datetime import datetime
from xml.sax.saxutils import escape

import s0_ingest
from s5_maps import landmarks, position

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import (Image, KeepInFrame, PageBreak, Paragraph,
                                    SimpleDocTemplate, Spacer, Table,
                                    TableStyle)
except ImportError as exc:
    raise SystemExit(f'[pdf] needs reportlab ({exc})')

MARGIN_X, MARGIN_Y = 18 * mm, 16 * mm
# A little less than the free area, because reportlab adds its own padding.
PAGE_W = A4[0] - 2 * MARGIN_X - 12
PAGE_H = A4[1] - 2 * MARGIN_Y - 14

_ss = getSampleStyleSheet()
TITLE = ParagraphStyle('t', parent=_ss['Title'], fontSize=20, spaceAfter=2)
SUB = ParagraphStyle('s', parent=_ss['Normal'], fontSize=10.5, spaceAfter=10,
                     textColor=colors.HexColor('#555555'))
H2 = ParagraphStyle('h2', parent=_ss['Heading2'], fontSize=13, spaceBefore=8,
                    spaceAfter=5)
H3 = ParagraphStyle('h3', parent=_ss['Heading3'], fontSize=11, spaceBefore=6,
                    spaceAfter=3)
BODY = ParagraphStyle('b', parent=_ss['Normal'], fontSize=9.5, leading=12.5)
NOTE = ParagraphStyle('n', parent=_ss['Normal'], fontSize=8.5, leading=11,
                      textColor=colors.HexColor('#777777'))


def para(text, style=BODY):
    # Descriptions come from a model. A stray "<" or "&" would break the PDF.
    return Paragraph(escape(str(text)), style)


def picture(path, max_w_mm, max_h_mm):
    if not path or not os.path.isfile(path):
        return None
    try:
        w, h = ImageReader(path).getSize()
    except Exception:
        return None
    scale = min(max_w_mm * mm / w, max_h_mm * mm / h)
    return Image(path, width=w * scale, height=h * scale)


def table(pairs):
    t = Table([[Paragraph(f'<b>{escape(k)}</b>', BODY), para(v)]
               for k, v in pairs], colWidths=[45 * mm, 110 * mm])
    t.setStyle(TableStyle([
        ('GRID', (0, 0), (-1, -1), 0.4, colors.HexColor('#cccccc')),
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#f4f6f8')),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    return t


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont('Helvetica', 8)
    canvas.setFillGray(0.5)
    canvas.drawRightString(A4[0] - MARGIN_X, 10 * mm, f'Page {doc.page}')
    canvas.restoreState()


def findings(entries, objects, maps, trail):
    others = [e for e in entries if e.get('verdict') != 'object']
    # Two objects can share one group of crops. Count that group once.
    groups = {e['cluster_id']: int(e.get('sightings') or 0) for e in objects}
    cams = sorted({c for e in objects for c in (e.get('cameras') or [])})
    page = [
        para('CRISS Robotics 2026', TITLE),
        para('Marsyard Autonomous Exploration Report', SUB),
        table([
            ('Landmarks reported', len(objects)),
            ('Crops behind them', sum(groups.values())),
            ('Cameras', ', '.join(cams) or 'none'),
            ('Dismissed', len(others)),
            ('Rover path points', len(trail) or 'not recorded'),
            ('Generated', datetime.now().strftime('%Y-%m-%d %H:%M')),
        ]),
        Spacer(1, 4 * mm), para('Map', H2)]
    overview = picture(maps.get('overview'), 150, 120)
    if overview:
        page += [overview, para(
            'Metres from the rover\'s starting point. Stars carry the landmark '
            'number used on the following pages. Position comes from wheel '
            'odometry and IMU only, so it drifts on long runs.', NOTE)]
    else:
        page.append(para('No rover position was recorded for this run.', NOTE))
    if others:
        counts = {}
        for e in others:
            counts[e['verdict']] = counts.get(e['verdict'], 0) + 1
        page += [para('Dismissed candidates', H3), para(
            'Flagged by the rover, then rejected: ' + ', '.join(
                f'{n} {v.replace("_", " ")}' for v, n in sorted(counts.items()))
            + '.', NOTE)]
    return page


def landmark_page(n, e, rows_by_id, maps):
    row = rows_by_id.get(e.get('representative_crop'), {})
    page = [para(f'Landmark {n}: {e.get("name") or "unnamed object"}', H2),
            picture(row.get('tight_path') or row.get('crop_path'), 95, 70)
            or para('[crop image not found]', NOTE),
            Spacer(1, 2 * mm)]
    for title, key in (('Description', 'description'),
                       ('Could this occur on Mars?', 'mars_plausibility'),
                       ('Use for the mission', 'mission_relevance')):
        if e.get(key):
            page += [para(title, H3), para(e[key])]

    page += [para('Location', H3),
             picture(maps.get('per_landmark', {}).get(str(n)), 105, 75)
             or para('No position was recorded, so it is not on the map.', NOTE),
             Spacer(1, 2 * mm)]

    def value(key, fmt=str):
        return '[not recorded]' if e.get(key) in (None, [], '') else fmt(e[key])
    details = [('Sightings', value('sightings')),
               ('Cameras', value('cameras', ', '.join))]
    p = position(e)
    if p:
        text = f'{p[0]:.2f} m, {p[1]:.2f} m'
        spread = (e.get('object_pos') or {}).get('spread_m')
        if p[2] and spread:
            text += f' (sightings up to {spread:.1f} m apart from this)'
        details.append(('Object position' if p[2] else 'Rover position', text))
    details += [('Model confidence', value('vlm_confidence')),
                ('Crop', value('representative_crop')),
                ('Found by', ', '.join(f'{k} x{v}' for k, v in sorted(
                    (e.get('groups') or {}).items())) or '[not recorded]')]
    return page + [table(details)]


def run(run_name, out_path=None):
    out = s0_ingest.run_dir(run_name)
    entries = s0_ingest.read_json(os.path.join(out, 'report.json'))
    maps_path = os.path.join(out, 'maps.json')
    maps = s0_ingest.read_json(maps_path) if os.path.isfile(maps_path) else {}
    trail = s0_ingest.load_trail(run_name)
    rows = {r['crop_id']: r for r in s0_ingest.load_manifest(run_name)}
    objects = landmarks(entries)

    pages = [findings(entries, objects, maps, trail)]
    pages += [landmark_page(n, e, rows, maps) for n, e in enumerate(objects, 1)]
    story = []
    for i, page in enumerate(pages):
        if i:
            story.append(PageBreak())
        # The rules ask for one page each, so a long one is shrunk to fit.
        story.append(KeepInFrame(PAGE_W, PAGE_H, page, mode='shrink'))

    out_path = out_path or os.path.join(out, f'report_{run_name}.pdf')
    SimpleDocTemplate(
        out_path, pagesize=A4, leftMargin=MARGIN_X, rightMargin=MARGIN_X,
        topMargin=MARGIN_Y, bottomMargin=MARGIN_Y,
        title=f'Marsyard report: {run_name}',
    ).build(story, onFirstPage=_footer, onLaterPages=_footer)
    print(f'[pdf] {len(objects)} landmarks -> {out_path}')
    return out_path
