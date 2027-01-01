"""Stage 5: draw the overview map and one small map per landmark.

Landmarks are numbered the same way as in the PDF. Something with no known
position is left out and listed, never drawn at a guessed spot.
"""
import os

import s0_ingest


def landmarks(entries):
    """The objects that get a page, in page order."""
    return [e for e in entries if e.get('verdict') == 'object']


def position(entry):
    """(x, y, is_exact). Falls back to where the rover stood."""
    for key, exact in (('object_pos', True), ('pose', False)):
        p = entry.get(key) or {}
        if isinstance(p.get('x'), (int, float)) \
                and isinstance(p.get('y'), (int, float)):
            return float(p['x']), float(p['y']), exact
    return None


def _axes(ax):
    ax.set_xlabel('x (m from start)')
    ax.set_ylabel('y (m from start)')
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(True, linewidth=0.4, alpha=0.5)


def run(run_name):
    out = s0_ingest.run_dir(run_name)
    entries = s0_ingest.read_json(os.path.join(out, 'report.json'))
    trail = s0_ingest.load_trail(run_name)
    result = {'overview': None, 'per_landmark': {}}
    result_path = os.path.join(out, 'maps.json')

    points = [(n, e, position(e)) for n, e in enumerate(landmarks(entries), 1)]
    missing = [n for n, _, p in points if p is None]
    points = [(n, e, p) for n, e, p in points if p is not None]
    # One post can be in several groups, so these are sightings, not a count.
    posts = [p for p in (position(e) for e in entries
                         if e.get('verdict') == 'marker_post') if p]

    if not trail and not points:
        print('[maps] no positions in this run, so no maps '
              '(normal for a folder of photos)')
        s0_ingest.write_json(result, result_path)
        return result
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as exc:
        print(f'[maps] WARNING: no maps, matplotlib is missing ({exc})')
        s0_ingest.write_json(result, result_path)
        return result

    folder = os.path.join(out, 'maps')
    os.makedirs(folder, exist_ok=True)
    tx, ty = [p['x'] for p in trail], [p['y'] for p in trail]

    fig, ax = plt.subplots(figsize=(7.0, 6.0), dpi=150)
    if trail:
        ax.plot(tx, ty, '-', lw=1.2, color='#444444', label='Rover path')
        ax.plot(tx[0], ty[0], 'o', ms=8, color='#2e7d32', label='Start')
        ax.plot(tx[-1], ty[-1], 's', ms=8, color='#c62828', label='End')
    if posts:
        ax.plot([p[0] for p in posts], [p[1] for p in posts], 's', ms=4,
                color='#b0b0b0', label='Marker posts')
    for n, _, (x, y, _) in points:
        ax.plot(x, y, '*', ms=14, color='#1565c0', zorder=4)
        ax.annotate(str(n), (x, y), textcoords='offset points',
                    xytext=(6, 4), fontsize=8, zorder=5)
    if points:
        ax.plot([], [], '*', color='#1565c0', ms=12,
                label='Landmarks')
    ax.set_title('Rover path and landmarks')
    _axes(ax)
    ax.legend(loc='best', fontsize=8, framealpha=0.9)
    fig.tight_layout()
    result['overview'] = os.path.join(folder, 'overview.png')
    fig.savefig(result['overview'])
    plt.close(fig)

    for n, e, (x, y, _) in points:
        fig, ax = plt.subplots(figsize=(4.6, 3.6), dpi=150)
        if trail:
            ax.plot(tx, ty, '-', lw=1.0, color='#bbbbbb')
        for m, _, (ox, oy, _) in points:
            if m != n:
                ax.plot(ox, oy, '*', ms=8, color='#c5cae9')
        ax.plot(x, y, '*', ms=20, color='#d81b60', zorder=4)
        ax.set_title(f'Landmark {n} at ({x:.1f}, {y:.1f}) m', fontsize=9)
        _axes(ax)
        fig.tight_layout()
        p = os.path.join(folder, f'landmark_{n:03d}.png')
        fig.savefig(p)
        plt.close(fig)
        result['per_landmark'][str(n)] = p

    s0_ingest.write_json(result, result_path)
    print(f'[maps] overview and {len(points)} landmark maps')
    if missing:
        print(f'[maps] no position for landmark(s) {missing}, left out')
    return result
