"""Turns an onboard output folder into the final PDF.

    python3 run_offboard.py --run myrun --onboard-dir ../onboard/criss_output
    python3 run_offboard.py --run myrun --from-stage report

Stages: ingest, reject, dedup, tighten, report, maps, pdf.
"""
import argparse
import os

import provenance
import s0_ingest
import s1_encode_reject
import s2_dedup
import s3_tighten
import s4_report
import s5_maps
import s6_pdf

STAGES = ['ingest', 'reject', 'dedup', 'tighten', 'report', 'maps', 'pdf']


def main(argv=None):
    p = argparse.ArgumentParser(description='Onboard crops to PDF report')
    p.add_argument('--run', required=True, help='name for this run')
    p.add_argument('--onboard-dir', help='output folder of the onboard detector')
    p.add_argument('--from-stage', default='ingest', choices=STAGES,
                   help='continue from here, using the earlier results')
    p.add_argument('--no-vlm', action='store_true',
                   help='skip naming, no API key needed')
    p.add_argument('--time-budget', type=float, metavar='SECONDS',
                   help='stop asking Gemini after this long')
    p.add_argument('--pdf-out', help='where to save the PDF')
    args = p.parse_args(argv)
    stages = STAGES[STAGES.index(args.from_stage):]
    if 'ingest' in stages and not args.onboard_dir:
        p.error('--onboard-dir is needed when starting from ingest')
    # Fail now rather than after an hour of earlier stages.
    if 'report' in stages and not args.no_vlm \
            and not os.environ.get('OFFBOARD_VLM_API_KEY'):
        p.error('set OFFBOARD_VLM_API_KEY, or use --no-vlm')

    run = args.run
    provenance.run_start(run, stages, args.onboard_dir)
    header = None
    if 'ingest' in stages:
        s0_ingest.ingest(args.onboard_dir, run)
        header = s0_ingest.onboard_header(args.onboard_dir)
    provenance.onboard(run, s0_ingest.load_manifest(run), header)

    def done(stage, **counts):
        provenance.event(run, 'stage', stage=stage, **counts)

    if 'reject' in stages:
        rows = s1_encode_reject.run(run)
        done('reject', n_crops=len(rows),
             n_rejected=sum(1 for r in rows if r['reject']))
    if 'dedup' in stages:
        clusters = s2_dedup.run(run)
        done('dedup', n_groups=len(clusters),
             largest=max((c['size'] for c in clusters), default=0))
    if 'tighten' in stages:
        done('tighten', backend=s3_tighten.run(run))
    if 'report' in stages:
        entries, calls = s4_report.run(run, args.time_budget, not args.no_vlm)
        done('report', n_entries=len(entries), **calls)
    if 'maps' in stages:
        maps = s5_maps.run(run)
        done('maps', n_maps=len(maps['per_landmark']))
    if 'pdf' in stages:
        done('pdf', out=s6_pdf.run(run, args.pdf_out))


if __name__ == '__main__':
    main()
