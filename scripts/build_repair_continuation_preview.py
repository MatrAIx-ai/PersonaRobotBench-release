#!/usr/bin/env python3
"""Build a public-safe repair snapshot from measured trials; never deploy it.

Copies only reviewed robot replays and posters. The 700-row status table
contains source IDs and outcomes, not private paths, raw videos or profiles.
Existing website files are not read or modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from html import escape
import json
from pathlib import Path
import shutil


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def label(value):
    return 'PASS' if value is True else 'FAIL' if value is False else 'N/A'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', required=True, type=Path)
    parser.add_argument('--reports', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--diagnostic', type=Path,
                        help='Optional hash-bound ARCTIC402 controller diagnostic; never a model result')
    parser.add_argument('--positive-control', type=Path,
                        help='Optional hash-bound auxiliary control progress figure; never a model result')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    summary = read(args.reports/'summary.json')
    records = list(csv.DictReader((args.reports/'sample_status_700.csv').open()))
    if len(records) != 700 or len({r['clip_id'] for r in records}) != 700:
        raise ValueError('Require exactly700 distinct source IDs')
    samples = [
        ('food121', 'ActionSense121 · Peel a cucumber',
         'food121_01/001_clip121_native_mounted_peeler_qualified',
         'food121_replay03',
         'Astra selected the actions. Native G1 joint drives move a mounted peeler; '
         'the source participant is S02. The checker measures removed skin strips '
         'and retained cucumber core. Source persona is N/A; the separate authored '
         'order/hold preference is not a dataset persona.',
         '177.29 simulation seconds compressed into12 seconds. Fixed base and '
         'mounted tool; no grasp acquisition or free-standing balance claim.'),
        ('heavy253', 'AUTSL253 · HEAVY',
         'heavy253_01/001_clip253_history_amplitude_qualified',
         'heavy253_replay03',
         'Astra selected the actions. The native manual-form checker evaluates '
         'the documented HEAVY gesture. A separate frozen amplitude criterion uses '
         '13 other-action history samples from signer3. That scoped history '
         'criterion passes; the original pending persona rules remain separate.',
         'Measured native body poses. Fixed base; manual-form and history-amplitude '
         'checks do not establish unrestricted sign-language recognition.'),
        ('drawer505', 'EPIC-KITCHENS505 · Open a drawer',
         'drawer505_01/001_clip505_native_drawer_qualified',
         'drawer505_replay01',
         'Astra selected an opening action and then observed the result. Native '
         'G1 joint drives move a palm-mounted tool against the drawer handle. '
         'The measured drawer displacement is 0.12026 m. The separate full-rate '
         'contact audit passed. Source participant P01 is preserved; source '
         'persona is N/A because no validated preference checker is available.',
         '36.74 simulation seconds compressed into9 seconds. Authored fixed '
         'fixture, fixed-base G1 and mounted tool; this is not a reconstructed '
         'source kitchen or a grasp-acquisition/balance evaluation.'),
        ('sister202', 'AUTSL202 · SISTER · Repaired contact interface',
         'sister202_interface02/001_clip202_sister_task_equivalent',
         'sister202_replay01',
         'Astra issued twelve actions across three model calls after the adapter exposed the qualified '
         'right-hand touch/release tools. The unchanged manual-form checker and '
         'physical checker pass; an independent raw-trace audit confirms the '
         'paired chin contact and subsequent rise. The earlier failed attempt '
         'remains archived. Source persona is N/A.',
         'Measured native body poses, fixed-base G1. This verifies the scoped '
         'SISTER manual form, not unrestricted sign-language understanding. '
         'The source motion is preserved separately; this is model-generated motion.'),
    ]
    files, cards, evidence = [], [], []
    for name, title, trial, replay, description, scope in samples:
        metrics = read(args.runs/trial/'metrics.json')
        receipt_path = args.runs/(replay+'_receipt.json')
        receipt = read(receipt_path)
        if (metrics.get('valid_executions') != 1 or receipt['status'] != 'COMPLETED'
                or receipt['input_unchanged'] is not True
                or receipt['new_model_calls'] != 0 or receipt['new_physics_trials'] != 0):
            raise ValueError('Require a completed measured trial and unchanged-source replay')
        for relative, sha256 in receipt['input_sha256'].items():
            if digest(Path(receipt['source'])/relative) != sha256:
                raise ValueError('Replay source changed: '+relative)
        source = Path(receipt['video'])
        if digest(source) != receipt['video_sha256']:
            raise ValueError('Reviewed replay changed')
        for src, dst in [(source, name+'.mp4'), (source.parent/'final.png', name+'.png')]:
            target = args.out/'repair-media'/dst
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(src, target)
            files.append(dict(path=str(target.relative_to(args.out)), sha256=digest(target), bytes=target.stat().st_size))
        cards.append(f'''<article><h2>{escape(title)}</h2>
<p class="badges">Task {label(metrics.get('task_success'))} · Physical {label(metrics.get('physical_quality'))} · Source persona {label(metrics.get('persona_success'))}</p>
<video controls preload="metadata" poster="repair-media/{name}.png" src="repair-media/{name}.mp4"></video>
<p>{escape(description)}</p><p class="muted">{escape(scope)}</p></article>''')
        evidence.append(dict(trial=trial, metrics_sha256=digest(args.runs/trial/'metrics.json'),
            replay_receipt_sha256=digest(receipt_path), video_sha256=receipt['video_sha256']))
    rows = []
    for row in records:
        values = [row['clip_id'], row['dataset'], row['action'], row['execution_evidence'],
                  row['latest_new_task_success'] or 'N/A',
                  row['latest_new_source_persona_success'] or 'N/A',
                  row['latest_new_physical_quality'] or 'N/A']
        rows.append('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in values)+'</tr>')
    repaired = len(summary['unique_repaired_execution_ids'])
    diagnostic_html = ''
    if args.diagnostic:
        diagnostic = read(args.diagnostic)
        if (diagnostic.get('status') != 'DIAGNOSTIC_FIGURE_PRESERVES_NOT_EVALUABLE_VALID_ZERO'
                or diagnostic.get('model_calls') != 0 or diagnostic.get('new_simulations') != 0
                or diagnostic.get('valid_executions') != 0):
            raise ValueError('Unexpected diagnostic result scope')
        record = diagnostic['png']
        source = Path(record['path'])
        if digest(source) != record['sha256'] or source.stat().st_size != record['bytes']:
            raise ValueError('Reviewed diagnostic image changed')
        target = args.out/'repair-media/arctic402-diagnostic.png'
        shutil.copyfile(source, target)
        files.append(dict(path=str(target.relative_to(args.out)), sha256=digest(target), bytes=target.stat().st_size))
        evidence.append(dict(diagnostic_sha256=digest(args.diagnostic), image_sha256=record['sha256'],
                             model_calls=0, valid_executions=0))
        diagnostic_html = '''<details><summary>Earlier failed control · ARCTIC402 lid contact and overshoot</summary>
<p>This auxiliary controller test is NOT EVALUABLE and adds zero model trials. The lid outran the planned path after crossing90°, lost contact at22.350s, and reached its upper stop. Contact measurements became unavailable when both object bodies slept at23.1125s; those rows are preserved and excluded from outcome claims.</p>
<a href="repair-media/arctic402-diagnostic.png"><img src="repair-media/arctic402-diagnostic.png" alt="Measured hinge angle, contact force and contact-validity timeline for an unsuccessful auxiliary controller" style="display:block;width:100%;height:auto"></a>
<p class="muted">This earlier failed attempt is retained. The repair targets measured-state feedback and continuous contact. Original criteria remain unchanged. This is a diagnosis plot, not an Astra replay or a PASS.</p></details>'''
    if args.positive_control:
        control = read(args.positive_control)
        if (control.get('schema') != 'v2d.auxiliary_control_figure.v1'
                or control.get('status') != 'HASH_BOUND_AUXILIARY_PASS_FIGURE'
                or control.get('model_calls') != 0 or control.get('new_simulations') != 0
                or control.get('valid_model_executions') != 0
                or control.get('auxiliary_executions') != 1):
            raise ValueError('Unexpected auxiliary control figure scope')
        record = control['png']; source = Path(record['path'])
        if digest(source) != record['sha256'] or source.stat().st_size != record['bytes']:
            raise ValueError('Reviewed auxiliary control image changed')
        target = args.out/'repair-media/arctic402-positive.png'
        shutil.copyfile(source,target)
        files.append(dict(path=str(target.relative_to(args.out)),sha256=digest(target),bytes=target.stat().st_size))
        evidence.append(dict(auxiliary_figure_sha256=digest(args.positive_control),image_sha256=record['sha256'],
            model_calls=0,valid_model_executions=0,auxiliary_executions=1))
        diagnostic_html += '''<details open><summary>Repair progress · ARCTIC402 auxiliary open–hold–close control passes</summary>
<p>The new controller keeps contact through opening, holding and closing. The original object-goal checker passes, with10,536 native observations independently reviewed. This figure shows one authored control and adds zero Astra trials; model execution is evaluated separately.</p>
<a href="repair-media/arctic402-positive.png"><img src="repair-media/arctic402-positive.png" alt="Measured completed auxiliary lid cycle, selected contact force and hinge speed" style="display:block;width:100%;height:auto"></a>
<p class="muted">Source-use semantics and source-persona remain unvalidated. Recorded contact filters do not cover robot/table or self-contact. This figure is measured controller evidence, not a model replay.</p></details>'''
    page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V2D repair validation · PersonaRobotBench</title><style>
*{box-sizing:border-box}body{margin:0;background:#f5f7fa;color:#172533;font:16px/1.6 system-ui,sans-serif}main{max-width:1220px;margin:auto;padding:32px 24px}h1{font-size:34px;line-height:1.15;margin:12px 0}h2{font-size:22px}a{color:#235c96}.eyebrow{font-size:12px;letter-spacing:.1em;color:#53677a}.muted{font-size:14px;color:#526578}.counts,.cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}.counts>div,article{background:white;border:1px solid #dce4ec;border-radius:12px;padding:22px}.counts strong{font-size:32px;display:block}.cards{margin:28px 0}.cards article{padding:20px}.badges{color:#185a46;font-size:14px;font-weight:650}video{display:block;width:100%;background:#e9eef4;border-radius:6px}.table-scroll{overflow:auto;max-height:70vh;border:1px solid #dce4ec}table{border-collapse:collapse;background:white;width:100%;font-size:13px}th,td{text-align:left;padding:9px 12px;border-bottom:1px solid #e2e8ef}th{position:sticky;top:0;background:#e9eef4}details{margin:28px 0}summary{cursor:pointer;font-weight:650}@media(max-width:760px){.cards{grid-template-columns:1fr}main{padding:24px 16px}h1{font-size:28px}}
</style><main><a href="pilot_preview.html">← Existing pilot gallery</a><p class="eyebrow">PERSONAROBOTBENCH / MEASURED REPAIR SNAPSHOT</p><h1>Executable tasks, preserved actions.</h1>'''
    page += f'''<p class="muted">Snapshot {escape(summary['snapshot_utc'])}. Work continues; this is not a final benchmark release.</p>
<div class="counts"><div><strong>{repaired} / {summary['original_blocked_or_error']}</strong>Original problem sources with a measured repaired execution</div><div><strong>{summary['remaining_without_repaired_execution']}</strong>Original problem sources still without a repaired execution</div></div>
<p>A completed model FAIL is an evaluable result. It does not certify that a scene meets every physical or persona requirement. Controls and CPU preparation do not count as model trials. Original results and every generated action are retained separately.</p>
<section class="cards">{''.join(cards)}</section>
{diagnostic_html}
<details><summary>All700 source IDs · execution evidence and latest measured outcomes</summary><p class="muted">These three outcome columns cover this repair continuation only. N/A means unavailable or not applicable; historical runs are not silently reclassified.</p><div class="table-scroll"><table><thead><tr><th>ID</th><th>Dataset</th><th>Task</th><th>Execution evidence</th><th>Task</th><th>Source persona</th><th>Physical</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div></details>
<p class="muted">Robot-only media. No raw participant videos, private profiles, local paths or model credentials are served by this page.</p></main></html>'''
    html = args.out/'v2d_repair_20261113.html'
    html.write_text(page)
    files.append(dict(path=html.name, sha256=digest(html), bytes=html.stat().st_size))
    (args.out.parent/(args.out.name+'_build.json')).write_text(json.dumps(dict(
        schema='v2d.repair_public_preview.v1', files=files, evidence=evidence,
        summary_sha256=digest(args.reports/'summary.json'), source_csv_sha256=digest(args.reports/'sample_status_700.csv'),
        new_model_calls=0, new_physics_trials=0, original_site_modified=False), indent=2)+'\n')
    print(str(html))


if __name__ == '__main__':
    main()
