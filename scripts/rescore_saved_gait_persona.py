#!/usr/bin/env python3
"""Recompute frozen Gait3D persona scores from saved measured bodies, CPU only.

Does not execute actions, import an Isaac application, or call a model. Existing
episodes and scores are immutable. The output is a separate exact-regression
sidecar, not a new trial or a stronger identity-validation claim.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def future_input(profile):
    from components_gait import actor_profile
    public = actor_profile(profile)
    if any(key in public for key in ('human_reference', 'wrong_user_histories',
                                     'within_user_sd', 'radius', 'distance')):
        raise ValueError('Private calibration or query diagnostics reached future actor input')
    return dict(source_dataset='gait3d', user_id=profile['user_id'], profile=public,
                future_input_not_original_request=True, query_motion_used=False,
                scope='Released same-user independent-recording features; not demographics or personality')


def archival_anchor(number, report, files):
    """Check measured bytes against pre-existing episode manifests, not a fresh self-hash."""
    inventory = ROOT/'reports/v2d_offline_persona_20261114/criteria_evidence_final.json'
    row = next(r for r in load(inventory)['rows'] if r['clip_id'] == number)
    if row['report'] != str(report) or row['run_sha256'] != sha(report):
        raise ValueError('Archive inventory belongs to a different paused episode')
    errors = []
    for archive in row['archives']:
        original = Path(archive['manifest'])
        candidates = [original]
        if 'archives' in original.parts:
            relative = Path(*original.parts[original.parts.index('archives')+1:])
            candidates.insert(0, ROOT/'results/v2d/repair_continuation_20261113'/relative)
        for path in candidates:
            try:
                raw = path.read_bytes() if path.is_file() else None
                git_record = None
                if path.is_relative_to(ROOT):
                    stored = subprocess.run(['git', '-C', str(ROOT), 'show', 'HEAD:'+str(path.relative_to(ROOT))],
                                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                    if stored.returncode == 0:
                        if raw is not None and raw != stored.stdout:
                            raise ValueError('Published archive manifest changed')
                        raw = stored.stdout
                        git_record = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
                if raw is None or hashlib.sha256(raw).hexdigest() != archive['manifest_sha256']:
                    raise ValueError('Pre-existing archive manifest hash unavailable or changed')
                manifest = json.loads(raw)
                if int(manifest['clip_id']) != number or Path(manifest['source_run_dir']).resolve() != report.parent.resolve():
                    raise ValueError('Archive source episode differs')
                verified = {}
                for f in [report, *files]:
                    relative = str(f.relative_to(report.parent))
                    entry = next(item for item in manifest['files'] if item['source_relative'] == relative)
                    if sha(f) != entry['source_sha256']:
                        raise ValueError('Saved measurement differs from original archive: '+relative)
                    verified[str(f)] = entry['source_sha256']
                return dict(manifest=str(path), manifest_sha256=archive['manifest_sha256'],
                            git_commit=git_record, saved_source_hashes=verified,
                            original_inventory_sha256=sha(inventory),
                            stored_payloads_redecoded=False,
                            scope='Current measured bytes match pre-existing manifest; no new self-hash substitute')
            except (OSError, ValueError, KeyError, StopIteration) as exc:
                errors.append(str(exc))
    raise ValueError('No compatible original archive: '+'; '.join(errors))


def validate_report(row, run):
    number = int(row['clip_id'])
    if (row['dataset'] != 'gait3d' or not 49 <= number <= 98
            or int(run.get('clip_id', -1)) != number
            or run.get('valid_executions') != 1
            or run.get('execution_status') != 'EXECUTED'
            or type(run.get('task_success')) is not bool):
        raise ValueError('Require the exact valid source S episode, not an authored A/B preference')
    if sha(row['report']) != row['run_sha256']:
        raise ValueError('Saved run differs from the frozen paused selection')


def rescore(row):
    # These modules contain pure measurement/scoring functions. Their simulator
    # startup is inside main(), which this program never calls.
    from components_gait import persona_score, profile as build_profile

    number = int(row['clip_id'])
    report = Path(row['report'])
    run = load(report)
    validate_report(row, run)
    episode = Path(run['evidence']['recording'])
    verification, trace_path = episode / 'verification.json', episode / 'trace.json'
    anchor = archival_anchor(number, report, [verification, trace_path])
    native = load(verification)
    old = native['persona']
    profile = old['profile']
    if (native['clip_id'] != number or old != run['metrics']['source_persona']
            or old.get('is_source_persona') is not True
            or profile.get('query_motion_used') is not False
            or profile != json.loads(json.dumps(build_profile('S', number)))):
        raise ValueError('Frozen source/history/profile binding differs')
    inputs = [report, verification, trace_path,
              ROOT / 'reports/gait3d_source_persona_rule.json',
              ROOT / 'reports/gait3d_b10_source_persona_calibration.json',
              ROOT / 'scripts/components_gait.py', ROOT / 'scripts/gait3d_source_persona.py']
    hashes = {str(p): sha(p) for p in inputs}
    trace = load(trace_path)
    times = [frame['t'] for frame in trace]
    if len(times) < 4 or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError('Measured trace must retain strictly increasing original times')
    scored = persona_score(native['measured_steps'], 'S', profile, run['task_success'], trace)
    if scored != old:
        raise ValueError('Pure rescoring did not exactly reproduce the saved frozen score')
    if hashes != {str(p): sha(p) for p in inputs}:
        raise ValueError('An input changed during offline scoring')
    return dict(clip_id=number, dataset='gait3d', status='SCORED',
                source_run=str(report), source_run_sha256=sha(report),
                task_success=run['task_success'], persona_success=scored['outcome'] == 'PASS',
                criteria_mode='ORIGINAL_FROZEN',
                criteria_path=str(inputs[3]), criteria_sha256=sha(inputs[3]),
                compatibility='EXACT_SAVED_SCORE_REPRODUCED', failure_reason=None,
                original_score_unchanged=True, score=scored, archival_anchor=anchor,
                provenance_paths=hashes, api_calls=0, simulations=0,
                scope='Frozen same-user-history gait consistency proxy; weak identity discrimination; '
                      'fixed-pelvis stepping, not free walking or full physical acceptance.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--coverage', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--ids', type=int, nargs='+')
    args = parser.parse_args()
    rows = list(csv.DictReader(args.snapshot.open()))
    coverage = {int(r['clip_id']): r for r in csv.DictReader(args.coverage.open())}
    chosen = [r for r in rows if r['dataset'] == 'gait3d'
              and coverage[int(r['clip_id'])]['criteria_available'] == 'True'
              and (args.ids is None or int(r['clip_id']) in args.ids)]
    if args.ids is not None and {int(r['clip_id']) for r in chosen} != set(args.ids):
        parser.error('Every requested ID must have an original Gait3D source-persona criterion')
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    for row in chosen:
        try:
            result = rescore(row)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            result = dict(clip_id=int(row['clip_id']), dataset='gait3d', status='BLOCKED',
                          source_run=row['report'], task_success=None, persona_success=None,
                          criteria_mode='ORIGINAL_FROZEN', failure_reason=str(exc),
                          api_calls=0, simulations=0)
        if result['status'] == 'SCORED':
            actor_input = args.out / f"clip{row['clip_id']}_persona_input.json"
            actor_input.write_text(json.dumps(future_input(result['score']['profile']), indent=2)+'\n')
            result['future_persona_input'] = dict(path=str(actor_input.resolve()), sha256=sha(actor_input))
        results.append(result)
        (args.out / f"clip{row['clip_id']}.json").write_text(json.dumps(result, indent=2)+'\n')
    summary = dict(schema='v2d.saved_persona_rescore.v1', family='gait', rows=results,
                   snapshot_sha256=sha(args.snapshot), coverage_sha256=sha(args.coverage),
                   api_calls=0, simulations=0, new_trials=0,
                   scored=sum(r['status'] == 'SCORED' for r in results),
                   passed=sum(r['persona_success'] is True for r in results))
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}))


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT / 'scripts'))
    main()
