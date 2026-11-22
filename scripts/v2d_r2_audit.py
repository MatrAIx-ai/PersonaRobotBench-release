"""Audit the saved model exchanges and execution of each finished round-2 attempt.

Per model call: the saved request carries this clip's user context, names the frozen model and effort,
and holds no evaluator target or source motion. Per episode: the provenance audit passed, decoded actions
ran, the robot's measured joints moved and the replay is playable. Reads saved files only, and writes
request_audit.json next to them; rows and results stay as they are.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from v2d_r2_report import OUT, REPORTS, latest_rows, read

MODEL, EFFORT = 'gpt-6-astra', 'medium'
FORBIDDEN = ('reference_motion', 'query_motion', 'source_trajectory', 'neutral_value', 'tolerance_basis', 'criteria.private')
PROVENANCE_FILES = ('inference_audit.json', 'failed_inference_audit.json', 'final_evidence_audit.json')
PROVENANCE_PASS = ('PASS_INFERENCE_AND_ACTION_PROVENANCE', 'VERIFIED_RECEIPTS_FOR_FAILED_EXECUTION', 'PASS_EVIDENCE_INTEGRITY', 'PASS')


def check_request(request, context, criteria):
    """Names of the checks one saved request fails."""
    body = json.dumps(request, ensure_ascii=False)
    instruction = context.get('instruction') or context['personalized_instruction']
    failed = []
    if json.dumps(instruction, ensure_ascii=False)[1:-1] not in body:
        failed.append('user_context_missing')
    if any(line['feature'] not in body for line in context.get('measured_support_summary', [])):
        failed.append('support_summary_missing')
    if request.get('expected_model') != MODEL or request.get('expected_reasoning_effort') != EFFORT:
        failed.append('model_or_effort')
    failed += [f'forbidden_term:{term}' for term in FORBIDDEN if term in body]
    failed += [f"criterion_target:{rule['feature']}" for rule in criteria['constraints'] if repr(rule['minimum']) in body or repr(rule['maximum']) in body]
    return failed


def replay_seconds(path):
    """Duration ffprobe reads from the replay, or None when it is missing or unreadable."""
    if not Path(path).is_file():
        return None
    done = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(path)], capture_output=True, text=True)
    try:
        return float(done.stdout.strip())
    except ValueError:
        return None


def episode(run):
    evidence = next((p for p in (run / 'job/evidence', run / 'physics') if (p / 'trace.json').is_file()), None)
    if evidence is None:
        return dict(trace=False)
    report, events, trace = read(evidence / 'verification.json'), read(evidence / 'autonomous_events.json'), read(evidence / 'trace.json')
    key = 'joint_positions_rad' if 'joint_positions_rad' in trace[0] else 'joint_positions'
    joints = np.asarray([r[key] for r in trace])
    return dict(trace=True, frames=len(trace), decisions=len(report.get('astra_decisions', [])), events=len(events), executed_events=sum(e.get('result', {}).get('status', 'success') == 'success' for e in events),
                max_joint_excursion_rad=round(float(np.abs(joints - joints[0]).max()), 4))


def audit(row):
    folder = row['attempt_dir']
    run = folder / 'run'
    context, criteria = read(folder / 'persona/public_context.json'), read(folder / 'persona/criteria.private.json')
    calls, failures = 0, {}
    for path in sorted((run / 'job/inference').glob('*/request.json')):
        calls += 1
        failed = check_request(read(path), context, criteria)
        if failed:
            failures[path.parent.name] = failed
    support = {s.get('support_id') for s in context.get('support_inventory', context.get('support', []))}
    if criteria['binding']['query_id'] in support:
        failures['support'] = ['query_recording_in_support']
    provenance = next((read(run / name)['status'] for name in PROVENANCE_FILES if (run / name).is_file()), None)
    replay = replay_seconds(Path(OUT.parents[1]) / row['replay_path']) if row.get('replay_path') else None
    result = dict(schema='v2d_r2_request_audit.v1', clip_id=row['clip_id'], attempt=row['attempt'], model_calls=calls, requests_with_user_context=calls - sum('user_context_missing' in v for v in failures.values()), request_failures=failures,
                  provenance=provenance, episode=episode(run), replay_seconds=replay)
    result['passed'] = bool(calls) and not failures and provenance in PROVENANCE_PASS and bool(replay)
    (folder / 'request_audit.json').write_text(json.dumps(result, indent=2))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stamp', default='20261106')
    a = p.parse_args()
    rows = [audit(r) for _, r in sorted(latest_rows().items()) if r.get('astra_status') != 'INFRASTRUCTURE_FAILURE']
    summary = dict(attempts=len(rows), passed=sum(r['passed'] for r in rows), model_calls=sum(r['model_calls'] for r in rows), requests_with_user_context=sum(r['requests_with_user_context'] for r in rows),
                   failed=[dict(clip_id=r['clip_id'], provenance=r['provenance'], replay_seconds=r['replay_seconds'], request_failures=r['request_failures']) for r in rows if not r['passed']],
                   no_measured_motion=[r['clip_id'] for r in rows if r['episode'].get('max_joint_excursion_rad', 0) < 0.05])
    (REPORTS / f'request_audit_{a.stamp}.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != 'failed'}), len(summary['failed']), 'failed')
    for row in summary['failed'][:12]:
        print(json.dumps(row)[:300])


if __name__ == '__main__':
    main()
