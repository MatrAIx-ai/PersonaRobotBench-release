"""Package round-2 results for review: per-clip snapshots, class task packages and the table update.

Layout follows the team's reports/v2d_tasks convention. Snapshots hold what a reviewer needs to read
without the host: interface, profile, public context, frozen criteria, controls, checker outputs, scores,
review and every model request and response. Traces and replays stay in outputs/, bound by hashes here.
"""
import argparse
import csv
import gzip
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import v2d_r2_commands

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/v2d_tasks'
CANDIDATES = ROOT / 'motion_player/task_models/candidates'
WALK_DEV = OUT / '_g1_walk_dev'
REPORTS = ROOT / 'reports/v2d_tasks'
BATCHES = dict(B09=list(range(1, 49)) + [617, 618])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def copy(source, target):
    """Copy content only: frozen sources are read-only, and a repeat must be able to replace its copy."""
    Path(target).unlink(missing_ok=True)
    shutil.copyfile(source, target)


def exchanges(run):
    rows = []
    for folder in sorted((run / 'job/inference').glob('*')):
        response = folder / 'response.json'
        if response.is_file():
            request = read(folder / 'request.json')
            rows.append(dict(request_id=request['request_id'], request_sha256=sha(folder / 'request.json'), prompt_sha256=sha(folder / 'prompt.txt') if (folder / 'prompt.txt').is_file() else None, response_sha256=sha(response), response=read(response)))
    return rows


def requests_archive(run, target):
    """Every saved request, one JSON per line, gzipped without a timestamp so a repeat gives the same bytes."""
    lines = [json.dumps(read(p), ensure_ascii=False, sort_keys=True) for p in sorted((run / 'job/inference').glob('*/request.json'))]
    target.write_bytes(gzip.compress('\n'.join(lines).encode(), 9, mtime=0))


def snapshot(row, stamp):
    folder = row['attempt_dir']
    target = REPORTS / 'interface_snapshots' / stamp / f"clip_{row['clip_id']}"
    target.mkdir(parents=True, exist_ok=True)
    run = folder / 'run'
    for name, source in (('task_interface.json', folder / 'task_interface.json'), ('policy_input.json', folder / f"handoff/clip_{row['clip_id']}/policy_input.json"), ('public_context.json', folder / 'persona/public_context.json'),
                         ('criteria.json', folder / 'persona/criteria.private.json'), ('persona_score.json', folder / 'persona/score.json'), ('persona_controls.json', folder / 'persona/controls.json'), ('visual_review.json', folder / 'visual_review.json'),
                         ('row.json', folder / 'row.json'), ('request_audit.json', folder / 'request_audit.json'), ('task_result.json', run / 'semantic_result/result.json'), ('task_result.json', run / 'job/evidence/walking_results.json'),
                         ('task_result.json', run / 'physics/checker_results.json'), ('hand_body_guard.json', run / 'actual_collider_guard/result.json'), ('inference_audit.json', run / 'inference_audit.json'),
                         ('inference_audit.json', run / 'failed_inference_audit.json'), ('inference_audit.json', run / 'final_evidence_audit.json')):
        if source.is_file():
            copy(source, target / name)
    evidence = next((p for p in (run / 'job/evidence', run / 'physics') if (p / 'trace.json').is_file()), None)
    replay = ROOT / row['replay_path'] if row.get('replay_path') else None
    replay = replay if replay and replay.is_file() else None
    bindings = dict(attempt=row['attempt'], trace_sha256=sha(evidence / 'trace.json') if evidence else None, replay_sha256=sha(replay) if replay else None, replay=str(replay.relative_to(ROOT)) if replay else None)
    (target / 'evidence_bindings.json').write_text(json.dumps(bindings, indent=2))
    if replay:
        (REPORTS / 'replays').mkdir(exist_ok=True)
        copy(replay, REPORTS / f"replays/clip_{row['clip_id']}.mp4")
    (target / 'model_exchanges.json').write_text(json.dumps(exchanges(run), indent=2, ensure_ascii=False))
    requests_archive(run, target / 'model_requests.jsonl.gz')


def results_csv(stamp):
    """The results table with paths a reviewer can open in the PR; only reviewed rows have those files."""
    with (REPORTS / 'results.csv').open(newline='') as f:
        table = list(csv.DictReader(f))
    for row in table:
        n = row['clip_id']
        snapshot_dir = REPORTS / 'interface_snapshots' / stamp / f'clip_{n}'
        if snapshot_dir.is_dir():
            row.update(criteria_path=f'reports/v2d_tasks/interface_snapshots/{stamp}/clip_{n}/criteria.json', evidence_path=f'reports/v2d_tasks/interface_snapshots/{stamp}/clip_{n}/', replay_path=f'reports/v2d_tasks/replays/clip_{n}.mp4')
    with (REPORTS / f'results_{stamp}.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def update_commands(row, classes):
    """Replace an attempt interface's commands with the exact, tested ones; nothing reads them at run time."""
    path = row['attempt_dir'] / 'task_interface.json'
    interface = read(path)
    interface['commands'] = v2d_r2_commands.for_row(row, classes)
    path.write_text(json.dumps(interface, indent=2, ensure_ascii=False))


def control_replays(classes):
    """One scripted control replay per family: what a correct execution looks like with no model."""
    target = REPORTS / 'control_replays'
    target.mkdir(exist_ok=True)
    sources = {key.replace(':', '_'): ROOT / (spec.get('neutral_run') or str(Path(spec['positive_control']).parent)) / 'replay.mp4' for key, spec in classes.items()}
    sources.update(gait3d_walking=WALK_DEV / 'controls/forward_walk/replay/replay.mp4', ntu_headphone_takeoff=ROOT / 'outputs/claims/617_repair_20261019/control_positive03/replay/replay.mp4')
    for name, source in sources.items():
        copy(source, target / f'{name}.mp4')


def walking_package():
    target = CANDIDATES / 'v2d_g1_walking'
    target.mkdir(parents=True, exist_ok=True)
    controls = read(WALK_DEV / 'controls/walking_controls.json')
    copy(WALK_DEV / 'controls/walking_controls.json', target / 'walking_controls.json')
    copy(WALK_DEV / 'contract_check.json', target / 'policy_contract_check.json')
    copy(WALK_DEV / 'assets/manifest.json', target / 'asset_manifest.json')
    names = ', '.join(c['name'] for c in controls['controls'])
    (target / 'README.md').write_text(f"""# v2d_g1_upright_contact_walking_v1

Walking task package for Gait3D clips 1-48. Embodiment: complete free-base Unitree G1 from Isaac Lab (`g1_minimal.usd`, 37 joints, 44 bodies, hands attached). Only foot and torso bodies have colliders.

- Assets: `$PRB_ISAAC_PYTHON scripts/v2d_g1_fetch.py` downloads the public USD closure and NVIDIA's pretrained `Isaac-Velocity-Flat-G1-v0` checkpoint to `outputs/v2d_tasks/_g1_walk_dev/assets`. `asset_manifest.json` records every URL, size and hash.
- Driver: `scripts/v2d_g1_walk_control.py`. The model chooses `walk`, `stand` and `done` skills, and the policy turns the commanded velocities into joint targets.
- Checker: `scripts/v2d_g1_walk_score.py`. Runner: `scripts/v2d_r2_walking_run.py`.
- Controls: `walking_controls.json` records {names}, status `{controls['status']}`, and the driver and checker hashes they bind. Rerun with `$PRB_ISAAC_PYTHON scripts/v2d_g1_walk_controls.py`.
- `policy_contract_check.json` compares the driver with the Isaac Lab reference: joint order, default pose, observation layout and rollout.

Limits: the gait comes from the pretrained policy, so it is crouched and has a fixed stride of about 0.26 s; it does not resemble human gait. This package tests real locomotion, not source-gait fidelity. Gait persona stays NOT_EVALUATED, for the reason in `reports/v2d_tasks/persona_validity_20261106.md`.
""")


def candidate_index(rows, classes):
    """Clip to package map: one package per family, so clips share it instead of copying it."""
    entries = {}
    for key, spec in classes.items():
        entries.update({str(n): dict(package=f"motion_player/task_models/candidates/v2d_signing/{key.replace(':', '_')}", task_package=spec['version']) for n in spec['ids']})
    entries.update({str(n): dict(package='motion_player/task_models/candidates/v2d_g1_walking', task_package='v2d_g1_upright_contact_walking_v1') for n in range(1, 49)})
    entries.update({str(n): dict(package=f'motion_player/interaction/{n}_headphone_takeoff', task_package=f'{n}_headphone_takeoff', existing=True) for n in (617, 618)})
    (CANDIDATES / 'v2d_r2_index.json').write_text(json.dumps(dict(sorted(entries.items(), key=lambda kv: int(kv[0]))), indent=2))


def class_packages():
    classes = read(ROOT / 'configs/v2d_r2_signing_classes.json')
    base = CANDIDATES / 'v2d_signing'
    for key, spec in classes.items():
        target = base / key.replace(':', '_')
        target.mkdir(parents=True, exist_ok=True)
        for name, source in (('contract.json', spec['contract']), ('control_gate.json', spec['gate']), ('class_physical_control_gate.json', spec.get('physical_gate'))):
            if source:
                copy(ROOT / source, target / name)
        (target / 'README.md').write_text(f"""# {key} ({spec['version']})

Signing task package for clips {spec['ids']}. Embodiment: articulated Unitree G1 upper body with two Sharpa hands, fixed base.

- Driver: `{spec['driver']}`
- Checker: `{spec['checker']}`
- Runner: `{spec['runner']}`, launched through `scripts/v2d_r2_signing_queue.py`

`contract.json` is the frozen task definition. `control_gate.json` and `class_physical_control_gate.json` record the correct, idle and wrong-action controls.
""")


def counts(rows):
    return Counter(r['task_success'] for r in rows), Counter(r['source_persona_success'] for r in rows), Counter(r.get('physical_quality', 'NOT_EVALUATED') for r in rows)


def ids(rows, field, value):
    return sorted(r['clip_id'] for r in rows if r.get(field) == value)


def table_update(rows, stamp, plan):
    lines = ['# Ownership table update, round 2', '', f'Owner: Yixuan Wang. Results: `reports/v2d_tasks/results_{stamp}.csv`, per clip `reports/v2d_tasks/clip_N.md`.', '']
    for batch, members in plan.items():
        subset = [r for r in rows if r['clip_id'] in members]
        task, persona, physical = counts(subset)
        missing = sorted(set(members) - {r['clip_id'] for r in subset})
        lines += [f'## {batch}', '', f"Progress: {'READY FOR REVIEW' if not missing else 'IN PROGRESS'}. Completed {len(subset)} of {len(members)}.", '',
                  f"- Task PASS: {ids(subset, 'task_success', 'PASS') or 'none'}", f"- Task FAILED_POLICY: {ids(subset, 'task_success', 'FAILED_POLICY') or 'none'}",
                  f"- Source persona PASS: {ids(subset, 'source_persona_success', 'PASS') or 'none'}", f"- Source persona FAIL: {ids(subset, 'source_persona_success', 'FAIL') or 'none'}",
                  f"- Source persona NOT_EVALUATED: {persona.get('NOT_EVALUATED', 0)} clips, each with its named gap", f"- Physical quality: {dict(physical)}"]
        if missing:
            lines.append(f'- Not finished: {missing}')
        lines.append('')
    (REPORTS / f'ownership_table_update_{stamp}.md').write_text('\n'.join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stamp', default='20261106')
    p.add_argument('--plan', type=Path, default=ROOT / 'outputs/claims/full_plan_20261022/plan.json')
    a = p.parse_args()
    from v2d_r2_report import latest_rows, rebuild
    classes = read(ROOT / 'configs/v2d_r2_signing_classes.json')
    rows = latest_rows()
    for row in rows.values():
        update_commands(row, classes)
    rebuild()
    for row in rows.values():
        if not row.get('review_pending'):
            snapshot(row, a.stamp)
    class_packages()
    walking_package()
    control_replays(classes)
    candidate_index(rows, classes)
    results_csv(a.stamp)
    plan = read(a.plan)['batches']
    table_update(list(rows.values()), a.stamp, plan)
    task, persona, physical = counts(rows.values())
    (REPORTS / f'readiness_summary_{a.stamp}.json').write_text(json.dumps(dict(total=len(rows), task=task, source_persona=persona, physical=physical, pending_review=sum(bool(r.get('review_pending')) for r in rows.values())), indent=2, default=dict))
    print(dict(task), dict(persona), dict(physical))


if __name__ == '__main__':
    main()
