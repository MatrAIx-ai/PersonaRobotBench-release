"""Write the 50-ID B01 execution ledger without inferring unexecuted successes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from b01_task_catalog import ARTICULATED_IDS, CONTACT_IDS, TASK_ONLY_IDS, task_config

ROOT = Path(__file__).resolve().parents[1]
IDS = [140, 145, 146, 160, 195, 199, *range(501, 545)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pending_reason(sample):
    action = sample['action'].replace(' ', '_')
    if 'tap' in action:
        return 'Needs contact-driven valve and measured outlet_flow adapter; valve angle alone does not satisfy flow criteria'
    if action == 'dry_hand':
        return 'Needs hand/towel interaction and measured surface_water_mass adapter; wiping animation does not establish drying'
    if action == 'take_plate':
        return 'Needs physical plate grasp/lift adapter with grip-contact and relative-pose stability measurements'
    if sample['number'] in (146, 160):
        return 'Needs plate-cleaning scene, residue measurements and a justified sample-specific task config; original per-sample config absent'
    if sample['number'] == 145:
        return 'Needs pitcher/glass liquid-transfer scene and measured liquid-flow/containment adapter'
    if sample['number'] == 195:
        return 'Needs bread-cutting scene and measured cutting/separation adapter'
    if sample['number'] == 199:
        return 'Needs bread/jelly material-transfer adapter; existing spreading control is not validated for this ID'
    return 'Executable adapter not registered'


def summarize(episode=None, root=ROOT):
    root = Path(root)
    samples = {s['number']: s for s in json.loads((root/'motion_player/index.json').read_text())['samples']}
    rows = []
    for number in IDS:
        sample = samples[number]
        rows.append(dict(number=number, dataset=sample['dataset'], sample_id=sample['sample_id'], action=sample['action'],
                         runner=('scripts/components_board_run.py --clip 140' if number == 140 else
                                 f'scripts/components_articulated_run.py --clip {number}' if number in ARTICULATED_IDS else
                                 f'scripts/components_remaining_run.py --clip {number}' if number in CONTACT_IDS else ''),
                         adapter_status='IMPLEMENTED_AUTHORED_ADAPTATION' if number in TASK_ONLY_IDS else 'NEEDS_ADAPTER',
                         task_success='NOT_RUN', task_result='NOT_RUN', persona_success='N/A' if number in TASK_ONLY_IDS else 'NOT_REVIEWED',
                         source_persona='NOT_VALIDATED',
                         source_motion='NATIVE_NONUNIT_ORIENTATION' if number < 500 else 'NO_ACCEPTED_ROBOT_MOTION',
                         sample_acceptance='IN_PROGRESS',
                         failure_reason='No verified Astra episode supplied' if number in TASK_ONLY_IDS else pending_reason(sample),
                         replay='', evidence='', attempts=[], scope=('Authored fixed board and rigid slices' if number == 140 else
                            'Shared authored furniture fixture; not source geometry or motion' if number in ARTICULATED_IDS else
                            'Authored contact/material fixture; not source geometry or motion')))
    episodes = [] if episode is None else ([episode] if isinstance(episode, (str, Path)) else episode)
    for episode in episodes:
        episode = Path(episode).resolve()
        report_path = episode/'job/evidence/verification.json'
        report = json.loads(report_path.read_text())
        number = report.get('clip_id')
        if number not in TASK_ONLY_IDS or report.get('source_sample') != samples[number] or report.get('parameters', {}).get('mode') != 'astra':
            raise ValueError('Expected a registered Astra episode with matching source identity')
        execution = json.loads((episode/'execution.json').read_text())
        audit = json.loads((episode/'inference_audit.json').read_text())
        if (execution.get('driver_exit') != 0 or execution.get('broker_exit') != 0
                or execution.get('frozen_source_hashes_intact') is not True
                or audit.get('status') != 'PASS_INFERENCE_AND_ACTION_PROVENANCE'
                or audit.get('evidence_sha256', {}).get(str(report_path)) != digest(report_path)):
            raise ValueError('Episode lacks successful execution and matching inference audit')
        for path, expected in audit['evidence_sha256'].items():
            path = Path(path)
            if not path.resolve().is_relative_to(episode) or digest(path) != expected:
                raise ValueError('Audited evidence changed or leaves episode: '+str(path))
        prepared = json.loads((episode/'job/prepared.json').read_text())
        for relative, expected in prepared['source_files'].items():
            path = episode/'job'/relative
            if not path.resolve().is_relative_to(episode/'job') or digest(path) != expected:
                raise ValueError('Frozen source changed: '+relative)
        original = root/'success_check/configs/task_configs'/samples[number]['dataset']/(samples[number]['sample_id']+'.json')
        expected_config, criteria_origin = task_config(number, root)
        frozen_config = json.loads((episode/'job/task_config.json').read_text())
        if report.get('criteria_origin', 'ORIGINAL_SAMPLE_CONFIG') != criteria_origin:
            raise ValueError('Episode misrepresents criteria origin')
        if criteria_origin == 'ORIGINAL_SAMPLE_CONFIG':
            if digest(original) != digest(episode/'job/task_config.json'):
                raise ValueError('Frozen criteria differ from original sample criteria')
        elif frozen_config != expected_config or frozen_config.get('criteria_status') != 'PROPOSED_REVIEW_REQUIRED':
            raise ValueError('Proposed criteria differ or lack review-required status')
        if report.get('persona_checker', {}).get('outcome') != 'N/A':
            raise ValueError('Authored task cannot claim a source-persona pass')
        row = next(row for row in rows if row['number'] == number)
        outcome = report.get('task_checker', {}).get('outcome', 'NOT_EVALUABLE')
        proposed = criteria_origin == 'PROPOSED_AUTHORED_CRITERIA'
        ledger_outcome = 'PASS_PROPOSED' if proposed and outcome == 'PASS' else outcome
        row['attempts'].append(dict(evidence=str(episode), task_success=ledger_outcome, criteria_origin=criteria_origin, report_sha256=digest(report_path)))
        row.update(task_success=ledger_outcome, criteria_origin=criteria_origin, scope=report.get('scope', row['scope']),
                   task_result=('PASS* (proposed criteria)' if proposed else 'PASS*') if outcome == 'PASS' else outcome,
                   persona_success=report.get('persona_checker', {}).get('outcome', 'N/A'),
                   physics=report.get('physics_validation'), model_calls=audit['model_calls'], executed_actions=audit['executed_actions'],
                   evidence=str(episode), replay=str(episode/'replay01/replay.mp4') if (episode/'replay01/replay.mp4').is_file() else '',
                   failure_reason=report.get('error') or ('Original sample criteria absent; proposed cleaning criteria require review' if proposed and outcome == 'PASS' else 'No task failure; persona checker absent' if report['task_checker']['outcome'] == 'PASS'
                                                        else json.dumps(report['task_checker'])))
        if number in ARTICULATED_IDS:
            row['physics_scope'] = 'Finite measured state and joint-speed cap only; no source-physics calibration'
    return rows


def review_markdown(rows, out):
    """Portable relative links for a collaborator reviewing the saved ledger."""
    import os
    link = lambda path: Path(os.path.relpath(path, out)).as_posix()
    passed = sum(r['task_success'] == 'PASS' for r in rows)
    lines = ['# B01 task execution review', '',
             f'{passed}/50 IDs have a verified authored-task PASS using original sample thresholds; '
             f'{sum(r["task_success"] == "PASS_PROPOSED" for r in rows)} pass proposed criteria that require review. '
             f'{sum(r["task_success"] == "NOT_RUN" for r in rows)} remain NOT_RUN.', '',
             '`PASS*` is scoped to an authored task adaptation. Source-motion recovery and '
             'source-persona validation are incomplete; every sample remains IN_PROGRESS. '
             'Fixtures are shared within task families, and each ID has its own Astra episode. '
             'These episodes do not measure generalization across the source kitchens.', '',
             '| ID | Source sample | Action | Task | Persona | Replay / evidence |',
             '| --- | --- | --- | --- | --- | --- |']
    for r in rows:
        refs = []
        if r['replay']:refs.append(f'[MP4]({link(r["replay"])})')
        if r['evidence']:refs.append(f'[report]({link(Path(r["evidence"])/"job/evidence/verification.json")})')
        lines.append(f'| {r["number"]} | {r["sample_id"]} | {r["action"]} | {r["task_result"]} | {r["persona_success"]} | {" / ".join(refs)} |')
    lines += ['', '## Unresolved results and criteria review', '']
    grouped = {}
    for r in rows:
        if r['task_success'] != 'PASS':grouped.setdefault(r['failure_reason'], []).append(str(r['number']))
    for reason, numbers in grouped.items():lines.append(f'- **{", ".join(numbers)}:** {reason}.')
    lines += ['', 'The six ActionSense IDs still have invalid native sensor orientations; authored '
              'task success does not repair those recordings. Replays show measured PhysX '
              'states with physics disabled during rendering. They are time-compressed visualizations. '
              'Persona N/A means no validated checker was available, not a persona pass.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=Path, action='append', default=[])
    parser.add_argument('--batch', type=Path, action='append', default=[], help='Completed Astra batch results.json')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    episodes = list(args.episode)
    for batch in args.batch:
        result = json.loads(batch.read_text())
        if result.get('phase') != 'astra':raise ValueError('Control batches cannot count as Astra results')
        for row in result['rows']:
            if row.get('error'):raise ValueError('Batch contains an unresolved execution error: '+row['episode'])
            path = Path(row['episode'])/'job/evidence/verification.json'
            if digest(path) != row['report_sha256']:raise ValueError('Batch report changed')
            episodes.append(row['episode'])
    rows = summarize(episodes)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'results.json').write_text(json.dumps(dict(scope='B01 task execution; source reconstruction remains separate', rows=rows), indent=2)+'\n')
    (args.out/'REVIEW.md').write_text(review_markdown(rows, args.out))
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (args.out/'results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    print(json.dumps(dict(ids=len(rows), task_pass=sum(r['task_success'] == 'PASS' for r in rows),
                          proposed_pass=sum(r['task_success'] == 'PASS_PROPOSED' for r in rows),
                          not_run=sum(r['task_success'] == 'NOT_RUN' for r in rows), out=str(args.out))))


if __name__ == '__main__':main()
