"""Inventory B07's four-step delivery evidence without equating FAIL with missing work.

This is a read-only metadata reconciliation, not a new inference, physics run,
receipt verification, video review, or proof that every ID is ready to deliver.
"""
import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path


IDS = list(range(454, 501))+[605, 606, 607]


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def audit(root, ram, output, interface_summary=None):
    base = root/'outputs/v2d_tasks'
    interface_summary = interface_summary or base/'b07_interfaces_portable465_20261108_22/summary.json'
    interfaces = read(interface_summary)
    assert sorted(r['clip_id'] for r in interfaces['interfaces']) == IDS
    support_path = base/'b07_support_features_20261107_02/audit.json'
    supports = read(support_path)
    support_by_id = {r['id']: r for r in supports['rows']}
    roots = [base, root/'.runtime', ram]
    roots += sorted(p for p in (root/'handoff/b07_20261108').glob('private_*') if p.is_dir())
    command = ['rg', '--files', '--hidden', '--no-ignore', '-g', 'episode.json', '-g', 'render.json', *map(str, roots)]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    episodes, renders, parse_errors = {}, {}, []
    for filename in result.stdout.splitlines():
        p = Path(filename)
        try:
            e = read(p)
        except (ValueError, OSError) as error:
            parse_errors.append(dict(path=str(p), error=str(error)))
            continue
        if p.name == 'render.json':
            trace = e.get('source_trace_sha256')
            if trace:
                renders.setdefault(trace, []).append(str(p))
            continue
        if e.get('id') not in IDS or e.get('model_calls', 0) <= 0:
            continue
        key = (e['id'], e.get('trace_sha256'), e.get('completed_model_turns'))
        item = episodes.setdefault(key, dict(id=e['id'], paths=[], status=e.get('status'),
            model_calls=e.get('model_calls'), completed_model_turns=e.get('completed_model_turns'),
            trace_sha256=e.get('trace_sha256'), source_scene_sha256=e.get('source_scene_sha256'),
            task_status=e.get('task_status'), persona_status=e.get('persona_status'), physical_quality=e.get('physical_quality')))
        item['paths'].append(str(p))
    measured = [r for r in episodes.values() if r['status'] == 'MEASURED_POLICY_EPISODE']
    rows = []
    for interface in interfaces['interfaces']:
        n = interface['clip_id']
        path = Path(interface['path'])
        spec = read(path)
        assert spec['owner'] == 'Zongtan Li' and spec['batch'] == 'B07' and spec['source_binding']['clip_id'] == n
        own = [r for r in measured if r['id'] == n]
        source = base/f'b07_source_handoff_20261106_02/clip_{n}'
        criteria_path = source/'criteria.private.json'
        criteria = read(criteria_path) if criteria_path.exists() else {}
        execute = spec.get('commands', {}).get('execute', [])
        scene = Path(execute[execute.index('--scene')+1]) if '--scene' in execute else None
        scene_digest = digest(scene) if scene is not None and scene.is_file() else None
        matches = [r for r in own if scene_digest and r['source_scene_sha256'] == scene_digest]
        preferred_trace = spec.get('evaluated_variant', {}).get('trace_sha256')
        preferred_matches = [r for r in matches if r['trace_sha256'] == preferred_trace] if preferred_trace else []
        linked_renders = sorted({p for r in own for p in renders.get(r['trace_sha256'], [])})
        rows.append(dict(id=n, owner=spec['owner'], batch=spec['batch'], source_binding=spec['source_binding'],
            interface_path=str(path), interface_sha256=digest(path), interface_status=spec['interface_status'],
            commands=spec.get('commands', {}), missing_declared_components=spec.get('missing_components', []),
            declared_scene=str(scene) if scene else None, declared_scene_file_present=bool(scene and scene.is_file()),
            actual_model_episode_metadata=own, model_run_evidence_present=bool(own),
            exact_declared_scene_model_episode_matches=len(matches),
            preferred_trace_sha256=preferred_trace,
            exact_evaluated_trace_metadata_matches=len(preferred_matches),
            model_receipts_reverified_in_this_audit=False, post_repair_rerun_adequacy='NEEDS_RECONCILIATION',
            profile_handoff_path=str(source/'policy_input.json'), profile_handoff_present=(source/'policy_input.json').is_file(),
            persona_criteria_path=str(criteria_path), persona_criteria_status=criteria.get('status', 'MISSING'),
            persona_constraints=len(criteria.get('constraints', [])), persona_gap=criteria.get('reason', spec.get('persona_gap')),
            independent_behavior_descriptors=support_by_id.get(n, {}).get('independent_measured_descriptor_count'),
            source_behavior_audit_covers_id=n in support_by_id,
            reported_task_statuses=sorted({str(r['task_status']) for r in own}),
            reported_persona_statuses=sorted({str(r['persona_status']) for r in own}),
            reported_physical_quality_statuses=sorted({str(r['physical_quality']) for r in own}),
            trace_linked_render_receipts=linked_renders, clear_replay_review='NOT_REVERIFIED_IN_THIS_AUDIT',
            failure_attribution='ENGINEERING_VS_MODEL_REQUIRES_REVIEW',
            existing_pr='https://github.com/HHD000EXE/PersonaRobotBench/pull/55',
            per_id_pr_and_assignment_coverage='NOT_REVERIFIED_IN_THIS_AUDIT',
            delivery_status='NEEDS_EVIDENCE_RECONCILIATION', delivery_complete=None))
    summary = dict(schema='b07_four_step_delivery_inventory.v1', scope=__doc__, scope_ids=IDS,
        inputs=dict(interface_summary_sha256=digest(interface_summary), support_audit_sha256=digest(support_path)),
        metadata_scan_roots=list(map(str, roots)),
        declared_interface_ids=len(rows), model_episode_metadata_ids=sum(r['model_run_evidence_present'] for r in rows),
        distinct_measured_episode_metadata=len(measured), declared_completed_turns=sum(r['completed_model_turns'] or 0 for r in measured),
        other_model_episode_statuses=dict(Counter(r['status'] for r in episodes.values() if r['status'] != 'MEASURED_POLICY_EPISODE')),
        profile_handoff_file_ids=sum(r['profile_handoff_present'] for r in rows),
        source_behavior_descriptor_ids=sum(r['source_behavior_audit_covers_id'] for r in rows),
        nonempty_baseline_persona_criteria_ids=sum(r['persona_constraints'] > 0 for r in rows),
        ids_with_trace_linked_render_receipt=sum(bool(r['trace_linked_render_receipts']) for r in rows),
        ids_with_model_run_matching_declared_scene=sum(r['exact_declared_scene_model_episode_matches'] > 0 for r in rows),
        task_pass_ids=[r['id'] for r in rows if 'PASS' in r['reported_task_statuses']],
        delivery_complete_count=None, delivery_count_status='NOT_YET_DETERMINED_BY_PER_ID_DELIVERY_AUDIT',
        accepted_delivery_outcomes=dict(Task=['PASS', 'FAIL'], Persona=['PASS', 'FAIL', 'UNVERIFIED'],
            PhysicalQuality=['PASS_WITH_EVIDENCE', 'FAIL_WITH_EVIDENCE_AND_FAILURE_ATTRIBUTION']),
        reportable_but_pending_delivery=['Essential physical evidence missing/NOT_EVALUATED',
            'Engineering repair not validated', 'Clear replay or required per-ID deliverables not verified'],
        completion_rule='Task PASS and Persona PASS are not prerequisites for delivery. Engineering defects must be repaired/retested;model failure and unsupported persona must be honestly documented.',
        limitations=['Run metadata is not fresh inference receipt verification.', 'Linked render metadata is not decoded/visually-reviewed replay.',
            'Scene hash mismatch means rerun/binding reconciliation is needed;it is not automatically a model or engineering failure.',
            'Historical71episodes/894turns were not fully reproduced in these roots;do not use those totals as delivery completion.'],
        parse_errors=parse_errors, new_model_calls=0, new_physics_steps=0, git_push=False, assignment_writeback=False,
        auditor_sha256=digest(Path(__file__)))
    output.mkdir(parents=True, exist_ok=False)
    (output/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    (output/'per_id_evidence.private.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2)+'\n')
    fields=['id','owner','batch','interface_status','model_run_evidence_present','exact_declared_scene_model_episode_matches',
        'persona_criteria_status','persona_constraints','independent_behavior_descriptors','reported_task_statuses',
        'reported_persona_statuses','reported_physical_quality_statuses','clear_replay_review','failure_attribution','delivery_status']
    with (output/'per_id_evidence.csv').open('w', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=fields);writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(row[k],ensure_ascii=False) if isinstance(row[k],list) else row[k] for k in fields})
    return summary


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--ram',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--interface-summary',type=Path,help='Explicit versioned registry; historical default is retained for reproduction')
    a=p.parse_args();r=audit(a.root.resolve(),a.ram.resolve(),a.output.resolve(),
        a.interface_summary.resolve() if a.interface_summary else None)
    print(json.dumps({k:v for k,v in r.items() if k not in ['scope_ids','inputs','parse_errors','limitations','accepted_delivery_outcomes']},ensure_ascii=False))
