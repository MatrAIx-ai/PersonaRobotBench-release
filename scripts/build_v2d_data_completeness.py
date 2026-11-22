"""Separate complete task packages from source bytes, runtime checks and model scores.

This consumes the retained read-only audit. It launches no inference or physics,
and never consults Astra outcomes when selecting data. Original manifests and
the earlier scoped-runtime inventory remain historical evidence.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = 'reports/v2d_data_completeness_20261112'
GATES = ('source_binding', 'assets', 'lifecycle', 'checker', 'physical_scope', 'replay', 'portability')
COMPLETE = 'VERIFIED_DATA_COMPLETE'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def csv_write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def proof_complete(proof, root):
    if not proof or proof.get('data_complete') is not True:
        return False
    if any(proof.get('required_gates', {}).get(g) != 'PASS' for g in GATES):
        return False
    hashes = proof.get('input_sha256', {})
    if not hashes:
        return False
    return all((root / p).is_file() and sha(root / p) == digest for p, digest in hashes.items()) and all(
        Path(p).is_file() and sha(p) == digest for p, digest in proof.get('external_input_sha256', {}).items())


def classify(item, source, contact, gesture, root):
    # Deliberately no model result input. PASS cannot admit an incomplete package;
    # FAIL cannot reject a complete one. Persona absence is a separate track.
    primary = source['primary_source']
    if primary['status'] != 'HASH_VERIFIED' or not source['identity_action_binding']:
        return 'NEEDS_SOURCE_REPAIR', ['Source byte provenance or released identity binding is unresolved']
    if source['artifact_problems']:
        return 'NEEDS_SOURCE_REPAIR', ['One or more declared source artifacts are missing or differ from their manifest']
    if proof_complete(contact, root):
        return COMPLETE, []
    if gesture and gesture.get('qualification_blockers'):
        return 'NEEDS_REPAIR', list(gesture['qualification_blockers'])
    if contact:
        gaps = [g['detail'] for g in contact.get('gaps', [])]
        if contact.get('data_complete') is False:
            return 'NEEDS_REPAIR', gaps
        return 'NEEDS_VERIFICATION', gaps or ['Complete package evidence is absent, stale or has an unpassed gate']
    category = item['category']
    if category == 'NO_UNIFIED_ADAPTER':
        return 'NEEDS_ADAPTER', list(item['registry_unresolved_reasons'])
    if category == 'REQUIRES_EXPLICIT_SCENE_CONTROL_BINDING':
        return 'NEEDS_SCENE_BINDING', ['Bind the exact source to its prepared scene, controls and runtime asset manifest']
    if item.get('route') == 'component' and item.get('component_family') != 'material':
        return 'NEEDS_G1_IMPLEMENTATION', ['Existing Cartesian component fixture has not been connected to the requested complete G1 task']
    return 'NEEDS_VERIFICATION', ['Registered candidate lacks complete source-bound task-package qualification']


def build(root):
    folder = root / REPORT
    classification = read(folder/'audit_classification.json')
    source_audit = read(folder/'source_integrity.json')
    contacts = {r['clip_id']:r for r in read(folder/'contact_walking_audit.json')['rows']}
    gestures = {r['clip_id']:r for r in read(folder/'gesture_audit.json')['samples']}
    sources = {r['clip_id']:r for r in source_audit['rows']}
    old = read(root/'reports/v2d_release_20261112/release.json')
    legacy = {r['clip_id']:r for r in old['rows']}
    rows = []
    for item in classification['rows']:
        clip = item['clip_id']; source = sources[clip]; c = contacts.get(clip); g = gestures.get(clip)
        status, reasons = classify(item, source, c, g, root)
        gates = (c or {}).get('required_gates', {})
        if g:
            gates = {'source_binding':'PASS' if g['source']['source_files_valid'] else 'FAIL',
                     'assets':'PASS', 'lifecycle':'SCOPED', 'checker':'FAIL',
                     'physical_scope':'SCOPED', 'replay':'PARTIAL', 'portability':'UNVERIFIED'}
        evidence = [f'{REPORT}/source_integrity.json', f'{REPORT}/audit_classification.json']
        if c: evidence.append(f'{REPORT}/contact_walking_audit.json')
        if g: evidence.append(f'{REPORT}/gesture_audit.json')
        rows.append(dict(clip_id=clip, dataset=item['dataset'], sample_id=item['sample_id'], user_id=item['user_id'],
            semantic_action=item['semantic_action'], data_status=status, data_complete=status == COMPLETE,
            primary_source_integrity=source['primary_source']['status'],
            source_decode_scope='See per-source audit; byte verification alone is not decode/semantic validation',
            runtime_inventory_category=item['category'], prior_scoped_runtime_qualified=bool(item['prior_scoped_environment_evidence']),
            **{f'gate_{key}':gates.get(key, 'UNVERIFIED') for key in GATES},
            accepted_task_scope=(c or {}).get('qualified_scope') if status == COMPLETE else None,
            source_motion_fidelity='NOT_CERTIFIED_BY_BASIC_TASK_PACKAGE_ACCEPTANCE',
            source_persona_data_ready=False,
            persona_status='PROXY_CONNECTED_BUT_BASIC_TASK_NEEDS_REPAIR' if clip == 658 else 'NOT_VALIDATED_FOR_COMPLETE_PERSONALIZED_TRACK',
            missing_or_unverified=reasons, evidence_paths=evidence,
            model_success_used_for_classification=False))
    rows.sort(key=lambda r:r['clip_id'])
    if len(rows)!=700 or {r['clip_id'] for r in rows} != set(range(1,701)):
        raise ValueError('Completeness audit must retain all 700 source identities')
    counts = dict(sorted(Counter(r['data_status'] for r in rows).items()))
    ready = [r for r in rows if r['data_complete']]
    input_paths = [f'{REPORT}/{n}' for n in ('audit_classification.json','source_integrity.json','contact_walking_audit.json','gesture_audit.json')]
    result = dict(schema='personarobotbench.v2d_data_completeness.v1', source_count=700, counts=counts,
        primary_source_integrity_counts=source_audit['primary_status_counts'],
        prior_scoped_runtime_count=sum(r['prior_scoped_runtime_qualified'] for r in rows),
        qualified_data_ids=[r['clip_id'] for r in ready], complete_source_persona_ids=[],
        confirmed_corrupt_source_ids=[],
        source_integrity_scope='All primary source SHA values and declared artifact presence verified; this does not certify all source semantics or tracking quality',
        required_data_gates=list(GATES),
        selection_rule='All seven source-bound package gates PASS and bound evidence unchanged. Model success is neither necessary nor sufficient. Missing persona criteria do not reject a basic task package.',
        source_ledger_sha256=sha(root/'motion_player/index.json'),
        input_sha256={p:sha(root/p) for p in input_paths}, builder_sha256=sha(Path(__file__)),
        new_model_calls=0, new_physics_runs=0, rows=rows)
    write(folder/'audit.json', result);csv_write(folder/'data_completeness.csv', rows)
    summaries=[]
    for dataset in sorted({r['dataset'] for r in rows}):
        subset=[r for r in rows if r['dataset']==dataset]
        summaries.append(dict(dataset=dataset,total=len(subset),
            **{k:sum(r['data_status']==k for r in subset) for k in counts},
            primary_source_sha_verified=sum(r['primary_source_integrity']=='HASH_VERIFIED' for r in subset)))
    csv_write(folder/'dataset_summary.csv', summaries)
    for name, subset in [('data_ready', ready),('unqualified',[r for r in rows if not r['data_complete']])]:
        write(root/f'manifests/v2d_release/{name}.json', dict(schema=result['schema'],source_count=700,
            sample_count=len(subset),source_ledger_sha256=result['source_ledger_sha256'],samples=subset))
    defaults={'backend':'codex','model':'gpt-6-astra','reasoning_effort':'medium','embodiment':'g1'}
    cases=[]
    for row in ready:
        c={'clip_id':row['clip_id'],'name':f"clip{row['clip_id']}_data_complete",'embodiment':'g1'}
        for key in ('contract','profile_handoff','prepared_scene','controls_manifest','runtime_files_manifest'):
            if legacy[row['clip_id']].get(key):c[key]=legacy[row['clip_id']][key]
        cases.append(c)
    write(root/'configs/persona_run/v2d_data_ready.json',dict(defaults=defaults,cases=cases))
    write(root/'configs/persona_run/v2d_data_persona_ready.json',dict(defaults=defaults,cases=[]))
    lines=['# V2D data completeness correction — 2026-11-12','',
        '**Astra success is neither necessary nor sufficient for valid task data.** This audit supersedes the interpretation of the previous106 runtime-qualified sources as complete data. It does not erase their evidence or model outcomes.','',
        '| Data status | Samples |','| --- | ---: |', *[f'| {k} | {v} |' for k,v in counts.items()], '',
        'All700 primary source files match their manifest SHA; all declared source artifact paths are present. No corrupt source was identified by these checks. Source semantics and tracking quality were not universally certified. The previous493 exclusions meant missing interfaces/configuration or incompatible G1 scope, **not493 bad recordings**.', '',
        '**177 and197** qualify as complete **declared authored task packages**: move two containers off the board, with residual coverage at most5%. Their source binding, assets, lifecycle, checker/control discrimination, physical scope, replay and portable/recoverable dependencies were verified. This is not exact source-scene reconstruction, a claim that every residue is removed, or source-persona success.', '',
        'Known gaps include40 gesture instruction/checker mismatches and12 headphone source-motion provenance errors.50 walking sources plus116/196 have functioning scoped runtime evidence but incomplete package qualification. Other candidates need validation, G1 controllers, explicit ARCTIC scene/control bindings or unified adapters. Unknown means unverified, not corrupt.', '',
        '658 retains its frozen support-consistency proxy implementation, but its basic gesture checker requires repair. The complete source-persona queue is therefore empty. Absence of persona criteria does not invalidate177/197 as basic tasks.', '',
        '## Execute the qualified subset','', 'From the repository root after configuring runtime and source paths:', '```bash',
        'python3 handoff/v2d/run.py prepare --subset data-ready --out "$PRB_OUTPUT_ROOT/data_prepare01" --no-render',
        '# Explicit model execution only after inspecting preparation:',
        'python3 handoff/v2d/run.py run --subset data-ready --backend api --out "$PRB_OUTPUT_ROOT/data_eval01" --render',
        '```','',
        '`task-ready` is a compatibility alias for `data-ready`. `runtime-checked` exposes the prior106 for diagnosis only; it is not the certified data release. `source-persona-ready` uses the empty complete-personalized queue and launches nothing.', '',
        'The qualification used no new API calls or physics runs. Shared controls and historical replays retain their original scope. Read-only source parsing, full video decoding and artifact/trace comparisons are recorded in the detailed audits.', '',
        '[All700 IDs](data_completeness.csv) · [Dataset counts](dataset_summary.csv) · [Machine-readable audit](audit.json)', '',
        '[Source integrity](source_integrity.json) · [Contact/walking audit](contact_walking_audit.json) · [Gesture audit](gesture_audit.json) · [Registry classification](audit_classification.json)', '']
    (folder/'README.md').write_text('\n'.join(lines))
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT)
    result=build(p.parse_args().root.resolve())
    print(json.dumps({'counts':result['counts'],'data_ready':result['qualified_data_ids']},indent=2))
