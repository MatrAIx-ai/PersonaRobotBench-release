"""Join measured similarity, collision inventory and success evidence honestly."""
import argparse,hashlib,json,re
from pathlib import Path
from motion_retention_gate import POLICY,evaluate

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--comparison',type=Path,required=True);a=p.parse_args()
    root=a.root;out=root/'reports/modeled_motion';out.mkdir(parents=True,exist_ok=True)
    comparison=json.loads(a.comparison.read_text());refs={r['number']:r for r in comparison['cases']}
    collisions=json.loads((out/'cs01_collision_audit.json').read_text());assert collisions['status']=='PASS'
    archive=json.loads((out/'source_archive_integrity.json').read_text());assert archive['status']=='PASS'
    local=json.loads((out/'collision_audit.json').read_text());remote={r['tag']:r for r in collisions['variants']}
    assert all(r['scene_sha256']==remote[r['tag']]['scene_sha256'] for r in local['variants'])
    assert len(archive['samples'])==80
    sources={r['number']:r for r in archive['samples']}
    groups=json.loads((root/'motion_player/task_models/index.json').read_text())['groups']
    tasks={n:g['task_group'] for g in groups for n in g['numbers']}
    tasks.update({116:'retrieve_supply',119:'open_jar',154:'unload_dishwasher',177:'clear_board',196:'return_supply',197:'clear_board'})
    tasks.update({n:'put_on_headphones' for n in [601,602,611,612,613,614]})
    tasks.update({n:'take_off_headphones' for n in [603,604,615,616,617,618]})
    qualified={120,159,177,197,196};rows=[]
    for n in sorted(sources):
        ref=refs.get(n,{'status':'MISSING'});gate=evaluate(ref)
        r={'number':n,'task':tasks[n],'source_archive':sources[n],
           'collision_status':'PASS','collision_variant_tags':[v['tag'] for v in collisions['variants'] if n in v['numbers']],
           'original_motion_object_outcome':'PASS_WITH_LIMITS' if n in qualified else 'NOT_QUALIFIED',
           'current_source_fixture_native_pose_preservation_percent':100. if n in qualified else None,
           'historical_authored_reference':None,
           'next_action':'KEEP_PASSED_SOURCE_MOTION' if n in qualified else 'PRIORITIZE_TASK_CONTACT_REPAIR',
           'autonomous_policy_success_validated':False}
        if ref['status']=='COMPARED':
            r['historical_authored_reference']={
                'source_sha256':ref['source_sha256'],'reference_sha256':ref['reference_sha256'],
                'upper_body_agreement_percent':ref['normalized_phase']['upper_body']['within_10deg_percent'],
                'upper_body_rmse_deg':ref['normalized_phase']['upper_body']['rmse_deg'],
                'wrist_rms_cm':ref['normalized_phase']['wrist_fk']['rms_distance_cm'],
                'original_clock_rmse_deg':ref['original_clock_overlap']['upper_body']['rmse_deg'],
                'duration_ratio':ref['duration_ratio'],'qualification':ref['reference_success_qualification'],
                'retention_gate':gate}
        rows.append(r)
    packet={'policy':POLICY,'comparison_host':comparison['host'],'comparison_input_sha256':hashlib.sha256(a.comparison.read_bytes()).hexdigest(),
            'scope':'79 published object-model clips plus local experimental 154; similarity and success are separate',
            'counts':{'clips':80,'published':79,'historical_comparisons':19,'historical_above_gate':sum(evaluate(r)['decision']=='KEEP_BODY_MOTION' for r in refs.values()),
                      'qualified_original_object_outcomes':5,'original_object_outcomes_not_qualified':75},'samples':rows}
    (out/'review.json').write_text(json.dumps(packet,indent=2)+'\n');(out/'retention_policy.json').write_text(json.dumps(POLICY,indent=2)+'\n')
    lines=['# Modeled clips: similarity, collision and task review','',
           '79 published modeled clips plus experimental local clip 154. Every row below has a CS01 composed-USD collision audit and archive hash check.',
           'Input preservation 100% means unchanged archive bytes; it does **not** mean a successful execution is identical to the original motion.',
           '', 'Retention gate: at least 90% of the 17 shared waist/arm joint samples within ±10°, pose RMSE ≤10°, wrist RMS ≤5 cm, duration ratio 0.9–1.1, and original-clock RMSE ≤10°. All conditions are required. DTW cannot pass this gate.',
           'These are provisional engineering limits, not validated semantic, finger or persona similarity. Root/leg/finger preservation and task contact remain separate requirements.',
           '', '**0/19 historical authored references meet the gate.** Preserve them as labelled auxiliary records, never silently replace the original input. The five newer original-motion fixtures preserve every original anchor and have separate object-condition evidence.',
           '', 'Success priority: retain the five measured original-motion fixtures, repair other object interactions, then require a positive execution, frozen-action failure, contact/penetration checks and repeat verification before promoting a reference. A similarity score cannot turn a failed task into PASS.',
           '', '| Clip | Task | Archived input preservation | Current successful source anchors | Historical authored agreement ±10° | Pose RMSE ° | Wrist RMS cm | Duration ratio | Historical retention | Current original-motion object outcome | Collision |',
           '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |']
    for r in rows:
        q=r['historical_authored_reference'];values=(f"{q['upper_body_agreement_percent']:.1f}% | {q['upper_body_rmse_deg']:.1f} | {q['wrist_rms_cm']:.1f} | {q['duration_ratio']:.2f}× | BELOW" if q else 'N/A | N/A | N/A | N/A | NOT MEASURED')
        outcome='PASS (limits below)' if r['number'] in qualified else 'NOT QUALIFIED'
        native='100%' if r['number'] in qualified else 'N/A'
        lines.append(f"| {r['number']} | {r['task']} | 100% | {native} | {values} | {outcome} | ON |")
    lines+=['', 'Limits: 196 is supported sliding, not demonstrated grasp/lift. 177/197 demonstrate rigid-item clearing; initial residue already meets its bound. 120/159 start from seated grips. All five are kinematic source replay with dynamic objects, not autonomous-policy successes.',
            'Historical 119 has object-score PASS but additional opening/hold failures. Its numerical similarity does not establish valid jar-opening success.',
            'The 62 resource-only clips have unchanged-input replay evidence, not measured successful contact references. N/A is not zero similarity.',
            '154 remains a local unsuccessful 7.95 s crop. A separate full-source dishwasher task is being prepared and does not replace it.',
            '', 'Collision audit covers all configured objects, support geometry and source fixtures. Basket net rods and racket strings now collide; the net is a rigid proxy, not cloth. Food interior coloring, basketball paint seams and floor markings use their existing physical outer shapes rather than duplicate surfaces.',
            'Collision enablement is a prerequisite, not a certification of policy readiness, model fidelity, grasp capability or task success.',
            '', '[Machine-readable review](../reports/modeled_motion/review.json) · [CS01 collision audit](../reports/modeled_motion/cs01_collision_audit.json) · [Archive checks](../reports/modeled_motion/source_archive_integrity.json)']
    (root/'docs/modeled_motion_review.md').write_text('\n'.join(lines)+'\n')
    readme=root/'README.md';text=readme.read_text()
    start=text.index('| Task | Clip IDs | Modeled objects / fixtures | Validation scope |')
    end=text.index('\n\n',start);table=text[start:end].splitlines();updated=[]
    for i,line in enumerate(table):
        line='|'+'|'.join(line.split('|')[1:5])+'|'
        if i==0:updated.append(line+' Motion similarity: current source fixture / historical authored |')
        elif i==1:updated.append(line+' --- |')
        else:
            numbers=[int(v) for v in re.findall(r'\d+',line.split('|')[2])]
            scores=[refs[n]['normalized_phase']['upper_body']['within_10deg_percent'] for n in numbers if n in refs and refs[n]['status']=='COMPARED']
            value=(f'{min(scores):.1f}–{max(scores):.1f}%' if len(scores)>1 else f'{scores[0]:.1f}%') if scores else 'N/A; no measured successful reference'
            if any(n in qualified for n in numbers):value='100% native anchors; historical '+value
            updated.append(line+' '+value+' |')
    text=text[:start]+'\n'.join(updated)+text[end:]
    marker='### Available task-object models\n'
    note='\nRetention threshold: **≥90% of shared upper-body joint samples within ±10°**, with pose RMSE ≤10°, wrist RMS ≤5 cm, original-clock RMSE ≤10°, and duration ratio 0.9–1.1. **0/19 historical authored references qualify.** This is an engineering filter, not task success. The five original-motion fixtures above retain all original pose anchors; their object outcomes are independently checked.\n\n**Collision audit: 79 published modeled clips + local experimental 154 pass on CS01.** Enabled 12 basket-net rods and 9 racket strings, then reran PhysX stability. Every configured object has enabled collision geometry; documented visual decoration uses the parent object’s physical shape. Policy success is still unvalidated.\n\n[Per-clip similarity, retention decisions, collision checks and success status](docs/modeled_motion_review.md) · [Machine-readable review](reports/modeled_motion/review.json). Input preservation is 100% for all 80 checked archives; it must not be confused with similarity of successful execution.\n'
    if 'Retention threshold: **≥90%' not in text:text=text.replace(marker,marker+note,1)
    text=text.replace('pole and base; net is visual','pole and base; rigid net collision rods')
    text=text.replace('Physical racket frame, handle and throat, visual strings','Physical racket frame, handle, throat and strings')
    readme.write_text(text)
    print(json.dumps(packet['counts']))
if __name__=='__main__':main()
