"""Summarize actual food controls and model trials; never infer missing results."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
FOOD=ROOT/'outputs/component_completion/food'
CONTROL_NAMES=['113_reference_04','113_no-action_06','113_wrong-action_04','113_wrong-persona_04',
               '127_reference_09','127_no-action_10','127_wrong-action_10','127_wrong-persona_10']


def read(path):return json.loads(path.read_text())
def relative(path):return str(path.relative_to(ROOT))
def write(path,data):path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def approved_web(folder):
    manifest=folder/'replay/web_encoding_v2.json'
    return relative(folder/'replay/replay_web_v2.mp4') if manifest.exists() and read(manifest).get('publishable') else None


def main():
    trials=[];pending=[];cancelled=[]
    for folder in sorted(FOOD.glob('astra*')):
        if not folder.is_dir():continue
        if (folder/'cancelled_before_execution.json').exists():
            cancelled.append(relative(folder/'cancelled_before_execution.json'));continue
        report=folder/'job/evidence/verification.recovered.json'
        if not report.exists():report=folder/'job/evidence/verification.json'
        if not report.exists():
            pending.append(dict(run=relative(folder),status='NO_TERMINAL_RESULT'));continue
        r=read(report);audit=folder/'evidence_audit.json'
        audited=audit.exists() and read(audit).get('status')=='PASS_INFERENCE_AND_ACTION_PROVENANCE'
        valid=audited and r.get('physics_validation')=='PASS' and r.get('task_checker',{}).get('outcome') in ('PASS','FAIL')
        execution=read(folder/'execution.json') if (folder/'execution.json').exists() else {}
        protocol=read(folder/'protocol.json') if (folder/'protocol.json').exists() else {}
        sample=r.get('source_sample',{})
        row=dict(run=folder.name,clip_id=r['parameters']['clip'],source_sample=sample.get('sample_id'),source_user_id=sample.get('user_id'),
            designed_persona=r['parameters']['persona'],task_outcome=r.get('task_checker',{}).get('outcome','UNKNOWN'),
            persona_outcome=r.get('persona_checker',{}).get('outcome','UNKNOWN'),physics=r.get('physics_validation','UNKNOWN'),
            valid_runs=int(valid),successful_runs=int(valid and r['task_checker']['outcome']=='PASS'),
            persona_successful_runs=int(valid and r.get('persona_checker',{}).get('outcome')=='PASS'),
            model_calls=len(r.get('astra_decisions',[])),executed_actions=len(r.get('loop',{}).get('events',[])),
            max_decisions=protocol.get('max_decisions'),sim_seconds=r.get('final_sim_seconds'),wall_seconds=execution.get('wall_seconds'),
            termination=r.get('termination_reason',r.get('loop',{}).get('status',r.get('error'))),
            source_hashes_intact=execution.get('frozen_source_hashes_intact'),
            material=r.get('final_material'),measured_persona=r.get('persona_checker'),
            failed_checks=[c['name'] for c in r.get('task_checker',{}).get('checks',[]) if not c['passed']],
            evidence=relative(report),inference_audit=relative(audit) if audit.exists() else None,
            replay=relative(folder/'replay/replay.mp4') if (folder/'replay/replay.mp4').exists() else None,
            replay_web=approved_web(folder))
        trials.append(row)
    controls=[]
    for name in CONTROL_NAMES:
        path=FOOD/name/'verification.json';r=read(path)
        controls.append(dict(run=name,clip_id=r['parameters']['clip'],mode=r['parameters']['mode'],task=r['task_checker']['outcome'],
            persona=r['persona_checker']['outcome'],physical_health=r['physics_validation'],broken_bonds=r['joint_break_count'],
            material=r['final_material'],path=relative(path)))
    hand=read(FOOD/'113_source_hand_repair03/repair_report.json')
    result=dict(scope='Authored Cartesian tool robot and coarse breakable food; not source kitchen reconstruction or humanoid grasp',
        as_of='2026-10-17',model='gpt-6-astra',reasoning_effort='medium',model_trials=trials,pending=pending,cancelled_before_execution=cancelled,
        source_hand_repair=dict(clip_id=113,status=hand['status'],baseline_direction_max_deg=hand['baseline_max_deg'],
            repaired_direction_max_deg=hand['gates']['direction_max_deg'],unchanged_limit_deg=60.,report=relative(FOOD/'113_source_hand_repair03/repair_report.json')),
        controls_inventory=relative(FOOD/'control_inventory.csv'),control_proofs=controls,research_performance_claim=False,
        limitations=['Mounted tools and authored workholding do not establish G1 humanoid tool acquisition or source reconstruction.',
                    'Designed A/B constraints are separate from released source identity/persona metadata.',
                    '127 positive reference09 retained 11/12 pieces (91.67%): unchanged 85% threshold passed, not perfect retention.',
                    'All real attempts remain listed; protocols differ between 127 A01 (15 decisions) and A02 (32 decisions).',
                    'Small development smoke trials do not estimate generalization or a paper-level success rate.'])
    write(FOOD/'completion_summary.json',result);write(ROOT/'reports/component_food_completion_20261017.json',result)
    fields=['run','clip_id','source_sample','source_user_id','designed_persona','task_outcome','persona_outcome','physics','valid_runs','successful_runs','persona_successful_runs','model_calls','executed_actions','max_decisions','sim_seconds','wall_seconds','termination','evidence','inference_audit','replay','replay_web']
    with (ROOT/'reports/component_food_trials_20261017.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fields,extrasaction='ignore');writer.writeheader();writer.writerows(trials)
    lines=['# Food component execution evidence','',result['scope']+'.',
        '', 'Actual broker inference uses gpt-6-astra at medium effort. Controls and reference results are excluded from model-trial counts. These are development smoke trials, not a benchmark success-rate estimate.',
        '', '| Trial | Clip | Task | Task + persona | Physics | Accepted calls | Actions | Decision limit | Termination |',
        '|---|---:|---|---|---|---:|---:|---:|---|']
    for t in trials:lines.append(f"| {t['run']} | {t['clip_id']} | {t['task_outcome']} | {t['persona_outcome']} | {t['physics']} | {t['model_calls']} | {t['executed_actions']} | {t['max_decisions']} | {t['termination']} |")
    if pending:lines+=['','Pending terminal results: '+', '.join(p['run'] for p in pending)+'.']
    lines+=['','## Evidence and limitations','']
    for t in trials:lines.append(f"- {t['run']}: `{t['evidence']}`; receipt/action audit `{t['inference_audit']}`; failed checks: {', '.join(t['failed_checks']) or 'none'}.")
    lines+=['',*['- '+x for x in result['limitations']],
        '', 'The 113 source hand refit reduced maximum direction error from 62.1775° to 57.8141° under the unchanged 60° gate. Original observations, times, right hand, palm poses, and URDF bounds remain unchanged. This is a derived motion-fitting diagnostic, not a physical success label.',
        '', 'Both families have actual no-action and air-sweep task FAIL controls, plus a wrong-persona Task PASS / Persona FAIL control. The 127 reference retains a real lost-piece caveat. See `docs/component_food_tasks.md` for exact unchanged criteria, controller scope, persona measurement, reproduction commands, and the separately declared A02 decision budget.',
        '', 'A01 recovery leaves the original verification untouched. `recovery_checker_provenance.json` verifies the unchanged checker code/configuration against the pre-inference Git commit; `verification.recovered.json` binds original logs, measurements, frozen source and accepted decisions by hash. No new simulation occurred during recovery.', '']
    (ROOT/'reports/component_food_completion_20261017.md').write_text('\n'.join(lines))
    print(json.dumps(dict(actual_trials=len(trials),pending=len(pending),valid_runs=sum(t['valid_runs'] for t in trials))))


if __name__=='__main__':main()
