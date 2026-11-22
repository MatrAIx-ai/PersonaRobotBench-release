"""Saved-trace-only accounting of one source406 drive observation episode."""
import argparse
from collections import deque
import gzip
import hashlib
import json
from pathlib import Path
import statistics


def artifact(p):
    p=Path(p).resolve();b=p.read_bytes()
    return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())


def stream(path):
    with gzip.open(path,'rt') as f:
        for line in f:yield json.loads(line)


def summary(values):
    values=list(values)
    return dict(min=min(values),median=statistics.median(values),max=max(values))


def analyze(probe,original,out):
    paths=[probe/'plan.json',probe/'receipt.json',probe/'instrumentation.json',probe/'guard/guard.json',
        probe/'episode/verification.json',probe/'episode/trace.jsonl.gz',original/'verification.json',original/'trace.jsonl.gz',Path(__file__)]
    refs=[artifact(p) for p in paths]
    v=json.loads((probe/'episode/verification.json').read_text());old=json.loads((original/'verification.json').read_text())
    assert v['number']==old['number']==406 and v['physical_execution_completed'] and old['physical_execution_completed']
    assert v['trace_sha256']==artifact(probe/'episode/trace.jsonl.gz')['sha256']
    assert old['trace_sha256']==artifact(original/'trace.jsonl.gz')['sha256']
    assert v['trace_frames']==old['trace_frames'] and v['final_tail_rows']==old['final_tail_rows']
    count=0;tail=deque(maxlen=v['final_tail_rows']);all_joint_velocity=0.;all_external=0.
    for a,b in zip(stream(probe/'episode/trace.jsonl.gz'),stream(original/'trace.jsonl.gz'),strict=True):
        assert a['joint_names']==b['joint_names'] and a['joint_targets_rad']==b['joint_targets_rad']
        assert a['observed_physics_step_callbacks']==b['observed_physics_step_callbacks'] and a['phase']==b['phase']
        assert a['contact_measurements_valid']
        d=a['diagnostic_drive_readback'];assert d['source']=='live PhysX articulation tensor view; no setter called'
        for key,value in d.items():
            if key!='source':assert len(value)==len(a['joint_names'])
        all_joint_velocity=max(all_joint_velocity,max(map(abs,d['velocity_target_rad_s'])))
        all_external=max(all_external,max(map(abs,d['external_actuation_force'])))
        tail.append(a);count+=1
    assert count==v['trace_frames']
    joints={}
    for i,name in enumerate(tail[-1]['joint_names']):
        if not name.startswith(('right_thumb_','right_middle_','right_wrist_')):continue
        fields={}
        for key in ('stiffness','damping','max_effort','velocity_rad_s','velocity_target_rad_s','external_actuation_force','projected_joint_force'):
            fields[key]=summary(r['diagnostic_drive_readback'][key][i] for r in tail)
        fields['target_minus_measured_rad']=summary(r['joint_targets_rad'][i]-r['joint_positions'][i] for r in tail)
        fields['algebraic_pd_estimate_Nm']=summary(r['diagnostic_drive_readback']['stiffness'][i]*(r['joint_targets_rad'][i]-r['joint_positions'][i])+r['diagnostic_drive_readback']['damping'][i]*(r['diagnostic_drive_readback']['velocity_target_rad_s'][i]-r['diagnostic_drive_readback']['velocity_rad_s'][i]) for r in tail)
        joints[name]=fields
    result=dict(schema='arctic406.drive_probe_analysis/1',source=406,rows=count,tail_rows=len(tail),
        commands_and_physics_callback_indices_exactly_original07=True,criteria_changed=False,new_model_calls=0,
        diagnostic_simulations=1,qualification=False,joints=joints,
        whole_episode_velocity_target_abs_max=all_joint_velocity,whole_episode_external_effort_abs_max=all_external,
        measured_task=v['strict_task_outcome'],measured_physical=v['physical_quality']['status'],
        contact_tail={k:summary(r[k]['normal_force_N'] for r in tail) for k in ('selected_contact_patch','thumb_contact_patch')},
        original07_task=old['strict_task_outcome'],original07_physical=old['physical_quality']['status'],
        distinction='Projected joint forces include transmitted constraint loads; external actuation is not implicit PD. Algebraic PD from measured end-of-step state is a diagnostic, not a measured solver impulse.',
        inputs=refs)
    for ref in refs:assert artifact(ref['path'])==ref
    out.mkdir(parents=True,exist_ok=False);(out/'analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'rows':count,'thumb':result['contact_tail']['thumb_contact_patch'],'thumb_gains':joints['right_thumb_MCP_FE']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('probe','original','out'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();analyze(a.probe.resolve(),a.original.resolve(),a.out.resolve())
