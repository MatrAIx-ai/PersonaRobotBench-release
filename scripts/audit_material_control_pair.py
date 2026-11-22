"""Compare a frozen spreading control with a matched release-only execution.

This audit runs no simulation or policy. It re-scores saved measurements with
each job's frozen checker. Unseeded pairs do not establish statistical effects.
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys


RESCORE = r'''
from pathlib import Path
import json,sys
job=Path(sys.argv[1]);sys.path.insert(0,str(job/'scripts'))
from components_material_registry import source_binding
from interaction_scoring import score
ev=job/'evidence';report=json.loads((ev/'result.json').read_text())
meta=json.loads((ev/'scene.json').read_text());frames=json.loads((ev/'measurements.json').read_text())
initial=[f for f in frames if f['label']=='initial_settle'][-1]
assert initial['metrics']==report['initial_metrics']
_,_,config=source_binding(job,report['parameters']['clip'])
def convert(f):
    v={**f['metrics'],'substance_id':meta['substance_id']}
    return dict(t=f['t'],measurements={k:dict(value=v[k],unit='1',entity_id='scene_relation',valid=True,source='simulator_state') for k in ['coverage_fraction','thickness_cv','substance_id']})
actual,_,_=score(dict(number=report['parameters']['clip'],goals={},checker='food_spreading'),config,convert(initial),[convert(f) for f in frames])
assert actual==report['task'],'Frozen re-score differs from recorded task outcome'
print(json.dumps(dict(checker=actual,contact_sweep_samples=sum(f['label']=='policy:contact_sweep' for f in frames),measured_final_time_s=frames[-1]['t'])))
'''


def load_run(path):
    path=Path(path).resolve();job=path/'job'
    read=lambda p:json.loads(p.read_text())
    report=read(job/'evidence/result.json');scene=read(job/'evidence/scene.json')
    execution=read(path/'execution.json');prepared=read(job/'prepared.json')
    if execution['driver_exit']!=0 or not execution['frozen_source_hashes_intact']:
        raise ValueError('Invalid execution or changed frozen job')
    for name,digest in prepared['source_files'].items():
        if hashlib.sha256((job/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Frozen source hash mismatch: '+name)
    for name,digest in [(scene['original_config_path'],scene['original_config_sha256']),
                        (scene['source_scene'],scene['source_scene_sha256'])]:
        if hashlib.sha256((job/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Shared input changed: '+name)
    return dict(path=str(path),report=report,scene=scene,prepared=prepared)


def compare(reference,release):
    a,b=reference['report'],release['report']
    if a['parameters']['mode']!='reference' or b['parameters']['mode']!='release-only':
        raise ValueError('Expected reference and release-only runs')
    ignore={'mode','out','planner_spool'}
    parameters=lambda r:{k:v for k,v in r['parameters'].items() if k not in ignore}
    if parameters(a)!=parameters(b):raise ValueError('Control parameters differ')
    for key in ['sample','original_config_sha256','source_scene_sha256','tool_size_m',
                'work_clearance_m','spread_stroke_extent_m','particle_count',
                'particle_volume_m3','material_parameters','initial_confinement','criteria']:
        if reference['scene'][key]!=release['scene'][key]:raise ValueError('Control scene differs: '+key)
    for key in ['scripts/components_spread_clean.py','scripts/components_spread_clean_metrics.py',
                'scripts/components_material_registry.py','scripts/interaction_scoring.py']:
        if reference['prepared']['source_files'][key]!=release['prepared']['source_files'][key]:
            raise ValueError('Control implementation differs: '+key)
    if abs(a['physics_seconds']-b['physics_seconds'])>.1:
        raise ValueError('Control durations do not match')
    neg_pass=b['task']['outcome']=='PASS';positive=a['task']['outcome']=='PASS'
    return dict(clip=a['parameters']['clip'],configuration_matched=True,
        reference_task=a['task']['outcome'],release_only_task=b['task']['outcome'],
        reference_persona_constraint=a.get('persona_constraint_satisfied'),
        release_only_persona_constraint=b.get('persona_constraint_satisfied'),
        necessary_task_control_conditions=positive and not neg_pass,
        diagnosis='Goal reached without blade work' if neg_pass else 'Physical positive control still fails' if not positive else 'Task separates these two recorded controls',
        final_metric_difference_reference_minus_release={k:a['final_metrics'][k]-b['final_metrics'][k]
            for k in ['coverage_fraction','thickness_cv','deposited_volume_m3']},
        initial_metrics=dict(reference=a['initial_metrics'],release_only=b['initial_metrics']),
        duration_s=dict(reference=a['physics_seconds'],release_only=b['physics_seconds']),
        limitation='One unseeded pair; not model readiness, source fidelity, source persona, or a statistical effect estimate')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,required=True);p.add_argument('--release',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    reference,release=load_run(a.reference),load_run(a.release)
    record=compare(reference,release)
    record['runs']={}
    for label,row in [('reference',reference),('release_only',release)]:
        run=Path(row['path']);proc=subprocess.run([sys.executable,'-c',RESCORE,str(run/'job')],capture_output=True,text=True,check=True)
        checked=json.loads(proc.stdout.strip().splitlines()[-1])
        if label=='release_only' and checked['contact_sweep_samples']!=0:
            raise ValueError('Release-only control contains blade sweeps')
        if label=='reference' and checked['contact_sweep_samples']==0:
            raise ValueError('Reference control contains no blade sweeps')
        record['runs'][label]=dict(path=str(run),frozen_rescore=checked,
            sha256={name:hashlib.sha256((run/name).read_bytes()).hexdigest() for name in
                ['execution.json','job/evidence/result.json','job/evidence/scene.json','job/evidence/measurements.json']})
    with a.out.open('x') as f:json.dump(record,f,indent=2)
    print(json.dumps({k:record[k] for k in ['clip','reference_task','release_only_task','diagnosis','final_metric_difference_reference_minus_release']}))


if __name__=='__main__':main()
