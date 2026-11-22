"""Recover a decision-capped food trial from immutable recorded measurements.

No simulation, robot motion, or model invocation occurs here. The original
verification remains untouched; the frozen trial driver evaluates the saved
terminal state with the original task configuration.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from components_food import GROUPS, clip_group


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recover(run):
    job=run/'job';evidence=job/'evidence'
    original=evidence/'verification.json';report=json.loads(original.read_text())
    if report.get('error')!="RuntimeError('Astra decision budget exhausted; no scripted fallback')":
        raise ValueError('Recovery is limited to the known decision-cap finalization error')
    driver=job/'scripts/components_food.py'
    if digest(driver)!=report['source_code_sha256'] or digest(driver)!=digest(evidence/'driver_snapshot.py'):
        raise ValueError('Frozen driver identity mismatch')
    sys.path.insert(0,str(job/'scripts'));sys.path.insert(0,str(job))
    module_spec=importlib.util.spec_from_file_location('frozen_food_recovery',driver)
    module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
    env=module.FoodEnvironment.__new__(module.FoodEnvironment)
    env.args=SimpleNamespace(**report['parameters'])
    env.spec=json.loads((evidence/'scene.json').read_text())
    env.trace=json.loads((evidence/'trace.json').read_text())
    env.frames=json.loads((evidence/'measurements.json').read_text())
    env.break_events=json.loads((evidence/'joint_break_events.json').read_text())
    env.events=json.loads((evidence/'execution_events.json').read_text())
    initial=[f for f in env.frames if abs(f['t']-.8)<1e-8]
    if len(initial)!=1 or report['initial_broken_joints']:
        raise ValueError('Cannot recover exact post-settle initial state')
    env.initial=initial[0];env.center=np.array([.7,.07,GROUPS[clip_group(env.args.clip)]['center_z']])
    env.broken=set(env.trace[-1]['broken_joint_paths'])
    requests=sorted((job/'spool').glob('*/requests/*.json'))
    observations=[json.loads(p.read_text())['observation'] for p in requests]
    if not observations[-1].get('first_tool_contact_time_s'):
        raise ValueError('Cannot establish that precontact hold measurement is final')
    env.persona_hold_s=observations[-1]['qualifying_persona_hold_s']
    decisions=[json.loads(line.split('ASTRA_AUTONOMOUS_PLAN ',1)[1]) for line in (run/'physics.log').read_text().splitlines() if line.startswith('ASTRA_AUTONOMOUS_PLAN ')]
    if len(decisions)!=len(requests):raise ValueError('Accepted-decision inventory mismatch')
    values=[np.r_[o['position'],o['quaternion_wxyz'],o['velocity']] for row in env.trace for o in row['objects'].values()]
    if not np.isfinite(values).all():raise ValueError('Nonfinite recorded trajectory')
    max_speed=max(float(np.linalg.norm(o['velocity'][:3])) for row in env.trace for o in row['objects'].values())
    max_distance=max(float(np.linalg.norm(np.asarray(o['position'])-env.center)) for row in env.trace for o in row['objects'].values())
    runaway=max_speed>20. or max_distance>5.
    config=job/'success_check/configs/task_configs/actionsense'/(env.spec['source_sample']['sample_id']+'.json')
    paths=[original,run/'physics.log',driver,config,*[evidence/n for n in ['trace.json','measurements.json','joint_break_events.json','execution_events.json','scene.json','driver_snapshot.py']],*requests]
    report.update(status='EXECUTED',termination_reason='decision_limit',
        loop=dict(status='decision_limit',events=env.events),astra_decisions=decisions,
        physics_validation='FAIL_RUNAWAY_DYNAMICS' if runaway else 'PASS',
        physics_health=dict(max_food_linear_speed_m_s=max_speed,max_food_distance_from_initial_center_m=max_distance,runaway_dynamics=runaway),
        task_checker=env.check(),persona_checker=env.persona_check(),final_material=env.trace[-1]['material'],
        joint_break_count=len(env.broken),source_sample=env.spec['source_sample'],robot_embodiment=env.spec['robot_embodiment'],fixture=env.spec['fixture'],
        final_sim_seconds=env.trace[-1]['t'],
        sampled_max_tool_contact_N=max(row['contact_max_N'] for row in env.trace),
        recovery=dict(method='posthoc_recovery_from_saved_measurements_no_new_simulation',
            original_verification_preserved=True,original_verification_sha256=digest(original),
            final_hold_evidence='Last accepted request after irreversible first contact; hold accumulator freezes at that contact.',
            contact_scope='60 Hz sampled lower bound; the unsaved 480 Hz peak is not reconstructed.',
            evidence_sha256={str(p):digest(p) for p in paths}))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    report=recover(a.run.resolve())
    with a.out.open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({key:report[key] for key in ['termination_reason','physics_validation','task_checker','persona_checker','final_sim_seconds']}))


if __name__=='__main__':main()
