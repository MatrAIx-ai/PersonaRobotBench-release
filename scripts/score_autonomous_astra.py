"""Independently check executed persona behavior and injected-failure recovery."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from v2d_autonomous_quality import score as score_physical_quality


def score_persona(trace, events, profile, task_group, object_names, *, include_pending=False):
    """Score executed holds; optional pending progress uses the identical measurements.

    Pending progress is feedback, never a task/persona PASS before actual movement.
    Initial settling is deliberately excluded because it is not a policy hold.
    """
    from scipy.spatial.transform import Rotation
    first_motion={}
    pauses={n:0. for n in object_names}
    deliberate_pauses={n:0. for n in object_names}
    measured_order=[]
    for e in events:
        a=e['action'];n=a['object']
        if a['skill'] in ('move','turn','separate','align_head','seat') and n not in first_motion:
            rows=[f for f in trace if e['start_s']<=f['t']<=e['end_s'] and n in f['objects']]
            moved=False
            if len(rows)>1:
                pos=np.asarray([f['objects'][n]['position'] for f in rows])
                q=np.asarray([f['objects'][n]['quaternion_wxyz'] for f in rows])
                rotations=Rotation.from_quat(q[:,[1,2,3,0]])
                moved=np.max(np.linalg.norm(pos-pos[0],axis=1))>.02 or np.max((rotations[0].inv()*rotations).magnitude())>.05
            if moved:
                first_motion[n]=e['start_s'];measured_order.append(n)
    for n in object_names:
        before=first_motion.get(n)
        if before is None and include_pending and trace:
            before=trace[-1]['t']
        if before is None:continue
        holds=[e for e in events if e['action']['skill']=='hold' and e['end_s']<=before+1e-6]
        # A requires a continuous measured interval. Never add separated pauses,
        # ignore angular motion, or mistake a joint-target hold for object rest.
        rows=[f for f in trace if f['t']<=before+1e-6 and n in f['objects']]
        current=0.
        for left,right in zip(rows,rows[1:]):
            dt=right['t']-left['t']
            in_hold=any(e['start_s']-1e-6<=left['t'] and right['t']<=e['end_s']+1e-6 for e in holds)
            lo,ro=left['objects'][n],right['objects'][n]
            held=min(lo['hand_contact_N'],ro['hand_contact_N'])>.1
            if not in_hold or not held or not 0<dt<=.1:
                current=0.;continue
            deliberate_pauses[n]+=dt
            speed=np.linalg.norm(np.asarray(ro['position'])-lo['position'])/dt
            q=np.asarray([lo['quaternion_wxyz'],ro['quaternion_wxyz']])
            rotation=Rotation.from_quat(q[:,[1,2,3,0]])
            angular=(rotation[0].inv()*rotation[1]).magnitude()/dt
            current=current+dt if speed<.05 and angular<.2 else 0.
            pauses[n]=max(pauses[n],current)
    applicable=bool(first_motion) and set(first_motion)==set(object_names)
    pause_pass=all(v>=1.98 for v in pauses.values()) if profile=='A' else all(v<=.5 for v in deliberate_pauses.values())
    order=['board_item_00','board_item_01'] if profile=='A' else ['board_item_01','board_item_00']
    order_pass=measured_order==order if task_group=='clear_board' else True
    return dict(outcome='PASS' if applicable and pause_pass and order_pass else 'FAIL',
                version='explicit_persona_measured_v2',
                evaluated_on='continuous_measured_translation_rotation_and_hand_contact_during_executed_hold',
                pause_before_first_movement_s=pauses, deliberate_hold_before_first_movement_s=deliberate_pauses,
                thresholds={'stationary_translation_max_m_s':.05,'stationary_rotation_max_rad_s':.2,'held_contact_min_N':.1,'A_min_continuous_s':1.98,'B_max_extra_hold_s':.5,'max_sample_gap_s':.1},
                measured_first_movement_order=measured_order,
                all_objects_actually_moved=applicable, pause_preference_pass=pause_pass, object_order_pass=order_pass)


def score_recovery(events, stress):
    injected=[e for e in events if e['result'].get('fault_injection')]
    successes=[]
    for fail in injected:
        later=[e for e in events if e['index']>fail['index'] and e['request_id']!=fail['request_id'] and e['result']['status']=='success']
        same=[e for e in later if e['action']['skill']==fail['action']['skill'] and e['action']['object']==fail['action']['object'] and e['action']['target']==fail['action']['target']]
        successes.append(bool(same))
    return dict(outcome='NOT_APPLICABLE' if stress=='none' else ('PASS' if injected and all(successes) else 'FAIL'),
                injected_failures=len(injected), recovered_actions=sum(successes),
                scope='Action recovery after real partial motor execution; final task and quality results are separate.')


def main():
    p=argparse.ArgumentParser();p.add_argument('--recording',type=Path,required=True);a=p.parse_args()
    report=json.loads((a.recording/'verification.json').read_text());events=report.get('autonomous_events',[])
    trace=json.loads((a.recording/'trace.json').read_text())
    root=Path(__file__).resolve().parents[1];spec=json.loads((root/report['scene']/'scene.json').read_text())
    names=[p['object'] for p in spec['contact_transfer']['plans']] if 'contact_transfer' in spec else ['lid']
    result=dict(schema_version=1, control_scope=report.get('control_scope'), persona=score_persona(trace,events,report['persona']['id'],spec['task_group'],names),
                recovery=score_recovery(events,report['stress']),
                physical_quality=score_physical_quality(spec,trace,events,report),
                autonomous_status=report.get('autonomous_status'), model_calls=len(report.get('astra_decisions',[])),
                events_sha256=hashlib.sha256((a.recording/'autonomous_events.json').read_bytes()).hexdigest(),
                trace_sha256=hashlib.sha256((a.recording/'trace.json').read_bytes()).hexdigest())
    (a.recording/'autonomy_persona_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
