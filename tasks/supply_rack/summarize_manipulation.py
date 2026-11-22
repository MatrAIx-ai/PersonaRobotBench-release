"""Verify FK against measured Isaac link poses and summarize grasp evidence."""
import hashlib,json
from pathlib import Path
import numpy as np
from reachability import Model,quat
ROOT=Path(__file__).resolve().parent

def summarize(report_path):
    report=json.loads(report_path.read_text());diag=report['manipulation_diagnostics'];trace=diag['trace']
    model=Model(json.loads((ROOT/'config/robot_kinematics.json').read_text()))
    names=report['initial_observation']['robot']['joint_names'];paths=diag['hand_paths'];errors=[]
    for row in trace:
        values=dict(zip(names,row['joint_positions_rad']))
        for i,path in enumerate(paths):
            if 'palm_link' in path:
                estimate=model.fk(path.rsplit('/',1)[-1],values)[:3,3]
                errors.append(float(np.linalg.norm(estimate-row['hand_positions'][i])))
    assert max(errors)<.01,('Kinematics disagrees with simulator',max(errors))
    events=diag['policy_diagnostics']['events'];assert len(events)==5
    assert diag['policy_diagnostics']['phase']=='finished'
    assert report['provenance']['started_from_initial'] and report['provenance']['kind']=='policy_execution'
    assert report['scene_sha256']==hashlib.sha256((ROOT/'scenes/supply_rack_g1.usda').read_bytes()).hexdigest()
    result={'source':report_path.name,'physics_steps':report['physics_steps'],'simulated_seconds':report['physics_steps']*report['physics_dt'],
        'max_fk_vs_isaac_palm_position_error_m':max(errors),'scores':{p:r['status'] for p,r in report['scores'].items()},
        'trial_type':'joint-actuated feedback grasp probe, not a trained full-task policy','objects':{},
        'transport_executed':False,'note':'No lift means transport precondition failed. Peak force alone is not a stable grasp. IK residual is not a global impossibility proof.'}
    for e in events:
        n=e['object'];palm=next(i for i,path in enumerate(paths) if path.endswith('/'+e['selected_hand']+'_hand_palm_link'))
        relevant=[r for r in trace if r['object']==n and r['phase'] in ('reach','close')]
        distances=[float(np.linalg.norm(np.array(r['hand_positions'][palm])+quat(r['hand_orientations_wxyz'][palm])@np.array([.11,0,0])-r['object_positions'][n])) for r in relevant]
        result['objects'][n]={**e,'closest_measured_grasp_proxy_to_box_center_m':min(distances),
            'peak_hand_contact_force_N':diag['max_hand_contact_force_N'][n],
            'max_upward_displacement_m':diag['max_upward_displacement_m'][n],'max_total_displacement_m':diag['max_displacement_m'][n]}
    return result

if __name__=='__main__':
    reports=sorted((ROOT/'validation').glob('grasp_probe_[AB].json'))
    summary={p.stem:summarize(p) for p in reports}
    if not summary:raise RuntimeError('No completed reports')
    (ROOT/'validation/manipulation_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
