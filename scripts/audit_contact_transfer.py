"""Independent measured-trace audit. Upstream score is retained separately."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--baseline-tag');a=p.parse_args();out=ROOT/'outputs/contact_transfer'/a.tag
r=json.loads((out/'verification.json').read_text());s=json.loads((ROOT/r['scene']/'scene.json').read_text());trace=json.loads((out/'trace.json').read_text());items={}
for name in s['goals']:
    cfg=s['objects'][name];plan=next(v for v in s['contact_transfer']['plans'] if v['object']==name)
    flight=[f['objects'][name] for f in trace if f['phase']==name+':transfer'];final=[f for f in trace if f['t']>=trace[-1]['t']-.5]
    rise=min([v['position'][2]-cfg['initial_position'][2] for v in flight],default=-1)
    fraction=sum(v['hand_contact_N']>.1 for v in flight)/max(1,len(flight))
    rest=max([np.linalg.norm(np.array(y['objects'][name]['position'])-x['objects'][name]['position'])/(y['t']-x['t']) for x,y in zip(final,final[1:])],default=1)
    distance=float(np.linalg.norm(np.array(trace[-1]['objects'][name]['position'])[:2]-np.array(plan['destination'])[:2]))
    hand=max([f['objects'][name]['hand_contact_N'] for f in final],default=1)
    items[name]={'transport_min_rise_m':rise,'transport_hand_contact_fraction':fraction,'final_pose_speed_max_m_s':float(rest),'final_target_center_error_xy_m':distance,'final_hand_contact_max_N':hand,'contact_transport_pass':rise>.08 and fraction>.95 and rest<.05 and hand<.05 and distance<.04}
result={'scope':'authored scene / scripted contact control, not source-motion or learned-policy success','upstream_outcome':r['task_outcome'],'physics_validation':r['physics_validation'],'initial_state_ready':r.get('initial_state_ready',False),'max_robot_furniture_contact_N':r.get('max_robot_furniture_contact_N'),'objects':items,'scene_hash_matches':r['scene_sha256']==hashlib.sha256((ROOT/r['scene']/'initial.usda').read_bytes()).hexdigest(),'trace_sha256':hashlib.sha256((out/'trace.json').read_bytes()).hexdigest(),'pose_updates_during_execution':r['object_pose_updates'],'external_object_forces':r['external_object_forces'],'hand_object_constraints':r['hand_object_constraints']}
result['verified_contact_transfer_pass']=all([result['scene_hash_matches'],r['physics_validation']=='PASS',r['task_outcome']=='PASS',r.get('initial_state_ready',False),r.get('max_robot_furniture_contact_N',1)<.1,all(v['contact_transport_pass'] for v in items.values())])
if a.baseline_tag:
    baseline=json.loads((out.parent/a.baseline_tag/'verification.json').read_text())
    result['no_action_control']={'tag':a.baseline_tag,'outcome':baseline['task_outcome'],'physics_validation':baseline['physics_validation'],'same_scene_hash':baseline['scene_sha256']==r['scene_sha256'],'initial_state_ready':baseline.get('initial_state_ready',False),'no_action':baseline['parameters']['no_action']}
    result['paired_validation_pass']=result['verified_contact_transfer_pass'] and baseline['task_outcome']=='FAIL' and baseline['physics_validation']=='PASS' and baseline['scene_sha256']==r['scene_sha256'] and baseline.get('initial_state_ready',False) and baseline['parameters']['no_action']
if 'residue' in s:
    m=json.loads((out/'measurements.json').read_text());result['final_residue_fraction']=m[-1]['measurements']['residue_fraction']['value'];result['residue_max']=s['config']['target_rules']['scene_relation']['residue_fraction']['residue_max'];result['all_residue_removed']=result['final_residue_fraction']==0
(out/'contact_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
