"""Independent paired audit of measured headphone success references on CS01."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from object_state_conditions import configure,augment
from interaction_scoring import score
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--baseline-tag',required=True);a=p.parse_args()
out=ROOT/'outputs/contact_transfer'/a.tag;r=json.loads((out/'verification.json').read_text());s=json.loads((ROOT/r['scene']/'scene.json').read_text());config=configure(s,s['config']);results={}
for label,tag in [('positive',a.tag),('no_action',a.baseline_tag)]:
    folder=out.parent/tag;v=json.loads((folder/'verification.json').read_text());assert v['scene_sha256']==r['scene_sha256'];assert v['scene_sha256']==hashlib.sha256((ROOT/r['scene']/'initial.usda').read_bytes()).hexdigest();assert bool(v['parameters']['no_action'])==(label=='no_action');trace=json.loads((folder/'trace.json').read_text());frames=json.loads((folder/'measurements.json').read_text());augment(s,frames,trace,frames[0]);result=score(s,config,frames[0],frames)[0]
    flight=[f['objects']['headphone'] for f in trace if f['phase'] in ['headphone:lift','headphone:source_clearance','headphone:destination_clearance','headphone:transfer']];fraction=sum(f['hand_contact_N']>.1 for f in flight)/max(1,len(flight));final=[f for f in trace if f['t']>=trace[-1]['t']-config['time_window_rules']['hold_s']]
    results[label]={'object_state_score':result,'legacy_score':v.get('task_outcome'),'physics':v['physics_validation'],'initial_ready':v.get('initial_state_ready',False),'transport_hand_contact_fraction':fraction,'final_hand_contact_min_N':min(f['objects']['headphone']['hand_contact_N'] for f in final),'max_robot_furniture_contact_N':v.get('max_robot_furniture_contact_N'),'object_pose_updates_during_episode':v['object_pose_updates'],'external_object_forces':v['external_object_forces'],'hand_object_constraints':v['hand_object_constraints'],'trace_sha256':hashlib.sha256((folder/'trace.json').read_bytes()).hexdigest()}
positive=results['positive'];negative=results['no_action'];passed=all([positive['object_state_score']['outcome']=='PASS',positive['legacy_score']=='PASS',positive['physics']=='PASS',positive['initial_ready'],positive['transport_hand_contact_fraction']>.95,positive['max_robot_furniture_contact_N']<.1,positive['object_pose_updates_during_episode']==0,positive['external_object_forces']==0,positive['hand_object_constraints']==0,negative['object_state_score']['outcome']=='FAIL',negative['physics']=='PASS',negative['initial_ready']])
if s['task_group']=='headphone_take_off':passed &= positive['final_hand_contact_min_N']>.1
report={'scope':'scripted contact robot success reference; original human source retained separately','scene_sha256':r['scene_sha256'],'task_group':s['task_group'],'paired_validation_pass':bool(passed),'scores':results}
(out/'contact_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(a.tag,'paired',passed,'positive',positive['object_state_score']['outcome'],'negative',negative['object_state_score']['outcome']);assert passed,report
