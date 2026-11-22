"""Metrics-only summary; component success never becomes unloading success."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--local-results',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();b=a.local_results
physics={str(hz):json.loads((b/'final_scene'/f'physics{hz}'/'verification.json').read_text()) for hz in [480,960]}
native=json.loads((b/'final_scene/native_pose_integrity.json').read_text())[0];clearance=json.loads((b/'final_scene/initial_contacts.json').read_text())[0]
variants=[]
for name,file,self_contacts,feedback in [('baseline_mobile','mobile_v3_fidelity.json',True,False),('leg_pd_self_contacts','mobile_tuned_self_on_v1_fidelity.json',True,False),('leg_pd_no_self_contacts','mobile_tuned_v1_fidelity.json',False,False),('bounded_ankle_feedback','mobile_balance_v7_fidelity.json',True,True)]:
    r=json.loads((b/file).read_text());variants.append({'name':name,'robot_self_collisions':self_contacts,'robot_object_collisions':True,'derived_ankle_feedback':feedback,'fidelity':r})
out={'number':154,'scene_mechanics_status':'PASS' if all(v['status']=='PASS' for v in physics.values()) and native['status']=='PASS' and not clearance['possible_overlaps'] else 'FAIL',
 'objects':18,'classes':6,'mechanical_joints':3,'physics_checks':{hz:{'status':v['status'],'checks':v['checks'],'joint_motion':v['joint_motion'],'max_settled_speed_m_s':max(o['max_speed_last_half_second_m_s'] for o in v['settled_objects'].values()),'scene_sha256':v['scene_sha256']} for hz,v in physics.items()},
 'native_motion_integrity':native,'initial_robot_environment_possible_overlaps':len(clearance['possible_overlaps']),
 'controller_variants':variants,'original_motion_arrays_edited':False,'original_timestamps_edited':False,
 'mobile_motion_retention_pass':any(v['fidelity']['mobile_motion_retention_gate_pass'] for v in variants),
 'full18item_unloading_success':'NOT_VALIDATED: original154crop7.95s; separate full-source task required',
 'policy_success_validated':False,'wire_contact_area_adapter':'NOT_IMPLEMENTED','approved_replacement_motion':None}
a.output.mkdir(parents=True,exist_ok=True);(a.output/'summary.json').write_text(json.dumps(out,indent=2)+'\n');print(out['scene_mechanics_status'],out['mobile_motion_retention_pass'])
