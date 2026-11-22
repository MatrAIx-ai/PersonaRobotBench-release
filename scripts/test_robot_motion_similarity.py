"""Negative controls: matching joint angles cannot hide lost base movement."""
import copy,json
from pathlib import Path
import numpy as np
from robot_motion_similarity import compare
def main():
    root=Path(__file__).resolve().parents[1];spec=json.loads((root/'motion_player/interaction/154_scene_repair/scene.json').read_text())
    names=[n for n in spec['initial_joint_positions_rad'] if '_hand_' not in n];assert len(names)==29
    t=np.linspace(0,2,101);q=np.zeros((len(t),29));p=np.tile([[0,0,1],[.3,.2,1.2],[.3,-.2,1.2]],(len(t),1,1));rot=np.tile([1.,0,0,0],(len(t),3,1))
    s=dict(target_times_seconds=t,joint_names=np.array(names),joint_positions_rad=q,g1_link_names=np.array(['pelvis','left_wrist_yaw_link','right_wrist_yaw_link']),g1_positions_m=p,g1_quaternions_wxyz=rot)
    e=dict(time=t,joint_names=s['joint_names'],joint_positions_rad=q.copy(),link_names=s['g1_link_names'],link_positions_m=p.copy(),link_quaternions_wxyz=rot.copy());rows=[]
    r=compare(s,e);assert r['retention_gate_pass'] and r['similarity_percent']==100;rows.append('identical_synthetic_motion')
    z=copy.deepcopy(e);z['link_positions_m'][:,:,0]+=.2;r=compare(s,z);assert r['similarity_percent']==100 and not r['retention_gate_pass'];rows.append('matching_joints_with20cm_root_error_rejected')
    z=copy.deepcopy(e);z['link_quaternions_wxyz'][:,0]=[np.cos(.2),0,0,np.sin(.2)];assert not compare(s,z)['retention_gate_pass'];rows.append('matching_joints_with_root_rotation_rejected')
    order=np.arange(29)[::-1];z=copy.deepcopy(e);z['joint_names']=z['joint_names'][order];z['joint_positions_rad']=z['joint_positions_rad'][:,order];assert compare(s,z)['retention_gate_pass'];rows.append('joint_order_invariance')
    z={k:(v[:60] if k in ['time','joint_positions_rad','link_positions_m','link_quaternions_wxyz'] else v) for k,v in e.items()};assert not compare(s,z)['retention_gate_pass'];rows.append('truncated_execution_rejected')
    z=copy.deepcopy(e);z['joint_positions_rad'][2,2]=np.nan;assert compare(s,z)['status']=='NOT_MEASURED';rows.append('invalid_telemetry_not_measured')
    z=copy.deepcopy(e);z['time']=z['time'].copy();z['time'][-1]+=1e-12;assert compare(s,z)['retention_gate_pass'];rows.append('floating_point_endpoint_roundoff')
    return {'status':'PASS','scope':'Synthetic metric regression, not robot success','cases':rows}
if __name__=='__main__':print(json.dumps(main(),indent=2))
