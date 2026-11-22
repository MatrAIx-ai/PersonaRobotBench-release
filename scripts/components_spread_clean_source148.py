"""Reproduce clip 148's immutable source-direction / continuity conflict."""
import argparse,hashlib,json,sys,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from actionsense_robust_fingers import finger_problem,camera

p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
if a.out.exists():raise FileExistsError(a.out)
meta=json.loads((a.source/'native_evidence.json').read_text());z=np.load(a.source/'native_world_hands.npz')
names=z['segment_names'].tolist();rot={i:Rotation.from_quat(z['native_sampled_orientations_wxyz'][:,i,[1,2,3,0]]) for i in range(len(names))}
urdf=Path(meta['urdfs']['left']['path']);jn=z['left_finger_joint_names'].tolist()
_,_,targets,_=finger_problem(urdf,jn,z['native_sampled_positions_m'],rot,
    Rotation.from_quat(z['left_qpos_xyzw'][:,3:7]),camera.native_chains(names,'left'))
jumps=np.degrees(np.arccos(np.clip((targets[1:]*targets[:-1]).sum(-1),-1,1)))
frame,direction=np.unravel_index(jumps.argmax(),jumps.shape)
assert direction==14,'Proof must be reviewed if the worst direction changes'
tree=ET.parse(urdf).getroot();by_child={j.find('child').attrib['link']:j for j in tree.findall('joint')}
chain=[];link='left_pinky_fingertip'
while link in by_child:
    j=by_child[link]
    if j.attrib['type']=='revolute':chain.append(j.attrib['name'])
    link=j.find('parent').attrib['link']
assert len(chain)==5
source_hash={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [a.source/'native_evidence.json',a.source/'native_world_hands.npz',urdf]}
bound=(float(jumps[frame,direction])-len(chain)*8.)/2
result=dict(status='INCOMPATIBLE_FROZEN_ENGINEERING_GATES',clip=148,source_files=source_hash,
    native_direction_jump_deg=float(jumps[frame,direction]),frames=z['source_frame_indices'][[frame,frame+1]].tolist(),
    local_offsets=[int(frame),int(frame+1)],direction='left_pinky_distal',ancestor_revolute_joints=chain,
    finger_joint_step_limit_deg=8.,sum_joint_direction_turn_upper_bound_deg=len(chain)*8.,
    unavoidable_maximum_direction_error_lower_bound_deg=bound,required_direction_max_deg=30.,
    reasoning='In the preserved palm coordinates, triangle inequality gives target jump <= error_before + sum of absolute ancestor joint steps + error_after. Here 101.47945 > 30+5*8+30.',
    scope='Conflict of frozen source mapping and engineering gates; no claim that the sensor is anatomical ground truth.',
    action='Keep source frames/palms and gates unchanged. Source review or a separately reviewed motion model is required; independent authored G1 task execution remains distinct.')
assert bound>30.
a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
