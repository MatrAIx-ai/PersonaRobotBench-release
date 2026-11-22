"""Independent palm-axis error comparison, not a task-success certificate."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd
from interaction_geometry import joint_graph, forward_kinematics
from fit_sports_initial_contact import source_for
from fit_world_hand_wrist_adapter import observed_frames
from inferred_wrist_adapter import load_adapter, wrist_graphs, reference_similarity

p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
root=Path(__file__).resolve().parents[1];base=root/'outputs/repair50_20261019'
row=next(x for x in json.loads((root/'motion_player/task_models/index.json').read_text())['samples'] if x['number']==607)
stage=Usd.Stage.Open(str(root/row['scene']/'initial.usda'));_,graph=joint_graph(stage);chains=wrist_graphs(graph);neutral=forward_kinematics(np.eye(4),graph,{})
rows=[]
for number in (605,606,607):
    source,file,sha=source_for(number);old,old_record=load_adapter(base/f'wrist_world_frame/{number}/wrist_adapter.json',source,sha,number)
    new,new_record=load_adapter(base/f'wrist_proximal_semantic_v1/{number}/wrist_adapter.json',source,sha,number)
    result=dict(id=number,source_motion_sha256=sha,source_archive_modified=False,
        source_reference_similarity=reference_similarity(source,new),observed_axis_comparisons={})
    for side in ('left','right'):
        palm='/World/Robot/'+side+'_hand/'+side+'_hand_palm_link';end='/World/Robot/'+side+'_wrist_yaw_link';elbow='/World/Robot/'+side+'_elbow_link'
        mount=(np.linalg.inv(neutral[end])@neutral[palm])[:3,:3]
        semantic=np.array(new_record['semantic_robot_palm_calibration'][side]['robot_semantic_frame_columns']);assert abs(np.linalg.det(semantic)-1)<1e-8
        anchor_index=source['g1_link_names'].tolist().index(side+'_elbow_link');errors={'prior':[],'corrected':[]}
        for i,(human,reasons) in enumerate(observed_frames(source,side,True)):
            if human is None:continue
            anchor=Rotation.from_quat(source['g1_quaternions_wxyz'][i,anchor_index][[1,2,3,0]]).as_matrix()
            for label,reference in [('prior',old),('corrected',new)]:
                actual=anchor@forward_kinematics(np.eye(4),chains[side],reference[i],elbow)[end][:3,:3]@mount@semantic
                angle=Rotation.from_matrix(human.T@actual).magnitude();errors[label].append(float(np.rad2deg(angle)))
        result['observed_axis_comparisons'][side]={label:dict(usable_source_frames=len(values),median_palm_axis_error_deg=float(np.median(values)),p95_error_deg=float(np.percentile(values,95))) for label,values in errors.items()}
    assert hashlib.sha256(file.read_bytes()).hexdigest()==sha;rows.append(result)
report=dict(status='COMPLETED_SOURCE_PALM_AXIS_CALIBRATION_AUDIT',scope='Semantic coordinate calibration against tracked source landmarks; no object/task goals, no success claims',samples=rows)
with a.output.open('x') as f:json.dump(report,f,indent=2)
print(json.dumps([(x['id'],x['observed_axis_comparisons']) for x in rows]))
