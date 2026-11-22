"""Model-only check of neutral finger lateral axis versus actual thumb topology.

No human motion, scoring, scene mutation or task-success fitting. A different
neutral anatomical axis is not automatically a better tracked-human adapter.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from pxr import Usd
from interaction_geometry import joint_graph,hand_collision_samples,forward_kinematics

p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(exist_ok=False)
root=Path(__file__).resolve().parents[1]
catalog=json.loads((root/'motion_player/task_models/index.json').read_text())
scene=next(row for row in catalog['samples'] if row['number']==607)
stage=Usd.Stage.Open(str(root/scene['scene']/'initial.usda'))
rows=[]
unit=lambda v:v/np.linalg.norm(v)
for side in ('left','right'):
    palm,graph,samples=hand_collision_samples(stage,side)
    poses=forward_kinematics(np.eye(4),graph,{},palm)
    points={path:poses[path][:3,:3]@vertices.mean(0)+poses[path][:3,3] for path,vertices in samples}
    at=lambda suffix:next(v for path,v in points.items() if path.endswith(suffix+'_link'))
    longitudinal=unit((at('index_1')+at('middle_1'))/2)
    project=lambda vector:unit(vector-longitudinal*np.dot(vector,longitudinal))
    prior_lateral=project(at('index_1')-at('middle_1'))
    first_joints={j[2]:j for j in graph}
    bases={finger:first_joints[f'{side}_hand_{finger}_0_joint'][3][:3,3] for finger in ('index','middle','thumb')}
    assert all(first_joints[f'{side}_hand_{finger}_0_joint'][0]==palm for finger in bases)
    bases_mid=(bases['index']+bases['middle'])/2
    options={'thumb_base_minus_finger_base_midpoint':project(bases['thumb']-bases_mid),
             'thumb_base_from_palm_origin':project(bases['thumb']),
             'thumb_distal_from_palm_origin':project(at('thumb_2'))}
    angles={name:float(np.rad2deg(np.arccos(np.clip(np.dot(prior_lateral,v),-1,1)))) for name,v in options.items()}
    rows.append(dict(side=side,prior_longitudinal=longitudinal.tolist(),prior_index_minus_middle_lateral=prior_lateral.tolist(),
                     thumb_topology_lateral_options={name:v.tolist() for name,v in options.items()},
                     prior_lateral_vs_thumb_option_degrees=angles,
                     calibration_adopted=False,human_hand_frame_alignment_validated=False))
result=dict(status='READ_ONLY_MODEL_NEUTRAL_PALM_AXIS_DIAGNOSTIC',samples=rows,
            flattened_scene_sha256=hashlib.sha256(stage.Flatten().ExportToString().encode()).hexdigest(),
            source_or_scene_modified=False,physical_success='NOT_VALIDATED')
(a.output/'auditor_snapshot.py').write_bytes(Path(__file__).read_bytes())
(a.output/'report.json').write_text(json.dumps(result,indent=2))
print(json.dumps(rows),flush=True)
