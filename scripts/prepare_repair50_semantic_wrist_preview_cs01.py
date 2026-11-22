"""First-pose geometry for scene fitting; source archives stay untouched."""
from pathlib import Path
import argparse, hashlib, json, shutil
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation
from interaction_geometry import joint_graph, forward_kinematics
from inferred_wrist_adapter import load_adapter
from fit_sports_initial_contact import source_for
from fit_racket_scene_objects import matrix_pose

p=argparse.ArgumentParser();p.add_argument('--numbers',type=int,nargs='+',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
root=Path(__file__).resolve().parents[1];base=root/'outputs/repair50_20261019'
for number in a.numbers:
    source,file,sha=source_for(number);row=next(x for x in json.loads((root/'motion_player/task_models/index.json').read_text())['samples'] if x['number']==number)
    asset=Usd.Stage.Open(str(root/row['scene']/'initial.usda'));_,graph=joint_graph(asset);spec=json.loads((root/row['scene']/'scene.json').read_text())
    seed=base/f'physics{number}_world_seed/{number}/private_initial_scene.usdc'
    stage=Usd.Stage.Open(Usd.Stage.Open(str(seed)).Flatten());cache=UsdGeom.XformCache()
    adapter=base/f'wrist_proximal_semantic_v1/{number}/wrist_adapter.json';wrists,record=load_adapter(adapter,source,sha,number)
    allowed=set()
    for side in ('left','right'):
        elbow='/World/Robot/'+side+'_elbow_link';chain=[j for j in graph if j[2].startswith(side+'_wrist_') or j[1].startswith('/World/Robot/'+side+'_hand/')]
        anchor=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(elbow))).T
        poses=forward_kinematics(anchor,chain,{**spec['initial_joint_positions_rad'],**wrists[0]},elbow)
        for path,pose in poses.items():
            if path==elbow:continue
            matrix_pose(stage.GetPrimAtPath(path),pose);UsdGeom.Xformable(stage.GetPrimAtPath(path)).SetResetXformStack(True);allowed.add(path)
    updated=UsdGeom.XformCache();maximum=0.
    for i,name in enumerate(source['g1_link_names']):
        path='/World/Robot/'+str(name)
        if path in allowed:continue
        actual=np.asarray(updated.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T
        expected=np.eye(4);expected[:3,3]=source['g1_positions_m'][0,i];expected[:3,:3]=Rotation.from_quat(source['g1_quaternions_wxyz'][0,i][[1,2,3,0]]).as_matrix()
        maximum=max(maximum,float(abs(actual-expected).max()))
    assert maximum<1e-6 and hashlib.sha256(file.read_bytes()).hexdigest()==sha
    folder=a.output/str(number);folder.mkdir(parents=True,exist_ok=False);stage.GetRootLayer().Export(str(folder/'private_initial_scene.usdc'))
    shutil.copy2(base/f'world_any_selected_{number}/{number}/private_scoring_config.json',folder/'private_scoring_config.json')
    (folder/'preview_provenance.json').write_text(json.dumps(dict(number=number,scope='DERIVED_WRIST_AND_UNOBSERVED_DEFAULT_HAND_FIRST_POSE_FOR_GEOMETRY_FITTING_ONLY',
        source_motion_sha256=sha,source_arrays_or_timestamps_modified=False,nonwrist_body_pose_error=maximum,
        wrist_adapter_sha256=hashlib.sha256(adapter.read_bytes()).hexdigest(),physical_success='NOT_VALIDATED'),indent=2))
    print(number,'source nonwrist first-pose error',maximum,flush=True)
