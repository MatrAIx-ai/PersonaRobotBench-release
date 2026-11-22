"""Read-only native archive versus loaded-model FK/frame convention audit.

No adapter, pose, joint reference, source key, timestamp or score is changed.
Constant local-frame deltas and varying kinematic disagreement are separated.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd
from fit_sports_initial_contact import source_for
from interaction_geometry import joint_graph,forward_kinematics

p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
(a.output/'auditor_snapshot.py').write_bytes(Path(__file__).read_bytes())
root=Path(__file__).resolve().parents[1]
catalog=json.loads((root/'motion_player/task_models/index.json').read_text())['samples']
rows=[]
for n in (605,606,607):
    source,file,digest=source_for(n)
    row=next(r for r in catalog if r['number']==n)
    stage=Usd.Stage.Open(str(root/row['scene']/'initial.usda'))
    _,graph=joint_graph(stage)
    names=list(source['g1_link_names']);pelvis=names.index('pelvis')
    deltas={name:[] for name in names};errors={name:[] for name in names}
    for i in range(len(source['target_times_seconds'])):
        archived={}
        for j,name in enumerate(names):
            m=np.eye(4);m[:3,3]=source['g1_positions_m'][i,j]
            m[:3,:3]=Rotation.from_quat(source['g1_quaternions_wxyz'][i,j][[1,2,3,0]]).as_matrix()
            archived[name]=m
        fk=forward_kinematics(archived['pelvis'],graph,dict(zip(source['joint_names'],source['joint_positions_rad'][i])))
        for name,m in archived.items():
            actual=fk['/World/Robot/'+name]
            d=np.linalg.inv(m)@actual
            deltas[name].append(d)
            errors[name].append([float(np.linalg.norm(actual[:3,3]-m[:3,3])),
                                float(np.linalg.norm(Rotation.from_matrix(m[:3,:3].T@actual[:3,:3]).as_rotvec()))])
    links={}
    for name,records in deltas.items():
        ds=np.asarray(records);initial=ds[0]
        variation_positions=np.linalg.norm(ds[:,:3,3]-initial[:3,3],axis=1)
        variation_rotations=Rotation.from_matrix(initial[:3,:3].T@ds[:,:3,:3]).magnitude()
        e=np.asarray(errors[name])
        links[name]={'archive_to_model_world_position_error_m':{'max':float(e[:,0].max()),'median':float(np.median(e[:,0]))},
                     'archive_to_model_rotation_error_deg':{'max':float(np.rad2deg(e[:,1].max())),'median':float(np.rad2deg(np.median(e[:,1])))},
                     'initial_local_frame_delta':initial.tolist(),
                     'max_local_frame_delta_translation_variation_m':float(variation_positions.max()),
                     'max_local_frame_delta_rotation_variation_deg':float(np.rad2deg(variation_rotations.max())),
                     'constant_delta_within_diagnostic_1e_minus5_m_rad':bool(variation_positions.max()<1e-5 and variation_rotations.max()<1e-5)}
    assert hashlib.sha256(file.read_bytes()).hexdigest()==digest
    rows.append({'number':n,'source_motion_sha256':digest,'clock_sha256':hashlib.sha256(source['target_times_seconds'].tobytes()).hexdigest(),
                 'native_keys':len(source['target_times_seconds']),'links':links,'source_arrays_or_timestamps_modified':False})
    print(json.dumps({'number':n,'critical_links':{name:links[name] for name in ('left_elbow_link','right_elbow_link','left_wrist_yaw_link','right_wrist_yaw_link')}}),flush=True)
(a.output/'report.json').write_text(json.dumps({'status':'READ_ONLY_ARCHIVE_MODEL_FK_DIAGNOSTIC','samples':rows,
    'model_or_body_adapter_applied':False,'physical_success':'NOT_VALIDATED'},indent=2))
