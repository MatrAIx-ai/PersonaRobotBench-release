"""Independent source-only thumb-anchor wrist audit; no object/task gate.

Calibration is separately hash-bound to the previously audited source-only
neutral thumb2 anchor. Missing observations are excluded, never filled as data.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd
from fit_repair50_thumb_anchor_wrist_v75_cs01 import observed_frames
from fit_sports_initial_contact import source_for
from inferred_wrist_adapter import load_adapter,wrist_graphs,reference_similarity
from interaction_geometry import joint_graph,forward_kinematics
p=argparse.ArgumentParser();p.add_argument('--number',type=int,choices=[605,606,607],required=True)
p.add_argument('--calibration-model-id',type=int,choices=[605,606,607],default=607);p.add_argument('--calibration',type=Path,required=True);p.add_argument('--adapters',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();root=Path(__file__).resolve().parents[1];sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
source,motion,digest=source_for(a.number);_,cal=load_adapter(a.calibration,source,digest,a.number)
catalog=json.loads((root/'motion_player/task_models/index.json').read_text());row=next(r for r in catalog['samples'] if r['number']==a.number)
asset=root/row['scene']/'initial.usda';stage=Usd.Stage.Open(str(asset));_,graph=joint_graph(stage);chains=wrist_graphs(graph)
model_sha=hashlib.sha256(stage.Flatten().ExportToString().encode()).hexdigest()
cal_row=next(r for r in catalog['samples'] if r['number']==a.calibration_model_id)
cal_stage=Usd.Stage.Open(str(root/cal_row['scene']/'initial.usda'))
assert hashlib.sha256(cal_stage.Flatten().ExportToString().encode()).hexdigest()==cal['model_flattened_layer_sha256']
_,cal_graph=joint_graph(cal_stage)
def graph_hash(g):
    return hashlib.sha256(json.dumps(sorted([(x,y,n,j0.tolist(),j1.tolist(),axis) for x,y,n,j0,j1,axis in g],key=lambda x:x[2]),sort_keys=True).encode()).hexdigest()
assert graph_hash(graph)==graph_hash(cal_graph),'Task robot graph differs from pinned calibration model; do not transfer calibration'
calibration_robot_graph_sha256=graph_hash(cal_graph)
deps={str(f):sha(f) for f in [motion,a.calibration,*a.adapters,Path(__file__)]}
for name in ('fit_repair50_thumb_anchor_wrist_v75_cs01.py','fit_world_hand_wrist_adapter.py','inferred_wrist_adapter.py','interaction_geometry.py'):
    f=Path(__file__).with_name(name);deps[str(f)]=sha(f)
rows=[]
for path in a.adapters:
    refs,_=load_adapter(path,source,digest,a.number);sides={}
    for side in ('left','right'):
        calibration=cal['semantic_robot_palm_calibration'][side]
        semantic=np.array(calibration['robot_semantic_frame_columns']);mount=np.array(calibration['neutral_wrist_to_palm_mount_rotation'])
        assert np.allclose(semantic.T@semantic,np.eye(3)) and np.linalg.det(semantic)>0
        elbow='/World/Robot/'+side+'_elbow_link';end='/World/Robot/'+side+'_wrist_yaw_link';j=list(source['g1_link_names']).index(side+'_elbow_link')
        errors=[];key_ids=[]
        for i,(human,reasons) in enumerate(observed_frames(source,side,True)):
            if human is None:continue
            anchor=Rotation.from_quat(source['g1_quaternions_wxyz'][i,j][[1,2,3,0]]).as_matrix()
            actual=anchor@forward_kinematics(np.eye(4),chains[side],refs[i],elbow)[end][:3,:3]@mount@semantic
            errors.append(float(np.rad2deg(Rotation.from_matrix(human.T@actual).magnitude())));key_ids.append(i)
        assert errors
        values=np.array([[x[n] for n in refs[0] if n.startswith(side+'_')] for x in refs])
        sides[side]=dict(usable_source_frames=len(errors),missing_source_frames=len(refs)-len(errors),
            median_error_deg=float(np.median(errors)),p95_error_deg=float(np.percentile(errors,95)),maximum_error_deg=max(errors),
            maximum_native_reference_rate_rad_s=float(np.max(abs(np.diff(values,axis=0))/np.diff(source['target_times_seconds'])[:,None])),
            private_observed_key_ids=key_ids,private_source_orientation_errors_deg=errors)
    rows.append(dict(adapter_sha256=sha(path),adapter_name=path.parent.name,source_reference_similarity=reference_similarity(source,refs),sides=sides))
assert all(sha(Path(f))==h for f,h in deps.items())
a.output.mkdir(parents=True,exist_ok=False)
(a.output/'auditor_snapshot.py').write_bytes(Path(__file__).read_bytes())
report=dict(number=a.number,status='SOURCE_ORIENTATION_MEASURED_NOT_PHYSICAL_ACCEPTANCE',dependencies=deps,
    source_motion_sha256=digest,source_clock_sha256=hashlib.sha256(source['target_times_seconds'].tobytes()).hexdigest(),model_flattened_layer_sha256=model_sha,
    calibration_model_id=a.calibration_model_id,calibration_robot_graph_sha256=calibration_robot_graph_sha256,source_arrays_or_timestamps_modified=False,source_body23_preserved=True,source_observation_gates_unchanged=True,
    scope='Corrected neutral thumb2 calibration; tracked-only source observations; full native clock, no task/objects in metric. Missing observations excluded.',
    physical_task_success='NOT_VALIDATED',samples=rows)
(a.output/'report.json').write_text(json.dumps(report,indent=2))
print(json.dumps(dict(number=a.number,samples=[dict(adapter=r['adapter_name'],sides={s:{k:v for k,v in d.items() if not k.startswith('private_')} for s,d in r['sides'].items()}) for r in rows])),flush=True)
