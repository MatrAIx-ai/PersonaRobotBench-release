"""Read-only physical object/source trajectory audit; no invented persona labels."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

p=argparse.ArgumentParser();p.add_argument('--measurements',type=Path,nargs='+',required=True)
p.add_argument('--output',type=Path,required=True);a=p.parse_args()
root=Path(__file__).resolve().parents[1];base=root/'outputs/repair50_20261019'
def sha(file):return hashlib.sha256(file.read_bytes()).hexdigest()
def stats(values):
    values=np.asarray(values)
    return dict(mean=float(values.mean()),rmse=float(np.sqrt(np.mean(values**2))),p95=float(np.percentile(values,95)),maximum=float(values.max()),final=float(values[-1]))
rows=[]
for folder in a.measurements:
    report=folder/'report.json';m=json.loads(report.read_text())
    assert m['status']=='MEASURED_PHYSICAL_CONTACT_REPLAY'
    trace=folder/'private_measured_trace.npz';assert sha(trace)==m['measured_trace_sha256']
    package,=list((base/'native_replay47_v1').glob(f"shard_*/{m['id']}/input"))
    bundle,=list((package/'motion_player/bundles').iterdir());motion=bundle/'motion.npz'
    assert sha(motion)==m['input_motion_sha256']
    with np.load(motion,allow_pickle=False) as z:source={k:z[k].copy() for k in z.files}
    with np.load(trace,allow_pickle=False) as z:actual={k:z[k].copy() for k in z.files}
    target=source['target_times_seconds'];times=np.r_[0.,actual['time']]
    assert np.all(np.diff(times)>0) and np.max(np.diff(times))<=1/60+1e-8
    assert target[0]==0 and abs(target[-1]-times[-1])<1e-8
    query=np.clip(target,times[0],times[-1])
    endpoint_roundoff=float(np.max(abs(query-target)))
    assert endpoint_roundoff<1e-8
    names=source['object_link_names'].tolist();measured_names=actual['object_names'].tolist()
    offset=np.array(m.get('scene_only_initial_object_calibration',{}).get('translation_m',[0.,0.,0.]))
    parts={};sampled=[];reference=[]
    for j,name in enumerate(names):
        i=measured_names.index(name);initial=m['initial_measured_object_state'][name]
        positions=np.vstack([initial['position_m'],actual['position'][:,i]])
        quaternions=np.vstack([initial['quaternion_wxyz'],actual['quaternion_wxyz'][:,i]])
        position=np.column_stack([np.interp(query,times,positions[:,axis]) for axis in range(3)])
        rotation=Slerp(times,Rotation.from_quat(quaternions[:,[1,2,3,0]]))(query)
        source_rotation=Rotation.from_quat(source['object_quaternions_wxyz'][:,j][:,[1,2,3,0]])
        translation=np.linalg.norm(position-source['object_positions_m'][:,j],axis=1)
        adjusted=np.linalg.norm(position-(source['object_positions_m'][:,j]+offset),axis=1)
        angular=(source_rotation.inv()*rotation).magnitude()
        parts[name]=dict(world_translation_error_m=stats(translation),scene_offset_adjusted_translation_error_m=stats(adjusted),rotation_geodesic_error_rad=stats(angular))
        sampled.append(rotation);reference.append(source_rotation)
    b,top=names.index('bottom'),names.index('top')
    realized=np.unwrap(-(sampled[b].inv()*sampled[top]).as_rotvec()[:,2])
    captured=np.unwrap(-(reference[b].inv()*reference[top]).as_rotvec()[:,2])
    row=dict(id=m['id'],sample_id=m['sample_id'],user_id=m['user_id'],control=m['control'],
        evidence_link=m['evidence_link'],native_frames=len(target),parts=parts,
        hinge_angle_error_rad=stats(abs(realized-captured)),
        scene_translation_offset_m=offset.tolist(),physical_report_sha256=sha(report),source_motion_sha256=sha(motion),
        analysis_endpoint_roundoff_clamp_seconds=endpoint_roundoff,
        measured_trace_sha256=sha(trace),measurement_directory=str(folder),
        source_or_measured_trajectories_modified=False,
        source_persona_success='NOT_VALIDATED_NO_INDEPENDENT_ACCEPTANCE_THRESHOLDS',
        interpretation='Measured object execution versus immutable released object trajectory. This quantifies interaction/style mismatch, not human identity, preferences or whole-body fidelity.')
    assert sha(motion)==row['source_motion_sha256'] and sha(trace)==row['measured_trace_sha256']
    rows.append(row)
result=dict(status='MEASURED_SOURCE_OBJECT_FIDELITY_AUDIT_COMPLETE',samples=rows,
    source_arrays_or_timestamps_modified=False,complete_benchmark_acceptance=False,
    actual_astra_runs=0,adapter='Only analysis resampling of actual physical readbacks at existing native timestamps; no source/reference writes')
with a.output.open('x') as f:json.dump(result,f,indent=2)
print(json.dumps([dict(id=x['id'],control=x['control'],bottom_translation_rmse_m=x['parts']['bottom']['world_translation_error_m']['rmse'],bottom_rotation_p95_rad=x['parts']['bottom']['rotation_geodesic_error_rad']['p95']) for x in rows]))
