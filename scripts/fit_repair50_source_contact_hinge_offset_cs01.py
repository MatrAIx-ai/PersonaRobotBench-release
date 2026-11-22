"""Object-only initial-angle candidate from early source contact correspondence.

No simulation scores, robot changes, or time-dependent object commands. A fit
is a diagnostic, not an accepted scene or success. Original source is read-only.
"""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from pxr import Usd,UsdGeom

p=argparse.ArgumentParser();p.add_argument('--package',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert not a.output.exists()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
entry=json.loads((a.package/'package_report.json').read_text());audit_file=Path(entry['source_audit'])
audit=json.loads(audit_file.read_text());processed,=audit['processed_files'];file=Path(processed['path'])
assert sha(file)==processed['sha256'];before=sha(file)
bundle,=(a.package/'motion_player/bundles').iterdir();motion=bundle/'motion.npz'
meta=json.loads((bundle/'sample.json').read_text());assert sha(audit_file)==meta['mapping_audit_sha256']
data=pq.ParquetFile(file).read().to_pylist()[0]
with np.load(motion,allow_pickle=False) as z:
    times=z['target_times_seconds'];names=z['object_link_names'].tolist()
    positions=z['object_positions_m'];q=z['object_quaternions_wxyz']
stage=Usd.Stage.Open(str(bundle/'scene.usdc'))
top=names.index('top');bottom=names.index('bottom')
vertices={name:np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath('/World/object/'+name+'/Geometry')).GetPointsAttr().Get(),float) for name in names}
planes={name:ConvexHull(points).equations for name,points in vertices.items()}
rot={name:Rotation.from_quat(q[:,names.index(name)][:,[1,2,3,0]]).as_matrix() for name in names}
selected=[]
for side in ('left','right'):
    human=np.asarray(data['mano_'+side+'_joints'])
    robot=np.asarray(data['robot_'+side+'_frames'])
    frame_names=data[side+'_robot_frame_names']
    source_contact=np.asarray(data['mano_'+side+'_tips_distance'])
    assert len(human)==len(times)==len(robot)
    for f,finger in enumerate(['thumb','index','middle','ring','pinky']):
        hp=human[:,4*(f+1)]
        hl=np.einsum('nji,nj->ni',rot['top'],hp-positions[:,top])
        bl=np.einsum('nji,nj->ni',rot['bottom'],hp-positions[:,bottom])
        tp=hl@planes['top'][:,:3].T+planes['top'][:,3]
        bp=bl@planes['bottom'][:,:3].T+planes['bottom'][:,3]
        nearest=np.argmax(tp,axis=1);signed=tp[np.arange(len(tp)),nearest]
        # Convex-hull surface approximation; source proximity supplies an
        # independent all-object contact selector. Exclude ambiguous base contact.
        keep=(source_contact[:,f]<=.01)&(abs(signed)<=.0075)&(bp.max(axis=1)>.01)
        rp=robot[:,frame_names.index(side+'_'+finger+'_tip_site'),:3]
        rl=np.einsum('nji,nj->ni',rot['top'],rp-positions[:,top])
        for k in np.flatnonzero(keep):
            normal=planes['top'][nearest[k],:3]
            surface=hl[k]-signed[k]*normal
            selected.append((int(k),surface,rl[k],side,finger))
assert selected,'No unambiguous source top-contact correspondences'
first=min(x[0] for x in selected);last_time=float(times[first]+.75)
early=[x for x in selected if times[x[0]]<=last_time]
source=np.array([x[1] for x in early]);target=np.array([x[2] for x in early])
def residual(v):
    return (Rotation.from_rotvec([0,0,-float(v[0])]).apply(source)-target).ravel()
fit=least_squares(residual,[0.],bounds=([-.1],[.1]),loss='soft_l1',f_scale=.005,max_nfev=80)
delta=float(fit.x[0]);original=np.linalg.norm(source-target,axis=1)
adjusted=np.linalg.norm(residual([delta]).reshape(-1,3),axis=1)
rb=Rotation.from_matrix(rot['bottom'][0]);rt=Rotation.from_matrix(rot['top'][0])
initial_angle=float(-(rb.inv()*rt).as_rotvec()[2])
report=dict(schema='source_contact_object_initial_angle_fit_v1',number=entry['id'],sample_id=meta['sample_id'],
    status='GEOMETRIC_CANDIDATE_REQUIRES_CLEARANCE_AND_REAL_PHYSICS' if fit.success and delta+initial_angle>=0 and np.median(adjusted)<np.median(original) else 'NOT_ADOPTABLE_WITHIN_INITIAL_HINGE_RANGE_OR_NO_MEDIAN_IMPROVEMENT',
    source_motion_sha256=sha(motion),processed_sha256=before,initial_hinge_angle_rad=initial_angle,
    candidate_initial_hinge_offset_rad=delta,candidate_initial_hinge_offset_deg=float(np.rad2deg(delta)),
    offset_bound_rad=.1,first_source_child_contact_time_s=float(times[first]),early_window_s=.75,early_correspondences=len(early),
    original_contact_point_error_m=dict(median=float(np.median(original)),p95=float(np.percentile(original,95))),
    fitted_contact_point_error_m=dict(median=float(np.median(adjusted)),p95=float(np.percentile(adjusted,95))),
    fit_converged=bool(fit.success),source_proximity_selector_m=.01,top_surface_selector_m=.0075,bottom_exclusion_m=.01,
    contact_surface_approximation='Nearest convex supporting plane; not an observed force/contact label',
    robot_trajectories_or_timestamps_changed=False,source_object_reference_arrays_changed=False,
    runtime_object_commands=0,task_score_or_success_used_for_fit=False,physical_success=False,
    application='Initial object hinge angle only, not a per-frame object-pose correction')
assert sha(file)==before
with a.output.open('x') as f:json.dump(report,f,indent=2)
print(json.dumps(report))
