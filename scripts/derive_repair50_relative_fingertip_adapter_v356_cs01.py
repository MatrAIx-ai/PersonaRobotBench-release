"""Opt-in relative native HandTip/Thumb morphology mapping, not measured angles.

The inherited initial inferred grip anchors the robot endpoints. Thereafter
only tracked source endpoint changes in the source palm frame enter the fit.
No prop trajectory, task score or success target enters the loss. Source body
arrays and times are immutable; missing observations hold the last inference.
"""
from pathlib import Path
import argparse,hashlib,json,shutil,sys
import numpy as np
from scipy.optimize import least_squares
from pxr import Usd,UsdPhysics
from fit_sports_initial_contact import source_for
from fit_repair50_thumb_anchor_wrist_v75_cs01 import observed_frames
from inferred_finger_adapter import load_adapter
from inferred_wrist_adapter import kinematic_signature
from interaction_geometry import joint_graph,hand_collision_samples,forward_kinematics

p=argparse.ArgumentParser();p.add_argument('--number',type=int,choices=[605,606,607],required=True)
p.add_argument('--preparation',type=Path,required=True);p.add_argument('--calibration',type=Path,required=True)
p.add_argument('--sides',choices=['right','both'],default='right');p.add_argument('--output',type=Path,required=True)
a=p.parse_args();root=Path(__import__('fit_sports_initial_contact').__file__).resolve().parents[1]
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
source,motion,digest=source_for(a.number);times=source['target_times_seconds'];clocksha=hashlib.sha256(times.tobytes()).hexdigest()
parentfile=a.preparation/'finger_adapter.json';parent,profile=load_adapter(parentfile,source,digest,a.number)
cal=json.loads(a.calibration.read_text());assert cal['source_motion_sha256']==digest and cal['original_timestamp_sha256']==clocksha
catalogfile=root/'motion_player/task_models/index.json';catalog=json.loads(catalogfile.read_text())
row=next(x for x in catalog['samples'] if x['number']==a.number);asset=(root/row['scene']/'initial.usda').resolve()
model=Usd.Stage.Open(str(asset));_,whole_graph=joint_graph(model)
calibration_row=next(x for x in catalog['samples'] if x['number']==607)
calibration_asset=(root/calibration_row['scene']/'initial.usda').resolve();calmodel=Usd.Stage.Open(str(calibration_asset))
assert hashlib.sha256(calmodel.Flatten().ExportToString().encode()).hexdigest()==cal['model_flattened_layer_sha256']
assert kinematic_signature(whole_graph)==cal['wrist_kinematic_signature']
dependencies={str(f):sha(f) for f in [motion,parentfile,a.calibration,catalogfile,asset,calibration_asset,Path(__file__),a.preparation/'report.json']}
for name in ['fit_sports_initial_contact','fit_repair50_thumb_anchor_wrist_v75_cs01','inferred_finger_adapter','inferred_wrist_adapter','interaction_geometry']:
    f=Path(sys.modules[name].__file__).resolve();dependencies[str(f)]=sha(f)
scene=a.preparation/'scene';scene_inputs=[f for f in scene.rglob('*') if f.is_file()]
assert scene_inputs
dependencies.update({str(f):sha(f) for f in scene_inputs})
a.output.mkdir(parents=True,exist_ok=False);(a.output/'mapper_snapshot.py').write_bytes(Path(__file__).read_bytes())
binding=dict(phase='BEFORE_FIT',dependencies=dependencies,model_flattened_sha256=hashlib.sha256(model.Flatten().ExportToString().encode()).hexdigest(),calibration_model_flattened_sha256=cal['model_flattened_layer_sha256'],wrist_kinematic_signature=kinematic_signature(whole_graph),source_motion_sha256=digest,source_clock_sha256=clocksha)
(a.output/'input_binding.json').write_text(json.dumps(binding,indent=2))
xyz=source['source_positions_m']@source['camera_to_replay_rotation'].T
names_human=list(source['source_joint_names']);selected=['right'] if a.sides=='right' else ['left','right']
values={n:[x[n] for x in parent] for n in parent[0]};summaries={};private={};preload=profile.get('finger_drive_preload_rad',{})
joints={v.GetName():UsdPhysics.RevoluteJoint(v) for v in model.Traverse() if v.IsA(UsdPhysics.RevoluteJoint)}
for side in selected:
    palm,graph,samples=hand_collision_samples(model,side);names=[j[2] for j in graph if j[5]];assert len(names)==7
    q0=np.array([parent[0][n] for n in names]);previous=q0.copy();command_offset=np.array([preload.get(n,0.) for n in names])
    lo,hi=np.deg2rad([[joints[n].GetLowerLimitAttr().Get(),joints[n].GetUpperLimitAttr().Get()] for n in names]).T
    lo=np.maximum(lo,lo-command_offset);hi=np.minimum(hi,hi-command_offset)
    assert np.all(q0>=lo-1e-9) and np.all(q0<=hi+1e-9)
    neutral=forward_kinematics(np.eye(4),graph,dict.fromkeys(names,0.),palm)
    endpoints={}
    for finger,terminal in [('index',1),('middle',1),('thumb',2)]:
        owner=f'{palm.rsplit("/",1)[0]}/{side}_hand_{finger}_{terminal}_link'
        vertices=np.concatenate([points for path,points in samples if path==owner])
        m=neutral[owner];world=vertices@m[:3,:3].T+m[:3,3];dist=np.linalg.norm(world,axis=1)
        # A fixed geometric distal marker, selected before seeing any task.
        marker=vertices[dist>=np.percentile(dist,95)].mean(0);endpoints[finger]=(owner,marker)
    def robot_markers(q):
        poses=forward_kinematics(np.eye(4),graph,dict(zip(names,q)),palm)
        points={finger:poses[owner][:3,:3]@point+poses[owner][:3,3] for finger,(owner,point) in endpoints.items()}
        return np.array([(points['index']+points['middle'])/2,points['thumb']])
    robot_anchor=robot_markers(q0);semantic=np.array(cal['semantic_robot_palm_calibration'][side]['robot_semantic_frame_columns'])
    assert np.allclose(semantic.T@semantic,np.eye(3)) and np.linalg.det(semantic)>0
    frames=observed_frames(source,side,True);ids=[names_human.index(n+side.title()) for n in ['Wrist','Hand','HandTip','Thumb']]
    usable=[];reasons_list=[];targets=[];errors=[];output=[];fits=[];anchor=None;anchor_key=None
    pair_indices=[(names.index(f'{side}_hand_index_{i}_joint'),names.index(f'{side}_hand_middle_{i}_joint')) for i in (0,1)]
    initial_differences=np.array([q0[i]-q0[j] for i,j in pair_indices])
    for k,t in enumerate(times):
        human,reasons=frames[k];reasons=list(reasons)
        if not np.all(source['source_tracking_states'][k,ids]==2):reasons.append('not_all_four_landmarks_tracked')
        wrist,hand,tip,thumb=xyz[k,ids]
        if not .035<np.linalg.norm(tip-wrist)<.25:reasons.append('handtip_length')
        valid=human is not None and not reasons
        if valid:
            local=np.array([tip-wrist,thumb-wrist])@human
            if anchor is None:anchor=local.copy();anchor_key=k
            target=robot_anchor+(local-anchor)@semantic.T # Fixed1m/m relative displacement, no clip/task fitted scale.
            if k and k!=anchor_key:
                span=6*float(t-times[k-1]);lower=np.maximum(lo,previous-span);upper=np.minimum(hi,previous+span)
                assert np.all(upper>lower)
                def residual(q):
                    synchrony=np.array([q[i]-q[j] for i,j in pair_indices])-initial_differences
                    return np.r_[((robot_markers(q)-target)*40).ravel(),.025*synchrony,.01*(q-previous)]
                fit=least_squares(residual,np.clip(previous,lower+1e-10,upper-1e-10),bounds=(lower,upper),max_nfev=60)
                previous=fit.x;fits.append(dict(frame=k,converged=bool(fit.success),nfev=int(fit.nfev)))
            error=np.linalg.norm(robot_markers(previous)-target,axis=1)
            errors.append(error);targets.append(target)
        else:errors.append([np.nan,np.nan]);targets.append(np.full((2,3),np.nan))
        usable.append(valid);reasons_list.append(reasons);output.append(previous.copy())
    output=np.array(output);errors=np.array(errors);mask=np.array(usable)
    assert np.array_equal(output[0],q0) and np.all(output>=lo-1e-8) and np.all(output<=hi+1e-8)
    rate=float(np.max(abs(np.diff(output,axis=0)/np.diff(times)[:,None])));assert rate<=6+1e-8
    for j,n in enumerate(names):values[n]=output[:,j].tolist()
    summary=lambda x:dict(median=float(np.median(x)),p95=float(np.percentile(x,95)),max=float(np.max(x))) if len(x) else None
    summaries[side]=dict(usable_native_keys=int(mask.sum()),missing_native_keys=int((~mask).sum()),initial_anchor_key=anchor_key,initial_grip_preserved=True,maximum_inferred_rate_rad_s=rate,target_residual_m={name:summary(errors[mask,j]) for j,name in enumerate(['long_finger_centroid','thumb_tip'])},nonconverged_fits=[x['frame'] for x in fits if not x['converged']],missing_policy='Hold last inferred reference; no missing source landmark is filled',calibration_scope='Relative landmark changes in tracked palm frame, anchored to inherited inferred initial grip; fixed1m/m scale',source_joint_angles_measured=False)
    private[side+'_usable']=mask;private[side+'_target_positions_palm_m']=np.array(targets);private[side+'_residual_m']=errors
    (a.output/f'{side}_private_observation_audit.json').write_text(json.dumps(dict(reasons=reasons_list,fit_records=fits),indent=2))
for n in values:
    if not any(n.startswith(side+'_') for side in selected):assert values[n]==[x[n] for x in parent]
record=dict(schema='inferred-dex3-native-times-v1',number=a.number,observed=False,source_motion_sha256=digest,original_timestamp_sha256=clocksha,times_seconds=times.tolist(),finger_positions_rad=values,inferred_finger_rate_limit_rad_s=6.,source_archive_modified=False,source_body_or_wrist_arrays_edited=False,parent_finger_adapter_sha256=sha(parentfile),relative_landmark_mapping=summaries,provenance='Explicit inferred robot finger angles from native tracked HandTip/Thumb relative changes; inherited initial grip is an inferred morphology calibration, not human joint-angle data',source_categories_edited=False,source_category_labels_used_as_joint_angle_commands=False,task_outcome_or_prop_trajectory_used=False,physical_success='NOT_VALIDATED',code_sha256=sha(Path(__file__)))
for key in ['dynamic_finger_hands','finger_drive_gain_units','finger_drive_stiffness','finger_drive_damping','finger_drive_preload_rad','articulated_physical_hand','authored_finger_contact_material']:
    if key in profile:record[key]=profile[key]
f=a.output/'finger_adapter.json';f.write_text(json.dumps(record,indent=2));actual,_=load_adapter(f,source,digest,a.number);assert actual[0]==parent[0]
shutil.copytree(scene,a.output/'scene')
assert all(sha(x)==sha(a.output/'scene'/x.relative_to(scene)) for x in scene_inputs)
np.savez_compressed(a.output/'private_source_landmark_targets.npz',target_times_seconds=times,**private)
assert all(sha(Path(f))==h for f,h in dependencies.items())
report=dict(number=a.number,status='SOURCE_RELATIVE_FINGERTIP_MORPHOLOGY_DIAGNOSTIC_REQUIRES_GEOMETRY_AND_PHYSICS',dependencies=dependencies,source_motion_sha256=digest,source_arrays_or_timestamps_modified=False,inferred_selected_finger_channels_changed=True,selected_sides=selected,initial_finger_references_unchanged=True,unselected_native_finger_references_unchanged=True,scene_files_byte_identical=True,source_body23_and_wrists_unchanged=True,source_joint_angles_observed=False,relative_mapping_summary=summaries,finger_adapter_sha256=sha(f),physical_success=False)
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='dependencies'},indent=2),flush=True)
