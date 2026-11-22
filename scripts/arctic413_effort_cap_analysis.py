"""Read-only413 torque-scale diagnosis and one fixed-force effort-limit proxy.
No measured motor torque exists in this trace. Algebraic PD saturation below
is an inference, not a reconstructed native solver drive impulse.
"""
from pathlib import Path
import argparse
import gzip
import io
import json
import hashlib
import numpy as np
import arctic_persona20_laptop_unload as source

S=source.S/'arctic_persona20_20261114'
OLD=S/'source413_cross_controls04'
PACKAGE_SHA='ade65f34f0546cdd6a5d6dc664ce009eadc09e9d665bea49532cb575b267b206'
TARGET_N=1.5


def normal_jacobian(axis,origin,point,direction):
    axis=np.asarray(axis,float);direction=np.asarray(direction,float)
    source.require(np.isfinite(np.r_[axis,direction,origin,point]).all(),'Finite geometry required')
    source.require(abs(np.linalg.norm(axis)-1)<1e-6 and abs(np.linalg.norm(direction)-1)<1e-6,'Unit directions required')
    return float(np.dot(np.cross(axis,np.asarray(point)-origin),direction))


def cap_from_samples(jacobians,gravity):
    j=np.asarray(jacobians,float);g=np.asarray(gravity,float)
    source.require(j.shape==g.shape==(32,) and np.isfinite(j).all() and np.isfinite(g).all(),'Fixed32 finite values required')
    cap=float(np.max(TARGET_N*np.abs(j)+np.abs(g)))
    source.require(0<cap<1.5,'One prospective torque cap must be strictly between0 and original1.5Nm; no clamp')
    return cap


def stats(v):
    a=np.asarray(v,float);return dict(minimum=float(a.min()),median=float(np.median(a)),maximum=float(a.max()))


def patch_forces(frame,patch):
    count=int(patch['count']);row,col=patch['object_row'],patch['hand_filter_column']
    source.require(int(frame['pair_contacts_count'][row][col])==count,'Contact count differs')
    start=int(frame['raw_contact_start_indices'][row][col]);lookup={int(n):i for i,n in enumerate(frame['raw_contact_buffer_indices'])}
    ids=[lookup[n]for n in range(start,start+count)]
    points=np.asarray([frame['raw_contact_points_m'][i]for i in ids],float).reshape((-1,3))
    normals=np.asarray([frame['raw_contact_normals'][i]for i in ids],float).reshape((-1,3))
    signed=np.asarray([frame['raw_contact_force_N'][i][0]for i in ids],float)
    object_forces=signed[:,None]*normals
    source.require(np.isfinite(np.r_[points.ravel(),object_forces.ravel()]).all(),'Nonfinite actual contacts')
    source.require(patch['force_vector_reference']=='force_on_object_in_world_axes','Unexpected force sign/frame')
    source.require(np.linalg.norm(object_forces.sum(0)-patch['force_vector_N'])<2e-5,'Raw normal-force sum does not reproduce retained patch')
    return points,-object_forces


def analyze(out):
    source.require(not out.exists(),'Fresh output only');out.mkdir(parents=True);refs=[]
    package=source.read(OLD/'package.json',refs,PACKAGE_SHA)
    worker,ik,base,audit,controls,loader,manifest,recorder=source.frozen_imports(package,out)
    controls.verify_package(OLD/'package.json',PACKAGE_SHA)
    from pxr import Usd,UsdPhysics
    candidate=Path(package['candidate']);spec=source.read(candidate/'g1_candidate.json',refs);model,_=ik.load_candidate(candidate)
    source.require(spec['number']==413,'Exact413 only');scene=candidate/spec['scene'];refs.append(source.artifact(scene));stage=Usd.Stage.Open(str(scene))
    ep=OLD/'native_controls_run01/positive_episode';verification=source.read(ep/'verification.json',refs);raw=(ep/'trace.jsonl.gz').read_bytes();rawref=source.artifact(ep/'trace.jsonl.gz');refs.append(rawref)
    source.require(hashlib.sha256(raw).hexdigest()==rawref['sha256']==verification['trace_sha256'],'Raw trace hash mismatch')
    with gzip.GzipFile(fileobj=io.BytesIO(raw))as stream:frames=[json.loads(line)for line in stream]
    source.require(len(frames)==verification['trace_frames']==960,'Full original04 trajectory required')
    tail=frames[-32:];source.require(all(r['phase']=='final_hold'and r['contact_measurements_valid']and not any(r['object_sleep_states'].values())for r in tail),'Original32 valid awake final rows required')
    job=source.read(Path(package['jobs']['positive'])/'job.json',refs)
    refs += [source.artifact(__file__),source.artifact(source.__file__),source.artifact(ik.__file__),*spec['asset_dependencies']]
    joints={j['name']:j for _,_,j,_ in model.order if j['name']in source.THUMB}
    subtrees={n:[b for b in model.bodies if any(j['name']==n and forward for j,forward in model.paths[b])]for n in source.THUMB}
    physcenes=[p for p in stage.Traverse()if p.IsA(UsdPhysics.Scene)];source.require(len(physcenes)==1,'One explicit physics scene required')
    physics=UsdPhysics.Scene(physcenes[0]);gravity=np.array(physics.GetGravityDirectionAttr().Get(),float);gravity=gravity/np.linalg.norm(gravity)*float(physics.GetGravityMagnitudeAttr().Get());source.require(np.isfinite(gravity).all(),'Finite explicit gravity required')
    masses={}
    for b in sorted({b for bodies in subtrees.values()for b in bodies}):
        prim=stage.GetPrimAtPath(b);mass=float(UsdPhysics.MassAPI(prim).GetMassAttr().Get());source.require(mass>0,'Explicit positive native mass required')
        disabled=bool(prim.GetAttribute('physxRigidBody:disableGravity').Get());source.require(b in tail[0]['bodies'],'No measured descendantCOM')
        masses[b]=dict(mass_kg=mass,gravity_disabled=disabled)
    drives={}
    for n in source.THUMB:
        prim=stage.GetPrimAtPath(spec['joints'][n]['path']);get=lambda a:prim.GetAttribute('drive:angular:physics:'+a).Get()
        source.require(get('type')=='force' and get('maxForce')==1.5,'Original force-type torque limit required')
        source.require(get('targetVelocity') in (None,0,0.),'Nonzero drive velocity target requires a different analysis')
        drives[n]=dict(type='force',usd_stiffness=float(get('stiffness')),usd_damping=float(get('damping')),original_max_force_Nm=float(get('maxForce')),K_Nm_per_rad=float(get('stiffness'))*180/np.pi,D_Nm_s_per_rad=float(get('damping'))*180/np.pi,velocity_target_rad_s=0.)
    thumb=spec['hand_links']['right']['right_thumb_elastomer'];dp=spec['hand_links']['right']['right_thumb_DP'];bottom=spec['object_bodies'][0]
    details={n:[]for n in source.THUMB}
    for r in tail:
        patch=r['explicit_hand_body_other_part_contact_patches'][bottom][thumb];points,forces=patch_forces(r,patch);fvector=forces.sum(0);fn=float(np.linalg.norm(fvector));source.require(fn>0,'Real nonzero skin contact required')
        weights=np.linalg.norm(forces,axis=1);point=np.average(points,axis=0,weights=weights);direction=fvector/fn
        # Common normal field must hold for the declared one-point normal Jacobian.
        source.require(np.max(np.linalg.norm(forces/np.maximum(weights[:,None],1e-300)-direction,axis=1)[weights>1e-10])<1e-5,'Nonparallel force vectors require a distributed wrench model')
        dp_patch=r['explicit_hand_body_other_part_contact_patches'][bottom][dp];dp_points,dp_forces=patch_forces(r,dp_patch)
        q=dict(zip(r['joint_names'],r['joint_positions']));targets=dict(zip(r['joint_names'],r['joint_targets_rad']))
        for n,joint in joints.items():
            b0,b1=joint['body0'],joint['body1'];axisframe=source.pose(r['bodies'][b0])@joint['frame0'];axis=axisframe[:3,:3]@ik.AXES[joint['axis']];origin=axisframe[:3,3]
            qdot=float(axis@(np.array(r['bodies'][b1]['velocity'][3:])-r['bodies'][b0]['velocity'][3:]))
            jn=normal_jacobian(axis,origin,point,direction)
            grav=0.
            for b in subtrees[n]:
                m=masses[b]
                if not m['gravity_disabled']:grav+=float(axis@np.cross(np.array(r['bodies'][b]['center_of_mass_world_m'])-origin,m['mass_kg']*gravity))
            d=drives[n];pd=d['K_Nm_per_rad']*(targets[n]-q[n])-d['D_Nm_s_per_rad']*qdot
            torque=lambda ps,fs:float(sum(axis@np.cross(p-origin,f)for p,f in zip(ps,fs)))
            skin_moment=torque(points,forces);dp_moment=torque(dp_points,dp_forces)
            source.require(abs(skin_moment-jn*fn)<2e-5,'Jnormal torque does not reproduce raw normal-contact moment')
            details[n].append(dict(t=r['t'],axis_world=axis.tolist(),origin_world_m=origin.tolist(),normal_contact_center_world_m=point.tolist(),force_on_hand_direction=direction.tolist(),actual_q_rad=q[n],target_q_rad=targets[n],inferred_relative_twist_qdot_rad_s=qdot,algebraic_PD_Nm=pd,algebraic_PD_exceeds_original_cap=abs(pd)>1.5,actual_drive_torque_Nm=None,actual_drive_saturation='UNKNOWN_NOT_RECORDED',normal_jacobian_m_per_rad=jn,target_normal_torque_Nm=TARGET_N*abs(jn),native_descendant_gravity_Nm=grav,skin_BASE_normal_contact_moment_Nm=skin_moment,DP_BASE_normal_contact_moment_Nm=dp_moment,actual_skin_normal_force_N=fn,raw_upper_limit_margin_rad=model.limits[n][1]-q[n],raw_lower_limit_margin_rad=q[n]-model.limits[n][0]))
    caps={};summaries={}
    for n,values in details.items():
        caps[n]=cap_from_samples([x['normal_jacobian_m_per_rad']for x in values],[x['native_descendant_gravity_Nm']for x in values]);summaries[n]=dict(drive=drives[n],descendant_bodies=subtrees[n],inferred_PD_cap_exceed_count=sum(x['algebraic_PD_exceeds_original_cap']for x in values),actual_torque_and_actual_saturation='UNKNOWN',proposed_max_force_Nm=caps[n],**{k:stats([r[k]for r in values])for k in ['normal_jacobian_m_per_rad','native_descendant_gravity_Nm','algebraic_PD_Nm','inferred_relative_twist_qdot_rad_s','skin_BASE_normal_contact_moment_Nm','DP_BASE_normal_contact_moment_Nm','raw_upper_limit_margin_rad']})
    for ref in refs:source.verify(ref)
    source.write(out/'per_frame_analysis.json',details)
    rule='For each of the original five thumb revolute joints, cap_Nm = max over the unchanged original04 final32 rows of (1.5N * abs(J_normal_m_per_rad) + abs(sum native descendant gravity moment_Nm)). J uses actual native joint frames and actual BASE-skin force-weighted normal-contact center. One fixed envelope; no factor fit, clamp, subset selection or parameter search.'
    report=dict(schema='arctic413.fixed_1p5N_effort_scale_analysis/1',source=413,status='CPU_ENGINEERING_CANDIDATE_NOT_NATIVE_QUALIFICATION',engineering_setpoint_N=TARGET_N,proposed_max_force_Nm=caps,original_package=source.artifact(OLD/'package.json'),rule=rule,window=dict(rows=32,first_t=tail[0]['t'],last_t=tail[-1]['t'],selection='Original complete final32; no trimming'),gravity_world_m_s2=gravity.tolist(),mass_properties=masses,joints=summaries,actual_motor_torque_observability='UNKNOWN: original trace has no measured drive torque/effort channel',algebraic_PD_interpretation='A continuous PD expression using original USD-to-radian gains and same-frame body relative angular velocity. PhysX implicit contact/stop solver may differ; exceedance is not proof of actual drive saturation.',original_task=verification['strict_task_outcome'],original_physical=verification['physical_quality']['status'],criteria_changed=False,new_models=0,new_simulations=0,per_frame=source.artifact(out/'per_frame_analysis.json'),inputs=refs,limitations=['This limits actuator effort, not contact force directly. Coupled constraints, other joints, multiple contacts and hard stops can sustain forces beyond the normal-force proxy.', 'IP command is at its original upper limit; raw upper-limit margin is reported. Joint-stop reaction is not limited by the drive maxForce, so reducing IP effort may not reduce every contact load. Limits stay unchanged.', 'Only BASE-skin normal force sets the1.5N proxy. Actual BASE-DP moments are reported separately and never counted toward qualified skin force.', 'The gravity term is the magnitude of the summed native descendant gravity moment at each actual pose. It is not identified contact stiffness or an added arbitrary safety factor.', 'Contact normals, force-weighted centers and moment arms may change after lowering effort. Original geometry/path/targets do not certify new dynamic tracking.', 'Inferred qdot comes from recorded same-frame world angular velocities; no pose finite-difference substitution or original slip rescoring.', 'No actual drive torque channel exists. Actual cap saturation remains UNKNOWN even where the algebraic PD proxy exceeds1.5Nm.', 'This new controller version requires its own original-checker P/F/F. No model/persona/task outcome is inherited.'])
    source.write(out/'analysis.json',report);print(json.dumps(dict(caps=caps,joints=summaries,analysis=source.artifact(out/'analysis.json')),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();analyze(a.out.resolve())
