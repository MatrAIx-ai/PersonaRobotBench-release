#!/usr/bin/env python3
"""Derived knife contact geometry and bounded component diagnostics.

Nothing written by this script is a released annotation or task-success label.
Original RGB reconstruction, hands and motion remain immutable/hash-bound.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time
import sys
import xml.etree.ElementTree as ET
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(name, '4')
import numpy as np
import trimesh


def bounded_vector(x, radius):
    """Smooth map into an open Euclidean ball, including zero without division."""
    x=np.asarray(x,float)
    return radius*x/np.sqrt(1+np.dot(x,x))


def total_pose_budget_gate(translation_delta_m,rotation_delta_deg):
    return bool(np.isfinite([translation_delta_m,rotation_delta_deg]).all()
                and 0<=translation_delta_m<=.080+1e-10 and 0<=rotation_delta_deg<=45.+1e-8)


def build_component(replay, collision_report, palm_pos, palm_quat_wxyz, names,
                    joints, *, object_pos=None, object_quat=None, hands=True, free=True, visual_geometry_only=False):
    """Original hand inertias/effort limits; knife physics is explicitly authored."""
    import mujoco
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from diagnostic_fixed_wrist_grasp import prepare_urdf, honor_urdf_inertial_frames, add_limited_pd
    spec=mujoco.MjSpec(); spec.modelname='actionsense_derived_grip_component'
    spec.compiler.fusestatic=False; spec.compiler.inertiafromgeom=0
    spec.option.timestep=.0005; spec.option.gravity=[0,0,-9.81]
    spec.option.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.iterations=100; spec.option.tolerance=1e-10
    objref=collision_report['derived_urdf']; objpath=Path(objref['path'])
    allowed_status='VISUAL_ALIGNMENT_PROXY_ONLY' if visual_geometry_only else 'PASS_DERIVED_COLLISION_GEOMETRY'
    if visual_geometry_only and free:raise ValueError('Unvalidated geometry cannot enter free-object dynamics')
    if sha(objpath)!=objref['sha256'] or collision_report['status']!=allowed_status:
        raise ValueError('Require hash-bound passing collision approximation')
    for part in collision_report['parts']:
        if sha(part['path'])!=part['sha256']: raise ValueError('Changed collision mesh')
    tree,root=prepare_urdf(objpath,floating=free)
    child=mujoco.MjSpec.from_string(ET.tostring(tree,encoding='unicode'))
    honor_urdf_inertial_frames(child,tree)
    for i,g in enumerate(child.geoms):
        g.name=f'object_geom_{i}'
        if g.contype or g.conaffinity:
            g.contype=2;g.conaffinity=1;g.friction=[1.,.005,.0001]
    spec.worldbody.add_frame(name='object_frame').attach_body(child.body(root),prefix='')
    efforts=[];limits=[]
    if hands:
        ref=replay['urdfs']['right'];path=Path(ref['path'])
        if sha(path)!=ref['sha256']:raise ValueError('Changed original hand URDF')
        hand,handroot=prepare_urdf(path)
        child=mujoco.MjSpec.from_string(ET.tostring(hand,encoding='unicode'))
        honor_urdf_inertial_frames(child,hand)
        for i,g in enumerate(child.geoms):
            g.name=f'right_geom_{i}'
            if g.contype or g.conaffinity:g.contype=1;g.conaffinity=2;g.friction=[1.,.005,.0001]
        if visual_geometry_only:
            child.body(handroot).add_freejoint(name='hand_geometric_pose')
            spec.worldbody.add_frame(name='hand_geometric_frame').attach_body(child.body(handroot),prefix='')
        else:
            fixed=spec.worldbody.add_frame(name='right_fixed_wrist',pos=palm_pos,quat=palm_quat_wxyz)
            spec.attach(child,prefix='',frame=fixed)
        movable={j.get('name'):j for j in hand.findall('joint') if j.get('type')!='fixed'}
        if set(names)!=set(movable) or len(names)!=22:raise ValueError('Wrong named finger joint map')
        for name in names:
            limit=movable[name].find('limit');lo,hi,e=(float(limit.get(k)) for k in ('lower','upper','effort'))
            efforts.append(e);limits.append([lo,hi]);add_limited_pd(spec,name,5.,.1,e,lo,hi)
    model=spec.compile();data=mujoco.MjData(model)
    qa=np.array([int(model.joint(n).qposadr[0]) for n in names],int) if hands else np.array([],int)
    if hands:data.qpos[qa]=joints;data.ctrl[:]=joints
    if visual_geometry_only:
        a=int(model.joint('hand_geometric_pose').qposadr[0]);data.qpos[a:a+3]=palm_pos;data.qpos[a+3:a+7]=palm_quat_wxyz
    if free:
        a=int(model.joint('object_free').qposadr[0])
        data.qpos[a:a+3]=np.zeros(3) if object_pos is None else object_pos
        data.qpos[a+3:a+7]=[1,0,0,0] if object_quat is None else object_quat
    mujoco.mj_forward(model,data)
    if model.neq or model.nmocap:raise ValueError('No weld/equality/mocap constraints permitted')
    return spec,model,data,qa,np.asarray(limits),np.asarray(efforts)


def static_fit(args):
    """One bounded estimated grip, separate from any released human annotation."""
    import mujoco
    from scipy.spatial.transform import Rotation
    from scipy.optimize import least_squares
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    report={'status':'RUNNING','primary_metric':'NOT_EVALUATED','physics_executed':False}
    started=time.monotonic()
    try:
        replay=json.loads(args.replay.read_text());collision_report=json.loads(args.collision.read_text())
        visual_only=collision_report['status']=='FAIL_COLLISION_GEOMETRY_GATE'
        if visual_only:
            # These bounded-distance proxies are ONLY for visual alignment. Their
            # failed volume test is retained and strictly forbids dynamic claims.
            proxy=ET.parse(collision_report['original_urdf']['path']).getroot()
            link=proxy.find('link');link.find('visual/geometry/mesh').set('filename',collision_report['source_mesh']['path'])
            for i,part in enumerate(collision_report['parts']):
                node=ET.SubElement(link,'collision',name=f'visual_proxy_{i}')
                ET.SubElement(ET.SubElement(node,'geometry'),'mesh',filename=part['path'],scale='1 1 1')
            path=out/'knife_visual_alignment_proxy.urdf';ET.ElementTree(proxy).write(path,encoding='utf-8',xml_declaration=True)
            collision_report=copy.deepcopy(collision_report)
            collision_report['status']='VISUAL_ALIGNMENT_PROXY_ONLY';collision_report['derived_urdf']=artifact(path)
        native=np.load(args.hand_motion,allow_pickle=False);f=args.frame
        names=native['right_finger_joint_names'].tolist();raw=native['right_qpos_xyzw'][f]
        obj=native['object_root_qpos_xyzw'][f]
        ro=Rotation.from_quat(obj[3:7]);rh=Rotation.from_quat(raw[3:7]);relative=ro.inv()*rh
        source_pos=ro.inv().apply(raw[:3]-obj[:3]);source_joints=raw[7:].copy()
        native_joints=source_joints.copy();native_relative=relative
        spec,m,d,qa,limits,efforts=build_component(replay,collision_report,source_pos,
            relative.as_quat(scalar_first=True),names,source_joints,free=False,visual_geometry_only=visual_only)
        rootid=m.body('right_hand_C_MC').id
        rootqa=int(m.joint('hand_geometric_pose').qposadr[0]) if visual_only else None
        groups=['thumb','index','middle','ring']
        fingertips=[m.body(f'right_{g}_fingertip').id for g in groups]
        # Translate the observed retargeted grip centroid to the reviewed handle;
        # this is an explicit derived robot alignment, never a source measurement.
        handle_center=np.array([0.,0.,-.080])
        seedpos=source_pos+handle_center-d.xpos[fingertips].mean(axis=0)
        if args.axis_seed:
            mcps=[m.body(f'right_{g}_PP').id for g in ['index','middle','ring','pinky']]
            across=d.xpos[mcps[0]]-d.xpos[mcps[-1]];across/=np.linalg.norm(across)
            length=d.xpos[mcps].mean(axis=0)-d.xpos[rootid];length-=across*np.dot(across,length);length/=np.linalg.norm(length)
            normal=np.cross(across,length)
            # Map genuine URDF finger-row axis to knife longitudinal handle axis.
            align=np.column_stack(([0,0,1],[1,0,0],[0,1,0]))@np.column_stack((across,length,normal)).T
            relative=Rotation.from_matrix(align)*relative
            offset=align@(d.xpos[mcps].mean(axis=0)-d.xpos[rootid])
            seedpos=np.array([.015,-.025,-.079])-offset
            for i,name in enumerate(names):
                if any(f'right_{g}_' in name for g in ['index','middle','ring','pinky']):
                    if name.endswith('MCP_FE'):source_joints[i]=1.0
                    elif name.endswith('PIP'):source_joints[i]=1.2
                    elif name.endswith('DIP'):source_joints[i]=.8
        if args.source_bounded:
            if args.axis_seed:raise ValueError('Source-bounded trial cannot use a displaced/reoriented seed')
            seedpos=source_pos.copy();relative=native_relative
        object_geoms=[i for i in range(m.ngeom) if m.geom_bodyid[i]==m.body('knife').id and m.geom_contype[i]]
        hand_geoms=[i for i in range(m.ngeom) if m.geom_bodyid[i]!=m.body('knife').id and m.geom_contype[i]]
        # Handle-only collider subsets have no vertices beyond reviewed z=-.04.
        handle_geoms=[]
        for g in object_geoms:
            meshid=int(m.geom_dataid[g]);a=m.mesh_vertadr[meshid];n=m.mesh_vertnum[meshid]
            vertices=m.mesh_vert[a:a+n] @ d.geom_xmat[g].reshape(3,3).T + d.geom_xpos[g]
            if vertices[:,2].max()<=-.040+1e-5:handle_geoms.append(g)
        if not handle_geoms:raise ValueError('No collision pieces wholly inside reviewed handle region')
        group_geoms={g:[i for i in hand_geoms if m.body(int(m.geom_bodyid[i])).name in
            (f'right_{g}_DP',f'right_{g}_elastomer')] for g in groups}
        pairs={tuple(sorted((a,b))):i for i,(a,b) in enumerate((a,b) for a in object_geoms for b in hand_geoms)}
        original_mesh=trimesh.load(collision_report['source_mesh']['path'],force='mesh',process=True)
        # Actual outer mesh surface targets, not an arbitrary handle thickness.
        outer=max(original_mesh.split(only_watertight=False),key=lambda x:x.volume)
        tip_targets=[]
        for i,z in enumerate([-.052,-.050,-.072,-.094]):
            candidates=outer.vertices[abs(outer.vertices[:,2]-z)<.0015]
            if not len(candidates):raise ValueError('No source handle surface at contact station')
            vertex=candidates[np.argmin(candidates[:,1]) if i==0 else np.argmax(candidates[:,1])].copy()
            vertex[1]+=-.0005 if i==0 else .0005;tip_targets.append(vertex)
        tip_targets=np.asarray(tip_targets)
        source_joints=np.clip(source_joints,limits[:,0],limits[:,1])
        x0=np.r_[np.zeros(6),source_joints];lo=np.r_[[-.08]*3,[-.8]*3,limits[:,0]]
        hi=np.r_[[.08]*3,[.8]*3,limits[:,1]]
        if args.source_bounded:lo[:6]=-10.;hi[:6]=10.
        calls=0;last={}
        def evaluate(x):
            nonlocal calls
            calls+=1
            if calls>4500:raise RuntimeError('Bounded geometry evaluation budget exhausted')
            dp=bounded_vector(x[:3],.08) if args.source_bounded else x[:3]
            dr=bounded_vector(x[3:6],np.pi/4) if args.source_bounded else x[3:6]
            p=seedpos+dp;r=(Rotation.from_rotvec(dr)*relative).as_quat(scalar_first=True)
            if visual_only:d.qpos[rootqa:rootqa+3]=p;d.qpos[rootqa+3:rootqa+7]=r
            else:m.body_pos[rootid]=p;m.body_quat[rootid]=r
            d.qpos[qa]=x[6:];mujoco.mj_forward(m,d)
            residual=np.zeros(len(pairs)+4+12+28)
            depth=0.
            for c in d.contact:
                key=tuple(sorted((int(c.geom1),int(c.geom2))))
                if key in pairs:
                    penetration=max(0.,-float(c.dist));depth=max(depth,penetration)
                    residual[pairs[key]]=max(residual[pairs[key]],penetration*2000.)
            witnesses=[];distances=[]
            for gi,g in enumerate(groups):
                best=(1.,None)
                for hg in group_geoms[g]:
                    for og in handle_geoms:
                        segment=np.zeros(6);dist=mujoco.mj_geomDistance(m,d,hg,og,1.,segment)
                        if dist<best[0]:best=(dist,segment.copy())
                dist,segment=best;distances.append(float(dist));witnesses.append(segment)
                residual[len(pairs)+gi]=(dist-.0001)*(1. if args.axis_seed or args.source_bounded else 150.)
                # Keep each distal contact on the graspable handle length.
                point=d.xpos[fingertips[gi]]
                residual[len(pairs)+4+3*gi:len(pairs)+7+3*gi]=(point-tip_targets[gi])*150. if args.axis_seed or args.source_bounded else [
                    max(0.,abs(point[0])-.025)*30.,max(0.,abs(point[1])-.025)*30.,
                    (max(0.,point[2]+.040)+min(0.,point[2]+.119))*100.]
            residual[-28:]=np.r_[dp*.1,dr*.005,(x[6:]-source_joints)*.002]
            last.update(depth=depth,distances=distances,witnesses=witnesses)
            return residual
        initial=evaluate(x0);initial_depth=last['depth']
        def jacobian(x):
            base=evaluate(x).copy();jac=np.zeros((len(base),len(x)))
            for i in range(len(x)):
                delta=1e-5 if i<3 else 1e-4
                change=delta if x[i]+delta<=hi[i] else -delta
                y=x.copy();y[i]+=change;jac[:,i]=(evaluate(y)-base)/change
            return jac
        result=least_squares(evaluate,x0,jac=jacobian,bounds=(lo,hi),max_nfev=120,ftol=1e-7,xtol=1e-7,gtol=1e-7)
        evaluate(result.x)
        rotation=Rotation.from_quat(d.xquat[rootid],scalar_first=True)
        pos=d.xpos[rootid].copy();q=result.x[6:]
        translation_delta=float(np.linalg.norm(pos-source_pos))
        rotation_delta=float(np.degrees((rotation*native_relative.inv()).magnitude()))
        budget_gate=total_pose_budget_gate(translation_delta,rotation_delta)
        gate=bool(last['depth']<=.0001 and max(abs(x) for x in last['distances'])<=.002 and budget_gate)
        pose=out/'derived_grip.npz'
        np.savez_compressed(pose,right_palm_position_object_m=pos,right_palm_quaternion_object_wxyz=rotation.as_quat(scalar_first=True),
            right_finger_joint_names=np.asarray(names),right_finger_joints_rad=q,
            source_right_palm_position_object_m=source_pos,source_right_finger_joints_rad=native_joints)
        report.update(status=('PASS_VISUAL_ALIGNMENT_PROXY_GATE_PHYSICS_BLOCKED' if visual_only else 'PASS_INITIAL_CONTACT_GATE_PENDING_DYNAMICS') if gate else 'FAIL_INITIAL_CONTACT_GATE',
            dataset='actionsense',sample_id='S00_split2_label008',user_id='S00',source_frame_index=f,
            source_artifacts=[artifact(args.replay),artifact(args.collision),artifact(args.hand_motion)],
            pose=artifact(pose),collision_evidence=artifact(args.collision),hand_motion=artifact(args.hand_motion),
            constraints={'max_pose_seed_translation_delta_per_axis_m':.08,'max_rotation_vector_component_rad':.8,
                'max_total_source_relative_translation_m':.08,'max_total_source_relative_rotation_deg':45.,
                'direct_source_bounded_parameterization':bool(args.source_bounded),
                'finger_joint_budget':'full original URDF position limits; derived robot grasp, not source annotation','max_function_evaluations':120,'max_total_evaluations':4500,
                'max_initial_penetration_m':.0001,'max_distal_handle_gap_m':.002,
                'object_pose_changed':False,'original_URDF_joint_and_effort_limits':True},
            initial_seed_penetration_m=initial_depth,final_penetration_m=last['depth'],
            distal_handle_signed_distances_m=dict(zip(groups,last['distances'])),
            right_palm_source_translation_delta_m=translation_delta,
            right_palm_source_rotation_delta_deg=rotation_delta,total_source_pose_budget_gate='PASS' if budget_gate else 'FAIL',
            maximum_finger_source_delta_rad=float(np.max(np.abs(q-native_joints))),
            estimated_grip_kind='MCP across-finger axis aligned to handle Z; authored wrap target points; no released contact supervision' if args.axis_seed else 'source-oriented near-handle optimization',
            derived_fingertip_targets_on_outer_source_mesh_m=tip_targets.tolist(),
            optimization={'success':bool(result.success),'message':result.message,'nfev':result.nfev,'total_evaluations':calls},
            physics_blocked_reason='Collision proxy failed original-volume gate; no dynamics executed.' if visual_only else None,
            limitations=['Derived robot grip constraint, not released human pose/contact annotation.',
                'Single-frame geometric contact cannot establish stable grasp or cutting.',
                'Fixed wrist physics is only a component diagnostic under authored object parameters.'])
    except Exception as exc:
        report.update(status='FAIL',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        report['wall_seconds']=time.monotonic()-started;save(out/'contact_evidence.json',report)
    return 0 if report['status'].startswith('PASS') else 1


def physics(args):
    import mujoco
    from scipy.spatial.transform import Rotation
    from diagnostic_fixed_wrist_grasp import contact_forces,gravity_control_gate
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    report={'status':'RUNNING','primary_metric':'NOT_EVALUATED','conditions':{}}
    started=time.monotonic()
    try:
        fit=json.loads(args.fit.read_text())
        if fit['status']!='PASS_INITIAL_CONTACT_GATE_PENDING_DYNAMICS':
            raise ValueError('Dynamics requires strict passing initial contact geometry gate')
        for ref in fit['source_artifacts']+[fit['pose']]:
            if sha(ref['path'])!=ref['sha256']:raise ValueError('Changed bound fit source')
        replay=json.loads(Path(fit['source_artifacts'][0]['path']).read_text())
        collision_report=json.loads(Path(fit['collision_evidence']['path']).read_text())
        native=np.load(fit['hand_motion']['path'],allow_pickle=False);pose=np.load(fit['pose']['path'],allow_pickle=False)
        names=pose['right_finger_joint_names'].tolist();joints=pose['right_finger_joints_rad']
        obj=native['object_root_qpos_xyzw'][fit['source_frame_index']];ro=Rotation.from_quat(obj[3:])
        pos=obj[:3]+ro.apply(pose['right_palm_position_object_m'])
        rot=ro*Rotation.from_quat(pose['right_palm_quaternion_object_wxyz'],scalar_first=True)
        for condition in ('hold','open','no_hands','controller_no_contact'):
            spec,m,d,qa,limits,efforts=build_component(replay,collision_report,pos,rot.as_quat(scalar_first=True),names,joints,
                object_pos=obj[:3],object_quat=ro.as_quat(scalar_first=True),hands=condition!='no_hands',free=True)
            if m.nq!=(7 if condition=='no_hands' else 29):raise ValueError('Unexpected fixed-wrist/free-knife model DOFs')
            objid=m.body('knife').id;objids={objid}
            hands={'left':set(),'right':{i for i in range(1,m.nbody) if i!=objid}}
            target=np.clip(np.zeros(22),limits[:,0],limits[:,1]) if condition=='open' else joints
            if condition=='controller_no_contact':
                m.opt.gravity[:]=0
                for i in range(m.ngeom):m.geom_contype[i]=0;m.geom_conaffinity[i]=0
                d.qpos[qa]=np.clip(joints+.02,limits[:,0],limits[:,1]);d.ctrl[:]=joints
            # Save a reloadable derived model, removing only empty anonymous defaults.
            xml=out/f'{condition}.xml';spec.to_file(str(xml));tree=ET.parse(xml)
            for parent in tree.iter():
                for child in list(parent):
                    if child.tag=='default' and len(child)==0 and not child.attrib:parent.remove(child)
            tree.write(xml,encoding='utf-8',xml_declaration=True);reload=mujoco.MjModel.from_xml_path(str(xml))
            if reload.nq!=m.nq or reload.nu!=m.nu or reload.neq:raise ValueError('Exported component model changed structure')
            mujoco.mj_forward(m,d)
            initial_com=d.xipos[objid].copy();initial_rotation=Rotation.from_quat(d.xquat[objid],scalar_first=True)
            initial_depth=contact_forces(m,d,objids,hands)[3]
            if initial_depth>.0001:raise ValueError('World-transformed initial pose failed penetration gate')
            initial_error=float(np.sqrt(np.mean((d.qpos[qa]-joints)**2))) if len(qa) else 0.
            max_error=initial_error;max_fraction=0.;max_depth=initial_depth;contact_steps=0;records=[]
            for k in range(2000):
                if len(qa):d.ctrl[:]=target
                mujoco.mj_step(m,d);mujoco.mj_forward(m,d)
                if not np.isfinite(d.qpos).all() or abs(d.time-(k+1)*.0005)>1e-8:raise ValueError('Dynamics unstable/reset')
                counts,normal,force,depth=contact_forces(m,d,objids,hands)
                contact_steps+=int(counts['right']>0);max_depth=max(max_depth,depth)
                error=float(np.sqrt(np.mean((d.qpos[qa]-target)**2))) if len(qa) else 0.
                max_error=max(max_error,error)
                fraction=float(np.max(np.abs(d.actuator_force)/efforts)) if len(qa) else 0.
                max_fraction=max(max_fraction,fraction)
                if k%10==0 or k==1999:records.append([d.time,*d.xipos[objid],counts['right'],normal['right'],force,depth,error,fraction])
            if any(w.number for w in d.warning) or max_fraction>1+1e-8:raise ValueError('Dynamics warning/effort limit exceeded')
            path=out/f'{condition}_trajectory.npz';np.savez_compressed(path,records=records,final_qpos=d.qpos.copy())
            delta=d.xipos[objid]-initial_com
            result={'status':'COMPLETED_COMPONENT_DIAGNOSTIC','object_com_downward_displacement_m':float(-delta[2]),
                'object_com_drift_norm_m':float(np.linalg.norm(delta)),'object_rotation_delta_rad':float((initial_rotation.inv()*Rotation.from_quat(d.xquat[objid],scalar_first=True)).magnitude()),
                'object_com_initial_m':initial_com.tolist(),'contact_steps':contact_steps,'final_normal_force_N':normal['right'],
                'final_contact_count':counts['right'],'initial_penetration_m':initial_depth,'max_penetration_m':max_depth,
                'initial_joint_rms_error_rad':initial_error,'max_joint_rms_error_rad':max_error,'final_joint_rms_error_rad':error,
                'max_actuator_effort_fraction':max_fraction,'trajectory':artifact(path),'reloadable_model':artifact(xml),
                'simulated_seconds':float(d.time),'timestep_seconds':.0005,'source_object_initialized_once':True,
                'object_pose_following':False,'object_welded':False,'wrists_fixed':condition!='no_hands'}
            report['conditions'][condition]=result;save(out/'physics_evidence.json',report)
        hold=report['conditions']['hold'];opened=report['conditions']['open'];none=report['conditions']['no_hands'];control=report['conditions']['controller_no_contact']
        gravity=gravity_control_gate(none,[0,0,-9.81],1.,.0005)
        controller_ok=(control['final_joint_rms_error_rad']<=.002 and control['max_joint_rms_error_rad']<=control['initial_joint_rms_error_rad']*1.1 and control['contact_steps']==0)
        gates={'hold_drift_under_20mm':hold['object_com_drift_norm_m']<=.02,
            'hold_rotation_under_15deg':hold['object_rotation_delta_rad']<=np.radians(15),
            'hold_has_final_contact':hold['final_normal_force_N']>1e-5,
            'hold_penetration_under_1mm':hold['max_penetration_m']<=.001,
            'open_releases_more_than_100mm':opened['object_com_downward_displacement_m']>.1,
            'gravity_control':gravity['status']=='PASS','controller_stability':controller_ok}
        report.update(status='PASS_AUTHORED_FIXED_WRIST_COMPONENT_DIAGNOSTIC' if all(gates.values()) else 'FAIL_COMPONENT_GRASP_DIAGNOSTIC',
            gates=gates,gravity_control=gravity,fit=artifact(args.fit),assumptions=collision_report['assumptions'],
            limitations=['Single derived frame with externally fixed wrist, no humanoid or Isaac dynamics.',
                'Authored knife mass/friction and predicted hidden geometry; not a measured physical object.',
                'No cutting, cucumber, counter, full trajectory or personalized goal-state task success tested.'])
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(7,4))
        for condition in ('hold','open','no_hands'):
            c=report['conditions'][condition];a=np.load(c['trajectory']['path'])['records']
            ax.plot(a[:,0],c['object_com_initial_m'][2]-a[:,3],label=condition)
        ax.set(xlabel='Time (s)',ylabel='Knife COM downward displacement (m)',title='Fixed wrist component diagnostic — authored physics');ax.legend();fig.tight_layout()
        fig.savefig(out/'drop_comparison.png',dpi=140);plt.close(fig)
    except Exception as exc:
        report.update(status='FAIL',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        report['wall_seconds']=time.monotonic()-started;save(out/'physics_evidence.json',report)
    return 0 if report['status'].startswith('PASS') else 1


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def artifact(path):
    path = Path(path).resolve(strict=True)
    return {'path': str(path), 'sha256': sha(path)}


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def geometry_gate(volume_ratio, sampled_added_m):
    return bool(np.isfinite([volume_ratio, sampled_added_m]).all()
                and .97 <= volume_ratio <= 1.08 and 0 <= sampled_added_m <= .003)


def authored_inertia(mesh, mass):
    """Uniform-density inertia is explicitly an assumption, not source physics."""
    if not mesh.is_watertight or not mesh.is_winding_consistent or mesh.volume <= 0:
        raise ValueError('Source mesh must already have positive watertight volume')
    if not np.isfinite(mass) or not .01 <= mass <= 1.:
        raise ValueError('Bounded authored mass must be 0.01..1kg')
    inertia = mesh.moment_inertia * (mass/mesh.volume)
    if np.linalg.eigvalsh(inertia).min() <= 0:
        raise ValueError('Invalid derived inertia')
    return mesh.center_mass.copy(), inertia


def collision(args):
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    report = {'status': 'RUNNING', 'primary_metric': 'NOT_EVALUATED',
              'dataset': 'actionsense', 'sample_id': 'S00_split2_label008', 'user_id': 'S00',
              'source_modified': False, 'parts': [], 'source_artifacts': []}
    started = time.monotonic()
    try:
        replay = json.loads(args.replay.read_text())
        if (replay.get('source_dataset'), replay.get('sample_id'), replay.get('user_id')) != (
                'actionsense', 'S00_split2_label008', 'S00'):
            raise ValueError('This reviewed handle region applies only to exact S00 sample')
        ref = replay['urdfs']['object']; urdf = Path(ref['path']).resolve(strict=True)
        if sha(urdf) != ref['sha256']:
            raise ValueError('Source URDF hash mismatch')
        tree = ET.parse(urdf).getroot(); links = tree.findall('link')
        if len(links) != 1 or links[0].find('collision') is not None or links[0].find('inertial') is not None:
            raise ValueError('Expected reviewed visual-only rigid knife source')
        visual = links[0].find('visual'); node = visual.find('geometry/mesh')
        meshpath = (urdf.parent/node.get('filename')).resolve(strict=True)
        scale = np.fromstring(node.get('scale', '1 1 1'), sep=' ')
        if not np.array_equal(scale, np.ones(3)) or visual.find('origin') is not None:
            raise ValueError('Unexpected source visual transform')
        mesh = trimesh.load(meshpath, force='mesh', process=True)
        center, inertia = authored_inertia(mesh, args.mass_kg)
        report['source_artifacts'] = [artifact(args.replay), artifact(urdf), artifact(meshpath),
                                      artifact(args.source_video), artifact(args.source_frame)]
        report.update(source_volume_m3=float(mesh.volume), source_bounds_m=mesh.bounds.tolist(),
            source_watertight=bool(mesh.is_watertight), single_hull_volume_ratio=float(mesh.convex_hull.volume/mesh.volume),
            accepted_replay=artifact(args.replay), original_urdf=artifact(urdf), source_mesh=artifact(meshpath),
            assumptions={'mass_kg': args.mass_kg, 'mass_kind': 'authored simulation assumption, not measured',
                'density_model': 'uniform over original predicted closed mesh', 'center_of_mass_m': center.tolist(),
                'inertia_kg_m2': inertia.tolist(), 'friction': [1., .005, .0001],
                'friction_kind': 'authored diagnostic assumption; no dataset calibration',
                'gravity_world_m_s2': [0.,0.,-9.81], 'gravity_kind': 'authored replay-world convention, not measured calibration'},
            handle_region={'kind': 'manually derived semantic region, not released ground truth',
                'coordinate_frame': 'unchanged knife mesh local frame', 'z_interval_m': [-.12051, -.040],
                'interpretation': 'lower narrow handle below blade/guard; excludes blade',
                'evidence': [artifact(args.source_frame), artifact(meshpath)],
                'source_frame_index': 22, 'source_video': artifact(args.source_video),
                'limitations': 'Handle is occluded by the observed right-hand glove; hidden geometry is predicted by SAM3D.'})
        import coacd
        coacd.set_log_level('warn')
        options = dict(threshold=args.threshold_m, real_metric=True, max_convex_hull=args.max_parts,
            preprocess_mode='off', resolution=2000, mcts_nodes=20, mcts_iterations=60,
            mcts_max_depth=3, seed=42, merge=True, decimate=False, extrude=False)
        report['coacd_options'] = options
        query = trimesh.proximity.ProximityQuery(mesh)
        parts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), **options)
        total = maximum = 0.
        for i, (vertices, faces) in enumerate(parts):
            part = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
            if not part.is_watertight or not part.is_convex or part.volume <= 0:
                raise ValueError('Invalid convex piece')
            path = out/f'knife_collision_{i:03d}.obj'; part.export(path)
            signed = query.signed_distance(np.concatenate([part.vertices, part.triangles_center]))
            added = float(np.maximum(-signed,0).max()); maximum = max(maximum,added); total += part.volume
            report['parts'].append({**artifact(path), 'volume_m3': float(part.volume),
                'max_sampled_added_surface_distance_m': added})
        ratio = total/mesh.volume
        report.update(parts_volume_sum_to_original_ratio=float(ratio), max_sampled_added_surface_distance_m=maximum,
            status='PASS_DERIVED_COLLISION_GEOMETRY' if geometry_gate(ratio,maximum) else 'FAIL_COLLISION_GEOMETRY_GATE')
        if report['status'].startswith('PASS'):
            derived = copy.deepcopy(tree); link = derived.find('link')
            link.find('visual/geometry/mesh').set('filename',str(meshpath))
            inertial = ET.SubElement(link,'inertial')
            ET.SubElement(inertial,'origin',xyz=' '.join(map(str,center)),rpy='0 0 0')
            ET.SubElement(inertial,'mass',value=str(args.mass_kg))
            ET.SubElement(inertial,'inertia',**{k:str(inertia[i,j]) for k,i,j in
                [('ixx',0,0),('iyy',1,1),('izz',2,2),('ixy',0,1),('ixz',0,2),('iyz',1,2)]})
            for i,part in enumerate(report['parts']):
                c=ET.SubElement(link,'collision',name=f'knife_part_{i:03d}')
                ET.SubElement(ET.SubElement(c,'geometry'),'mesh',filename=part['path'],scale='1 1 1')
            path=out/'knife_derived_diagnostic.urdf'; ET.ElementTree(derived).write(path,encoding='utf-8',xml_declaration=True)
            report['derived_urdf']=artifact(path)
        for ref in report['source_artifacts']:
            if sha(ref['path']) != ref['sha256']:
                raise ValueError('Source changed during geometry preparation')
        report['limitations']=['Predicted monocular knife scale and hidden surface are uncertain.',
            'Sampled surface distances and summed piece volumes are not exhaustive Hausdorff/union guarantees.',
            'Colliders and uniform mass/inertia/friction are derived simulation inputs, never dataset annotations.',
            'No contact, grasp, cutting, cucumber, counter, or personalized goal-state success is established.']
    except Exception as exc:
        report.update(status='FAIL',error=f'{type(exc).__name__}: {exc}'); raise
    finally:
        report['wall_seconds']=time.monotonic()-started
        save(out/'collision_evidence.json',report)
    return 0 if report['status'].startswith('PASS') else 1


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    c=sub.add_parser('collision'); c.add_argument('--replay',type=Path,required=True)
    c.add_argument('--source-video',type=Path,required=True); c.add_argument('--source-frame',type=Path,required=True)
    c.add_argument('--output',type=Path,required=True); c.add_argument('--mass-kg',type=float,default=.15)
    c.add_argument('--max-parts',type=int,default=48); c.add_argument('--threshold-m',type=float,default=.0008)
    c=sub.add_parser('fit');c.add_argument('--replay',type=Path,required=True)
    c.add_argument('--collision',type=Path,required=True);c.add_argument('--hand-motion',type=Path,required=True)
    c.add_argument('--frame',type=int,default=22);c.add_argument('--output',type=Path,required=True)
    c.add_argument('--axis-seed',action='store_true')
    c.add_argument('--source-bounded',action='store_true')
    c=sub.add_parser('physics');c.add_argument('--fit',type=Path,required=True);c.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.command=='physics':return physics(args)
    if args.command=='fit':return static_fit(args)
    if not 1<=args.max_parts<=128 or not 0<args.threshold_m<=.002:
        p.error('Require 1..128 pieces and threshold in (0,2mm]')
    return collision(args)


if __name__=='__main__':
    raise SystemExit(main())
