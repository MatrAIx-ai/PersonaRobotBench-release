#!/usr/bin/env python3
"""Source-bound body retargeting to declared humanoid + Sharpa assemblies, CPU only.

No scene recentering/scaling, grasp correction, collision success, or dynamics is
implied. Source lower-limb targets outside the video are excluded; robot rest
angles then supply an explicitly authored posture, not reconstructed anatomy.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scene_motion_tracks import ActorTrack, MotionTracks, load_motion_tracks, sha256
from scene_pilot_attach import canonical_dataset


def artifact(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256(path)}


def verified(ref):
    p = Path(ref['path']).resolve()
    if not p.is_file() or sha256(p) != ref['sha256']:
        raise ValueError(f'Artifact hash mismatch: {p}')
    return p


def unit(x):
    x = np.asarray(x, float)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(x).all() or np.any(n < 1e-8):
        raise ValueError('Degenerate/nonfinite anatomy direction')
    return x / n


def proper_rotation(r):
    r = np.asarray(r, float)
    if r.shape != (3, 3) or not np.isfinite(r).all() or not np.allclose(r.T @ r, np.eye(3), atol=1e-7) or not np.isclose(np.linalg.det(r), 1):
        raise ValueError('Require a proper source rotation')
    return r


def source_root_frames(points):
    """Predicted midhip anchor and anatomy frame, never assumed gravity."""
    p = np.asarray(points, float)
    if p.ndim != 3 or p.shape[1:] != (70, 3) or not np.isfinite(p).all():
        raise ValueError('Need finite [frames,70,3] MHR70 camera keypoints')
    hips, shoulders = p[:, [9, 10]].mean(1), p[:, [5, 6]].mean(1)
    y = unit(p[:, 9] - p[:, 10])
    z = shoulders - hips
    z = unit(z - (z*y).sum(-1, keepdims=True)*y)
    x = unit(np.cross(y, z))
    return hips, np.stack([x, y, z], axis=-1)


def resample_points(points, source_times, target_times):
    times, target = np.asarray(source_times, float), np.asarray(target_times, float)
    a = np.asarray(points, float)
    if (times.shape != (len(a),) or target.ndim != 1 or not np.isfinite(times).all()
            or not np.isfinite(target).all() or np.any(np.diff(times) <= 0)
            or np.any(np.diff(target) <= 0) or target[0] < times[0]-1e-9 or target[-1] > times[-1]+1e-9):
        raise ValueError('Invalid timestamps or body extrapolation requested')
    return np.stack([np.interp(target, times, c) for c in a.reshape(len(a), -1).T], axis=-1).reshape((len(target),)+a.shape[1:])


def mounted_hand(source_actor, wrist_positions, wrist_quats, mount):
    """Source finger-relative FK attached exactly to the new physical wrist FK."""
    m = np.asarray(mount, float)
    if m.shape != (4, 4) or not np.allclose(m[3], [0, 0, 0, 1]):
        raise ValueError('Invalid fixed wrist mount')
    proper_rotation(m[:3,:3])
    old = Rotation.from_quat(source_actor.quaternions_wxyz[:,0], scalar_first=True)
    wrist = Rotation.from_quat(wrist_quats, scalar_first=True)
    root_rot = wrist * Rotation.from_matrix(m[:3,:3])
    root_pos = np.asarray(wrist_positions) + wrist.apply(m[:3,3])
    delta = root_rot * old.inv()
    p = root_pos[:,None] + np.einsum('fij,flj->fli', delta.as_matrix(), source_actor.positions-source_actor.positions[:,:1])
    q = (Rotation.from_matrix(np.repeat(delta.as_matrix(),len(source_actor.link_names),axis=0)) *
         Rotation.from_quat(source_actor.quaternions_wxyz.reshape(-1,4),scalar_first=True)).as_quat(scalar_first=True).reshape(source_actor.quaternions_wxyz.shape)
    return ActorTrack(source_actor.converted_usd, source_actor.link_names, p, q,
        {**source_actor.provenance, 'assembly': 'custom_simulation_G1_plus_Sharpa', 'hand_root_rule': 'G1 wrist FK times declared fixed mount',
         'finger_motion': 'original accepted hand-root-relative FK; no new finger IK', 'wrist_to_hand_root': m.tolist()})


def check_identity(report, meta):
    for k in ('sample_id','user_id'):
        if report.get(k) != meta[k]: raise ValueError(f'Source {k} differs from accepted sample')
    for k in ('dataset','source_dataset'):
        if k in report and canonical_dataset(report[k]) != meta['dataset']: raise ValueError('Source dataset mismatch')
    for k in ('action','semantic_action'):
        if k in report and report[k] != meta['semantic_action']: raise ValueError('Source action mismatch')


def robot_artifact_paths(config):
    """Canonical names, with backward-compatible existing G1 configurations."""
    return {key:verified(config[key] if key in config else config[legacy]) for key,legacy in
            (('robot_asset_report','g1_asset_report'),('robot_converted_usd','g1_converted_usd'))}


def robot_profile(config):
    kind=config.get('robot_kind','g1')
    if kind not in ('g1','h1_2'):raise ValueError('Only verified G1 and H1_2 body profiles are supported')
    return {'kind':kind,'scalar_dofs':29 if kind=='g1' else 27,
        'embodiment':f'custom simulation {"G1 29DOF" if kind=="g1" else "Unitree H1_2 27DOF handless body"} plus wrist-mounted Sharpa Wave hands; not stock hardware',
        'hidden_visual_tokens':['left_rubber_hand','right_rubber_hand'] if kind=='g1' else []}


def configured_mounts(config,inputs,profile):
    if profile['kind']=='g1':return None
    path=verified(config['stock_hand_mount_description'])
    inputs['paths']['stock_hand_mount_description']=path
    tree=ET.parse(path).getroot();result={}
    for side,prefix in (('left','L'),('right','R')):
        body=tree.find(f'.//body[@name="{side}_wrist_yaw_link"]')
        geom=None if body is None else body.find(f'geom[@mesh="{prefix}_hand_base_link"]')
        if geom is None:raise ValueError('Original H1_2 stock hand mounting origin missing')
        xyz=np.fromstring(geom.attrib['pos'],sep=' ')
        if xyz.shape!=(3,) or not np.isfinite(xyz).all():raise ValueError('Invalid original stock hand mount translation')
        m=np.eye(4);m[:3,:3]=Rotation.from_euler('y',90,degrees=True).as_matrix();m[:3,3]=xyz;result[side]=m
    return result


def load_inputs(config):
    if config.get('source_route')=='actionsense_native_camera':
        from actionsense_native_humanoid import load_native_inputs
        return load_native_inputs(config)
    paths = {k: verified(config[k]) for k in ('accepted_replay','body_result','hand_retarget_result','camera_coordinates','mhr70_metadata')}
    paths.update(robot_artifact_paths(config))
    tracks = load_motion_tracks(paths['accepted_replay'])
    if 'hand_motion_override' in config:
        from actionsense_repair_motion import load_hand_override
        if tracks.metadata['dataset']!='actionsense':raise ValueError('Derived hand override is scoped to ActionSense')
        paths['hand_motion_override']=verified(config['hand_motion_override'])
        tracks=load_hand_override(tracks,paths['hand_motion_override'])
    if tracks.metadata['dataset'] not in ('actionsense','autsl','wlasl'):
        raise ValueError('Only source-bound AS/AUTSL/WLASL pilot routes are implemented')
    body = json.loads(paths['body_result'].read_text())
    hand = json.loads(paths['hand_retarget_result'].read_text())
    coords = json.loads(paths['camera_coordinates'].read_text())
    for d in (body, hand, coords): check_identity(d, tracks.metadata)
    if body['status'] != 'PASS_RGB_BODY_HANDS_ONLY' or hand['source_result_sha256'] != sha256(paths['body_result']):
        raise ValueError('Body/hand prediction chain mismatch')
    video = Path(body['source_video']).resolve()
    if sha256(video) != body['source_video_sha256'] or hand['source_video_sha256'] != body['source_video_sha256']:
        raise ValueError('Body/hand source video mismatch')
    if Path(hand['body_source']).resolve() != paths['body_result'].parent:
        raise ValueError('Body source directory mismatch')
    if tracks.metadata['dataset'] in ('autsl','wlasl'):
        if hand['output_sha256'] != tracks.metadata['source_motion_sha256'] or paths['camera_coordinates'] != paths['hand_retarget_result']:
            raise ValueError('Signing source hand motion mismatch')
    else:
        hashes=coords['source_hashes']
        if hashes.get(str(paths['hand_retarget_result'])) != sha256(paths['hand_retarget_result']) or coords['body_source_result_sha256'] != sha256(paths['body_result']):
            raise ValueError('AS assembly chain mismatch')
        # Bind assembly provenance to the accepted parquet, not merely identity.
        source_motion = Path(tracks.metadata['source_artifacts'][0]['path'])
        if paths['camera_coordinates'].parent not in source_motion.parents:
            raise ValueError('AS assembly provenance belongs to another motion directory')
    rotation=proper_rotation(coords['camera_to_replay_rotation'])
    translation=coords.get('camera_to_replay_translation_m', coords.get('world_translation_m'))
    if not np.array_equal(np.asarray(translation), np.zeros(3)):
        raise ValueError('Only documented zero-translation source camera route supported')
    # Verify official keypoint semantics without executing external code.
    import ast
    metadata_tree=ast.parse(paths['mhr70_metadata'].read_text())
    name_map=None
    for node in ast.walk(metadata_tree):
        if isinstance(node,ast.keyword) and node.arg=='original_keypoint_info': name_map=ast.literal_eval(node.value)
    expected={5:'left_shoulder',6:'right_shoulder',7:'left_elbow',8:'right_elbow',9:'left_hip',10:'right_hip',11:'left_knee',12:'right_knee',13:'left_ankle',14:'right_ankle',41:'right_wrist',62:'left_wrist'}
    if name_map is None or any(name_map.get(k)!=v for k,v in expected.items()): raise ValueError('Official MHR70 joint map differs')
    points, uv, source_ns, original_indices, predictions=[],[],[],[],[]
    if len(body['frames']) != tracks.frame_count: raise ValueError('Need complete one-to-one source clip coverage')
    for i, f in enumerate(body['frames']):
        if f['local_frame_zero_based']!=i: raise ValueError('Body frames not in complete source order')
        p=paths['body_result'].parent/f['frame_file']
        if p.resolve().parent != (paths['body_result'].parent/'frames').resolve() or sha256(p)!=f['sha256']:
            raise ValueError('Body frame path/hash mismatch')
        with np.load(p,allow_pickle=False) as z:
            if int(z['source_frame_index'])!=f['source_frame_zero_based']: raise ValueError('Original frame ID mismatch')
            points.append(z['keypoints_camera_m'].copy()); uv.append(z['pred_keypoints_2d'].copy())
            if 'source_timestamp_ns' in z: ns=int(z['source_timestamp_ns'])
            else: ns=int(z['source_epoch_seconds'])*10**9+int(z['source_nanoseconds'])
            source_ns.append(ns); original_indices.append(int(z['source_frame_index']))
        predictions.append(artifact(p))
    points=np.asarray(points,float); uv=np.asarray(uv,float)
    if points.shape!=(tracks.frame_count,70,3) or uv.shape!=(tracks.frame_count,70,2) or not np.isfinite(points).all() or not np.isfinite(uv).all():
        raise ValueError('Malformed body keypoints')
    source_ns=np.asarray(source_ns,np.int64); source_times=(source_ns-source_ns[0])/1e9
    target_times=tracks.source_timestamps_seconds if tracks.source_timestamps_seconds is not None else tracks.playback_times_seconds
    world=resample_points(points,source_times,target_times)@rotation.T
    target_uv=resample_points(uv,source_times,target_times)
    # Image bounds are visibility eligibility only, never occlusion confidence.
    import cv2
    cap=cv2.VideoCapture(str(video)); width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));cap.release()
    in_image=(target_uv[...,0]>=0)&(target_uv[...,0]<width)&(target_uv[...,1]>=0)&(target_uv[...,1]<height)
    assets=json.loads(paths['robot_asset_report'].read_text())['assets']
    mjcf=verified({'path':assets['prepared_mjcf'],'sha256':assets['prepared_mjcf_sha256']})
    for mesh in assets['meshes']: verified({'path':mesh['file'],'sha256':mesh['sha256']})
    if 'velocity_limit_urdf' in config: paths['velocity_limit_urdf']=verified(config['velocity_limit_urdf'])
    return tracks,world,in_image,{'paths':paths,'body':body,'rotation':rotation,'source_camera_keypoints_m':points,
        'source_keypoints_image_px':uv,'source_timestamps_ns':source_ns,'source_times_seconds':source_times,
        'target_times_seconds':target_times,'original_source_frame_indices':np.asarray(original_indices),'predictions':predictions,
        'source_video':artifact(video),'assets':assets,'mjcf':mjcf,'target_keypoints_image_px':target_uv}


def mount_from_assets(mjcf):
    """Declared custom adapter uses original G1 rubber-hand mounting origins.

    Sharpa longitudinal +Z maps to G1 terminal +X with +Y unchanged. This is a
    custom simulation mount, not a manufacturer-certified hardware adapter.
    """
    root=ET.parse(mjcf).getroot(); out={}
    for side in ('left','right'):
        b=root.find(f'.//body[@name="{side}_wrist_yaw_link"]')
        geom=b.find(f'geom[@mesh="{side}_rubber_hand"]')
        if geom is None: raise ValueError('G1 original rubber-hand mount not present')
        xyz=np.fromstring(geom.get('pos','0 0 0'),sep=' ')
        m=np.eye(4);m[:3,:3]=Rotation.from_euler('y',90,degrees=True).as_matrix();m[:3,3]=xyz;out[side]=m
    return out


def load_world_inputs(config):
    """Use decoded released ARCTIC joints in the already verified replay world."""
    paths={k:verified(config[k]) for k in ('accepted_replay','source_world','velocity_limit_urdf')}
    paths.update(robot_artifact_paths(config))
    tracks=load_motion_tracks(paths['accepted_replay']);source=json.loads(paths['source_world'].read_text())
    if tracks.metadata['dataset']!='arctic' or source.get('status')!='PASS_RELEASED_SMPLX_WORLD_DECODE':
        raise ValueError('Require verified released ARCTIC SMPL-X world decode')
    check_identity(source,tracks.metadata)
    if verified(source['accepted_replay'])!=paths['accepted_replay']:raise ValueError('Decoded world belongs to another accepted replay')
    if source['frames']!=tracks.frame_count or source['fps']!=tracks.fps:raise ValueError('Decoded world timing differs')
    if not np.array_equal(np.asarray(source['source_to_replay_rotation']),np.eye(3)) or not np.array_equal(np.asarray(source['source_to_replay_translation_m']),np.zeros(3)):
        raise ValueError('Released ARCTIC body must remain in exact original world')
    motion=verified(source['motion'])
    refs=source['source_artifacts']
    if not isinstance(refs,list) or len(refs)<3:raise ValueError('Require original parameters, template, and licensed model provenance')
    for ref in refs:verified(ref)
    with np.load(motion,allow_pickle=False) as z:
        world=z['source_keypoints_world_m'].copy();eligibility=z['target_eligibility'].copy();indices=z['source_frame_indices'].copy()
    if world.shape!=(tracks.frame_count,70,3) or not np.isfinite(world).all() or eligibility.dtype.kind!='b' or eligibility.shape!=(tracks.frame_count,70):
        raise ValueError('Invalid decoded world joint payload')
    if not np.array_equal(indices,tracks.source_frame_indices):raise ValueError('Decoded source frame IDs differ')
    assets=json.loads(paths['robot_asset_report'].read_text())['assets']
    mjcf=verified({'path':assets['prepared_mjcf'],'sha256':assets['prepared_mjcf_sha256']})
    for mesh in assets['meshes']:verified({'path':mesh['file'],'sha256':mesh['sha256']})
    times=tracks.source_timestamps_seconds if tracks.source_timestamps_seconds is not None else tracks.playback_times_seconds
    return tracks,world,eligibility,{'paths':paths,'rotation':np.eye(3),'source_video':None,'predictions':[],
        'additional_source_artifacts':[artifact(motion)]+refs,'assets':assets,'mjcf':mjcf,'original_source_frame_indices':indices,
        'target_times_seconds':times,'source_route':'released_smplx_world','source_world_evidence':source,
        'source_limitations':['Body joints come from released fitted SMPL-X parameters and the personalized subject template; they are not new RGB estimates.',
        'Body, hands and object retain their verified released common world; fitted anatomy is not a dynamic robot feasibility guarantee.'],
        'target_observability':'released fitted SMPL-X joint availability, not image-bounds visibility or per-joint confidence'}


def verified_velocity_limits(mjcf, urdf):
    """Read actual upstream model limits after verifying the joint definitions."""
    import mujoco
    model=mujoco.MjModel.from_xml_path(str(mjcf))
    specs={j.attrib['name']:j for j in ET.parse(urdf).getroot().findall('joint') if j.attrib['type']=='revolute'}
    limits=[]
    for i in range(1,model.njnt):
        name=model.joint(i).name
        if name not in specs: raise ValueError('Velocity-limit URDF is missing a G1 joint')
        spec=specs[name];bound=spec.find('limit').attrib
        if (not np.allclose([float(bound['lower']),float(bound['upper'])],model.jnt_range[i],atol=1e-5,rtol=0)
                or not np.allclose(np.fromstring(spec.find('axis').attrib['xyz'],sep=' '),model.jnt_axis[i],atol=1e-8,rtol=0)
                or spec.find('child').attrib['link']!=model.body(model.jnt_bodyid[i]).name):
            raise ValueError('Velocity-limit URDF joint definition differs from the actual G1 model')
        limits.append(float(bound['velocity']))
    limits=np.asarray(limits)
    if not np.isfinite(limits).all() or np.any(limits<=0):raise ValueError('Invalid documented velocity limits')
    return limits


def bimanual_span_upper_bound(mjcf, wrist_mounts=None):
    """Rigorous triangle bound on hand-root separation, independent of base pose.

    Applies only to this fixed-length, revolute arm tree and declared mounts.
    Joint limits can further reduce reach; they cannot increase this bound.
    """
    import mujoco
    model=mujoco.MjModel.from_xml_path(str(mjcf));mounts=mount_from_assets(mjcf) if wrist_mounts is None else wrist_mounts
    shoulders=[model.body(side+'_shoulder_pitch_link').id for side in ('left','right')]
    if model.body_parentid[shoulders[0]]!=model.body_parentid[shoulders[1]]:
        raise ValueError('Shoulder origins do not share a rigid parent')
    components=[{'part':'fixed shoulder-pitch origin separation','length_m':float(np.linalg.norm(model.body_pos[shoulders[0]]-model.body_pos[shoulders[1]]))}]
    for side,shoulder in zip(('left','right'),shoulders):
        current=model.body(side+'_wrist_yaw_link').id
        while True:
            for j in range(model.body_jntadr[current],model.body_jntadr[current]+model.body_jntnum[current]):
                if model.jnt_type[j]!=mujoco.mjtJoint.mjJNT_HINGE or not np.allclose(model.jnt_pos[j],0,atol=1e-12):
                    raise ValueError('Bound requires revolute joints at body origins')
            if current==shoulder:break
            if current==0:raise ValueError('Wrist is not descended from its shoulder')
            components.append({'part':model.body(current).name,'length_m':float(np.linalg.norm(model.body_pos[current]))})
            current=int(model.body_parentid[current])
        components.append({'part':side+' fixed hand mount','length_m':float(np.linalg.norm(mounts[side][:3,3]))})
    return {'upper_bound_m':sum(x['length_m'] for x in components),'components':components,
        'proof':'Triangle inequality between rigid sibling shoulder origins along both revolute fixed-length arm chains and fixed hand mounts.',
        'base_translation_or_rotation_changes_bound':False,
        'scope':'Necessary bimanual hand-root reachability condition; not a sufficient IK or physical contact certificate.'}


def fit_body(world, in_image, tracks, mjcf, *, max_nfev=120, velocity_limits=None, allow_offscreen_upper=False,
             wrist_mounts=None,expected_scalar_dofs=29):
    import mujoco
    world=np.asarray(world,float);in_image=np.asarray(in_image)
    if world.shape!=(tracks.frame_count,70,3) or in_image.shape!=(tracks.frame_count,70) or in_image.dtype.kind!='b' or not np.isfinite(world).all():
        raise ValueError('Expected finite world joints and boolean target eligibility at accepted frame count')
    model=mujoco.MjModel.from_xml_path(str(mjcf));data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    names=[model.joint(i).name for i in range(1,model.njnt)]
    dofs=len(names)
    if model.nq!=7+dofs or model.nv!=6+dofs or dofs!=expected_scalar_dofs: raise ValueError('Expected verified free-root humanoid scalar-joint model')
    ids={model.body(i).name:i for i in range(model.nbody)}
    lower,upper=model.jnt_range[1:,0],model.jnt_range[1:,1]
    mounts=mount_from_assets(mjcf) if wrist_mounts is None else {k:np.asarray(v,float) for k,v in wrist_mounts.items()}
    if set(mounts)!={'left','right'}:raise ValueError('Need both explicit fixed wrist mounts')
    for mount in mounts.values():
        if mount.shape!=(4,4) or not np.isfinite(mount).all() or not np.array_equal(mount[3],[0,0,0,1]):raise ValueError('Invalid wrist mount')
        proper_rotation(mount[:3,:3])
    pelvis,rot=source_root_frames(world)
    midhip_local=(data.xpos[ids['left_hip_pitch_link']]+data.xpos[ids['right_hip_pitch_link']])/2-model.qpos0[:3]
    root_pos=pelvis-np.einsum('fij,j->fi',rot,midhip_local)
    root_q=Rotation.from_matrix(rot).as_quat(scalar_first=True)
    segments=[]
    for side,idx in (('left',(5,7,62,9,11,13)),('right',(6,8,41,10,12,14))):
        for tag,parent,child,a,b in [('upper_arm','shoulder_roll_link','elbow_link',idx[0],idx[1]),('forearm','elbow_link','wrist_yaw_link',idx[1],idx[2]),('thigh','hip_pitch_link','knee_link',idx[3],idx[4]),('shin','knee_link','ankle_pitch_link',idx[4],idx[5])]:
            segments.append((side+'_'+tag,ids[side+'_'+parent],ids[side+'_'+child],a,b))
    goals=np.stack([unit(world[:,b]-world[:,a]) for _,_,_,a,b in segments],axis=1)
    weights=np.stack([in_image[:,a]&in_image[:,b] for _,_,_,a,b in segments],axis=1).astype(float)
    # Upper limbs must be inside the image; refusing targets is preferable to hidden extrapolation.
    offscreen_upper=np.any(weights[:,[0,1,4,5]]==0,axis=1)
    if np.any(offscreen_upper) and not allow_offscreen_upper: raise ValueError('Upper limb target outside image; cannot use this bounded full-clip route')
    if allow_offscreen_upper: weights[:,[0,1,4,5]]=1.
    weights[:,[0,1,4,5]]*=.12
    side_lower_valid={s:bool(np.all(weights[:,offset+2:offset+4]>0)) for s,offset in [('left',0),('right',4)]}
    frozen=[i for i,n in enumerate(names) if any(n.startswith(s+'_') and any(t in n for t in ('_hip_','_knee_','_ankle_')) for s in side_lower_valid if not side_lower_valid[s])]
    active=np.array([i for i in range(dofs) if i not in frozen])
    q=np.clip(model.qpos0[7:].copy(),lower+1e-7,upper-1e-7)
    torso_z=unit(world[:,[5,6]].mean(1)-pelvis);torso_y=unit(world[:,5]-world[:,6])
    output,poses,quats,errors,orientation_errors,fits=[],[],[],[],[],[]
    times=tracks.source_timestamps_seconds if tracks.source_timestamps_seconds is not None else tracks.playback_times_seconds
    if velocity_limits is not None:
        velocity_limits=np.asarray(velocity_limits,float)
        if velocity_limits.shape!=(dofs,) or not np.isfinite(velocity_limits).all() or np.any(velocity_limits<=0):raise ValueError('Expected one positive documented velocity limit per robot joint')
    for f in range(len(world)):
        data.qpos[:3]=root_pos[f];data.qpos[3:7]=root_q[f];previous=q.copy()
        def residual(x):
            data.qpos[7:]=model.qpos0[7:];data.qpos[7+active]=x;mujoco.mj_forward(model,data)
            dirs=unit(np.asarray([data.xpos[b]-data.xpos[a] for _,a,b,_,_ in segments]))
            result=[((dirs-goals[f])*weights[f,:,None]).ravel()]
            for side in ('left','right'):
                bid=ids[side+'_wrist_yaw_link']; rr=data.xmat[bid].reshape(3,3)
                handp=data.xpos[bid]+rr@mounts[side][:3,3];handr=rr@mounts[side][:3,:3]
                target=tracks.actors[side]
                result.extend([10*(handp-target.positions[f,0]), .25*(handr-Rotation.from_quat(target.quaternions_wxyz[f,0],scalar_first=True).as_matrix()).ravel()])
            torso=data.xmat[ids['torso_link']].reshape(3,3)
            result.extend([.4*(torso[:,2]-torso_z[f]),.25*(torso[:,1]-torso_y[f]),.025*(x-previous[active]),.002*x])
            return np.concatenate(result)
        lo,hi=lower[active]+1e-7,upper[active]-1e-7
        if velocity_limits is not None and f>0:
            step=velocity_limits[active]*(times[f]-times[f-1])
            lo=np.maximum(lo,previous[active]-step);hi=np.minimum(hi,previous[active]+step)
        sol=least_squares(residual,np.clip(q[active],lo,hi),bounds=(lo,hi),max_nfev=max_nfev,ftol=1e-7,xtol=1e-7,gtol=1e-7)
        q=model.qpos0[7:].copy();q[active]=sol.x;residual(sol.x)
        output.append(q.copy());poses.append(data.xpos[1:].copy());quats.append(data.xquat[1:].copy())
        perr=[];oerr=[]
        for side in ('left','right'):
            bid=ids[side+'_wrist_yaw_link'];r=data.xmat[bid].reshape(3,3);p=data.xpos[bid]+r@mounts[side][:3,3]
            target=tracks.actors[side];perr.append(np.linalg.norm(p-target.positions[f,0]));oerr.append((Rotation.from_matrix(r@mounts[side][:3,:3]).inv()*Rotation.from_quat(target.quaternions_wxyz[f,0],scalar_first=True)).magnitude())
        errors.append(perr);orientation_errors.append(oerr);fits.append({'frame':f,'converged':bool(sol.success),'nfev':int(sol.nfev),'cost':float(sol.cost)})
        if f%20==0: print(f'Humanoid {dofs}DOF source fit {f+1}/{len(world)}, wrist errors {np.round(perr,4).tolist()} m',flush=True)
    arrays={'root_position_m':root_pos,'root_quaternion_wxyz':root_q,'joint_positions_rad':np.asarray(output),
        'joint_names':np.asarray(names),'link_names':np.asarray([model.body(i).name for i in range(1,model.nbody)]),
        'fk_link_positions_m':np.asarray(poses),'fk_link_quaternions_wxyz':np.asarray(quats),'wrist_target_position_error_m':np.asarray(errors),
        'wrist_target_rotation_error_rad':np.asarray(orientation_errors),'source_keypoints_replay_world_m':world,'target_inside_image':in_image,
        'segment_target_weights':weights,'root_source_midhip_m':pelvis}
    def stats(a): return {'median':float(np.median(a)),'p95':float(np.percentile(a,95)),'max':float(np.max(a))}
    diagnostics={'converged_frames':sum(x['converged'] for x in fits),'fits':fits,
        'joint_limit_violation_rad':float(np.maximum(np.maximum(lower-arrays['joint_positions_rad'],arrays['joint_positions_rad']-upper),0).max()),
        'wrist_position_error_m':{s:stats(arrays['wrist_target_position_error_m'][:,i]) for i,s in enumerate(('left','right'))},
        'wrist_rotation_error_rad':{s:stats(arrays['wrist_target_rotation_error_rad'][:,i]) for i,s in enumerate(('left','right'))},
        'lower_body_in_image_all_frames':side_lower_valid,'unobserved_robot_dofs_at_declared_neutral':[names[i] for i in frozen],
        'maximum_adjacent_joint_displacement_rad':float(np.abs(np.diff(arrays['joint_positions_rad'],axis=0)).max()),
        'root_rule':'source predicted midhip minus rotated original G1 neutral midhip offset; no scene translation or scale',
        'root_orientation_rule':'source right-to-left hip direction and orthogonalized midhip-to-shoulder direction; no assumed gravity',
        'target_observability':'image bounds only, not per-joint confidence or occlusion detection'}
    speeds=np.abs(np.diff(arrays['joint_positions_rad'],axis=0))/np.diff(times)[:,None]
    diagnostics['upper_limb_frames_with_offscreen_inference']=np.where(offscreen_upper)[0].tolist()
    diagnostics['offscreen_upper_policy']='explicit model-inferred target; not image-observed' if allow_offscreen_upper else 'reject offscreen upper targets'
    diagnostics['joint_speed_constraints']={'enforced':velocity_limits is not None,
        'limits_rad_s':None if velocity_limits is None else velocity_limits.tolist(),
        'max_finite_difference_rad_s':dict(zip(names,speeds.max(0).tolist())),
        'violating_interval_joint_count':None if velocity_limits is None else int((speeds>velocity_limits+1e-7).sum()),
        'scope':'joint finite-difference speed only; no acceleration, torque, balance or contact validation; original timestamps unchanged'}
    return arrays,diagnostics,mounts


def retarget(config_path, output_dir):
    start=time.monotonic();config_path=Path(config_path).resolve();config=json.loads(config_path.read_text());output=Path(output_dir).resolve()
    code_snapshot_bytes=Path(__file__).read_bytes()
    if output.exists(): raise ValueError('Use a new output directory; never overwrite prior motion')
    tracks,world,in_image,inputs=load_world_inputs(config) if 'source_world' in config else load_inputs(config)
    profile=robot_profile(config);actor_key=profile['kind'];custom_mounts=configured_mounts(config,inputs,profile)
    limits=verified_velocity_limits(inputs['mjcf'],inputs['paths']['velocity_limit_urdf']) if 'velocity_limit_urdf' in inputs['paths'] else None
    arrays,diag,mounts=fit_body(world,in_image,tracks,inputs['mjcf'],max_nfev=int(config.get('max_nfev',120)),
        velocity_limits=limits,allow_offscreen_upper=config.get('offscreen_upper_target_policy')=='explicit_model_inference',
        wrist_mounts=custom_mounts,expected_scalar_dofs=profile['scalar_dofs'])
    if 'target_observability' in inputs:diag['target_observability']=inputs['target_observability']
    if inputs.get('source_route')=='released_smplx_world':
        arrays['released_joint_target_eligibility']=arrays.pop('target_inside_image')
        diag['lower_body_targets_available_all_frames']=diag.pop('lower_body_in_image_all_frames')
        diag['upper_limb_frames_with_unavailable_targets']=diag.pop('upper_limb_frames_with_offscreen_inference')
        diag.pop('offscreen_upper_policy')
        diag['target_availability_policy']='use exact mapped released SMPL-X joints; no image visibility or occlusion inference'
        diag['root_rule']=f'decoded released SMPL-X left/right hip joint midpoint minus rotated original {actor_key} neutral midhip offset; no scene translation or scale; raw transl is not used as pelvis'
    if inputs.get('source_route')=='actionsense_native_camera':
        arrays['native_sensor_target_eligibility']=arrays.pop('target_inside_image')
        arrays['sam_predicted_inside_image_diagnostic']=inputs['sam_predicted_inside_image_diagnostic']
        arrays['sam_predicted_image_keypoints_px']=inputs['sam_predicted_image_keypoints_px']
        diag['lower_body_targets_available_all_frames']=diag.pop('lower_body_in_image_all_frames')
        diag['upper_limb_frames_with_unavailable_targets']=diag.pop('upper_limb_frames_with_offscreen_inference')
        diag.pop('offscreen_upper_policy')
        diag['target_availability_policy']='released fused-sensor segment availability; approximate anatomical correspondence, not RGB visibility/confidence'
        diag['root_rule']=f'released native-world left/right Upper Leg segment-origin midpoint minus rotated {actor_key} neutral midhip offset; segment origins approximate anatomical hips; no new scale/translation'
    names=arrays['link_names'].tolist()
    actors={actor_key:ActorTrack(str(inputs['paths']['robot_converted_usd']),names,arrays['fk_link_positions_m'],arrays['fk_link_quaternions_wxyz'],
        {'assembly':profile['embodiment'],'model_mjcf':artifact(inputs['mjcf']),
         'hidden_visual_prim_name_tokens':profile['hidden_visual_tokens'],
         'stock_visual_replacement':'hide original rubber palms only' if actor_key=='g1' else 'official handless robot asset; no stock hand removal or model scaling'})}
    for side in ('left','right'):
        i=names.index(side+'_wrist_yaw_link')
        actors[side]=mounted_hand(tracks.actors[side],actors[actor_key].positions[:,i],actors[actor_key].quaternions_wxyz[:,i],mounts[side])
        actors[side].provenance.update(assembly=profile['embodiment'],hand_root_rule=f'{actor_key} wrist FK times declared fixed mount')
    if 'object' in tracks.actors: actors['object']=tracks.actors['object']
    arrays.update({k:inputs[k] for k in ('source_camera_keypoints_m','source_keypoints_image_px','source_timestamps_ns','original_source_frame_indices','target_times_seconds') if k in inputs})
    arrays['source_frame_indices']=tracks.source_frame_indices
    if limits is not None:arrays['documented_joint_velocity_limits_rad_s']=limits
    if tracks.source_timestamps_seconds is not None: arrays['source_timestamps_seconds']=tracks.source_timestamps_seconds
    for key,a in actors.items():
        arrays[f'{key}_link_names']=np.asarray(a.link_names);arrays[f'{key}_positions_m']=a.positions;arrays[f'{key}_quaternions_wxyz']=a.quaternions_wxyz
    output.mkdir(parents=True)
    code_snapshot=output/'retarget_script_snapshot.py';code_snapshot.write_bytes(code_snapshot_bytes)
    motion=output/'humanoid_motion.npz';np.savez_compressed(motion,**arrays)
    threshold=float(config.get('wrist_position_gate_m',.02));rot_threshold=float(config.get('wrist_rotation_gate_rad',.2))
    gate=bool(np.max(arrays['wrist_target_position_error_m'])<=threshold and np.max(arrays['wrist_target_rotation_error_rad'])<=rot_threshold and diag['converged_frames']==tracks.frame_count)
    metadata={**tracks.metadata,'replay_kind':f'source_bound_custom_{actor_key}_Sharpa_kinematic_retarget','new_ik':True,'new_reconstruction':False,
        'new_humanoid_motion_sha256':sha256(motion),'robot_embodiment':profile['embodiment'],'humanoid_actor_key':actor_key,
        'physics_feasibility_evaluated':False,'physical_interaction_success':None,
        'stock_terminal_visuals_to_hide':profile['hidden_visual_tokens'],
        'accepted_source_replay_limitations':tracks.metadata.get('limitations',[]),
        'limitations':inputs.get('source_limitations',['Original body predictions and camera scale are uncalibrated.'])+[
            f'This is a new full-body {actor_key} retarget. Robot anatomy differs from the original human.',
            'No floor, room or other environment is reconstructed by this motion adapter.',
            'Source pelvis/orientation anchors follow the source body representation; no new gravity or floor calibration is inferred.',
            'Sharpa hands are a custom kinematic assembly using declared fixed mounts, not a certified hardware configuration.',
            ('Supplied derived hand articulation and object targets are retained; original source files are preserved separately, but target motion is modified. Arm IK can change hand-object alignment.'
             if tracks.metadata.get('derived_motion_corrected') else
             'Finger-relative articulation and original object motion are retained; arm IK can change hand-object alignment.'),
            'Joint speed constraints, where reported, apply to the declared playback clock; they do not establish capture speed, acceleration, torque or real hardware safety.',
            'No collision, balance, grasp forces, release or task success is validated by this retarget.']}
    metadata['target_motion_input_scope'] = (
        'Hash-bound derived hand/object targets from hand_repair_evidence; source_motion_sha256 identifies the preserved original accepted replay, not the modified targets.'
        if tracks.metadata.get('derived_motion_corrected') else
        'Original accepted hand articulation and object targets; source_motion_sha256 identifies that accepted replay.')
    if diag['unobserved_robot_dofs_at_declared_neutral']:
        metadata['limitations'].append('Out-of-image lower limb robot joints are held at declared neutral; they are not observed source motion.')
    if diag.get('upper_limb_frames_with_offscreen_inference'):
        metadata['limitations'].append('Some upper-limb landmarks are outside the source image. Those targets are explicitly model-inferred, not observed anatomy; all original source frames are retained.')
    report={'schema_version':1,'status':'PASS_KINEMATIC_TARGET_FIT' if gate else 'PARTIAL_KINEMATIC_TARGET_MISMATCH',
        'created_utc':datetime.now(timezone.utc).isoformat(),'dataset':metadata['dataset'],'sample_id':metadata['sample_id'],'user_id':metadata['user_id'],
        'semantic_action':metadata['semantic_action'],'metadata':metadata,'config':artifact(config_path),'inputs':{k:artifact(v) for k,v in inputs['paths'].items()},
        'source_video':inputs['source_video'],'body_prediction_frames':inputs['predictions'],'assets':inputs['assets'],
        'additional_source_artifacts':inputs.get('additional_source_artifacts',[]),'source_route':inputs.get('source_route','predicted_camera_body'),
        'source_world_evidence':inputs.get('source_world_evidence'),
        'motion':artifact(motion),'source_frames':tracks.frame_count,'fps':tracks.fps,'timing_kind':tracks.metadata['timing_kind'],
        'camera_to_replay_rotation':None if inputs.get('source_route')=='released_smplx_world' else inputs['rotation'].tolist(),
        'source_to_replay_rotation':(np.eye(3).tolist() if inputs.get('source_route')=='actionsense_native_camera' else inputs['rotation'].tolist()),'world_translation_m':[0,0,0],'world_scale':1,
        'camera_to_replay_translation_m':inputs.get('world_translation_m',[0,0,0]),
        'source_timing_resampling':('none; native inputs already sampled at exact accepted C01 epochs; no additional interpolation or retiming' if inputs.get('source_route')=='actionsense_native_camera' else 'none; released source frames retained at accepted declared playback clock' if inputs.get('source_route')=='released_smplx_world' else 'linear source keypoints at exact existing accepted motion times; no extrapolation'),
        'actors':{k:{'converted_usd':artifact(a.converted_usd),'link_names':a.link_names,'provenance':a.provenance} for k,a in actors.items()},
        'mounts':{k:v.tolist() for k,v in mounts.items()},'diagnostics':diag,
        'target_fit_gate':{'passed':gate,'wrist_position_max_m':threshold,'wrist_rotation_max_rad':rot_threshold,'criterion_scope':'kinematic source target fit only'},
        'interaction_gate':{'status':'NOT_EVALUATED','success':None,'reason':'No collision dynamics or contact-force validation'},
        'elapsed_seconds':time.monotonic()-start,'code':artifact(code_snapshot)}
    path=output/'retarget_evidence.json';path.write_text(json.dumps(report,indent=2)+'\n');return report


def load_humanoid_tracks(report_path):
    report_path=Path(report_path).resolve();report=json.loads(report_path.read_text())
    if report['status'] not in ('PASS_KINEMATIC_TARGET_FIT','PARTIAL_KINEMATIC_TARGET_MISMATCH'): raise ValueError('Invalid humanoid result')
    for ref in report['inputs'].values(): verified(ref)
    for ref in report['body_prediction_frames']: verified(ref)
    if report.get('source_video') is not None:verified(report['source_video'])
    for ref in report.get('additional_source_artifacts',[]):verified(ref)
    verified(report['config'])
    if report.get('source_route')=='actionsense_native_camera':
        from actionsense_native_humanoid import load_native_inputs
        original,_,_,_=load_native_inputs(json.loads(verified(report['config']).read_text()))
    else:
        original=load_motion_tracks(verified(report['inputs']['accepted_replay']))
    if 'hand_motion_override' in report['inputs']:
        from actionsense_repair_motion import load_hand_override
        original=load_hand_override(original,verified(report['inputs']['hand_motion_override']))
    meta=report['metadata']
    actor_key=meta.get('humanoid_actor_key','g1')
    if actor_key not in ('g1','h1_2'):raise ValueError('Unsupported humanoid actor profile')
    for k in ('dataset','sample_id','user_id','semantic_action','source_motion_sha256','source_manifest_sha256'):
        if meta[k]!=original.metadata[k]: raise ValueError(f'Humanoid binding mismatch: {k}')
    if report['source_frames']!=original.frame_count or report['fps']!=original.fps: raise ValueError('Humanoid timing mismatch')
    path=verified(report['motion'])
    if sha256(path)!=meta['new_humanoid_motion_sha256']:raise ValueError('Humanoid motion hash mismatch')
    actors={}
    with np.load(path,allow_pickle=False) as z:
        # Independent MuJoCo readback of the saved free-root and scalar joints;
        # renderer must never accept visually disconnected, arbitrary link FK.
        import mujoco
        assets=report['assets']
        mjcf=verified({'path':assets['prepared_mjcf'],'sha256':assets['prepared_mjcf_sha256']})
        model=mujoco.MjModel.from_xml_path(str(mjcf));data=mujoco.MjData(model)
        actual_names=[model.body(i).name for i in range(1,model.nbody)]
        joint_names=[model.joint(i).name for i in range(1,model.njnt)]
        if z[actor_key+'_link_names'].tolist()!=actual_names or z['joint_names'].tolist()!=joint_names:
            raise ValueError('Humanoid physical model link/joint mapping changed')
        joints=z['joint_positions_rad']
        if (joints.shape!=(original.frame_count,len(joint_names)) or not np.isfinite(joints).all()
                or np.any(joints<model.jnt_range[1:,0]-1e-8) or np.any(joints>model.jnt_range[1:,1]+1e-8)):
            raise ValueError('Invalid or out-of-limit G1 joints')
        if report['diagnostics'].get('joint_speed_constraints',{}).get('enforced'):
            limit_path=verified(report['inputs']['velocity_limit_urdf'])
            limits=verified_velocity_limits(mjcf,limit_path)
            if not np.array_equal(z['documented_joint_velocity_limits_rad_s'],limits):raise ValueError('Saved documented velocity limits differ')
            timeline=original.source_timestamps_seconds if original.source_timestamps_seconds is not None else original.playback_times_seconds
            if not np.array_equal(z['target_times_seconds'],timeline):raise ValueError('Speed-check timing differs from accepted source')
            if np.any(np.abs(np.diff(joints,axis=0))/np.diff(timeline)[:,None]>limits+1e-7):raise ValueError('Saved motion violates its documented joint speed constraints')
        for f in range(original.frame_count):
            data.qpos[:3]=z['root_position_m'][f];data.qpos[3:7]=z['root_quaternion_wxyz'][f];data.qpos[7:]=joints[f]
            mujoco.mj_forward(model,data)
            if (not np.allclose(data.xpos[1:],z[actor_key+'_positions_m'][f],atol=1e-10,rtol=0)
                    or not np.allclose(data.xquat[1:],z[actor_key+'_quaternions_wxyz'][f],atol=1e-10,rtol=0)):
                raise ValueError('G1 saved link transforms disagree with articulated forward kinematics')
        indices=z['source_frame_indices'].copy()
        times=z['source_timestamps_seconds'].copy() if 'source_timestamps_seconds' in z else None
        if not np.array_equal(indices,original.source_frame_indices) or ((times is None)!=(original.source_timestamps_seconds is None)) or (times is not None and not np.array_equal(times,original.source_timestamps_seconds)):
            raise ValueError('Accepted source frame/time identity changed')
        for k,a in report['actors'].items():
            usd=verified(a['converted_usd']);p=z[k+'_positions_m'].copy();q=z[k+'_quaternions_wxyz'].copy();names=z[k+'_link_names'].tolist()
            if names!=a['link_names'] or p.shape!=(original.frame_count,len(names),3) or q.shape!=(original.frame_count,len(names),4) or not np.isfinite(p).all() or not np.isfinite(q).all() or not np.allclose(np.linalg.norm(q,axis=-1),1,atol=1e-5):raise ValueError('Invalid actor FK payload')
            actors[k]=ActorTrack(str(usd),names,p,q,a['provenance'])
        for side in ('left','right'):
            i=actors[actor_key].link_names.index(side+'_wrist_yaw_link');expected=mounted_hand(original.actors[side],actors[actor_key].positions[:,i],actors[actor_key].quaternions_wxyz[:,i],report['mounts'][side])
            if not np.allclose(expected.positions,actors[side].positions,atol=1e-10) or not np.allclose(expected.quaternions_wxyz,actors[side].quaternions_wxyz,atol=1e-10):raise ValueError('Hand detached from humanoid wrist or supplied target articulation changed')
        if 'object' in original.actors:
            if not np.array_equal(original.actors['object'].positions,actors['object'].positions) or not np.array_equal(original.actors['object'].quaternions_wxyz,actors['object'].quaternions_wxyz):raise ValueError('Supplied object target track changed')
    meta={**meta,'humanoid_evidence':artifact(report_path),'target_fit_gate':report['target_fit_gate'],'interaction_gate':report['interaction_gate']}
    return MotionTracks(original.fps,original.frame_count,actors,meta,indices,times)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=retarget(a.config,a.output);print(json.dumps({'status':r['status'],'frames':r['source_frames'],'diagnostics':{k:v for k,v in r['diagnostics'].items() if k!='fits'}}))

if __name__=='__main__':main()
