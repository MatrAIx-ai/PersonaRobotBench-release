#!/usr/bin/env python3
"""Independent source-pixel/USD audit and isolated authored support controls.

This is a diagnostic executable, not benchmark task-success evaluation.
It never starts Isaac, renders, publishes, or modifies source data.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(name,'4')
import numpy as np


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def artifact(path):return {'path':str(Path(path).resolve()),'sha256':sha(path)}
def save(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def checked(ref):
    path=Path(ref['path']).resolve(strict=True)
    if not path.is_file() or sha(path)!=ref['sha256']:raise ValueError('Artifact SHA mismatch: '+str(path))
    return path


def classify_dense_face_boxes(face_pixels,mask):
    """Independent integral-image audit of every pixel under triangle boxes."""
    p=np.asarray(face_pixels)
    if p.ndim!=3 or p.shape[1:]!=(3,2) or not np.array_equal(p,p.astype(int)):
        raise ValueError('Require integral original triangle-pixel coordinates')
    p=p.astype(int);mask=np.asarray(mask,bool)
    if mask.ndim!=2 or (p<0).any() or (p[...,0]>=mask.shape[1]).any() or (p[...,1]>=mask.shape[0]).any():
        raise ValueError('Source pixel outside mask')
    low=p.min(axis=1);high=p.max(axis=1)+1
    integral=np.pad(mask.astype(np.int64),((1,0),(1,0))).cumsum(0).cumsum(1)
    count=integral[high[:,1],high[:,0]]-integral[low[:,1],high[:,0]]-integral[high[:,1],low[:,0]]+integral[low[:,1],low[:,0]]
    area=np.prod(high-low,axis=1)
    return np.where(count==area,1,np.where(count==0,0,-1))


def validate_partition(face_count,table,background,discarded):
    groups=[np.asarray(x) for x in (table,background,discarded)]
    if any(x.ndim!=1 or not np.array_equal(x,x.astype(int)) for x in groups):raise ValueError('Face IDs must be integer arrays')
    allids=np.concatenate(groups).astype(int)
    if len(allids)!=face_count or not np.array_equal(np.sort(allids),np.arange(face_count)):
        raise ValueError('Original faces duplicated, missing, or out of bounds')
    return True


def proper_axes(rotation):
    r=np.asarray(rotation,float)
    if r.shape!=(3,3) or not np.isfinite(r).all() or not np.allclose(r.T@r,np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(r),1.,atol=1e-6):
        raise ValueError('Collider axes must form a proper orthonormal frame')
    return r


def simulate_support(center,axes,half_size,condition,support_xy_local=None):
    """One-second normal-gravity diagnostic of only the estimated cuboid."""
    import mujoco
    from scipy.spatial.transform import Rotation
    axes=proper_axes(axes);center=np.asarray(center,float);half=np.asarray(half_size,float)
    if center.shape!=(3,) or half.shape!=(3,) or not np.isfinite(np.r_[center,half]).all() or (half<=0).any():
        raise ValueError('Invalid cuboid')
    if condition not in ('table','no_table','collision_disabled','outside_footprint'):raise ValueError('Unknown condition')
    normal=axes[:,2];radius=min(.015,float(half[:2].min())*.1)
    if radius<.001:raise ValueError('Cuboid too small for bounded authored probe')
    top=center+normal*half[2]
    xy=np.zeros(2) if support_xy_local is None else np.asarray(support_xy_local,float)
    if xy.shape!=(2,) or not np.isfinite(xy).all() or np.any(abs(xy)+radius>=half[:2]):raise ValueError('Support point must lie inside bounded cuboid footprint')
    start=top+axes[:,:2]@xy+normal*(radius+.10)
    if condition=='outside_footprint':start=top+axes[:,0]*(half[0]+radius+.05)+normal*(radius+.10)
    quat=Rotation.from_matrix(axes).as_quat(scalar_first=True)
    vector=lambda x:' '.join(str(float(v)) for v in x)
    table='' if condition=='no_table' else f'<geom name="table" type="box" pos="{vector(center)}" quat="{vector(quat)}" size="{vector(half)}" contype="{0 if condition=="collision_disabled" else 1}" conaffinity="{0 if condition=="collision_disabled" else 1}" friction="0 0 0"/>'
    xml=f'<mujoco model="authored_table_support"><option timestep="0.0005" gravity="{vector(-normal*9.81)}" integrator="implicitfast" iterations="100" tolerance="1e-10"/><default><geom solref="0.001 1" solimp="0.99 0.999 0.001"/></default><worldbody>{table}<body name="probe" pos="{vector(start)}"><freejoint/><geom name="probe" type="sphere" size="{radius}" mass="0.05" friction="0 0 0"/></body></worldbody></mujoco>'
    model=mujoco.MjModel.from_xml_string(xml);data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    if data.ncon or model.neq or model.nmocap:raise ValueError('Invalid initial contacts/constraints')
    bid=model.body('probe').id;initial=data.xpos[bid].copy();records=[];contact_steps=0;max_depth=0.
    for i in range(2000):
        mujoco.mj_step(model,data);mujoco.mj_forward(model,data)
        if not np.isfinite(data.qpos).all() or abs(data.time-(i+1)*.0005)>1e-8:raise ValueError('Simulation unstable/reset')
        count=0;force=0.
        for ci in range(data.ncon):
            c=data.contact[ci]
            if c.efc_address<0:continue
            f=np.zeros(6);mujoco.mj_contactForce(model,data,ci,f);count+=1;force+=max(0.,f[0]);max_depth=max(max_depth,max(0.,-float(c.dist)))
        contact_steps+=int(count>0)
        if i%20==0 or i==1999:records.append([data.time,float((data.xpos[bid]-top)@normal),float((initial-data.xpos[bid])@normal),count,float(force)])
    if any(w.number for w in data.warning):raise ValueError('Simulation warning')
    height=float((data.xpos[bid]-top)@normal);drop=float((initial-data.xpos[bid])@normal)
    speed=float(np.linalg.norm(data.qvel[:3]));contact=float(records[-1][-1])
    if condition=='table':gate=bool(abs(height-radius)<=.001 and speed<=.01 and contact>.1 and max_depth<=.001)
    else:gate=bool(abs(drop-4.905)<=.015 and contact_steps==0)
    report={'status':'PASS_AUTHORED_COMPONENT_CONTROL' if gate else 'FAIL_COMPONENT_CONTROL','condition':condition,
        'simulated_seconds':float(data.time),'normal_height_final_m':height,'probe_radius_m':radius,'normal_drop_m':drop,
        'final_speed_m_s':speed,'contact_steps':contact_steps,'final_normal_contact_force_N':contact,'maximum_penetration_m':max_depth,
        'authored_probe_mass_kg':.05,'authored_gravity_world_m_s2':(-normal*9.81).tolist(),
        'support_xy_local_m':xy.tolist(),
        'authored_contact_parameters':{'timestep_s':.0005,'solref':[.001,1.],'solimp':[.99,.999,.001]},
        'gravity_kind':'authored estimated-table normal; not calibrated recorded gravity',
        'object_pose_initialized_once':True,'state_following_or_weld':False,'primary_metric':'NOT_EVALUATED'}
    return report,np.asarray(records),xml


def audit_geometry(evidence_path,output):
    from PIL import Image
    from pxr import Usd,UsdGeom,UsdPhysics
    import subprocess
    output.mkdir(parents=True,exist_ok=False)
    report={'status':'RUNNING','object_evidence':artifact(evidence_path),'primary_metric':'NOT_EVALUATED'}
    try:
        source=json.loads(evidence_path.read_text())
        if source['status']!='PASS_VISIBLE_OBJECT_EXTRACTION':raise ValueError('Object extraction not completed')
        artifacts=source['source_artifacts'];paths={k:checked(v) for k,v in artifacts.items()}
        checked(source['config']);base=json.loads(checked(source['source_geometry_evidence']).read_text());checked(source['table_mask_evidence'])
        for key in ['dataset','sample_id','user_id','semantic_action','source_motion_sha256','source_video_sha256','source_frame']:
            if source[key]!=base[key]:raise ValueError('Source identity/frame binding differs: '+key)
        if sha(source['source_manifest'])!=source['source_manifest_sha256']:raise ValueError('Source identity manifest changed')
        replay=json.loads(paths['accepted_replay'].read_text())
        for key in ['sample_id','user_id','semantic_action']:
            if replay[key]!=source[key]:raise ValueError('Object metadata differs from accepted motion: '+key)
        for entry in source['objects']+[source['background']]:checked(entry['usd'])
        video=Path(source['source_video']);
        if sha(video)!=source['source_video_sha256']:raise ValueError('Video binding changed')
        mask=np.asarray(Image.open(checked(source['reviewed_table_mask'])))!=0
        foreground=np.asarray(Image.open(paths['foreground_mask']))!=0
        if (mask&foreground).any():raise ValueError('Table mask overlaps excluded foreground pixels')
        rgb=np.asarray(Image.open(paths['rgb']).convert('RGB'));height,width=rgb.shape[:2]
        if mask.shape!=(height,width):raise ValueError('Mask/RGB size mismatch')
        frame=int(source['source_frame']['local_frame_zero_based'])
        decoded=subprocess.run(['ffmpeg','-v','error','-i',str(video),'-vf',f'select=eq(n\\,{frame})','-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],capture_output=True,check=True).stdout
        if len(decoded)!=rgb.size:raise ValueError('Actual source video frame dimensions differ')
        decoded=np.frombuffer(decoded,np.uint8).reshape(rgb.shape)
        image_error=np.abs(decoded.astype(np.int16)-rgb.astype(np.int16))
        if image_error.max()!=0:raise ValueError('Source RGB is not exact decoded selected video frame')
        mapping=np.load(checked(source['partition']['mapping']),allow_pickle=False)
        vertices=mapping['original_vertices_world_m'];faces=mapping['original_faces'];pixels=mapping['source_pixels_xy'];uv=mapping['original_uv']
        ids={k:mapping[k] for k in ['table_face_ids','background_face_ids','discarded_face_ids']}
        validate_partition(len(faces),ids['table_face_ids'],ids['background_face_ids'],ids['discarded_face_ids'])
        classification=classify_dense_face_boxes(pixels[faces],mask)
        for key,label in [('table_face_ids',1),('background_face_ids',0),('discarded_face_ids',-1)]:
            if not np.array_equal(ids[key],np.flatnonzero(classification==label)):raise ValueError('Dense original-pixel face classification differs: '+key)
        if np.any(classify_dense_face_boxes(pixels[faces],foreground)!=0):raise ValueError('Original retained mesh bridges excluded foreground')
        rotation=proper_axes(source['camera_to_replay_rotation']);translation=np.asarray(source['camera_to_replay_translation'])
        if 'points' not in paths:raise ValueError('This current audit requires original pointmap binding')
        points=np.load(paths['points'],mmap_mode='r');expected=points[pixels[:,1],pixels[:,0]]@rotation.T+translation
        point_error=float(np.abs(vertices-expected).max())
        if point_error>2e-6:raise ValueError('Original points→world mapping differs')
        cam=(vertices-translation)@rotation;k=source['intrinsics']
        projected=np.c_[cam[:,0]/cam[:,2]*k['fx']+k['cx'],cam[:,1]/cam[:,2]*k['fy']+k['cy']]
        projection_error=float(np.linalg.norm(projected-(pixels+.5),axis=1).max())
        if projection_error>.01:raise ValueError('Wrong camera calibration or pixel convention')
        expecteduv=(pixels+.5)/[width,height];expecteduv[:,1]=1-expecteduv[:,1]
        if not np.allclose(uv,expecteduv,atol=1e-7,rtol=0):raise ValueError('Wrong source UV correspondence')
        stage=Usd.Stage.Open(str(checked(source['composed_scene'])));cache=UsdGeom.XformCache()
        if UsdGeom.GetStageUpAxis(stage)!='Z' or UsdGeom.GetStageMetersPerUnit(stage)!=1.:raise ValueError('USD stage units/upAxis incorrect')
        expectedmeshpaths={source['objects'][0]['scene_observed_mesh_path'],source['background']['scene_observed_mesh_path']}
        actualmeshpaths={str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)}
        if expectedmeshpaths!=actualmeshpaths:raise ValueError('Extra/missing composed mesh, possible unpartitioned duplicate source')
        mesh_checks=[]
        for entry,key in [(source['objects'][0],'table_face_ids'),(source['background'],'background_face_ids')]:
            prim=stage.GetPrimAtPath(entry['scene_observed_mesh_path']);mesh=UsdGeom.Mesh(prim)
            local=np.asarray(mesh.GetPointsAttr().Get(),float);counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get())
            idx=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),int)
            if not (counts==3).all():raise ValueError('Non-triangular output surface')
            idx=idx.reshape(-1,3);matrix=np.asarray(cache.GetLocalToWorldTransform(prim))
            world=(np.c_[local,np.ones(len(local))]@matrix)[:,:3]
            target=vertices[faces[ids[key]]]
            if target.shape!=world[idx].shape:raise ValueError('Output face count changed')
            error=float(np.abs(world[idx]-target).max())
            if error>2e-6:raise ValueError('Composed object pose/geometry differs from bound original triangles')
            outuv=np.asarray(UsdGeom.PrimvarsAPI(mesh).GetPrimvar('st').Get(),float)
            if not np.allclose(outuv[idx],uv[faces[ids[key]]],atol=1e-7,rtol=0):raise ValueError('Partitioned source texture UV changed')
            mesh_checks.append({'prim':str(prim.GetPath()),'triangles':len(idx),'maximum_triangle_coordinate_error_m':error})
        texture_paths=[]
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):raise ValueError('Extracted source scene unexpectedly contains dynamic rigid body')
            attr=prim.GetAttribute('inputs:file')
            if attr and attr.Get():
                value=attr.Get();path=Path(value.resolvedPath or value.path).resolve(strict=True)
                if path!=paths['rgb']:raise ValueError('Composed asset references unrelated texture')
                texture_paths.append(str(path))
        if len(texture_paths)!=2:raise ValueError('Expected one exact source texture per object')
        item=source['objects'][0];plane=item['plane'];transform=np.asarray(plane['local_to_world']);axes=proper_axes(transform[:3,:3]);origin=transform[:3,3]
        tablevids=np.unique(faces[ids['table_face_ids']]);tablepoints=vertices[tablevids];tablepixels=pixels[tablevids]
        hold=((tablepixels[:,0]//32+3*(tablepixels[:,1]//32))%5)==0
        if not np.array_equal(hold,mapping['table_plane_holdout']):raise ValueError('Held-out spatial blocks were changed')
        residual=np.abs((tablepoints-origin)@axes[:,2]);holdrms=float(np.sqrt(np.mean(residual[hold]**2)));holdp95=float(np.percentile(residual[hold],95))
        if abs(holdrms-plane['holdout']['rms_m'])>1e-9 or abs(holdp95-plane['holdout']['p95_m'])>1e-9:raise ValueError('Held-out plane error disagrees with exported evidence')
        collider=item['collider'];collider_report=None
        if collider['status']=='AUTHORED_STATIC_PROXY_ENABLED':
            if not (holdrms<=.015 and holdp95<=.025 and plane['passed']):raise ValueError('Collider created despite failed strict plane gate')
            prim=stage.GetPrimAtPath(collider['scene_prim_path']);box=UsdGeom.Cube(prim)
            if not box or not prim.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():raise ValueError('Static cuboid collision schema absent/disabled')
            if UsdGeom.Imageable(prim).ComputeVisibility()!='invisible':raise ValueError('Authored hidden cuboid is incorrectly visible as recovered data')
            matrix=np.asarray(cache.GetLocalToWorldTransform(prim));size=float(box.GetSizeAttr().Get())
            linear=matrix[:3,:3].T;full_size=np.linalg.norm(linear,axis=0)*size
            actual_axes=proper_axes(linear/np.linalg.norm(linear,axis=0));center=matrix[3,:3]
            parameters=collider['parameters'];expectedcenter=axes@np.asarray(parameters['center_local_m'])+origin
            if not np.allclose(center,expectedcenter,atol=1e-7) or not np.allclose(full_size,parameters['size_local_m'],atol=1e-7) or not np.allclose(actual_axes,axes,atol=1e-7):raise ValueError('Actual composed cuboid does not match declared plane/extent')
            planeheight=float((center+axes[:,2]*full_size[2]/2-origin)@axes[:,2])
            if abs(planeheight)>1e-7:raise ValueError('Cuboid top offset from fitted support plane')
            collider_report={'center_world_m':center.tolist(),'axes_world_columns':actual_axes.tolist(),'half_size_m':(full_size/2).tolist(),
                'authored_hidden_thickness_m':collider['authored_hidden_thickness_m'],'static_collision_api':True,'visible':False,
                'plane_normal_angle_from_replay_Z_deg':float(np.degrees(np.arccos(np.clip(axes[2,2],-1,1)))),
                'gravity_measured':False,'support_scope':'Authored rectangle/hidden thickness, not measured full table.'}
        else:
            if any(p.HasAPI(UsdPhysics.CollisionAPI) for p in stage.Traverse()):raise ValueError('Failed plane gate still left a collision prim')
        report.update(status='PASS_INDEPENDENT_SOURCE_OBJECT_AUDIT',source_video_frame_exact_pixel_match=True,
            original_faces=len(faces),partition_counts={k:len(v) for k,v in ids.items()},duplicated_faces=0,
            maximum_pointmap_world_error_m=point_error,maximum_projection_error_px=projection_error,mesh_checks=mesh_checks,
            heldout_plane_rms_m=holdrms,heldout_plane_p95_m=holdp95,collider=collider_report,
            limitations=['Exact source face partition and predicted-plane consistency do not validate real-world scale, gravity or hidden shape.',
                'Any support simulation uses an authored rectangle, thickness, probe and gravity direction; it cannot establish human/robot task success.'])
    except Exception as exc:
        report.update(status='FAIL',error=f'{type(exc).__name__}: {exc}');raise
    finally:save(output/'geometry_audit.json',report)
    return report


def run_support(evidence_path,geometry_audit_path,output):
    audit=json.loads(geometry_audit_path.read_text())
    if audit['status']!='PASS_INDEPENDENT_SOURCE_OBJECT_AUDIT' or checked(audit['object_evidence'])!=evidence_path.resolve():
        raise ValueError('Require passing independent audit of the exact extracted objects')
    output.mkdir(parents=True,exist_ok=False)
    report={'status':'RUNNING','object_evidence':artifact(evidence_path),'geometry_audit':artifact(geometry_audit_path),'primary_metric':'NOT_EVALUATED','conditions':{}}
    try:
        collider=audit['collider']
        if collider is None:
            report.update(status='NOT_APPLICABLE_NO_GATED_COLLIDER',reason='Predicted plane gate failed; no physical support test is justified.')
            return report
        # Select an actually observed tabletop patch. The box center can project
        # into a removed hand/board hole and would test only authored completion.
        from PIL import Image
        from scipy.ndimage import distance_transform_edt
        source=json.loads(evidence_path.read_text());mapping=np.load(checked(source['partition']['mapping']))
        points=mapping['original_vertices_world_m'][mapping['table_vertex_ids']]
        pixels=mapping['source_pixels_xy'][mapping['table_vertex_ids']]
        axes=np.asarray(collider['axes_world_columns']);center=np.asarray(collider['center_world_m']);half=np.asarray(collider['half_size_m'])
        local=(points-center)@axes;radius=min(.015,float(half[:2].min())*.1)
        mask=np.asarray(Image.open(checked(source['reviewed_table_mask'])))!=0
        border=distance_transform_edt(mask)[pixels[:,1],pixels[:,0]]
        camera=(points-np.asarray(source['camera_to_replay_translation']))@np.asarray(source['camera_to_replay_rotation'])
        pixel_margin=np.ceil(radius*max(source['intrinsics']['fx'],source['intrinsics']['fy'])/camera[:,2])*2+2
        eligible=(np.abs(local[:,:2])+radius+.02<half[:2]).all(1)&(np.abs(local[:,2]-half[2])<=.005)&(border>=pixel_margin)
        if not eligible.any():raise ValueError('No observed interior source patch supports the bounded authored probe')
        candidates=np.flatnonzero(eligible);selected=int(candidates[np.argmin(np.linalg.norm(local[candidates,:2],axis=1))]);xy=local[selected,:2]
        report['source_support_patch']={'source_pixel_xy':pixels[selected].tolist(),'source_point_world_m':points[selected].tolist(),
            'plane_projected_support_world_m':(center+axes[:,:2]@xy+axes[:,2]*half[2]).tolist(),
            'source_point_to_fitted_plane_m':float(abs(local[selected,2]-half[2])),
            'mask_boundary_distance_px':float(border[selected]),'required_boundary_margin_px':int(pixel_margin[selected]),
            'derivation':'Nearest eligible originally observed tabletop point; plane projection is still a predicted support approximation.',
            'original_partition':source['partition']['mapping']}
        for condition in ['table','no_table','collision_disabled','outside_footprint']:
            r,records,xml=simulate_support(collider['center_world_m'],collider['axes_world_columns'],collider['half_size_m'],condition,xy)
            path=output/f'{condition}_trajectory.npz';np.savez_compressed(path,records=records)
            xmlpath=output/f'{condition}.xml';xmlpath.write_text(xml)
            r.update(trajectory=artifact(path),model_xml=artifact(xmlpath));report['conditions'][condition]=r
        report.update(status='PASS_AUTHORED_SUPPORT_DIAGNOSTIC' if all(r['status'].startswith('PASS') for r in report['conditions'].values()) else 'FAIL_SUPPORT_DIAGNOSTIC',
            collider=collider,engine='MuJoCo CPU; not an Isaac runtime validation',
            limitations=['Authored normal gravity and probe; no recovered physical coefficients or real gravity calibration.',
                'No hands, knife, cutting board, cucumber, robot, human motion, or personalized task outcome tested.'])
    except Exception as exc:report.update(status='FAIL',error=f'{type(exc).__name__}: {exc}');raise
    finally:save(output/'support_diagnostic.json',report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--objects-evidence',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mode',choices=['geometry','support'],default='geometry')
    parser.add_argument('--geometry-audit',type=Path)
    args=parser.parse_args()
    if args.mode=='geometry':result=audit_geometry(args.objects_evidence.resolve(),args.output.resolve())
    else:
        if args.geometry_audit is None:parser.error('Support mode requires --geometry-audit')
        result=run_support(args.objects_evidence.resolve(),args.geometry_audit.resolve(),args.output.resolve())
    print(json.dumps({'status':result['status'],'output':str(args.output)}))
    return 0 if result['status'].startswith(('PASS','NOT_APPLICABLE')) else 1


if __name__=='__main__':raise SystemExit(main())
