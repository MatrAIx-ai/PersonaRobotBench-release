"""Read-only native/SLERP collision audit against static scene boxes.

Uses original convex mesh hulls, conservative cylinder bounds and face-axis
SAT. Four samples per native interval are a bounded temporal diagnostic.
"""
import argparse,hashlib,json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom,UsdPhysics
from source_pose_sampling import between_positions,between_quaternions
from source_pour_geometry import box_hull_gap
from audit_initial_prop_overlaps import solid_points

p=argparse.ArgumentParser();p.add_argument('--scenes',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--numbers',type=int,nargs='+');p.add_argument('--subdivisions',type=int,default=4);a=p.parse_args();assert a.subdivisions>=1;rows=[]
for row in json.loads((a.scenes/'scene_index.json').read_text()):
    if a.numbers and row['number'] not in a.numbers:continue
    case=json.loads((Path(row['scene']).parent/'case.json').read_text());motion=Path(case['motion_path']);before=hashlib.sha256(motion.read_bytes()).hexdigest();assert before==case['motion_sha256'];source=np.load(motion,allow_pickle=False);times=source['target_times_seconds'];assert times.tolist()==case['source_timestamps_s'];stage=Usd.Stage.Open(row['scene']);cache=UsdGeom.XformCache(0);boxes=[];meshes=[];owners={}
    for actor in case['actors']:
        for i,name in enumerate(source[actor+'_link_names'].tolist()):owners[case['actor_prim_paths'][actor][name]]=(actor,i)
    for prim in stage.Traverse():
        path=str(prim.GetPath())
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()==False:continue
        m=np.asarray(cache.GetLocalToWorldTransform(prim)).T
        if '/SourceSceneCandidate/' in path and (prim.IsA(UsdGeom.Cube) or prim.IsA(UsdGeom.Cylinder)):
            if prim.IsA(UsdGeom.Cube):half=np.repeat(float(UsdGeom.Cube(prim).GetSizeAttr().Get())/2,3)
            else:
                obj=UsdGeom.Cylinder(prim);half=np.repeat(float(obj.GetRadiusAttr().Get()),3);half['XYZ'.index(str(obj.GetAxisAttr().Get()))]=float(obj.GetHeightAttr().Get())/2
            scale=np.linalg.norm(m[:3,:3],axis=0);rotation=m[:3,:3]/scale;half=half*scale;boxes.append({'path':path,'center':m[:3,3],'rotation':rotation,'half':half,'extent':abs(rotation)@half,'static':'/Objects/' not in path})
        elif '/Actors/' in path:
            owner=prim
            while owner and str(owner.GetPath()) not in owners:owner=owner.GetParent()
            assert owner,'Collision shape has no archived pose owner: '+path
            actor,i=owners[str(owner.GetPath())];q=source[actor+'_quaternions_wxyz'][0,i];r=Rotation.from_quat(q[[1,2,3,0]]);world=solid_points(prim,cache);local=r.inv().apply(world-source[actor+'_positions_m'][0,i]);h=ConvexHull(local);vertices=local[h.vertices];axes=h.equations[:,:3];meshes.append({'path':path,'actor':actor,'index':i,'vertices':vertices,'axes':axes,'lower':(vertices@axes.T).min(0),'upper':-h.equations[:,3],'center':(local.min(0)+local.max(0))/2,'half':np.ptp(local,axis=0)/2})
    collider_types=Counter(str(stage.GetPrimAtPath(item['path']).GetTypeName()) for item in meshes)
    overlaps=[];sample_count=0;near_gap=np.inf
    for frame,t in enumerate(times):
        for step in range(a.subdivisions if frame+1<len(times) else 1):
            fraction=step/a.subdivisions;sample_t=float(t+(times[frame+1]-t)*fraction) if frame+1<len(times) else float(t);sample_count+=1;poses={}
            for actor in case['actors']:
                pos=source[actor+'_positions_m'][frame];q=source[actor+'_quaternions_wxyz'][frame]
                if step:pos=between_positions(pos,source[actor+'_positions_m'][frame+1],fraction);q=between_quaternions(q,source[actor+'_quaternions_wxyz'][frame+1],fraction)
                poses[actor]=(pos,Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix())
            for mesh in meshes:
                ps,rs=poses[mesh['actor']];position=ps[mesh['index']];r=rs[mesh['index']];center=r@mesh['center']+position;extent=abs(r)@mesh['half'];candidates=[b for b in boxes if (sample_count==1 or b['static']) and np.all(b['center']+b['extent']>=center-extent-.01) and np.all(b['center']-b['extent']<=center+extent+.01)]
                if not candidates:continue
                vertices=mesh['vertices']@r.T+position;axes=mesh['axes']@r.T;offset=position@axes.T;gap,_=box_hull_gap(vertices,axes,mesh['lower']+offset,mesh['upper']+offset,np.array([b['center'] for b in candidates]),np.array([b['rotation'] for b in candidates]),np.array([b['half'] for b in candidates]))
                for b,g in zip(candidates,gap):
                    if b['static']:near_gap=min(near_gap,float(g))
                    if g<-.0003:overlaps.append({'t':sample_t,'native_frame':frame,'interval_fraction':fraction,'source_mesh':mesh['path'],'scene_shape':b['path'],'conservative_penetration_m':float(-g)})
    result={'number':row['number'],'source_sha256':before,'source_unchanged':hashlib.sha256(motion.read_bytes()).hexdigest()==before,'native_frames':len(times),'subdivisions_per_native_interval':a.subdivisions,'sample_count':sample_count,'source_collider_meshes':len(meshes),'minimum_queried_static_separating_axis_gap_m':float(near_gap) if np.isfinite(near_gap) else None,'possible_overlaps':overlaps,'scope':'Finite temporal sampling of conservative mesh/box SAT; not a continuous-time proof or PhysX cooked-hull inspection','status':'FAIL' if overlaps else 'PASS'};rows.append(result);print(row['number'],result['status'],sample_count,'samples',len(overlaps),'potential overlaps',flush=True)
    result['source_colliders_checked']=len(meshes);result['source_collider_meshes']=collider_types['Mesh'];result['source_collider_type_counts']=dict(collider_types)
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(rows,indent=2))
