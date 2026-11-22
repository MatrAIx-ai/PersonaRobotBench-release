"""Fit ball initial poses to unchanged source hands; no launch velocity/forces.

Candidates have clear initial robot geometry and forecast physical contact
under gravity and the first original source interval. Forecast is a ranking,
not a success measurement; validate fitted scenes in Isaac separately.
"""
import argparse,hashlib,json,itertools,shutil
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom,UsdPhysics,Gf
from fit_racket_scene_objects import fingerprint,hull,depth,matrix_pose
from audit_initial_prop_overlaps import solid_points
ROOT=Path(__file__).resolve().parents[1]

def source_for(n):
 catalog=json.loads((ROOT/'motion_player/index.json').read_text())['samples'];pb=catalog[n-1]['playback'];bundle=ROOT/'outputs/recheck700_20261015/input/motion_player/bundles'/pb['bundle'];meta=json.loads((bundle/pb['metadata']).read_text());file=bundle/meta['motion']
 with np.load(file,allow_pickle=False) as data:source={k:data[k].copy() for k in data.files}
 return source,file,hashlib.sha256(file.read_bytes()).hexdigest()

def motion_matrices(stage,source,limit=5):
 cache=UsdGeom.XformCache();initial={str(p.GetPath()):np.asarray(cache.GetLocalToWorldTransform(p)).T for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if p.HasAPI(UsdPhysics.RigidBodyAPI)};names=list(source['g1_link_names']);times=source['target_times_seconds'];frames=[]
 mounts={side:{path:np.linalg.inv(initial['/World/Robot/'+side+'_wrist_yaw_link'])@m for path,m in initial.items() if '/'+side+'_hand/' in path} for side in ['left','right']}
 for i in range(len(times) if limit is None else min(limit,len(times))):
  frame={}
  for path,m in initial.items():
   name=path.rsplit('/',1)[-1]
   if name in names:
    k=names.index(name);m=np.eye(4);m[:3,:3]=Rotation.from_quat(source['g1_quaternions_wxyz'][i,k][[1,2,3,0]]).as_matrix();m[:3,3]=source['g1_positions_m'][i,k]
   frame[path]=m
  for side,entries in mounts.items():
   for path,relative in entries.items():frame[path]=frame['/World/Robot/'+side+'_wrist_yaw_link']@relative
  frames.append(frame)
 return initial,frames,times[:len(frames)]

def robot_solids(stage,source):
 initial,frames,times=motion_matrices(stage,source);cache=UsdGeom.XformCache();solids=[]
 for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
  if not(p.HasAPI(UsdPhysics.CollisionAPI) and p.IsA(UsdGeom.Boundable) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()!=False):continue
  owner=p
  while not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
  owner=str(owner.GetPath());points=solid_points(p,cache);inv=np.linalg.inv(initial[owner]);local=(np.c_[points,np.ones(len(points))]@inv.T)[:,:3];shape=hull(points);shape.update(path=str(p.GetPath()),owner=owner,local=local,hand='/left_hand/' in owner or '/right_hand/' in owner,future=[hull(local@m[:3,:3].T+m[:3,3]) for m in [f[owner] for f in frames]]) ;solids.append(shape)
 return solids,frames,times

def cylinder_points(center,radius,height):
 theta=np.arange(32)*2*np.pi/32;r=radius/np.cos(np.pi/32)
 return np.array([[r*np.cos(t),r*np.sin(t),z] for z in [-height/2,height/2] for t in theta])+center

def tee_parts(center,radius,floor):
 top=center[2]-radius;cap=min(.025,radius*.45);height=top-floor-.012
 return [('Base',np.r_[center[:2],floor+.006],max(.035,cap*2),.012),('Stem',np.r_[center[:2],floor+.012+height/2],.008,height),('Top',np.r_[center[:2],top-.003],cap,.006)]

def fit_tee_balls(file,out,whole_path=False):
 n=int(file.parent.name);source,motion,sha=source_for(n);stage=Usd.Stage.Open(Usd.Stage.Open(str(file)).Flatten());before=fingerprint(stage);cache=UsdGeom.XformCache();robot,_,_=robot_solids(stage,source);initial,frames,times=motion_matrices(stage,source,limit=None);floor=float(solid_points(stage.GetPrimAtPath('/World/Floor'),cache)[:,2].max());hands=[r for r in robot if r['hand'] and any(s in r['path'] for s in ['palm_link','index_1_link','middle_1_link'])];stand_path='/World/Supports/equipment_stand';stage.RemovePrim(stand_path);UsdGeom.Xform.Define(stage,stand_path);objects=[p for p in stage.GetPrimAtPath('/World/Objects').GetChildren() if p.HasAPI(UsdPhysics.RigidBodyAPI)];chosen=[];records=[]
 trajectories=[]
 if whole_path:
  for body in robot:
   bounds=body['local'];corners=np.array(list(itertools.product(*zip(bounds.min(0),bounds.max(0)))));matrices=np.array([frame[body['owner']] for frame in frames]);world=np.einsum('tij,vj->tvi',matrices[:,:3,:3],corners)+matrices[:,:3,3][:,None,:];trajectories.append((body,matrices,world.min(1),world.max(1)))
 def path_clear(shapes):
  for shape in shapes:
   for body,matrices,lo,hi in trajectories:
    indices=np.where(np.all(lo<=shape['hi'],axis=1)&np.all(hi>=shape['lo'],axis=1))[0]
    for index in indices:
     m=matrices[index];moving=hull(body['local']@m[:3,:3].T+m[:3,3])
     if depth(shape,moving)>.0003:return False
  return True
 directions=[np.array(v,float)/np.linalg.norm(v) for v in [(0,0,-1),(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(1,0,-1),(-1,0,-1),(0,1,-1),(0,-1,-1)]]
 for j,obj in enumerate(objects):
  ball_prim=next(v for v in Usd.PrimRange(obj) if v.IsA(UsdGeom.Sphere) and v.HasAPI(UsdPhysics.CollisionAPI));radius=float(UsdGeom.Sphere(ball_prim).GetRadiusAttr().Get());old=np.asarray(cache.GetLocalToWorldTransform(obj)).T;points=solid_points(ball_prim,cache)-old[:3,3];candidates=[]
  for k in range(3,len(times)-1,3):
   if times[k]-times[0]>1.6:break
   for hand in hands:
    if len(objects)>1 and (('/left_hand/' in hand['owner'])!=(j%2==0)):continue
    m=frames[k][hand['owner']];next_m=frames[k+1][hand['owner']];vertices=hand['local']@m[:3,:3].T+m[:3,3]
    for direction in directions:
     dots=vertices@direction;local_contact=hand['local'][dots>=dots.max()-.0002].mean(0);contact=m[:3,:3]@local_contact+m[:3,3];next_contact=next_m[:3,:3]@local_contact+next_m[:3,3];approach=float((next_contact-contact)@direction/(times[k+1]-times[k]))
     if approach<.05:continue
     center=contact+direction*(radius+.00015)
     if center[2]-radius<floor+.13 or any(np.linalg.norm(center-p)<radius+r+.012 for p,r in chosen):continue
     ball=hull(points+center)
     if any(depth(ball,r)>1e-8 for r in robot):continue
     parts=tee_parts(center,-float(points[:,2].min())+.0002,floor)
     if any(depth(hull(cylinder_points(c,r,h)),hull(points/radius*old_r+old_p))>1e-8 for _,c,r,h in parts for old_p,old_r in chosen):continue
     if any(depth(ball,hull(cylinder_points(c,r,h)))>1e-8 for old_p,old_r in chosen for _,c,r,h in tee_parts(old_p,old_r*1.02+.0002,floor)):continue
     if any(depth(hull(cylinder_points(c,r,h)),body)>1e-8 for _,c,r,h in parts for body in robot):continue
     score=min(approach,1.5)-.04*float(times[k]-times[0]);candidates.append((score,center,k,hand,approach,parts))
  assert candidates,'No clear static tee intersecting a source hand stroke'
  candidates.sort(key=lambda r:-r[0]);selection=None
  for candidate in candidates:
   _,center,k,hand,approach,parts=candidate
   # A hand must reach the ball without the support occupying the same space.
   contact_shapes=[hull(body['local']@frames[k][body['owner']][:3,:3].T+frames[k][body['owner']][:3,3]) for body in robot]
   if any(depth(hull(cylinder_points(c,r,h)),body)>1e-8 for _,c,r,h in parts for body in contact_shapes):continue
   if whole_path and not path_clear([hull(cylinder_points(c,r,h)) for _,c,r,h in parts]):continue
   selection=candidate;break
  assert selection,'Every reachable ball candidate has a colliding stand'
  _,center,k,hand,approach,parts=selection;m=old.copy();m[:3,3]=center;matrix_pose(obj,m);UsdPhysics.RigidBodyAPI(obj).CreateVelocityAttr(Gf.Vec3f(0));UsdPhysics.RigidBodyAPI(obj).CreateAngularVelocityAttr(Gf.Vec3f(0));chosen.append((center,radius))
  for part,c,r,h in parts:
   v=UsdGeom.Cylinder.Define(stage,stand_path+f'/{part}_{j}');v.CreateAxisAttr('Z');v.CreateRadiusAttr(r);v.CreateHeightAttr(h);v.AddTranslateOp().Set(Gf.Vec3d(*map(float,c)));v.CreateDisplayColorAttr([(.38,.43,.47)]);UsdPhysics.CollisionAPI.Apply(v.GetPrim()).CreateCollisionEnabledAttr(True)
  records.append(dict(object=str(obj.GetName()),initial_position_m=center.tolist(),radius_m=radius,planned_contact_time_s=float(times[k]),planned_hand=hand['path'],planned_hand_approach_m_s=approach,candidate_count=len(candidates),initial_velocity_m_s=[0,0,0],support='stationary open ball tee; no launch, tracking or bonds',contact_physically_validated=False))
 assert fingerprint(stage)==before and hashlib.sha256(motion.read_bytes()).hexdigest()==sha;out.mkdir(parents=True,exist_ok=True);stage.GetRootLayer().Export(str(out/'initial.usdc'));shutil.copy2(file.parent/'private_scoring_config.json',out/'private_scoring_config.json');result=dict(number=n,scope='STATIC OBJECT/TEE INITIAL STATE ONLY; CONTACT FORECAST NOT SUCCESS',robot_prims_unchanged=True,fingers_changed=False,source_motion_sha256=sha,source_motion_and_timestamps_edited=False,robot_prim_sha256_before=before,robot_prim_sha256_after=before,collision_shapes_disabled=False,objects=records);(out/'fit.json').write_text(json.dumps(result,indent=2)+'\n');return result

def fit_balls(file,out):
 n=int(file.parent.name);source,motion,sha=source_for(n);stage=Usd.Stage.Open(Usd.Stage.Open(str(file)).Flatten());before=fingerprint(stage);cache=UsdGeom.XformCache();robot,frames,times=robot_solids(stage,source);hands=[r for r in robot if r['hand']];floor_top=float(solid_points(stage.GetPrimAtPath('/World/Floor'),cache)[:,2].max());stand=stage.GetPrimAtPath('/World/Supports/equipment_stand')
 if stand:stand.SetActive(False)
 objects=[p for p in stage.GetPrimAtPath('/World/Objects').GetChildren() if p.HasAPI(UsdPhysics.RigidBodyAPI)];chosen=[];records=[]
 directions=[np.array(v,float)/np.linalg.norm(v) for v in itertools.product([-1,0,1],repeat=3) if any(v)];directions.sort(key=lambda d:-d[2])
 for obj in objects:
  colliders=[p for p in Usd.PrimRange(obj) if p.HasAPI(UsdPhysics.CollisionAPI) and p.IsA(UsdGeom.Sphere)];assert len(colliders)==1,'Expected a single spherical ball collider';old=np.asarray(cache.GetLocalToWorldTransform(obj)).T;points=solid_points(colliders[0],cache)-old[:3,3];radius=float(UsdGeom.Sphere(colliders[0]).GetRadiusAttr().Get());candidates=[];seen=set()
  for hand in hands:
   vertices=hand['points']
   for direction in directions:
    dots=vertices@direction;contact=vertices[dots>=dots.max()-.0002].mean(0);center=contact+direction*(radius+.00015);key=tuple(np.round(center,5))
    if key in seen:continue
    seen.add(key)
    if center[2]-radius<floor_top+.002 or any(np.linalg.norm(center-p)<radius+r+.003 for p,r in chosen):continue
    ball=hull(points+center)
    if any(depth(ball,r)>1e-8 for r in robot):continue
    # Keep actual hand surfaces inside the material contact-offset envelope.
    near=max(depth(ball,r) for r in hands)
    if near<-.0006:continue
    forecast=[]
    for k in [1,2,3]:
     if k>=len(times):continue
     t=float(times[k]-times[0]);free=hull(points+center+[0,0,-4.905*t*t]);forecast.append(max(depth(free,r['future'][k]) for r in hands))
    # Positive forecast indicates collision along untouched source motion.
    score=max(forecast[:2],default=-1)+.15*sum(max(v,0) for v in forecast)+direction[2]*.0005
    candidates.append((score,center,hand['path'],near,forecast,direction))
  assert candidates,f'No collision-clear hand-near pose for {obj.GetName()}'
  candidates.sort(key=lambda x:-x[0]);score,center,hand_path,near,forecast,direction=candidates[0];m=old.copy();m[:3,3]=center;matrix_pose(obj,m);UsdPhysics.RigidBodyAPI(obj).CreateVelocityAttr(Gf.Vec3f(0));UsdPhysics.RigidBodyAPI(obj).CreateAngularVelocityAttr(Gf.Vec3f(0));chosen.append((center,radius));records.append(dict(object=str(obj.GetName()),initial_position_m=center.tolist(),radius_m=radius,near_hand_collider=hand_path,signed_initial_overlap_radius_m=near,gravity_source_contact_forecast_m=forecast,candidate_count=len(candidates),initial_velocity_m_s=[0,0,0],contact_physically_validated=False))
 assert fingerprint(stage)==before;assert hashlib.sha256(motion.read_bytes()).hexdigest()==sha
 out.mkdir(parents=True,exist_ok=True);stage.GetRootLayer().Export(str(out/'initial.usdc'));shutil.copy2(file.parent/'private_scoring_config.json',out/'private_scoring_config.json');result=dict(number=n,scope='OBJECT_INITIAL_STATE_ONLY; CONTACT FORECAST NOT SUCCESS',robot_prims_unchanged=True,fingers_changed=False,source_motion_sha256=sha,source_motion_and_timestamps_edited=False,original_timestamp_sha256=hashlib.sha256(source['target_times_seconds'].tobytes()).hexdigest(),robot_prim_sha256_before=before,robot_prim_sha256_after=before,collision_shapes_disabled=False,unused_stand_removed=True,objects=records);(out/'fit.json').write_text(json.dumps(result,indent=2)+'\n');return result

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--numbers',type=int,nargs='+',required=True);p.add_argument('--tee',action='store_true');p.add_argument('--whole-path',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);rows=[]
 for n in a.numbers:
  try:r=fit_tee_balls(a.input/f'{n:03d}'/'private_initial_scene.usdc',a.output/f'{n:03d}',a.whole_path) if a.tee else fit_balls(a.input/f'{n:03d}'/'private_initial_scene.usdc',a.output/f'{n:03d}')
  except Exception as error:
   import traceback
   r=dict(number=n,status='FAIL',error=traceback.format_exc())
  rows.append(r);print(json.dumps(r),flush=True)
 (a.output/('summary_'+'_'.join(map(str,a.numbers))+'.json')).write_text(json.dumps(rows,indent=2)+'\n')
