"""CPU prop-only racket fit against immutable, neutral-hand source scenes.

Runs on CS01. It moves/resizes only the racket, removes its unused stand, and
places the unused tennis ball on the floor. Robot prims are fingerprinted before
and after. A collision-free fit is not a task-success claim.
"""
import argparse,hashlib,json,itertools
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom,UsdPhysics,Gf,Sdf
from audit_initial_prop_overlaps import solid_points

def fingerprint(stage):
    layer=Sdf.Layer.CreateAnonymous();Sdf.CopySpec(stage.Flatten(),'/World/Robot',layer,'/Robot')
    return hashlib.sha256(layer.ExportToString().encode()).hexdigest()

def hull(points):
    return {'points':points,'lo':points.min(0),'hi':points.max(0),'equations':ConvexHull(points).equations}

def depth(left,right,near=.001):
    gap=np.maximum(left['lo']-right['hi'],right['lo']-left['hi'])
    if gap.max()>near:return -float(gap.max())
    e=np.r_[left['equations'],right['equations']]
    result=linprog([0,0,0,-1],A_ub=np.c_[e[:,:3],np.ones(len(e))],b_ub=-e[:,3],bounds=[(None,None)]*4,method='highs')
    assert result.success,result.message
    return float(result.x[3])

def matrix_pose(prim,matrix):UsdGeom.Xformable(prim).MakeMatrixXform().Set(Gf.Matrix4d(matrix.T.tolist()))

def fit(file,out,radii=None,wide=False):
    stage=Usd.Stage.Open(Usd.Stage.Open(str(file)).Flatten());before=fingerprint(stage);cache=UsdGeom.XformCache();palm=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/Robot/right_hand/right_hand_palm_link'))).T;inv=np.linalg.inv(palm)
    robot=[]
    for v in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
        if not(v.HasAPI(UsdPhysics.CollisionAPI) and v.IsA(UsdGeom.Boundable) and UsdPhysics.CollisionAPI(v).GetCollisionEnabledAttr().Get()!=False):continue
        points=solid_points(v,cache);points=(np.c_[points,np.ones(len(points))]@inv.T)[:,:3];shape=hull(points);shape.update(path=str(v.GetPath()),hand='/right_hand/' in str(v.GetPath()));robot.append(shape)
    racket=stage.GetPrimAtPath('/World/Objects/tennis_racket');body_inv=np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(racket)).T);parts=[]
    for v in Usd.PrimRange(racket):
        if v.HasAPI(UsdPhysics.CollisionAPI) and v.IsA(UsdGeom.Boundable) and UsdPhysics.CollisionAPI(v).GetCollisionEnabledAttr().Get()!=False:
            points=solid_points(v,cache);local=(np.c_[points,np.ones(len(points))]@body_inv.T)[:,:3];parts.append((str(v.GetPath()),local))
    grip_points=next(points for path,points in parts if path.endswith('/Grip'));grip_center=(grip_points.min(0)+grip_points.max(0))/2
    candidates=[];attempts=0
    # The original neutral fingers are kept. Fit near their distal opening;
    # reject large hand overlap as well as all non-hand robot penetrations.
    for radius in (radii or [.016,.018,.0195,.020]):
      for x,y,z,angle,flip in itertools.product([.145,.165,.175,.195,.215] if wide else [.165,.175,.185,.195,.205],[-.020,0.,.020],[-.010,-.002,-.001,0.,.001,.002,.010] if wide else [-.010,0.,.010],[-90,-60,-30,-15,0,15,30,60,90,180] if wide else [-15,0,15],[0,180]):
        attempts+=1;rotation=Rotation.from_euler('zx',[angle,flip],degrees=True).as_matrix();center=np.array([x,y,z]);local=grip_points-grip_center;local[:,[0,2]]*=radius/.016;points=local@rotation.T+center;g=hull(points)
        touches=[];maximum=0.;reject=False
        for r in robot:
            d=depth(g,r)
            if d>-.00005:reject=True;break
            if r['hand'] and d>=-.0005:touches.append({'path':r['path'],'signed_overlap_radius_m':d})
            maximum=max(maximum,d)
        if reject:continue
        matrix=np.eye(4);matrix[:3,:3]=rotation;matrix[:3,3]=center-rotation@grip_center
        cost=-100*len(touches)+np.linalg.norm(center-[.18,0,0])+abs(angle)*1e-4+abs(radius-.016)
        candidates.append((cost,matrix,radius,touches,maximum))
    candidates.sort(key=lambda row:row[0]);selected=None
    for cost,base_matrix,radius,touches,maximum in candidates:
      for twist in [0,90,-90,180]:
        matrix=base_matrix.copy();matrix[:3,:3]=base_matrix[:3,:3]@Rotation.from_euler('y',twist,degrees=True).as_matrix()
        hits=[]
        for path,points in parts:
            points=points.copy()
            if path.endswith('/Grip'):points[:,[0,2]]*=radius/.016
            transformed=points@matrix[:3,:3].T+matrix[:3,3];shape=hull(transformed)
            for r in robot:
                d=depth(shape,r)
                if d>-.00005:hits.append((path,r['path'],d));break
            if hits:break
        if not hits:selected=(matrix,radius,touches,maximum);break
      if selected is not None:break
    assert selected is not None,'No prop-only feasible pose; preserve failure instead of editing robot'
    matrix,radius,touches,maximum=selected;matrix_pose(racket,palm@matrix);UsdGeom.Cylinder(stage.GetPrimAtPath('/World/Objects/tennis_racket/Grip')).GetRadiusAttr().Set(radius)
    stand=stage.GetPrimAtPath('/World/Supports/equipment_stand')
    if stand:stand.SetActive(False)
    floor_top=float(solid_points(stage.GetPrimAtPath('/World/Floor'),cache)[:,2].max());ball=stage.GetPrimAtPath('/World/Objects/tennis_ball');ball_matrix=np.asarray(cache.GetLocalToWorldTransform(ball)).T.copy();ball_low=min(float(solid_points(v,cache)[:,2].min()) for v in Usd.PrimRange(ball) if v.HasAPI(UsdPhysics.CollisionAPI) and v.IsA(UsdGeom.Boundable));ball_bottom_offset=ball_low-ball_matrix[2,3];ball_matrix[:3,3]=palm[:3,3]+[.5,-.4,0];ball_matrix[2,3]=floor_top-ball_bottom_offset+.0002;matrix_pose(ball,ball_matrix)
    after=fingerprint(stage);assert before==after,'Robot changed'
    out.mkdir(parents=True,exist_ok=True);path=out/'initial.usdc';stage.GetRootLayer().Export(str(path))
    result={'number':int(file.parent.name),'scope':'PROP_ONLY_INITIAL_GEOMETRY_FIT','status':'PASS_INITIAL_CLEARANCE','robot_prim_sha256_before':before,'robot_prim_sha256_after':after,'robot_prims_unchanged':True,'source_motion_and_timestamps_edited':False,'fingers_changed':False,'collision_shapes_disabled':False,'minimum_separating_insphere_margin_m':.00005,'grip_radius_m':radius,'racket_pose_in_palm':matrix.tolist(),'near_hand_surfaces':touches,'possible_initial_hand_contact':bool(touches),'grasp_or_swing_success_validated':False,'grid_candidates':attempts,'feasible_grip_candidates':len(candidates),'unused_stand_removed':True,'unused_ball_on_floor':True,'scene_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    (out/'fit.json').write_text(json.dumps(result,indent=2)+'\n');return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--numbers',type=int,nargs='+');p.add_argument('--grip-radii',type=float,nargs='+');p.add_argument('--wide-axis',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);results=[]
    for f in sorted(a.input.glob('*/private_initial_scene.usdc')):
        if a.numbers and int(f.parent.name) not in a.numbers:continue
        try:result=fit(f,a.output/f.parent.name,a.grip_radii,a.wide_axis)
        except Exception as error:result={'number':int(f.parent.name),'status':'FAIL','error':str(error)}
        results.append(result);print(json.dumps(result),flush=True)
    (a.output/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
