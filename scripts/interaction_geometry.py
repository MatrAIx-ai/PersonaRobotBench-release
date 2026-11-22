"""USD joint-frame forward kinematics and conservative scene clearance checks."""
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf,Usd,UsdGeom,UsdPhysics
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull

def transform(pos,quat):
    q=np.array([quat.GetReal(),*quat.GetImaginary()],float) if hasattr(quat,'GetReal') else np.asarray(quat,float)
    m=np.eye(4);m[:3,:3]=Rotation.from_quat([*q[1:],q[0]]).as_matrix();m[:3,3]=pos
    return m

def joint_graph(stage):
    graph=[]
    for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
        if not p.IsA(UsdPhysics.Joint):continue
        j=UsdPhysics.Joint(p);a=j.GetBody0Rel().GetTargets();b=j.GetBody1Rel().GetTargets()
        if not a or not b:continue
        graph.append((str(a[0]),str(b[0]),p.GetName(),
                      transform(j.GetLocalPos0Attr().Get() or [0,0,0],j.GetLocalRot0Attr().Get() or [1,0,0,0]),
                      transform(j.GetLocalPos1Attr().Get() or [0,0,0],j.GetLocalRot1Attr().Get() or [1,0,0,0]),
                      UsdPhysics.RevoluteJoint(p).GetAxisAttr().Get() if p.IsA(UsdPhysics.RevoluteJoint) else None))
    root=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath('/World/Robot/pelvis'))).T.copy()
    return root,graph

def forward_kinematics(root,graph,positions,root_path='/World/Robot/pelvis'):
    poses={root_path:root.copy()};todo=list(graph)
    for _ in range(len(todo)+1):
        remaining=[]
        for a,b,name,j0,j1,axis in todo:
            if a not in poses:remaining.append((a,b,name,j0,j1,axis));continue
            turn=np.eye(4)
            if axis:turn[:3,:3]=Rotation.from_rotvec(np.eye(3)['XYZ'.index(axis)]*positions.get(name,0.)).as_matrix()
            poses[b]=poses[a]@j0@turn@np.linalg.inv(j1)
        if not remaining:break
        if len(remaining)==len(todo):raise ValueError('Unresolved USD joint graph')
        todo=remaining
    return poses

def author_pose(stage,poses):
    cache=UsdGeom.XformCache()
    local={path:np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path).GetParent())).T)@matrix for path,matrix in poses.items()}
    for path,matrix in local.items():UsdGeom.Xformable(stage.GetPrimAtPath(path)).MakeMatrixXform().Set(Gf.Matrix4d(matrix.T.tolist()))

def collision_boxes(stage,poses=None):
    cache=UsdGeom.XformCache();boxes=[]
    for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
        if not p.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()==False:continue
        if not p.IsA(UsdGeom.Boundable):continue
        bound=UsdGeom.Boundable(p);extent=bound.GetExtentAttr().Get()
        if extent is None and p.IsA(UsdGeom.Mesh):
            points=np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get());extent=[points.min(0),points.max(0)]
        if extent is None:continue
        lo,hi=np.array(extent)
        local=np.array([[x,y,z,1.] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
        matrix=np.asarray(cache.GetLocalToWorldTransform(p)).T
        points=local@matrix.T
        boxes.append({'path':str(p.GetPath()),'points':points[:,:3]})
    return boxes

def support_clearance(boxes,supports,padding=.025):
    hits=[]
    for name,s in supports.items():
        origin=np.asarray(s['center']);rot=Rotation.from_quat([*s['quaternion_wxyz'][1:],s['quaternion_wxyz'][0]])
        pieces=[(np.array([-s['width']/2,-s['depth']/2,-s['thickness']]),np.array([s['width']/2,s['depth']/2,0.]))]
        if s.get('back_and_sides'):
            for x in (-s['width']/2,s['width']/2):
                pieces.append((np.array([x-.0125,-s['depth']/2,0.]),np.array([x+.0125,s['depth']/2,.32])))
            pieces.append((np.array([-s['width']/2,-s['depth']/2-.0125,0.]),np.array([s['width']/2,-s['depth']/2+.0125,.32])))
        for x in (-s['width']/2+.045,s['width']/2-.045):
            for y in (-s['depth']/2+.045,s['depth']/2-.045):
                pieces.append((np.array([x-.025,y-.025,-s['top']]),np.array([x+.025,y+.025,-s['thickness']])))
        for piece,(lo,hi) in enumerate(pieces):
            for b in boxes:
                points=rot.inv().apply(b['points']-origin)
                overlap=np.minimum(points.max(0),hi+padding)-np.maximum(points.min(0),lo-padding)
                if np.all(overlap>0):hits.append({'support':name,'piece':piece,'collider':b['path'],'overlap_m':overlap.tolist()})
    return hits

def region_local(points,bounds):
    if 'frame_origin' not in bounds:return np.asarray(points)
    q=bounds['frame_quaternion_wxyz']
    return Rotation.from_quat([*q[1:],q[0]]).inv().apply(np.asarray(points)-bounds['frame_origin'])


def palm_ik(stage,q,side,target_position,target_rotation,graph_data=None,movable_waist=False):
    root,graph=graph_data or joint_graph(stage)
    names=[j[2] for j in graph if j[2].startswith(side+'_') and any(k in j[2] for k in ('shoulder','elbow','wrist'))]
    if movable_waist:names += [j[2] for j in graph if j[2] in ['waist_yaw_joint','waist_pitch_joint']]
    limits={p.GetName():(np.deg2rad(UsdPhysics.RevoluteJoint(p).GetLowerLimitAttr().Get()),np.deg2rad(UsdPhysics.RevoluteJoint(p).GetUpperLimitAttr().Get())) for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if p.GetName() in names}
    lo,hi=np.array([limits[n] for n in names]).T;start=np.clip([q[n] for n in names],lo+1e-6,hi-1e-6)
    target_rotation=np.asarray(target_rotation)
    # IK needs only the ancestor chain of this palm, not both hands, legs,
    # and every finger at every finite-difference evaluation.
    by_child={j[1]:j for j in graph};chain=[];path=f'/World/Robot/{side}_hand/{side}_hand_palm_link'
    while path!='/World/Robot/pelvis':
        joint=by_child[path];chain.append((joint[2],joint[3],np.linalg.inv(joint[4]),joint[5]));path=joint[0]
    chain.reverse()
    def endpoint(positions):
        m=root.copy()
        for name,j0,j1inv,axis in chain:
            turn=np.eye(4)
            if axis:turn[:3,:3]=Rotation.from_rotvec(np.eye(3)['XYZ'.index(axis)]*positions.get(name,0.)).as_matrix()
            m=m@j0@turn@j1inv
        return m
    def residual(x):
        m=endpoint({**q,**dict(zip(names,x))})
        return np.r_[(m[:3,3]-target_position)*40,Rotation.from_matrix(target_rotation.T@m[:3,:3]).as_rotvec()*2,.002*(x-start)]
    fit=least_squares(residual,start,bounds=(lo+1e-6,hi-1e-6),max_nfev=90,ftol=1e-7,xtol=1e-7,gtol=1e-7)
    result={**q,**dict(zip(names,fit.x))};m=endpoint(result)
    error={'position_m':float(np.linalg.norm(m[:3,3]-target_position)),'rotation_rad':float(Rotation.from_matrix(target_rotation.T@m[:3,:3]).magnitude())}
    return result,error

def jar_grasp_pose(stage,source_positions,jar_center,lid_center,forward,grasp_offsets=None):
    root,graph=joint_graph(stage)
    arm_names=[j[2] for j in graph if j[2].startswith(('left_','right_')) and any(k in j[2] for k in ('shoulder','elbow','wrist'))]
    limits={}
    for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
        if p.GetName() not in arm_names:continue
        j=UsdPhysics.RevoluteJoint(p);limits[p.GetName()]=[np.deg2rad(j.GetLowerLimitAttr().Get()),np.deg2rad(j.GetUpperLimitAttr().Get())]
    low,high=np.array([limits[n] for n in arm_names]).T
    yaw=np.arctan2(forward[1],forward[0]);left_r=Rotation.from_euler('z',yaw).as_matrix()
    right_r=left_r@Rotation.from_euler('x',-np.pi/2).as_matrix()
    offsets=grasp_offsets or {'left':[.12,-.065,0.],'right':[.12,.065,0.]}
    targets={'left':(np.asarray(jar_center)-left_r@np.array(offsets['left']),left_r),
             'right':(np.asarray(lid_center)-right_r@np.array(offsets['right']),right_r)}
    initial=np.clip([source_positions[n] for n in arm_names],low+1e-5,high-1e-5)
    def residual(x):
        q={**source_positions,**dict(zip(arm_names,x))};poses=forward_kinematics(root,graph,q);errors=[]
        for side,(pos,rot) in targets.items():
            m=poses[f'/World/Robot/{side}_hand/{side}_hand_palm_link']
            errors.extend((m[:3,3]-pos)*40.)
            errors.extend(Rotation.from_matrix(rot.T@m[:3,:3]).as_rotvec()*2.)
        return np.r_[errors,.015*(x-initial)]
    fit=least_squares(residual,initial,bounds=(low+1e-6,high-1e-6),max_nfev=180,ftol=1e-8,xtol=1e-8,gtol=1e-8)
    q={**source_positions,**{n:float(v) for n,v in zip(arm_names,fit.x)}}
    poses=forward_kinematics(root,graph,q);errors={}
    for side,(pos,rot) in targets.items():
        actual=poses[f'/World/Robot/{side}_hand/{side}_hand_palm_link']
        errors[side]={'position_error_m':float(np.linalg.norm(actual[:3,3]-pos)),
                      'rotation_error_rad':float(Rotation.from_matrix(rot.T@actual[:3,:3]).magnitude())}
    if any(e['position_error_m']>.008 or e['rotation_error_rad']>.08 for e in errors.values()):raise ValueError(f'Initial jar IK did not converge: {errors}')
    # Close the physical three-finger grippers. These are explicit calibrated
    # initial targets, not a reconstruction of the source Sharpa finger joints.
    for side,sign in [('left',-1),('right',1)]:
        for finger in ['index','middle']:
            q[f'{side}_hand_{finger}_0_joint']=sign*(.10 if side=='left' else .30)
            q[f'{side}_hand_{finger}_1_joint']=sign*.95
        q[f'{side}_hand_thumb_0_joint']=0.
        q[f'{side}_hand_thumb_1_joint']=-sign*(.6 if side=='left' else .8)
        q[f'{side}_hand_thumb_2_joint']=-sign*.50
    return q,errors

def hand_collision_samples(stage,side):
    cache=UsdGeom.XformCache();prefix=f'/World/Robot/{side}_hand/'
    palm=prefix+side+'_hand_palm_link';_,graph=joint_graph(stage)
    graph=[j for j in graph if j[0].startswith(prefix) and j[1].startswith(prefix)]
    samples=[]
    for p in Usd.PrimRange(stage.GetPrimAtPath(prefix.rstrip('/'))):
        if not p.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()==False:continue
        if not p.IsA(UsdGeom.Mesh) and not p.IsA(UsdGeom.Cube):continue
        link=p
        while link and not link.HasAPI(UsdPhysics.RigidBodyAPI):link=link.GetParent()
        if str(link.GetPath())==palm:continue
        if p.IsA(UsdGeom.Mesh):vertices=np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(),float)
        else:
            half=float(UsdGeom.Cube(p).GetSizeAttr().Get())/2
            vertices=np.array([[x,y,z] for x in (-half,half) for y in (-half,half) for z in (-half,half)])
        hull=ConvexHull(vertices);tri=vertices[hull.simplices]
        vertices=np.vstack([vertices[hull.vertices],tri.mean(1),*[tri[:,i]*(1-t)+tri[:,(i+1)%3]*t for i in range(3) for t in (.25,.5,.75)]])
        matrix=np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(link)).T)@np.asarray(cache.GetLocalToWorldTransform(p)).T
        points=vertices@matrix[:3,:3].T+matrix[:3,3]
        samples.append((str(link.GetPath()),points))
    return palm,graph,samples


def gripper_closure_delta(stage,q,side,center,radius,half_height,axis,angle,thumb_terminal=2):
    """Close along the contact gap gradient, rather than assuming a curl sign."""
    palm,graph,samples=hand_collision_samples(stage,side)
    def gap(positions,link):
        poses=forward_kinematics(np.eye(4),graph,positions,palm)
        points=next(points for path,points in samples if path==link);m=poses[link]
        v=points@m[:3,:3].T+m[:3,3]-center
        radial=np.linalg.norm(np.delete(v,axis,axis=1),axis=1)-radius
        axial=np.abs(v[:,axis])-half_height
        return float((np.hypot(np.maximum(radial,0),np.maximum(axial,0))+np.minimum(np.maximum(radial,axial),0)).min())
    deltas={};gradients={}
    for finger,terminal,indices in [('index',1,[0,1]),('middle',1,[0,1]),('thumb',thumb_terminal,list(range(thumb_terminal+1)))]:
        names=[f'{side}_hand_{finger}_{i}_joint' for i in indices]
        link=f'/World/Robot/{side}_hand/{side}_hand_{finger}_{terminal}_link'
        gradient=np.array([(gap({**q,n:q[n]+1e-4},link)-gap({**q,n:q[n]-1e-4},link))/2e-4 for n in names])
        delta=-angle*gradient/max(1e-4,float(np.max(np.abs(gradient))))
        deltas.update(dict(zip(names,delta)));gradients.update(dict(zip(names,gradient)))
    return deltas,gradients


def calibrate_gripper(stage,q,side,center,radius,half_height,axis,face_signs=None,contact_targets=None,obstacles=None):
    """Fit physical collision surfaces to an analytic closed cylinder's skin."""
    palm,graph,samples=hand_collision_samples(stage,side)
    prefix=f'/World/Robot/{side}_hand/'
    names=[j[2] for j in graph if j[5]];low=[];high=[]
    for name in names:
        prim=next(p for p in Usd.PrimRange(stage.GetPrimAtPath(prefix.rstrip('/'))) if p.GetName()==name)
        joint=UsdPhysics.RevoluteJoint(prim);low.append(np.deg2rad(joint.GetLowerLimitAttr().Get()));high.append(np.deg2rad(joint.GetUpperLimitAttr().Get()))
    initial=np.clip([q[n] for n in names],np.array(low)+1e-6,np.array(high)-1e-6)
    def distances(x):
        positions=forward_kinematics(np.eye(4),graph,dict(zip(names,x)),palm);values=[]
        for link,points in samples:
            m=positions[link];v=points@m[:3,:3].T+m[:3,3]-center
            radial=np.linalg.norm(np.delete(v,axis,axis=1),axis=1)-radius
            axial=np.abs(v[:,axis])-half_height
            sdf=np.hypot(np.maximum(radial,0),np.maximum(axial,0))+np.minimum(np.maximum(radial,axial),0)
            face=None;target_error=None
            if face_signs and link.rsplit('/',1)[-1] in face_signs:
                sign=face_signs[link.rsplit('/',1)[-1]]
                radial_distance=np.linalg.norm(np.delete(v,axis,axis=1),axis=1)
                candidates=sign*v[:,axis]-half_height+5*np.maximum(radial_distance-radius+.002,0)
                k=int(np.argmin(candidates));face=[sign*v[k,axis]-half_height,max(0,radial_distance[k]-radius+.002)]
            if contact_targets and link.rsplit('/',1)[-1] in contact_targets:
                target=np.asarray(contact_targets[link.rsplit('/',1)[-1]])
                k=int(np.argmin(np.linalg.norm(v-target,axis=1)));target_error=v[k]-target
            values.append((link,float(sdf.min()),float(np.sqrt(np.mean(np.minimum(sdf+.0003,0.)**2))),face,target_error))
        return values
    terminal={side+'_hand_index_1_link',side+'_hand_middle_1_link',side+'_hand_thumb_2_link'}
    def residual(x):
        values=distances(x)
        penetration=[min(0,d+.0003)*(10000 if face_signs or contact_targets else 1500) for _,d,_,_,_ in values]+[rms*20000 for _,_,rms,_,_ in values]
        contact=[(d+.0002)*500 for link,d,_,face,target in values if not contact_targets and link.rsplit('/',1)[-1] in terminal and face is None and target is None]
        contact += [v*500 for _,_,_,face,_ in values if face is not None for v in (face[0]+.0002,face[1])]
        contact += [v*500 for _,_,_,_,target in values if target is not None for v in target]
        avoid=[]
        if obstacles:
            positions=forward_kinematics(np.eye(4),graph,dict(zip(names,x)),palm)
            for link,points in samples:
                m=positions[link];world=points@m[:3,:3].T+m[:3,3]
                for obs in obstacles:
                    v=world-np.asarray(obs['center']);a=obs['axis'];rad=np.linalg.norm(np.delete(v,a,axis=1),axis=1)-obs['radius'];ax=np.abs(v[:,a])-obs['half_height']
                    sdf=np.hypot(np.maximum(rad,0),np.maximum(ax,0))+np.minimum(np.maximum(rad,ax),0)
                    avoid.extend([min(0,float(sdf.min())-.0005)*20000,float(np.sqrt(np.mean(np.minimum(sdf-.0005,0)**2)))*20000])
        return np.r_[penetration,contact,avoid,.002*(x-initial)]
    fits=[]
    for offset in (0.,-.2,.2):
        start=np.clip(initial+offset,np.array(low)+1e-5,np.array(high)-1e-5)
        fits.append(least_squares(residual,start,bounds=(np.array(low)+1e-6,np.array(high)-1e-6),max_nfev=180))
    fit=min(fits,key=lambda f:float(np.linalg.norm(f.fun)))
    return {**q,**{n:float(v) for n,v in zip(names,fit.x)}},{link:d for link,d,_,_,_ in distances(fit.x)}
