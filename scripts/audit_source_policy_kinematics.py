"""Check whether archived link poses form a physical articulated robot."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdPhysics

def quaternion(q):
    return np.asarray([*q.GetImaginary(),q.GetReal()]) if hasattr(q,'GetReal') else np.array([0,0,0,1.])

def inspect(folder):
    case=json.loads((folder/'case.json').read_text());motion=Path(case['motion_path']);digest=hashlib.sha256(motion.read_bytes()).hexdigest();assert digest==case['motion_sha256']
    stage=Usd.Stage.Open(str(folder/'source_scene.usda'));assert stage
    with np.load(motion,allow_pickle=False) as z:
        times=z['target_times_seconds'].copy();lookup={};source={k:z[k].copy() for k in z.files}
        for actor in case['actors']:
            for i,name in enumerate(z[actor+'_link_names'].tolist()):
                lookup[case['actor_prim_paths'][actor][name]]=(z[actor+'_positions_m'][:,i].copy(),Rotation.from_quat(z[actor+'_quaternions_wxyz'][:,i][:,[1,2,3,0]]))
    joints=[];angles=[]
    for prim in stage.Traverse():
        if '/Actors/' not in str(prim.GetPath()) or not prim.IsA(UsdPhysics.Joint):continue
        joint=UsdPhysics.Joint(prim);b0=joint.GetBody0Rel().GetTargets();b1=joint.GetBody1Rel().GetTargets()
        if not b0 or not b1:continue
        a,b=str(b0[0]),str(b1[0])
        if a not in lookup or b not in lookup:raise ValueError('Missing observed body for '+str(prim.GetPath()))
        p0,r0=lookup[a];p1,r1=lookup[b]
        x0=np.asarray(joint.GetLocalPos0Attr().Get() or [0,0,0]);x1=np.asarray(joint.GetLocalPos1Attr().Get() or [0,0,0])
        rj0=r0*Rotation.from_quat(quaternion(joint.GetLocalRot0Attr().Get()));rj1=r1*Rotation.from_quat(quaternion(joint.GetLocalRot1Attr().Get()))
        position_error=np.linalg.norm(p0+r0.apply(x0)-p1-r1.apply(x1),axis=1)
        relative=rj0.inv()*rj1
        row={'name':prim.GetName(),'path':str(prim.GetPath()),'type':prim.GetTypeName(),'maximum_joint_anchor_error_m':float(position_error.max())}
        if prim.IsA(UsdPhysics.RevoluteJoint):
            axis=np.eye(3)['XYZ'.index(UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get())]
            q=relative.as_quat();theta=np.unwrap(2*np.arctan2(q[:,:3]@axis,q[:,3]))
            # Pick the equivalent first angle inside the original joint limits.
            lo=np.deg2rad(UsdPhysics.RevoluteJoint(prim).GetLowerLimitAttr().Get());hi=np.deg2rad(UsdPhysics.RevoluteJoint(prim).GetUpperLimitAttr().Get())
            theta-=2*np.pi*np.round((theta[0]-(lo+hi)/2)/(2*np.pi))
            residual=(Rotation.from_rotvec(theta[:,None]*axis).inv()*relative).magnitude()
            row.update(maximum_off_axis_rotation_rad=float(residual.max()),lower_limit_rad=float(lo),upper_limit_rad=float(hi),
                       maximum_limit_violation_rad=float(max(0,np.max(lo-theta),np.max(theta-hi))))
            angles.append((prim.GetName(),theta))
        else:row['maximum_fixed_rotation_error_rad']=float(relative.magnitude().max())
        joints.append(row)
    mounts={}
    for side in ['left','right']:
        if side not in case['actors']:continue
        names=source['g1_link_names'].tolist();i=names.index(side+'_wrist_yaw_link')
        r=Rotation.from_quat(source['g1_quaternions_wxyz'][:,i][:,[1,2,3,0]])
        hand=Rotation.from_quat(source[side+'_quaternions_wxyz'][:,0][:,[1,2,3,0]])
        p=r.inv().apply(source[side+'_positions_m'][:,0]-source['g1_positions_m'][:,i]);q=r.inv()*hand
        mounts[side]={'initial_position_local_m':p[0].tolist(),'initial_quaternion_local_xyzw':q.as_quat()[0].tolist(),
                      'position_variation_m':float(np.linalg.norm(p-p[0],axis=1).max()),
                      'rotation_variation_rad':float((q[0].inv()*q).magnitude().max())}
    assert hashlib.sha256(motion.read_bytes()).hexdigest()==digest
    return {'number':case['number'],'source_sha256':digest,'source_unchanged':True,'joints':joints,'mounts':mounts,
            'maximum_joint_anchor_error_m':max(r['maximum_joint_anchor_error_m'] for r in joints),
            'maximum_joint_off_axis_rad':max(r.get('maximum_off_axis_rotation_rad',r.get('maximum_fixed_rotation_error_rad',0)) for r in joints)},times,angles

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scenes',type=Path,required=True);p.add_argument('--numbers',type=int,nargs='+',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();rows=[]
    a.output.mkdir(parents=True,exist_ok=True)
    for n in a.numbers:
        record,times,angles=inspect(a.scenes/str(n));rows.append(record)
        # Private explicit derived joint coordinates, never overwrite the source.
        np.savez_compressed(a.output/f'{n}_joint_coordinates.npz',times=times,joint_names=np.asarray([x[0] for x in angles]),joint_positions_rad=np.stack([x[1] for x in angles],axis=1))
        print(n,record['maximum_joint_anchor_error_m'],record['maximum_joint_off_axis_rad'],record['mounts'],flush=True)
    (a.output/'audit.json').write_text(json.dumps(rows,indent=2)+'\n')
