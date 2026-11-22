"""Opt-in finger damping experiment; reference positions/times stay untouched.

The damping proxy uses reflected armature,not full coupled link inertia. It is
not a hardware calibration or a claim of critical damping for the whole robot.
Only force-drive damping changes; stiffness,armature,effort/speed caps do not.
"""
import hashlib
from pathlib import Path
import numpy as np


def damping_targets(names,stiffness,damping,armatures,ratio):
    k=np.asarray(stiffness,float);d=np.asarray(damping,float);a=np.asarray(armatures,float)
    if (k.shape!=(1,len(names)) or d.shape!=k.shape or a.shape!=k.shape
        or not all(np.isfinite(x).all() for x in (k,d,a)) or not np.isfinite(ratio)
        or not 0<ratio<=2 or (k<0).any() or (d<0).any()):raise ValueError('Complete finite measured drive arrays and explicit positive ratio required')
    indices=[i for i,n in enumerate(names) if 'hand_' in n]
    if not indices or (a[0,indices]<=0).any():raise ValueError('Positive runtime finger armature required')
    result=d.copy();result[0,indices]=np.maximum(d[0,indices],2*ratio*np.sqrt(k[0,indices]*a[0,indices]))
    return result


def install(c,ratio):
    from pxr import UsdPhysics
    robot=c['robot'];k,d=[np.asarray(x).copy() for x in robot.get_gains()]
    arm=np.asarray(robot.get_armatures()).copy();effort=np.asarray(robot.get_max_efforts()).copy();speed=np.asarray(robot.get_joint_max_velocities()).copy()
    joints={p.GetName():p for p in c['stage'].TraverseAll() if p.IsA(UsdPhysics.RevoluteJoint)}
    for n in c['names']:
        if 'hand_' in n and (n not in joints or UsdPhysics.DriveAPI.Get(joints[n],'angular').GetTypeAttr().Get()!='force'):
            raise ValueError('This damping proxy requires explicit force-driven fingers')
    desired=damping_targets(c['names'],k,d,arm,ratio);robot.set_gains(kps=k,kds=desired,save_to_usd=False)
    actual_k,actual_d=[np.asarray(x) for x in robot.get_gains()]
    if not np.array_equal(k,actual_k) or not np.allclose(actual_d,desired,atol=1e-6,rtol=0):raise ValueError('Runtime drive readback mismatch')
    if not all(np.array_equal(x,y) for x,y in [(arm,robot.get_armatures()),(effort,robot.get_max_efforts()),(speed,robot.get_joint_max_velocities())]):
        raise ValueError('Damping experiment changed physical caps or armature')
    return {'schema':'b07_reflected_armature_hand_damping.v1','ratio':ratio,'adapter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'joint_names':c['names'],'stiffness_before_and_after':k[0].tolist(),'damping_before':d[0].tolist(),
            'damping_after':actual_d[0].tolist(),'armatures_before_and_after':arm[0].tolist(),
            'effort_and_speed_caps_unchanged':True,'reference_positions_or_timestamps_changed':False,
            'scope':__doc__,'uses_object_or_goal_state':False}
