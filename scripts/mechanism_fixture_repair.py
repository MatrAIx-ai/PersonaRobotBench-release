"""Give each passive mechanism an anchored root and an actual moving child.

This edits the authored scene before physics starts. It never drives a task
joint or changes an object pose during execution. Scoring remains upstream.
"""
from pxr import UsdGeom,UsdPhysics,Gf,Sdf

def repair(stage,config):
    changes=[]
    for name,f in config['fixtures'].items():
        anchor=f['prim_path']+'/PhysicalAnchor'
        body=UsdGeom.Xform.Define(stage,anchor)
        body.AddTranslateOp().Set(Gf.Vec3d(*f['link_initial_position']))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        mass=UsdPhysics.MassAPI.Apply(body.GetPrim());mass.CreateMassAttr(.01)
        fixed=UsdPhysics.FixedJoint.Define(stage,f['prim_path']+'/PhysicalAnchorJoint')
        fixed.CreateBody1Rel().SetTargets([anchor])
        fixed.CreateLocalPos0Attr(Gf.Vec3f(*f['link_initial_position']))
        fixed.CreateLocalPos1Attr(Gf.Vec3f(0,0,0))
        fixed.CreateLocalRot0Attr(Gf.Quatf(1));fixed.CreateLocalRot1Attr(Gf.Quatf(1))
        joint=UsdPhysics.Joint(stage.GetPrimAtPath(f['joint_path']))
        joint.CreateBody0Rel().SetTargets([anchor])
        joint.CreateLocalPos0Attr(Gf.Vec3f(0,0,0))
        changes.append({'fixture':name,'anchor':anchor,'joint':f['joint_path']})
    return changes
