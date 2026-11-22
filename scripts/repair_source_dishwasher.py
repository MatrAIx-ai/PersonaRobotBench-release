"""Scene-only154 repair: restore appliance mechanics and coherent world frames."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Sdf,Gf
from build_interaction_scenes import shape
from audit_initial_prop_overlaps import solid_points
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--canonical',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
assert not a.output.exists(),'Use fresh output';case=json.loads((a.base/'case.json').read_text());spec=json.loads((a.canonical/'scene.json').read_text());motion=Path(case['motion_path']);before=hashlib.sha256(motion.read_bytes()).hexdigest();assert before==case['motion_sha256']
source=Usd.Stage.Open(str(a.base/'source_scene.usda'));stage=Usd.Stage.Open(source.Flatten());old=Usd.Stage.Open(str(a.canonical/'initial.usda'));flat=old.Flatten();cache=UsdGeom.XformCache(0)
prefix='/World/SourceSceneCandidate';alignment=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(prefix))).T
def mapped(path):return path.replace('/World/',prefix+'/',1)
for name in ['Objects','Supports','ApplianceJoints','Floor']:
    path='/World/'+name
    if old.GetPrimAtPath(path):
        stage.RemovePrim(mapped(path));assert Sdf.CopySpec(flat,path,stage.GetRootLayer(),mapped(path))
if old.GetPrimAtPath('/World/Friction'):Sdf.CopySpec(flat,'/World/Friction',stage.GetRootLayer(),'/World/Friction')
for prim in Usd.PrimRange(stage.GetPrimAtPath(prefix)):
    path=str(prim.GetPath());original=old.GetPrimAtPath(path.replace(prefix,'/World',1))
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        assert original;world=alignment@np.asarray(cache.GetLocalToWorldTransform(original)).T
        xf=UsdGeom.Xformable(prim);xf.ClearXformOpOrder();xf.SetResetXformStack(True);xf.AddTransformOp().Set(Gf.Matrix4d(world.T.tolist()))
        # Preserve static housing/cabinet, restore genuinely moving props/racks.
        api=UsdPhysics.RigidBodyAPI(prim);api.CreateKinematicEnabledAttr(bool(UsdPhysics.RigidBodyAPI(original).GetKinematicEnabledAttr().Get()));api.CreateRigidBodyEnabledAttr(True)
        prim.CreateAttribute('physxRigidBody:solverPositionIterationCount',Sdf.ValueTypeNames.Int).Set(32)
        prim.CreateAttribute('physxRigidBody:solverVelocityIterationCount',Sdf.ValueTypeNames.Int).Set(4)
        prim.CreateAttribute('physxRigidBody:linearDamping',Sdf.ValueTypeNames.Float).Set(.15)
        prim.CreateAttribute('physxRigidBody:angularDamping',Sdf.ValueTypeNames.Float).Set(.3)
    if prim.HasAPI(UsdPhysics.CollisionAPI):
        UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(True)
        prim.AddAppliedSchema('PhysxCollisionAPI');prim.CreateAttribute('physxCollision:contactOffset',Sdf.ValueTypeNames.Float).Set(.0005);prim.CreateAttribute('physxCollision:restOffset',Sdf.ValueTypeNames.Float).Set(0.)
    if prim.IsA(UsdPhysics.Joint):
        joint=UsdPhysics.Joint(prim);old_joint=UsdPhysics.Joint(original);assert old_joint
        for rel,oldrel in [(joint.GetBody0Rel(),old_joint.GetBody0Rel()),(joint.GetBody1Rel(),old_joint.GetBody1Rel())]:
            rel.SetTargets([mapped(str(v)) for v in oldrel.GetTargets()]);assert all(stage.GetPrimAtPath(v) for v in rel.GetTargets())
        joint.CreateJointEnabledAttr(True)
# 14cm bars touched both the end rail and the guide tips. A plausible12.5cm
# utensil fits the available tray while retaining18 independently movable sets.
for name,obj in spec['objects'].items():
    if obj['class_id']=='utensil_set':
        for prim in stage.GetPrimAtPath(mapped(obj['path'])).GetChildren():
            if prim.IsA(UsdGeom.Cube):
                scale=np.asarray(prim.GetAttribute('xformOp:scale').Get());scale[1]=.125;prim.GetAttribute('xformOp:scale').Set(Gf.Vec3f(*map(float,scale)))
        obj['size'][1]=.125
    if 'plate' in obj['class_id']:
        prim=stage.GetPrimAtPath(mapped(obj['path']));xf=UsdGeom.Xformable(prim);m=np.asarray(xf.GetLocalTransformation()).T;m[2,3]-=.003;xf.ClearXformOpOrder();xf.SetResetXformStack(True);xf.AddTransformOp().Set(Gf.Matrix4d(m.T.tolist()))
        obj['initial_position'][2]-=.003
    obj['initial_position']=(alignment@np.r_[obj['initial_position'],1])[:3].tolist()
# The previous guide rows at y=+/-12cm lie outside both plate radii.
# Passive close-spaced tines support each actual plate slot without constraints.
rack=stage.GetPrimAtPath(prefix+'/Supports/dishwasher/LowerRack')
for child in list(rack.GetChildren()):
    if child.GetName().startswith('PlateGuide'):stage.RemovePrim(child.GetPath())
for slot in range(6):
    for side in [-1,1]:
        for front in [-1,1]:
            guide=shape(stage,str(rack.GetPath())+f'/PlateGuide_slot{slot}_{side+1}_{front+1}',[-.20+slot*.08+side*.010,front*.06,.05],[.006,.006,.10],(.25,.29,.32))
            guide.GetPrim().AddAppliedSchema('PhysxCollisionAPI');guide.GetPrim().CreateAttribute('physxCollision:contactOffset',Sdf.ValueTypeNames.Float).Set(.0005);guide.GetPrim().CreateAttribute('physxCollision:restOffset',Sdf.ValueTypeNames.Float).Set(0.)
# Explicit authored compliant wire coating avoids hard thin-contact chatter.
# These spring/damper values are model parameters, not measured material data.
coating=UsdShade.Material.Define(stage,'/World/RackCoating');material=UsdPhysics.MaterialAPI.Apply(coating.GetPrim());material.CreateStaticFrictionAttr(.8);material.CreateDynamicFrictionAttr(.6);material.CreateRestitutionAttr(0.)
coating.GetPrim().AddAppliedSchema('PhysxMaterialAPI');coating.GetPrim().CreateAttribute('physxMaterial:compliantContactStiffness',Sdf.ValueTypeNames.Float).Set(10000.);coating.GetPrim().CreateAttribute('physxMaterial:compliantContactDamping',Sdf.ValueTypeNames.Float).Set(50.)
for label in ['LowerRack','UpperRack']:
    for prim in Usd.PrimRange(stage.GetPrimAtPath(prefix+'/Supports/dishwasher/'+label)):
        if prim.HasAPI(UsdPhysics.CollisionAPI):UsdShade.MaterialBindingAPI.Apply(prim).Bind(coating,UsdShade.Tokens.strongerThanDescendants,'physics')
floor=stage.GetPrimAtPath(prefix+'/Floor');cache_now=UsdGeom.XformCache(0);sole=[]
for side in ['left','right']:
    foot=stage.GetPrimAtPath(case['actor_prim_paths']['g1'][side+'_ankle_roll_link'])
    sole.extend(solid_points(c,cache_now) for c in Usd.PrimRange(foot) if c.HasAPI(UsdPhysics.CollisionAPI))
floor_top=float(np.concatenate(sole)[:,2].min())-.0003
delta=floor_top-float(solid_points(floor,cache_now)[:,2].max());parent=np.asarray(cache_now.GetLocalToWorldTransform(floor.GetParent())).T
op=next(v for v in UsdGeom.Xformable(floor).GetOrderedXformOps() if v.GetOpType()==UsdGeom.XformOp.TypeTranslate)
op.Set(Gf.Vec3d(*map(float,np.asarray(op.Get())+np.linalg.solve(parent[:3,:3],np.array([0.,0.,delta])))))
for region in spec['regions'].values():region['frame_origin']=(alignment@np.r_[region['frame_origin'],1])[:3].tolist()
for support in spec['supports'].values():
    if 'center' in support:support['center']=(alignment@np.r_[support['center'],1])[:3].tolist()
    if 'top' in support:support['top']+=float(alignment[2,3])
def remap(value):
    if isinstance(value,dict):return {k:remap(v) for k,v in value.items()}
    if isinstance(value,list):return [remap(v) for v in value]
    return mapped(value) if isinstance(value,str) and value.startswith('/World/') else value
spec=remap(spec);spec['appliance']['origin']=(alignment@np.r_[spec['appliance']['origin'],1])[:3].tolist()
case.update(object_scene_spec=spec,source_scene=str(a.canonical/'initial.usda'),scene_fit={'method':'Restore canonical appliance joints; remap relationships and every rigid world frame through source alignment',
 'source_robot_changes':False,'utensil_length_m':.125,'previous_utensil_length_m':.14,'plate_slot_tines':24,'rack_coating':{'stiffness_N_m':10000.,'damping_N_s_m':50.,'origin':'AUTHORED_NOT_CALIBRATED'},'floor_top_m':floor_top,'holding_constraints':False,'status':'REPAIRED_NOT_PHYSICS_VALIDATED'},task_outcome='NOT_EVALUABLE',physics_evaluated=False)
a.output.mkdir(parents=True);path=a.output/'source_scene.usda';stage.GetRootLayer().Export(str(path));(a.output/'case.json').write_text(json.dumps(case,indent=2)+'\n')
(a.output.parent/'scene_index.json').write_text(json.dumps([{'number':154,'scene':str(path)}],indent=2)+'\n')
assert hashlib.sha256(motion.read_bytes()).hexdigest()==before
print(json.dumps({'scene':str(path),'source_unchanged':True,'dynamic_props':18,'appliance_joints':3}),flush=True)
