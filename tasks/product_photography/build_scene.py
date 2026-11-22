"""Build a graspable camera, stationary product and stationary studio props."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT.parents[1]),str(ROOT.parent)]
from scripts import persona_scene_builder as b
from pxr import Gf,Sdf,UsdGeom,UsdLux,UsdShade

def environment(stage):
    b.table(stage,'/World/Worktable',(0,.05,0),1.2,.9,.8)
    for name,item in b.CONFIG['objects'].items():
        path=item['prim_path'];b.rigid(stage,path,item['initial_position'],item['mass'])
        prim=stage.GetPrimAtPath(path)
        prim.GetAttribute('physics:rigidBodyEnabled').Set(item['movable'])
        prim.AddAppliedSchema('PhysxContactReportAPI');prim.CreateAttribute('physxContactReport:threshold',Sdf.ValueTypeNames.Float).Set(0.)
        if name=='camera':
            # Resolve the small rigid body's three-finger contact constraints accurately.
            prim.CreateAttribute('physxRigidBody:solverPositionIterationCount',Sdf.ValueTypeNames.Int).Set(64)
            prim.CreateAttribute('physxRigidBody:solverVelocityIterationCount',Sdf.ValueTypeNames.Int).Set(8)
            b.cube(stage,path+'/Body',(0,-.015,0),(.075,.05,.08),'metal',True)
            b.cylinder(stage,path+'/Lens',(0,.025,0),.022,.03,'black',True,'Y')
            b.cylinder(stage,path+'/Glass',(0,.0405,0),.018,.001,'blue',False,'Y')
            b.cube(stage,path+'/Screen',(0,-.0405,0),(.055,.001,.045),'black')
            b.cube(stage,path+'/Shutter',(.022,-.012,.042),(.012,.012,.004),'silver')
            camera=UsdGeom.Camera.Define(stage,path+'/OpticalCamera')
            camera.AddTranslateOp().Set(Gf.Vec3d(*b.CONFIG['camera_optics']['local_position']))
            camera.AddRotateXOp().Set(90.)
            camera.CreateFocalLengthAttr(b.CONFIG['camera_optics']['focal_length_mm'])
            camera.CreateClippingRangeAttr(Gf.Vec2f(.01,100.))
        else:
            b.cube(stage,path+'/Body',(0,0,0),item['size'],item['color'],True)
        if name.endswith('_light'):
            light=UsdLux.SphereLight.Define(stage,path+'/Emitter');light.CreateRadiusAttr(.025);light.CreateIntensityAttr(500.)
            light.AddTranslateOp().Set(Gf.Vec3d(0,0,.23))
            if name=='fill_light':
                shape=UsdLux.ShapingAPI.Apply(light.GetPrim());shape.CreateShapingConeAngleAttr(45.);shape.CreateShapingConeSoftnessAttr(.25);light.AddRotateYOp().Set(60.)
    shader=UsdShade.Shader(stage.GetPrimAtPath('/World/Looks/silver/Surface'))
    shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(1.);shader.GetInput('roughness').Set(.15)

def apply_reference(stage,persona):
    b.configure(ROOT);b.apply_reference(stage,persona)
if __name__=='__main__':b.build(ROOT,environment)
