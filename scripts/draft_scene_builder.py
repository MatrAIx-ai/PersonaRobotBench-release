"""Procedural draft scenes using the existing USD/G1 builder."""
from pxr import Gf, UsdGeom, UsdLux
from scripts import persona_scene_builder as b

def environment(stage):
    cfg = b.CONFIG
    b.table(stage, '/World/Worktable', (0,.05,0), 1.2,.9,.8)
    for name, item in cfg['objects'].items():
        path = item['prim_path']
        b.rigid(stage, path, item['initial_position'], item['mass'])
        if cfg['task_type'] == 'xylophone_performance':
            b.cylinder(stage,path+'/Handle',(0,0,0),.006,.24,'brown',True,'Y')
            b.sphere(stage,path+'/Head',(0,.1,0),(.025,.025,.025),'wood',True)
        else:
            b.cube(stage,path+'/Body',(0,0,0),item['size'],item['color'],True)
        if cfg['task_type']=='product_photography' and name.endswith('_light'):
            light = UsdLux.SphereLight.Define(stage,path+'/Emitter')
            light.CreateRadiusAttr(.025)
            light.CreateIntensityAttr(500)
            light.AddTranslateOp().Set(Gf.Vec3d(0,0,.16))
    if cfg['task_type']=='product_photography':
        camera = cfg['photo_camera']
        b.camera(stage,'/World/Cameras/Product',camera['position'],camera['target'])
        UsdGeom.Camera(stage.GetPrimAtPath('/World/Cameras/Product')).GetFocalLengthAttr().Set(camera['focal_length_mm'])
    elif cfg['task_type']=='xylophone_performance':
        for i,note in enumerate(cfg['notes']):
            b.cube(stage,'/World/Xylophone/Key_'+note,(-.24+i*.08,.16,.825),(.06,.24-i*.012,.05),'teal' if i%2 else 'orange',True)

def build(root):
    b.build(root, environment)
