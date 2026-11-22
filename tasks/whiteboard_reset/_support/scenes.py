"""Self-contained offline USD geometry. Does not initialize Isaac or download assets."""
from pathlib import Path
from pxr import Usd, UsdGeom, UsdPhysics, UsdLux, Gf
from .common import read
from .mechanics import prepare, compose_robot, reference_mechanics


def build(root):
    root=Path(root); c=read(root,'task.json'); out=root/'scenes'; out.mkdir(exist_ok=True)
    stage=Usd.Stage.CreateNew(str(out/(c['scene_name']+'.usda')))
    world=UsdGeom.Xform.Define(stage,'/World'); stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage,1); UsdGeom.SetStageUpAxis(stage,'Z')
    stage.GetRootLayer().customLayerData={'validation_scope':'offline-authored simulator inputs; Isaac execution unvalidated','instruction':c['instruction']}
    def box(path,position,size,color=(.5,.55,.6),rigid=False):
        x=UsdGeom.Xform.Define(stage,path); x.AddTranslateOp().Set(Gf.Vec3d(*position)); x.AddOrientOp().Set(Gf.Quatf(1))
        shape=UsdGeom.Cube.Define(stage,path+'/Shape'); shape.CreateSizeAttr(1); shape.AddScaleOp().Set(Gf.Vec3f(*size)); shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        if rigid:
            UsdPhysics.RigidBodyAPI.Apply(x.GetPrim()); UsdPhysics.MassAPI.Apply(x.GetPrim()).CreateMassAttr(.1)
        return x
    def label(name,text,center,width):
        from scripts.setup_task_scene import GLYPHS
        pitch=min(.004,width/max(4*len(text)-1,1))
        for k,char in enumerate(text.upper()):
            glyph=GLYPHS.get(char,GLYPHS['O'] if char=='0' else ['000']*5)
            for row,pixels in enumerate(glyph):
                for col,value in enumerate(pixels):
                    if value=='1':
                        pos=[center[0]+(4*k+col-(4*len(text)-2)/2)*pitch,
                             center[1]+(2-row)*pitch,center[2]]
                        glyph_box=box(f'/World/Labels/{name}/g_{k}_{row}_{col}',pos,[pitch*.8,pitch*.8,.0005],(.08,.08,.09))
                        stage.GetPrimAtPath(str(glyph_box.GetPath())+'/Shape').RemoveAPI(UsdPhysics.CollisionAPI)
    worktop=c.get('worktop', {'center':[0,.15,.775], 'size':[1.8,1.6,.05]})
    box('/World/Table',worktop['center'],worktop['size'],(.5,.32,.18))
    for ix in (-1,1):
        for iy in (-1,1):
            pos=[worktop['center'][0]+ix*(worktop['size'][0]/2-.09),
                 worktop['center'][1]+iy*(worktop['size'][1]/2-.09),.375]
            box(f'/World/TableLegs/leg_{ix+1}_{iy+1}',pos,[.06,.06,.75],(.35,.25,.16))
    box('/World/Floor',[0,0,-.025],[8,8,.05])
    phys=UsdPhysics.Scene.Define(stage,'/World/PhysicsScene'); phys.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1)); phys.CreateGravityMagnitudeAttr(9.81)
    for n,cfg in c['objects'].items():
        body=box(cfg['prim_path'],cfg['initial_position'],cfg['size'],(.2,.6,.7),True)
        UsdPhysics.MassAPI(body.GetPrim()).GetMassAttr().Set(cfg.get('mass',.1))
    for n,r in c['regions'].items():
        center=r['center']; size=[.12,.12,.01]
        pos=[center[0],center[1],.795]; box('/World/Regions/'+n,pos,size,(.3,.65,.35)).GetPrim().SetCustomDataByKey('label',r['support'])
    board=c.get('board', {'center':[-.1,.4,.81],'size':[1.,.9,.02]})
    box('/World/Board',board['center'],board['size'],(.95,.95,.95))
    for n,points in c['mark_cells'].items():
        for i,p in enumerate(points):
            mark=box(f'/World/Marks/{n}/cell_{i}',p,[.015,.015,.001],(.05,.05,.1)); mark.GetPrim().SetCustomDataByKey('category',n)
    for name,title in [('action_items','ACTIONS'),('diagram','DIAGRAM'),('schedule','SCHEDULE'),('brainstorming','NOTES')]:
        points=c['mark_cells'][name]
        label(name,title,[sum(p[0] for p in points)/len(points),-.145,.821],.2)
    label('meeting','MEETING',[0,-.012,.821],.24)
    camera=c.get('preview_camera',{})
    target=camera.get('target',[0,.2,.8])
    for name,eye,target in [('Overview',camera.get('position',[1.8,-2.,2.]),target),('TopDown',(target[0],target[1],3.),target)]:
        cam=UsdGeom.Camera.Define(stage,'/World/Cameras/'+name); cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0,0,1) if name=='Overview' else Gf.Vec3d(0,1,0)).GetInverse());cam.CreateFocalLengthAttr(24);cam.CreateClippingRangeAttr(Gf.Vec2f(.01,100))
    UsdLux.DomeLight.Define(stage,'/World/Light').CreateIntensityAttr(600)
    prepare(stage, root, c)
    stage.GetRootLayer().Save()
    compose_robot(root, c)
    for persona,goals in read(root,'reference_goals.json').items():
        goal=Usd.Stage.CreateNew(str(out/f'goal_{persona}.usda')); goal.GetRootLayer().subLayerPaths=[c['scene_name']+'_g1.usda'];goal.GetRootLayer().customLayerData={'preview_only':True,'persona':persona}
        for n,pos in goals.items(): goal.GetPrimAtPath(c['objects'][n]['prim_path']).GetAttribute('xformOp:translate').Set(Gf.Vec3d(*pos))
        for n,points in c['mark_cells'].items():
            if n not in ('header',c['arrangements'][persona]):
                for i in range(len(points)): UsdGeom.Imageable(goal.GetPrimAtPath(f'/World/Marks/{n}/cell_{i}')).MakeInvisible()
        reference_mechanics(goal, c, goals)
        goal.GetRootLayer().Save()
    return stage
