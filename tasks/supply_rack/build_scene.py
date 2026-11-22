"""Build a self-contained hospital alcove with real wire shelf colliders."""
from pathlib import Path
import json
from pxr import Gf,Sdf,Usd,UsdGeom,UsdLux,UsdPhysics,UsdShade
import scene_utils as u
ROOT=Path(__file__).resolve().parent
u.configure(ROOT)
CONFIG=u.CONFIG
apply_reference=u.apply_reference

def label(stage,path,center,width,height,image):
    mesh=UsdGeom.Mesh.Define(stage,path)
    x,y,z=center
    mesh.CreatePointsAttr([(x-width/2,y,z-height/2),(x+width/2,y,z-height/2),(x+width/2,y,z+height/2),(x-width/2,y,z+height/2)])
    mesh.CreateFaceVertexCountsAttr([4]);mesh.CreateFaceVertexIndicesAttr([0,1,2,3]);mesh.CreateSubdivisionSchemeAttr('none')
    mesh.CreateDoubleSidedAttr(True)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'vertex').Set([(0,0),(1,0),(1,1),(0,1)])
    mat=UsdShade.Material.Define(stage,path+'_Material');shader=UsdShade.Shader.Define(stage,path+'_Material/Surface');shader.CreateIdAttr('UsdPreviewSurface')
    tex=UsdShade.Shader.Define(stage,path+'_Material/Texture');tex.CreateIdAttr('UsdUVTexture');tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set('../assets/labels/'+image+'.png')
    reader=UsdShade.Shader.Define(stage,path+'_Material/UV');reader.CreateIdAttr('UsdPrimvarReader_float2');reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st');reader.CreateOutput('result',Sdf.ValueTypeNames.Float2)
    tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(),'result');tex.CreateOutput('rgb',Sdf.ValueTypeNames.Float3)
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(),'rgb');shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.65)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface');UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

def generate_labels():
    from PIL import Image,ImageDraw,ImageFont
    folder=ROOT/'assets/labels';folder.mkdir(exist_ok=True)
    candidates=['C:/Windows/Fonts/arialbd.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf']
    fontpath=next((p for p in candidates if Path(p).exists()),None)
    for name,text in {**{n:c['label'] for n,c in CONFIG['objects'].items()},'alcove':'SUPPLY ALCOVE','cart':'DELIVERY / RESTOCK'}.items():
        im=Image.new('RGB',(768,256),'#f6f8f8');d=ImageDraw.Draw(im)
        font=ImageFont.truetype(fontpath,54) if fontpath else ImageFont.load_default(size=48)
        small=ImageFont.truetype(fontpath,26) if fontpath else ImageFont.load_default(size=24)
        d.rectangle((0,0,768,25),fill='#12666d');d.text((384,112),text,font=font,fill='#18383d',anchor='mm')
        d.text((384,202),'HOSPITAL SUPPLIES  |  BENCHMARK PROP',font=small,fill='#45636a',anchor='mm');im.save(folder/(name+'.png'))

def environment():
    stage=Usd.Stage.CreateNew(str(ROOT/'scenes/supply_rack.usda'));world=u.xform(stage,'/World');stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage,1);UsdGeom.SetStageUpAxis(stage,'Z');stage.SetTimeCodesPerSecond(120)
    stage.GetRootLayer().customLayerData={'instruction':CONFIG['instruction'],'initial_state':'Identical for all identities; no persona or goal fields'}
    for name,color in u.COLORS.items():
        mat=UsdShade.Material.Define(stage,'/World/Looks/'+name);s=UsdShade.Shader.Define(stage,str(mat.GetPath())+'/Surface');s.CreateIdAttr('UsdPreviewSurface');s.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color));s.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.34 if name=='silver' else .65);s.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(.7 if name=='silver' else 0);mat.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(),'surface')
    m=UsdShade.Material.Define(stage,'/World/Looks/Contact');p=UsdPhysics.MaterialAPI.Apply(m.GetPrim());p.CreateStaticFrictionAttr(.8);p.CreateDynamicFrictionAttr(.65);p.CreateRestitutionAttr(0)
    phys=UsdPhysics.Scene.Define(stage,'/World/PhysicsScene');phys.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));phys.CreateGravityMagnitudeAttr(9.81)
    u.cube(stage,'/World/Floor',(-.4,0,-.025),(4,3.4,.05),'floor',True)
    u.cube(stage,'/World/Alcove/BackWall',(-.4,.60,1.30),(3.2,.10,2.6),'wall',True)
    u.cube(stage,'/World/Alcove/WallRail',(-.4,.535,.94),(3.2,.03,.12),'teal')
    u.cube(stage,'/World/Alcove/Baseboard',(-.4,.535,.07),(3.2,.03,.14),'white')
    label(stage,'/World/Alcove/Sign',(-.22,.535,2.05),1.12,.30,'alcove')
    # Rack outer dimensions are 0.90 x 0.45; top surfaces are the exact requested heights.
    for i,(x,y) in enumerate(((-.436,-.211),(.436,-.211),(-.436,.211),(.436,.211))):
        u.cylinder(stage,f'/World/Rack/Post{i}',(x,y,.80),.014,1.60,'silver',True)
        u.cylinder(stage,f'/World/Rack/Foot{i}',(x,y,.015),.022,.03,'metal',True)
    for k,z in enumerate(CONFIG['rack']['shelf_heights']):
        path=f'/World/Rack/Shelf{k}';shelf=u.xform(stage,path)
        # Immovable compound body: tensor contact filters resolve one body per shelf,
        # while all individual wire/frame shapes remain physical colliders.
        fixed=UsdPhysics.RigidBodyAPI.Apply(shelf.GetPrim());fixed.CreateRigidBodyEnabledAttr(True);fixed.CreateKinematicEnabledAttr(True)
        for i,y in enumerate((-.217,.217)):u.cube(stage,path+f'/FrameY{i}',(0,y,z-.013),(.872,.016,.026),'silver',True)
        for i,x in enumerate((-.442,.442)):u.cube(stage,path+f'/FrameX{i}',(x,0,z-.013),(.016,.45,.026),'silver',True)
        for i in range(43):u.cylinder(stage,path+f'/Wire{i:02}',(-.42+i*.02,0,z-.003),.003,.418,'silver',True,'Y')
        for i,y in enumerate((-.14,0,.14)):u.cylinder(stage,path+f'/Brace{i}',(0,y,z-.011),.005,.86,'silver',True,'X')
    # Static delivery cart and genuinely open tote.
    u.cube(stage,'/World/Cart/Deck',(-.8,.03,.71),(.68,.46,.03),'silver',True)
    u.cube(stage,'/World/Cart/LowerTray',(-.8,.03,.22),(.68,.46,.025),'silver',True)
    for i,(x,y) in enumerate(((-1.10,-.15),(-.50,-.15),(-1.10,.21),(-.50,.21))):
        u.cylinder(stage,f'/World/Cart/Leg{i}',(x,y,.39),.014,.64,'silver',True)
        u.cylinder(stage,f'/World/Cart/Wheel{i}',(x,y,.075),.055,.035,'metal',True,'X')
    u.cube(stage,'/World/Tote/Base',(-.8,.03,.730),(.59,.35,.010),'teal',True)
    for i,y in enumerate((-.140,.200)):u.cube(stage,f'/World/Tote/WallY{i}',(-.8,y,.790),(.59,.010,.12),'teal',True)
    for i,x in enumerate((-1.090,-.510)):u.cube(stage,f'/World/Tote/WallX{i}',(x,.03,.790),(.010,.33,.12),'teal',True)
    label(stage,'/World/Tote/Label',(-.80,-.146,.79),.35,.065,'cart')
    u.xform(stage,'/World/Objects')
    for name,c in CONFIG['objects'].items():
        path=c['prim_path'];u.rigid(stage,path,c['initial_position'],c['mass']);u.cube(stage,path+'/Body',(0,0,0),c['size'],c['color'],True)
        w,d,h=c['size'];label(stage,path+'/Label',(0,-d/2-.0002,0),w*.94,h*.80,name)
        # Carton seams keep boxes legible as packaged supplies.
        u.cube(stage,path+'/Seam',(0,0,h/2+.0001),(.002,d,.0002),'white')
    light=UsdLux.DomeLight.Define(stage,'/World/Lights/Ambient');light.CreateIntensityAttr(500)
    key=UsdLux.RectLight.Define(stage,'/World/Lights/Key');key.CreateIntensityAttr(1800);key.CreateWidthAttr(2);key.CreateHeightAttr(2);key.AddTranslateOp().Set(Gf.Vec3d(-.2,-.4,2.6))
    c=CONFIG['preview_camera'];u.camera(stage,'/World/Cameras/Overview',c['position'],c['target']);u.camera(stage,'/World/Cameras/Front',(.2,-3.4,1.9),(-.35,.0,.90))
    # Straight down over the cart, rack and robot (image up = +Y), as in the other benchmark scenes.
    u.camera(stage,'/World/Cameras/TopDown',(-.30,-.15,3.6),(-.30,-.15,.80),(0,1,0))
    stage.GetRootLayer().Save()

def build():
    (ROOT/'scenes').mkdir(exist_ok=True);generate_labels();environment();u.compose_robot()
    for persona in ('A','B'):
        stage=Usd.Stage.CreateNew(str(ROOT/'scenes'/f'goal_{persona}.usda'));stage.GetRootLayer().subLayerPaths=['supply_rack_g1.usda'];stage.SetDefaultPrim(stage.GetPrimAtPath('/World'));UsdGeom.SetStageMetersPerUnit(stage,1);UsdGeom.SetStageUpAxis(stage,'Z')
        stage.GetRootLayer().customLayerData={'preview_only':True,'note':'Scorer fixture; directly authored layout, not robot execution'};apply_reference(stage,persona);stage.GetRootLayer().Save()
    print('Built Supply Rack Arrangement')
if __name__=='__main__':build()
