"""Build the furnished Task 6 kitchen view as a visual-only USD layer."""
from pathlib import Path
import math
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
from hd_materials import ASSETS, box_uv_mesh, upgrade_material

HERE=Path(__file__).resolve().parent
OUT=HERE/'kitchen_organization_home.usda'

stage=Usd.Stage.CreateNew(str(OUT))
stage.GetRootLayer().subLayerPaths=[str(Path('../tasks/kitchen_organization/scenes/kitchen_organization_g1.usda'))]
stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))
UsdGeom.SetStageUpAxis(stage,'Z')
UsdGeom.SetStageMetersPerUnit(stage,1)
UsdGeom.Xform.Define(stage,'/World/HomeSet')
UsdGeom.Xform.Define(stage,'/World/HomeLooks')

def solid(name,color,rough=.55,metal=0):
    mat=UsdShade.Material.Define(stage,'/World/HomeLooks/'+name)
    shader=UsdShade.Shader.Define(stage,str(mat.GetPath())+'/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(rough)
    shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metal)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    return mat

def textured(name,filename,rough=.65,brightness=1.0,emissive=False):
    mat=UsdShade.Material.Define(stage,'/World/HomeLooks/'+name)
    shader=UsdShade.Shader.Define(stage,str(mat.GetPath())+'/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(rough)
    reader=UsdShade.Shader.Define(stage,str(mat.GetPath())+'/UV')
    reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
    reader.CreateOutput('result',Sdf.ValueTypeNames.Float2)
    texture=UsdShade.Shader.Define(stage,str(mat.GetPath())+'/Texture')
    texture.CreateIdAttr('UsdUVTexture')
    texture.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath('textures/'+filename))
    texture.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB')
    texture.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(brightness,brightness,brightness,1))
    texture.CreateInput('wrapS',Sdf.ValueTypeNames.Token).Set('repeat')
    texture.CreateInput('wrapT',Sdf.ValueTypeNames.Token).Set('repeat')
    texture.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(),'result')
    texture.CreateOutput('rgb',Sdf.ValueTypeNames.Float3)
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(),'rgb')
    if emissive:shader.CreateInput('emissiveColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(),'rgb')
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    if filename in ASSETS:
        upgrade_material(stage, str(mat.GetPath()), ASSETS[filename])
    return mat

cream=solid('WarmCream',(.85,.82,.74),.72)
quartz=solid('LightQuartz',(.89,.88,.82),.38)
sage=solid('SageGreen',(.30,.43,.36),.6)
sage_dark=solid('DarkSage',(.18,.28,.23),.56)
white=solid('Ivory',(.93,.91,.83),.58)
brass=solid('Brass',(.65,.46,.18),.28,.8)
black=solid('Charcoal',(.09,.10,.10),.42)
tile=solid('Tile',(.84,.88,.82),.34)
tile_alt=solid('TileAlt',(.78,.84,.78),.35)
terracotta=solid('Terracotta',(.53,.27,.17),.74)
leaf=solid('Leaf',(.18,.42,.22),.72)
wood=textured('OakCabinets','kitchen_wood.jpg',.48)
floor=textured('OakFloor','wood_floor.jpg',.52,1.15)
marble=textured('QuartzCounter','marble_01.jpg',.37,1.30)
plaster=solid('WarmOffWhiteWall',(.91,.90,.86),.88)
garden=textured('GardenView','symmetrical_garden.jpg',.9,1.20,True)

def bind(prim,material):UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)

def box(name,position,size,material):
    shape=UsdGeom.Cube.Define(stage,'/World/HomeSet/'+name)
    shape.CreateSizeAttr(1)
    shape.AddTranslateOp().Set(Gf.Vec3d(*position))
    shape.AddScaleOp().Set(Gf.Vec3f(*size))
    bind(shape.GetPrim(),material)
    if material.GetPrim().GetCustomDataByKey('textureResolution'):
        return box_uv_mesh(stage, shape.GetPrim())
    return shape

def cylinder(name,position,radius,height,material):
    shape=UsdGeom.Cylinder.Define(stage,'/World/HomeSet/'+name)
    shape.CreateRadiusAttr(radius);shape.CreateHeightAttr(height)
    shape.AddTranslateOp().Set(Gf.Vec3d(*position))
    bind(shape.GetPrim(),material)
    return shape

def sphere(name,position,radii,material):
    shape=UsdGeom.Sphere.Define(stage,'/World/HomeSet/'+name)
    shape.CreateRadiusAttr(1)
    shape.AddTranslateOp().Set(Gf.Vec3d(*position))
    shape.AddScaleOp().Set(Gf.Vec3f(*radii))
    bind(shape.GetPrim(),material)
    return shape

def quad(name,points,uv,material):
    mesh=UsdGeom.Mesh.Define(stage,'/World/HomeSet/'+name)
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    mesh.CreateFaceVertexCountsAttr([4]);mesh.CreateFaceVertexIndicesAttr([0,1,2,3])
    mesh.CreateDoubleSidedAttr(True)
    primvar=UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.faceVarying)
    primvar.Set([Gf.Vec2f(*p) for p in uv])
    bind(mesh.GetPrim(),material)
    return mesh

def horizontal(name,x0,x1,y0,y1,z,material,repeat=(1,1)):
    return quad(name,[(x0,y0,z),(x1,y0,z),(x1,y1,z),(x0,y1,z)],
                [(0,0),(repeat[0],0),(repeat[0],repeat[1]),(0,repeat[1])],material)

def vertical(name,x0,x1,y,z0,z1,material,repeat=(1,1)):
    return quad(name,[(x0,y,z0),(x1,y,z0),(x1,y,z1),(x0,y,z1)],
                [(0,0),(repeat[0],0),(repeat[0],repeat[1]),(0,repeat[1])],material)

# The task floor remains the physics support; these are visual-only room surfaces.
horizontal('TexturedOakFloor',-3.2,3.2,-3.25,1.8,.003,floor,(3.8,3))
box('Baseboard', (0,.552,.075),(5.1,.065,.15),white)
box('LeftBaseboard',(-2.52,-1.15,.075),(.06,3.6,.15),white)
# Keep the window wholly above and to the right of the existing counter.
vertical('WallLeft',-2.55,.97,.59,0,2.72,plaster,(3.5,2.7))
vertical('WallRight',2.20,2.55,.59,0,2.72,plaster,(.35,2.7))
vertical('WallBelowWindow',.97,2.20,.59,0,1.45,plaster,(1.23,1.45))
vertical('WallAboveWindow',.97,2.20,.59,2.35,2.72,plaster,(1.23,.37))
quad('LeftWall',[(-2.55,-3.0,0),(-2.55,.59,0),(-2.55,.59,2.72),(-2.55,-3.0,2.72)],
     [(0,0),(3.6,0),(3.6,2.7),(0,2.7)],plaster)
vertical('WindowGarden',1.0,2.17,.80,1.48,2.32,garden,(.26,.43))
window=stage.GetPrimAtPath('/World/HomeSet/WindowGarden')
UsdGeom.PrimvarsAPI(window).GetPrimvar('st').Set([Gf.Vec2f(.31,.27),Gf.Vec2f(.57,.27),Gf.Vec2f(.57,.70),Gf.Vec2f(.31,.70)])
for name,x in (('Left',.97),('Right',2.20)):
    box('WindowFrame'+name,(x,.51,1.90),(.065,.12,.97),white)
for name,z in (('Bottom',1.45),('Top',2.35)):
    box('WindowFrame'+name,(1.585,.51,z),(1.30,.12,.065),white)
box('WindowCenterMullion',(1.585,.49,1.90),(.037,.10,.84),white)
box('WindowCrossbar',(1.585,.49,1.90),(1.25,.10,.036),white)
box('WindowSill',(1.585,.46,1.42),(1.30,.21,.045),wood)
# Finish the original fixed counter with material bindings only; no new mesh
# enters the work surface, utensil holder, stove, spice rack, or drawer.
for path,material in (('/World/KitchenCounter/Top',quartz),('/World/KitchenCounter/Backsplash',white),
                      ('/World/KitchenCounter/LeftCabinet',sage),('/World/KitchenCounter/RightCabinet',sage)):
    bind(stage.OverridePrim(path),material)
# Wall cabinets and open shelves sit above and beside the task work surface.
box('UpperLeftBody',(-1.46,.28,1.99),(1.43,.38,.76),sage_dark)
for i,x in enumerate((-1.82,-1.10)):
    box(f'UpperDoor{i}',(x,.065,1.99),(.68,.035,.70),sage)
    box(f'UpperDoorTrim{i}',(x,.044,1.99),(.60,.006,.62),wood)
    box(f'UpperHandle{i}',(x+.27,.029,1.91),(.015,.035,.15),brass)
for i,z in enumerate((1.54,1.82)):
    box(f'OakShelf{i}',(-.30,.33,z),(.92,.29,.045),wood)
    for j,x in enumerate((-.62,-.42)):
        cylinder(f'ShelfCup{i}_{j}',(x,.24,z+.07),.043,.10,white)
# A small plant, cutting board, and hanging pendant add scale and warmth.
box('CuttingBoard',(-1.24,-.045,.87),(.34,.035,.46),wood)
box('CuttingBoardHandle',(-1.24,-.071,1.11),(.08,.015,.06),wood)
cylinder('PlantPot',(-.07,.26,1.91),.068,.115,terracotta)
for i,a in enumerate((-.9,-.4,.2,.8,1.25)):
    sphere(f'Leaf{i}',(-.07+.08*math.sin(a),.25+.05*math.cos(a),2.00+.03*math.sin(a*2)),(.065,.030,.045),leaf)
cylinder('PendantStem',(0,-.72,2.43),.013,.48,brass)
cylinder('PendantShade',(0,-.72,2.16),.16,.13,cream)
cylinder('PendantDiffuser',(0,-.72,2.083),.125,.008,white)
# Warm interior illumination with a soft daylight source at the opening.
ambient=UsdLux.DomeLight(stage.GetPrimAtPath('/World/Lights/Ambient'))
ambient.CreateIntensityAttr().Set(420)
ambient.CreateTextureFileAttr().Set(Sdf.AssetPath('textures/hd/residential_garden_4k.hdr'))
key=UsdLux.RectLight(stage.GetPrimAtPath('/World/Lights/Key'))
key.CreateIntensityAttr().Set(1150)
window_light=UsdLux.RectLight.Define(stage,'/World/HomeSet/WindowLight')
window_light.CreateIntensityAttr(1250)
window_light.CreateWidthAttr(1.15);window_light.CreateHeightAttr(.82)
window_light.CreateColorAttr(Gf.Vec3f(.91,.95,1.0))
window_light.AddTranslateOp().Set(Gf.Vec3d(1.585,.53,1.90))
window_light.AddRotateXOp().Set(-90)
pendant=UsdLux.SphereLight.Define(stage,'/World/HomeSet/PendantLight')
pendant.CreateIntensityAttr(520)
pendant.CreateRadiusAttr(.08)
pendant.CreateColorAttr(Gf.Vec3f(1.0,.78,.57))
pendant.AddTranslateOp().Set(Gf.Vec3d(0,-.72,2.05))
fill=UsdLux.RectLight.Define(stage,'/World/HomeSet/SoftInteriorFill')
fill.CreateIntensityAttr(1700)
fill.CreateWidthAttr(3.4);fill.CreateHeightAttr(1.8)
fill.CreateColorAttr(Gf.Vec3f(1.0,.93,.86))
fill.AddTranslateOp().Set(Gf.Vec3d(.1,-1.75,2.18))
fill.AddRotateXOp().Set(90)
stage.GetRootLayer().customLayerData={'purpose':'Visual-only kitchen backdrop; original task scene is a sublayer and is unchanged.',
                                      'materials':'Poly Haven CC0 textures, see texture_sources.json'}
stage.GetRootLayer().Save()
OUT.write_text(OUT.read_text().rstrip()+'\n')
print('Built',OUT)
print('Composition errors:',[str(x) for x in stage.GetCompositionErrors()])
