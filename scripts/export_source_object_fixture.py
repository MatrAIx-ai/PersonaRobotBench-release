"""Export procedural object/environment layers, excluding every robot pose."""
import argparse,hashlib,json
from pathlib import Path
from pxr import Usd,UsdGeom,UsdPhysics,Sdf
p=argparse.ArgumentParser();p.add_argument('--scenes',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
for row in json.loads((a.scenes/'scene_index.json').read_text()):
    source=Usd.Stage.Open(row['scene']);case=json.loads((Path(row['scene']).parent/'case.json').read_text());flat=Usd.Stage.Open(source.Flatten());out=a.output/str(row['number']);out.mkdir(parents=True,exist_ok=True);destination=out/'fixture.usda';destination.unlink(missing_ok=True);stage=Usd.Stage.CreateNew(str(destination));stage.SetDefaultPrim(UsdGeom.Xform.Define(stage,'/World').GetPrim());UsdGeom.SetStageMetersPerUnit(stage,1);UsdGeom.SetStageUpAxis(stage,'Z');stage.SetTimeCodesPerSecond(case['fps']);stage.SetFramesPerSecond(case['fps'])
    for name in ['SourceSceneCandidate','Friction','NativeContactMaterial','CartonHandleRubber','HeadphonePadMaterial','Camera','Light','Physics']:
        path='/World/'+name
        if flat.GetPrimAtPath(path):assert Sdf.CopySpec(flat.GetRootLayer(),path,stage.GetRootLayer(),path)
    overrides=[]
    for prim in source.Traverse():
        if '/Actors/' in str(prim.GetPath()) and prim.HasAPI(UsdPhysics.CollisionAPI):
            rel=prim.GetRelationship('material:binding:physics');overrides.append({'path':str(prim.GetPath()),'collision_enabled':bool(UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()),'physics_material_targets':[str(p) for p in rel.GetTargets()]})
    assert not stage.GetPrimAtPath('/World/Actors')
    for prim in stage.Traverse():
        assert not prim.IsA(UsdPhysics.Joint),'No holding or robot joints may enter the object template'
        for attr in prim.GetAttributes():assert not attr.GetTimeSamples(),'No motion samples may enter the object template'
    stage.GetRootLayer().Save()
    assert not stage.GetRootLayer().subLayerPaths
    case.pop('motion_path',None);case.pop('source_scene',None)
    keys=['number','sample','task_group','checker','criteria_commit','objects','supports','regions','goals','config','residue','headphone','screw','appliance']
    case['object_scene_spec']={k:v for k,v in case['object_scene_spec'].items() if k in keys}
    case['object_scene_spec']['source_motion_sha256']=case['motion_sha256']
    case.update(scene_alignment='Independent object-only workspace fit; native robot poses unchanged',fixture_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),fixture_kind='PROCEDURAL_OBJECT_ENVIRONMENT_ONLY',source_collision_overrides=overrides,source_archives_redistributed=False,shared_scene_persona_eligible=False,scope='SOURCE_LOCKED_OBJECT_STATE_DIAGNOSTIC_V1')
    (out/'fixture.json').write_text(json.dumps(case,indent=2)+'\n');print('EXPORTED_OBJECT_ONLY',row['number'],case['fixture_sha256'])
