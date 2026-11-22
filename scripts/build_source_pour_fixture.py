"""Compose object-only fixtures with verified, unchanged native motion bundles."""
import argparse,hashlib,importlib.util,json
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Sdf,Gf
from motion_player import ROOT,ensure_bundle,validate_bundle

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
 p=argparse.ArgumentParser();p.add_argument('--numbers',type=int,nargs='+',default=[120,159]);p.add_argument('--output',type=Path,required=True);p.add_argument('--bundle-root',type=Path);p.add_argument('--fixture-root',type=Path,default=ROOT/'motion_player/task_models/groups/pour_water/source_locked');a=p.parse_args();index=json.loads((ROOT/'motion_player/index.json').read_text());rows=[]
 for number in a.numbers:
  folder=a.fixture_root/str(number);case=json.loads((folder/'fixture.json').read_text());fixture=folder/'fixture.usda';assert digest(fixture)==case['fixture_sha256'],'Fixture changed without a matching manifest';row=next(r for r in index['samples'] if r['number']==number);assert row['key']==case['sample'];alternate=a.bundle_root/row['playback']['bundle'] if a.bundle_root else None
  if alternate and (alternate/'checksums.json').exists():validate_bundle(alternate);bundle=alternate
  else:bundle=ensure_bundle(row,index['commit'])
  catalog=json.loads((bundle/'catalog.json').read_text());meta=json.loads((bundle/row['playback']['metadata']).read_text());motion=bundle/meta['motion'];assert digest(motion)==case['motion_sha256'],'Refusing a different or generated trajectory'
  with np.load(motion,allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
  times=arrays['target_times_seconds'];assert times.tolist()==case['source_timestamps_s'];spec=importlib.util.spec_from_file_location('original_source_reader',bundle/'load_sample.py');reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader);reader.read_sample=lambda base,key:(catalog,meta,arrays);stage,_,_=reader.compose_sample(bundle,row['key'])
  obj=Usd.Stage.Open(str(fixture));world=obj.GetPrimAtPath('/World')
  for child in world.GetChildren():
   assert child.GetName()!='Actors';stage.RemovePrim(child.GetPath());assert Sdf.CopySpec(obj.GetRootLayer(),child.GetPath(),stage.GetRootLayer(),child.GetPath())
  stage.SetTimeCodesPerSecond(case['fps']);stage.SetFramesPerSecond(case['fps']);stage.SetStartTimeCode(float(times[0]*case['fps']));stage.SetEndTimeCode(float(times[-1]*case['fps']));stage.SetInterpolationType(Usd.InterpolationTypeHeld);UsdGeom.SetStageMetersPerUnit(stage,1);UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
  for actor in case['actors']:
   matrices=reader.matrices(arrays[actor+'_positions_m'],arrays[actor+'_quaternions_wxyz'])
   for k,name in enumerate(arrays[actor+'_link_names'].tolist()):
    xf=UsdGeom.Xformable(stage.GetPrimAtPath(case['actor_prim_paths'][actor][name]));assert xf;xf.ClearXformOpOrder();op=xf.AddTransformOp();xf.SetResetXformStack(True)
    for i,t in enumerate(times):op.Set(Gf.Matrix4d(matrices[i,k].T.tolist()),float(t*case['fps']))
  for override in case['source_collision_overrides']:
   prim=stage.GetPrimAtPath(override['path']);assert prim;UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(override['collision_enabled']);UsdShade.MaterialBindingAPI.Apply(prim);rel=prim.CreateRelationship('material:binding:physics');rel.SetTargets(override['physics_material_targets'])
  assert digest(motion)==case['motion_sha256'];destination=a.output/str(number);destination.mkdir(parents=True,exist_ok=True);scene=destination/'source_scene.usda';stage.GetRootLayer().Export(str(scene));case.update(motion_path=str(motion.resolve()),source_fixture=str(fixture.resolve()),source_fixture_sha256=digest(fixture),source_clock_unchanged=True,scope='SOURCE_LOCKED_SCENE_CANDIDATE');(destination/'case.json').write_text(json.dumps(case,indent=2),encoding='utf-8');rows.append({'number':number,'scene':str(scene.resolve())});print('BUILT_SOURCE_LOCKED',number,flush=True)
 a.output.mkdir(parents=True,exist_ok=True);(a.output/'scene_index.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')

if __name__=='__main__':main()
