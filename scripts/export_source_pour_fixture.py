"""Export a portable object fixture, with no robot meshes or motion samples."""
import argparse,hashlib,json
from pathlib import Path
from pxr import Usd,UsdPhysics,UsdUtils
p=argparse.ArgumentParser();p.add_argument('--scene',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--body-center-world-shift',type=float,nargs=3);a=p.parse_args();case=json.loads((a.scene.parent/'case.json').read_text());stage=Usd.Stage.Open(str(a.scene));overrides=[]
assert not case.get('finger_pad_contact_model'),'Do not export altered robot compliance'
for prim in stage.Traverse():
 if '/Actors/' in str(prim.GetPath()) and prim.HasAPI(UsdPhysics.CollisionAPI):
  overrides.append({'path':str(prim.GetPath()),'collision_enabled':bool(UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()),'physics_material_targets':[str(x) for x in prim.GetRelationship('material:binding:physics').GetTargets()]})
flat=stage.Flatten();objects=Usd.Stage.Open(flat);objects.RemovePrim('/World/Actors')
assert not any('/Actors/' in str(p.GetPath()) for p in objects.Traverse())
paths=[];UsdUtils.ModifyAssetPaths(flat,lambda ref:paths.append(ref) or ref);assert not paths,'Object fixture still references an external asset'
a.output.mkdir(parents=True,exist_ok=True);flat.Export(str(a.output/'fixture.usda'))
config={k:case[k] for k in ['number','sample','actors','motion_sha256','source_timestamps_s','fps','actor_prim_paths','water_measurement','initial_pitcher_position','initial_pitcher_quaternion_wxyz','initial_cup_position','fit_parameters']}
config['fit_parameters']={k:v for k,v in config['fit_parameters'].items() if k not in ['baseline','output']};config.update(schema='source_locked_pour_fixture_v1',source_collision_overrides=overrides,scope='Object fixture around the immutable original archive; kinematic contact replay, not autonomous policy execution',source_sha256_required=True,robot_contact_material_scope='Shared rigid contact friction authored for this derived scene; original robot geometry and all motion samples retained',holding_constraints=False,runtime_object_commands=False)
for k in ['shared_handle_profile','handle_body_offset','handle_contact_model','fluid_calibration','initial_static_fit','initial_inventory_authoring','canted_bail_handle']:
 if k in case:config[k]=case[k]
if 'canted_bail_handle' in config and a.body_center_world_shift is not None:
 config['canted_bail_handle'].update(body_center_world_offset_m=a.body_center_world_shift,preserve_body_geometric_center_before_offset=config['canted_bail_handle'].pop('preserve_body_geometric_center',False))
if 'initial_static_fit' in config:
 baseline=config.pop('initial_static_fit');baseline['calibration_run_id']=Path(baseline.pop('validation')).parents[1].name;config['baseline_static_grip_fit']=baseline
if 'fluid_calibration' in config:config['fluid_calibration']['calibration_report']='reports/source_pour_20261017/water_calibration.json'
if 'handle_contact_model' in config:
 config['handle_contact_model'].pop('robot_materials_and_motion_unchanged',None);config['handle_contact_model']['robot_contact_compliance']='Rigid source hand; compliance only on object rubber'
config['physics_dt_recommended_s']=1/480
config['shared_scene_persona_comparison_eligible']=False
config['fixture_relationship']='Same vessel body/cup dimensions and initial water inventory; clip-specific handle geometry and initial poses'
config['fixture_sha256']=hashlib.sha256((a.output/'fixture.usda').read_bytes()).hexdigest();(a.output/'fixture.json').write_text(json.dumps(config,indent=2),encoding='utf-8');print('EXPORTED_OBJECT_ONLY',case['number'],config['fixture_sha256'],flush=True)
