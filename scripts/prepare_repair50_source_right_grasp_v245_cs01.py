"""Opt-in right initial grip completion rebound to original native categories.

All source body23/wrist references and clocks stay exact. Left native inferred
references, including earlier clearance completion, remain unchanged. No object
trajectory or holding constraint is authored. Static feasibility is not success.
"""
from pathlib import Path
import argparse,hashlib,json,subprocess,shutil,sys
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics
from fit_sports_initial_contact import source_for
from inferred_finger_adapter import load_adapter
p=argparse.ArgumentParser();p.add_argument('--candidate',type=Path,required=True);p.add_argument('--profile-parent',type=Path,required=True);p.add_argument('--base-scene',type=Path,required=True);p.add_argument('--wrists',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=Path(__import__('fit_sports_initial_contact').__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();source,motion,digest=source_for(606)
reportfile=a.candidate/'report.json';report=json.loads(reportfile.read_text());assert report['status']=='INITIAL_CONTACT_GEOMETRY_AND_LIMITED_WRENCH_CANDIDATE' and report['limited_static_wrench_feasible'] and report['only_right_initial_finger_angles_searched'] and report['left_initial_angles_unchanged'];assert report['source_motion_sha256']==digest and report['predicted_normal_force_by_hand_N']['left']==0
constant=a.candidate/'finger_adapter.json';initial,initial_record=load_adapter(constant,source,digest,606);parent,profile=load_adapter(a.profile_parent,source,digest,606);assert all(initial[0][n]==parent[0][n] for n in initial[0] if n.startswith('left_'))
state=root/'outputs/repair50_20261019/ntu3_source_hand_states_v1/606_private_source_hand_states.npz'
with np.load(state,allow_pickle=False) as z:assert not z['right_usable_categorical_observation'][0] and not z['left_usable_categorical_observation'].any()
preview=a.candidate/'private_adapted_initial.usdc';files=[motion,constant,reportfile,a.profile_parent,a.wrists,preview,state,Path(__file__),root/'scripts/derive_repair50_category_fingers_cs01.py']+[f for f in a.base_scene.rglob('*') if f.is_file()];dependencies={str(f):sha(f) for f in files}
a.output.mkdir(parents=True,exist_ok=False);(a.output/'preparer_snapshot.py').write_bytes(Path(__file__).read_bytes());subprocess.run([sys.executable,str(root/'scripts/derive_repair50_category_fingers_cs01.py'),'--number','606','--initial-adapter',str(constant),'--output',str(a.output/'categories')],check=True)
record=json.loads((a.output/'categories/finger_adapter.json').read_text())
for n in record['finger_positions_rad']:
 if n.startswith('left_'):record['finger_positions_rad'][n]=[x[n] for x in parent]
for k in ('dynamic_finger_hands','finger_drive_gain_units','finger_drive_stiffness','finger_drive_damping','articulated_physical_hand','authored_finger_contact_material'):record[k]=profile[k]
record['finger_drive_preload_rad']={};record.update(provenance='Explicit new right initial grip inference; original high-confidence right categories rebound causally, left references preserved; not observed human joint angles',source_body23_wrists_and_clock_modified=False,only_missing_initial_right_grip_completed=True,source_left_fingers_preserved=True,controller_profile_delta=dict(parent_preload_rad=profile.get('finger_drive_preload_rad',{}),current_preload_rad={},purpose='Zero-preload physical baseline for newly fitted right grip; not inherited force support'),parent_finger_adapter_sha256=sha(a.profile_parent),static_initial_candidate_sha256=sha(reportfile),physical_success='NOT_VALIDATED')
fingers=a.output/'finger_adapter.json';fingers.write_text(json.dumps(record,indent=2));actual,_=load_adapter(fingers,source,digest,606);assert all(actual[i][n]==parent[i][n] for i in range(len(actual)) for n in parent[i] if n.startswith('left_'));assert actual[0]==initial[0]
rate=max(abs(actual[i+1][n]-actual[i][n])/(source['target_times_seconds'][i+1]-source['target_times_seconds'][i]) for i in range(len(actual)-1) for n in actual[i]);assert rate<=6+1e-8
scene=a.output/'scene/606';scene.mkdir(parents=True);shutil.copyfile(preview,scene/'initial.usdc');stage=Usd.Stage.Open(str(scene/'initial.usdc'));ball=stage.GetPrimAtPath('/World/Objects/basketball');sphere=next(v for v in Usd.PrimRange(ball) if v.IsA(UsdGeom.Sphere));assert abs(UsdGeom.Sphere(sphere).GetRadiusAttr().Get()-report['radius_m'])<1e-8;assert abs(UsdPhysics.MassAPI(ball).GetMassAttr().Get()-report['mass_kg'])<1e-6
center=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(sphere)).T[:3,3];assert np.max(abs(center-np.array(report['ball_center_world_m'])))<1e-8
shutil.copyfile(a.base_scene/'private_scoring_config.json',scene/'private_scoring_config.json');c=json.loads((scene/'private_scoring_config.json').read_text());assert abs(c['ball_radius_m']-report['radius_m'])<1e-8
fit=json.loads((a.base_scene/'fit.json').read_text());fit['objects']=[dict(path='/World/Objects/basketball',position_m=center.tolist())];fit['right_initial_grip_inference']=dict(candidate_report_sha256=sha(reportfile),source_body23_wrists_and_clock_modified=False,source_angles_observed=False,static_model_not_physics=True);(scene/'fit.json').write_text(json.dumps(fit,indent=2))
assert all(sha(Path(f))==h for f,h in dependencies.items());out=dict(number=606,status='NEW_RIGHT_GRIP_REQUIRES_FULL_SOURCE_REFERENCE_AND_PHYSICAL_AUDITS',dependencies=dependencies,source_motion_sha256=digest,source_arrays_or_timestamps_modified=False,source_body23_and_all_wrist_references_preserved=True,left_finger_references_preserved=True,right_fingers_are_inferred_native_category_completion=True,maximum_inferred_finger_rate_rad_s=float(rate),physical_success='NOT_VALIDATED',finger_adapter_sha256=sha(fingers),wrist_adapter_sha256=sha(a.wrists),scene_sha256=sha(scene/'initial.usdc'))
(a.output/'report.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='dependencies'}),flush=True)
