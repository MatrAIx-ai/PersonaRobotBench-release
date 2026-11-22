#!/usr/bin/env python3
"""CPU-only B07 v2d fix inventory. Never launches a simulator or model.
Builds private five-package mappings; prepared interfaces are not runtime acceptance.
"""
import argparse, collections, hashlib, json, os, pathlib, platform, sys
from datetime import datetime, timezone
ROOT=pathlib.Path(__file__).resolve().parents[1]
P=ROOT/'handoff/b07_20261108'
CACHE={}
def read(p): return json.loads(pathlib.Path(p).read_text())
def sha(p):
 p=pathlib.Path(p)
 if not p.is_file(): return None
 key=(str(p),p.stat().st_size,p.stat().st_mtime_ns)
 if key not in CACHE:
  h=hashlib.sha256()
  with p.open('rb') as f:
   for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
  CACHE[key]=h.hexdigest()
 return CACHE[key]
def ref(p,expected=None):
 p=pathlib.Path(p);p=p if p.is_absolute() else ROOT/p
 d={'path':str(p),'exists':p.is_file(),'sha256':sha(p),'bytes':p.stat().st_size if p.is_file()else None}
 try:d['relocation_path']='workspace/'+str(p.relative_to(ROOT))
 except ValueError:d['relocation_path']='external/'+str(p).lstrip('/')
 if expected:d.update(expected_sha256=expected,hash_matches=d['sha256']==expected)
 return d
def flag(c,k):return c[c.index(k)+1]if k in c else None
def dump(p,a):
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x')as f:json.dump(a,f,indent=2,default=str);f.write('\n')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--specification',default=str(P/'reports/v2d_fix_20261111_01/source_specification.private.json'));ap.add_argument('--expected-specification-sha256',default='b9dd8d577af86faccf1a320ca1e0a7e69773bfbcf5fdd8a3f4aca4cd46283d32');args=ap.parse_args()
 specpath=pathlib.Path(args.specification).resolve();specpin='b9dd8d577af86faccf1a320ca1e0a7e69773bfbcf5fdd8a3f4aca4cd46283d32'
 if not specpath.is_file():raise ValueError('Required pinned specification is missing: '+str(specpath))
 if args.expected_specification_sha256!=specpin or sha(specpath)!=specpin:raise ValueError('Required specification SHA256 pin mismatch')
 out=pathlib.Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
 matrixpath=P/'reports/delivery_matrix_20261109_16/per_id.private.json';matrix=read(matrixpath)
 regpath=ROOT/'outputs/v2d_tasks/b07_interfaces_evaluated_remaining_native_20261109_13/summary.json';registry=read(regpath);ri={x['clip_id']:x for x in registry['interfaces']}
 sourcepath=P/'reports/remaining_native_batch_20261109_01/source_execution_index.private.json';si={x['id']:x for x in read(sourcepath)['rows']}
 scopepath=P/'reports/parallel_delivery_20261109_01/scene_interface_scope_audit_01.private.json';scope=read(scopepath)
 samples={d:{x['sample_id']:x for x in read(ROOT/f'manifests/{d}.json')['samples']}for d in ['arctic','ntu120']}
 from pxr import Usd,UsdGeom,UsdUtils,Sdf
 scenes={};rows=[];dependencies={};counts=collections.Counter()
 def dep(p,expected=None):
  x=ref(p,expected);dependencies[x['path']]=x;return x
 vendor=[dep(x['path'],x.get('sha256'))for x in scope['vendor_selected_composition']['composed_dependency_layers']]
 mdl=dep('/home/myid/zl00705/envs/sonic-isaac/lib/python3.11/site-packages/isaacsim/kit/mdl/core/Base/OmniPBR.mdl')
 for m in matrix:
  i=m['id'];idx=si[i];s=samples[idx['source_dataset']][idx['dataset_sequence_id']];ep=pathlib.Path(m['durable_episode']);e=read(ep);base=ep.parent;interpath=pathlib.Path(ri[i]['path']);inter=read(interpath);execute=m['commands'].get('execute',inter['commands']['execute']);scene=flag(execute,'--scene');gaps=[];repairs=[]
  if sha(ep)!=m['durable_episode_sha256']:repairs.append('SELECTED_EPISODE_HASH_MISMATCH')
  sourcefiles=[]
  expected={x['local_path']:x.get('sha256')for x in s.get('provenance',{}).get('source_files',[])if 'local_path'in x}
  for role,path in s.get('files',{'source':s['source_file']}).items():
   if isinstance(path,str):sourcefiles.append(dict(role=role,**dep(path,expected.get(path))))
  if not any(x['path']==str(ROOT/s['source_file'])for x in sourcefiles):sourcefiles.append(dict(role='primary_source',**dep(s['source_file'],idx['raw_source_sha256'])))
  for x in sourcefiles:
   if not x['exists']:gaps.append('SOURCE_DEPENDENCY_MISSING:'+x['role'])
   if x.get('hash_matches')is False:repairs.append('SOURCE_HASH_MISMATCH:'+x['role'])
  motion={'source_dataset':idx['source_dataset'],'query_id':idx['dataset_sequence_id'],'anonymous_user_id':idx['source_user_id'],'action_label':s['action'],'release_provenance':s.get('provenance'),'license':s.get('license'),'files':sourcefiles,'index':dep('motion_player/index.json'),'manifest':dep('manifests/'+idx['source_dataset']+'.json'),'raw_source_not_astra_trajectory':True,'source_motion_modified':e.get('original_motion_modified'),'source_motion_used_as_controller':e.get('environment_binding',{}).get('source_motion_used_as_controller',False),'source_playback_binding':inter.get('source_playback_binding'),'source_to_g1_mapping_claim':'NOT_INFERRED_FROM_ASTRA_EXECUTION; explicit source retarget evidence required separately','derived_astra_trajectory':dep(base/'measured_state.npz',e.get('trace_sha256')),'source_record_metadata_sha256':e.get('source_binding',{}).get('source_record_sha256'),'source_record_sha_is_not_raw_file_sha':True,'coordinate_and_clock_contract':{'source_units':s.get('provenance',{}).get('units'),'source_timing':s.get('provenance',{}).get('timing'),'source_capture_timestamps_inferred':False,'robot_lengths':'meters','robot_joint_positions':'radians','robot_quaternion_order':'wxyz','robot_palm_observation_frame':'root/base frame','robot_trace_frame':'USD world frame, see scene up_axis/meters_per_unit','robot_physics_hz':e.get('provenance',{}).get('physics_hz'),'robot_physics_dt_s':e.get('provenance',{}).get('physics_dt_s'),'robot_source_clock_alignment_claimed':False,'simulation_paused_during_inference':e.get('physics_paused_during_inference')}}
  scene_ref=dep(scene,e.get('source_scene_sha256'))if scene else None
  asset=base/'asset_scene.usdc'
  if asset.exists():
   key=sha(asset)
   if key not in scenes:
    stage=Usd.Stage.Open(str(asset));ls,aa,un=UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(asset)));phys=[];joints=[];colliders=[];bodies=[]
    for prim in stage.Traverse():
     attrs={str(a.GetName()):a.Get()for a in prim.GetAttributes()if any(z in str(a.GetName()).lower()for z in ['physics:','physx','drive:'])}
     if attrs:phys.append({'prim':str(prim.GetPath()),'type':str(prim.GetTypeName()),'attributes':attrs})
     if str(prim.GetTypeName()).endswith('Joint'):joints.append(str(prim.GetPath()))
     if any('CollisionAPI'in str(x)for x in prim.GetAppliedSchemas()):colliders.append(str(prim.GetPath()))
     if any('RigidBodyAPI'in str(x)for x in prim.GetAppliedSchemas()):bodies.append(str(prim.GetPath()))
    info={'scene_sha256':key,'snapshot':dep(asset),'up_axis':str(UsdGeom.GetStageUpAxis(stage)),'meters_per_unit':UsdGeom.GetStageMetersPerUnit(stage),'layers':[dep(x.realPath or x.identifier)for x in ls if not x.anonymous],'assets':[dep(x)for x in aa if pathlib.Path(x).exists()],'unresolved_asset_paths_in_plain_usd':un,'isaac_mdl_resolver_dependency':mdl,'resolver_configuration_relocated_acceptance':'NOT_RUN','physics_attributes':phys,'joint_paths':joints,'collider_paths':colliders,'rigid_body_paths':bodies,'all_selected_vendor_dependencies':vendor,'selected_vendor_variants':scope['vendor_selected_composition']['selected_variants']};scenes[key]=info;dump(out/'scenes'/f'{key}.private.json',info)
   sceneinfo=scenes[key]
  else:sceneinfo={};gaps.append('ASSET_SCENE_SNAPSHOT_MISSING')
  cmds=inter['commands'];relay=cmds.get('astra_relay',[]);relaytarget=flag(relay,'--interface');relayinter=read(relaytarget)if relaytarget and pathlib.Path(relaytarget).exists()else{};relayexec=relayinter.get('commands',{}).get('execute',[])
  # Output binding is semantic; argv formatting or GPU flag differences alone are not errors.
  relay_output=flag(relayexec,'--output');expected_output=str(base)
  stale=bool(relaytarget and relay_output!=expected_output)
  if stale:repairs.append('PUBLISHED_RELAY_SELECTS_DIFFERENT_EXECUTION_OUTPUT')
  newinterface=out/'interfaces'/f'clip_{i}.private.json';prepared=json.loads(json.dumps(inter));prepared['schema']='b07_v2dfix_prepared_interface.v1';prepared['historical_interface']=ref(interpath)
  fresh=out/'fresh_runs'/f'clip_{i}';fresh_execute=fresh/'execute';fresh_replay=fresh/'replay'
  declared_gpu=[v.split('=',1)[1]for v in execute if isinstance(v,str)and v.startswith('ISAAC_GPU_INDEX=')]
  gpu=flag(execute,'--gpu')or (declared_gpu[-1]if declared_gpu else None)
  if gpu is None or gpu not in ['0','1','6','7']:raise ValueError('Selected execute has no supported explicit GPU provenance')
  def freshcmd(c):
   result=[]
   for token in c:
    if not isinstance(token,str):result.append(token);continue
    token=token.replace(str(base),str(fresh_execute))
    if token.startswith('ISAAC_GPU_INDEX='):token='ISAAC_GPU_INDEX='+gpu
    result.append(token)
   return result
  prepared['commands']={k:freshcmd(c)for k,c in cmds.items()if isinstance(c,list)and k!='astra_relay'}
  prepared['commands']['execute']=freshcmd(execute)
  # Fresh output paths prevent collision with retained historical evidence.
  for k,c in prepared['commands'].items():
   if '--output'in c:c[c.index('--output')+1]=str(fresh_replay if k=='replay'else fresh/'score.json'if k=='score'else fresh/k)
   if k=='execute'and '--output'in c:c[c.index('--output')+1]=str(fresh_execute)
   if k=='replay'and '--input'in c:c[c.index('--input')+1]=str(fresh_execute)
   if k=='score'and '--measurement-dir'in c:c[c.index('--measurement-dir')+1]=str(fresh_execute)
   if '--gpu'in c:
    for at in range(len(c)-1):
     if c[at]=='--gpu':c[at+1]=gpu
  prepared['commands']['astra_relay']=[sys.executable,str(ROOT/'scripts/serve_b07_local_astra.py'),'--interface',str(newinterface),'--public-root',str(fresh/'public_cli'),'--gpu',gpu,'--codex','/home/myid/zl00705/.local/bin/codex']
  prepared['historical_selected_execute_argv']=execute
  scope_overlay=P/'reports/v2d_fix_20261111_01/evidence/scope_overlay_01'/f'clip_{i}.private.json'
  if scope_overlay.is_file():
   scope_metadata=read(scope_overlay);prepared['display_task_name']=scope_metadata['display_task_name'];prepared['evaluation_instruction_verbatim']=scope_metadata['evaluation_instruction_verbatim'];prepared['evaluation_scope_overlay']=ref(scope_overlay);prepared['evaluation_scope_limitations']=scope_metadata['limitations']
  prepared['evaluation_delivery_complete']=False;prepared['data_acceptance_status']='NEEDS_EVIDENCE';prepared['prepared_only_not_executed']=True;dump(newinterface,prepared)
  # Hash the complete retained execution files, including frozen dependencies, policies and event bindings.
  execution_files=[dep(x)for x in sorted(base.iterdir())if x.is_file()]
  command_deps=[]
  for c in cmds.values():
   if isinstance(c,list):
    for x in c:
     if isinstance(x,str)and x.startswith('/')and pathlib.Path(x).is_file():command_deps.append(dep(x))
  gaps.extend(['RELOCATED_ENVIRONMENT_AND_COMMAND_SMOKE_TEST_NOT_PERFORMED','REFERENCE_IDLE_WRONG_TARGET_ACTUAL_COVERAGE_PENDING_PHYSICAL_OWNER','PERSONA_ACCEPTANCE_OR_NA_PENDING_PERSONA_OWNER'])
  # An unclaimed derived G1 retarget is a scope disclosure, not an extra task-only acceptance requirement.
  scene_pack={'original_scene':scene_ref,'retained_asset_snapshot':dep(asset),'scene_property_snapshot':str(out/'scenes'/f'{sha(asset)}.private.json'),'embodiment':inter.get('embodiment'),'query_environment_mapping':e.get('environment_binding'),'captured_query_initial_state_preserved':e.get('environment_binding',{}).get('captured_query_initial_state_preserved'),'physics_runtime_provenance':e.get('provenance'),'bindings':inter.get('bindings'),'published_commands':cmds,'historical_relay_target':relaytarget,'historical_relay_output':relay_output,'selected_output':expected_output,'relay_execution_output_mismatch':stale,'prepared_interface':dep(newinterface),'prepared_not_runtime_validated':True}
  reports={k:dep(m[k])for k in ['criteria_path','actuator_audit_report','world_geometry_report','peak_minimum_translation_report','replay_audit_report','visual_review_sheet','stdout_log']if m.get(k)and pathlib.Path(m[k]).is_file()}
  row={'id':i,'five_packages':{'source_data':motion,'runnable_scene':scene_pack,'task_acceptance':{'frozen_contract':dict(dep(base/'frozen_contract.json'),canonical_json_sha256=hashlib.sha256(json.dumps(read(base/'frozen_contract.json'),sort_keys=True,separators=(',',':')).encode()).hexdigest(),expected_canonical_json_sha256=e.get('contract_sha256')),'frozen_checkers':[x for x in execution_files if 'checker'in pathlib.Path(x['path']).name],'reports':reports,'reference_idle_wrong_target_coverage':'PENDING_PHYSICAL_OWNER_NO_INFERENCE_FROM_TASK_FAIL','raw_task_status':e.get('task_status'),'raw_physical_status':e.get('physical_quality')},'user_information':{'owner':'persona_completion','source_profile':s.get('explicit_persona'),'source_user_id':s.get('user_id'),'historical_persona_status':m['Persona'],'new_acceptance_or_na':'PENDING_PERSONA_OWNER'},'reproduction':{'historical_selected_episode':dep(ep,m['durable_episode_sha256']),'retained_execution_files':execution_files,'command_file_dependencies':command_deps,'clear_replay':dep(m['durable_replay']),'historical_replay_audit':reports.get('replay_audit_report'),'original_code_pr':m.get('existing_code_pr'),'original_publication_commit':m.get('publication_commit'),'portable_dependency_manifest':str(out/'dependency_manifest.private.json'),'relocated_run_verified':False}},'confirmed_historical_interface_problems':repairs,'acceptance_gaps':gaps,'suggested_historical_status':'NEEDS_REPAIR'if repairs else 'NEEDS_EVIDENCE','prepared_package_status':'NEEDS_EVIDENCE','historical_evaluation_delivery_does_not_grant_data_ready':True}
  counts[row['suggested_historical_status']]+=1;dump(out/'per_id'/f'clip_{i}.private.json',row);rows.append(row)
 manifest={'schema':'b07_v2dfix_private_dependency_manifest.v1','files':list(dependencies.values()),'content_hash_algorithm':'sha256','license_rule':'Private source/vendor assets require authorized installation; no redistribution granted by manifest','environment':{'audit_python':sys.executable,'python':platform.python_version(),'isaac_python':'/home/myid/zl00705/envs/sonic-isaac/bin/python','isaac_install_requirement':'Match retained PhysX/Isaac binaries and runtime certificates; not replaced by audit environment','platform':platform.platform(),'sdk_environment_transfer_verified':False},'workspace_root_at_audit':str(ROOT),'relocation_rule':'workspace/ maps to chosen checkout; external/ is a named separately installed dependency, never assumed present','all_declared_files_present':all(x['exists']for x in dependencies.values()),'portable_runtime_acceptance':False};dump(out/'dependency_manifest.private.json',manifest)
 summary={'schema':'b07_v2dfix_five_package_evidence_map.v1','created_at_utc':datetime.now(timezone.utc).isoformat(),'count':len(rows),'baseline_matrix':ref(matrixpath),'baseline_registry':ref(regpath),'source_specification':ref(specpath,specpin),'builder':ref(__file__),'historical_gate_counts':dict(counts),'prepared_package_status_counts':{'NEEDS_EVIDENCE':len(rows)},'data_ready_count':0,'rows':[{'id':x['id'],'mapping':str(out/'per_id'/f"clip_{x['id']}.private.json"),'mapping_sha256':sha(out/'per_id'/f"clip_{x['id']}.private.json"),'suggested_historical_status':x['suggested_historical_status'],'problems':x['confirmed_historical_interface_problems']}for x in rows],'new_model_calls':0,'new_physics_steps':0,'imports_isaac_sdk':False};dump(out/'five_package_mapping.private.json',summary);print(json.dumps({'count':len(rows),'gate_counts':dict(counts),'unique_dependencies':len(dependencies),'scenes':len(scenes)}))
if __name__=='__main__':main()
