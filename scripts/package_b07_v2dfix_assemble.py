#!/usr/bin/env python3
"""Assemble CPU-only source/interface evidence with external owner results.
Acceptance gates are explicit exceptions,including under Python optimization.
Prepared outputs never imply runtime or data-READY acceptance.
"""
import argparse,datetime,hashlib,json,pathlib,shutil
ROOT=pathlib.Path(__file__).resolve().parents[1]
P=ROOT/'handoff/b07_20261108/reports/v2d_fix_20261111_01'
SPECIFICATION_SHA256='b9dd8d577af86faccf1a320ca1e0a7e69773bfbcf5fdd8a3f4aca4cd46283d32'
IDS=list(range(454,501))+[605,606,607]
def read(p):return json.loads(pathlib.Path(p).read_text())
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def ref(p):return {'path':str(p),'sha256':sha(p)}
def canon(a):return hashlib.sha256(json.dumps(a,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def write(p,a):pathlib.Path(p).open('x').write(json.dumps(a,indent=2)+'\n')
def require(condition,message):
 if not condition:raise ValueError(message)
def verify_specification(summary,expected_pin):
 require(expected_pin==SPECIFICATION_SHA256,'Required specification CLI pin differs')
 spec=summary.get('source_specification')
 require(isinstance(spec,dict),'Required specification metadata is missing')
 require(spec.get('exists') is True and spec.get('sha256')==spec.get('expected_sha256')==SPECIFICATION_SHA256,'Required specification metadata/pin differs')
 path=pathlib.Path(spec.get('path',''))
 require(path.is_file(),'Required pinned specification file is missing')
 require(sha(path)==SPECIFICATION_SHA256,'Required specification file SHA256 differs')
 return spec

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--audit',required=True);ap.add_argument('--retained-supplements',required=True);ap.add_argument('--controls',default=str(P/'controls/control_coverage_01.private.json'));ap.add_argument('--persona',default=str(P/'persona/user_information_50.private.json'));ap.add_argument('--expected-specification-sha256',default=SPECIFICATION_SHA256);args=ap.parse_args()
 r=pathlib.Path(args.audit).resolve();prev=pathlib.Path(args.retained_supplements).resolve();summary=read(r/'five_package_mapping.private.json');spec=verify_specification(summary,args.expected_specification_sha256)
 persona_rows=read(args.persona)['rows'];control_rows=read(args.controls)['rows'];persona={x['id']:x for x in persona_rows};controls={x['id']:x for x in control_rows}
 require(len(persona_rows)==len(control_rows)==50 and set(persona)==set(controls)==set(IDS),'Persona/control scope must have50unique exact IDs')
 source_branches=prev/'source_branch_mapping_50.private.json';runtime_environment=prev/'runtime_environment.private.json';resolver=prev/'isaac_python_usd_resolver_preflight.private.json'
 for path in [source_branches,runtime_environment,resolver]:require(path.is_file(),'Required retained supplement missing:'+str(path))
 rows=[];verified=[];prepared_outputs=[]
 source_index={x['id']:x for x in read(ROOT/'handoff/b07_20261108/reports/remaining_native_batch_20261109_01/source_execution_index.private.json')['rows']}
 for i in IDS:
  orig=r/'per_id'/f'clip_{i}.private.json';a=read(orig);pr=r/'interfaces'/f'clip_{i}.private.json';prepared=read(pr);ep=pathlib.Path(a['five_packages']['reproduction']['historical_selected_episode']['path']);e=read(ep);exe=prepared['historical_selected_execute_argv'];hp=pathlib.Path(exe[exe.index('--handoff')+1]);source=read(hp);raw=pathlib.Path(source_index[i]['local_source_record']);relay=prepared['commands']['astra_relay'];output=prepared['commands']['execute'][prepared['commands']['execute'].index('--output')+1]
  checks={'source_raw_sha_matches_index':sha(raw)==source_index[i]['raw_source_sha256'],'source_handoff_canonical_matches_episode':canon(source)==e['source_handoff_sha256'],'exact_query_id':e['source_binding']['query_id']==source['binding']['query_id'],'exact_source_user':e['source_binding']['user_id']==source['binding']['user_id'],'selected_episode_byte_hash':sha(ep)==a['five_packages']['reproduction']['historical_selected_episode']['sha256'],'measured_trace_byte_hash':sha(ep.parent/'measured_state.npz')==e['trace_sha256'],'frozen_contract_canonical_hash':canon(read(ep.parent/'frozen_contract.json'))==e['contract_sha256'],'new_relay_points_prepared_interface':relay[relay.index('--interface')+1]==str(pr),'new_output_fresh':output!=str(ep.parent)and str(r/'fresh_runs')in output,'new_public_root_fresh':str(r/'fresh_runs')in relay[relay.index('--public-root')+1]}
  require(all(checks.values()),'Source/trajectory/interface acceptance checks failed:'+str(i)+':'+','.join(k for k,v in checks.items()if not v));verified.append({'id':i,'checks':checks})
  require(persona[i].get('persona')=='N/A'and persona[i].get('old_actual_Persona')=='UNVERIFIED','Persona overlay/status differs:'+str(i))
  reasons=persona[i].get('specific_reasons');codes=persona[i].get('reason_codes')
  require(isinstance(reasons,dict)and bool(reasons)and isinstance(codes,list)and set(codes)==set(reasons)and all(isinstance(v,str)and v.strip()for v in reasons.values()),'Specific persona reasons/codes missing or malformed:'+str(i))
  require(controls[i]['selected_attempt']['sha256']==sha(ep),'Control selected-episode binding differs:'+str(i))
  target=r/'assembled_interfaces'/f'clip_{i}.private.json';require(not target.exists(),'Refuse to overwrite prepared interface:'+str(target));prepared['historical_evaluation_persona']='UNVERIFIED';prepared['persona_status']='N/A';prepared['persona_reason_codes']=codes;prepared['persona_gap_reasons']=[reasons[code]for code in codes];prepared['persona_gap']='; '.join(prepared['persona_gap_reasons']);prepared['user_information_package']=dict(ref(args.persona),row_id=i);prepared['control_coverage_package']=dict(ref(args.controls),row_id=i);prepared['new_data_acceptance']='NEEDS_EVIDENCE';prepared['commands']['astra_relay'][prepared['commands']['astra_relay'].index('--interface')+1]=str(target);prepared_outputs.append((target,prepared))
  rows.append({'id':i,'source_scene_execution_five_package_map':ref(orig),'assembled_interface':{'path':str(target)},'source_motion_branches':dict(path=str(r/'source_branch_mapping_50.private.json'),sha256=sha(source_branches),row_id=i),'user_information':dict(ref(args.persona),row_id=i,persona='N/A',behavior_evaluable=False,reason_codes=codes),'controls':dict(ref(args.controls),row_id=i,reference=controls[i]['reference_role'],idle=controls[i]['idle_role'],wrong_target=controls[i]['wrong_target_role']),'historical_interface_baseline_status':a['suggested_historical_status'],'confirmed_historical_interface_problems':a['confirmed_historical_interface_problems'],'prepared_interface_repair':'Fresh local relay targets exact selected execute-derived configuration and separate new output','source_originals_or_old_evaluation_changed':False,'data_status':'NEEDS_EVIDENCE','persona_NA_permits_task_only_scope_but_does_not_grant_ready':True,'task_FAIL_is_not_data_failure':True,'source_retarget_absence_is_not_automatic_scene_failure':True,'captured_query_or_hardware_equivalence_added_as_gate':False,'minimal_remaining_acceptance':['Applicable actual correct-reference/idle/wrong-target evidence under frozen semantics','Review source/derived/Astra declarations and dependencies for reproducibility; no new50modelruns required']})
 # Complete every input acceptance check before producing assembled artifacts.
 for name in ['prepared_interface_registry.private.json','five_package_acceptance_assembly_01.private.json','source_branch_mapping_50.private.json','runtime_environment.private.json']:
  require(not(r/name).exists(),'Refuse to overwrite assembly output:'+str(r/name))
 for target,prepared in prepared_outputs:
  target.parent.mkdir(exist_ok=True);write(target,prepared)
 for name in ['source_branch_mapping_50.private.json','runtime_environment.private.json']:shutil.copy2(prev/name,r/name)
 for row in rows:row['assembled_interface']=ref(row['assembled_interface']['path'])
 write(r/'prepared_interface_registry.private.json',{'schema':'b07_v2dfix_prepared_interface_registry.v2','count':50,'source_specification':spec,'all_checks_pass':True,'checks':sum(len(x['checks'])for x in verified),'rows':verified,'new_model_calls':0,'new_physics_steps':0,'data_ready_count':0})
 write(r/'five_package_acceptance_assembly_01.private.json',{'schema':'b07_v2dfix_five_package_acceptance_assembly.v2','created_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'specification':spec,'count':50,'rows':rows,'data_status_counts':{'NEEDS_EVIDENCE':50},'historical_interface_baseline_counts':summary['historical_gate_counts'],'prepared_interface_wrong_output_binding_count':0,'persona_counts':{'N/A':50},'data_ready_count':0,'dependencies':ref(r/'dependency_manifest.private.json'),'runtime_environment_fingerprint':ref(r/'runtime_environment.private.json'),'selected_one_scene_sdk_usd_resolver':ref(resolver),'source_arrays_and_old_records_modified':False,'new_model_calls':0,'new_physics_steps':0})
 for name in ['package_b07_v2dfix_evidence.py','package_b07_v2dfix_relocate.py','package_b07_v2dfix_assemble.py']:shutil.copy2(ROOT/'scripts'/name,r/name)
 print(json.dumps({'assembled_interfaces':50,'source_binding_checks':500,'data_READY':0}))
if __name__=='__main__':main()
