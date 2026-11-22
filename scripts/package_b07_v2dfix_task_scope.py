#!/usr/bin/env python3
"""Metadata-only50-ID scope overlay; never edits prompts, contracts or scores."""
import collections,datetime,hashlib,json,pathlib
ROOT=pathlib.Path(__file__).resolve().parents[1];P=ROOT/'handoff/b07_20261108/reports/v2d_fix_20261111_01';O=P/'evidence/scope_overlay_01'
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def ref(p):return {'path':str(p),'sha256':sha(p)}
def read(p):return json.loads(pathlib.Path(p).read_text())
m=read(ROOT/'handoff/b07_20261108/reports/delivery_matrix_20261109_16/per_id.private.json');index={x['number']:x for x in read(ROOT/'motion_player/index.json')['samples']};spec=P/'source_specification.private.json'
if sha(spec)!='b9dd8d577af86faccf1a320ca1e0a7e69773bfbcf5fdd8a3f4aca4cd46283d32':raise ValueError('Specification changed')
rows=[]
for x in m:
 i=x['id'];ep=pathlib.Path(x['durable_episode']);e=read(ep);cp=ep.parent/'frozen_contract.json';c=read(cp);source=index[i];grabbing=x['family'].startswith('grab ');laptop=x['family']=='use laptop'
 if i in [605,606]:title='Authored basketball subtask: release and shoot through the specified hoop'
 elif i==607:title='Authored basketball subtask: three measured rebound cycles'
 elif grabbing:title='Authored '+x['family'].replace('grab ','')+' subtask: base grasp, lift and relocate'
 elif laptop:title='Authored laptop subtask: lid opening and open-lid base relocation'
 else:title='Authored '+x['family'].replace('use ','')+' subtask: articulation cycle and closed-base relocation'
 limits=['Source action label is coarse metadata, separately retained; this authored subtask is not an upstream instruction or success certificate.','No source-human motion reproduction or source-persona behavioral success is claimed.','Physical validity and applicable correct/idle/wrong-goal controls remain independent acceptance gates; scope metadata alone grants noREADY.']
 if i<=500:
  limits+=['SourceCAD is used in a declared shared robot fixture; captured query layout or human morphology equivalence is not claimed.','Lift5cm,unsupported20cmCOMcarry,final20cmrelocation and timing/contact/geometry tolerances are frozen authored requirements;not released source-use targets.']
  if 'capsulemachine'in x['family']:limits+=['Lever articulation does not establish coffee brewing, capsule insertion or fluid dispensing.']
  elif 'ketchup'in x['family']:limits+=['Cap articulation does not establish squeezing,pouring or condiment/material flow.']
  elif 'laptop'in x['family']:limits+=['Lid articulation/relocation does not establish typing, software use or keyboard function.']
  else:limits+=['Lid articulation does not establish content insertion/removal or any unmodeled box function.']
 else:limits+=['Hoop placement,ball model,contact/cycle/height criteria are authored simulation task parameters;not recovered source-camera trajectories or upstream success labels.','Physical ball contact/dynamics and complete cycle qualification are required;one rebound or a mechanical motion is not the three-cycle task.']
 normalized=json.dumps(c,sort_keys=True,separators=(',',':')).encode();canonical=hashlib.sha256(normalized).hexdigest()
 if canonical!=e['contract_sha256']:raise ValueError('Frozen contract hash mismatch')
 row={'id':i,'display_task_name':title,'task_scope':'BENCHMARK_AUTHORED_MANIPULATION_SUBTASK'if i<=500 else 'BENCHMARK_AUTHORED_SPORTS_SUBTASK','evaluation_instruction_verbatim':c['instruction'],'instruction_is_authored_not_source_GT':True,'source_action':{'dataset':source['dataset'],'query_id':source['sample_id'],'anonymous_user_id':source['user_id'],'coarse_label':source['action'],'source_label_modified':False},'limitations':limits,'frozen_contract':dict(ref(cp),canonical_sha256=canonical),'historical_selected_episode':ref(ep),'no_prompt_checker_threshold_or_raw_source_change':True,'scope_disclosure_gate':'SATISFIED_FOR_EXPLICIT_AUTHORED_SUBTASK_SCOPE','data_ready_from_scope_overlay':False,'other_data_acceptance_gates':'Refer to current root acceptance matrix and independent control coverage;not inferred here'}
 (O/f'clip_{i}.private.json').open('x').write(json.dumps(row,indent=2)+'\n');rows.append(row)
if sorted(x['id']for x in rows)!=list(range(454,501))+[605,606,607]:raise ValueError('Scope coverage must be exactly50 IDs')
o={'schema':'b07_v2dfix_authored_task_scope_overlay.v1','created_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'specification':ref(spec),'scope_ids':[x['id']for x in rows],'count':len(rows),'rows':rows,'scope_counts':dict(collections.Counter(x['task_scope']for x in rows)),'independent_assessment':{'scope_disclosure_meets_new_specification':True,'basis':'Unified requirements demand source/version/asset/actual-trace binding, explicit task semantics, frozen checker/control evidence and declared approximation scope. They do not require unavailable upstream functional imperative labels. A clearly named authored subtask can be reviewed as task-only data while preserving the source coarse label and excluding unmodeled functions.','scope_only_not_final_data_qualification':True,'remaining_requirements':['Applicable actual correct reference/idle/wrong-goal qualification under the complete unchanged contract','Scene/interface/physical/dependency/reproduction evidence per current acceptance matrix','Persona N/A with reasons remains separate from source context facts'],'not_required_as_extra_gate':['Unpublished upstream exact coffee/condiment/typing success labels','Captured-query layout equivalence when authored fixture is explicitly declared','Hardware equivalence for a scoped simulation task']},'prior_semantic_review_reconciliation':'Previous review correctly found no source-GT basis for20cmcarry or real-worldfunction. This overlay resolves misleading source-use claims by explicit authored naming;it does not deletecarry,changeoldcriteria,retroclaimsourceGT,orrepair controls.','data_READY_count':0,'new_model_calls':0,'new_physics_steps':0,'producer':ref(__file__)}
(O/'task_scope_overlay_50.private.json').open('x').write(json.dumps(o,indent=2)+'\n');print(json.dumps({'count':len(rows),'scope_counts':o['scope_counts'],'READY':0}))
