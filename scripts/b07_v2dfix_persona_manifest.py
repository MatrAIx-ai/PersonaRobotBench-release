"""CPU-only V2D-fix persona eligibility overlay;never mutate original evidence.

No simulation,inference,trajectory decoding or feature fitting. Real released
facts remain private. N/A is an abstention,not task-data readiness or PersonaPASS.
"""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path

IDS=list(range(454,501))+[605,606,607]
SPEC_SHA='b9dd8d577af86faccf1a320ca1e0a7e69773bfbcf5fdd8a3f4aca4cd46283d32'
BASE='handoff/b07_20261108'
SOURCES={
 'standard':BASE+'/reports/v2d_fix_20261111_01/source_specification.private.json',
 'estimability':BASE+'/reports/persona_parallel_20261109_01/persona_estimability.private.json',
 'original_gaps':BASE+'/reports/remaining_native_batch_20261109_02/persona_gap_audit_strict.private.json',
 'qualification':BASE+'/reports/persona_parallel_20261109_01/public_persona_qualification_summary.json',
 'decode':BASE+'/reports/persona_parallel_20261109_01/source_decode_validation.private.json',
 'adapter':BASE+'/reports/persona_parallel_20261109_01/adapter_qualification.private.json',
 'arctic_assets':BASE+'/reports/remaining_native_batch_20261109_02/persona_adapter_prerequisites.private.json',
 'previous_review':BASE+'/reports/parallel_delivery_20261109_01/persona_final_requirements_review_02.private.json',
 'arctic_profile_metadata':'data/raw/arctic_authorized/meta/misc.json',
 'arctic_manifest':'manifests/arctic.json','ntu_manifest':'manifests/ntu120.json',
 'body_adapter_code':'persona_bridge/body_features.py',
 'extractor_code':'scripts/calibrate_b07_persona_body_support.py',
 'robot_adapter_code':'scripts/measure_b07_persona_robot_body.py',
 'criteria_code':'persona_bridge/v2d_criteria.py',
 'bridge_code':'scripts/v2d_episode_persona.py'}
EXPECTED_SOURCE_SHA256={'standard': 'b9dd8d577af86faccf1a320ca1e0a7e69773bfbcf5fdd8a3f4aca4cd46283d32', 'estimability': '597b02763167b24b5505abd882361e963ccd99da6e6ab834264b0f8e744b490b', 'original_gaps': '240537c5de15e582d5a6cb03b371cb942d80682f48838c2b59ddb4353b637744', 'qualification': 'cd7fda8f46f1461c22fa8df6031e5bd77e4203f9d24b2a4a3502246b1edebca5', 'decode': 'dddb8add0b8984f8ec5319be5faa69868c1fe3b87b0e9062d52d1844a70b0721', 'adapter': '0ef3210e5c343dc092c5a0ebb385d9403d9cc9ce46d01a7fa7aa18fb01627a4b', 'arctic_assets': '782556bdb3841079a00e8e717e5f1ad19b4b9ec888d129468e70d5f12930b9d0', 'previous_review': '229c0128122efdb938ceeb5e0018e3388a60d1c2bad7741b01d79018491b1424', 'arctic_profile_metadata': '01e4cd67c9059704a2e1f6113dec5d577458ab7b3ba8ff2f0755390120291bc1', 'arctic_manifest': '2f4f047111759dd7c38a721748ae2263368365415c6262bd5960464d7972a5af', 'ntu_manifest': '46ed265a0208adf1af6a1c27ff550f2842e9731fd2c298966f727ae01a956775', 'body_adapter_code': '32315d26e3a3aa3402efdc39b1cf520ab437e6014c6b6d4c19aea524e4f91309', 'extractor_code': '31bf4e137bc8998ebf951aef17051d49326d8c1809152634afe9b6b67d51147b', 'robot_adapter_code': '16882d469de779afba120f7a27e38e5aa682100ef972d79c8814980b47096d64', 'criteria_code': '07ca0f99ecbdfd6611f861f0bb28740086edc25d8277816587ad56d9eb56ec3c', 'bridge_code': 'c483b9dd9050362ba319e7a7bf9d77db84b883732dd52ff0f2f5c197990791ae'}

COMMON_REASONS={
 'NO_VALIDATED_BEHAVIORAL_CRITERION':'Original constraints are empty;no independently qualified nonempty user-behavior criterion is available.',
 'TARGET_SEMANTIC_HELD_OUT':'Original independent-history protocol holds out the target semantic;there are zero admitted same-semantic supports. This does not forbid a future independently validated cross-action criterion.',
 'CROSS_EMBODIMENT_BEHAVIOR_UNQUALIFIED':'Geometric coordinate conversion is not proof that human descriptors preserve a user-specific behavioral preference on G1.',
 'ACTUAL_PERSONA_CONTROLS_UNAVAILABLE':'No qualified matched physical persona-consistency and violating-persona pair is available. Synthetic measurement edits are software tests only.',
 'NO_QUALIFIED_PROSPECTIVE_FREEZE':'No qualified behavioral criterion/prompt/interface version was frozen before a qualifying persona trial.'}
ARCTIC_REASONS={
 'ACTION_OBJECT_CONFOUNDS':'Same-object support is at most one admitted sequence;descriptive wrist ranges do not isolate identity from action/object/session effects.',
 'CAPTURE_TIME_UNVERIFIED':'Derived body-feature traces use nominal V2D30Hz row order,not independently verified capture timestamps.',
 'STATURE_IS_TEMPLATE_PROXY':'Neutral fitted-template y extent is a geometric normalization reference,not measured anthropometric stature.'}
NTU_REASONS={
 'NEUTRAL_STATURE_UNAVAILABLE':'Head-to-foot skeletal bone-chain proxy is not skull-top/sole neutral stature;no independently validated correction is available.',
 'TRACKING_SEGMENT_ELIGIBILITY_REQUIRED':'Use fully tracked hip/shoulder/wrist segments;do not interpolate across missing observations or substitute legacy hand7/11 for wrist6/10.',
 'NTU_BEHAVIOR_ADAPTER_UNQUALIFIED':'No qualified nonempty NTU criterion or validated full per-episode human-to-G1 behavioral mapping exists.'}

def read(path):return json.loads(Path(path).read_text())
def digest(data):return hashlib.sha256(data).hexdigest()
def sha(path):return digest(Path(path).read_bytes())
def canonical(value):return digest(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode())
def require(value,message):
 if not value:raise ValueError(message)
def reference(root,path):
 p=Path(path);p=p if p.is_absolute() else root/p
 return dict(path=str(p.relative_to(root)) if p.is_relative_to(root) else str(p),sha256=sha(p))

def build(root):
 root=Path(root).resolve();pins={k:reference(root,p) for k,p in SOURCES.items()};D={k:read(root/p) for k,p in SOURCES.items() if p.endswith('.json')}
 require(all(pins[k]['sha256']==v for k,v in EXPECTED_SOURCE_SHA256.items()),'Frozen specification/proof/code inputs changed;new reviewed version required')
 require(pins['standard']['sha256']==SPEC_SHA,'Authoritative specification fingerprint differs')
 require(D['standard']['scope_ids']==IDS,'Specification50-ID scope differs')
 E={r['id']:r for r in D['estimability']['rows']};G={r['id']:r for r in D['original_gaps']['rows']};Q={r['id']:r for r in D['qualification']['rows']}
 require(set(E)==set(G)==set(Q)==set(IDS),'Original per-ID evidence scope differs')
 require(D['adapter']['benchmark_persona_validated'] is False and D['qualification']['strict_unique_independent_sources']==83,'Qualification/admission scope differs')
 manifests={k:{r['sample_id']:r for r in D[k]['samples']} for k in ['arctic_manifest','ntu_manifest']}
 policies={i:read(root/f'outputs/v2d_tasks/b07_source_handoff_20261106_02/clip_{i}/policy_input.json') for i in IDS};forbidden={h['binding']['query_id'] for h in policies.values()}
 assetfiles=defaultdict(list)
 for f in D['arctic_assets']['files']:assetfiles[f['support_id']].append(f)
 ntu=D['estimability']['strict_ntu_mapping'];source_inventory={};rows=[];metadata=[];originals=[]
 for i in IDS:
  h=policies[i];e,g,q=E[i],G[i],Q[i];binding=h['binding'];dataset=binding['source_dataset'];manifest=manifests['arctic_manifest' if dataset=='arctic' else 'ntu_manifest'];query=manifest[binding['query_id']]
  require(canonical(query)==binding['source_record_sha256'],'Released query metadata changed:'+str(i))
  require(str(query['user_id'])==binding['user_id']==e['user_id'],'Exact user identity differs:'+str(i))
  support=[s for s in h['support'] if s['support_id'] not in forbidden];supportids=[s['support_id'] for s in support]
  require(len(supportids)==len(set(supportids))==e['strict_independent_support_count']==q['strict_independent_support_count'],'Strict per-ID support count differs:'+str(i))
  require(set(supportids)==set(g['independent_descriptor_support_ids']) and not(set(supportids)&forbidden),'Assigned query leakage:'+str(i))
  require(h['profile']==e['released_profile'] and h['profile']['task_preferences']=={},'Profile facts/preferences differ:'+str(i))
  require(h['profile']['persona_id']==dataset+':'+binding['user_id'],'Inner profile identity differs:'+str(i))
  require(len(h['user_evidence']['profile'])==len(h['profile']['attributes']),'Released profile provenance incomplete:'+str(i))
  validation_path=root/f'outputs/v2d_tasks/b07_source_handoff_20261106_02/clip_{i}/source_validation.private.json';validation=read(validation_path);profile_source_evidence=validation['audit']['explicit_leaf_evidence']
  if dataset=='arctic':
   require(all(a['id']=='/demographics/gender' for a in h['profile']['attributes']),'Unexpected released ARCTIC field')
   for attribute in h['profile']['attributes']:
    evidence=profile_source_evidence[attribute['id']];source_file=root/evidence['source_file']
    require(sha(source_file)==evidence['source_sha256'],'Released profile source fingerprint differs')
    value=read(source_file)
    for key in evidence['locator']['json_pointer'].strip('/').split('/'):value=value[key.replace('~1','/').replace('~0','~')]
    require(value==attribute['value']==evidence['source_value']==query['explicit_persona']['demographics']['gender'],'Released profile value differs')
    require(evidence['source_subject_id']==binding['source_subject_id'] and evidence['mapping']=='participant_id','Profile subject mapping differs')
    require(any(x['key']==attribute['id'] and x['value']==value and x['source_ref']=='sha256:'+evidence['source_sha256'] for x in h['user_evidence']['profile']),'Profile evidence source/value differs')
  else:require(h['profile']['attributes']==[] and profile_source_evidence=={},'Unexpected inferred NTU demographics')
  for s in support:
   sid=s['support_id'];record=manifest[sid];require(str(record['user_id'])==binding['user_id'],'Support belongs to another user:'+sid)
   files=assetfiles[sid] if dataset=='arctic' else [dict(path=ntu[sid]['raw_path'],sha256=ntu[sid]['raw_skeleton_sha256'],modality_suffix='.skeleton')]
   require(bool(files) and sid not in forbidden,'Support source unavailable/leaked:'+sid)
   if dataset=='ntu120':require(canonical(record)==ntu[sid]['source_record_sha256'],'NTU support manifest hash differs:'+sid)
   source_inventory[sid]=dict(support_id=sid,source_dataset=dataset,user_id=binding['user_id'],source_record_sha256=canonical(record),files=[dict(path=str(Path(f['path']).relative_to(root)),sha256=f['sha256'],modality=f['modality_suffix']) for f in files])
  base=Path(f'outputs/v2d_tasks/b07_source_handoff_20261106_02/clip_{i}');cp=root/base/'criteria.private.json';hp=root/base/'policy_input.json';c=read(cp)
  require(sha(cp)==g['criteria_file_sha256'] and sha(hp)==g['policy_handoff_file_sha256'],'Original frozen files changed:'+str(i))
  require(c['constraints']==[] and c['status']=='NOT_EVALUATED' and c['binding']==binding and c['handoff_sha256']==canonical(h),'Original criterion is not empty/bound:'+str(i))
  require(e['same_semantic_independent_support_count']==q['same_semantic_independent_support_count']==0 and q['validated_persona_criteria_count']==0,'Behavior qualification unexpectedly differs')
  reasons={**COMMON_REASONS,**(ARCTIC_REASONS if dataset=='arctic' else NTU_REASONS)}
  originals.extend([reference(root,cp),reference(root,hp)])
  rows.append(dict(id=i,source_dataset=dataset,binding=binding,released_profile=h['profile'],released_profile_evidence=h['user_evidence']['profile'],released_profile_source_evidence=profile_source_evidence,source_validation=reference(root,validation_path),profile_fact_scope='Released context facts only;no inferred demographic attribute or preference.',strict_support_ids=supportids,strict_support_count=len(supportids),excluded_other_assigned_query_ids=e['excluded_other_assigned_query_support_ids'],same_semantic_support_count=0,same_object_support_count=q.get('same_object_independent_support_count'),old_actual_Persona='UNVERIFIED',original_criteria=reference(root,cp),original_handoff=reference(root,hp),original_criteria_constraint_count=0,persona='N/A',behavior_evaluable=False,reason_codes=list(reasons),specific_reasons=reasons,previous_specific_gaps=q['remaining_gaps'],qualified_persona_criteria=[],applicable_persona_physical_positive=dict(status='N/A',reason='No qualified behavioral criterion to define an admissible physical positive;no trial fabricated.'),applicable_persona_physical_negative=dict(status='N/A',reason='No qualified behavioral criterion to define an admissible physical violation;measurement-layer edits do not count.'),dataset_geometric_adapter_method_qualified=dataset=='arctic',geometric_qualification_scope='Method-level sourceLBS/frame/scale checks and one retained464robot conversion only;not per-query trajectory or behavioral qualification',behavioral_adapter_qualified=False,data_readiness='NOT_DETERMINED_BY_PERSONA_LANE'))
  metadata.append(dict(id=i,source_dataset=dataset,history_scope='Distinct exact same-user support files with globalqueryexclusion;not a proven chronological or independent-session history',legacy_feature_scope='Native MANO translation/rotation/articulation shares are source-only diagnostics,not anatomical body-local/body-height features' if dataset=='arctic' else 'Legacy hand7/11 path descriptors differ from actual anatomical wrist6/10;no silent substitution',source_query_metadata_sha256=binding['source_record_sha256'],source_clock=dict(status='NEEDS_EVIDENCE',derived_feature_sampling='Separate30Hz derived grid;original arrays/timestamps/playback untouched',input_clock='Nominal V2D30Hz row order;not released capture timestamps' if dataset=='arctic' else 'Nominal30Hz skeleton frame order;independent absolute capture timestamps not established here',gap_policy='No bridging of missing or nonuniform intervals'),coordinate_mapping=dict(status='GEOMETRIC_ADAPTER_METHOD_ONLY' if dataset=='arctic' else 'NEEDS_EVIDENCE',anatomical_frame='Hip midpoint origin;x left-to-right shoulder;y hip-to-shoulder orthogonalized;z=x cross y',units='Reference-height normalized geometry proxy',source_convention='Official SMPLX forward_gt_world with released personalized template;metres;regressed pelvis,not transl' if dataset=='arctic' else 'Released Kinect skeleton metre coordinates and tracking states;actual wrists6/10,hips12/16,shoulders4/8',source_to_scene_registration='Not established by this persona eligibility audit'),morphology_mapping=dict(status='GEOMETRIC_ADAPTER_METHOD_ONLY' if dataset=='arctic' else 'NEEDS_EVIDENCE',human_height_reference='Fitted neutral personalized template y extent;not anthropometric ground truth' if dataset=='arctic' else 'No validated neutral stature;skeletal head-foot chain cannot be relabeled body_height',robot_height_reference='Declared initial robot surface extent;not human anthropometry',human_to_robot_behavioral_transfer='UNQUALIFIED',query_specific_retargeted_trajectory_binding='Not validated in this lane;source/data lane must provide its own versioned mapping and trajectory binding'),bridge=dict(original_freeze='Identity/canonicalhash binds empty criteria separately from policy input',original_score='score_persona supplies no measured behavior trace and returns historicalUNVERIFIED',new_acceptance_overlay='N/A only;does not mutate criteria/prompt/episode',new_Astra_required=False),data_lane_required_fields=['Original source frame/time convention and provenance','Source/derived/robot trajectory hashes and distinct immutable clocks','Explicit morphology and source-to-scene coordinate transform version','Per-query retargeting/initialization correspondence if claimed','Task/physical positive,stationary and wrong-target controls remain independent readiness gates']))
 require(len(source_inventory)==83 and sum(v['source_dataset']=='arctic' for v in source_inventory.values())==52 and sum(v['source_dataset']=='ntu120' for v in source_inventory.values())==31,'Strict global source inventory differs')
 for v in source_inventory.values():
  for f in v['files']:require(sha(root/f['path'])==f['sha256'],'Admitted support asset fingerprint differs:'+f['path'])
 originals_before={r['path']:r['sha256'] for r in originals}
 private=dict(schema='b07_v2dfix_user_information_package.v1',specification_sha256=SPEC_SHA,scope_ids=IDS,source_admission='All50assigned queries excluded globally;exact verbatim same-user identity;no chronological/session independence claim from filename order.',strict_support_records=83,strict_arctic_sequences=52,strict_ntu_sequences=31,strict_support_physical_files=sum(len(v['files']) for v in source_inventory.values()),source_inventory=list(source_inventory.values()),rows=rows)
 publicrows=[dict(id=r['id'],source_dataset=r['source_dataset'],persona='N/A',behavior_evaluable=False,old_actual_Persona='UNVERIFIED',released_profile_field_names=[a['id'] for a in r['released_profile']['attributes']],strict_support_count=r['strict_support_count'],same_semantic_support_count=0,validated_criteria_count=0,reason_codes=r['reason_codes'],specific_reasons=r['specific_reasons'],applicable_persona_physical_positive='N/A',applicable_persona_physical_negative='N/A',data_readiness='NOT_DETERMINED_BY_PERSONA_LANE') for r in rows]
 public=dict(schema='b07_v2dfix_persona_public_summary.v1',specification_sha256=SPEC_SHA,scope_count=50,persona_counts={'N/A':50},behavior_evaluable_count=0,strict_independent_record_count=83,strict_arctic_sequence_count=52,strict_ntu_sequence_count=31,NTU_support_counts={'605':15,'606':16,'607':15},original_actual_Persona_preserved='UNVERIFIED',validated_criteria_count=0,scope='Eligibility overlay only;does not grant READY_PERSONALIZED or READY_TASK_ONLY. Other source/scene/checker/control/evidence gates must pass independently.',rows=publicrows)
 result={'user_information_50.private.json':private,'interface_metadata_50.private.json':dict(schema='b07_v2dfix_persona_interface_metadata.v1',rows=metadata),'public_summary.json':public,'input_manifest.private.json':dict(schema='b07_v2dfix_persona_inputs.v1',sources=pins,original_frozen_files=originals,producer=reference(root,Path(__file__).resolve()))}
 require(all(sha(root/p)==h for p,h in originals_before.items()),'Original source changed during build')
 return result

def verify(root,output):
 expected=build(root);out=Path(output)
 for name,value in expected.items():require(read(out/name)==value,'Stored artifact differs from independently rebuilt strict projection:'+name)
 return dict(schema='b07_v2dfix_persona_verification.v1',status='VERIFIED_PERSONA_NA_OVERLAY_NOT_DATA_READY',scope_count=50,persona_NA_count=50,behavior_evaluable_count=0,strict_independent_records=83,physical_persona_controls='N/A;no qualified criterion,not fabricated',old_actual_results_modified=False,specification_sha256=SPEC_SHA,artifact_sha256={name:sha(out/name) for name in expected},new_model_calls=0,new_physics_steps=0,SDK_started=False)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--verify-only',action='store_true');a=p.parse_args()
 if not a.verify_only:
  data=build(a.root);a.output.mkdir(parents=True,exist_ok=True)
  for name,value in data.items():(a.output/name).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
 receipt=verify(a.root,a.output)
 if not a.verify_only:(a.output/'verification_receipt.private.json').write_text(json.dumps(receipt,indent=2)+'\n')
 print(json.dumps(receipt))
if __name__=='__main__':main()
