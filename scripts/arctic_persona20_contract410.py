"""Freeze prospective410 history evidence without changing the selected20.

Only this byte-identical query recording establishes eligibility for official
s07 independent histories. Original public identity remains s7; no general
alias, demographics, query motion or model outcome is imported as a target.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import arctic_persona_pilot as common

ROOT=Path(__file__).resolve().parents[1]
FEATURE_CHECKPOINT=ROOT/'reports/v2d_persona20_20261114/arctic/checkpoint01_inventory.json'
FEATURE_CHECKPOINT_SHA='afeac1a55a1fcf339f867e43d4448cb14fdccd6d60f2ccc472374ffd455cc954'


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()


def historical_features(checkpoint=FEATURE_CHECKPOINT, expected=FEATURE_CHECKPOINT_SHA):
    """Anchor cached calibration to the already published, pre410 checkpoint."""
    common.require(common.sha(checkpoint)==expected,'Historical feature checkpoint changed')
    return {str(ROOT/row['path']):dict(row,path=str(ROOT/row['path']))
            for row in json.loads(checkpoint.read_text())['files']}


def read_historical_feature(path, inventory):
    common.require(str(path) in inventory,'Feature missing from historical checkpoint')
    common.verify(inventory[str(path)])
    feature=json.loads(path.read_text())
    measured=feature['measurements']
    common.require(measured['path'] in inventory and
        measured==inventory[measured['path']], 'Feature measurements differ from historical checkpoint')
    common.verify(measured)
    return feature


def prepare(original_contracts,identity_path,out):
    proof=json.loads(identity_path.read_text())
    common.require(proof['clip_id']==410 and proof['retained_catalog_id']=='s7/box_grab_01' and
        proof['official_recording_id']=='s07/box_grab_01' and proof['original_payloads_byte_identical'] is True,
        'Exact independently proven410 recording identity required')
    for row in proof['pairs']:
        common.verify(row['author_artifact']);common.verify(row['official_artifact'])
        common.require(row['author_artifact']['sha256']==row['official_artifact']['sha256'],'Recording identity differs')
    for ref in proof['inputs']:common.verify(ref)
    records=json.loads((ROOT/'manifests/arctic.json').read_text())['samples'];byid={r['sample_id']:r for r in records}
    query=byid['s7/box_grab_01'];others=[r for r in records if r['user_id']=='s07' and r['action'].split(' ',1)[1]!='box']
    grabs=[r for r in others if r['action'].startswith('grab ')];selected=grabs if len(grabs)>=3 else others
    common.require(len(selected)>=3,'Insufficient original independent support')
    selected=sorted(selected,key=lambda r:r['sample_id']);features=[];inputs={}
    historical=historical_features();inputs[str(FEATURE_CHECKPOINT)]=common.artifact(FEATURE_CHECKPOINT)
    for row in selected:
        path=original_contracts/'independent_features'/(row['sample_id'].replace('/','__')+'.json')
        feature=read_historical_feature(path,historical)
        common.require(feature['sample_id']==row['sample_id'] and feature['user_id']=='s07' and feature['source_record_sha256']==canonical(row),'Cached independent source feature binding differs')
        common.verify(feature['measurements']);inputs[str(path)]=common.artifact(path);inputs[feature['measurements']['path']]=feature['measurements']
        for original in row['provenance']['source_files']:
            p=common.STAGING/original['local_path'];common.require(common.sha(p)==original['sha256'],'Original independent support source changed')
            inputs[str(p)]=common.artifact(p)
        features.append(feature)
    for p in [identity_path,original_contracts/'selection.json',original_contracts/'input_closure.json',ROOT/'manifests/arctic.json',Path(__file__)]:inputs[str(p)]=common.artifact(p)
    query_geo=common.source_geometry(query,inputs)
    scope='MATCHED_GRAB' if len(grabs)>=3 else 'MIXED_INTENT_OTHER_OBJECT_MANIPULATION'
    template=ROOT/'reports/v2d_criteria_prompt_completion_20261114/manipulation/run03/clip410/public_input.json'
    public=json.loads(template.read_text());inputs[str(template)]=common.artifact(template)
    common.require(public['binding']['query_id']=='s7/box_grab_01' and public['binding']['user_id']=='s7' and not public['profile']['attributes'],'Original s7 public profile must remain unchanged and empty of inferred traits')
    eligibility={'kind':'EXACT_QUERY_RECORDING_IDENTITY_ONLY','retained_query_id':'s7/box_grab_01',
        'official_duplicate_recording':'s07/box_grab_01','independent_support_subject':'s07','proof':common.artifact(identity_path),
        'general_alias_asserted':False,'demographic_attributes_transferred':False,'query_motion_used_for_bounds':False}
    public['condition']['independent_history_eligibility']=eligibility
    descriptions=[]
    for i,feature in enumerate(features):
        text=(f"Independent official history {feature['sample_id']} ({feature['semantic_action']}), {feature['frames']} frames: median right proximity share "
              f"{feature['median_right_proximity_share']:.6f}. This is left-wrist distance to articulated-object surface centroid divided by the sum of both wrist distances; descriptive geometry, not a preference or contact-load measurement.")
        descriptions.append(text);public['user_evidence']['memories'].append({'evidence_id':f'geometry410-{i}',
            'user_id':'arctic:s7','event':text,'source_kind':'verified_user_record','source_ref':'sha256:'+feature['measurements']['sha256'],
            'task_scope':'dataset:arctic','event_time':None})
    public['personalized_instruction']+='\nThe released query s7/box_grab_01 is byte-identical to the independently acquired official s07/box_grab_01 hand/object recording. This exact recording match supports use of the official s07 other-object histories below; the original query identity remains s7. It does not establish a general ID alias or infer a demographic preference. These histories mix manipulation intents and do not establish a stable grab-specific trait.\n'+'\n'.join(descriptions)
    out.mkdir(parents=True,exist_ok=False);clip=out/'clip410';clip.mkdir()
    criterion={'schema':'arctic.persona20.history_geometry/1','versioned_extension':'exact_primary410_recording_eligibility/1',
        'clip_id':410,'query_id':'s7/box_grab_01','user_id':'s7','support_scope':scope,'support_eligibility':eligibility,
        'feature':'median(d_left/(d_left+d_right))','frozen_bounds_inclusive':[min(x['median_right_proximity_share']for x in features),max(x['median_right_proximity_share']for x in features)],
        'supports':features,'query_object_geometry':query_geo,'fit_crosscheck_max_wrist_difference_m':max(x['fit_crosscheck_max_wrist_difference_m']for x in features),
        'original_criteria_changed':False,'scope':'DEVELOPMENT_HISTORY_GEOMETRY_CONSISTENCY',
        'limitations':['Exact recording match supports only this source-specific history link; no general s7/s07 identity or demographic behavior rule is asserted.',
            'Mixed-intent other-object histories describe geometric context consistency, not an independently established stable preference.',
            'Object affordance, anatomy and duration can affect the feature; native wrist mapping and measured body geometry remain separately verified.',
            'Geometric proximity alone does not prove contact force, manipulation, physical quality or causal personalization.']}
    common.write(clip/'criterion.private.json',criterion);common.write(clip/'public_input.json',public)
    (clip/'prompt.txt').write_text(public['raw_instruction']+'\n\n'+public['personalized_instruction']+'\n')
    sys.path.insert(0,str(ROOT))
    from v2d_profile_handoff import load_public_handoff
    from persona_bridge.memory import validate_user_evidence
    from persona_bridge.profiles import normalize_profile
    load_public_handoff(clip/'public_input.json',410,ROOT);validate_user_evidence(public['user_evidence']);normalize_profile(public['profile'])
    row={'clip_id':410,'sample_id':'s7/box_grab_01','user_id':'s7','semantic_action':'grab box','support_scope':scope,
        'support_ids':[x['sample_id']for x in features],'criterion_status':'READY_DEVELOPMENTAL_PROSPECTIVE_NOT_SELECTED',
        'criterion':common.artifact(clip/'criterion.private.json'),'public_input':common.artifact(clip/'public_input.json'),
        'public_three_validations':'PASS','new_model_status':'NOT_RUN','source_selection_changed':False,'eligibility':eligibility}
    common.write(out/'selection.json',{'schema':'arctic.persona20.prospective_replacement/1','original_selection':common.artifact(original_contracts/'selection.json'),
        'candidate':410,'potential_replaced_source':433,'source_selection_changed':False,
        'required_gate':'Own primary410 P/F/F before any versioned20selection replacement. Retain433 blocked and all scored model failures.',
        'selection_uses_model_outcomes':False,'rows':[row]})
    for ref in inputs.values():common.verify(ref)
    common.write(out/'input_closure.json',{'inputs':list(inputs.values()),'verified':True})
    common.write(out/'summary.json',{'schema':'arctic.persona20.prospective_source_contract/1','rows':[row],'candidate_count':1,'selected20_count_changed':False,
        'new_model_calls':0,'new_simulations':0,'query_motion_used_for_criterion':False,'robot_feature_used_to_choose_criterion':False})
    print(json.dumps({'status':'PROSPECTIVE_SOURCE410_CONTRACT_FROZEN_NOT_SELECTED','supports':len(features),'bounds':criterion['frozen_bounds_inclusive']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['original-contracts','identity-proof','out']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();prepare(a.original_contracts.resolve(),a.identity_proof.resolve(),a.out.resolve())
