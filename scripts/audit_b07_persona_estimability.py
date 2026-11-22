"""Strict support strata and NTU reference-height/observation availability.

No assigned query motion is opened. Skeleton-chain lengths are identified as
proxies; they are never silently substituted for anthropometric body height.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_repair50_ntu_source_persona_cs01 import selected_raw_skeleton


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    ids=list(range(454,501))+[605,606,607]
    policies={n:read(a.root/f'outputs/v2d_tasks/b07_source_handoff_20261106_02/clip_{n}/policy_input.json') for n in ids}
    forbidden={x['binding']['query_id'] for x in policies.values()}
    strict_arctic={x['support_id'] for x in read(a.root/'handoff/b07_20261108/reports/remaining_native_batch_20261109_02/persona_adapter_prerequisites.private.json')['files']}
    audit=read(a.root/'handoff/b07_20261108/reports/sports_review_20261109_01/ntu_independent_behavior_03.private.json')
    all_ntu_records={r['support_id']:r for sample in audit['samples'] for r in sample['records']}
    ntu_records={sid:r for sid,r in all_ntu_records.items() if sid not in forbidden}
    excluded_bindings=[]
    ntu_manifest=a.root/'manifests/ntu120.json'
    manifest_rows={r['sample_id']:r for r in read(ntu_manifest)['samples']}
    for sid in sorted(all_ntu_records.keys() & forbidden):
        number=next(n for n,h in policies.items() if h['binding']['query_id']==sid)
        row=all_ntu_records[sid]
        from audit_b07_astra_evidence import canonical
        if canonical(manifest_rows[sid])!=row['source_record_sha256']:
            raise ValueError('Excluded assigned-query manifest binding differs')
        excluded_bindings.append(dict(id=number,sample_id=sid,
            source_record_sha256=row['source_record_sha256'],
            previously_verified_raw_sha256=row['raw_skeleton_sha256'],
            raw_path=row['raw_path'],raw_motion_opened_by_this_audit=False,
            manifest_path=str(ntu_manifest),manifest_sha256=sha(ntu_manifest),
            handoff_path=str(a.root/f'outputs/v2d_tasks/b07_source_handoff_20261106_02/clip_{number}/policy_input.json'),
            excluded_from_support_for_ids=[n for n,h in policies.items() if any(s['support_id']==sid for s in h['support'])]))
    landmarks=dict(left_hip=12,right_hip=16,left_shoulder=4,right_shoulder=8,left_wrist=6,right_wrist=10)
    # First23 Kinect skeleton labels follow released NTU25 ordering.
    bones=[(3,2),(2,20),(20,1),(1,0),(0,12),(12,13),(13,14),(14,15),(0,16),(16,17),(17,18),(18,19)]
    measured={};subject_bones={}
    for sid,r in sorted(ntu_records.items()):
        path=Path(r['raw_path'])
        if sha(path)!=r['raw_skeleton_sha256']:
            raise ValueError('NTU admitted support source hash differs')
        points,tracking=selected_raw_skeleton(path,r['selected_sequence_local_tracking_id'])
        if len(points)!=r['frames'] or not np.isfinite(points).all():
            raise ValueError('NTU raw frame inventory differs')
        user=next(h['binding']['user_id'] for h in policies.values() if any(s['support_id']==sid for s in h['support']))
        valid=(tracking[:,list(landmarks.values())]==2).all(axis=1)
        runs=[];begin=None
        for i,ok in enumerate(np.r_[valid,False]):
            if ok and begin is None:begin=i
            if not ok and begin is not None:runs.append([begin,i]);begin=None
        bone_results=[]
        for first,second in bones:
            good=(tracking[:,first]==2)&(tracking[:,second]==2)
            lengths=np.linalg.norm(points[:,first]-points[:,second],axis=1)[good]
            if len(lengths):
                subject_bones.setdefault(user,{}).setdefault((first,second),[]).extend(lengths.tolist())
            bone_results.append(dict(joints=[first,second],fully_tracked_frames=int(good.sum()),
                median_m=float(np.median(lengths)) if len(lengths) else None,
                p05_m=float(np.percentile(lengths,5)) if len(lengths) else None,
                p95_m=float(np.percentile(lengths,95)) if len(lengths) else None))
        measured[sid]=dict(user_id=user,raw_skeleton_sha256=r['raw_skeleton_sha256'],frames=len(points),
            fully_tracked_six_landmark_frames=int(valid.sum()),valid_runs=runs,
            maximum_contiguous_30hz_frames=max((end-start for start,end in runs),default=0),
            missing_observations_interpolated=False,landmark_mapping=landmarks,
            note='Actual wrist joints6/10; old hand-path descriptors use hand joints7/11 and are a distinct feature.',
            reference_bone_measurements=bone_results)
    subject_reference=[]
    for user,values in sorted(subject_bones.items()):
        medians={key:float(np.median(x)) for key,x in values.items()}
        common=[(3,2),(2,20),(20,1),(1,0)]
        legs=[[(0,12),(12,13),(13,14),(14,15)],[(0,16),(16,17),(17,18),(18,19)]]
        available=all(key in medians for key in bones)
        proxy=sum(medians[k] for k in common)+np.mean([sum(medians[k] for k in leg) for leg in legs]) if available else None
        subject_reference.append(dict(user_id=user,reference_source='Only strict independent support skeletons;all assigned queries excluded',
            skeletal_head_to_foot_chain_proxy_m=float(proxy) if proxy is not None else None,
            human_body_height_measured=False,full_body_height_or_validated_correction_available=False,
            limitation='Head joint is not skull top and Foot joints are not sole landmarks; articulated bone-chain length is not neutral anthropometric stature. Must not relabel as body_height.',
            bone_medians=[dict(joints=list(k),length_m=v) for k,v in medians.items()]))
    rows=[]
    for n,h in policies.items():
        strict=[s for s in h['support'] if s['support_id'] not in forbidden]
        heldout=h['semantic_action'];same_sem=[s for s in strict if s['semantic_action']==heldout]
        if n<605:
            if {s['support_id'] for s in strict}-strict_arctic:
                raise ValueError('Independent ARCTIC support missing from admitted source decode')
            intent,obj=heldout.split(' ',1)
            same_obj=[s for s in strict if s['semantic_action'].split(' ',1)[1]==obj]
            same_intent=[s for s in strict if s['semantic_action'].split(' ',1)[0]==intent]
            strata=Counter(s['semantic_action'] for s in strict)
            repeated={key:count for key,count in strata.items() if count>=2}
            detail=dict(query_object=obj,query_intent=intent,
                same_object_independent_support_ids=[s['support_id'] for s in same_obj],
                same_intent_different_object_independent_support_ids=[s['support_id'] for s in same_intent],
                strata_counts=dict(strata),strata_with_at_least_two_source_sequences=repeated,
                descriptors_estimable=['Anatomical wrist excursion per admitted released sequence',
                    'Within observed semantic/object strata descriptive ranges where >=2 sequences exist'],
                not_estimable=['Target-action support range:target semantic is held out by original protocol',
                    'Identity-specific cross-action preference without confound validation',
                    'True hand dominance,first contact,comfort,tool preference from gender/template',
                    'Capture-independent repeatability:distinct sequence files do not prove independent sessions'])
        else:
            detail=dict(strict_support_tracking=[dict(support_id=s['support_id'],**measured[s['support_id']]) for s in strict],
                not_estimable=['Full neutral body height from skull-top/sole or independent anthropometry',
                    'Matched G1/human body_height without validated skeletal-proxy conversion',
                    'Missing fully-tracked wrist/torso samples:cannot bridge tracking gaps',
                    'Identity-specific cross-action behavior without confound validation'])
        rows.append(dict(id=n,source_dataset=h['binding']['source_dataset'],user_id=h['binding']['user_id'],
            query_id=h['binding']['query_id'],query_semantic=heldout,
            declared_support_count=len(h['support']),strict_independent_support_count=len(strict),
            excluded_other_assigned_query_support_ids=[s['support_id'] for s in h['support'] if s['support_id'] in forbidden],
            same_semantic_independent_support_count=len(same_sem),
            same_semantic_absence_reason='Explicit original heldout_actions;do not relax protocol to fit query',
            released_profile=h['profile'],Persona='UNVERIFIED',**detail))
    result=dict(schema='b07_per_id_persona_estimability.v1',scope_ids=ids,rows=rows,
        strict_independent_arctic_records=len(strict_arctic),strict_independent_ntu_records=len(ntu_records),
        prior_ntu_per_query_admissible_unique_records=33,
        prior_all_dataset_hash_verified_unique_records=85,
        strict_all_dataset_unique_records=len(strict_arctic)+len(ntu_records),
        strict_ntu_mapping={sid:dict(raw_path=r['raw_path'],raw_skeleton_sha256=r['raw_skeleton_sha256'],
            source_record_sha256=r['source_record_sha256'],
            selected_sequence_local_tracking_id=r['selected_sequence_local_tracking_id']) for sid,r in sorted(ntu_records.items())},
        excluded_assigned_query_bindings=excluded_bindings,
        prior_ntu_hash_audit_invalidated=False,
        distinction='Old16/16 verified per-query support permits the other assigned action as support;new global query exclusion removes605/607 query records from calibration,not missing raw files.',
        ntu_reference_height_audit=subject_reference,
        assigned_query_motion_files_loaded=False,new_model_calls=0,new_physics_steps=0,
        source_arrays_or_frozen_criteria_modified=False,auditor_sha256=sha(__file__))
    with a.output.open('x') as stream:json.dump(result,stream,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps(dict(scope_ids=len(rows),strict_arctic=len(strict_arctic),strict_ntu=len(ntu_records),
        same_semantic_support_counts=sorted({r['same_semantic_independent_support_count'] for r in rows}),
        arctic_same_object_counts=sorted({len(r['same_object_independent_support_ids']) for r in rows if r['id']<605}),
        ntu_strict_counts={r['id']:r['strict_independent_support_count'] for r in rows if r['id']>=605},
        ntu_reference_height_audit=subject_reference)))


if __name__=='__main__':main()
