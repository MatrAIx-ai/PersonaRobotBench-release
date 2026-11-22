"""Own389 source binding to the full-nine-qualified BED placement mechanics."""
import copy
from pathlib import Path

import sign_bed386_qualification as anchor

ADAPTER = 'bed389_source_task_equivalence_v1'
BASE = 'configs/tasks/development/wlasl_bed_humanoid_v1_clip389.json'
BASE_SHA = 'a852b818b7b9c90940a2eca3b6005ebccc146b75df55a646c60802311ed00db8'
ACTUAL = 'reports/v2d_sign_development_20261113/bed386_actual01_independent_review.json'
ACTUAL_SHA = 'f21d3fa01be8f4036c81169bd287fae067db005532fe687b174ffb31a563fcfa'
RAW_SHA = '149a69f8b356c1570f403ea04d2748cda00ef38e99c6156976c878ca18cf3001'
SOURCE_FIELDS = {'source_condition','user_history','calibration','evaluation_scope','source_persona_applicability'}


def base(root):
    path=Path(root)/BASE;anchor.require(path,BASE_SHA);return anchor.read(path)


def task_equal(original,target):
    differences={k for k in original.keys()|target.keys() if original.get(k)!=target.get(k)}
    if differences-SOURCE_FIELDS:raise ValueError('BED task mechanics differ; fresh controls required')


def derive(root):
    target=copy.deepcopy(base(root))
    task_equal(anchor.read(Path(root)/anchor.BASE),target)
    target['native_adapter']=dict(id=ADAPTER,clip_id=389,anchor_clip_id=386,
        qualification=dict(path=anchor.QUALIFICATION,sha256=anchor.QUALIFICATION_SHA),
        anchor_actual=dict(path=ACTUAL,sha256=ACTUAL_SHA),placement_adapter_sha256=anchor.PLACEMENT_SHA,
        target_success_inherited=False,source_persona_success_inherited=False,
        scope='Own389 existing BED manual alternative using equivalent qualified placement mechanics. '
              'The two-handed source form remains valid. Original389 history/calibration exposure stays separate; no fullASL/persona or inherited outcome.')
    return target


def own_source(root,contract):
    root=Path(root);index=next(r for r in anchor.read(root/'motion_player/index.json')['samples']if r['number']==389)
    records=anchor.read(root/'manifests/wlasl.json')['samples'];source=next(r for r in records if r['sample_id']==index['sample_id'])
    condition=dict(dataset='wlasl',sample_id=source['sample_id'],user_id=str(source['user_id']),semantic_action=source['action'],variation_id=source['provenance']['source_record']['variation_id'])
    if (condition!=contract['source_condition']or index['dataset']!='wlasl'or index['action']!='bed'
            or str(index['user_id'])!=condition['user_id']or condition!=dict(dataset='wlasl',sample_id='05633',user_id='4',semantic_action='bed',variation_id=0)):
        raise ValueError('Released own389 source/variation binding differs')
    from components_runtime import resolve_runtime
    video=resolve_runtime(root).root/source['files']['video'];h=source['provenance']['video_sha256'];anchor.require(video,h)
    by_id={r['sample_id']:r for r in records}
    for support in contract['user_history']:
        r=by_id[support['sample_id']];official=r['provenance']['source_record']
        if (r['sample_id']==source['sample_id']or str(r['user_id'])!=condition['user_id']
                or r['action']!=support['semantic_action']or r['action']=='bed'
                or official['split']!=support['split']or support['split']!='train'
                or str(support['signer_id'])!=condition['user_id']or official['variation_id']!=support['variation_id']
                or r['provenance']['video_sha256']!=support['video_sha256']):
            raise ValueError('Own389 independent history binding differs')
    from persona_bridge.v2d_sign_run import source_persona_state,evaluation_state
    source_persona_state(contract,root);evaluation_state(contract)
    return dict(path=str(video.resolve()),sha256=h)


def verify_actual(root):
    path=Path(root)/ACTUAL;anchor.require(path,ACTUAL_SHA);review=anchor.read(path)
    raw=review['raw_audit'];anchor.require(raw['path'],RAW_SHA)
    audit=anchor.read(raw['path']);trial=Path(review['actual_trial']);run=anchor.read(trial/'run.json')
    if (review['valid_executions']!=1 or review['task_success']is not True or review['physical_quality']is not True
            or audit['status']!='RAW_RECHECK_PASS'or not all(audit['checks'].values())or audit['task_checker']['outcome']!='PASS'
            or audit['physical_quality']is not True or audit['clip_id']!=386
            or audit['source_condition']!=anchor.read(Path(root)/anchor.BASE)['source_condition']
            or run['valid_executions']!=1 or run['task_success']is not True or run['physical_quality']is not True):
        raise ValueError('Own386 measured task/physical gate required')
    anchor.require(trial/'run.json',audit['run_sha256'])
    for name,h in audit['metadata_sha256'].items():anchor.require(trial/'sign'/name,h)
    for p,h in audit['inference_evidence_sha256'].items():anchor.require(p,h)
    anchor.require(Path(raw['path']).parent/'derived_measurements.json',audit['derived_measurements_sha256'])
    return audit


def validate_qualification(contract,root):
    if contract!=derive(root):raise ValueError('Exact389 source/task/option differs')
    q=anchor.validate_qualification(anchor.derive(root),root)
    verify_actual(root);own_source(root,contract)
    return q


def pin_native(contract,root,job,manifest,runtime):
    validate_qualification(contract,root)
    pin=anchor.pin_native(anchor.derive(root),root,job,manifest,runtime)
    pin.update(adapter=ADAPTER,clip_id=389,contract=contract,original_contract=base(root),
        placement_contract=anchor.read(Path(root)/anchor.BASE),source_video=own_source(root,contract),
        source_metadata_fields=sorted(SOURCE_FIELDS),anchor_actual=contract['native_adapter']['anchor_actual'])
    return pin
