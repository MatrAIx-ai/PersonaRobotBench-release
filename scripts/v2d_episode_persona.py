"""Private source-persona scoring bridge for measured policy episodes.

The public conditioning handoff is kept separate from its benchmark-authored
task instruction adapter. Empty source criteria abstain; they never pass by
virtue of task success, participant identity or an action label.
"""
import hashlib
import json
from pathlib import Path
from persona_bridge.astra import atomic_json
from persona_bridge.v2d import V2DHandoff
from persona_bridge.v2d_criteria import FrozenV2DCriteria,score_v2d_episode
try:
    from .v2d_profile_handoff import json_hash
except ImportError:
    from v2d_profile_handoff import json_hash


def freeze_persona(handoff_path,source_handoff,output):
    path=Path(handoff_path).parent/'criteria.private.json'
    raw=path.read_bytes();payload=json.loads(raw)
    if (payload.get('schema_version')!='persona_bridge.v2d_criteria.v1'
        or not isinstance(payload.get('constraints'),list)):
        raise ValueError('Unsupported private source-persona criteria')
    if payload.get('binding')!=source_handoff.payload['binding'] or payload.get('handoff_sha256')!=source_handoff.sha256:
        raise ValueError('Private criteria belong to another source handoff')
    output=Path(output)
    atomic_json(output/'frozen_source_handoff.private.json',source_handoff.payload)
    atomic_json(output/'frozen_source_persona_criteria.private.json',payload)
    record={'source_handoff_sha256':source_handoff.sha256,'criteria_sha256':json_hash(payload),
        'source_criteria_file_sha256':hashlib.sha256(raw).hexdigest(),
        'source_criteria_path':str(path),'constraint_count':len(payload['constraints']),
        'criterion_scope':payload.get('criterion_scope'),'semantic_validation':payload.get('semantic_validation'),
        'missing_basis':payload.get('reason') if not payload['constraints'] else None,
        'policy_input_contains_private_criteria':False}
    atomic_json(output/'persona_binding.private.json',record)
    return record


def score_persona(c,task_result,*,checker):
    root=c['out'];record=c['persona_binding']
    source=V2DHandoff((root/'frozen_source_handoff.private.json').read_text(encoding='utf-8'))
    criteria=FrozenV2DCriteria((root/'frozen_source_persona_criteria.private.json').read_text(encoding='utf-8'))
    if source.sha256!=record['source_handoff_sha256'] or criteria.sha256!=record['criteria_sha256']:
        raise ValueError('Frozen source-persona inputs changed during episode')
    evidence={'checker':checker,'sha256':json_hash(task_result)}
    atomic_json(root/'task_checker.private.json',task_result)
    # A geometry/contact feature adapter has not yet been validated against
    # independent released support. Never fabricate a trace from action labels.
    result=score_v2d_episode(criteria,source,None,task_success=task_result['task_success'],task_checker_evidence=evidence)
    result['missing_requirements']=(['independent released-support feature calibration','validated measured behavior feature adapter','behavioral consistency and violating-persona controls']
        if not criteria.payload['constraints'] else ['validated measured behavior feature adapter','behavioral consistency and violating-persona controls'])
    atomic_json(root/'source_persona_score.private.json',result)
    return {**task_result,'persona_status':'UNVERIFIED','persona_success':None,
        'persona_proxy_status':result['persona_status'],'source_persona_score_sha256':json_hash(result),
        'source_persona_criteria_sha256':criteria.sha256,'source_persona_handoff_sha256':source.sha256,
        'persona_scoring_bridge':'persona_bridge.v2d_criteria:score_v2d_episode',
        'persona_missing':result['missing_requirements'],
        'persona_gap':criteria.payload.get('reason') or 'Measured source/prediction feature correspondence is not validated.'}
