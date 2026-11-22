"""Validate a subagent judgment and expose a separate VLM semantic criterion.

This does not turn a model judgment into human ASL ground truth or replace the
physical checker. Missing/uncertain judgments never become successful trials.
"""
import argparse
import hashlib
import json
from pathlib import Path


def validate_judgment(judgment, protocol):
    required={'case_id','criterion_id','verdict','vlm_semantic_success','confidence','interpretation',
              'feature_checks','failure_reasons','uncertainty_reasons','suggested_repairs',
              'inspected_frame_indices','human_semantic_success','source_persona_success'}
    if set(judgment)!=required:raise ValueError('Unexpected or missing judgment fields')
    criterion=protocol['criterion']
    if judgment['case_id']!=protocol['case_id'] or judgment['criterion_id']!=criterion['criterion_id']:
        raise ValueError('Case or criterion identity mismatch')
    verdict=judgment['verdict']; expected={'PASS':True,'FAIL':False,'UNCERTAIN':None}
    if verdict not in expected or judgment['vlm_semantic_success'] is not expected[verdict]:
        raise ValueError('Verdict/nullable success mismatch')
    if judgment['confidence'] not in ('low','medium','high'):raise ValueError('Invalid confidence')
    if judgment['human_semantic_success']!='N/A' or judgment['source_persona_success']!='N/A':
        raise ValueError('VLM-only judge cannot assert human validation or source persona')
    frames=protocol.get('frames')
    if not isinstance(frames,list) or not frames:raise ValueError('Missing protocol frames')
    indices=[r.get('index',r.get('frame_index')) for r in frames]
    if any(type(i) is not int or i<0 for i in indices) or len(set(indices))!=len(indices):
        raise ValueError('Protocol frame indices must be unique nonnegative integers')
    available=set(indices)
    inspected=judgment['inspected_frame_indices']
    if (not isinstance(inspected,list) or any(type(i) is not int for i in inspected)
            or set(inspected)!=available or len(inspected)!=len(available)):
        raise ValueError('Require declared inspection of every supplied frame exactly once')
    for key in ('failure_reasons','uncertainty_reasons','suggested_repairs'):
        if not isinstance(judgment[key],list) or not all(isinstance(x,str) for x in judgment[key]):
            raise ValueError('Expected string list: '+key)
    if not isinstance(judgment['interpretation'],str) or not judgment['interpretation'].strip():
        raise ValueError('Missing interpretation')
    checks=judgment['feature_checks']
    if not isinstance(checks,list) or not checks:raise ValueError('Missing visual evidence')
    for check in checks:
        if set(check)!={'feature','status','frame_indices','evidence'}:raise ValueError('Invalid feature check')
        if check['status'] not in ('SUPPORTED','CONTRADICTED','NOT_OBSERVABLE'):raise ValueError('Invalid feature status')
        if not all(isinstance(check[k],str) and check[k].strip() for k in ('feature','evidence')):raise ValueError('Empty evidence')
        indices=check['frame_indices']
        if (not isinstance(indices,list) or not indices or any(type(i) is not int or i not in available for i in indices)
                or len(set(indices))!=len(indices)):
            raise ValueError('Invalid or missing visual evidence frame index')
    if verdict=='FAIL' and (not judgment['failure_reasons'] or not any(c['status']=='CONTRADICTED' for c in checks)):
        raise ValueError('FAIL requires a visible contradiction and reason')
    if verdict=='PASS' and (judgment['failure_reasons'] or any(c['status']=='CONTRADICTED' for c in checks)):
        raise ValueError('PASS contradicts the reported evidence')
    if verdict=='PASS' and not any(c['status']=='SUPPORTED' for c in checks):
        raise ValueError('PASS requires visible supporting evidence')
    if verdict=='UNCERTAIN' and not judgment['uncertainty_reasons']:raise ValueError('UNCERTAIN requires a reason')
    return {'criterion_id':criterion['criterion_id'],'case_id':protocol['case_id'],
            'vlm_verdict':verdict,'vlm_semantic_success':expected[verdict],
            'confidence':judgment['confidence'],'confidence_is_calibrated':False,
            'human_semantic_success':None,'source_persona_success':None,
            'personalized_task_success':None,
            'judge_model':protocol['requested_model'],'judge_effort':protocol['requested_reasoning_effort'],
            'judge_role':'fresh_subagent','result_provenance':'Parent-recorded subagent response; this validator checks structure and source bindings, not semantic truth or tool traces.',
            'status':'VLM_ACCEPTED' if verdict=='PASS' else 'VLM_REJECTED' if verdict=='FAIL' else 'VLM_UNCERTAIN',
            'scope':'Uncalibrated VLM semantic proxy; physical and persona criteria remain separate.',
            'inspection_note':'Frame inspection list is the subagent declaration, not independently audited tool telemetry.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',type=Path,required=True);p.add_argument('--judgment',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();protocol=json.loads(a.protocol.read_text());judgment=json.loads(a.judgment.read_text())
    result=validate_judgment(judgment,protocol)
    result['input_sha256']={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in (a.protocol,a.judgment)}
    with a.out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({k:result[k] for k in ('status','vlm_semantic_success','human_semantic_success','source_persona_success')}))


if __name__=='__main__':main()
