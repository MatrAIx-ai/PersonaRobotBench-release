"""Check completeness and comparability of an executed 17 x 3 matrix.

No policy or checker is rerun and no recorded outcome is changed. Evidence
integrity, paired preference compliance and complete task recovery are separate.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ORDER = [603,604,615,616,617,618,601,602,611,612,613,614,177,197,116,196,119]
CONDITIONS = [('A','none'),('B','none'),('B','short_motion_once')]


def read(path):
    return json.loads(path.read_text())


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def initial_state(observation):
    # Compare measured state. Jar observations do not expose the readiness flag;
    # bind that separately to the audited checker report rather than inventing
    # a field in the model's observation.
    return dict(robot=observation['robot'], objects=observation['objects'],
                time_s=observation['time_s'])


def numeric_equal(left, right):
    """Only numerical roundoff is tolerated; this is not a success threshold."""
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(numeric_equal(v, right[k]) for k,v in left.items())
    if isinstance(left, list):
        return isinstance(right, list) and len(left) == len(right) and all(numeric_equal(a,b) for a,b in zip(left,right))
    if isinstance(left, (int,float)) and not isinstance(left, bool):
        return isinstance(right, (int,float)) and bool(np.isclose(left, right, rtol=1e-6, atol=1e-6, equal_nan=False))
    return left == right


def audit_matrix(matrix_path, artifact_root):
    matrix = read(matrix_path)
    conditions = matrix['conditions']
    if [(c['persona'],c['stress']) for c in conditions] != CONDITIONS:
        raise ValueError('Expected A/none, B/none, B/short_motion_once in order')
    result = dict(schema_version=1, scope='Single episode per condition; explicit preference comparison, not multi-seed success rate.',
                  source_snapshot_sha256=matrix['source_snapshot_sha256'], expected_episodes=51,
                  numerical_comparison=dict(rtol=1e-6, atol=1e-6), clips=[])
    complete = 0
    for clip in ORDER:
        row = dict(clip=clip, episodes=[], integrity='PENDING', paired_persona='PENDING', complete_task_recovery='PENDING')
        bindings = []
        for condition in conditions:
            batch_path = artifact_root / condition['batch_path']
            episode = batch_path / f'clip_{clip}'
            required = ['manifest.json','autonomous_evidence_audit.json','physics/checker_results.json','physics/autonomy_persona_results.json']
            if not all((episode/p).exists() for p in required):
                row['episodes'].append(dict(persona=condition['persona'], stress=condition['stress'], status='PENDING'))
                continue
            manifest = read(episode/'manifest.json')
            audit = read(episode/'autonomous_evidence_audit.json')
            checks = read(episode/'physics/checker_results.json')
            autonomy = read(episode/'physics/autonomy_persona_results.json')
            requests = sorted(episode.glob('spool/*/requests/000.json'))
            if len(requests) != 1:
                raise ValueError(f'{clip}: expected exactly one initial request')
            request = read(requests[0])
            ready = checks.get('initial_state_ready')
            observed_ready = request['observation'].get('initial_state_ready')
            readiness_valid = ready is True and ('initial_state_ready' not in request['observation'] or observed_ready is True)
            outcomes = dict(original_checker=checks['original_uploaded_checker']['outcome'],
                            object_state=checks['release_object_state_checker']['outcome'],
                            physical_quality=autonomy['physical_quality']['outcome'],
                            persona=autonomy['persona']['outcome'], recovery=autonomy['recovery']['outcome'])
            valid = (audit['status']=='PASS' and manifest.get('video_ready') is True and readiness_valid
                     and request['observation']['persona']['id']==condition['persona']
                     and read(batch_path/'batch.json')['source_snapshot_sha256']==matrix['source_snapshot_sha256'])
            complete += int(valid)
            row['episodes'].append(dict(persona=condition['persona'], stress=condition['stress'],
                                       status='VERIFIED' if valid else 'NEEDS_ATTENTION', outcomes=outcomes,
                                       initial_readiness_binding=dict(source='audited physics/checker_results.json', value=ready,
                                                                      observation_flag_present='initial_state_ready' in request['observation'],
                                                                      observation_flag=observed_ready, valid=readiness_valid),
                                       persona_measurements=autonomy['persona'], interruptions=audit.get('interruptions', [])))
            bindings.append(dict(scene= audit['scene_sha256'], scene_config=audit['scene_json_sha256'],
                                 source=manifest['source']['source_files'], task=request['task'],
                                 initial_state=initial_state(request['observation'])))
        if len(bindings)==3:
            identical = {k:len({canonical_sha(b[k]) for b in bindings})==1 for k in ('scene','scene_config','source','task')}
            initial_exact = len({canonical_sha(b['initial_state']) for b in bindings})==1
            initial_numerical = all(numeric_equal(bindings[0]['initial_state'],b['initial_state']) for b in bindings[1:])
            row['comparison_checks'] = dict(**identical, initial_state_exact=initial_exact, initial_state_within_roundoff=initial_numerical)
            row['integrity'] = 'PASS' if all(identical.values()) and initial_numerical and all(e['status']=='VERIFIED' for e in row['episodes']) else 'FAIL'
            normal = row['episodes'][:2]
            row['paired_persona'] = 'PASS' if all(e['outcomes'][key]=='PASS' for e in normal for key in ('original_checker','object_state','physical_quality','persona')) else 'FAIL'
            recovery = row['episodes'][2]['outcomes']
            row['complete_task_recovery'] = 'PASS' if all(recovery[key]=='PASS' for key in ('original_checker','object_state','physical_quality','recovery')) else 'FAIL'
        result['clips'].append(row)
    result['verified_episodes'] = complete
    attention = any(c['integrity']=='FAIL' or any(e['status']=='NEEDS_ATTENTION' for e in c['episodes']) for c in result['clips'])
    result['status'] = 'NEEDS_ATTENTION' if attention else ('PENDING' if complete<51 else 'PASS')
    result['note'] = 'PASS refers to evidence/comparability, not all tasks passing. User visual review is still required.'
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrix',type=Path,required=True)
    parser.add_argument('--artifact-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=audit_matrix(args.matrix,args.artifact_root)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='clips'},ensure_ascii=False))


if __name__=='__main__':
    main()
