"""Private CPU ARCTIC support calibration, excluding every assigned query.

Creates new candidate contracts for future trials. Existing frozen contracts,
policy inputs and historical Persona outcomes are never overwritten.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '2'
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from persona_bridge.body_features import derived_trace
from persona_bridge.v2d import V2DHandoff
from persona_bridge.v2d_criteria import freeze_support_criteria, measure_trace


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def template_vertices(path):
    values = [list(map(float, line.split()[1:])) for line in Path(path).read_text().splitlines()
              if line.startswith('v ')]
    values = np.asarray(values, np.float64)
    if values.shape != (10475, 3) or not np.isfinite(values).all():
        raise ValueError('Invalid individualized SMPLX template')
    return values


def forward_body(raw, rest, parents):
    """First22 model joints via released SMPLX kinematic tree, not MANO roots."""
    rotations = Rotation.from_rotvec(np.concatenate([
        np.asarray(raw['global_orient'])[:, None],
        np.asarray(raw['body_pose']).reshape(-1, 21, 3)], axis=1).reshape(-1, 3))
    rotations = rotations.as_matrix().reshape(-1, 22, 3, 3)
    n = len(rotations)
    points = np.empty((n, 22, 3))
    world_rot = np.empty_like(rotations)
    points[:, 0] = rest[0] + np.asarray(raw['transl'])
    world_rot[:, 0] = rotations[:, 0]
    for j in range(1, 22):
        parent = int(parents[j])
        if not 0 <= parent < j:
            raise ValueError('Unexpected non-topological SMPLX body tree')
        points[:, j] = points[:, parent] + np.einsum(
            'nij,j->ni', world_rot[:, parent], rest[j]-rest[parent])
        world_rot[:, j] = world_rot[:, parent] @ rotations[:, j]
    return points


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--models', type=Path, required=True)
    a = p.parse_args()
    root, out = a.root.resolve(), a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    goal = dict(schema='b07_persona_subagent_goal.v1', status='RUNNING',
        objective='Independent support -> calibrated measured body-frame geometry -> executable persona_bridge candidate contracts and actual robot adapter; preserve unknown semantic/identity validity.',
        scope_ids=list(range(454, 501))+[605, 606, 607], started_utc=datetime.now(timezone.utc).isoformat(),
        historical_persona_scores_modified=False, new_model_calls=0, new_physics_steps=0)
    (out/'goal_status.json').write_text(json.dumps(goal, indent=2)+'\n')
    source_manifest = root/'manifests/arctic.json'
    rows = {row['sample_id']: row for row in read(source_manifest)['samples']}
    handoffs = {n: read(root/f'outputs/v2d_tasks/b07_source_handoff_20261106_02/clip_{n}/policy_input.json')
                for n in goal['scope_ids']}
    forbidden = {x['binding']['query_id'] for x in handoffs.values()}
    prereq = read(root/'handoff/b07_20261108/reports/remaining_native_batch_20261109_02/persona_adapter_prerequisites.private.json')
    support = sorted({x['support_id'] for x in prereq['files']})
    if len(support) != 52 or set(support) & forbidden:
        raise ValueError('Require52 strict independent ARCTIC supports excluding all assigned queries')
    expected_models = {x['name']: x for x in read(a.models/'cs01_model_verification.json')['files']}
    metadata = read(root/'data/raw/arctic_authorized/meta/misc.json')
    import torch
    import smplx
    torch.set_num_threads(2)
    cache, validation, traces = {}, [], {}
    mapping = dict(left_hip=1, right_hip=2, left_shoulder=16, right_shoulder=17,
                   left_wrist=20, right_wrist=21)
    for sid in support:
        row, user = rows[sid], sid.split('/')[0]
        released = {str((root/x.get('local_path', x.get('path'))).resolve()): x['sha256']
                    for x in row['provenance']['source_files']}
        paths = dict(parameters=root/'data/raw/arctic_authorized/raw_seqs'/(sid+'.smplx.npy'),
                     template=root/'data/raw/arctic_authorized/meta/subject_vtemplates'/(user+'.obj'),
                     metadata=root/'data/raw/arctic_authorized/meta/misc.json')
        for path in paths.values():
            if released.get(str(path.resolve())) != sha(path):
                raise ValueError('Released source/template/metadata hash mismatch: '+str(path))
        raw = np.load(paths['parameters'], allow_pickle=True).item()
        n = len(raw['transl'])
        for key, width in dict(transl=3, global_orient=3, body_pose=63, jaw_pose=3,
                               leye_pose=3, reye_pose=3, left_hand_pose=45, right_hand_pose=45).items():
            value = np.asarray(raw[key])
            if value.shape != (n, width) or not np.isfinite(value).all():
                raise ValueError('Incomplete released pose array: '+sid+'/'+key)
        if 'betas' in raw or 'expression' in raw:
            raise ValueError('Unexpected shape/expression data requires explicit official-loader review')
        if user not in cache:
            gender = metadata[user]['gender']
            model = a.models/'models/smplx'/('SMPLX_'+gender.upper()+'.npz')
            if sha(model) != expected_models[model.name]['sha256']:
                raise ValueError('Licensed model hash mismatch')
            template = template_vertices(paths['template'])
            height = float(np.ptp(template[:, 1]))
            if not .8 < height < 2.5:
                raise ValueError('Invalid personalized neutral-template y extent')
            with np.load(model, allow_pickle=False) as weights:
                rest = np.asarray(weights['J_regressor'], float) @ template
                parents = weights['kintree_table'][0].copy()
            if not rest[15, 1] > max(rest[7, 1], rest[8, 1]):
                raise ValueError('Personalized rest model is not anatomically y-up')
            official = smplx.SMPLX(str(model), gender=gender, ext='npz', batch_size=1,
                num_betas=10, num_expression_coeffs=10, flat_hand_mean=True, use_pca=False,
                num_pca_comps=45, v_template=torch.as_tensor(template, dtype=torch.float32),
                use_face_contour=False).cpu().eval()
            selected = np.unique(np.linspace(0, n-1, 7).astype(int))
            kwargs = {key: torch.as_tensor(np.asarray(value)[selected], dtype=torch.float32)
                      for key, value in raw.items()}
            kwargs.update(betas=torch.zeros((len(selected), 10)), expression=torch.zeros((len(selected), 10)))
            with torch.inference_mode():
                reference = official(**kwargs, return_verts=False).joints[:, :22].cpu().numpy()
            actual = forward_body(raw, rest, parents)[selected]
            error = float(abs(reference-actual).max())
            if error > 1e-5:
                raise ValueError('Independent FK does not agree with full official SMPLX LBS: '+str(error))
            validation.append(dict(user_id=user, source_support=sid, indices=selected.tolist(),
                maximum_coordinate_error_m=error, official_smplx_lbs_agreement=True,
                model_sha256=sha(model), template_sha256=sha(paths['template']),
                template_release_hash_verified=True, personalized_neutral_template_height_m=height,
                reference_height_scope='Fitted neutral body-template y extent, not measured anthropometric ground truth'))
            cache[user] = rest, parents, height
            del official
        rest, parents, height = cache[user]
        joints = forward_body(raw, rest, parents)
        points = {name: joints[:, j] for name, j in mapping.items()}
        trace = derived_trace(points, np.arange(n)/30, reference_height_m=height,
            height_evidence=dict(method='personalized_neutral_template_y_extent',
                                 source_sha256=sha(paths['template']), release_hash_verified=True),
            binding=dict(source_dataset='arctic', user_id=user, sample_id=sid,
                         source_record_sha256=next(x['source_record_sha256']
                            for h in handoffs.values() for x in h['support'] if x['support_id']==sid)),
            kind='released_motion', source_sha256=sha(paths['parameters']),
            extractor='calibrate_b07_persona_body_support.py:'+sha(__file__))
        trace['measurement_provenance']['parameters'] = dict(
            official_loader='ARCTIC common/body_models.py build_subject_smplx and processing.py forward_gt_world',
            transl_units='metres unchanged', pelvis='SMPLX regressed joint0, not transl',
            betas='zero; personalized shape is in released v_template', expression='zero',
            flat_hand_mean=True, use_pca=False, landmarks='SMPLX first22 anatomical joints')
        traces[sid] = trace
        save(out/(sid.replace('/', '__')+'.trace.private.json'), trace)
    save(out/'source_decode_validation.private.json', dict(schema='b07_independent_support_body_decode.v1',
        manifest_sha256=sha(source_manifest), strict_independent_supports=52,
        personalized_templates_release_hash_verified=len(validation),
        independent_full_smplx_lbs_validation=validation,
        query_trajectories_loaded=False, source_arrays_or_timestamps_modified=False))
    contracts = []
    for number, payload in handoffs.items():
        if number >= 605:
            continue
        allowed = {x['support_id'] for x in payload['support']}
        admitted = [traces[sid] for sid in sorted(allowed & traces.keys())]
        handoff = V2DHandoff(json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False))
        frozen = []
        for feature in ('left_wrist_vertical_range', 'right_wrist_vertical_range'):
            contract = freeze_support_criteria(handoff, feature=feature, support_traces=admitted)
            frozen.append(contract.payload['constraints'][0])
        result = contract.payload
        result['constraints'] = frozen
        result['candidate_created_utc'] = datetime.now(timezone.utc).isoformat()
        result['eligible_for_historical_persona_regrading'] = False
        result['requires_before_future_trial'] = ['Freeze candidate SHA before model inference',
            'Validate measured robot landmark and reference-height adapter',
            'Validate behavioral consistency and violating controls',
            'Retain identity/action/object/observation confounds; do not claim a true preference']
        save(out/f'clip_{number}.criteria_candidate.private.json', result)
        contracts.append(dict(id=number, user_id=payload['binding']['user_id'],
            independent_support_count=len(admitted), constraints=len(frozen),
            criteria_status='FROZEN_SOURCE_GEOMETRY_PROXY_CANDIDATE', Persona='UNVERIFIED',
            support_measurements={feature:[measure_trace(t, feature) for t in admitted]
                for feature in ('left_wrist_vertical_range', 'right_wrist_vertical_range')}))
    save(out/'criteria_candidates.private.json', contracts)
    goal.update(status='ARCTIC_SOURCE_ADAPTER_AND_FUTURE_CRITERIA_CANDIDATES_COMPLETE',
        independent_supports_decoded=len(traces), arctic_candidate_contracts=len(contracts),
        candidate_constraints_per_id=2, released_template_hashes_verified=len(validation),
        Persona='UNVERIFIED',
        remaining=['Actual measured robot adapter validation', 'NTU valid-tracking/height calibration',
                   'Behavioral consistency and violation controls', 'Prospective before-trial freeze/integration',
                   'Identity specificity and semantic/confound validation'],
        finished_utc=datetime.now(timezone.utc).isoformat())
    (out/'goal_status.json').write_text(json.dumps(goal, indent=2)+'\n')
    print(json.dumps(goal))


if __name__ == '__main__':
    main()
