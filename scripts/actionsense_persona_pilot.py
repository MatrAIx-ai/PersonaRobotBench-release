"""Small, versioned ActionSense history-consistency experiment on saved actions.

The source-only prepare step precedes scoring. Original criteria/results/actions
are never changed. This exploratory motor-tempo proxy is not a validated stable
preference, a semantic-task checker, or evidence of causal personalization.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from build_manipulation_persona_contracts import Evidence, require
from v2d_profile_handoff import load_public_handoff
from persona_bridge.memory import validate_user_evidence
from persona_bridge.profiles import normalize_profile

STAGING = Path('/home/haichao/code/persona_pilot_staging')
SNAPSHOT = ROOT / 'reports/v2d_paused_summary_20261114/sample_status_700.csv'
CATALOG = ROOT / 'reports/v2d_offline_persona_20261114/criteria_evidence_final.json'
CATALOG_SHA = 'aabc07924c968d18b71e418a228ee1a391c29659c9c72a2ed942f102eaf0ba78'
CLIP = 147
ALPHAS = (.05, .10, .20)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    with Path(path).open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False); f.write('\n')


def low_motion_fraction(times, positions, alpha=.1):
    """Fraction of a fixed measurement window below alpha * its own p95 speed.

    A 30Hz derived measurement and three-point average suppress source-rate
    differences. Original timestamps/positions are retained unchanged on disk.
    No trajectory duration, geometry, expected score or task result is fitted.
    """
    t, xyz = np.asarray(times, float), np.asarray(positions, float)
    require(t.ndim == 1 and xyz.shape == (len(t), 3) and len(t) >= 4,
            'Expected timestamped XYZ measurements')
    require(np.isfinite(t).all() and np.isfinite(xyz).all() and np.all(np.diff(t) > 0),
            'Invalid measured trajectory')
    require(t[-1] - t[0] >= 1., 'Measurement window shorter than one second')
    require(0 < alpha < 1, 'Invalid relative speed detector')
    grid = t[0] + np.arange(int(np.floor((t[-1]-t[0])*30))+1)/30.
    points = np.stack([np.interp(grid, t, xyz[:, k]) for k in range(3)], axis=1)
    smooth = (points[:-2] + points[1:-1] + points[2:]) / 3
    speeds = np.linalg.norm(np.diff(smooth, axis=0), axis=1)*30
    p95 = float(np.quantile(speeds, .95))
    require(p95 > 1e-4, 'Stationary/degenerate motion cannot define tempo')
    return dict(value=float(np.mean(speeds < alpha*p95)), alpha=alpha,
                p95_speed_m_s=p95, intervals=len(speeds),
                window_start_s=float(t[0]), window_end_s=float(t[-1]))


def bounds(features, alpha):
    values = [f['measurements'][str(alpha)]['value'] for f in features]
    require(len(values) >= 3, 'Need at least three independent support clips')
    return dict(minimum=min(values), maximum=max(values), support_count=len(values))


def judge(value, interval):
    return interval['minimum'] <= value <= interval['maximum']


def prepare(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    e = Evidence()
    e.capture(__file__)
    manifest = e.read(ROOT / 'manifests/actionsense.json')['samples']
    ledger = e.read(ROOT / 'motion_player/index.json')['samples']
    ids = {r['sample_id']: r['number'] for r in ledger if r['dataset'] == 'actionsense'}
    query = next(r for r in manifest if ids[r['sample_id']] == CLIP)
    # Selection is semantic, source-only, and excludes the query action label.
    supports = [r for r in manifest if r['user_id'] == query['user_id']
                and r['action'].startswith('Clean ')
                and r['action'] != query['action']]
    require({ids[r['sample_id']] for r in supports} == {146, 148, 149, 160},
            'Declared independent cleaning support changed')
    protocol = dict(schema='actionsense.cleaning_tempo_protocol/1', clip_id=CLIP,
        user_id=query['user_id'], scope='DEVELOPMENT_HISTORY_CONSISTENCY',
        feature='low_motion_fraction', primary_alpha=.1, diagnostic_alphas=list(ALPHAS),
        detector='speed < alpha * per-window speed 95th percentile',
        source_window='entire released middle-eight-second crop; right hand minus pelvis',
        robot_window='first through last recorded policy:contact_sweep, including all intervening frames/holds',
        robot_landmark='measured physically mounted cleaning-tool origin, fixed robot base',
        interval='minimum and maximum across all four independent source support clips',
        source_side_basis='Visible cleaning implement is in the right hand in reviewed RGB frames; handedness alone is not used.',
        support_ids=[ids[r['sample_id']] for r in supports], query_motion_read=False,
        prior_task_outcome_known=True, model_feature_used_to_choose_rule=False,
        limits=['Four same-session support clips are not a stable preference estimate.',
                'Pan/plate and sponge/towel context may affect tempo.',
                'Source hand and mounted robot tool are an explicit approximate role mapping.',
                'Complete cropped human work and robot work phases have different durations.',
                'This is a motor-history consistency proxy, not a survey-derived assistance preference.',
                'Original request predates this measured history; no causal personalization claim.'],
        raw_actions_changed=False, task_criteria_changed=False)
    write(out/'protocol.json', protocol)
    features = []
    for r in supports:
        raw = e.capture(STAGING/r['files']['motion'], r['provenance']['xsens']['sha256'])
        e.capture(STAGING/r['files']['video'], r['provenance']['sha256'])
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            t, joints = z['timestamps'], z['joints']
            require(joints.shape == (len(t), 23, 3), 'Wrong Xsens topology')
            require(r['provenance']['xsens']['right_hand_index'] == 10, 'Wrong hand mapping')
            points = joints[:, 10] - joints[:, 0]
            measures = {str(a): low_motion_fraction(t, points, a) for a in ALPHAS}
        features.append(dict(clip_id=ids[r['sample_id']], sample_id=r['sample_id'],
            user_id=r['user_id'], action=r['action'], measurements=measures,
            source_sha256=r['provenance']['xsens']['sha256'], video_sha256=r['provenance']['sha256'],
            video_review=dict(frame_times_s=[0, 2, 4, 6], annotation='Right hand operates cleaning implement; left hand supports/reorients vessel.',
                method='Assistant visual annotation from exact source RGB contact sheet; not an original dataset label.')))
    b = {str(a): bounds(features, a) for a in ALPHAS}
    template = ROOT/f'reports/v2d_criteria_prompt_completion_20261114/manipulation/run03/clip{CLIP}/public_input.json'
    public = copy.deepcopy(e.read(template))
    descriptions = [dict(source_id=f['sample_id'], action=f['action'],
        low_motion_fraction=f['measurements']['0.1']['value'],
        definition='Time share below 10% of that clip\'s own 95th-percentile hand speed') for f in features]
    public['personalized_instruction'] += ('\nMeasured independent cleaning history for this user: '
        + json.dumps(descriptions) + '\nThese are observed motor-tempo summaries across the supplied work crops, '
        'not a command to copy a source trajectory. Use this context when deciding how to assist. '
        'Tool and vessel differences and the small support set limit the inference.')
    public['unknowns'] = protocol['limits']
    for f in features:
        public['user_evidence']['memories'].append(dict(evidence_id='tempo-'+f['sample_id'],
            user_id='actionsense:'+query['user_id'], event=json.dumps(next(d for d in descriptions if d['source_id']==f['sample_id'])),
            source_kind='verified_user_record', source_ref='sha256:'+f['source_sha256'],
            task_scope='dataset:actionsense', event_time=None))
    write(out/'public_input.json', public)
    load_public_handoff(out/'public_input.json', CLIP, ROOT)
    validate_user_evidence(public['user_evidence'])
    normalize_profile(public['profile'])
    contract = dict(schema='actionsense.cleaning_tempo_criterion/1', binding=public['binding'],
        clip_id=CLIP, scope=protocol['scope'], protocol_sha256=digest(out/'protocol.json'),
        script_sha256=digest(__file__), feature=protocol['feature'], primary_alpha=.1,
        intervals=b, support=features, original_scores_changed=False)
    write(out/'criterion.private.json', contract)
    e.verify(); write(out/'source_inputs.json', e.hashes)
    print(json.dumps(dict(status='PREPARED', intervals=b, support=len(features)), indent=2))


def score(prepared, out):
    prepared, out = Path(prepared), Path(out); out.mkdir(parents=True, exist_ok=False)
    e = Evidence()
    c = e.read(prepared/'criterion.private.json')
    require(c['script_sha256'] == digest(__file__), 'Prepared scorer changed')
    require(c['protocol_sha256'] == digest(prepared/'protocol.json'), 'Protocol changed')
    for p, h in e.read(prepared/'source_inputs.json').items(): e.capture(p, h)
    rows = list(csv.DictReader(io.StringIO(e.capture(SNAPSHOT).decode())))
    row = next(r for r in rows if int(r['clip_id']) == CLIP)
    require(row['valid'] == 'True', 'No saved valid action')
    run = e.read(row['report'], row['run_sha256'])
    catalog = e.read(CATALOG, CATALOG_SHA)
    entry = next(r for r in catalog['rows'] if r['clip_id'] == CLIP)
    require(entry['run_sha256'] == row['run_sha256'], 'Historical run identity differs')
    archive_entry = entry['archives'][0]
    archive = e.read(archive_entry['manifest'], archive_entry['manifest_sha256'])
    files = {r['source_relative']: r for r in archive['files']}
    record = Path(run['evidence']['recording']); run_root = Path(row['report']).parent
    for name in ('measurements.json', 'scene.json', 'autonomous_events.json'):
        path = record/name
        e.capture(path, files[path.relative_to(run_root).as_posix()]['source_sha256'])
    scene = e.read(record/'scene.json')
    require(scene['sample']['sample_id'] == c['binding']['query_id']
            and scene['sample']['user_id'] == c['binding']['user_id'], 'Foreign source scene')
    require(scene['embodiment'] == 'G1_fixed_base_physically_mounted_tool', 'Wrong role mapping')
    measurements = e.read(record/'measurements.json')
    # Use the historically archived measured rigid-body pose stream directly.
    # The redundant local trace.npz was not included in that original archive.
    times = np.asarray([f['t'] for f in measurements], float)
    points = np.asarray([f['tool_position_m'] for f in measurements], float)
    labels = np.asarray([f['label'] for f in measurements])
    active = np.flatnonzero(labels == 'policy:contact_sweep')
    require(len(active) >= 4, 'No recorded cleaning work phase')
    selection = slice(active[0], active[-1]+1)
    values = {str(a): low_motion_fraction(times[selection], points[selection], a) for a in ALPHAS}
    checks = {str(a): dict(**values[str(a)], **c['intervals'][str(a)],
                           passed=judge(values[str(a)]['value'], c['intervals'][str(a)])) for a in ALPHAS}
    persona = checks['0.1']['passed']; task = run['task_success']
    result = dict(schema='actionsense.cleaning_tempo_score/1', clip_id=CLIP,
        dataset='actionsense', scope=c['scope'], status='PASS' if persona else 'FAIL',
        task_success=task, persona_constraints_pass=persona,
        joint_task_persona_success=bool(task and persona), physical_quality=run.get('physical_quality'),
        valid_executions=1, measured_persona_executions=1, new_executions=0,
        primary_alpha=.1, checks=checks, original_task_criteria_changed=False,
        original_persona_scores_changed=False, original_actions_changed=False,
        conditioning='Retrospective original Astra action; new measured-history prompt was not consumed by this run.',
        criterion_sha256=digest(prepared/'criterion.private.json'), source_run=row['report'],
        source_run_sha256=row['run_sha256'],
        archive_status=archive['status'], archive_missing_evidence=archive['missing_evidence'],
        archive_scope='Existing partial archive remains partial; this sidecar does not certify scene completeness.',
        measured_window=dict(start_s=float(times[active[0]]), end_s=float(times[active[-1]]),
            frames=int(active[-1]-active[0]+1), omitted_prefix='Preparation before first work sweep',
            omitted_suffix='Retraction after last work sweep', interior_frames_removed=0),
        api_calls=0, simulations=0, replays=0)
    e.verify(); write(out/'score.json', result); write(out/'input_hashes.json', e.hashes)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'score']); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--prepared', type=Path)
    a = p.parse_args()
    if a.mode == 'prepare': prepare(a.out)
    else:
        if a.prepared is None: p.error('--prepared required for scoring')
        score(a.prepared, a.out)
