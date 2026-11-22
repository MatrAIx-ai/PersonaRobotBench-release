"""Summarize every B10 attempt folder (passes, failures, infrastructure errors) per video ID.

Reads saved evidence only; nothing is rerun or rescored. Threshold margins are
recomputed from each episode's saved scorer input with the bound config it was
scored under, so later code changes cannot alter a recorded margin.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'success_check'))


def margins(episode):
    from preprocessing.prepare import prepare_context
    from preprocessing.gait_stepping import prepare
    config = json.loads((episode/'bound_config.json').read_text())
    if config['task_group_id'] == 'walk_in_place':
        config['task_group_id'] = 'step_in_place'  # same subtask and thresholds; renamed before the source-persona trials
    state = prepare(prepare_context(config, json.loads((episode/'scorer_input.json').read_text()), 'strict'))
    ratios = [abs(v)/state.leg for _, v, _ in state.qualifying]
    return {'qualifying_steps': len(state.qualifying), 'steps_margin': len(state.qualifying)-state.steps_min,
            'min_step_ratio_margin': (min(ratios)-state.step_min/state.leg) if ratios else None,
            'min_clearance_margin_m': (min(state.clearances)-state.clearance_min) if state.clearances else None,
            'cadence_steps_per_min': state.cadence,
            'final_speed_margin_m_s': (state.still_max-state.final_speed) if state.final_speed is not None else None,
            'final_offset_margin_leg_ratio': state.stand_max-state.final_offset}


def attempt(folder):
    row = {'attempt': folder.name, 'path': str(folder.relative_to(ROOT))}
    protocol, verification = folder/'protocol.json', folder/'episode/verification.json'
    if not verification.is_file() or 'INFRA_FAIL_' in folder.name:
        # No model decision reached the simulator (e.g. wrong Python, exhausted model credits): not a trial.
        row.update(status='INFRASTRUCTURE_FAILURE_NO_MODEL_DECISION', note=folder.name.partition('INFRA_FAIL_')[2] or 'no verification written')
        return row
    v = json.loads(verification.read_text())
    p = json.loads(protocol.read_text()) if protocol.is_file() else {}
    audit = folder/'inference_audit.json'
    persona = v.get('persona') or {}
    row.update(video_id=v['clip_id'], persona=v['parameters']['persona'], task=v['task_outcome'],
               persona_outcome=persona.get('outcome'), physics=v.get('physics_validation'),
               autonomous_status=v.get('autonomous_status'), model_calls=len(v.get('astra_decisions', [])),
               executed_actions=len(json.loads((folder/'episode/autonomous_events.json').read_text())) if (folder/'episode/autonomous_events.json').is_file() else 0,
               model='gpt-6-astra', effort=p.get('reasoning_effort'), commit=p.get('source_commit'),
               seed=p.get('seed'), failed_checks=[c['name'] for c in v.get('scoring', {}).get('checks', []) if not c['passed']],
               inference_audit=json.loads(audit.read_text())['status'] if audit.is_file() else 'NOT_AVAILABLE',
               replay=next((str((folder/d/'replay.mp4').relative_to(ROOT)) for d in ('replay_pt', 'replay') if (folder/d/'replay.mp4').is_file()), None),
               model_actions=[[{k: x for k, x in a.items() if x is not None} for a in d['actions']] for d in v.get('astra_decisions', [])],
               persona_measure=persona.get('measured_cadence_steps_per_min', persona.get('measured_median_step_length_leg_ratio')),
               persona_band=persona.get('band') or ([persona['profile']['cadence_steps_per_min']-persona['profile']['cadence_tolerance'],
                                                      persona['profile']['cadence_steps_per_min']+persona['profile']['cadence_tolerance']]
                                                     if persona.get('profile', {}).get('cadence_steps_per_min') else None),
               source_sample=v['source_sample']['sample_id'], user_id=v['source_sample']['user_id'],
               subtask=v.get('subtask', 'stepping_in_place'), task_key_version='step_in_place' if v.get('subtask') else 'walk_in_place (v1 name)',
               persona_kind='source_history' if v['parameters']['persona'] == 'S' else 'designed_not_source',
               persona_distance=persona.get('distance'), persona_radius=persona.get('radius'),
               wrong_user_histories_also_matched=persona.get('wrong_user_histories_also_matched'),
               nearest_history_is_own_user=persona.get('nearest_history_is_own_user'))
    if (folder/'episode/bound_config.json').is_file():
        row['margins'] = margins(folder/'episode')
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--claims', type=Path, default=ROOT/'outputs/claims/B10')
    p.add_argument('--out', type=Path, default=ROOT/'reports/gait3d_b10_astra_trials.json')
    a = p.parse_args()
    rows = [attempt(f) for f in sorted(a.claims.iterdir()) if f.is_dir()]
    trials = [r for r in rows if 'video_id' in r]
    per_id = {}
    for n in range(49, 99):
        mine = [r for r in trials if r['video_id'] == n]
        per_id[n] = {'attempts': [r['attempt'] for r in mine],
                     'task_pass_conditions': sorted({r['persona'] for r in mine if r['task'] == 'PASS' and r['inference_audit'].startswith('PASS')}),
                     'persona_pass_conditions': sorted({r['persona'] for r in mine if r['persona_outcome'] == 'PASS' and r['inference_audit'].startswith('PASS')}),
                     'designed_persona_pass_conditions': sorted({r['persona'] for r in mine if r['persona'] in ('A', 'B') and r['persona_outcome'] == 'PASS' and r['inference_audit'].startswith('PASS')}),
                     'source_persona': next((r['persona_outcome'] for r in reversed(mine) if r['persona'] == 'S' and r['inference_audit'].startswith('PASS')), 'NOT_RUN'),
                     'source_persona_task': next((r['task'] for r in reversed(mine) if r['persona'] == 'S' and r['inference_audit'].startswith('PASS')), 'NOT_RUN')}
    report = {'batch': 'B10', 'subtask': 'stepping_in_place (原地踏步): fixed-pelvis harness, not free walking',
              'scope': 'Astra Medium trials on the authored G1 harness stepping-in-place fixture; single runs, no seed sweep. '
                       'Designed cadence A/B are not source personas; persona S is the same-user history rule gait3d_source_persona_v1.',
              'attempts': rows, 'per_id': per_id,
              'summary': {'ids_with_audited_task_pass': sum(bool(v['task_pass_conditions']) for v in per_id.values()),
                          'audited_trials': sum(r.get('inference_audit', '').startswith('PASS') for r in trials),
                          'task_pass_trials': sum(r['task'] == 'PASS' for r in trials),
                          'persona_pass_trials': sum(r['persona_outcome'] == 'PASS' for r in trials),
                          'infrastructure_failures': sum(r.get('status', '').startswith('INFRA') for r in rows),
                          'source_persona_evaluated_ids': sum(v['source_persona'] in ('PASS', 'FAIL') for v in per_id.values()),
                          'source_persona_pass_ids': sum(v['source_persona'] == 'PASS' for v in per_id.values())}}
    a.out.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report['summary']))


if __name__ == '__main__':
    main()
