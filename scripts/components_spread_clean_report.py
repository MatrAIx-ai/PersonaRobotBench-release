"""Index measured material trials without synthesizing or rescoring outcomes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('outputs/component_completion/spread_clean'))
    args = parser.parse_args()
    root = args.root.resolve()
    rows = []
    for path in sorted(root.rglob('result.json')):
        result = json.loads(path.read_text())
        parameters = result.get('parameters', {})
        if parameters.get('clip') not in [117, 118, 148, 198]:
            continue
        task = result.get('task', {})
        initial = result.get('initial_metrics', {})
        final = result.get('final_metrics', {})
        checks = task.get('checks', {})
        failed = ([key for key, value in checks.items() if not value] if isinstance(checks, dict)
                  else [item['name'] for item in checks if not item['passed']])
        rows.append(dict(
            clip=parameters['clip'], mode=parameters.get('mode'), persona=parameters.get('persona'),
            embodiment=result.get('embodiment', parameters.get('embodiment')),
            execution_status=result.get('status'), task_outcome=task.get('outcome', 'NOT_EVALUABLE'),
            designed_persona_pass=result.get('persona_constraint_satisfied'),
            source_persona_scored=False, is_astra_evaluation=result.get('is_astra_evaluation', False),
            final_residue=final.get('residue_fraction'), initial_coverage=initial.get('coverage_fraction'),
            final_coverage=final.get('coverage_fraction'), final_thickness_cv=final.get('thickness_cv'),
            actual_pause_s=result.get('deliberate_pre_work_pause_s'),
            physical_tool_dirt_impulse_N_s=result.get('tool_dirt_contact_impulse_N_s'),
            physics_s=result.get('physics_seconds'), failed_checks=';'.join(failed),
            result_path=str(path.relative_to(root)), result_sha256=digest(path),
            error=result.get('error', ''),
        ))
    if not rows:
        raise SystemExit('No actual material results found; no table written')
    with (root/'control_inventory.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    astra148 = [row for row in rows if row['clip'] == 148 and row['is_astra_evaluation']
                and row['execution_status'] == 'COMPLETED']
    reference118 = [row for row in rows if row['clip'] == 118 and row['mode'] == 'reference'
                    and row['execution_status'] == 'COMPLETED']
    successful118 = [row for row in reference118 if row['task_outcome'] == 'PASS']
    summary = dict(
        evidence_kind='Actual recorded physics and Astra smoke episodes; no statistical generalization claim',
        criteria_changed_to_obtain_pass=False,
        reports={'control_inventory':'control_inventory.csv', 'paired_148':'paired148_comparison.json',
                 'source148_fit_conflict':'source148_gate_conflict.json',
                 'final_118_diagnosis':'spread118_final_diagnosis.json',
                 'final_118_measured_curves':'spread118_final_diagnostics.png',
                 'final_118_spatial_diagnostic':'spread118_measurement_diagnostic.json',
                 'targeted_118_clearance_repair':'spread118_clearance08_diagnosis.json'},
        clip148=dict(
            status='AUTHORED_TASK_READY' if astra148 and all(row['task_outcome']=='PASS' for row in astra148)
                   else 'INSPECT_RECORDED_RESULTS',
            task_scope='Fixed-base G1, pre-mounted rigid towel-pad, fixtured flat pan exterior, loose dry residue',
            actual_astra_episodes=astra148,
            source_motion_status='BLOCKED', source_environment_reconstructed=False,
            gaps=['Original source hand-fit/speed constraints conflict at frames 22880/22881',
                  'Source handedness Right retained but left-palm tool mounted; source-persona transfer not evaluated',
                  'Tool acquisition, frictional grasp, cloth deformation and wet/grease cleaning outside authored scope'],
        ),
        clip118=dict(
            status='NEEDS_HUMANOID_VALIDATION' if successful118 else 'NEEDS_MODELING',
            actual_astra_episodes=[row for row in rows if row['clip']==118 and row['is_astra_evaluation']],
            material_references=reference118, successful_material_references=successful118,
            source_environment_reconstructed=False,
            gaps=['Physical material/toolpath must meet unchanged coverage, gain and thickness criteria',
                  'Cartesian material test does not validate G1 mounted-tool or initial-retainer clearance',
                  'Jar acquisition and free grasp excluded; rheology is authored, not source calibrated'],
        ),
        replay_manifests=[str(path.relative_to(root)) for path in sorted(root.rglob('render_manifest.json'))],
        recorded_result_count=len(rows),
    )
    (root/'component_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({'result_count':len(rows), 'clip148':summary['clip148']['status'],
                      'clip118':summary['clip118']['status'], 'root':str(root)}))


if __name__ == '__main__':
    main()
