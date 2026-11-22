"""Export a strict code/status/scalar whitelist for the completed M1 scope.

Source-user records, human/robot arrays, licensed assets, SDK binaries, inference
journals and media remain in the authorized private evidence installation.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shutil
import b07_v2dfix_grab465 as c
from b07_v2dfix_readiness import derive

SCRIPT_NAMES = (
    'package_b07_v2dfix_evidence.py', 'package_b07_v2dfix_assemble.py',
    'package_b07_v2dfix_relocate.py', 'package_b07_v2dfix_task_scope.py',
    'b07_v2dfix_persona_manifest.py', 'b07_v2dfix_readiness.py',
    'test_b07_v2dfix_readiness.py', 'b07_v2dfix_grab465.py',
    'b07_v2dfix_grab465_cpu_ik.py', 'b07_v2dfix_grab465_tests.py',
    'b07_v2dfix_grab465_assess.py', 'b07_v2dfix_grab465_triple.py',
    'b07_v2dfix_grab465_postprocess.py', 'b07_v2dfix_clone465_plan.py',
    'b07_v2dfix_control_render_once.py', 'package_b07_v2dfix_m1_public.py',
)
PREFIX = 'reports/v2d_tasks/b07_v2dfix_20261111_m1'
IDS = list(range(454, 501)) + [605, 606, 607]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    matrix_path = c.FIX / 'acceptance_matrix_04/per_id.private.json'
    rows = c.read(matrix_path)
    c.require(len(rows) == 50 and sorted(x['id'] for x in rows) == IDS, 'Exact50-ID scope required')
    for row in rows:
        c.require(derive(row)['data_status'] == row['data_status'], 'Unbound readiness decision')
    c.require([x['id'] for x in rows if x['data_status'].startswith('READY')] == [465], 'M1accepts465only')
    c.require(all(x['persona_status'] == 'N/A' for x in rows), 'Persona abstention overlay differs')
    review = c.FIX / 'persona/grab465_acceptance_review_01/independent_acceptance.private.json'
    c.require(c.read(review)['status'] == 'APPROVED_READY_TASK_ONLY_WITHIN_DECLARED_SCOPE', 'Independentreview missing')
    persona = c.FIX / 'persona/public_summary.json'
    c.require(c.sha(persona) == 'f78e3a320c7cf8ed4df7fc1467e33a5703443c8ec29b41a7bc6f0f8599f41291',
              'Only strict frozen public persona summary admitted')
    bundle = c.FIX / 'controls/grab465_wrong_goal_01'
    physical = c.read(bundle / 'scoped_physical_triple_review.private.json')
    measurement = c.read(bundle / 'frozen_measurement_review.private.json')
    plan = c.read(bundle / 'plan_v2.private.json')
    render = c.read(bundle / 'replay/render.json')
    c.require(c.read(bundle / 'postprocess_receipt.private.json')['status'] ==
              'POSTPROCESS_ARTIFACTS_COMPLETE_PENDING_INDEPENDENT_QUALIFICATION', 'Actual postprocess missing')
    c.require(not a.output.exists(), 'Fresh public snapshot required')
    files = a.output / 'files'
    files.mkdir(parents=True)
    manifest = []

    def add(relative, data, kind):
        target = files / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        manifest.append(dict(path=relative, bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                             git_blob_sha1=hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest(),
                             kind=kind))

    def text(relative, obj):
        add(relative, (json.dumps(obj, indent=2, ensure_ascii=False) + '\n').encode(), 'safe_status_or_scalar_summary')

    for name in SCRIPT_NAMES:
        source = c.ROOT / 'scripts' / name
        add('scripts/' + name, source.read_bytes(), 'authored_source_code')
    runtime = Path(plan['runtime'])
    runtime_manifest = []
    for name, digest in plan['runtime_files'].items():
        source = runtime / name
        c.require(c.sha(source) == digest, 'Actual frozen runtime source changed')
        published = name.endswith('.py')
        runtime_manifest.append(dict(relative_path=name, sha256=digest, published_code=published))
        if published:
            add(PREFIX + '/runtime_grab465/' + name, source.read_bytes(), 'byte_exact_actual_runtime_source')
    # Exact runtime helpers used by the measured replay/geometry pipeline.
    for name, source in {
        'render_v2d_measured_camera.py': c.ROOT / '.runtime/b07-render-guarded-20261109_01/scripts/render_v2d_measured_camera.py',
        'build_v2d_sports_g1_scene.py': c.ROOT / '.runtime/b07-current/scripts/build_v2d_sports_g1_scene.py',
        'export_v2d_cooked_collision.py': c.PACKET / 'reports/native456_world01/public/export_v2d_cooked_collision.py',
        'audit_b07_world_geometry.py': c.ROOT / 'scripts/audit_b07_world_geometry.py',
    }.items():
        add(PREFIX + '/runtime_replay/' + name, source.read_bytes(), 'byte_exact_actual_postprocess_source')
    text(PREFIX + '/runtime_source_manifest.json', runtime_manifest)
    add(PREFIX + '/persona_NA_summary.json', persona.read_bytes(), 'producer_strict_public_whitelist')
    public_rows = []
    for row in rows:
        public_rows.append(dict(id=row['id'], data_status=row['data_status'],
            persona_source_status='N/A', persona_reason_codes=row['persona_reason_codes'],
            historical_model_outcomes=row['historical_model_outcomes'],
            display_task_name=row['display_task_name'],
            gates={k: v['status'] for k, v in row['gates'].items()}))
    text(PREFIX + '/per_id_status.json', public_rows)
    proof = dict(id=465, role_scope='Correct bottle, insufficient relative relocation; not wrong-object identity',
        actual_negative_frames=7200, physics_hz=240, recorded_seconds=30,
        reset_unrecorded_steps='UNKNOWN', new_model_calls=0,
        negative_task_checks=measurement['task_checks'],
        actual_roles=[dict(role=x['role'], task=x['task_status'], speed_cap_ratio=x['speed_cap_ratio'],
            maximum_world_penetration_m=x['world_maximum_observed_penetration_m'],
            native_component_status=x['native_component_status'],
            raw_physical_status_unchanged=x['raw_physical_status_unchanged']) for x in physical['rows']],
        physical_scope=physical['scope'],
        measured_replay_frames=render['video_frames'], resolution=render['video_resolution'],
        measured_replay_sha256=render['video_sha256'], actual_negative_episode_sha256=measurement['episode_sha256'],
        actual_negative_trace_sha256=measurement['trace_sha256'],
        frozen_contract_sha256=measurement['frozen_contract_sha256'],
        private_measurements_or_media_embedded=False)
    text(PREFIX + '/grab465_acceptance_scalars.json', proof)
    summary = dict(schema='b07_v2dfix_m1_public_summary.v1', milestone='v2d_fix_M1', owner='Zongtan Li', batch='B07',
        standard_url='https://docs.google.com/document/d/1o58HLEGXWj2OrmSx03LAaLiFs_YGH7WCxopEFW_JPgE/edit?tab=t.45kt0lu83q13',
        standard_snapshot_sha256=c.SPEC, scope_ids=IDS,
        data_status_counts={'READY_TASK_ONLY': 1, 'NEEDS_EVIDENCE': 49}, accepted_task_only_ids=[465],
        remaining_ids=[i for i in IDS if i != 465], source_persona_counts={'N/A': 50},
        historical_evaluation_delivery_count=50, historical_model_task_PASS=0, historical_model_task_FAIL=50,
        historical_model_Persona='UNVERIFIED_UNCHANGED', new_model_calls=0,
        repaired_historical_relay_bindings=26, repaired_prepared_GPU_env_differences=3,
        exact_configuration_reuse_count=50, qualified_source_behavioral_criteria=0,
        assembler_missing_or_bad_specification_rejections_normal_and_optimized=14,
        readiness_boundary_tests_normal_and_optimized=8, grab465_CPU_guard_tests=10,
        actual_scope_acceptance_complete=True, global_goal_complete=False,
        source_human_motion_modified=False, frozen_thresholds_modified=False,
        private_evidence_locator='handoff/b07_20261108/reports/v2d_fix_20261111_01',
        acceptance_matrix_sha256=c.sha(matrix_path), independent_acceptance_review_sha256=c.sha(review),
        scene_scope='Selected43DOF mobile simulatedG1 and explicitly authored source-CAD/shared fixtures; no captured-layout/hardware equivalence',
        fixture457_disclosure='Two added authored colliding grip faces add0.3696kg to laptop base; source CAD points alone do not mean unmodified collision geometry',
        pending='Remaining actual reference/idle/wrong-goal and scoped physical/reproduction gates; N/A alone never grantsREADY')
    text(PREFIX + '/summary.json', summary)
    readme = f'''# B07 v2d fix M1

ID465 passes all eight data-acceptance gates as **READY_TASK_ONLY** within the declared simulated G1 grasp/lift/relocation task. The other49 IDs remain **NEEDS_EVIDENCE**. Source persona is **N/A for all50**, with per-ID reasons; original model results remain unchanged (Task PASS0/50).

This milestone repairs26 stale relay output bindings and3 prepared GPU environment differences, preserves exact selected execution configurations except fresh output paths, and replaces optimization-sensitive assembler assertions with explicit rejection. Correct, stationary and wrong-relative-goal controls for465 are actual measured episodes. The new negative moves the correct bottle approximately10cm against the frozen20cm requirement: exactly those two displacement predicates fail, while the other nine predicates pass.

The three controls pass the frozen raw simulation screens, direct43-joint speed checks, calibrated native drive-bound checks, and complete7200-frame world geometry checks. The new450-frame dual-view replay was fully decoded and inspected. Aggregate review covers this simulation configuration; raw Physical labels, source-human motion, hardware/material/isolated-torque claims and persona qualification retain their original scopes.

The source-persona package preserves released facts privately, excludes all50 assigned queries from independent support, and records83 support sequences /239 modality files. Zero qualified behavioral criteria are invented. Raw source arrays, frame order, historical prompts/actions/traces and frozen task/physical thresholds remain intact.

## Reproduction

Run the frozen checks in the authorized evidence workspace:

```bash
python scripts/test_b07_v2dfix_readiness.py
python -O scripts/test_b07_v2dfix_readiness.py
python scripts/b07_v2dfix_grab465_tests.py
python scripts/b07_v2dfix_grab465_assess.py
python scripts/b07_v2dfix_grab465_triple.py
```

The private evidence locator is `handoff/b07_20261108/reports/v2d_fix_20261111_01`. Its dependency manifests identify the licensed source/asset and installed SDK prerequisites. SDK execution uses the shared actor-owned queue lock and a20GB free-memory check. Private calibration, user records, arrays, model journals and media stay in that authorized installation; this public snapshot contains source code, scalar status and content digests.

For a fresh auxiliary execution, copy the validated plan to new storage with `b07_v2dfix_clone465_plan.py --source <private465plan> --new-run <unused-directory>`, then invoke `b07_v2dfix_grab465.py execute-approved --plan <new-plan> --expected-plan-sha256 <printed-sha>`. The old output is protected. Fresh measurements require their own frozen-score/physical/replay review. Code under `runtime_grab465` and `runtime_replay` preserves the exact actual source bytes; the private manifest supplies reconstruction paths and calibration. Alternate-root rewriting has been checked on CPU; a foreign SDK installation has not been certified.

## Remaining work

Complete the remaining49 data acceptances. Current engineering work covers456 release, complete lid/cap/lever operation plus transport references, and matched480Hz sports references. M1 closes this component; the full B07 goal remains active. Scope/status details are in `summary.json`, `per_id_status.json`, `grab465_acceptance_scalars.json` and `persona_NA_summary.json`.
'''
    add(PREFIX + '/README.md', readme.encode(), 'authored_milestone_description')
    # The manifest and payload are local publication machinery, not uploaded data.
    c.save(a.output / 'file_manifest.private.json', dict(schema='b07_v2dfix_public_whitelist.v1',
        count=len(manifest), files=manifest, no_raw_profile_or_trajectory_or_asset_or_media_payload=True,
        global_goal_complete=False, producer_sha256=c.sha(__file__)))
    c.save(a.output / 'github_payload.private.json', [dict(path=x['path'], content=base64.b64encode((files / x['path']).read_bytes()).decode(),
        git_blob_sha1=x['git_blob_sha1'], sha256=x['sha256']) for x in manifest])
    print(json.dumps({'files': len(manifest), 'bytes': sum(x['bytes'] for x in manifest), 'accepted_ids': [465],
                      'remaining': 49, 'raw_assets_profiles_arrays_media_exported': False, 'published': False}))


if __name__ == '__main__':
    main()
