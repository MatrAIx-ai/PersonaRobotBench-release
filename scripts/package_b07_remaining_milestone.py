"""Build the complete five-ID M6 public evidence package, without publishing.

Only summary evidence and reproducibility code are exported. Raw assets,
profiles, source arrays, model-event streams and videos remain private.
"""
import argparse
import ast
import csv
import json
from pathlib import Path
import shutil

from stage_b07_evaluated_milestone import prepare, read, sha


def package(workspace, stage, destination):
    report = workspace/'handoff/b07_20261108/reports/remaining_native_batch_20261109_01'
    manifest = report/'milestone_stage_manifest.private.json'
    config, _, parent_matrix, verified = prepare(manifest)
    summary = read(stage/'summary.json')
    expected = [606, 459, 461, 462, 463]
    if (config['expected_ids'] != expected or summary['staged_ids'] != expected
            or summary['manifest_sha256'] != sha(manifest)
            or summary['publication'] != 'PENDING' or summary['assignment'] != 'PENDING'):
        raise ValueError('Complete current five-ID stage required')
    rows = read(stage/'per_id.private.json')
    if len(rows) != 50 or summary['delivered_count'] != 9:
        raise ValueError('Expected all50 rows and9 already-closed deliveries')
    by_id = {row['id']: row for row in rows}
    if len(by_id) != 50 or set(by_id) != {row['id'] for row in parent_matrix}:
        raise ValueError('Staged matrix has duplicate or missing IDs')
    for original in parent_matrix:
        if original['id'] not in expected and by_id[original['id']] != original:
            raise ValueError('Unrelated parent row changed')
    for item, record, _ in verified:
        row = by_id[item['id']]
        if (any(row[key] != record[key] for key in [
                'Task', 'Persona', 'PhysicalQuality', 'task_failed_checks',
                'physical_failed_checks', 'commands'])
                or row['durable_episode_sha256'] != record['episode_sha256']
                or row['local_record_sha256'] != sha(Path(item['record']))
                or row['delivery_complete'] is not False):
            raise ValueError('Staged matrix differs from rebuilt local record')
    parent_package = workspace/'handoff/b07_20261108/public_submission_20261109_05'
    parent = parent_package/'files'
    parent_manifest = {row['path']: row for row in read(parent_package/'publication_manifest.json')}
    for name in ['README.md', 'START_HERE.md']:
        if sha(parent/name) != parent_manifest[name]['sha256']:
            raise ValueError('Verified parent root documentation changed')
    if destination.exists():
        raise ValueError('Package already exists;inspect retained evidence')
    files = destination/'files'
    public = files/'reports/v2d_tasks/b07_delivery_20261109/milestone06'
    public.mkdir(parents=True)

    def save(name, value):
        (public/name).write_text(value if isinstance(value, str) else
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')

    for name in ['sample_b07_replay_review.py', 'build_b07_evaluation_record.py',
                 'stage_b07_evaluated_milestone.py', 'package_b07_remaining_milestone.py',
                 'audit_b07_persona_gaps.py']:
        source = workspace/'scripts'/name
        ast.parse(source.read_text())
        (files/'scripts').mkdir(exist_ok=True)
        shutil.copy2(source, files/'scripts'/name)
    pipeline = report/'pipeline_snapshot.py'
    ast.parse(pipeline.read_text())
    shutil.copy2(pipeline, files/'scripts/run_b07_remaining_native_evaluations.py')
    for item, record, _ in verified:
        number = item['id']
        case = Path(item['record']).parent
        evaluation = {key: record[key] for key in [
            'id', 'owner', 'batch', 'Task', 'Persona', 'PhysicalQuality',
            'raw_frozen_checker_physical_quality', 'raw_frozen_checker_missing',
            'task_failed_checks', 'physical_failed_checks', 'metrics', 'commands',
            'episode_sha256', 'trace_sha256', 'completed_model_turns', 'horizon_s',
            'frame_count', 'command_provenance', 'contract_canonical_sha256',
            'contract_file_sha256', 'world_report_sha256', 'peak_validation_complete',
            'peak_validation_report_sha256', 'independent_depth_threshold_m',
            'largest_minimum_translation_among_selected_reported_peaks_m',
            'depth_validation_scope', 'video_sha256', 'decoded_video_frames',
            'reviewed_video_frames', 'review_sheet_sha256', 'builder_sha256']}
        evaluation.update(publication_and_assignment='PENDING_AT_SNAPSHOT',
            local_evidence_ready=True, delivery_complete=False,
            persona_missing=['independent released-support feature calibration',
                'validated measured behavior feature adapter',
                'behavioral consistency and violating-persona controls'],
            model_proof_scope='Locally bound CLI/action/receipt/raw events;not provider attestation',
            failure_attribution='Model/controller/contact causality not fully isolated',
            private_artifacts_retained=True)
        logs = {'engine': Path(item['worker_status']).parent/'engine.log',
                **{name: case/(name+'.log') for name in ['broker', 'score', 'world', 'replay']}}
        evaluation['private_logs'] = {name: dict(path=str(path), sha256=sha(path))
                                      for name, path in logs.items()}
        replay = read(case/'replay_audit.json')
        evaluation['private_replay'] = {key: replay[key] for key in
            ['video', 'video_sha256', 'render_receipt', 'render_receipt_sha256',
             'resolution', 'full_decode_returncode', 'decoded_frame_count']}
        save(f'evaluation_{number}.json', evaluation)
        for source, target in [('actuators.json', 'actuators'),
                               ('world_geometry.json', 'world'),
                               ('peak_depth_validation.json', 'peak_validation')]:
            path = case/source
            if path.exists():
                shutil.copy2(path, public/f'{target}_{number}.json')
        shutil.copy2(Path(record['episode']).parent/'frozen_contract.json',
                     public/f'frozen_contract_{number}.json')
        if (case/'contact_failure_diagnostic.private.json').is_file():
            shutil.copy2(case/'contact_failure_diagnostic.private.json',
                         public/f'contact_failure_{number}.json')
    fields = ['id', 'owner', 'batch', 'family', 'Task', 'Persona', 'PhysicalQuality',
              'task_failed_checks', 'physical_failed_checks', 'persona_constraint_count',
              'persona_gap', 'delivery_complete', 'evaluation_bundle_status']
    with (public/'per_id.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(row.get(key), ensure_ascii=False)
                if isinstance(row.get(key), list) else row.get(key) for key in fields})
    for name in ['evaluation_record_peak_gate_validation.json',
                 'milestone_stage_generator_validation.json',
                 'old_render_cleanup_summary.json']:
        shutil.copy2(report/name, public/name)
    source_index = read(report/'source_execution_index.private.json')
    if (source_index['count'] != 50 or source_index['raw_source_records_verified'] != 50
            or len(source_index['rows']) != 50):
        raise ValueError('Complete50-ID verified source inventory required')
    # Keep this source inventory separate from the current execution matrix.
    source_fields = ['id', 'benchmark_video_id', 'dataset_sequence_id', 'owner', 'batch',
                     'source_dataset', 'source_media_kind', 'local_workspace',
                     'local_source_directory', 'raw_source_sha256',
                     'raw_source_matches_release_manifest', 'source_video_declared']
    save('source_inventory.json', dict(count=source_index['count'],
        raw_source_records_verified=source_index['raw_source_records_verified'],
        media_kinds_note=source_index['media_kinds_note'],
        source_inventory_sha256=sha(report/'source_execution_index.private.json'),
        rows=[{key: row[key] for key in source_fields} for row in source_index['rows']]))
    reconciliation = workspace/'handoff/b07_20261108/reports/remaining_use_preflight_20261109_01/historical_context_contract_reconciliation.private.json'
    context = read(reconciliation)
    save('context_contract_reconciliation_summary.json',
         {**{key: value for key, value in context.items() if key != 'rows'},
          'private_report_sha256': sha(reconciliation)})
    gaps_path = report/'persona_gap_audit.private.json'
    gaps = read(gaps_path)
    if len(gaps['rows']) != 50 or gaps['nonempty_validated_criteria_count'] != 0:
        raise ValueError('Persona evidence baseline changed;review package before export')
    gap_fields = ['id', 'source_dataset', 'released_profile_attribute_count',
                  'declared_support_count', 'verified_independent_descriptor_count',
                  'constraint_count', 'Persona', 'missing_requirements']
    save('persona_specific_gaps.json', dict(
        profile_and_criteria_bindings_verified=gaps['profile_and_criteria_bindings_verified'],
        unique_independent_raw_source_hashes_verified=gaps['unique_independent_raw_source_hashes_verified'],
        private_report_sha256=sha(gaps_path), inputs=gaps['inputs'],
        rows=[{**{key: row[key] for key in gap_fields},
            'other_assigned_queries_excluded_from_descriptors':len(row.get('excluded_other_assigned_query_support_ids', [])),
            'partially_tracked_hand_support_count':len(row.get('partially_tracked_hand_support_ids', []))}
            for row in gaps['rows']],
        interpretation='Excluded assigned queries are not missing raw sources;partial tracking is not bridged. Profile context is not behavioral preference. No criterion or source score was changed.'))
    save('summary.json', dict(scope_ids=summary['scope_ids'], expected_ids=expected,
        local_evidence_ready_ids=expected, prior_published_delivery_count=9,
        pending_milestone_delivery_count=5, task_pass_count=summary['task_pass_count'],
        completed_actual_model_calls=sum(record['completed_model_turns'] for _, record, _ in verified),
        recorded_model_frames=sum(record['frame_count'] for _, record, _ in verified),
        publication_and_assignment='PENDING_AT_SNAPSHOT', goal_complete=False,
        raw_assets_profiles_model_events_and_videos_included=False))
    readme = '''# B07 milestone06: five actual Astra evaluations

This package covers606,459,461,462,463 under the full50-ID four-step goal.
The immutable snapshot contains9previously published deliveries and5locally
verified evaluations pending this commit and original-assignment writeback.
Final delivery closure must be read from the PR and assignment receipts.
Task,Persona,PhysicalQuality and delivery are separate statuses. A negative
evaluation is not task success or proof of repaired physics/persona acceptance.

Each evaluation binds its actual Medium calls,executed actions,trace,unchanged
frozen score,43joint audit,all-recorded-frame independent world geometry,and
fully decoded dual-view replay. Six actual video frames per ID were inspected;
full-motion manual inspection is not claimed. Raw CLI events,licensed assets,
profiles,source arrays and videos remain in the private local archives.

The original frozen checker and supplemental geometry are reported separately.
459's original PhysicalQuality is NOT_EVALUATED;selected-frame validated depth
above2mm yields supplementalFAIL without rewriting its checker or video.
Raw FCL contact depth is not minimum translation;SAT validation covers selected
reported peak frames,not all-frame SAT maxima or recovered historical live hulls.
The unmeasured kinematic606hoop retains its explicit authored stationary-pose
assumption. Controller/contact/model causality is not fully isolated.

Source inventory binds50main released source files and distinguishes benchmark
clip IDs from dataset sequence IDs.47ARCTIC entries declare motion sequences
without RGB;3NTU entries declare videos and all3are present. Verified source
identity and independent records do not establish calibrated executable persona
criteria. Missing calibration,measured behavior adapter and consistency/violation
controls remain explicit;Persona stays UNVERIFIED. No preferences are invented.
The per-ID persona gap inventory rechecks50profile/criteria bindings and85unique
independent raw source hashes. ARCTIC has3–6strict independent descriptors per ID;
other assigned-query records are excluded from descriptors,not missing files.
The three NTU queries each have16verified supports,but16/15/16of those records
have some root/hand samples that are not fully tracked. Only valid consecutive segments contribute;
missing segments are not bridged. These descriptors do not establish calibration.

Commands indicate exact executed argv versus reconstructed score/replay argv.
Reproduction requires the retained hash-pinned runtime and licensed local assets.
No source arrays,timestamps,frozen thresholds or default playback were changed.
The local builder verifies every flagged peak's pair/frame,input provenance and
independent separation bracket. The staging tool revalidates records and rejects
an incomplete declared milestone before creating output. Publishing and original
assignment writeback are separate final steps;this script performs neither.
'''
    table = ['\n| ID | Calls | Task | Raw physical | Supplemental physical | Root tilt max (rad) | Loaded hand depth max (mm) | Largest validated selected-peak translation (mm) |',
             '|---|---:|---|---|---|---:|---:|---:|']
    for item, record, _ in verified:
        metrics = record['metrics']
        depth = record['largest_minimum_translation_among_selected_reported_peaks_m']
        selected = f'{depth*1000:.3f}' if depth is not None else 'No reference flag'
        table.append(f"| {item['id']} | {record['completed_model_turns']} | {record['Task']} | "
                     f"{record['raw_frozen_checker_physical_quality']} | {record['PhysicalQuality']} | "
                     f"{metrics['maximum_root_tilt_rad']:.6f} | "
                     f"{metrics['maximum_loaded_penetration_m']*1000:.3f} | {selected} |")
    save('README.md', readme+'\n'.join(table)+'\n\nSelected-peak translations are not all-frame SAT maxima. See each evaluation JSON for failed conditions, exact commands and private log/replay paths with hashes.\n')
    # Preserve the existing remote root docs. These parent files were read back
    # exactly at c9386cf;publication must recheck its expected branch head.
    block = ('# B07 milestone06: five additional actual evaluations\n\n'
        'Full50-ID four-step goal remains active. This snapshot has9published '
        'deliveries plus5verified records pending milestone publication/writeback. '
        'Task PASS count: '+str(summary['task_pass_count'])+'/50. '
        'See reports/v2d_tasks/b07_delivery_20261109/milestone06 for commands, '
        'per-ID outcomes,evidence hashes and material physics/persona limitations.\n\n---\n\n')
    for name in ['README.md', 'START_HERE.md']:
        (files/name).write_text(block+(parent/name).read_text())
    manifest_rows = [dict(path=str(path.relative_to(files)), sha256=sha(path), size=path.stat().st_size)
                     for path in sorted(files.rglob('*')) if path.is_file()]
    (destination/'publication_manifest.json').write_text(json.dumps(manifest_rows, indent=2)+'\n')
    return dict(files=len(manifest_rows), bytes=sum(row['size'] for row in manifest_rows),
                publication='NOT_PERFORMED', assignment='NOT_PERFORMED')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['workspace', 'stage', 'destination']:
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(package(args.workspace.resolve(), args.stage.resolve(), args.destination.resolve())))
