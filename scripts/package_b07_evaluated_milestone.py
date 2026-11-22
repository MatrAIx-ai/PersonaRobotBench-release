"""Export a complete declared B07 milestone without publishing or closing delivery.

Uses explicit parent snapshots and reviewed records. Raw source data,profiles,
videos and model events stay private. No inference or simulation is performed.
"""
import argparse
import ast
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

from audit_b07_persona_gaps import audit as audit_persona
from audit_b07_actual_attempt_inventory import audit as audit_attempts, public_summary as attempt_summary
from stage_b07_evaluated_milestone import prepare, read, sha


def verified_additional_code(workspace, entries):
    """Snapshot explicitly reviewed code bytes, without exporting private data."""
    result, seen = [], set()
    for entry in entries:
        relative = Path(entry['path'])
        if relative.is_absolute() or '..' in relative.parts or relative.suffix != '.py':
            raise ValueError('Additional export must be repository-relative Python code')
        source = (workspace/relative).resolve(strict=True)
        if not source.is_relative_to(workspace.resolve()) or relative in seen:
            raise ValueError('Duplicate or outside-workspace additional code')
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise ValueError('Additional reviewed code changed: '+str(relative))
        ast.parse(data)
        seen.add(relative)
        result.append((relative, data))
    return result


def verified_actual_attempt_inventory(config, verified, expected):
    """Account for completed retained attempts as well as selected final runs."""
    if not config.get('actual_attempt_manifest'):
        if config.get('require_actual_attempt_inventory'):
            raise ValueError('The full actual-attempt inventory is required before publication')
        return None
    manifest_path = Path(config['actual_attempt_manifest'])
    report_path = Path(config['actual_attempt_report'])
    if (sha(manifest_path) != config['actual_attempt_manifest_sha256']
            or sha(report_path) != config['actual_attempt_report_sha256']):
        raise ValueError('Explicit actual-attempt inventory fingerprint changed')
    manifest, retained = read(manifest_path), read(report_path)
    fresh = audit_attempts(manifest['entries'])
    if (retained.get('publication_counts_ready') is not True
            or attempt_summary(fresh) != attempt_summary(retained)):
        raise ValueError('Actual-attempt inventory does not recompute exactly')
    selected = {row['id']: row for row in fresh['attempts'] if row['selected_final']}
    if set(selected) != set(expected) or any(row['id'] not in expected for row in fresh['attempts']):
        raise ValueError('Actual-attempt inventory has a different milestone ID scope')
    for item, record, _ in verified:
        row = selected[item['id']]
        if (row['hash']['episode_sha256'] != record['episode_sha256']
                or row['hash']['trace_sha256'] != record['trace_sha256']
                or row['actual_calls'] != record['completed_model_turns']
                or row['recorded_physics_frames'] != record['frame_count']):
            raise ValueError('Selected actual attempt differs from the final evaluation record')
    return attempt_summary(fresh)


def public_scene_interface_scope_summary(report, verification, report_sha256, verification_sha256):
    """Validate a frozen CPU audit and project only counts, IDs, hashes and limits."""
    expected_ids = set(range(454, 501)) | {605, 606, 607}
    if (report.get('schema') != 'b07_scene_interface_scope_audit.v1'
            or report.get('status') != 'READ_ONLY_SCOPE_AUDIT_NOT_PHYSICAL_OR_HARDWARE_ACCEPTANCE'
            or verification.get('schema') != 'b07_scope_audit_independent_receipt.v1'
            or verification.get('status') != 'VERIFIED_CPU_SCOPE_WITH_EXPLICIT_ASSUMPTIONS_NOT_PHYSICAL_PASS'
            or verification.get('report_sha256') != report_sha256
            or verification.get('auditor_sha256') != report['source_snapshot']['sha256']):
        raise ValueError('Scope audit/independent receipt identity differs')
    ids = [row['id'] for row in report['per_id']]
    scope = report['scope']
    if (len(ids) != 50 or set(ids) != expected_ids
            or verification.get('all_50_ids_unique') is not True
            or sum(row.get('scope') == 'DELIVERED_MATRIX12' for row in report['per_id']) != 26
            or sum(row.get('scope') == 'PREPARED_FUTURE24_NOT_ACCEPTED' for row in report['per_id']) != 24
            or scope != dict(delivered_matrix12=26, prepared_future=24, models=0,
                            simulation_steps=0, SDK_imported=False, source_or_scene_modified=False)
            or verification.get('delivered') != 26 or verification.get('future_prepared') != 24
            or verification.get('rehash_checks') != 652 or verification.get('unique_rehashed_paths') != 207
            or verification.get('simulation_steps') != 0 or verification.get('model_calls') != 0):
        raise ValueError('Historical matrix12 scope/CPU evidence differs')
    failure_keys = ['delivered_episode_hash_failures', 'source_handoff_hash_failures',
        'scene_hash_failures', 'driver_hash_failures', 'runtime_asset_hash_failures',
        'build_output_hash_failures', 'missing_resolved_asset_files', 'command_pin_failures',
        'future_mutable_source_index_mismatches', 'robot_geometry_mismatch_scenes',
        'robot_structure_exceptions', 'build_input_hash_failures', 'CAD_geometry_mismatch_scenes']
    if any(report['summary'].get(key) != [] for key in failure_keys):
        raise ValueError('Scope hash/geometry/structure/CAD audit has failures')
    if report['summary']['ids_checked'] != 50 or report['summary']['unique_scenes'] != 9:
        raise ValueError('Scope summary count differs')
    vendor = report['vendor_selected_composition']
    if (vendor['selected_variants'] != dict(left_hand='ThreeFinger', right_hand='ThreeFinger',
            Physics='PhysX', Sensor='None', Thor='None')
            or vendor['geometry_entries'] != 101 or len(vendor['composed_dependency_layers']) != 18):
        raise ValueError('Selected vendor composition differs')
    scenes, covered, structure = [], [], []
    by_id = {row['id']: row for row in report['per_id']}
    for audit in report['scene_audits'].values():
        robot, scene_ids = audit['robot'], audit['ids']
        covered.extend(scene_ids)
        if (robot['actuated_count'] != 43 or robot['body_joint_count'] != 29
                or robot['left_hand_count'] != 7 or robot['right_hand_count'] != 7
                or robot['mesh_count'] != 87 or len(robot['rigid_body_paths']) != 46
                or robot['vendor_geometry_and_topology_equal'] is not True
                or robot['vendor_geometry_mismatch_paths'] != []
                or robot['world_anchor_joints'] != []
                or robot['rigid_kinematic_true'] != []
                or robot['gravity_disabled_true'] != []
                or robot['geometry_signature'] != vendor['geometry_signature']
                or any(by_id[i]['scene']['sha256'] != audit['scene']['sha256'] for i in scene_ids)):
            raise ValueError('Per-scene G1 geometry/ID binding differs')
        if 457 in scene_ids:
            grip_faces = {row['path'].rsplit('/', 1)[-1] for row in
                audit['nonrobot_collision_primitives'] if row['type'] == 'Cube'}
            if not {'G1GripFaceLeft', 'G1GripFaceRight'} <= grip_faces:
                raise ValueError('ID457 authored grip-face evidence differs')
        comparisons = audit['source_CAD_geometry_comparison']
        if comparisons and audit['authored_adaptation']['policy_camera'].get('calibration') != (
                'authored approximate; image and frustum verification pending'):
            raise ValueError('ARCTIC authored torso camera scope differs')
        if len(comparisons) not in (0, 2) or any(
                row['byte_equal_geometry_and_topology'] is not True for row in comparisons):
            raise ValueError('ARCTIC CAD comparison differs')
        scenes.append(dict(ids=scene_ids, scene_sha256=audit['scene']['sha256'],
            source_CAD_geometry_topology_sha256=[row['geometry_topology_sha256'] for row in comparisons]))
        structure.append(dict(ids=scene_ids, scene_sha256=audit['scene']['sha256'],
            named_robot_joint_set='29body+7left+7right_EXACT', geometry_meshes=87, rigid_bodies=46))
    if (len(scenes) != 9 or len(covered) != 50 or set(covered) != expected_ids
            or structure != verification['scene_joint_structure_checks']
            or sum(bool(row['source_CAD_geometry_topology_sha256']) for row in scenes) != 7
            or any(value != ['OmniPBR.mdl'] for value in
                   report['summary']['unresolved_dependency_scenes'].values())
            or len(report['summary']['unresolved_dependency_scenes']) != 9):
        raise ValueError('Scene/receipt/CAD/dependency scope differs')
    def reject_failed_bindings(value):
        if isinstance(value, dict):
            if value.get('exists') is False or value.get('hash_matches') is False:
                raise ValueError('Scope audit contains missing or hash-mismatched evidence')
            for key, item in value.items():
                if (key == 'sha256' or key.endswith('_sha256')) and isinstance(item, str):
                    if len(item) != 64 or any(ch not in '0123456789abcdef' for ch in item):
                        raise ValueError('Scope audit contains malformed evidence hash')
                reject_failed_bindings(item)
        elif isinstance(value, list):
            for item in value:
                reject_failed_bindings(item)
    reject_failed_bindings(report)
    reject_failed_bindings(verification)
    return dict(schema='b07_public_scene_interface_scope_summary.v1',
        snapshot='HISTORICAL_MATRIX12_26_DELIVERED_24_PREPARED_CPU_SCOPE_ONLY',
        private_report_sha256=report_sha256, independent_receipt_sha256=verification_sha256,
        auditor_sha256=verification['auditor_sha256'],
        independent_verifier_sha256=verification['verification_source_sha256'],
        scope_ids=sorted(expected_ids), delivered_snapshot_count=26, prepared_snapshot_count=24,
        unique_scene_count=9, rehash_check_count=652, unique_rehashed_file_count=207,
        actuated_joint_count=43, body_joint_count=29, left_hand_joint_count=7, right_hand_joint_count=7,
        vendor_mesh_count_per_scene=87, vendor_primitive_count_per_scene=14, rigid_body_count_per_scene=46,
        selected_vendor_dependency_count=18, vendor_geometry_topology_sha256=vendor['geometry_signature'],
        installed_OmniPBR_sha256=report['runtime_shader_dependency']['identified_SDK_shader']['sha256'],
        ARCTIC_CAD_scene_count=7, ARCTIC_CAD_part_count=14, scenes=scenes,
        failure_counts={key: 0 for key in failure_keys}, limitations=[
            'Historical matrix12 snapshot:26 delivered and24 prepared;later execution and final50-ID quality are not verified by this audit.',
            'Selected PhysX G1 uses ThreeFinger hands and Sensor=None/Thor=None;18 selected dependencies are present. Optional unselected sensor payloads are outside scope,not missing selected CAD.',
            'Shared family fixtures preserve CAD geometry but authored transforms and placement do not reproduce every captured query scene.',
            'Simulated friction,inertia,convex hulls,simplified collision primitives and hand armature are authored assumptions,not calibrated captured-object or hardware physics.',
            'ID457 adds authored rigid G1GripFaceLeft/Right grip faces;original CAD part mesh/topology equality does not establish equality of the complete simulated object or its mass with the captured object.',
            'Torso policy cameras use authored approximate calibration;complete request-by-request target and frustum visibility is not established. Sports virtual head-front cameras are benchmark mounts,not identified hardware calibration.',
            'Sports equipment is authored benchmark geometry;captured equipment CAD and captured user initial pose are not established.',
            'CPU identifies installed OmniPBR.mdl;actual renderer selection and appearance remain unverified.',
            'Geometry and interface scope do not establish TaskPASS,Persona qualification,PhysicalPASS or hardware fidelity.'])


def verified_scene_interface_scope(config):
    """Optional all-or-nothing hash pins; no private report/receipt is exported."""
    if 'scene_interface_scope' not in config:
        return None
    evidence = config['scene_interface_scope']
    required = {'summary', 'summary_sha256', 'report', 'report_sha256',
                'verification', 'verification_sha256'}
    if not isinstance(evidence, dict) or set(evidence) != required:
        raise ValueError('Complete explicit scene-interface scope pins required')
    values = {}
    for key in ['summary', 'report', 'verification']:
        data = Path(evidence[key]).read_bytes()
        if hashlib.sha256(data).hexdigest() != evidence[key+'_sha256']:
            raise ValueError('Reviewed scene-interface '+key+' changed')
        values[key] = json.loads(data)
    expected = public_scene_interface_scope_summary(values['report'], values['verification'],
        evidence['report_sha256'], evidence['verification_sha256'])
    if values['summary'] != expected:
        raise ValueError('Public scene-interface scope differs from strict whitelist projection')
    return expected


def package(config_path, destination):
    config = read(config_path)
    workspace, stage = Path(config['workspace']), Path(config['stage'])
    manifest = Path(config['evaluation_manifest'])
    parent, provenance = Path(config['parent_package']), Path(config['provenance_root'])
    number = config['milestone']
    if not isinstance(number, str) or len(number) != 2 or not number.isdigit():
        raise ValueError('Two-digit milestone identifier required')
    inputs, _, previous, verified = prepare(manifest)
    expected = inputs['expected_ids']
    summary, rows = read(stage/'summary.json'), read(stage/'per_id.private.json')
    prior_count = sum(bool(row.get('delivery_complete')) for row in previous)
    if (summary['manifest_sha256'] != sha(manifest) or summary['staged_ids'] != expected
            or summary['delivered_count'] != prior_count or len(rows) != 50):
        raise ValueError('Staged milestone scope/provenance differs')
    by_id = {row['id']: row for row in rows}
    if len(by_id) != 50 or set(by_id) != {row['id'] for row in previous}:
        raise ValueError('Incomplete or duplicated matrix scope')
    for row in previous:
        if row['id'] not in expected and by_id[row['id']] != row:
            raise ValueError('Unrelated parent row changed')
    for item, record, _ in verified:
        row = by_id[item['id']]
        if (row['local_record_sha256'] != sha(Path(item['record']))
                or row['durable_episode_sha256'] != record['episode_sha256']
                or row['delivery_complete'] is not False
                or any(row[key] != record[key] for key in ['Task', 'Persona', 'PhysicalQuality',
                    'task_failed_checks', 'physical_failed_checks', 'commands'])):
            raise ValueError('Staged row differs from rebuilt record')
    parent_manifest = {row['path']: row for row in read(parent/'publication_manifest.json')}
    for name in ['README.md', 'START_HERE.md']:
        if sha(parent/'files'/name) != parent_manifest[name]['sha256']:
            raise ValueError('Verified parent documentation changed')
    gaps_path = Path(config.get('persona_gap_audit', provenance/'persona_gap_audit.private.json'))
    gaps = read(gaps_path)
    ntu = workspace/'handoff/b07_20261108/reports/sports_review_20261109_01/ntu_independent_behavior_03.private.json'
    if audit_persona(workspace, ntu) != gaps:
        raise ValueError('Persona evidence changed;refresh its audit before packaging')
    inventory_path = provenance/'source_execution_index.private.json'
    inventory = read(inventory_path)
    if (len(inventory['rows']) != 50
            or any(sha(Path(row['local_source_record'])) != row['raw_source_sha256']
                   for row in inventory['rows'])):
        raise ValueError('Main released source hash inventory changed')
    additional_code = verified_additional_code(workspace, config.get('additional_code_files', []))
    actual_attempts = verified_actual_attempt_inventory(config, verified, expected)
    native_components = []
    by_selected = {item['id']: (item, record) for item, record, _ in verified}
    for evidence in config.get('native_component_audits', []):
        item, record = by_selected[evidence['id']]
        auditor, report = Path(evidence['auditor']), Path(evidence['report'])
        if sha(auditor) != evidence['auditor_sha256'] or sha(report) != evidence['report_sha256']:
            raise ValueError('Reviewed native component verifier/report changed')
        spec = importlib.util.spec_from_file_location('b07_public_native_verifier', auditor)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        fresh = module.audit(Path(record['episode']), Path(item['worker_status']))
        if (fresh != read(report) or fresh['episode_sha256'] != record['episode_sha256']
                or fresh['trace_sha256'] != record['trace_sha256']
                or fresh['complete_physical_acceptance'] is not False
                or fresh['actual_isolated_motor_torque_measured'] is not False):
            raise ValueError('Native component audit is stale or overclaims acceptance')
        native_components.append(fresh)
    persona_summary = None
    if config.get('persona_qualification_summary'):
        persona_summary = Path(config['persona_qualification_summary']).read_bytes()
        if hashlib.sha256(persona_summary).hexdigest() != config['persona_qualification_summary_sha256']:
            raise ValueError('Reviewed public persona summary changed')
        qualification = json.loads(persona_summary)
        if (qualification['schema'] != 'b07_public_persona_qualification_summary.v1'
                or qualification['scope_count'] != 50 or len(qualification['rows']) != 50
                or {row['id'] for row in qualification['rows']} != set(by_id)
                or qualification['strict_unique_independent_sources'] != gaps['unique_independent_raw_source_hashes_verified']
                or any(row['Persona'] != 'UNVERIFIED' or row['validated_persona_criteria_count'] != 0
                       for row in qualification['rows'])):
            raise ValueError('Public persona qualification scope/status differs')
    scene_scope = verified_scene_interface_scope(config)
    if destination.exists():
        raise ValueError('Existing package:inspect rather than overwrite')
    files = destination/'files'
    public = files/f'reports/v2d_tasks/b07_delivery_20261109/milestone{number}'
    public.mkdir(parents=True)

    def save(name, value):
        (public/name).write_text(value if isinstance(value, str) else
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')

    scripts = ['sample_b07_replay_review.py', 'build_b07_evaluation_record.py',
               'stage_b07_evaluated_milestone.py', 'audit_b07_persona_gaps.py',
               'package_b07_evaluated_milestone.py']
    (files/'scripts').mkdir()
    for name in scripts:
        source = workspace/'scripts'/name
        ast.parse(source.read_text())
        shutil.copy2(source, files/'scripts'/name)
    for relative, data in additional_code:
        target = files/relative
        if target.exists():
            raise ValueError('Additional export collides with base helper: '+str(relative))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    if persona_summary is not None:
        (public/'persona_qualification_summary.json').write_bytes(persona_summary)
    if scene_scope is not None:
        save('public_scene_interface_scope_summary.json', scene_scope)
    if actual_attempts is not None:
        save('actual_attempt_inventory.json', actual_attempts)
    if native_components:
        save('bounded_native_component_audits.json', native_components)
    shutil.copy2(Path(inputs['pipeline']), files/f'scripts/run_b07_milestone{number}_evaluations.py')
    pipelines = {}
    for item, record, _ in verified:
        source = Path(item.get('pipeline', inputs['pipeline']))
        digest = sha(source)
        if digest != record['command_provenance']['pipeline_sha256']:
            raise ValueError('Per-record frozen pipeline differs')
        if digest not in pipelines:
            relative = f'scripts/run_b07_milestone{number}_evaluations_{digest[:12]}.py'
            ast.parse(source.read_text())
            shutil.copy2(source, files/relative)
            pipelines[digest] = dict(public_path=relative, sha256=digest, ids=[])
        pipelines[digest]['ids'].append(item['id'])
    save('evaluation_pipeline_inventory.json', list(pipelines.values()))
    table = ['| ID | Calls | Task | Persona | Raw physical | Supplemental physical | Selected peak translation (mm) |',
             '|---|---:|---|---|---|---|---:|']
    for item, record, _ in verified:
        case = Path(item['record']).parent
        result = dict(record)
        result.pop('source_binding', None)
        result.pop('new_model_calls', None)
        result.pop('new_physics_steps', None)
        result['publication'] = result['assignment'] = 'PENDING_AT_SNAPSHOT'
        logs = {'engine': Path(item['worker_status']).parent/'engine.log',
                **{name: case/(name+'.log') for name in ['broker', 'score', 'world', 'replay']}}
        result['private_logs'] = {name: dict(path=str(path), sha256=sha(path)) for name, path in logs.items()}
        replay = read(case/'replay_audit.json')
        result['private_replay'] = {key: replay[key] for key in ['video', 'video_sha256',
            'render_receipt', 'render_receipt_sha256', 'resolution', 'decoded_frame_count', 'full_decode_returncode']}
        result['model_proof_scope'] = 'Local CLI/action/receipt/event bindings;not independent provider attestation'
        save(f"evaluation_{item['id']}.json", result)
        for source, prefix in [('actuators.json', 'actuators'), ('world_geometry.json', 'world'),
                               ('peak_depth_validation.json', 'peak_validation'),
                               ('contact_failure_diagnostic.private.json', 'contact_failure')]:
            if (case/source).exists():
                shutil.copy2(case/source, public/f"{prefix}_{item['id']}.json")
        shutil.copy2(Path(record['episode']).parent/'frozen_contract.json',
                     public/f"frozen_contract_{item['id']}.json")
        depth = record['largest_minimum_translation_among_selected_reported_peaks_m']
        selected = f'{depth*1000:.3f}' if depth is not None else 'No reference flag'
        table.append(f"| {item['id']} | {record['completed_model_turns']} | {record['Task']} | "
                     f"{record['Persona']} | {record['raw_frozen_checker_physical_quality']} | "
                     f"{record['PhysicalQuality']} | {selected} |")
    fields = ['id', 'owner', 'batch', 'family', 'Task', 'Persona', 'PhysicalQuality',
              'task_failed_checks', 'physical_failed_checks', 'persona_gap',
              'delivery_complete', 'evaluation_bundle_status']
    with (public/'per_id.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(row.get(key), ensure_ascii=False)
                if isinstance(row.get(key), list) else row.get(key) for key in fields})
    gap_fields = ['id', 'source_dataset', 'released_profile_attribute_count', 'declared_support_count',
                  'verified_independent_descriptor_count', 'constraint_count', 'Persona', 'missing_requirements']
    save('persona_specific_gaps.json', dict(private_report_sha256=sha(gaps_path), inputs=gaps['inputs'],
        independent_support_protocol=gaps['independent_support_protocol'],
        profile_bindings_verified=gaps['profile_and_memory_identity_bindings_verified'],
        independent_raw_source_hashes_verified=gaps['unique_independent_raw_source_hashes_verified'],
        rows=[dict({key: row[key] for key in gap_fields},
                   excluded_other_assigned_query_support_count=len(
                       row['excluded_other_assigned_query_support_ids'])) for row in gaps['rows']]))
    source_fields = ['id', 'benchmark_video_id', 'dataset_sequence_id', 'owner', 'batch',
                     'source_dataset', 'source_media_kind', 'local_workspace',
                     'local_source_directory', 'raw_source_sha256']
    save('source_inventory.json', dict(main_source_hashes_reverified=50,
        private_inventory_sha256=sha(inventory_path), media_kinds_note=inventory['media_kinds_note'],
        rows=[{key: row[key] for key in source_fields} for row in inventory['rows']]))
    selected_calls = sum(record['completed_model_turns'] for _, record, _ in verified)
    selected_frames = sum(record['frame_count'] for _, record, _ in verified)
    all_calls = actual_attempts['totals']['all_actual']['actual_calls'] if actual_attempts else selected_calls
    all_frames = actual_attempts['totals']['all_actual']['recorded_physics_frames'] if actual_attempts else selected_frames
    result = dict(schema='b07_public_milestone_snapshot.v1', milestone=number,
        expected_ids=expected, scope_ids=sorted(by_id), prior_published_delivery_count=prior_count,
        pending_delivery_count=len(expected), task_pass_count=sum(row['Task'] == 'PASS' for row in rows),
        actual_model_calls=all_calls, measured_model_frames=all_frames,
        selected_final_model_calls=selected_calls, selected_final_model_frames=selected_frames,
        retained_additional_model_calls=all_calls-selected_calls,
        retained_additional_model_frames=all_frames-selected_frames,
        publication_and_assignment='PENDING_AT_SNAPSHOT', goal_complete=False,
        raw_source_profiles_videos_and_events_exported=False, config_sha256=sha(config_path))
    save('summary.json', result)
    readme = (f'# B07 milestone{number}: actual evaluations for '+','.join(map(str, expected))+'\n\n'
        f'The full 50-ID goal remains active. This immutable snapshot has {prior_count} previously '
        f'closed deliveries and {len(expected)} reviewed records pending publication and assignment writeback. '
        'Final closure belongs in the PR and original assignment receipt. Task success,persona status,'
        'physical quality and evidence delivery are separate outcomes.\n\n'
        f'Actual attempts: {all_calls} model calls and {all_frames} recorded model frames, '
        f'including {selected_calls} calls/{selected_frames} frames in selected final evaluations. '
        'Additional retained attempts remain visible rather than being dropped when a necessary '
        'engineering revision replaces an incomplete evaluation. Engineering controls are counted separately.\n\n'
        'Every record is rebuilt from its frozen inputs before export. Validation covers actual '
        'model/action bindings,exact frozen-score recomputation,measured joint speed/range,all recorded world poses,'
        'full video decoding and six actually inspected video frames per ID. Full-motion manual '
        'inspection is not claimed. Raw checker status stays separate from supplemental geometry. '
        'Selected SAT peaks are not all-frame maxima or historical live collision caches. No source '
        'arrays,timestamps,frozen thresholds or default playback are changed. Model/controller/contact '
        'causality and hardware validity are not inferred from task failure.\n\n'
        'Per-ID JSON indexes private logs and replays with hashes. Execute argv is exact;score/replay '
        'argv is explicitly reconstructed. Reproduction requires the retained licensed assets and '
        'hash-pinned runtime snapshots. Raw assets,profiles,source trajectories,videos and model events '
        'remain private.\n\n'
        'Persona provenance is rechecked against the retained audit. Released facts are context,'
        'not preferences. All 50 assigned queries are excluded from source descriptors, including '
        'other NTU task queries. The strict inventory has '
        f'{gaps["unique_independent_raw_source_hashes_verified"]} unique hash-verified sources; '
        'historical broader raw-inventory verification does not prove strict independence. Partially '
        'tracked samples do not imply missing raw files,and tracking gaps are not bridged. Missing '
        'calibration,measured-feature adapters and consistency/violation controls remain explicit.\n\n')
    save('README.md', readme+'\n'.join(table)+'\n')
    block = (f'# B07 milestone{number}: {len(expected)} additional actual evaluations\n\n'
        f'Full 50-ID goal ACTIVE. Snapshot: {prior_count} published deliveries plus {len(expected)} '
        f'reviewed records pending closure. Task PASS {result["task_pass_count"]}/50. '
        f'See reports/v2d_tasks/b07_delivery_20261109/milestone{number} for outcomes and evidence.\n\n'
        f'Strict persona support excludes all50 assigned queries: '
        f'{gaps["unique_independent_raw_source_hashes_verified"]} unique sources are hash-verified. '
        'Historical broader raw-inventory verification uses a different admission scope. '
        'Measured geometry adapters and exploratory ranges do not establish validated persona '
        'preferences;missing behavioral qualifications remain UNVERIFIED.\n\n---\n\n')
    for name in ['README.md', 'START_HERE.md']:
        (files/name).write_bytes(block.encode()+(parent/'files'/name).read_bytes())
    entries = [dict(path=str(path.relative_to(files)), sha256=sha(path), size=path.stat().st_size)
               for path in sorted(files.rglob('*')) if path.is_file()]
    (destination/'publication_manifest.json').write_text(json.dumps(entries, indent=2)+'\n')
    return dict(files=len(entries), bytes=sum(row['size'] for row in entries),
                publication='NOT_PERFORMED', assignment='NOT_PERFORMED', **result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(package(args.config.resolve(), args.destination.resolve())))
