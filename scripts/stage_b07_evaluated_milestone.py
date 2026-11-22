"""Stage a complete declared set of verified B07 records without closing delivery.

The manifest names parent registry/matrix, expected IDs and each record/interface.
Every record is rebuilt from its original inputs before any output is written.
No inference, simulation, push or assignment writeback is performed.
"""
import argparse
import copy
import json
from pathlib import Path

from build_b07_evaluation_record import build, read, sha


def prepare(manifest):
    config = read(manifest)
    expected = config['expected_ids']
    items = config['records']
    if (not expected or len(set(expected)) != len(expected)
            or sorted(row['id'] for row in items) != sorted(expected)):
        raise ValueError('The complete declared milestone ID set is required')
    registry = read(Path(config['parent_registry']))
    matrix = read(Path(config['parent_matrix']))
    if sorted(row['id'] for row in matrix) != registry['clip_ids']:
        raise ValueError('Parent matrix and registry scopes differ')
    verified = []
    for item in items:
        path, interface = Path(item['record']), Path(item['interface'])
        record = read(path)
        rebuilt = build(path.parent, interface, Path(item['worker_status']),
                        Path(item.get('pipeline', config['pipeline'])))
        if (record != rebuilt or record['id'] != item['id']
                or not record['local_evidence_ready'] or record['delivery_complete']):
            raise ValueError('Record is stale, incomplete or already closed:'+str(item['id']))
        if (record['Task'] not in ('PASS', 'FAIL')
                or record['Persona'] not in ('PASS', 'FAIL', 'UNVERIFIED')
                or record['PhysicalQuality'] not in ('PASS', 'FAIL')):
            raise ValueError('Essential task/physical assessment is incomplete:'+str(item['id']))
        verified.append((item, record, read(interface)))
    return config, registry, matrix, verified


def stage(manifest, output):
    config, registry, matrix, verified = prepare(manifest)
    if output.exists():
        raise ValueError('Output already exists;inspect retained stage')
    output.mkdir(parents=True)
    specs = output/'interfaces'
    specs.mkdir()
    rows = {row['id']: copy.deepcopy(row) for row in matrix}
    interfaces = {row['clip_id']: copy.deepcopy(row) for row in registry['interfaces']}
    for item, record, candidate in verified:
        number = item['id']
        case = Path(item['record']).parent
        episode = read(Path(record['episode']))
        actuators = read(case/'actuators.json')
        spec = copy.deepcopy(candidate)
        spec.update(commands=record['commands'],
            interface_status='EXPLICIT_MEASURED_VARIANT_LOCALLY_VERIFIED_PUBLICATION_PENDING',
            task_status=record['Task'], task_success=record['Task'] == 'PASS',
            persona_status=record['Persona'], physical_quality=record['PhysicalQuality'],
            raw_frozen_checker_physical_quality=record['raw_frozen_checker_physical_quality'],
            astra_status=str(record['completed_model_turns'])+'_ACTUAL_MEDIUM_TURNS_LOCALLY_BOUND',
            scope='Verified evaluation with retained failures/uncertainties;publication pending')
        spec['evaluated_variant'] = dict(episode=record['episode'],
            episode_sha256=record['episode_sha256'], trace_sha256=record['trace_sha256'],
            source_scene_sha256=episode['source_scene_sha256'],
            driver_sha256=episode['driver_sha256'], max_decisions=episode['max_decisions'],
            horizon_s=episode['horizon_s'], local_record_sha256=sha(Path(item['record'])),
            hardware_inertia_validated=False)
        destination = specs/f'clip_{number}.json'
        destination.write_text(json.dumps(spec, ensure_ascii=False, indent=2)+'\n')
        interfaces[number] = dict(clip_id=number, path=str(destination.resolve()),
            status=spec['interface_status'], interface_sha256=sha(destination))
        row = rows[number]
        row.update(Task=record['Task'], Persona=record['Persona'],
            PhysicalQuality=record['PhysicalQuality'],
            raw_frozen_checker_physical_quality=record['raw_frozen_checker_physical_quality'],
            task_failed_checks=record['task_failed_checks'],
            physical_failed_checks=record['physical_failed_checks'], commands=record['commands'],
            durable_episode=record['episode'], durable_episode_sha256=record['episode_sha256'],
            durable_replay=read(case/'replay_audit.json')['video'],
            evaluated_interface=str(destination.resolve()),
            astra_local_receipt_binding='VERIFIED',
            current_declared_source_scene_binding='VERIFIED_EXPLICIT_EVALUATED_NATIVE_VARIANT',
            replay_full_decode='PASS', replay_sample_review='6_SAMPLED_FRAMES_ACTUALLY_INSPECTED',
            local_record=str(Path(item['record']).resolve()),
            local_record_sha256=sha(Path(item['record'])),
            world_geometry_report=str(case/'world_geometry.json'),
            actuator_audit_report=str(case/'actuators.json'),
            replay_audit_report=str(case/'replay_audit.json'),
            visual_review_sheet=str(case/'review6_samples.jpg'),
            speed_cap_excess_max_rad_s=actuators['maximum_velocity_excess_rad_s'],
            joint_limit_excess_max_rad=episode['metrics']['maximum_joint_limit_violation_rad'],
            engineering_evidence='Actual'+str(record['completed_model_turns'])+
                ' Medium turns;frozen score exact;all'+str(record['frame_count'])+
                ' recorded frames audited;replay decoded and6actual frames inspected',
            engineering_route='EXPLICIT_REPAIRED_VARIANT_WITH_RETAINED_TASK_AND_CONTACT_LIMITS',
            stdout_log=str(Path(item['worker_status']).parent/'engine.log'),
            failure_attribution='MEASURED_TASK_AND_PHYSICAL_OUTCOMES;MODEL_CONTROLLER_CONTACT_CAUSALITY_NOT_FULLY_ISOLATED',
            delivery_complete=False, local_evidence_ready=True,
            pr_and_assignment_coverage='PENDING_COMPLETE_MILESTONE',
            evaluation_bundle_status='LOCAL_EVIDENCE_READY_PUBLICATION_AND_ASSIGNMENT_PENDING')
        row.pop('publication_commit', None)
        row.pop('assignment_writeback_receipt', None)
        if 'first_failure_events_s' in row:
            row['historical_pre_repair_first_failure_events_s'] = row.pop('first_failure_events_s')
        row.pop('settled_initialization_breaches', None)
        row.pop('peak_minimum_translation_report', None)
        if (case/'peak_depth_validation.json').is_file():
            row['peak_minimum_translation_report'] = str(case/'peak_depth_validation.json')
    registry = copy.deepcopy(registry)
    # Historical counters do not describe this stage; replace them explicitly.
    for key in list(registry):
        if key.startswith('new_'):
            registry.pop(key)
    registry.update(interfaces=[interfaces[n] for n in sorted(interfaces)],
        attempt=output.name, parent_registry=config['parent_registry'],
        parent_registry_sha256=sha(Path(config['parent_registry'])),
        execution_evidence_ids=sorted(set(registry['execution_evidence_ids']) | set(config['expected_ids'])),
        scope='Complete declared milestone locally verified;no publication or assignment closure',
        new_model_calls_this_milestone=sum(record['completed_model_turns'] for _, record, _ in verified),
        new_recorded_model_physics_frames=sum(record['frame_count'] for _, record, _ in verified),
        staging_model_calls=0, staging_physics_steps=0)
    summary = dict(expected_ids=config['expected_ids'], staged_ids=[item['id'] for item, _, _ in verified],
        scope_ids=sorted(rows), delivered_count=sum(bool(row.get('delivery_complete')) for row in rows.values()),
        task_pass_count=sum(row['Task'] == 'PASS' for row in rows.values()),
        manifest_sha256=sha(manifest), generator_sha256=sha(Path(__file__)),
        publication='PENDING', assignment='PENDING', goal_complete=False)
    for name, value in [('registry.json', registry), ('per_id.private.json', list(rows.values())),
                        ('summary.json', summary)]:
        (output/name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(stage(args.manifest.resolve(), args.output.resolve())))
