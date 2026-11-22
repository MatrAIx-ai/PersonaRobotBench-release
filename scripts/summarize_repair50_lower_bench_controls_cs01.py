"""Bind free-object controls to measured states; no full/persona/Astra promotion."""
from pathlib import Path
import argparse,hashlib,json
from arctic_object_state_scoring import score_measurement

p=argparse.ArgumentParser();p.add_argument('--batches',type=Path,nargs='+',required=True)
p.add_argument('--standalone-controls',type=Path,nargs='*',default=[])
p.add_argument('--standalone-archives',type=Path)
p.add_argument('--output',type=Path,required=True);a=p.parse_args()
root=Path(__file__).resolve().parents[1];contracts=root/'outputs/repair50_20261019/arctic47_task_contracts_v2.json'
groups={};inputs=[]
for batch in a.batches:
    manifest=batch/'report.json'
    if not manifest.exists():continue
    info=json.loads(manifest.read_text());assert not info['source_motion_or_timestamps_changed']
    for item in info['samples']:
        control='source' if item['control']=='ORIGINAL_FRAME_MORPHOLOGY_REFERENCE' else 'held'
        inputs.append((item['id'],control,Path(item['measurement_report']),batch/(str(item['id'])+'_'+control+'_archive_receipt.json')))
for folder in a.standalone_controls:
    assert a.standalone_archives
    m=json.loads((folder/'report.json').read_text())
    control='source' if m['control']=='ORIGINAL_FRAME_MORPHOLOGY_REFERENCE' else 'held'
    inputs.append((m['id'],control,folder/'report.json',a.standalone_archives/(folder.name+'_receipt.json')))
for number,control,path,receipt in inputs:
    m=json.loads(path.read_text());assert m['id']==number
    expected='ORIGINAL_FRAME_MORPHOLOGY_REFERENCE' if control=='source' else 'HELD_INITIAL_HANDS'
    assert m['control']==expected
    assert 'passive_appliance_dock' not in m,'Fixed-fixture auxiliary results are excluded'
    assert m['secondary_stationary_support']['object_constraints']==0
    assert not m['original_source_motion_or_timestamps_modified']
    score=score_measurement(path,contracts)
    assert control not in groups.setdefault(number,{})
    saved=json.loads(receipt.read_text());archive=Path(saved['archive'])
    assert saved['all_members_readback_verified']
    archive_sha=saved.get('sha256',saved.get('archive_sha256'));assert archive_sha
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==archive_sha
    groups[number][control]=dict(measurement=m,score=score,
        measurement_report=str(path),measurement_report_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        archive_receipt=str(receipt),archive_sha256=archive_sha)
rows=[]
for number,controls in sorted(groups.items()):
    row=dict(id=number,evidence_link=f'https://personarobotbench.zhanghaichao.xyz/proxy/8765/status700.html#clip-{number}',
        owner='current Codex task 01a0f426-f5da-7f01-95c0-3c322cbe6f02',
        source_arrays_or_timestamps_modified=False,complete_task_acceptance=False,
        full_body_G1_verified=False,source_persona_success='NOT_VALIDATED',astra_validation='NOT_RUN',
        controls={c:{k:v for k,v in record.items() if k!='measurement'} for c,record in controls.items()},
        physical_pair_pass=False)
    if set(controls)=={'source','held'}:
        source=controls['source']['measurement'];held=controls['held']['measurement']
        keys=['input_motion_sha256','native_clock_sha256','driver_sha256','shared_object_asset_sha256',
              'measurement_schema','contact_observer_sha256','normal_force_selection','normal_force_aggregation','contact_sensor_shapes',
              'stationary_support','secondary_stationary_support','authored_table_mounted_riser','physical_parameters','initial_measured_object_state','source_finger_actuation','authored_passive_hinge_brake']
        mismatch=[key for key in keys if source.get(key)!=held.get(key)]
        row.update(physical_pair_complete=True,control_comparability_mismatches=mismatch,
            physical_pair_pass=not mismatch and controls['source']['score']['task_outcome']=='PASS' and controls['held']['score']['task_outcome']=='FAIL')
    else:row['physical_pair_complete']=False
    rows.append(row)
report=dict(status='MEASURED_FREE_OBJECT_LOWER_BENCH_CHECKPOINT',samples=rows,
    completed_pairs=sum(r['physical_pair_complete'] for r in rows),
    comparable_positive_and_negative_pairs_passed=sum(r['physical_pair_pass'] for r in rows),
    source_positive_metric_passes=sum(r['controls'].get('source',{}).get('score',{}).get('task_outcome')=='PASS' for r in rows),
    source_arrays_or_timestamps_modified=False,complete_task_acceptance=False,actual_astra_runs=0,
    interpretation='Authored lower-workbench scene repair with freely movable original objects and unchanged native hand references. Physical component controls only; full G1, task-semantic and source-persona validation still required.')
pending=a.output.with_suffix('.pending.json');pending.write_text(json.dumps(report,indent=2));pending.replace(a.output)
print(json.dumps({k:v for k,v in report.items() if k!='samples'}))
