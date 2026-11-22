"""Aggregate completed measured trials without upgrading their acceptance scope."""
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import json

root = Path(__file__).resolve().parents[1]
base = root / 'outputs/repair50_20261019'
ram = Path('/dev/shm/robobench_repair50_20261019')
samples = []
for name in ['supported_contact_batch_v1_shard0', 'supported_contact_batch_v1_shard1',
             'refined_contact_batch_v1', 'small_support_contact_batch_v1']:
    report = json.loads((base / name / 'report.json').read_text())
    for row in report['samples']:
        assert row['process_exit_code'] == 0
        assert row['measurement_status'] == 'MEASURED_PHYSICAL_CONTACT_REPLAY'
        assert not row['complete_task_acceptance']
        assert Path(row['private_archive']).is_file()
        samples.append(row)
for control, suffix in [('ORIGINAL_FRAME_MORPHOLOGY_REFERENCE', 'source'),
                        ('HELD_INITIAL_HANDS', 'held')]:
    folder = ram / f'arctic458_exact_support_{suffix}_v2'
    measured = json.loads((folder / 'report.json').read_text())
    score = json.loads((folder / 'object_score_v2.json').read_text())
    assert measured['measurement_schema'] == 'arctic_physical_state_v3'
    samples.append(dict(id=458, control=control,
        evidence_link='https://personarobotbench.zhanghaichao.xyz/proxy/8765/status700.html#clip-458',
        measurement_report=str(folder / 'report.json'),
        authored_draft_task_outcome='PASS' if score['success'] else 'FAIL',
        complete_task_acceptance=False))
assert len(samples) == 94
assert Counter(x['id'] for x in samples) == Counter({n: 2 for n in range(454, 501)})
positive = [x for x in samples if x['control'] == 'ORIGINAL_FRAME_MORPHOLOGY_REFERENCE']
negative = [x for x in samples if x['control'] == 'HELD_INITIAL_HANDS']
clear = set()
for name in ['arctic47_support_survey_v1', 'arctic16_support_refinement_v1',
             'arctic5_small_support_refinement_v1']:
    survey = json.loads((base / name / 'report.json').read_text())
    assert not survey['source_motion_or_timestamps_changed']
    clear.update(x['id'] for x in survey['samples']
                 if x['status'] == 'CLEAR_ALL_FRAME_SUPPORT_CANDIDATE')
assert clear == set(range(454, 501))
report = dict(updated_utc=datetime.now(timezone.utc).isoformat(),
    scope='Native hand/object diagnostics only; no full-body G1 or source-persona success',
    measured_trials=len(samples), positive_trials=len(positive), held_negative_trials=len(negative),
    authored_draft_positive_passes=sum(x['authored_draft_task_outcome'] == 'PASS' for x in positive),
    authored_draft_held_negatives_rejected=sum(x['authored_draft_task_outcome'] == 'FAIL' for x in negative),
    native_hand_support_geometry_candidates=len(clear),
    full_body_g1_arctic_verified=0, astra_validation=0, end_to_end_completed=0,
    source_arrays_or_timestamps_modified=False, samples=samples)
path = base / 'arctic47_contact_evidence_checkpoint_v1.json'
path.write_text(json.dumps(report, indent=2))
print(json.dumps({k: v for k, v in report.items() if k != 'samples'}, indent=2))
