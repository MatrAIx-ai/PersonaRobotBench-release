"""Copy six archived G1 wrist channels for a strict original29 control.

This adapter only lets existing tooling read the archive unchanged. It is not
a new wrist inference, generated motion or an edited source trajectory.
"""
from pathlib import Path
import argparse,hashlib,json
from fit_sports_initial_contact import source_for
from inferred_wrist_adapter import NAMES,load_adapter,reference_similarity
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
rows=[]
for number in (605,606,607):
    source,path,digest=source_for(number);names=list(source['joint_names']);times=source['target_times_seconds']
    values={n:source['joint_positions_rad'][:,names.index(n)].tolist() for n in NAMES}
    record=dict(schema='inferred-g1-wrists-native-times-v1',number=number,observed=False,source_motion_sha256=digest,
        original_timestamp_sha256=hashlib.sha256(times.tobytes()).hexdigest(),times_seconds=times.tolist(),wrist_positions_rad=values,
        reference_kind='ARCHIVED_G1_WRISTS_EXACT',provenance='Exact six-channel passthrough from archived G1 mapping; no hand orientation completion, source edits or task goals')
    out=a.output/str(number);out.mkdir();f=out/'wrist_adapter.json';f.write_text(json.dumps(record,indent=2))
    refs,_=load_adapter(f,source,digest,number);similarity=reference_similarity(source,refs)
    assert similarity['all29_joint_rmse_rad']==0 and similarity['nonwrist_max_error_rad']==0
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    report=dict(number=number,status='EXACT_ARCHIVED_WRIST_PASSTHROUGH_NOT_PHYSICAL_ACCEPTANCE',source_motion_sha256=digest,source_clock_sha256=record['original_timestamp_sha256'],native_keys=len(times),source_arrays_or_timestamps_modified=False,similarity=similarity,adapter_sha256=hashlib.sha256(f.read_bytes()).hexdigest())
    (out/'report.json').write_text(json.dumps(report,indent=2));rows.append(report)
(a.output/'report.json').write_text(json.dumps(dict(status='DERIVED_EXACT_ARCHIVED_CHANNEL_CONTROLS',samples=rows),indent=2));print(json.dumps(rows),flush=True)
