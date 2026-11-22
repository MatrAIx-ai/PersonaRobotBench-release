"""Predeclare grasp target/window from source proximity, never physics outcomes.

Existing stable_grasp template thresholds are copied unchanged. These authored
bindings still need semantic review; proximity is not physical-success evidence.
"""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
from robotic_grounding.retarget.data_logger import ManoSharpaData

p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
root=Path(__file__).resolve().parents[1];base=root/'outputs/repair50_20261019';a.output.mkdir(parents=True,exist_ok=False)
rows=[]
for number in (456,457,465):
    package=next((base/'native_replay47_v1').glob('shard_*/'+str(number)+'/input'))
    card=json.loads((package/'package_report.json').read_text());audit_path=Path(card['source_audit']);audit=json.loads(audit_path.read_text())
    assert audit['status']=='PASS_SOURCE_PRESERVATION_AND_MORPHOLOGY_FK'
    for f in audit['processed_files']:assert hashlib.sha256(Path(f['path']).read_bytes()).hexdigest()==f['sha256']
    seq=next(v for v in Path(audit['processed_files'][0]['path']).parents if v.name.startswith('sequence_id='))
    data=ManoSharpaData.from_parquet(str(seq.parent),filters=[('sequence_id','==','dataset_'+audit['sample_id'].replace('/','_'))])
    candidates=[];samples=int(np.ceil(.5*data.fps))+1
    for side in ('left','right'):
        count=(np.asarray(getattr(data,'mano_'+side+'_tips_distance'))<=.01).sum(axis=1)
        mask=count>=2
        for start in range(len(mask)-samples+1):
            if mask[start:start+samples].all():
                candidates.append((start,-int(count[start:start+samples].sum()),side,start+samples-1));break
    result=dict(id=number,sample_id=audit['sample_id'],status='SOURCE_PROXIMITY_WINDOW_NOT_FOUND',
        evidence_link=f'https://personarobotbench.zhanghaichao.xyz/proxy/8765/status700.html#clip-{number}',
        semantic_review='PENDING',source_contact_proximity_is_physical_success=False,
        source_window_selection='First continuous 0.5 s with at least two released MANO fingertip distances <=1 cm; choose earliest side, then larger contact count',
        physical_outcomes_or_rewards_used=False,source_arrays_or_timestamps_changed=False,
        source_audit_sha256=hashlib.sha256(audit_path.read_bytes()).hexdigest())
    if candidates:
        start,_,side,end=min(candidates);sid=audit['sample_id'];group=sid.split('/')[1].rsplit('_',1)[0]
        config_path=root/'success_check/configs/task_configs/arctic'/Path(sid+'.json')
        config=json.loads(config_path.read_text());assert config['sample']['sample_id']==sid and config['task_group_id']==group
        target=f'arctic/{sid}/whole-object--{side}-hand';parameters=config['target_rules'].pop('_unassigned')
        config['target_rules'][target]=parameters
        folder=a.output/str(number);folder.mkdir();(folder/'config.json').write_text(json.dumps(config,indent=2))
        result.update(status='SOURCE_WINDOW_AND_OBJECT_HAND_BINDING_CANDIDATE',hand=side,object_reference_part='bottom',
            logical_target=target,force_binding='Sum actual top/bottom contact magnitudes for the selected hand; relative pose uses actual bottom and selected palm',
            start_frame=start,end_frame=end,start_seconds=start/data.fps,end_seconds=end/data.fps,
            existing_config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),template_thresholds_modified=False,
            lifted_object_required=config['task_rules']['require_lift'])
        (folder/'binding.json').write_text(json.dumps(result,indent=2))
    rows.append(result);print(number,result['status'],result.get('hand'),result.get('start_seconds'),flush=True)
(a.output/'report.json').write_text(json.dumps(dict(status='COMPLETED_SOURCE_BINDING_PREPARATION',samples=rows,physical_task_success='NOT_VALIDATED'),indent=2))
