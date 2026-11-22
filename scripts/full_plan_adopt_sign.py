"""Adopt one distinct reviewed and audited physical signing episode."""
import argparse,json,hashlib,subprocess
from pathlib import Path
import numpy as np
from full_plan_state import BASE,ROOT,record,write

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--id',type=int,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--contract',type=Path,required=True);p.add_argument('--gate',type=Path,required=True);p.add_argument('--body-guard',type=Path,required=True);p.add_argument('--physical-control-gate',type=Path,required=True);a=p.parse_args();run=a.run.resolve();physical=run/'job/evidence';replay=run/'job/evidence_review_attempt01';result=read(run/'semantic_result/result.json');protocol=read(run/'protocol.json');audit=read(run/'inference_audit.json');v=read(physical/'verification.json');trace=read(physical/'trace.json');review=read(replay/'visual_review.json');render=read(replay/'render_verification.json');c=read(a.contract)
 from signing_guard_evidence_v1 import validate as validate_body_guard
 validate_body_guard(a.body_guard,physical)
 from signing_guard_evidence_v1 import validate_class
 validate_class(a.physical_control_gate,a.gate)
 assert result.get('authored_task_success',result.get('scoped_lexical_task_success')) in ['PASS','PASS*']
 assert protocol['clip']==v['clip']==audit['clip']==a.id and v['status']=='EXECUTED' and v['pose_updates_after_reset']==0 and audit['status']=='PASS_INFERENCE_AND_ACTION_PROVENANCE';assert audit['model_calls']<=2 and audit['executed_actions']<=12 and v['simulated_seconds']<=20.00001
 for path,h in protocol['source_files'].items():assert sha(run/'job'/path)==h
 assert protocol['semantic_contract_sha256']==sha(a.contract) and protocol['semantic_controls_sha256']==sha(a.gate);assert result['checker_sha256']==c['checker_sha256'] and v['implementation_sha256']==c['driver_sha256']
 assert result['trace_sha256']==render['trace_sha256']==sha(physical/'trace.json') and result['verification_sha256']==render['verification_sha256']==sha(physical/'verification.json');assert render['video_sha256']==sha(replay/'replay.mp4') and render['max_link_translation_readback_error_m']<1e-6
 assert all(np.isfinite(f['joint_positions_rad']).all() and np.isfinite(f['link_positions_m']).all() and np.isfinite(f['link_quaternions_wxyz']).all() for f in trace)
 assert all(e['result']['status']=='success' for e in read(physical/'autonomous_events.json'));assert review['viewed']
 for path,h in review['images'].items():assert sha(ROOT/path)==h
 frames=int(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames','-of','default=nw=1:nk=1',str(replay/'replay.mp4')]));assert frames==len(trace)==render['frames']
 row=next(r for r in read(ROOT/'motion_player/index.json')['samples'] if r['number']==a.id);assert row==protocol['source_sample'];folder=BASE/'cases'/str(a.id);folder.mkdir(parents=True,exist_ok=True)
 write(folder/'source_mapping.json',dict(id=a.id,index_row=row,index_sha256=sha(ROOT/'motion_player/index.json'),query_arrays_used=False,source_fidelity='NOT_VALIDATED',source_persona='N/A'))
 write(folder/'case_review.json',dict(id=a.id,state='TASK_PASS_REVIEW_READY',task_success='PASS*',criterion=c['version'],scope=c['sufficiency'],configuration=v['scope'],model=protocol['model'],effort=protocol['effort'],calls=audit['model_calls'],actions=audit['executed_actions'],frames=frames,metrics=result['metrics'],source_persona='N/A',source_fidelity='NOT_VALIDATED',formal_done=False,actual_distinct_episode=str(run)))
 artifacts=dict(case_review=folder/'case_review.json',source_mapping=folder/'source_mapping.json',task_result=run/'semantic_result/result.json',inference_audit=run/'inference_audit.json',physical_verification=physical/'verification.json',visual_review=replay/'visual_review.json',protocol=run/'protocol.json',replay=replay/'replay.mp4',class_contract=a.contract.resolve(),class_control_gate=a.gate.resolve(),body_guard=a.body_guard.resolve(),class_physical_control_gate=a.physical_control_gate.resolve())
 record(a.id,state='TASK_PASS_REVIEW_READY',task_success='PASS*',source_persona='N/A',source_fidelity='NOT_VALIDATED',internal_todo=[],artifacts={k:str(v) for k,v in artifacts.items()},sha256={k:sha(v) for k,v in artifacts.items()})
if __name__=='__main__':main()
