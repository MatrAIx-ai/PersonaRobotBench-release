"""Close one actually executed, audited and reviewed signing model failure (generalises close203_failure.py).

Requires: executed episode for this exact ID, PASS inference/action provenance, frozen contract and
control-gate bindings in the protocol, frozen checker result FAIL, bound body guard, bound
saved-state render, matching dense frame counts, and the coordinator's actual image observation.
Writes the near visual review, failure_diagnosis.json, per-ID case files and the ledger record.
"""
import argparse,hashlib,json,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
ROOT=Path('/home/yixuan41/prb-B12-20261019');sys.path.insert(0,str(ROOT/'scripts'))
from full_plan_state import BASE,write,record
from signing_guard_evidence_v1 import validate_class
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_text())
def frames(video):return int(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames','-of','default=nw=1:nk=1',str(video)]))
def main():
 p=argparse.ArgumentParser()
 for name in ['--run','--contract','--gate','--physical-gate','--diagnosis']:p.add_argument(name,type=Path,required=True)
 p.add_argument('--id',type=int,required=True);p.add_argument('--observation',required=True);p.add_argument('--state',default='TASK_FAIL_DIAGNOSED',choices=['TASK_FAIL_DIAGNOSED','FAIL_REPAIR_PENDING']);a=p.parse_args()
 run=a.run.resolve();raw=run/'job/evidence';near=run/'job/evidence_review_attempt01'
 v=read(raw/'verification.json');audit=read(run/'inference_audit.json');protocol=read(run/'protocol.json');trace=read(raw/'trace.json');rv=read(near/'render_verification.json');result=read(run/'semantic_result/result.json');c=read(a.contract);d=read(a.diagnosis)
 assert v['status']=='EXECUTED' and v['pose_updates_after_reset']==0 and v['clip']==audit['clip']==protocol['clip']==a.id
 assert audit['status']=='PASS_INFERENCE_AND_ACTION_PROVENANCE' and audit['model_calls']<=2 and protocol['model']=='gpt-6-astra' and protocol['effort']=='medium'
 assert protocol['semantic_contract_sha256']==sha(a.contract) and protocol['semantic_controls_sha256']==sha(a.gate)
 assert result['checker_sha256']==c['checker_sha256'] and result['version']==c['version'] and v['implementation_sha256']==c['driver_sha256']
 for k,h in protocol['source_files'].items():assert sha(run/'job'/k)==h,k
 for k,h in audit.get('evidence_sha256',{}).items():assert sha(k)==h,k
 validate_class(a.physical_gate,a.gate)
 guard=read(run/'actual_collider_guard/result.json');assert guard['trace_sha256']==sha(raw/'trace.json') and guard['verification_sha256']==sha(raw/'verification.json')
 semantic=result['authored_task_success'];assert semantic=='FAIL' or (semantic in ['PASS','PASS*'] and not guard['passed']),'not a measured failure'
 assert rv['trace_sha256']==sha(raw/'trace.json') and rv['verification_sha256']==sha(raw/'verification.json') and rv['video_sha256']==sha(near/'replay.mp4') and rv['max_link_translation_readback_error_m']<1e-6
 n=len(trace)
 for video in [raw/'replay.mp4',near/'replay.mp4']:assert frames(video)==n==rv['frames']
 assert all(all(np.isfinite(f[k]).all() for k in ['joint_positions_rad','link_positions_m','link_quaternions_wxyz']) for f in trace)
 images=[x for x in [near/'review_sheet.png',run/'raw_review/sheet.png'] if x.exists()];assert images
 now=datetime.now(timezone.utc).isoformat()
 write(near/'visual_review.json',dict(viewed=True,reviewer='Claude Code coordinator actual image view (Read tool)',images={str(x):sha(x) for x in images},observations=a.observation,uncertainty='Sparse frames; failed measured terms come from the frozen checker on dense actual collider/landmark states, not certified from images. No native recognition or source-persona certification.',trace_sha256=sha(raw/'trace.json'),render_verification_sha256=sha(near/'render_verification.json'),utc=now))
 failed=[k for k,x in result['terms'].items() if not x]+([] if guard['passed'] else ['whole_episode_hand_body_nonpenetration (common guard)'])
 diag=dict(state=a.state,actual_task_success='FAIL',failed_terms=failed,cause=d['cause'],model_calls=audit['model_calls'],executed_actions=audit['executed_actions'],physical_guard=guard['status'],max_intersection_inradius_m=guard.get('max_intersection_inradius_m'),metrics=d.get('metrics',{}),assessed_repairs=d['assessed_repairs'],visual_review=str(near/'visual_review.json'),remaining_internal_defect_found=d.get('remaining_internal_defect_found',False),status=a.state,disposition=a.state,remaining=d.get('remaining',[]),utc=now)
 bind=[run/'inference_audit.json',run/'semantic_result/result.json',run/'semantic_assessment_binding.json',run/'actual_collider_guard/result.json',run/'job/public_goal.json',run/'protocol.json',a.diagnosis]+[Path(x) for x in d.get('evidence',[])]
 diag['bindings']={str(x):sha(x) for x in bind};write(run/'failure_diagnosis.json',diag)
 case=BASE/'cases'/str(a.id);case.mkdir(parents=True,exist_ok=True);row=next(x for x in read(ROOT/'motion_player/index.json')['samples'] if x['number']==a.id);assert row==protocol['source_sample']
 write(case/'source_mapping.json',dict(id=a.id,index_row=row,index_sha256=sha(ROOT/'motion_player/index.json'),query_arrays_used=False,source_persona='N/A',source_fidelity='NOT_VALIDATED'))
 write(case/'case_review.json',dict(id=a.id,state=a.state,task_success='FAIL',criterion=c['version'],model='gpt-6-astra',effort='medium',calls=audit['model_calls'],action_events=audit['executed_actions'],frames=n,scope=protocol['scope'],source_persona='N/A',source_fidelity='NOT_VALIDATED',formal_done=False,actual_distinct_episode=str(run),failed_terms=failed,assessed_repairs=d['assessed_repairs'],metrics=diag['metrics']))
 artifacts=dict(case_review=case/'case_review.json',source_mapping=case/'source_mapping.json',failure_diagnosis=run/'failure_diagnosis.json',task_result=run/'semantic_result/result.json',semantic_assessment=run/'semantic_assessment_binding.json',inference_audit=run/'inference_audit.json',physical_verification=raw/'verification.json',protocol=run/'protocol.json',class_contract=a.contract.resolve(),class_control_gate=a.gate.resolve(),class_physical_control_gate=a.physical_gate.resolve(),body_guard=run/'actual_collider_guard/result.json',visual_review=near/'visual_review.json',replay=near/'replay.mp4',render_verification=near/'render_verification.json',measured_components=a.diagnosis.resolve())
 fields=dict(state=a.state,task_success='FAIL',source_persona='N/A',source_fidelity='NOT_VALIDATED',assessed_repairs=d['assessed_repairs'],artifacts={k:str(x) for k,x in artifacts.items()},sha256={k:sha(x) for k,x in artifacts.items()})
 fields['internal_todo']=[] if a.state=='TASK_FAIL_DIAGNOSED' else d.get('remaining',['repair pending'])
 record(a.id,**fields);print(a.id,a.state,failed)
if __name__=='__main__':main()
