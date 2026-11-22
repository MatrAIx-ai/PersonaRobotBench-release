"""Close one real model episode whose model-requested action was rejected (FAIL_RUNTIME_ACTION).

Requires: verified receipts for the failed execution of this exact ID, frozen contract/gate
bindings in the protocol, unchanged job sources, the logged rejection of each failed event, a bound
saved-state render and the coordinator's actual image observation. No success is inferred.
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
 for name in ['--run','--contract','--gate','--physical-gate']:p.add_argument(name,type=Path,required=True)
 p.add_argument('--id',type=int,required=True);p.add_argument('--observation',required=True);p.add_argument('--extra-repair',action='append',default=[]);a=p.parse_args()
 run=a.run.resolve();raw=run/'job/evidence';near=run/'job/evidence_review_attempt01'
 v=read(raw/'verification.json');audit=read(run/'failed_inference_audit.json');protocol=read(run/'protocol.json');trace=read(raw/'trace.json');rv=read(near/'render_verification.json');c=read(a.contract);events=read(raw/'autonomous_events.json')
 assert v['status']=='FAIL' and v['clip']==audit['clip']==protocol['clip']==a.id and v['task_success']=='NOT_EVALUATED'
 assert audit['status']=='VERIFIED_RECEIPTS_FOR_FAILED_EXECUTION' and audit['model_calls']<=2 and protocol['model']=='gpt-6-astra' and protocol['effort']=='medium'
 assert protocol['semantic_contract_sha256']==sha(a.contract) and protocol['semantic_controls_sha256']==sha(a.gate) and v['implementation_sha256']==c['driver_sha256']
 for k,h in protocol['source_files'].items():assert sha(run/'job'/k)==h,k
 for k,h in audit.get('evidence_sha256',{}).items():assert sha(k)==h,k
 validate_class(a.physical_gate,a.gate)
 assert rv['trace_sha256']==sha(raw/'trace.json') and rv['video_sha256']==sha(near/'replay.mp4') and rv['max_link_translation_readback_error_m']<1e-6
 n=len(trace)
 for video in [raw/'replay.mp4',near/'replay.mp4']:assert frames(video)==n==rv['frames']
 assert all(all(np.isfinite(f[k]).all() for k in ['joint_positions_rad','link_positions_m','link_quaternions_wxyz']) for f in trace)
 failed=[dict(event=i,skill=e['action']['skill'],hand_goals=e['action'].get('hand_goals',[]),status=e['result']['status'],message=str(e['result'].get('error') or e['result'].get('reason') or e['result'])[:600]) for i,e in enumerate(events) if e['result']['status']!='success']
 assert failed,'no rejected action event'
 ok=[e for e in events if e['result']['status']=='success'];errs=[x for e in ok if e['result'].get('cartesian_resolution') for x in e['result']['cartesian_resolution']['readback'].values()]
 images=[x for x in [near/'review_sheet.png',run/'raw_review/sheet.png'] if x.exists()];assert images
 now=datetime.now(timezone.utc).isoformat()
 write(near/'visual_review.json',dict(viewed=True,reviewer='Claude Code coordinator actual image view (Read tool)',images={str(x):sha(x) for x in images},observations=a.observation,uncertainty='Replay shows only the accepted preparation; the rejected request never executed. No native recognition or source-persona certification.',trace_sha256=sha(raw/'trace.json'),render_verification_sha256=sha(near/'render_verification.json'),utc=now))
 repairs=[f"Accepted Cartesian moves tracked within unchanged bounds (max position error {max([x['position_error_widths'] for x in errs],default=0):.5f} widths, max axis error {max([x['axis_error'] for x in errs],default=0):.5f}); the failure is the bounded solver's logged rejection of a model-selected endpoint, with no clipping or partial execution.",
  'Class physical positive/confusion controls under the identical frozen driver demonstrate the authored form is expressible; no evidence that criteria or asset must be weakened.',
  'The tool description given to the model states that move_hand_pose rejects goals outside unchanged accuracy and offers probe_hand_pose for uncertain endpoints; the public packet is complete.',
  'Clipping goals, widening the .02 width/.03 axis limits, injecting class joint recipes or unbounded random retries are invalid acceptance repairs. No new concrete software defect identified; no global unreachability claim.']+a.extra_repair
 diag=dict(state='TASK_FAIL_DIAGNOSED',actual_task_success='FAIL_RUNTIME_ACTION',model='gpt-6-astra',reasoning_effort='medium',model_calls=audit['model_calls'],action_events=len(events),successful_physical_actions=len(ok),rejected_action_events=failed,simulation_end_s=float(trace[-1]['t']),cause='Model-requested action rejected by the bounded endpoint solver/driver; no complete lexical form executed. '+' | '.join(f"event {f['event']} {f['skill']}: {f['message']}" for f in failed),assessed_repairs=repairs,missing_failure_metadata='pose_updates_after_reset not recorded in failure report; not asserted zero',visual_review=str(near/'visual_review.json'),source_persona_success='N/A',status='TASK_FAIL_DIAGNOSED',disposition='TASK_FAIL_DIAGNOSED',remaining_internal_defect_found=False,remaining=[],utc=now)
 diag['bindings']={str(x):sha(x) for x in [run/'failed_inference_audit.json',raw/'verification.json',raw/'autonomous_events.json',raw/'trace.json',run/'protocol.json',run/'job/public_goal.json']}
 write(run/'failure_diagnosis.json',diag)
 case=BASE/'cases'/str(a.id);case.mkdir(parents=True,exist_ok=True);row=next(x for x in read(ROOT/'motion_player/index.json')['samples'] if x['number']==a.id);assert row==protocol['source_sample']
 write(case/'source_mapping.json',dict(id=a.id,index_row=row,index_sha256=sha(ROOT/'motion_player/index.json'),query_arrays_used=False,source_persona='N/A',source_fidelity='NOT_VALIDATED'))
 write(case/'case_review.json',dict(id=a.id,state='TASK_FAIL_DIAGNOSED',task_success='FAIL_RUNTIME_ACTION',criterion=c['version'],model='gpt-6-astra',effort='medium',calls=audit['model_calls'],action_events=len(events),frames=n,scope=protocol['scope'],source_persona='N/A',source_fidelity='NOT_VALIDATED',formal_done=False,actual_distinct_episode=str(run),rejected_events=failed,assessed_repairs=repairs))
 artifacts=dict(case_review=case/'case_review.json',source_mapping=case/'source_mapping.json',failure_diagnosis=run/'failure_diagnosis.json',inference_audit=run/'failed_inference_audit.json',physical_verification=raw/'verification.json',protocol=run/'protocol.json',class_contract=a.contract.resolve(),class_control_gate=a.gate.resolve(),class_physical_control_gate=a.physical_gate.resolve(),visual_review=near/'visual_review.json',replay=near/'replay.mp4',render_verification=near/'render_verification.json')
 record(a.id,state='TASK_FAIL_DIAGNOSED',task_success='FAIL',source_persona='N/A',source_fidelity='NOT_VALIDATED',internal_todo=[],assessed_repairs=repairs,artifacts={k:str(x) for k,x in artifacts.items()},sha256={k:sha(x) for k,x in artifacts.items()});print(a.id,'TASK_FAIL_DIAGNOSED runtime',[f['event'] for f in failed])
if __name__=='__main__':main()
