"""Reconcile component exploration, never promote diagnostic or synthetic controls."""
import csv,hashlib,json,subprocess
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
ROOT=Path(__file__).resolve().parents[1];B=ROOT/'outputs/claims/signing_semantics_v2_20261019'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def frames(p):return int(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames','-of','default=nw=1:nk=1',str(p)],text=True).strip())
def main():
 records=read(B/'exploratory_index.json');assert len(records)==100 and len({r['id'] for r in records})==100 and sum(r['measured'] for r in records)==55
 assert all(r['automatic_task_success']=='NOT_VALIDATED' and not r['error'] for r in records)
 controls=[];renders=[]
 for group in ['physical_calibration01','component_controls02','component_controls03']:
  for p in sorted((B/group).glob('*/verification.json')):
   run=p.parent;v=read(p);t=read(run/'trace.json');assert v['status']=='EXECUTED' and v['pose_updates_after_reset']==0 and v['physical_state_finite']
   assert all(np.isfinite(f['link_positions_m']).all() and np.isfinite(f['joint_positions_rad']).all() for f in t)
   assert frames(run/'replay.mp4')==len(t)
   assert all(e['result']['status']=='success' for e in read(run/'autonomous_events.json'))
   controls.append(dict(path=str(run),name=run.name,trace_sha256=sha(run/'trace.json'),verification_sha256=sha(p),video_sha256=sha(run/'replay.mp4'),frames=len(t),implementation_sha256=v['implementation_sha256'],physical_status='EXECUTED',semantic_status='NOT_VALIDATED',scripted=True,components=read(run/'component_diagnosis_v22/diagnosis.json')['components']))
  for p in sorted((B/group).glob('*/render_verification.json')):
   v=read(p);name=p.parent.name.split('_review_attempt')[0].removesuffix('_close');run=p.parent.parent/name
   assert sha(run/'trace.json')==v['trace_sha256'] and sha(run/'verification.json')==v['verification_sha256'] and sha(p.parent/'replay.mp4')==v['video_sha256']
   assert v['max_link_translation_readback_error_m']<1e-6 and frames(p.parent/'replay.mp4')==v['frames']
   renders.append(dict(path=str(p),frames=v['frames'],readback_error_m=v['max_link_translation_readback_error_m']))
 assert len(controls)==12
 assert len({c['implementation_sha256'] for c in controls})==1
 assert controls[0]['implementation_sha256']==sha(B/'physical_calibration01/job/scripts/components_signing_calibration_v2.py')
 for name,expected in [('go_component_positive','COMPONENT_PASS'),('go_wrong_shape','MEASURED_CONSTRAINT_FAIL'),('go_opposite_direction','MEASURED_CONSTRAINT_FAIL')]:
  d=read(B/'component_controls03'/name/'component_diagnosis_v22/diagnosis.json');assert all(x['component_status']==expected for x in d['components'].values())
 pos=read(B/'physical_calibration01/control/verification.json');neg=read(B/'physical_calibration01/no_action/verification.json')
 assert pos['implementation_sha256']==neg['implementation_sha256'] and pos['actuation_control']['measured_delta_rad']>=.1 and pos['actuation_control']['max_joint_error_rad']<=.2 and neg['no_action_max_drift_rad']<=.03
 reviews=read(B/'asset_calibration/visual_review.json');assert len(reviews)==8
 for r in reviews:assert sha(r['image'])==r['image_sha256']
 legacy=read(ROOT/'outputs/claims/B12_B13_semantic_20261019/progress.json')['records']
 for row in records:
  if row['measured']:
   d=read(row['diagnosis_path']);assert sha(Path(row['diagnosis_path']).parent/'timeseries.json')==d['timeseries_sha256'];assert d['automatic_task_success']=='NOT_VALIDATED'
   run=Path(legacy[str(row['id'])]['legacy_diagnostic_path'])/'job/evidence';assert sha(run/'trace.json')==d['trace_sha256'] and sha(run/'verification.json')==d['verification_sha256']
 contracts=read(ROOT/'configs/signing_semantics/contracts_v2_2_components.json')
 for c in contracts['contracts']:assert sha(ROOT/c['source_path'])==c['source_sha256']
 assert sha(ROOT/'scripts/signing_measured_v2.py')==contracts['checker_sha256']
 write(B/'control_results.json',dict(controls=controls,renders=renders,positive_gate=pos['actuation_control'],noop_drift=neg['no_action_max_drift_rad']))
 classes={}
 for row in records:
  key=row['language']+':'+row['gloss'];c=classes.setdefault(key,dict(ids=[],measured_ids=[],sufficient=False,semantic_pass=0));c['ids'].append(row['id'])
  if row['measured']:c['measured_ids'].append(row['id'])
  c['component_contract']='IMPLEMENTED_NECESSARY_COMPONENTS' if key in ['ASL:go','TID:hungry'] else 'NO_CLASS_SPECIFIC_CONTRACT'
 summary=dict(status='EXPLORATION_COMPLETE_COMPONENT_CHECKER',semantic_task_pass=0,semantic_task_not_validated=100,existing_episode_rescores=55,unexecuted_B12=45,new_astra_evaluations=0,new_scripted_physical_controls=12,tests_passed=59,classes=classes,source_persona='N/A',owner_waiver_used=False,seed='UNSEEDED',runtime=read(B/'physical_calibration01/protocol.json')['runtime'],commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),checker_sha256=sha(ROOT/'scripts/signing_measured_v2.py'),criteria_sha256=sha(ROOT/'configs/signing_semantics/contracts_v2_2_components.json'),scope='Authored fixed-base G1/Sharpa, zero gravity, self collision disabled; no original-scene/fidelity certification',preserved_failures=['physical_calibration01/no_action_close/parent_watchdog_failure.json','component_controls02/go_component_positive/component_diagnosis_v22/diagnosis.json','component_controls03/go_component_positive/component_diagnosis/diagnosis.json'],fresh_evaluation_gate='NOT_JUSTIFIED: full thumb/handshape, orientation trajectory, sign-specific timing and nonmanual completeness remain unsupported; no synthetic control establishes linguistic sufficiency.',remaining_gaps=['GO teaching thumbs are folded; our scripted thumb remains extended. Other fingers are bent, not validated fully closed.','TID abdomen boundary and dominant-hand/mirrored variant correspondence need independent anatomical/linguistic annotation.','No full facial/nonmanual expression channel or validated necessity specification.','No sign-specific human geometric/timing tolerance annotations; engineering bins only.','Contact values are distances between virtual rigid origins, not measured surface contact.'],repair_notes=['Physical flex calibrates left normal sign -1, right +1, approximately 4.60 cm palmward displacement and 80.21 degree curvature.','Initial shoulder control failed forward displacement; retained, replaced with wrist control without lowering thresholds.','v2.2 fixes stationary-preparation contamination by displacement-weighted simultaneous handshape; v2.1 outputs preserved.','Saved-state no-op renderer startup hung; exact owned group cleaned by parent watchdog, same trace rendered successfully in a fresh directory.'],formal_team_DONE=False,other_worker_617='OUT_OF_SCOPE')
 write(B/'summary.json',summary)
 lines=['# B12/B13 measured signing exploration v2 — components only','', 'Implemented and physically checked an interpretable component checker. **0 full semantic PASS; 100 NOT_VALIDATED.** This exploration is complete, not the B12/B13 formal linguistic acceptance task. No waiver and no new Astra rollout were used.','', 'Measured body-local axes, all five digit chains, calibrated mirrored palm normals, hand/head/opposite-hand relations, signed per-frame motion, ordered strokes and displacement-weighted concurrent handshape. Head comes from released mesh geometry rigidly attached to measured torso; no guessed face landmarks.','', 'ASL GO: wrist component positive passes; identical forward movement with open fingers fails; index-shaped backward movement fails; no-op fails. Primary teaching images show folded thumbs, unlike our open-thumb component control, so complete GO is not accepted. TID ACIKMAK: flat-hand lateral control measures a negative then positive stroke with flatness 1.0; abdomen and complete variant validity remain unvalidated.','', '55 existing episodes were rescored exploratorily, with raw time series and bindings. All 100 records are listed in checkercoverage.csv. Hungry IDs 225/226/246 have no evaluated episodes; scripted control is not substituted for them. Old GO 303 has forward/back/forward excursions, not simply a certified single quick sign.','', '12 scripted physical controls executed; 59 CPU tests passed. Positive actuator delta 0.19061 rad, tracking error 0.00939 rad, no-op drift 0. Saved-state videos have actual ffprobe counts and readback errors below 1e-6. Eight image reviews are hash-bound.','', 'Preserved failures: shoulder-based candidate insufficient forward displacement; v2.1 preparation-contaminated metric; one no-op renderer startup timeout recovered using the same saved trace. No new physics/inference was used to repair replay.','', 'Artifacts: calibration_report.md; asset_calibration/landmarks.json and palm_sign.json; control_results.json; exploratory_v22/; checkercoverage.csv; independent_review/; frozen_checker_v22/; tests_regression_v22.log; summary.json.','', 'Runnable rescore example (fresh output required):','```bash','source outputs/claims/B12_full_20261019/runtime.env','python3 scripts/signing_measured_v2.py --run outputs/claims/signing_semantics_v2_20261019/component_controls03/go_component_positive --out /tmp/signing-new-component-review --language ASL --gloss go --calibration outputs/claims/signing_semantics_v2_20261019/asset_calibration/palm_sign.json','```','', 'Next evaluation gate: independently specify thumb/finger closure, orientation arc, timing, nonmanual requirements and anatomical abdomen/hand dominance variants; validate each with controls, freeze a new criterion version, then one fresh Astra Medium episode. No perfect general VLM is required. 617 is owned elsewhere. All artifacts remain on Rocky; no publication.']
 (B/'summary.md').write_text('\n'.join(lines)+'\n')
 state=read(B/'progress.json');state.update(batch_status='EXPLORATION_COMPLETE_COMPONENT_CHECKER',terminal_status=True,heartbeatUTC=datetime.now(timezone.utc).isoformat(),phase='reconciled; component scope only',current_control=None,currentID=None,controlPID=None,renderPID=None,strict_semantic_pass=0,semantic_not_validated=100,tests_passed=59,summary=str(B/'summary.json'));tmp=B/'progress.tmp';write(tmp,state);tmp.replace(B/'progress.json')
 manifest={}
 for name in ['asset_calibration','independent_review','physical_calibration01','component_controls02','component_controls03','exploratory_v22','frozen_checker_v22']:
  for p in (B/name).rglob('*'):
   if p.is_file() and '__pycache__' not in str(p) and not p.is_symlink():manifest[str(p.relative_to(B))]=sha(p)
 for name in ['summary.json','summary.md','checkercoverage.csv','control_results.json','calibration_report.md','tests_regression_v22.log']:manifest[name]=sha(B/name)
 write(B/'evidence_manifest.json',manifest)
 print(json.dumps(dict(status=summary['status'],controls=len(controls),renders=len(renders),reviews=len(reviews))))
if __name__=='__main__':main()
