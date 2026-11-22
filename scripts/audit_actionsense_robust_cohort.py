"""Read-only provenance audit of the frozen ActionSense repaired 100-ID cohort.

Requires the existing local source, replay, and actual visual-review evidence.
This aggregates and hash-checks recorded CPU/Isaac/visual evidence; it does not
rerun GPU jobs, independently repeat FK/decode, or perform new visual review.
Original reports, plans, review helpers and source files are never rewritten.

Example (output directory must not exist)::

    python scripts/audit_actionsense_robust_cohort.py --output outputs/as_audit01

Saved provenance contains absolute acquisition paths. Relocating the entire
archive needs an explicitly reviewed path-mapping workflow, not silent rebinding.
"""
from pathlib import Path
import argparse,json,hashlib,collections,datetime
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'outputs/actionsense_finger_diagnosis';STATE=BASE/'replay_state02'

def ref(p):
 p=Path(p).resolve();return {'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
def verified(r):
 p=Path(r['path']);assert ref(p)['sha256']==r['sha256'],str(p);return p
def read(p):return json.loads(Path(p).read_text())

def audit(output, comparison):
 if output.exists():raise FileExistsError('Output directory must be fresh; existing evidence is never overwritten')
 target=output/'actionsense_robust_cohort_final.json'
 cpu_path=BASE/'cohort_cpu_final01.json';cpu=read(cpu_path);sourceplan_path=BASE/'cohort100_plan01.json';sourceplan=read(sourceplan_path)
 assert collections.Counter(r['status'] for r in cpu['samples'])=={'PASS_REPAIRED_HAND_ENGINEERING_GATES':46,'FAIL_SOURCE_ROBOT_DIRECTION_OR_CONTINUITY_FIT':46,'SOURCE_NATIVE_NONUNIT_ORIENTATION':6,'SOURCE_HAND_FIT_FAILED':2}
 sourceplanrows={r['sample_id']:r for r in sourceplan['samples']};plan_path=BASE/'replay_cohort_plan02.json';plan=read(plan_path)
 assert not (STATE/'STOP_SYSTEM_FAILURE.json').exists()
 records={p.parent.name:(p,read(p)) for p in STATE.glob('*/sample.json')};assert len(records)==43
 assert collections.Counter(r['status'] for p,r in records.values())=={'PASS_FULL_KINEMATIC_REPLAY_PENDING_VISUAL_REVIEW':41,'FAIL_SOURCE_HUMANOID_FIT':2}
 allreviews={};batches=[];audits=[]
 for folder in sorted(BASE.glob('new_replay_review[0-9][0-9]'))+[BASE/'new_replay_handonly_failed_humanoid01']:
  summary=read(folder/'review_summary.json');batches.append(ref(folder/'review_summary.json'));audit=read(verified(summary['cpu_audit']));audits+=audit['routes']
  for rr in summary['visual_reviews']:
   p=verified(rr);r=read(p);key=(r['sample_id'],r['kind']);assert key not in allreviews;allreviews[key]=p
 rows=[];accepted=[];accepted_human_frames=accepted_hand_frames=0;failedhumans=[];stage_count=0
 for c in cpu['samples']:
  sid=c['sample_id'];src=sourceplanrows[sid]
  row={'sample_id':sid,'user_id':c['user_id'],'semantic_action':c['semantic_action'],'cpu_status':c['status'],
       'cpu_evidence_row':{'evidence':ref(cpu_path),'sample_id':sid},'source_manifest':sourceplan['manifest'],
       'explicit_persona':src['explicit_persona'],'temporary_condition':src.get('temporary_condition',{}),
       'primary_metric':'NOT_EVALUATED','source_scene_reconstructed':False}
  for key in ('source_evidence','clock','hands','failed_hand_details','original_record','cpu_record'):
   if key in c:row[key]=c[key]
  if c.get('source_evidence'):
   actual_source=read(verified(c['source_evidence']))
   if actual_source['explicit_persona']!=row['explicit_persona'] or actual_source.get('temporary_condition',{})!=row['temporary_condition']:raise ValueError('Released user metadata changed: '+sid)
  if c['status']!='PASS_REPAIRED_HAND_ENGINEERING_GATES':
   row['final_status']=c['status'];row['downstream_status']='NOT_RUN_SOURCE_ENGINEERING_GATE_FAILED';rows.append(row);continue
  if sid in records:
   rp,r=records[sid];assert r['native_evidence']==c['source_evidence'];verified(r['native_evidence']);verified(r['cpu_record'])
   row['downstream_record']=ref(rp);row['stages']=r['stages'];row['clock_route']=r['route'];row['source_frames']=r['source_frames'];row['final_status']=r['status']
   for ss in r['stages']:
    stage=read(verified(ss));assert stage['plan']==ref(plan_path);stage_count+=1
   hpath=verified(r['final_hands']);row['hand_evidence']=ref(hpath)
   hreview=allreviews.get((sid,'hands'),hpath.parent/'visual_review_root01.json');hr=read(hreview);assert hr['status']=='PASS_SAMPLED_RENDER_VISIBILITY_ONLY';row['hand_visual_review']=ref(hreview)
   accepted_hand_frames+=r['source_frames']
   if r['final_humanoid']:
    epath=verified(r['final_humanoid']);review=allreviews.get((sid,'humanoid'),epath.parent/'visual_review_root01.json');rv=read(review)
    assert rv['status']=='PASS_SAMPLED_RENDER_VISIBILITY_ONLY';assert rv.get('render_evidence',rv.get('vfr_evidence'))==ref(epath)
    row.update(final_status='PASS_TECHNICAL_HUMANOID_AND_SAMPLED_VISIBILITY_ONLY',humanoid_evidence=ref(epath),humanoid_visual_review=ref(review));accepted_human_frames+=r['source_frames'];accepted.append(row)
   else:
    assert r['status']=='FAIL_SOURCE_HUMANOID_FIT'
    failp=ROOT/f'data/processed/actionsense_robust_fingers/{sid}/batch100_downstream01/humanoid/retarget_evidence.json';f=read(failp);assert not f['target_fit_gate']['passed']
    row['humanoid_failure']={'evidence':ref(failp),'gate':f['target_fit_gate'],'position_errors_m':f['diagnostics']['wrist_position_error_m'],'rotation_errors_rad':f['diagnostics']['wrist_rotation_error_rad'],'converged_frames':f['diagnostics']['converged_frames'],'maximum_joint_speed_rad_s':f['diagnostics']['engineering_joint_speed_constraints']['maximum_observed_rad_s']};failedhumans.append(row)
  else:
   assert sid in ('S00_split2_label010','S00_split2_label026','S00_split2_label016')
   vfr=sid.endswith('016');base=ROOT/f'data/isaac/actionsense_robust_fingers/{sid}'
   hpath=base/('hands_vfr_final01/vfr_evidence.json' if vfr else 'hands_attempt01/replay_evidence.json');epath=base/('humanoid_vfr_final01/vfr_evidence.json' if vfr else 'humanoid_attempt01/render_evidence.json')
   hr=hpath.parent/'visual_review_root01.json';vr=epath.parent/'visual_review_root01.json';assert read(hr)['actual_visual_inspection'] and read(vr)['actual_visual_inspection']
   row.update(final_status='PASS_TECHNICAL_HUMANOID_AND_SAMPLED_VISIBILITY_ONLY',retained_prior_repaired_pilot=True,clock_route='VFR' if vfr else 'CFR',source_frames=c['frames'],hand_evidence=ref(hpath),humanoid_evidence=ref(epath),hand_visual_review=ref(hr),humanoid_visual_review=ref(vr));accepted_hand_frames+=c['frames'];accepted_human_frames+=c['frames'];accepted.append(row)
  rows.append(row)
 assert len(rows)==100 and len({r['sample_id'] for r in rows})==100 and len(accepted)==44
 saved=[r['all_frame_saved_usd_validation'] for r in audits if r['all_frame_saved_usd_validation']['status'].startswith('PASS')]
 result={'status':'COMPLETE_SCOPED_100_ID_CPU_AND_ELIGIBLE_REPLAY_PROCESSING','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
  'counts':{'original_ids':100,'new_cpu_attempts':88,'hand_engineering_pass':46,'robust_finger_fit_failed':46,'source_quaternion_failed':6,'original_source_hand_fit_failed':2,'new_downstream_terminal':43,'new_humanoid_technical_success':41,'new_humanoid_fit_failed':2,'retained_prior_humanoid_success':3,'total_humanoid_technical_and_sampled_visibility_accepted':44,'total_hand_technical_and_sampled_visibility_accepted':46},
  'new_downstream_stage_records':stage_count,'source_frames_in_accepted_humanoids':accepted_human_frames,'source_frames_in_accepted_hands':accepted_hand_frames,
  'accepted_humanoid_clock_counts':dict(collections.Counter(r['clock_route'] for r in accepted)),
  'evidence':{'cpu_final':ref(cpu_path),'cpu_plan':ref(sourceplan_path),'downstream_plan':ref(plan_path),'source_preservation':ref(BASE/'robust_final_source_preservation01.json'),'first_two_downstream_parent_review':ref(ROOT/'reports/actionsense_robust_downstream_first2.json'),'retained_cfr_parent_review':ref(BASE/'first2_humanoid_validation01.json'),'retained_vfr_parent_review':ref(ROOT/'reports/actionsense_robust_vfr_first1.json'),'portable_bundle_inputs_excluding_prior_published_two':ref(BASE/'reviewed_actionsense_bundle_inputs42.json'),'timing_audit':ref(ROOT/'reports/actionsense_robust_first2_timing.json')},
  'new_agent_review_scope':{'unique_full_humanoids':39,'additional_hand_only_failed_humanoids':2,'video_routes':len(audits),'full_decoded_frames':sum(a['frames'] for a in audits),'actually_visually_reviewed_first_middle_last_images':sum(len(a['prepared_visual_frames']) for a in audits),'saved_usd_matrix_comparisons':sum(a['matrix_comparisons'] for a in saved),'maximum_saved_usd_position_component_error_m':max(a['maximum_position_component_error_m'] for a in saved),'maximum_saved_usd_rotation_matrix_component_error':max(a['maximum_rotation_matrix_component_error'] for a in saved),'maximum_vfr_video_pts_error_ns':max(a['actual_vfr_pts_max_error_ns'] or 0 for a in audits),'batches':batches},
  'samples':rows,'source_and_old_replay_artifacts_modified':False,'primary_metric':'NOT_EVALUATED','overall_scientific_status':'PARTIAL','report_generator':ref(__file__),
  'limitations':['All 100 IDs retained; 44 technical humanoid outputs do not mean 100 accepted samples or task success.','Native observations are released fused sensor estimates; segment origins are only approximate anatomical landmarks, terminal directions are inferred, and residual per-hand direction limits remain30/60degrees.','Full-body G1 fitting uses source native body/root targets and custom mounted Sharpa hands. Neutral background does not mean the lower body or root is authored neutral; generic wording in older visual-only notes is not authoritative source provenance.','Source clock remains unchanged. CFR display is allowed only within declared1ms compatibility; VFR preserves actualepochs, videoPTS within500ns, and animatedUSD samples at source times.','Full numerical validation/video decode is not full-frame human visual inspection: only first/middle/last images were actually viewed.','CFR hand-only route has runtime per-frame readback and sourceFK but no all-frame animatedUSD; G1 and VFR stages have explicitly audited saved timelines.','No kitchen scene/floor/utensil/food object, validated grasp, contact, self-collision, dynamic balance or personalized goal-state outcome was added by this neutral replay cohort.','Work/queue timings are wall-clock records, not GPU-kernel measurements; manual visual review and source acquisition/reconstruction are excluded.']}
 verify_artifact_references(result)
 stable_keys=('counts','samples','new_downstream_stage_records','source_frames_in_accepted_humanoids','source_frames_in_accepted_hands','accepted_humanoid_clock_counts','new_agent_review_scope','primary_metric','overall_scientific_status')
 old=read(comparison)
 for key in stable_keys:
  if result[key]!=old[key]:raise ValueError('Frozen final outcome comparison differs: '+key)
 result['fresh_audit']={'scope':'Existing evidence aggregation and hashes; no new FK/decode/render/visual pass asserted','comparison_report':ref(comparison),'stable_fields_compared':list(stable_keys),'original_100_id_outcomes_match':True,'artifact_reference_count':verify_artifact_references(result),'code':ref(__file__)}
 output.mkdir(parents=True,exist_ok=False)
 target.write_text(json.dumps(result,indent=2)+'\n')
 s=result['new_agent_review_scope']
 md=f'''# ActionSense repaired cohort: final 100-ID result\n\nProcessing is complete for the frozen 100-ID catalog and its eligible replay subset. **44 clips have technically validated humanoid replays and sampled visibility review**: 41 new cohort outputs plus three earlier repaired pilots. This is **PARTIAL robot-motion evidence**, with **personalized goal-state task success NOT_EVALUATED**.\n\n| Final disposition | Original IDs |\n|---|---:|\n| Humanoid replay + sampled visibility accepted | 44 |\n| Hand replay accepted, humanoid wrist fit failed | 2 |\n| Robust finger direction/continuity fit failed | 46 |\n| Original native quaternion-quality failure | 6 |\n| Original native hand-fit failure | 2 |\n| Total preserved original IDs | 100 |\n\nAll 43 new hand-engineering passes reached terminal downstream records: 41 humanoid successes and two preserved humanoid failures. The two failures, S02_split2_label008 and S02_split2_label022, keep their original 20 mm / 0.2 rad wrist gates and their separately accepted hand videos. Their IDs remain in the JSON with measured residuals and the exact failed evidence; they are excluded from the humanoid bundle. No source failure was silently repaired by normalization, retiming, dropped frames or relaxed thresholds.\n\nThe new review covered 39 full humanoid clips plus the two hand-only failures: {s['video_routes']} videos, {s['full_decoded_frames']:,} fully decoded frames and {s['actually_visually_reviewed_first_middle_last_images']} actually viewed first/middle/last images. All {s['saved_usd_matrix_comparisons']:,} independently reopened saved physical-link world matrices matched their bound motion tracks (maximum component errors {s['maximum_saved_usd_position_component_error_m']} m / {s['maximum_saved_usd_rotation_matrix_component_error']}). The largest actual VFR video timestamp error was {s['maximum_vfr_video_pts_error_ns']} ns. Earlier first-two and retained-pilot actual root reviews are separately linked. CFR hand-only outputs have runtime per-frame readback, not an animated saved USD; that limitation is explicit.\n\nNo sampled image showed blank output, a missing robot or gross viewport cropping. Hands are small or mutually occluded in some views; a few poses lean, cross feet in projection or reach overhead. These visibility observations do not certify hidden fingers, collision, support or balance. Neutral background is not a claim of a neutral lower-body pose: native body/root targets are used.\n\nThe accepted humanoid set contains {result['accepted_humanoid_clock_counts']['CFR']} CFR and {result['accepted_humanoid_clock_counts']['VFR']} VFR clips, with {accepted_human_frames:,} source frames; all accepted hands contain {accepted_hand_frames:,} source frames. A hash-bound 42-clip input list excludes the two already packaged CFR pilots010/026. The full JSON binds all100 ID statuses, released persona fields, unchanged clock/source provenance, {stage_count} stage records, final outputs and individual visual reviews.\n\nReproduce provenance checks from the frozen CPU/downstream plans and the canonical `scripts/audit_actionsense_robust_cohort.py --output <fresh-directory>` command. It verifies the recorded audit evidence without rerunning the historical reviews. Timing evidence is in [the first-two timing audit](actionsense_robust_first2_timing.md): 87.456s CFR and109.474s VFR for those named recorded stages, including inseparable queue/launch overhead. These are not GPU-kernel durations or full scene-reconstruction costs.\n\nNo source scene, food/tool/object, physical grasp, collision/dynamic balance or task-success evaluation was introduced. Original data, prior failures and old accepted replays remain unchanged.\n'''
 md+='\nThis fresh run checks recorded provenance and the existing final outcomes; it does not perform new rendering, FK, decoding or visual inspection.\n'
 (output/'actionsense_robust_cohort_final.md').write_text(md)
 print(json.dumps({'report':ref(target),'counts':result['counts'],'new_review':{k:v for k,v in s.items() if k!='batches'}},indent=2))
def verify_artifact_references(value, checked=None):
 if checked is None:checked={}
 if isinstance(value,dict):
  if 'path' in value and 'sha256' in value:
   key=(value['path'],value['sha256'])
   if key not in checked:verified(value);checked[key]=True
   return 1
  return sum(verify_artifact_references(v,checked) for v in value.values())
 if isinstance(value,list):return sum(verify_artifact_references(v,checked) for v in value)
 return 0

if __name__=='__main__':
 if not __debug__:raise SystemExit('Do not use Python -O; evidence assertions are required')
 parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
 parser.add_argument('--output',required=True,type=Path,help='Fresh output directory; never overwrite reports or evidence')
 parser.add_argument('--compare-final',type=Path,default=ROOT/'reports/actionsense_robust_cohort_final.json',help='Frozen final report whose stable outcomes must match')
 args=parser.parse_args()
 audit(args.output.resolve(),args.compare_final.resolve())
