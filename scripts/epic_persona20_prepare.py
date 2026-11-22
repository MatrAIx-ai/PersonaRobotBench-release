"""Freeze20 EPIC development history criteria and public inputs before bulk inference.

Source selection is all12 qualified drawers plus the first8 qualified turn-on
taps by numeric source ID. Source annotations are sparse original RGB evidence,
not stable preference labels. No saved or new robot outcomes are read here.
"""
from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from v2d_profile_handoff import load_public_handoff,json_hash
from persona_bridge.memory import validate_user_evidence
from persona_bridge.profiles import normalize_profile

DRAWERS=(505,506,517,525,532,549,550,569,570,579,589,590)
TAPS=(507,508,523,538,557,558,577,578)
SELECTED=DRAWERS+TAPS
BASE=ROOT/'reports/v2d_persona20_20261114/epic'
MEDIA=BASE/'source_media01/media_receipt.json'
TEMPLATE_ROOT=ROOT/'reports/v2d_criteria_prompt_completion_20261114/manipulation/run03'
# These notes were made from the fixed nine-frame contact sheets, without new
# robot results. Interval labels refer to consecutive displayed RGB frames.
DRAWER_NOTES={
 505:'Left hand pulls the cutlery drawer outward while the right holds utensils; exposed contents increase and the drawer remains open.',
 506:'Left hand approaches and pulls the lower drawer outward; contents become visible, then the hand releases. No visible closing phase.',
 517:'Left hand pulls the drawer while the right holds utensils. The opening increases and remains open as the left hand releases.',
 525:'Right hand starts opening while holding a utensil, then the left hand takes over. No visible closing-and-reopening phase.',
 532:'Left hand opens the shallow drawer continuously, then reaches into its contents. No visible closing phase.',
 549:'The drawer is initially partly hidden by the counter; it emerges open and the hand moves into the cutlery. No visible closing-and-reopening phase.',
 550:'The hand pulls the drawer outward and contents become progressively exposed. The camera angle changes; no visible closing phase.',
 569:'Right hand pulls the pan drawer outward and then releases the front to reach toward the pan. No visible closing phase.',
 570:'Left hand opens the drawer while the right holds a pan. The drawer progressively opens with no visible closing phase.',
 579:'Right hand pulls the drawer outward while the left holds utensils, then releases the front. No visible closing-and-reopening phase.',
 589:'Right hand opens the drawer in one outward stroke and then reaches into its contents. No visible closing phase.',
 590:'Right hand opens the drawer and remains at its front while the left reaches upward. Late frames may show a partial return toward closing; camera elevation also changes, so a small closing phase cannot be resolved confidently.',
}
TAP_NOTES={
 507:('Right wrist stays near the tap control during the middle of the clip, then leaves it toward the cup. Some early motion and the release are visible.', ['moving','moving','uncertain','stationary','stationary','moving','moving','moving']),
 508:('Left wrist approaches the tap, remains near the control briefly, then withdraws. Camera rotation obscures part of the transition.', ['moving','moving','moving','uncertain','stationary','stationary','moving','moving']),
 523:('Right wrist approaches the control at the start and stays approximately fixed near it through the later sampled frames; left hand is under the spout.', ['moving','moving','stationary','stationary','stationary','stationary','stationary','stationary']),
 538:('Left wrist starts near the control, remains there briefly, then leaves the control. Camera rotation makes the transition intervals uncertain.', ['stationary','stationary','uncertain','uncertain','moving','moving','moving','moving']),
 557:('Right wrist moves from the plate toward the control, remains near it across the middle frames, then withdraws.', ['moving','moving','stationary','stationary','stationary','stationary','moving','moving']),
 558:('Left wrist remains approximately fixed near the control throughout the sampled clip while the right hand holds the pot. Finger motion may operate the valve without large wrist travel.', ['stationary']*8),
 577:('Right wrist remains near the black tap control throughout the sampled clip; small changes and camera movement leave two intervals uncertain.', ['stationary','stationary','stationary','stationary','uncertain','stationary','stationary','uncertain']),
 578:('Left wrist remains approximately fixed near the control while the camera moves under the cupboard; the first transition is uncertain.', ['uncertain','stationary','stationary','stationary','stationary','stationary','stationary','stationary']),
}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')


def support_ids(number,entries):
    target=entries[number]
    family=DRAWERS if number in DRAWERS else TAPS
    return [n for n in family if n!=number and entries[n]['user_id']==target['user_id']]


def pacing_interval(labels):
    if len(labels)!=8 or any(v not in ('stationary','moving','uncertain') for v in labels):
        raise ValueError('Exactly eight annotated intervals required')
    lower=labels.count('stationary')/8
    upper=(labels.count('stationary')+labels.count('uncertain'))/8
    return [lower,upper]


def criterion_for(number,source,histories):
    common=dict(schema='epic_persona20.private_criterion.v1',clip_id=number,source_sample_id=source['sample_id'],
        user_id=source['user_id'],scope='EXPLORATORY_DEVELOPMENT_HISTORY_CONSISTENCY',
        supports=[r['clip_id'] for r in histories],task_criterion_unchanged=True,
        criterion_selected_without_new_robot_outcomes=True,stable_preference_claim=False,identity_discrimination_claim=False)
    if number in DRAWERS:
        maximum=max(r['macro_closing_stroke_count_interval'][1] for r in histories)
        if maximum:
            return dict(**common,kind='drawer_no_full_return',parameters=dict(
                hysteresis_fraction=.1,sensitivity_fractions=[.05,.1,.2],minimum_measurable_progress_m=.08,
                closed_fraction_of_achieved_span=.1,maximum_full_returns=0),
                robot_window='All original full-rate native step rows, including policy holds and completion hold',
                no_motion='UNMEASURABLE',source_uncertainty=True,
                semantic_separation='Original final-open task allows a complete close and reopening; the CPU native command plan fits one such recovery within100s.',
                rationale='The other-source590 annotation permits an uncertain partial return but shows no complete return to the closed starting state. Count only returns within the existing coarse10% detector band after measurable opening; partial returns are allowed.',
                supersedes_unexecuted_rule='A maximum of one macro reversal was not discriminating under the100s budget: two full close/reopen cycles exceed the horizon. This source-supported full-return rule is frozen before589 inference.')
        return dict(**common,kind='drawer_macro_reverse_upper_bound',parameters=dict(
            hysteresis_fraction=.1,sensitivity_fractions=[.05,.1,.2],minimum_measurable_progress_m=.08,
            maximum_macro_reverse_strokes=maximum,maximum_accepted_close_actions=maximum),robot_window='All original full-rate native step rows, including policy holds and completion hold',
            no_motion='UNMEASURABLE',semantic_separation='Original final open target and stability do not prohibit close-then-reopen trajectories; original API exposes both open_step and close_step.',
            rationale='Coarse10% detector retained from the pre-existing505 DEV pilot. Other-source annotations supply an upper bound, not an instruction to reproduce a closing stroke.',
            source_uncertainty=any(r['macro_closing_stroke_count_interval'][0]!=r['macro_closing_stroke_count_interval'][1] for r in histories))
    ranges=[pacing_interval(r['stationary_interval_labels']) for r in histories]
    # Two of eight sample intervals is deliberately broad cross-modal slack,
    # frozen now. It is an exploratory tolerance, never calibrated precision.
    low=max(0.,min(r[0] for r in ranges)-.25);high=min(1.,max(r[1] for r in ranges)+.25)
    return dict(**common,criterion_status='EXPLORATORY_UNCALIBRATED_CROSS_MODAL_PROXY',kind='tap_coarse_stationary_fraction',parameters=dict(
        source_interval_count=8,source_stationary_fraction_intervals=ranges,
        cross_modal_slack=.25,robot_relative_speed_fraction=.1,sensitivity_fractions=[.05,.1,.2],
        resample_hz=30.,excluded_controller_phases=['flow_settle'],range=[low,high]),
        source_window='Entire released action crop, nine uniformly indexed original frames; eight visually annotated wrist-to-control motion intervals.',
        robot_window='First policy event start through final executed event end; include every policy observe interval, exclude only the named mandatory flow_settle phase plus startup/completion outside the work window. Also report the complete work-window metric separately.',
        robot_feature='Fraction of30Hz actual mounted-tool speed samples <=0.1 of own p95 speed; no interpolation changes raw stored traces.',
        no_motion='UNMEASURABLE',
        semantic_separation='Policy can choose observe durations and open speed independently of the unchanged final particle-flow condition. Mandatory flow settling is excluded from the primary policy-adjustable pacing feature and retained in a separate full-window diagnostic.',
        rationale='A coarse cross-modal pacing proxy: human visual phase occupancy and robot normalized speed are related, but not the same calibrated detector. The2/8 slack acknowledges sparse annotation and morphology/controller differences. This is not a certified timing preference.',
        rejected_proxy='Tap no-reversal rejected because automatic goal termination removes an effective open-close-reopen choice.',
        source_uncertainty=True,
        supersedes_unexecuted_tap_window='frozen_inputs01 included forced2.5s flow_settle, which made some lower bounds structurally automatic. This phase-exclusion revision precedes every tap policy episode and does not change source bounds.')


def public_for(number,entry,histories,template):
    if template['binding']['query_id']!=entry['sample_id'] or template['binding']['user_id']!=entry['user_id']:
        raise ValueError('Foreign public template')
    public=deepcopy(template);user='epic_kitchens:'+entry['user_id'];new=[]
    for row in histories:
        if row['clip_id']==number or row['user_id']!=entry['user_id']:raise ValueError('Foreign or query history')
        identifier='visual-history-'+row['sample_id']
        item=dict(evidence_id=identifier,user_id=user,event='Assistant visual annotation of sampled original RGB from '+row['sample_id']+': '+row['observation'],
            source_kind='verified_user_record',source_ref='sha256:'+row['video_sha256'],task_scope='dataset:epic_kitchens',event_time=None)
        new.append(item);public['support'].append(dict(evidence_id=identifier,support_id=row['sample_id'],semantic_action=entry['action'],
            source_record_sha256=row['source_record_sha256'],modalities=['rgb'],video_sha256=row['video_sha256'],source_video_id=row['source_video_id'],
            annotation_kind='assistant_visual_annotation_of_sparse_original_rgb'))
    public['user_evidence']['memories'].extend(new)
    public['history_protocol']=dict(mode='support_set',heldout_actions=[],past_to_future_claim=False,
        added_same_action_support_ids=[r['sample_id'] for r in histories],query_clip_excluded=True,
        independent_recordings=all(r['source_video_id']!=entry['sample_id'].rsplit('_',1)[0] for r in histories),
        scope='Same-user other-clip source observations; some supports may share a recording. No chronological claim or population-specific preference.')
    public['unknowns']=['Only sparse original frames were visually annotated; small or brief intervening motions may be missed.',
        'One or two other clips support a local descriptive pattern, not a stable or unique participant preference.',
        'Camera motion, hand constraints and robot morphology/controller differences affect transfer.',
        'These descriptive observations contain no private scoring threshold or required behavioral count.']
    public['personalized_instruction']+='\nAdditional descriptive same-user history:\n'+'\n'.join(m['event'] for m in new)+(
        '\nThese are sparse visual observations from other clips, not an explicit preference or instruction. Chronology is not established. '
        'Hand choice may be constrained by carried objects; do not infer fixed handedness. Keep uncertainty separate from observation.')
    return public


def prepare(out):
    out=Path(out)
    if out.exists():raise FileExistsError(out)
    index=ROOT/'motion_player/index.json';manifest=ROOT/'manifests/epic_kitchens.json'
    entries={r['number']:r for r in json.loads(index.read_text())['samples']}
    sources={r['sample_id']:r for r in json.loads(manifest.read_text())['samples']}
    media=json.loads(MEDIA.read_text());media_rows={r['clip_id']:r for r in media['rows']}
    if set(media_rows)!=set(SELECTED) or media['manifest_sha256']!=sha(manifest) or media['index_sha256']!=sha(index):raise ValueError('Source media inventory changed')
    captured={str(p):sha(p) for p in (index,manifest,MEDIA,Path(__file__))}
    annotations=[]
    for n in SELECTED:
        entry=entries[n];source=sources[entry['sample_id']];m=media_rows[n]
        if entry['user_id']!=m['user_id'] or m['source_sample_id']!=source['sample_id']:raise ValueError('Foreign source media')
        for pathkey,hashkey in [('video_path','video_sha256'),('contact_sheet','contact_sheet_sha256')]:
            if sha(m[pathkey])!=m[hashkey]:raise ValueError('Source evidence changed')
            captured[m[pathkey]]=m[hashkey]
        row=dict(clip_id=n,sample_id=source['sample_id'],user_id=source['user_id'],action=source['action'],source_video_id=source['source_video_id'],
            source_record_sha256=json_hash(source),video_path=m['video_path'],video_sha256=m['video_sha256'],
            contact_sheet=m['contact_sheet'],contact_sheet_sha256=m['contact_sheet_sha256'],
            selected_frames=m['selected_frames'],annotation_kind='ASSISTANT_VISUAL_ANNOTATION_OF_FIXED_SPARSE_RGB')
        if n in DRAWERS:row.update(observation=DRAWER_NOTES[n],macro_closing_stroke_count_interval=[0,1] if n==590 else [0,0])
        else:row.update(observation=TAP_NOTES[n][0],stationary_interval_labels=TAP_NOTES[n][1],stationary_fraction_interval=pacing_interval(TAP_NOTES[n][1]))
        annotations.append(row)
    by_number={r['clip_id']:r for r in annotations}
    out.mkdir(parents=True)
    write(out/'source_annotations.json',dict(schema='epic_persona20.source_annotations.v1',rows=annotations,
        scope='Local exploratory observations, not released preference labels or human expert annotations.',
        limitations=['Nine samples per clip; hidden sub-frame motion unknown.','Observer previously knew some old task outcomes; this is not blinded development.',
            'All selected source clips may serve as other-clip history, but each target is excluded from its own criterion and public memories.',
            'Mutual same-user support makes20 episodes correlated, not20 independent preference discoveries.'],new_robot_outcomes_read=False))
    cases=[];receipts=[]
    for n in SELECTED:
        e=entries[n];histories=[by_number[h] for h in support_ids(n,entries)]
        if not histories:raise ValueError('No independent clip support')
        template_path=TEMPLATE_ROOT/f'clip{n}'/'public_input.json';captured[str(template_path)]=sha(template_path)
        template=json.loads(template_path.read_text())
        criterion=criterion_for(n,e,histories);folder=out/f'clip{n}'
        write(folder/'private_criterion.json',criterion)
        if n==505:
            # The smoke uses the already frozen pilot handoff; retain exact bytes.
            original=ROOT/'reports/v2d_persona_small_pilot_20261114/epic/public_handoff01/public_input.json'
            captured[str(original)]=sha(original);public=json.loads(original.read_text())
        else:public=public_for(n,e,histories,template)
        write(folder/'public_input.json',public)
        loaded,_=load_public_handoff(folder/'public_input.json',n,ROOT)
        validate_user_evidence(loaded['user_evidence']);normalize_profile(loaded['profile'])
        controls=ROOT/('reports/v2d_native_articulated_repair_20261113/native_articulated505_qualification.json' if n in DRAWERS else
                      'reports/v2d_native_tap_integration_20261113/native_tap507_qualification.json')
        captured[str(controls)]=sha(controls)
        case=dict(clip_id=n,name=f'clip{n}_epic_persona20',embodiment='g1',implementation='current',
            controls_manifest=str(controls),profile_handoff=str((folder/'public_input.json').resolve()),
            staging_root='/home/haichao/code/persona_pilot_staging',runtime_root='/home/haichao/code/PersonaRobotBench',
            backend='codex',model='gpt-6-astra',reasoning_effort='medium')
        cases.append(case);receipts.append(dict(clip_id=n,user_id=e['user_id'],source_sample=e['sample_id'],
            supports=[h['clip_id'] for h in histories],kind=criterion['kind'],criterion_sha256=sha(folder/'private_criterion.json'),
            public_input_sha256=sha(folder/'public_input.json'),validators=['load_public_handoff','validate_user_evidence','normalize_profile'],
            task=None,persona=None,physical=None))
    for p,h in captured.items():
        if sha(p)!=h:raise ValueError('Preparation input changed')
    write(out/'all20_cases.json',dict(description='Fixed20 source-history-conditioned development trials; no outcome inheritance.',cases=cases))
    write(out/'remaining19_cases.json',dict(description='Once each after first505 smoke; no scored-FAIL retries.',cases=[c for c in cases if c['clip_id']!=505]))
    receipt=dict(schema='epic_persona20.readiness.v1',status='SOURCE_CRITERIA_AND_PUBLIC_INPUTS_FROZEN',selected=list(SELECTED),rows=receipts,
        selection_rule='All12 previously qualified native drawer source IDs plus first8 qualified turn-on-tap IDs in ascending source order; selected for source RGB and executable controls, not new model outcome.',
        budgets=dict(drawers=dict(cases=12,max_requests=12,max_actions=30,simulation_seconds=100),
            taps=dict(cases=8,max_requests=4,max_actions=16,simulation_seconds=12),total_request_ceiling=176,active_cap_per_episode_s=900),
        source_annotations_sha256=sha(out/'source_annotations.json'),input_sha256=captured,
        private_criteria_never_policy_input=True,original_task_and_physical_unchanged=True,
        models=0,simulations=0,new_robot_outcomes_read=False)
    write(out/'readiness.json',receipt);return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();result=prepare(args.out);print(json.dumps(dict(status=result['status'],count=len(result['rows']))))
