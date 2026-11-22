"""Strict code/status/scalar whitelist for completed457 acceptance milestone."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
from b07_v2dfix_readiness import derive

PREFIX='reports/v2d_tasks/b07_v2dfix_20261111_m2'
SCRIPTS=('b07_v2dfix_control_grab457.py','b07_v2dfix_control_grab457_assess.py',
    'b07_v2dfix_control_grab457_postprocess.py','b07_v2dfix_control_grab457_materialize_evidence_v2.py',
    'b07_v2dfix_grab457_initial_inputs.py','b07_v2dfix_grab457_triple.py',
    'b07_v2dfix_clone457_plan.py','b07_v2dfix_review_grab.py','package_b07_v2dfix_m2_public.py')


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def require(v,m):
    if not v:raise ValueError(m)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];fix=root/'handoff/b07_20261108/reports/v2d_fix_20261111_01'
    matrix=fix/'acceptance_matrix_05/per_id.private.json';rows=read(matrix)
    require(len(rows)==50 and [x['id']for x in rows if x['data_status'].startswith('READY')]==[457,465],'Only two accepted IDs in M2')
    require(all(derive(x)['data_status']==x['data_status']for x in rows),'Readiness mismatch')
    require(all(x['persona_status']=='N/A'for x in rows),'Persona overlay mismatch')
    bundle=fix/'controls/grab457_wrong_goal_01';peer=fix/'persona/grab457_acceptance_review_01/independent_acceptance.private.json'
    require(sha(peer)=='9e6c0d82908d6671b9af20fc93e56cf5ff48efe4f8f7e32c43229e44679a2dff','Independent acceptance changed')
    require(read(peer)['status']=='APPROVED_READY_TASK_ONLY_WITHIN_DECLARED_SCOPE','Independent acceptance not approved')
    physical=read(bundle/'scoped_physical_triple_review.private.json');init=read(bundle/'root_initial_inputs_review_02/review.private.json')
    render=read(bundle/'replay/render.json');visual=read(bundle/'main_visual_review.private.json');plan=read(bundle/'plan.private.json')
    require(all(all(x['checks'].values())for x in physical['rows']),'Actual scoped role failed')
    require(init['status']=='EXACT_MEASURED_PRE_ADVANCE_INPUTS_AND_ORIGINAL_INITIAL_PHYSICAL_GATES_VERIFIED','Initial input review missing')
    require(visual['status']=='SIX_ACTUAL_DUAL_VIEW_SAMPLES_INSPECTED'and render['video_frames']==900,'Replay review missing')
    require(not a.output.exists(),'Fresh public snapshot required');files=a.output/'files';files.mkdir(parents=True);manifest=[]
    def add(path,data,kind):
        p=files/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
        manifest.append(dict(path=path,bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),
            git_blob_sha1=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest(),kind=kind))
    def text(name,data):add(PREFIX+'/'+name,(json.dumps(data,indent=2,ensure_ascii=False)+'\n').encode(),'safe_status_or_scalar_summary')
    for name in SCRIPTS:add('scripts/'+name,(root/'scripts'/name).read_bytes(),'authored_source_code')
    runtime=Path(plan['runtime']);sources=[]
    for name,digest in plan['runtime_files'].items():
        require(sha(runtime/name)==digest,'Actual runtime source changed:'+name)
        publish=name.endswith('.py');sources.append(dict(relative_path=name,sha256=digest,published_code=publish))
        if publish:add(PREFIX+'/runtime_grab457/'+name,(runtime/name).read_bytes(),'byte_exact_actual_runtime_source')
    text('runtime_source_manifest.json',sources)
    text('per_id_status.json',[dict(id=x['id'],data_status=x['data_status'],source_persona_status='N/A',
        persona_reason_codes=x['persona_reason_codes'],historical_model_outcomes=x['historical_model_outcomes'],
        display_task_name=x['display_task_name'],gates={k:v['status']for k,v in x['gates'].items()})for x in rows])
    proof=dict(id=457,new_actual_frames=14400,physics_hz=240,new_model_calls=0,
        role_scope='Correct adapted laptop; insufficient relative relocation. Wrong-object identity not tested.',
        actual_roles=[dict(role=x['role'],task=x['task_status'],task_checks=x['task_checks'],speed_cap_ratio=x['speed_cap_ratio'],
            maximum_world_penetration_m=x['world_maximum_observed_penetration_m'],native_component_status=x['native_component_status'],
            raw_physical_status_unchanged=x['raw_physical_status_unchanged'])for x in physical['rows']],
        scene_sha256=plan['scene_sha256'],frozen_contract_sha256=plan['frozen_contract_sha256'],
        actual_negative_episode_sha256=sha(Path(plan['output'])/'episode.json'),
        actual_negative_trace_sha256=sha(Path(plan['output'])/'measured_state.npz'),
        physical_scope=physical['scope'],geometry_cook_scope=physical['geometry_cook_scope'],
        pre_recorded_native_input_stages_exact=4,three_original_initial_physical_gates_pass=True,
        historical_strict_full480_history_identical=False,historical_strict_SDK_eligibility_flag_preserved_false=True,
        subsequent_object_history_max_position_difference_m=7.152557373046875e-7,
        subsequent_object_history_max_quaternion_component_difference=1.6093254089355469e-6,
        subsequent_object_history_max_sixD_velocity_component_difference=0.010149593465030193,
        subsequent_object_history_max_support_force_difference_N=0.15914058685302734,
        hidden_contact_cache_state='UNKNOWN_NOT_CLAIMED_IDENTICAL',new_numerical_equivalence_tolerance_added=False,
        replay_frames=900,replay_fps=15,replay_resolution=render['video_resolution'],replay_sha256=render['video_sha256'],
        actual_visual_samples=6,head_view_boundary='Object top is cropped in headRGB during lift; paired overview retains completeG1 andobject.',
        added_grip_faces_total_mass_kg=.3696,adapted_laptop_total_mass_kg=1.42520074,
        independent_acceptance_checks=280,independent_acceptance_sha256=sha(peer),private_data_payload_included=False)
    text('grab457_acceptance_scalars.json',proof)
    summary=dict(schema='b07_v2dfix_m2_public_summary.v1',milestone='v2d_fix_M2',owner='Zongtan Li',batch='B07',
        accepted_this_milestone_ids=[457],data_status_counts={'READY_TASK_ONLY':2,'NEEDS_EVIDENCE':48},
        ready_task_only_ids=[457,465],remaining_ids=[x['id']for x in rows if not x['data_status'].startswith('READY')],
        source_persona_counts={'N/A':50},qualified_source_behavioral_criteria=0,
        historical_evaluation_deliveries=50,historical_model_Task_PASS=0,historical_model_Task_FAIL=50,
        historical_model_Persona='UNVERIFIED_UNCHANGED',new_model_calls=0,global_goal_complete=False,
        local_declared_milestone_acceptance_complete=True,source_motion_or_timestamps_modified=False,
        task_or_physical_thresholds_changed=False,matrix_sha256=sha(matrix),
        private_evidence_locator='handoff/b07_20261108/reports/v2d_fix_20261111_01/controls/grab457_wrong_goal_01',
        previous_complete_milestone='b07_v2dfix_20261111_m1',
        pending='48 remaining actual reference/negative/scopedphysical/reproduction acceptances; N/A alone never grantsREADY.')
    text('summary.json',summary)
    readme='''# B07 v2d fix M2

ID457 completes all eight data gates as **READY_TASK_ONLY** within the declared simulated G1 grasp/lift/relocation task. Together with465, current data acceptance is **2/50**; the remaining48 are **NEEDS_EVIDENCE**. All50 source-persona assessments remain **N/A**, with zero qualified behavioral criteria. Historical model Task PASS remains0/50. The full B07 goal stays active.

The new14400-frame wrong-relative-goal control keeps the original457 driver bytes and all original release/physics settings, changing only the actual carry target from24cm to10cm. Exactly the two frozen20cm displacement predicates fail; the other nine pass. Correct and stationary controls retain their own actual native/speed/full-world evidence. Each role has14400 frames and61 collision shapes; all scoped simulation checks pass. The900-frame dual-view replay was fully decoded; six actual samples were inspected. The head view crops the object top during lift, while the overview retains the full robot and object.

Four measured native initialization stages before recorded physics match exactly. Subsequent480-frame robot/root/command/clock states match, but object contact histories differ. All three original frozen physical initialization gates were independently recomputed and pass. The old strict-history comparison and its false SDK eligibility flag remain intact. No new numerical tolerance is introduced; hidden contact-cache identity and bit-identical evolution are not claimed. Independent acceptance review passed280 checks.

The laptop includes two authored colliding grip faces adding0.3696kg; total adapted object mass is approximately1.4252kg. This is an explicit simulated fixture scope. Original model/source-human/persona outcomes, hardware equivalence and isolated motor torque are not inferred from it. Raw Physical labels and geometric-report-only acceptance flags remain unchanged.

## Reproduction

In the authorized private evidence installation, run:

```bash
python scripts/b07_v2dfix_review_grab.py --id 457 --kind measurement --output <unused-review.json>
python scripts/b07_v2dfix_grab457_initial_inputs.py --root <workspace> --output <unused-review-directory>
python scripts/b07_v2dfix_review_grab.py --id 457 --kind triple --output <another-unused-review.json>
python scripts/b07_v2dfix_clone457_plan.py --source <private457plan> --new-run <unused-run-directory>
```

The clone changes only output paths and prints the explicitly opted-in SDK command under a900-second process bound. It launches no simulator. Preserve old outputs; fresh execution needs its own full scoring, physical and replay review. Source paths and SHA-pinned licensed assets/calibration/SDK prerequisites are supplied by the private dependency manifest. Exact actual runtime source bytes are under `runtime_grab457`; replay helpers already published with M1 are unchanged. A foreign SDK installation has not been certified.

Only code, status, scalars and content digests are in this public snapshot. Raw trajectories, source-user records, model journals, licensed assets, SDK binaries and media stay in the authorized evidence installation. See `summary.json`, `per_id_status.json` and `grab457_acceptance_scalars.json`; M1 remains an immutable historical snapshot.
'''
    add(PREFIX+'/README.md',readme.encode(),'authored_milestone_description')
    # These local publication manifests are never included in the public tree.
    (a.output/'file_manifest.private.json').write_text(json.dumps(dict(schema='b07_v2dfix_public_whitelist.v1',
        count=len(manifest),files=manifest,producer_sha256=sha(__file__),global_goal_complete=False,
        no_raw_profile_or_trajectory_or_asset_or_media_payload=True),indent=2)+'\n')
    (a.output/'github_payload.private.json').write_text(json.dumps([dict(path=x['path'],
        content=base64.b64encode((files/x['path']).read_bytes()).decode(),git_blob_sha1=x['git_blob_sha1'],sha256=x['sha256'])for x in manifest])+'\n')
    print(json.dumps(dict(files=len(manifest),bytes=sum(x['bytes']for x in manifest),accepted_this_milestone=[457],
        total_READY_TASK_ONLY=2,remaining=48,published=False)))


if __name__=='__main__':main()
