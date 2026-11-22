#!/usr/bin/env python3
"""Build reviewed, robot-only ActionSense cohorts with explicit CFR/VFR clocks.

Separate from the frozen first-two package. CPU only; requires exact final
render + actual visual-review references. No solver, retiming or GPU inference.
"""
from pathlib import Path
from fractions import Fraction
import argparse
import json
import math
import shutil
import tempfile
import numpy as np

from build_shareable_humanoid_scene import checked, save, LOCAL_MARKERS
from build_shareable_signing_cohort import copy_shared, mesh_signature, PRIOR
from actionsense_reviewed_bundle_runtime import (ACTORS, FIELDS, SCHEMA, CLOCK_KINDS,
    sha, safe_path, epoch_seconds, validate_clock, probe_video, compose_sample,
    validate_inventory, matrices)

ROOT = Path(__file__).resolve().parents[1]
INPUT_SCHEMA = 'reviewed_actionsense_robot_bundle_inputs_v1'
EXCLUDED = {'S00_split2_label010', 'S00_split2_label026'}


def explicitly_inspected(review):
    """Accept the documented frozen review schemas; never infer review from a PNG."""
    if 'actual_visual_inspection' in review:
        return review['actual_visual_inspection'] is True
    if 'actually_opened_with_view_image' in review:
        return review['actually_opened_with_view_image'] is True
    return review.get('reviewer') in {
        'infra_control_review agent; images actually opened with view_image',
        'infra_control_review agent; contact sheets actually opened with view_image',
    }


def load_review_inputs(path):
    manifest = json.loads(Path(path).read_text())
    if manifest.get('schema') != INPUT_SCHEMA or not manifest.get('samples'):
        raise ValueError('Require explicit reviewed ActionSense input manifest')
    rows = manifest['samples']
    names = [r['sample_id'] for r in rows]
    if len(names) != len(set(names)) or EXCLUDED.intersection(names):
        raise ValueError('Duplicate sample or frozen AS2 sample must not be repackaged')
    for row in rows:
        if row.get('route') not in CLOCK_KINDS:
            raise ValueError('Explicit CFR or VFR route required')
        checked(row['evidence']); checked(row['visual_review'])
    return rows


def require_review(row, evidence_path, video, frames, source_indices):
    review_path = checked(row['visual_review'])
    review = json.loads(review_path.read_text())
    if (review.get('status') != 'PASS_SAMPLED_RENDER_VISIBILITY_ONLY'
            or review.get('sample_id') != row['sample_id'] or review.get('kind') != 'humanoid'
            or review.get('primary_metric') != 'NOT_EVALUATED'):
        raise ValueError('Require actual humanoid scoped review with no task-success claim')
    bound = review.get('render_evidence', review.get('vfr_evidence'))
    if not bound or checked(bound) != evidence_path:
        raise ValueError('Review must bind this exact final render, not an intermediate raster')
    if review.get('video') and checked(review['video']) != video:
        raise ValueError('Review video differs from final accepted video')
    if 'cpu_audit' in review:
        audit = json.loads(checked(review['cpu_audit']).read_text())
        if (audit.get('status') != 'PASS_CPU_SOURCE_FK_VIDEO_PENDING_ACTUAL_VISUAL_REVIEW'
                or audit.get('sample_id') != row['sample_id'] or audit.get('route') != row['route']
                or audit.get('kind') != 'humanoid' or audit.get('frames') != frames
                or checked(audit['evidence']) != evidence_path
                or checked(audit['video']) != video or audit.get('full_video_decode') != 'PASS'
                or audit.get('source_integer_epochs_unchanged') is not True):
            raise ValueError('Independent CPU/source/frame review binding differs')
        if not explicitly_inspected(review):
            raise ValueError('Prepared contact sheet is not actual visual inspection')
        entries = review['reviewed_frames']
        if entries != audit['prepared_visual_frames']:
            raise ValueError('Inspected images differ from independently prepared source frames')
        for entry in entries:
            offset = entry['offset']
            if type(offset) is not int or not 0 <= offset < frames or entry['source_frame_index'] != int(source_indices[offset]):
                raise ValueError('Visual image/source frame binding changed')
            checked(entry['image'])
        offsets = [e['offset'] for e in entries]
    else:
        if review.get('actual_visual_inspection') is not True or review.get('full_video_decode') != 'PASS':
            raise ValueError('Actual root visual inspection and full decode required')
        offsets = review.get('actually_viewed_frame_offsets')
    if (not isinstance(offsets,list) or any(type(i) is not int or not 0 <= i < frames for i in offsets)
            or len(set(offsets)) != len(offsets) or not {0,frames//2,frames-1}.issubset(offsets)):
        raise ValueError('Actual source first/middle/last inspection required')
    return review_path, offsets


def validate_native_gates(source):
    if (source.get('hand_fit_method') != 'deterministic_multistart_and_sequence_branch_selection_v1'
            or source.get('robust_repair',{}).get('status') != 'PASS_ROBUST_DIRECTION_AND_CONTINUITY_DIAGNOSTICS'
            or source.get('camera_registration_performed') is not False
            or source.get('source_rgb_inference_performed') is not False
            or source.get('world_coordinates_changed') is not False or source.get('world_scale') != 1.0):
        raise ValueError('Require source-bound robust native repair, not older same-ID bad hands')
    repair = source['robust_repair']
    checked(repair['direction_errors'])
    declared = repair['gates_declared_before_run']
    required = {'all_final_direction_max_deg':60., 'previously_severe_hand_final_max_deg':30.,
        'severe_baseline_definition_deg':90., 'palm_adjacent_step_deg':15.,
        'finger_adjacent_step_deg':8., 'finger_joint_speed_rad_s':6.,
        'source_frames_and_epochs_exact':True, 'source_native_observations_exact':True,
        'original_robot_limits_unchanged':True}
    if any(declared.get(k) != v for k,v in required.items()):
        raise ValueError('Robust hand acceptance thresholds changed')
    if repair['observed_native_direction_targets_changed'] or not repair['original_palm_pose_exact']:
        raise ValueError('Source directions or palm trajectory changed')
    for side in ('left','right'):
        hand = source['hands'][side]; gate=hand['direction_fit_gate']; speed=hand['finger_speed_gate']
        maximum = 30. if gate['previously_severe_hand'] else 60.
        if (gate['passed'] is not True or gate['maximum_allowed_deg'] != maximum
                or not math.isfinite(gate['maximum_actual_deg']) or gate['maximum_actual_deg'] > maximum
                or speed['passed'] is not True or speed['limit_rad_s'] != 6.
                or not math.isfinite(speed['maximum_actual_rad_s']) or speed['maximum_actual_rad_s'] > 6.+1e-7):
            raise ValueError('Robust native direction or speed gate not passed')


def load_source(row):
    """Validate the original loaders/entire input chain without modifying artifacts."""
    evidence_path = checked(row['evidence']); evidence=json.loads(evidence_path.read_text())
    refs=[evidence_path, checked(row['visual_review'])]
    if row['route'] == 'VFR':
        from finalize_actionsense_vfr import load_accepted_tracks, verify_retime, source_epochs
        from actionsense_native_vfr_humanoid import load_humanoid_tracks
        if (evidence.get('schema') != 'actionsense_native_vfr_accepted_v1'
                or evidence.get('status') != 'PASS_SOURCE_EPOCH_VIDEO_USD_AND_KINEMATIC_REPLAY'
                or evidence.get('kind') != 'humanoid'):
            raise ValueError('VFR requires final accepted epoch video and USD, not nominal raster')
        tracks = load_accepted_tracks(evidence_path)
        raster_path=checked(evidence['raster_evidence']); raster=json.loads(raster_path.read_text())
        video=checked(evidence['actual_video']); scene=checked(evidence['animated_usd'])
        epochs=source_epochs(tracks)
        # Revalidate the retimer's source frame-order/PTS/hash proof as well as current PTS.
        verify_retime(checked(evidence['video_retime_evidence']),Path(raster['video']),epochs)
        refs += [raster_path, checked(evidence['video_retime_evidence'])]
    else:
        from actionsense_direct_native_humanoid import load_humanoid_tracks
        raster=evidence; raster_path=evidence_path
        video=checked({'path':raster['video'],'sha256':raster['video_sha256']})
        scene=checked({'path':raster['animated_usd'],'sha256':raster['animated_usd_sha256']})
    fit_path=checked(raster['humanoid_retarget_evidence']); fit=json.loads(fit_path.read_text())
    expected_route='actionsense_native_vfr' if row['route']=='VFR' else 'actionsense_direct_native'
    if (fit.get('status') != 'PASS_KINEMATIC_TARGET_FIT' or fit.get('source_route') != expected_route
            or fit['target_fit_gate'].get('passed') is not True):
        raise ValueError('Accepted route-specific humanoid fit required')
    tracks=load_humanoid_tracks(fit_path)
    if set(tracks.actors) != set(ACTORS):
        raise ValueError('Only G1 and the two mounted robot hands are allowed')
    n=tracks.frame_count
    if (raster.get('status') != 'PASS_PENDING_VISUAL_INSPECTION'
            or raster.get('source_frames') != n or raster.get('frames_written') != n
            or raster.get('full_source_sequence_rendered') is not True
            or raster.get('rendered_source_offsets') != list(range(n))
            or raster.get('environment_kind') != 'none_neutral_renderer_background'
            or raster.get('source_environment_reconstructed') is not False
            or raster.get('physics_evaluated') is not False
            or raster.get('primary_metric',{}).get('status') != 'NOT_EVALUATED'):
        raise ValueError('Full neutral humanoid render without scene/physics claims required')
    if any(raster.get(k) != tracks.metadata.get(k) for k in ('sample_id','user_id','semantic_action')) or raster['sample_id'] != row['sample_id']:
        raise ValueError('Source identity/action differs')
    motion_path=checked(fit['motion'])
    with np.load(motion_path,allow_pickle=False) as z:
        arrays={k:z[k].copy() for k in FIELDS}; excluded=sorted(set(z.files)-set(FIELDS))
    config=json.loads(checked(fit['config']).read_text())
    native_path=checked(config['direct_native_source']); native=json.loads(native_path.read_text())
    validate_native_gates(native)
    with np.load(checked(native['motion']),allow_pickle=False) as z:
        if (not np.array_equal(z['source_camera_epoch_ns'],arrays['source_timestamps_ns'])
                or not np.array_equal(z['source_frame_indices'],arrays['source_frame_indices'])
                or not np.array_equal(z['timestamps_seconds'],arrays['target_times_seconds'])):
            raise ValueError('Native-to-humanoid original clock changed')
    if (native['sample_id'] != row['sample_id'] or native['user_id'] != raster['user_id']
            or native['action'] != raster['semantic_action'] or native['frames'] != n):
        raise ValueError('Native evidence source identity differs')
    manifest=checked(native['source_manifest']); m=json.loads(manifest.read_text())
    source_rows=[r for r in m['samples'] if r['sample_id']==row['sample_id']]
    if len(source_rows)!=1:
        raise ValueError('Original manifest identity ambiguous')
    src=source_rows[0]
    if (src['user_id'] != native['user_id'] or src['action'] != native['action']
            or src['explicit_persona'] != native['explicit_persona']
            or src['explicit_persona'] != fit['metadata']['explicit_persona']
            or src.get('condition',{}) != native['temporary_condition']
            or src['license'] != 'CC BY-NC-SA 4.0'):
        raise ValueError('Released identity/persona/condition/license differs')
    review_path,offsets=require_review(row,evidence_path,video,n,arrays['source_frame_indices'])
    refs += [fit_path,motion_path,checked(fit['config']),native_path,checked(native['motion']),manifest,video,scene]
    return dict(row=row,evidence=evidence,evidence_path=evidence_path,raster=raster,raster_path=raster_path,
        fit=fit,fit_path=fit_path,tracks=tracks,arrays=arrays,excluded=excluded,native=native,native_path=native_path,
        manifest=manifest,manifest_data=m,source=src,video=video,scene=scene,review_path=review_path,
        reviewed_offsets=offsets,original_checks=[(p,sha(p)) for p in refs])


def make_clock(video,arrays,fps,route):
    probe=probe_video(video); epochs=arrays['source_timestamps_ns']; times=epoch_seconds(epochs)
    pts=probe['pts']; tb=Fraction(probe['stream']['time_base'])
    errors=[abs(Fraction(p)*tb*1000000000-(int(e)-int(epochs[0]))) for p,e in zip(pts,epochs)]
    return {'schema':'actionsense_portable_video_clock_v1','route':route,'frames':len(epochs),
        'video_sha256':sha(video),'source_timestamps_ns':epochs.tolist(),
        'source_frame_indices':arrays['source_frame_indices'].tolist(),
        'time_base':probe['stream']['time_base'],'stream':probe['stream'],'pts':pts,
        'video_clock_exact_capture_epochs':False,
        'maximum_encoded_pts_capture_error_ns':float(max(errors)),
        'maximum_pts_rounding_error_ns':float(max(errors)) if route=='VFR' else None,
        'lossless_decoded_frame_order_verified':route=='VFR',
        'nominal_cfr_max_capture_time_error_s':float(np.max(abs(times-np.arange(len(epochs))/fps))),
        'clock_note':('Reviewed nominal CFR media; original capture timing differs by up to the reported <=1ms. '
            'Robot NPZ/USD sample instants retain exact original epochs.' if route=='CFR' else
            'Final reviewed VFR media retains all capture frames at their nearest-microsecond PTS, '
            'with no frame interpolation/drop/duplication; rounding is <=500ns. Robot NPZ/USD epochs remain exact.'),
        'terminal_frame_duration':'UNMEASURED_CAPTURE_END; container duration is an encoding choice, not source exposure.'}


def validate_bundle(output):
    from pxr import Sdf,UsdGeom,UsdUtils
    output=Path(output).resolve();catalog=validate_inventory(output)
    if catalog.get('schema') != SCHEMA or not catalog['samples']:
        raise ValueError('Mixed-clock package schema required')
    keys=[r['key'] for r in catalog['samples']]
    if len(keys)!=len(set(keys)) or any(k.split('/')[-1] in EXCLUDED for k in keys):
        raise ValueError('Duplicate or historical AS2 sample')
    for p in output.rglob('*'):
        if p.is_file() and (p.stat().st_size>=50_000_000 or any(m.encode() in p.read_bytes() for m in LOCAL_MARKERS)):
            raise ValueError('Oversized or private-path-bearing portable file')
    layers,assets,missing=UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(safe_path(output,catalog['scene_template']))))
    if assets or missing or len(layers)!=27:
        raise ValueError('Unexpected shared model dependency graph')
    for layer in layers:
        if not Path(layer.realPath).resolve().is_relative_to(output):raise ValueError('External model dependency')
        if any(Path(r).is_absolute() or '://' in r for r in layer.GetExternalReferences()):raise ValueError('Nonrelative model reference')
        if layer.ListAllTimeSamples():raise ValueError('Shared model contains animation')
    count=frames=0;maximum=0.;routes={'CFR':0,'VFR':0};timing=[]
    for row in catalog['samples']:
        stage,sample,arrays=compose_sample(output,row['key']);n=sample['frames'];tc=arrays['target_times_seconds']*sample['fps']
        if stage.GetEndTimeCode()!=tc[-1] or stage.GetTimeCodesPerSecond()!=sample['fps']:
            raise ValueError('Exact source clock lost')
        if set(p.GetName() for p in stage.GetDefaultPrim().GetChildren())!={'Actors','Camera','ActorDisplayLight'}:
            raise ValueError('Non-robot scene included')
        expected={a:matrices(arrays[a+'_positions_m'],arrays[a+'_quaternions_wxyz']) for a in ACTORS}
        for actor in ACTORS:
            for i,name in enumerate(arrays[actor+'_link_names'].tolist()):
                prim=stage.GetPrimAtPath(catalog['actor_prim_paths'][actor][name])
                if prim.GetAttribute('xformOp:transform').GetTimeSamples()!=tc.tolist():
                    raise ValueError('Source epoch sample omitted or flattened')
                for f,t in enumerate(tc):
                    actual=np.asarray(UsdGeom.XformCache(float(t)).GetLocalToWorldTransform(prim)).T
                    error=float(np.abs(actual-expected[actor][f,i]).max());maximum=max(maximum,error);count+=1
                    if error>1e-6:raise ValueError('Portable robot state changed')
        frames+=n;routes[sample['video_clock_route']]+=1
        timing.append({'sample_id':sample['sample_id'],'route':sample['video_clock_route'],'frames':n,
            'nominal_cfr_max_capture_time_error_s':sample['nominal_cfr_max_capture_time_error_s'],
            'USD_source_relative_epochs_exact':True,'actual_video_pts_verified':True})
    return {'status':'PASS_PORTABLE_REVIEWED_ROBOT_AND_EXACT_EPOCH_CPU','samples':len(keys),'source_frames':frames,
        'world_transform_comparisons':count,'maximum_matrix_abs_error':maximum,'routes':routes,'timing':timing,
        'shared_usd_dependencies':27,'external_dependencies':0,'human_target_arrays_included':False,'source_media_included':False,
        'files':sum(p.is_file() for p in output.rglob('*')),'bytes':sum(p.stat().st_size for p in output.rglob('*') if p.is_file()),
        'physics_evaluated':False,'primary_metric':'NOT_EVALUATED'}


def build(review_manifest,output):
    from pxr import Usd,UsdGeom
    rows=load_review_inputs(review_manifest)
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Fresh output required; never overwrite previous packages')
    # Preflight every accepted identity/review before any packaging or copying.
    sources=[load_source(row) for row in rows]
    output.mkdir(parents=True);expected_meshes=copy_shared(output)
    prior=json.loads((PRIOR/'sample.json').read_text())
    with np.load(PRIOR/'robot_motion.npz',allow_pickle=False) as z:
        shared={a:z[a+'_link_names'].tolist() for a in ACTORS}
    catalog={'schema':SCHEMA,'scene_template':'shared/robots.usda','actor_prim_paths':prior['actor_prim_paths'],
        'actor_link_names':shared,'primary_metric':'NOT_EVALUATED','samples':[]}
    source_checks=[(Path(review_manifest).resolve(),sha(review_manifest))];provenance=[];comparisons=0
    for item in sources:
        row=item['row'];src=item['source'];arrays=item['arrays'];fit=item['fit'];raster=item['raster'];native=item['native']
        n=item['tracks'].frame_count;fps=float(raster['source_fps']);route=row['route']
        stage=Usd.Stage.Open(str(item['scene']))
        if not stage or mesh_signature(stage)!=expected_meshes:
            raise ValueError('Shared robot geometry differs from accepted scene')
        sample_times=arrays['target_times_seconds']*fps if route=='VFR' else np.arange(n,dtype=float)
        if (UsdGeom.GetStageUpAxis(stage)!='Z' or UsdGeom.GetStageMetersPerUnit(stage)!=1.
                or stage.GetTimeCodesPerSecond()!=fps or stage.GetEndTimeCode()!=sample_times[-1]):
            raise ValueError('Original animation coordinate/clock contract differs')
        for actor in ACTORS:
            if arrays[actor+'_link_names'].tolist()!=shared[actor]:raise ValueError('Shared robot physical link mismatch')
            expected=matrices(arrays[actor+'_positions_m'],arrays[actor+'_quaternions_wxyz'])
            for i,name in enumerate(shared[actor]):
                prim=stage.GetPrimAtPath(prior['actor_prim_paths'][actor][name])
                if not prim or prim.GetAttribute('xformOp:transform').GetTimeSamples()!=sample_times.tolist():
                    raise ValueError('Original accepted USD frame coverage differs')
                for f,t in enumerate(sample_times):
                    actual=np.asarray(UsdGeom.XformCache(float(t)).GetLocalToWorldTransform(prim)).T
                    if np.max(abs(actual-expected[f,i]))>1e-6:raise ValueError('Original accepted USD state differs')
                    comparisons+=1
        relative='samples/'+row['sample_id'];directory=output/relative;directory.mkdir(parents=True)
        np.savez_compressed(directory/'robot_motion.npz',**arrays)
        with np.load(directory/'robot_motion.npz',allow_pickle=False) as z:
            if set(z.files)!=set(FIELDS) or any(not np.array_equal(z[k],arrays[k]) for k in FIELDS):
                raise ValueError('Robot-only arrays changed during extraction')
        shutil.copyfile(item['video'],directory/'replay.mp4')
        clock=make_clock(item['video'],arrays,fps,route)
        persona_evidence={k:{a:b for a,b in v.items() if a!='source_file'} for k,v in src['persona_evidence'].items()}
        sample={'key':'actionsense/'+row['sample_id'],'dataset':'actionsense','sample_id':row['sample_id'],
            'user_id':src['user_id'],'semantic_action':src['action'],
            'instruction':src.get('instruction',src['action']),
            'instruction_origin':'source manifest instruction' if 'instruction' in src else 'unchanged released action label used as instruction',
            'explicit_persona':src['explicit_persona'],'persona_evidence':persona_evidence,
            'latent_style':None,'action_condition':src.get('condition',{}),
            'user_history':[{'sample_id':r['sample_id'],'semantic_action':r['action']} for r in item['manifest_data']['samples']
                if r['user_id']==src['user_id'] and r['sample_id']!=src['sample_id']],
            'history_scope':'Same anonymous-user released action labels only; no chronological inference or raw survey workbook.',
            'frames':n,'fps':fps,'clock_kind':CLOCK_KINDS[route],'video_clock_route':route,'timing_kind':clock['clock_note'],
            'source_epoch_origin_ns':int(arrays['source_timestamps_ns'][0]),'source_frame_indices':arrays['source_frame_indices'].tolist(),
            'nominal_cfr_max_capture_time_error_s':clock['nominal_cfr_max_capture_time_error_s'],
            'motion':relative+'/robot_motion.npz','video':relative+'/replay.mp4','video_sha256':sha(item['video']),
            'video_clock':relative+'/video_clock.json','camera':raster['camera'],
            'overall_status':'PARTIAL_NATIVE_SENSOR_AND_ROBOT_MORPHOLOGY_FIDELITY',
            'kinematic_target_fit':fit['target_fit_gate'],'requires_model_inference_label':False,
            'native_finger_quality':{side:{'direction_gate':native['hands'][side]['direction_fit_gate'],
                'speed_gate':native['hands'][side]['finger_speed_gate'],
                'direction_summary':native['hands'][side]['post_regularization_direction_errors']['all_errors']}
                for side in ('left','right')},
            'robot_embodiment':'custom G1 29DOF plus wrist-mounted Sharpa hands','environment_kind':'neutral_robot_display',
            'source_environment_reconstructed':False,'source_video_included':False,'source_texture_included':False,
            'physics_evaluated':False,'primary_metric':'NOT_EVALUATED',
            'limitations':['Native sensor directions and derived robot poses are not anatomical ground truth.',
                'No original kitchen, tool, food, task object or observed support surface is included.',
                'Only declared sampled images received actual visual inspection; hidden finger fidelity, contact, balance and personalized task success remain unverified.',
                'USD samples retain exact original capture epochs. The loader uses held interpolation; an external USD viewer must explicitly select held interpolation if it displays between captured samples.',
                clock['clock_note'],clock['terminal_frame_duration']]}
        validate_clock(sample,arrays,clock)
        save(directory/'sample.json',sample);save(directory/'video_clock.json',clock)
        hashes={'source_final_evidence_sha256':sha(item['evidence_path']),'source_visual_review_sha256':sha(item['review_path']),
            'source_retarget_sha256':sha(item['fit_path']),'source_mixed_motion_sha256':fit['motion']['sha256'],
            'source_native_robust_evidence_sha256':sha(item['native_path']),'source_manifest_sha256':sha(item['manifest']),
            'source_animated_usd_sha256':sha(item['scene']),'source_video_sha256':sha(item['video'])}
        save(directory/'provenance.json',{**hashes,'reviewed_source_offsets':item['reviewed_offsets'],
            'robot_motion_fields':list(FIELDS),'excluded_motion_fields':item['excluded'],
            'robot_motion_arrays_unchanged':True,'source_epoch_arrays_unchanged':True,'human_native63_targets_or_raw_surveys_included':False,
            'source_license':'CC BY-NC-SA 4.0','source_url':'https://action-sense.csail.mit.edu/index.html#usage'})
        catalog['samples'].append({'key':sample['key'],'metadata':relative+'/sample.json','overall_status':sample['overall_status'],
            'frames':n,'fps':fps,'video_clock_route':route})
        source_checks.extend(item['original_checks']);provenance.append({'sample_id':row['sample_id'],**hashes})
    save(output/'catalog.json',catalog)
    runtime=ROOT/'scripts/actionsense_reviewed_bundle_runtime.py';shutil.copyfile(runtime,output/'load_sample.py')
    shutil.copytree(ROOT/'examples/real_human/actionsense_s00_slice_completed/licenses',output/'licenses')
    (output/'README.md').write_text(README);(output/'THIRD_PARTY_NOTICES.md').write_text(NOTICES)
    save(output/'provenance.json',{'review_manifest_sha256':sha(review_manifest),'runtime_sha256':sha(runtime),
        'shared_assets_source':'examples/real_human/wlasl_07069_humanoid/scene/assets',
        'shared_asset_inventory_sha256':sha(PRIOR/'checksums.json'),'source_artifacts_modified':False,
        'no_new_reconstruction_or_IK':True,'source_world_scale':1.,'source_world_transform':'identity',
        'changes':'Filter only unchanged robot arrays; compose original states at exact source epoch instants. Copy the individually reviewed final CFR/VFR videos byte-for-byte.',
        'sources':provenance})
    save(output/'checksums.json',{'algorithm':'sha256','files':[{'path':str(p.relative_to(output)),'bytes':p.stat().st_size,'sha256':sha(p)}
        for p in sorted(output.rglob('*')) if p.is_file()]})
    report=validate_bundle(output)
    with tempfile.TemporaryDirectory(prefix='actionsense-mixed-clock-isolated-') as tmp:
        relocated=Path(tmp)/'bundle';shutil.copytree(output,relocated);report['relocated_validation']=validate_bundle(relocated)
    if any(sha(p)!=h for p,h in source_checks):raise ValueError('Source input changed during build')
    report.update(original_accepted_usd_pose_comparisons=comparisons,source_files_unchanged=True,
        isaac_load_smoke='NOT_ATTEMPTED_PENDING_ROOT_GPU_WINDOW',checksums_sha256=sha(output/'checksums.json'))
    return report


NOTICES='''# Third-party notices

ActionSense-derived robot motion, mapped anonymous-user metadata and rendered
media: **CC BY-NC-SA 4.0**. Credit Joseph DelPreto et al., ActionSense, NeurIPS
Datasets and Benchmarks 2022. https://action-sense.csail.mit.edu/index.html#usage
Noncommercial use, attribution and share-alike apply to derived data. The exact
license text is retained in licenses/CC-BY-NC-SA-4.0.txt.
Changes: source clip selection, released sensor-driven robot retargeting,
robust finger fitting and G1/Sharpa kinematic replay. Robot poses and integer
capture epochs are copied unchanged from reviewed derived results.

Unitree G1 geometry: BSD-3-Clause, Copyright (c) 2016-2022 HangZhou YuShu
TECHNOLOGY CO.,LTD.; Sharpa geometry: Apache-2.0, Copyright 2025 Sharpa Group.
Their licenses and both Sharpa notices are retained in licenses/; separate
vendor assets retain their own terms. Assets originate from NVIDIA Video-to-Data
8c778f905cb35f76f8e6cd6e2ea486da4fb9e0ef, https://github.com/nvidia-isaac/video_to_data.
The custom G1/Sharpa assembly has no vendor certification or endorsement.

No source RGB, background texture, human native63 targets, raw surveys,
MHR/MANO/SMPL-X model, checkpoint or Isaac binary is included. Only released
fields mapped to each anonymous subject appear as persona, with source mapping
citations. Missing fields stay missing. Obtain Isaac separately.
'''
README='''# Reviewed ActionSense robot motion with original capture clocks

Each sample includes a G1 + wrist-mounted Sharpa replay, unchanged robot-only
arrays, anonymous subject/action/persona metadata and exact integer capture
epochs. One shared robot asset set is used. No kitchen, knife, food, support
surface or physical task interaction is supplied. Earlier packages are unchanged.

```bash
python load_sample.py --list
python load_sample.py --sample actionsense/SAMPLE_ID --export-usd NEW_REPLAY.usda
python load_sample.py --sample actionsense/SAMPLE_ID --headless --snapshots NEW_OUTPUT
```

Use USD Python, NumPy and ffprobe for CPU validation/export, and a separately
installed Isaac Sim for snapshots. Keep this entire package together. No source
dataset, human model, inference API or checkpoint is required. The shared model
alone has no animation; load_sample.py composes a selected motion.

The NPZ and USD retain exact original capture epochs and source-frame order.
Every video has an explicit route and a checksum-bound video_clock.json, verified
against its actual per-frame PTS by ffprobe. CFR videos retain their original
nominal frame rate, with a measured capture-time deviation no larger than 1 ms;
they are **not exact capture-time videos**. VFR videos preserve every source frame
at the nearest-microsecond timestamp (at most 500 ns rounding), without filling
gaps or duplicating/dropping/interpolating frames. A terminal frame's true capture
end/exposure is unknown; the container duration is not a measurement of it.

The loader selects held interpolation between USD samples. This is a playback
choice, not an observed intermediate pose; external USD viewers must likewise
select held interpolation. Original sample matrices and exact sample times are
validated in-place and after relocation. These checks are not dynamic simulation.

Persona contains only genuinely mapped released metadata and same-user action
labels. Raw survey workbooks and human targets are excluded. Native sensor errors,
missing distal endpoints and robot morphology mismatch remain **PARTIAL**.
Sampled visibility, smoothness and wrist fit do not establish fine finger accuracy,
contact, balance or personalized task success; the primary metric is
**NOT_EVALUATED**. See individual provenance, limitations and dataset/vendor terms.
'''

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--review-manifest',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True);p.add_argument('--validate',action='store_true');a=p.parse_args()
    if not a.validate and a.review_manifest is None:p.error('--review-manifest required for build')
    result=validate_bundle(a.output) if a.validate else build(a.review_manifest,a.output)
    save(a.report,result);print(json.dumps(result,indent=2))
