#!/usr/bin/env python3
"""Build the two reviewed robust ActionSense robot-only replays, CPU only.

Uses the direct-native source validator and an independent exact-epoch runtime.
No historical package, source data, solver, worker or Git state is modified.
"""
from pathlib import Path
import argparse
import json
import shutil
import tempfile
import numpy as np

from build_shareable_humanoid_scene import checked, save, LOCAL_MARKERS
from build_shareable_signing_cohort import copy_shared, mesh_signature, PRIOR, reviewed_offsets
from actionsense_bundle_runtime import ACTORS, FIELDS, sha, safe_path, compose_sample, validate_inventory, matrices
from actionsense_direct_native_humanoid import load_humanoid_tracks

ROOT=Path(__file__).resolve().parents[1]
REVIEW=ROOT/'reports/actionsense_robust_first2_replays.json'
EXPECTED=('S00_split2_label010','S00_split2_label026')


def require_review(row,render_path,render,review):
    if (row['sample_id'] not in EXPECTED or render['dataset']!='actionsense' or render['user_id']!='S00'
            or render['sample_id']!=row['sample_id'] or review['sample_id']!=row['sample_id']):
        raise ValueError('Unexpected reviewed identity')
    if (review['status']!='PASS_SAMPLED_RENDER_VISIBILITY_ONLY' or not review['actual_visual_inspection']
            or checked(review['render_evidence'])!=render_path
            or review['full_video_decode']!='PASS' or review['source_identity_clock_and_all_frame_robot_fk']!='PASS'):
        raise ValueError('Actual source-bound visual and all-frame review required')
    if (render['status']!='PASS_PENDING_VISUAL_INSPECTION' or render['source_frames']!=176
            or render['source_fps']!=22 or render['frames_written']!=176 or not render['full_source_sequence_rendered']
            or render['rendered_source_offsets']!=list(range(176))
            or render['environment_kind']!='none_neutral_renderer_background'
            or render['source_environment_reconstructed'] or render['physics_evaluated']
            or render['primary_metric']['status']!='NOT_EVALUATED'):
        raise ValueError('Wrong render scope, sequence coverage or success claim')
    return reviewed_offsets(review,176)


def filter_motion(source,destination):
    with np.load(source,allow_pickle=False) as z:
        values={k:z[k].copy()for k in FIELDS}
        excluded=sorted(set(z.files)-set(FIELDS))
    epochs=values['source_timestamps_ns']
    if epochs.dtype!=np.dtype('int64') or epochs.shape!=(176,) or np.any(np.diff(epochs)<=0):
        raise ValueError('Original integer capture epochs required')
    times=(epochs-epochs[0])/1e9
    if not np.array_equal(times,values['target_times_seconds']) or not np.array_equal(times,values['source_timestamps_seconds']):
        raise ValueError('Original source seconds and epochs differ')
    if np.max(np.abs(times-np.arange(176)/22))>.001:
        raise ValueError('VFR source is outside this narrowly scoped CFR-compatible bundle')
    np.savez_compressed(destination,**values)
    with np.load(destination,allow_pickle=False) as z:
        if set(z.files)!=set(FIELDS) or any(not np.array_equal(z[k],values[k])for k in FIELDS):
            raise ValueError('Published robot state/clock changed')
    return values,excluded


def validate_bundle(output):
    from pxr import Sdf,UsdGeom,UsdUtils
    output=Path(output).resolve();catalog=validate_inventory(output)
    if [r['key']for r in catalog['samples']]!=['actionsense/'+s for s in EXPECTED]:
        raise ValueError('Unexpected source cohort')
    for p in output.rglob('*'):
        if p.is_file() and (p.stat().st_size>=50_000_000 or any(m.encode()in p.read_bytes()for m in LOCAL_MARKERS)):
            raise ValueError('Oversized or private-path-bearing bundle file')
    layers,assets,missing=UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(safe_path(output,catalog['scene_template']))))
    if assets or missing or len(layers)!=27:raise ValueError('Unexpected model dependency graph')
    for layer in layers:
        if not Path(layer.realPath).resolve().is_relative_to(output):raise ValueError('External model dependency')
        if any(Path(r).is_absolute()or'://'in r for r in layer.GetExternalReferences()):raise ValueError('Nonrelative model reference')
        if layer.ListAllTimeSamples():raise ValueError('Shared model contains old animation')
    comparisons=0;maximum=0.;timing=[]
    for row in catalog['samples']:
        stage,sample,arrays=compose_sample(output,row['key']);n=sample['frames'];tc=arrays['target_times_seconds']*sample['fps']
        if stage.GetEndTimeCode()!=tc[-1] or stage.GetTimeCodesPerSecond()!=sample['fps']:raise ValueError('Exact source clock lost')
        if set(p.GetName()for p in stage.GetDefaultPrim().GetChildren())!={'Actors','Camera','ActorDisplayLight'}:raise ValueError('Non-robot scene included')
        expected={a:matrices(arrays[a+'_positions_m'],arrays[a+'_quaternions_wxyz'])for a in ACTORS}
        for actor in ACTORS:
            for i,name in enumerate(arrays[actor+'_link_names'].tolist()):
                prim=stage.GetPrimAtPath(catalog['actor_prim_paths'][actor][name])
                if prim.GetAttribute('xformOp:transform').GetTimeSamples()!=tc.tolist():raise ValueError('Source epoch sample omitted or flattened')
                for f,t in enumerate(tc):
                    actual=np.asarray(UsdGeom.XformCache(float(t)).GetLocalToWorldTransform(prim)).T
                    error=float(np.abs(actual-expected[actor][f,i]).max());maximum=max(maximum,error);comparisons+=1
                    if error>1e-6:raise ValueError('Portable robot state changed')
        timing.append({'sample_id':sample['sample_id'],'frames':n,'nominal_mp4_max_capture_time_error_s':sample['nominal_mp4_max_capture_time_error_s'],'USD_source_relative_epochs_exact':True})
    return {'status':'PASS_PORTABLE_ROBOT_AND_EXACT_EPOCH_CPU','samples':2,'source_frames':352,'world_transform_comparisons':comparisons,'maximum_matrix_abs_error':maximum,
            'shared_usd_dependencies':27,'external_dependencies':0,'human_target_arrays_included':False,'source_media_included':False,'timing':timing,
            'files':sum(p.is_file()for p in output.rglob('*')),'bytes':sum(p.stat().st_size for p in output.rglob('*')if p.is_file()),'physics_evaluated':False,'primary_metric':'NOT_EVALUATED'}


def build(output):
    from pxr import Usd,UsdGeom
    review= json.loads(REVIEW.read_text())
    if review['status']!='PASS_REPAIRED_FIRST_TWO_REPLAY_AND_SCOPED_VISUAL_CHECKS' or [r['sample_id']for r in review['samples']]!=list(EXPECTED):
        raise ValueError('Need the exact frozen robust source cohort')
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Fresh bundle required')
    output.mkdir(parents=True);expected_meshes=copy_shared(output)
    prior=json.loads((PRIOR/'sample.json').read_text())
    with np.load(PRIOR/'robot_motion.npz',allow_pickle=False)as z:shared={a:z[a+'_link_names'].tolist()for a in ACTORS}
    catalog={'schema_version':1,'scene_template':'shared/robots.usda','actor_prim_paths':prior['actor_prim_paths'],'actor_link_names':shared,'primary_metric':'NOT_EVALUATED','samples':[]}
    original_checks=[];sources=[];original_usd_comparisons=0
    for row in review['samples']:
        rp=checked(row['humanoid_render']);vp=checked(row['humanoid_visual_review']);tp=checked(row['humanoid_fit'])
        render=json.loads(rp.read_text());vr=json.loads(vp.read_text());fit=json.loads(tp.read_text());offsets=require_review(row,rp,render,vr)
        if fit['source_route']!='actionsense_direct_native' or fit['status']!='PASS_KINEMATIC_TARGET_FIT' or not fit['target_fit_gate']['passed']:
            raise ValueError('Wrong source route or failed humanoid fit')
        if checked(render['humanoid_retarget_evidence'])!=tp:raise ValueError('Render/fit binding differs')
        tracks=load_humanoid_tracks(tp)  # Direct-native loader; no signing compatibility coercion.
        if set(tracks.actors)!=set(ACTORS)or tracks.frame_count!=176:raise ValueError('Wrong actors or frames')
        mp=checked(fit['motion']);scene=checked({'path':render['animated_usd'],'sha256':render['animated_usd_sha256']})
        stage=Usd.Stage.Open(str(scene))
        if mesh_signature(stage)!=expected_meshes:raise ValueError('Shared G1/Sharpa mesh differs from accepted scene')
        video=checked({'path':render['video'],'sha256':render['video_sha256']})
        meta=fit['metadata'];manifest=checked({'path':meta['source_manifest'],'sha256':meta['source_manifest_sha256']});m=json.loads(manifest.read_text())
        source_rows=[r for r in m['samples']if r['sample_id']==row['sample_id']]
        if len(source_rows)!=1:raise ValueError('Source identity ambiguous')
        src=source_rows[0]
        if src['user_id']!=render['user_id']or src['action']!=render['semantic_action']or src['explicit_persona']!=meta['explicit_persona']or src['license']!='CC BY-NC-SA 4.0':
            raise ValueError('Source identity/persona/license mismatch')
        relative='samples/'+row['sample_id'];directory=output/relative;directory.mkdir(parents=True)
        arrays,excluded=filter_motion(mp,directory/'robot_motion.npz')
        for a in ACTORS:
            if arrays[a+'_link_names'].tolist()!=shared[a]:raise ValueError('Shared physical links differ')
            expected=matrices(arrays[a+'_positions_m'],arrays[a+'_quaternions_wxyz'])
            for i,name in enumerate(shared[a]):
                prim=stage.GetPrimAtPath(prior['actor_prim_paths'][a][name])
                if not prim or prim.GetAttribute('xformOp:transform').GetTimeSamples()!=list(range(176)):raise ValueError('Accepted CFR scene coverage differs')
                for f in range(176):
                    actual=np.asarray(UsdGeom.XformCache(float(f)).GetLocalToWorldTransform(prim)).T
                    if np.max(np.abs(actual-expected[f,i]))>1e-6:raise ValueError('Original accepted USD state differs from robot motion')
                    original_usd_comparisons+=1
        shutil.copyfile(video,directory/'replay.mp4')
        persona_evidence={k:{a:b for a,b in v.items()if a!='source_file'}for k,v in src['persona_evidence'].items()}
        sample={'key':'actionsense/'+row['sample_id'],'dataset':'actionsense','sample_id':row['sample_id'],'user_id':src['user_id'],'semantic_action':src['action'],'instruction':src['instruction'],
                'explicit_persona':src['explicit_persona'],'persona_evidence':persona_evidence,'latent_style':None,'action_condition':src.get('condition',{}),
                'user_history':[{'sample_id':r['sample_id'],'semantic_action':r['action']}for r in m['samples']if r['user_id']==src['user_id']and r['sample_id']!=src['sample_id']],
                'history_scope':'Same anonymous-user released action labels only. No temporal ordering, learned style, histories of other users or original survey workbook included.',
                'frames':176,'fps':22.,'clock_kind':'exact_capture_epochs_cfr_compatible','timing_kind':'USD retains exact released capture epochs; included reviewed MP4 is nominal22fps, with separately measured submillisecond deviation.',
                'source_epoch_origin_ns':int(arrays['source_timestamps_ns'][0]),'source_frame_indices':arrays['source_frame_indices'].tolist(),
                'nominal_mp4_max_capture_time_error_s':float(np.max(np.abs(arrays['target_times_seconds']-np.arange(176)/22))),
                'motion':relative+'/robot_motion.npz','video':relative+'/replay.mp4','video_sha256':sha(video),'camera':render['camera'],
                'overall_status':'PARTIAL_NATIVE_SENSOR_AND_ROBOT_MORPHOLOGY_FIDELITY','kinematic_target_fit':fit['target_fit_gate'],'requires_model_inference_label':False,
                'robot_embodiment':'custom G1 29DOF plus wrist-mounted Sharpa hands','environment_kind':'neutral_robot_display','source_environment_reconstructed':False,'source_video_included':False,'source_texture_included':False,
                'physics_evaluated':False,'primary_metric':'NOT_EVALUATED','limitations':['Native sensor directions and derived robot motion passed engineering checks; they are not human anatomical ground truth.','No kitchen, knife, food or manipulation object is included.','Only listed sampled images were visually inspected; fine hidden fingers/contact/balance/physics/cutting and personalized goal success remain unverified.','Earlier packages and failed repair attempts remain historical and unchanged.']}
        save(directory/'sample.json',sample)
        save(directory/'provenance.json',{'source_render_sha256':sha(rp),'source_visual_review_sha256':sha(vp),'source_retarget_sha256':sha(tp),'source_mixed_motion_sha256':sha(mp),'source_manifest_sha256':sha(manifest),
             'source_animated_usd_sha256':sha(scene),'reviewed_source_offsets':offsets,'robot_motion_fields':list(FIELDS),'excluded_motion_fields':excluded,'robot_motion_arrays_unchanged':True,
             'source_epoch_arrays_unchanged':True,'human_native63_targets_or_raw_surveys_included':False,'source_license':'CC BY-NC-SA 4.0','source_url':'https://action-sense.csail.mit.edu/index.html#usage'})
        catalog['samples'].append({'key':sample['key'],'metadata':relative+'/sample.json','overall_status':sample['overall_status'],'frames':176,'fps':22.})
        original_checks.extend((p,sha(p))for p in [rp,vp,tp,mp,scene,video,manifest])
        sources.append({'sample_id':row['sample_id'],'render_sha256':sha(rp),'retarget_sha256':sha(tp),'video_sha256':sha(video),'source_manifest_sha256':sha(manifest)})
    save(output/'catalog.json',catalog);shutil.copyfile(ROOT/'scripts/actionsense_bundle_runtime.py',output/'load_sample.py')
    shutil.copytree(ROOT/'examples/real_human/actionsense_s00_slice_completed/licenses',output/'licenses')
    (output/'THIRD_PARTY_NOTICES.md').write_text(NOTICES);(output/'README.md').write_text(README)
    save(output/'provenance.json',{'review_report_sha256':sha(REVIEW),'shared_assets_source':'examples/real_human/wlasl_07069_humanoid/scene/assets','shared_asset_inventory_sha256':sha(PRIOR/'checksums.json'),
         'changes':'Same accepted robot states at exact original epoch instants. Shared template contains no animation. Previously reviewed nominal-CFR videos copied byte-for-byte.','source_artifacts_modified':False,'no_new_reconstruction_or_IK':True,'sources':sources})
    save(output/'checksums.json',{'algorithm':'sha256','files':[{'path':str(p.relative_to(output)),'bytes':p.stat().st_size,'sha256':sha(p)}for p in sorted(output.rglob('*'))if p.is_file()]})
    report=validate_bundle(output)
    with tempfile.TemporaryDirectory(prefix='actionsense-cohort-isolated-')as tmp:
        relocated=Path(tmp)/'bundle';shutil.copytree(output,relocated);report['relocated_validation']=validate_bundle(relocated)
    for p,h in original_checks:
        if sha(p)!=h:raise ValueError('Source changed during build')
    report.update(original_accepted_usd_pose_comparisons=original_usd_comparisons,source_files_unchanged=True,isaac_load_smoke='NOT_ATTEMPTED_PENDING_ROOT_GPU_WINDOW',checksums_sha256=sha(output/'checksums.json'))
    return report


NOTICES='''# Third-party notices

ActionSense-derived robot motion, mapped anonymous-user metadata and rendered
media: **CC BY-NC-SA 4.0**. Credit Joseph DelPreto et al., ActionSense, NeurIPS
Datasets and Benchmarks 2022. https://action-sense.csail.mit.edu/index.html#usage
Noncommercial use, attribution and share-alike apply to the derived data.
The exact license text is retained in licenses/CC-BY-NC-SA-4.0.txt.
Changes: source clip selection, released sensor-driven robot retargeting,
robust finger fitting and G1/Sharpa kinematic replay. Robot poses and integer
capture epochs are copied unchanged from the reviewed derived results.

Unitree G1 geometry: BSD-3-Clause, Copyright (c) 2016-2022 HangZhou YuShu
TECHNOLOGY CO.,LTD.; Sharpa geometry: Apache-2.0, Copyright 2025 Sharpa Group.
Their licenses and both Sharpa notices are retained in licenses/; separate
vendor assets retain their own terms. Assets originate from NVIDIA Video-to-Data
8c778f905cb35f76f8e6cd6e2ea486da4fb9e0ef, https://github.com/nvidia-isaac/video_to_data.
The custom G1/Sharpa assembly has no vendor certification or endorsement.

No source RGB, background texture, human native63-segment targets, raw surveys,
MHR/MANO/SMPL-X model, checkpoint or Isaac binary is included. Only released
fields mapped to anonymous subject S00 appear as persona, with source mapping
citations. Missing persona fields stay missing. Isaac is obtained separately.
'''

README='''# Two robust ActionSense robot-only replays

S00_split2_label010 (slice a cucumber) and S00_split2_label026 (slice a potato)
retain all 352 robot-state frames. One G1 + Sharpa asset set is shared. These are
neutral displays, with no kitchen, knife, food or physical cutting simulation.
Older ActionSense examples remain separate historical packages.

```bash
python load_sample.py --list
python load_sample.py --sample actionsense/S00_split2_label010 --headless --snapshots NEW_OUTPUT
python load_sample.py --sample actionsense/S00_split2_label026 --export-usd NEW_REPLAY.usda
```

Use a separately installed Isaac Sim for snapshots, or USD Python and NumPy for
CPU export. Keep the entire package at its relative dependency location. No
source dataset, human model, API or checkpoint is required. The shared template
alone has empty poses; the loader composes a selected motion.

The NPZ and USD retain exact integer capture epochs and corresponding relative
times. The byte-identical reviewed MP4s use nominal 22 fps; their maximum source
time differences are 0.3196 ms and 0.4294 ms. This loader rejects source clocks
with more than 1 ms CFR deviation; it is not used for the separate VFR cohort.

Metadata preserves anonymous S00, action labels, released per-user persona and
same-user action history labels. Only mapped persona fields are included, not
the original survey workbook or other participants' records. Robot FK/joints
are isolated from human motion targets. Native sensor/morphology fidelity stays
**PARTIAL**; sampled visual and engineering checks do not validate hidden fingers,
contact, balance, cutting or personalized task success. The primary metric is
**NOT_EVALUATED**. See provenance, checksums and separate dataset/vendor licenses.
'''


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--validate',action='store_true');a=p.parse_args()
    r=validate_bundle(a.output)if a.validate else build(a.output);save(a.report,r);print(json.dumps(r,indent=2))
