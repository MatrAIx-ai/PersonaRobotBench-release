#!/usr/bin/env python3
"""Export only the accepted AUTSL/WLASL humanoid robot animations.

The AUTSL source-textured environment is deleted from a new layer, never copied.
Original assets remain unchanged. CPU USD validation resolves the exported
package after relocation and checks every physical-link time sample.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import numpy as np

from build_shareable_humanoid_scene import sha,save,checked,logical,safe_path,LOCAL_MARKERS,LOADER

ROOT=Path(__file__).resolve().parents[1]
SAMPLES={'autsl':('signer0_sample431','signer0','autsl_signer0_sample431_full01'),
         'wlasl':('07069','31','wlasl_07069_full01')}
ACTORS=('g1','left','right')
FIELDS=('root_position_m','root_quaternion_wxyz','joint_positions_rad','joint_names','source_frame_indices',
        'target_times_seconds','source_timestamps_seconds')+tuple(a+b for a in ACTORS for b in
        ('_link_names','_positions_m','_quaternions_wxyz'))


def filtered_motion(path,destination):
    with np.load(path,allow_pickle=False) as source:
        values={key:source[key].copy() for key in FIELDS}
    count=len(values['source_frame_indices'])
    if count<2 or values['source_timestamps_seconds'].shape!=(count,) or values['target_times_seconds'].shape!=(count,):
        raise ValueError('Original signing clock required')
    if np.any(np.diff(values['source_timestamps_seconds'])<=0):raise ValueError('Original signing timestamps unordered')
    for key,value in values.items():
        if value.dtype.kind in 'fci' and not np.isfinite(value).all():raise ValueError('Nonfinite robot state')
    np.savez_compressed(destination,**values)
    return values


def prune_environment(layer):
    """Only a copied layer is accepted by the builder; remove all non-robot roots."""
    from pxr import Sdf
    world=layer.GetPrimAtPath('/World')
    if world is None:raise ValueError('Missing World')
    allowed={'Actors','Camera','ActorDisplayLight'}
    removed=[]
    for child in list(world.nameChildren):
        if child.name not in allowed:
            removed.append(str(child.path));del world.nameChildren[child.name]
    for prim in list(layer.rootPrims):
        if prim.name!='World':removed.append(str(prim.path));del layer.rootPrims[prim.name]
    if set(p.name for p in world.nameChildren)!=allowed:raise ValueError('Require exactly robot actors, camera and light')
    actors=layer.GetPrimAtPath('/World/Actors')
    if actors is None or set(x.name for x in actors.nameChildren)!=set(ACTORS):raise ValueError('Unexpected actor/object in signing output')
    return removed


def validate_bundle(directory):
    from pxr import Sdf,Usd,UsdGeom,UsdUtils
    from scipy.spatial.transform import Rotation
    directory=Path(directory).resolve();checks=json.loads(safe_path(directory,'checksums.json').read_text())['files'];listed=set()
    for row in checks:
        p=safe_path(directory,row['path'])
        if p in listed or p.name=='checksums.json':raise ValueError('Duplicate checksum')
        if p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:raise ValueError('Package checksum mismatch')
        if p.stat().st_size>=50_000_000:raise ValueError('Oversized file')
        if any(marker.encode() in p.read_bytes() for marker in LOCAL_MARKERS):raise ValueError('Private path in package')
        listed.add(p)
    for p in directory.rglob('*'):
        if p.is_symlink():raise ValueError('Symlink in package')
    actual={p.resolve() for p in directory.rglob('*') if p.is_file() and p.name!='checksums.json'}
    if actual!=listed:raise ValueError('Unlisted file')
    sample=json.loads(safe_path(directory,'sample.json').read_text());dataset=sample['dataset'];sid,uid,_=SAMPLES[dataset]
    if (sample['sample_id']!=sid or sample['user_id']!=uid or sample['environment_kind']!='neutral_robot_display'
            or sample['source_environment_reconstructed'] or sample['primary_metric']['status']!='NOT_EVALUATED'):
        raise ValueError('Invalid identity/scope')
    scene=safe_path(directory,sample['animated_scene']);layers,assets,unresolved=UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(scene)))
    if unresolved or assets:raise ValueError('Signing package must have no unresolved or image/texture asset dependencies')
    dependencies={Path(x.realPath).resolve() for x in layers if x.realPath}
    if not dependencies<=listed:raise ValueError('Dependency escapes bundle')
    for layer in layers:
        if any(x in layer.ExportToString() for x in LOCAL_MARKERS):raise ValueError('Local USD metadata')
        if any(Path(x).is_absolute() or '://' in x for x in layer.GetExternalReferences()):raise ValueError('Nonrelative USD reference')
    stage=Usd.Stage.Open(str(scene));world=stage.GetDefaultPrim()
    if str(world.GetPath())!='/World' or set(p.GetName() for p in world.GetChildren())!={'Actors','Camera','ActorDisplayLight'}:raise ValueError('Environment retained in robot-only scene')
    if [p.GetName() for p in stage.GetPseudoRoot().GetChildren()]!=['World']:raise ValueError('Unexpected non-robot root')
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh) and not str(prim.GetPath()).startswith('/World/Actors/'):raise ValueError('Non-robot mesh found')
        for attr in prim.GetAttributes():
            if str(attr.GetTypeName()) in ('asset','asset[]') and attr.Get():raise ValueError('Unexpected material/image asset retained')
    count,fps=sample['frames'],sample['fps']
    if (stage.GetStartTimeCode()!=0 or stage.GetEndTimeCode()!=count-1 or stage.GetTimeCodesPerSecond()!=fps
            or stage.GetFramesPerSecond()!=fps or UsdGeom.GetStageUpAxis(stage)!='Z' or UsdGeom.GetStageMetersPerUnit(stage)!=1.):raise ValueError('Stage clock or convention changed')
    with np.load(safe_path(directory,sample['motion']),allow_pickle=False) as z:
        if set(z.files)!=set(FIELDS):raise ValueError('Mixed human targets retained')
        arrays={k:z[k] for k in z.files}
    if not np.array_equal(arrays['source_frame_indices'],np.asarray(sample['source_frame_indices'])):raise ValueError('Source order changed')
    maximum=0.;n=0
    for actor in ACTORS:
        for link in arrays[actor+'_link_names'].tolist():
            prim=stage.GetPrimAtPath(sample['actor_prim_paths'][actor][link])
            if not prim or prim.GetAttribute('xformOp:transform').GetTimeSamples()!=list(range(count)):raise ValueError('Missing animated sample')
    for frame in range(count):
        cache=UsdGeom.XformCache(Usd.TimeCode(frame))
        for actor in ACTORS:
            rotations=Rotation.from_quat(arrays[actor+'_quaternions_wxyz'][frame],scalar_first=True).as_matrix()
            for index,link in enumerate(arrays[actor+'_link_names'].tolist()):
                expected=np.eye(4);expected[:3,:3]=rotations[index];expected[:3,3]=arrays[actor+'_positions_m'][frame,index]
                actual=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(sample['actor_prim_paths'][actor][link]))).T
                error=float(np.abs(expected-actual).max());maximum=max(error,maximum);n+=1
                if error>1e-6:raise ValueError('Robot animation changed')
    return {'status':'PASS_PORTABLE_ROBOT_ONLY_ANIMATED_SIGNING','dataset':dataset,'sample_id':sid,'user_id':uid,
        'files':len(checks)+1,'bytes':sum(p.stat().st_size for p in directory.rglob('*') if p.is_file()),
        'frames':count,'fps':fps,'links':96,'world_transform_comparisons':n,'maximum_matrix_abs_error':maximum,
        'usd_dependency_files':len(dependencies),'external_dependencies':0,'image_or_source_texture_dependencies':0,
        'source_environment_reconstructed':False,'primary_metric':sample['primary_metric'],'physics_evaluated':False}


def build(dataset,output):
    from pxr import Sdf,UsdUtils
    output=Path(output).resolve();sid,uid,folder=SAMPLES[dataset]
    if output.exists():raise FileExistsError('Fresh output directory required')
    render_path=ROOT/'data/isaac/humanoid_source_pilot'/folder/'render_evidence.json';render=json.loads(render_path.read_text())
    review_path=render_path.parent/'visual_review.json';review=json.loads(review_path.read_text())
    if (render['status']!='PASS_PENDING_VISUAL_INSPECTION' or render['dataset']!=dataset or render['sample_id']!=sid
            or render['user_id']!=uid or review['status']!='PASS_SELECTED_VISUAL_REVIEW_WITH_LIMITATIONS'
            or review['render_evidence_sha256']!=sha(render_path)):raise ValueError('Exact reviewed render required')
    retarget_path=checked(render['humanoid_retarget_evidence']);retarget=json.loads(retarget_path.read_text());motion=checked(retarget['motion'])
    original_scene=checked({'path':render['animated_usd'],'sha256':render['animated_usd_sha256']})
    original_layer=Sdf.Layer.FindOrOpen(str(original_scene));copied=Sdf.Layer.CreateAnonymous('robot_only.usda');copied.TransferContent(original_layer)
    removed=prune_environment(copied)
    # Resolve retained references against the original root before discovering
    # the reduced dependency graph. Environment assets are never discovered.
    UsdUtils.ModifyAssetPaths(copied,lambda ref:Sdf.ComputeAssetPathRelativeToLayer(original_layer,ref) if ref else ref)
    with tempfile.TemporaryDirectory(prefix='signing-root-') as temporary:
        neutral_root=Path(temporary)/'neutral.usda';copied.Export(str(neutral_root))
        layers,assets,unresolved=UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(neutral_root)))
        if assets or unresolved:raise ValueError('Robot graph unexpectedly retains textures/unresolved paths')
        originals={Path(l.realPath).resolve():l for l in layers if l.realPath}
        hashes={p:sha(p) for p in originals if p!=neutral_root}
        hashes.update({original_scene:sha(original_scene),motion:sha(motion),render_path:sha(render_path),retarget_path:sha(retarget_path)})
        output.mkdir(parents=True);(output/'scene/assets').mkdir(parents=True);(output/'licenses').mkdir()
        mapping={neutral_root:output/'scene/replay.usda'}
        for i,p in enumerate(sorted(set(originals)-{neutral_root})):mapping[p]=output/'scene/assets'/f'{i:02d}_{p.name}'
        records=[]
        for source,destination in mapping.items():
            layer=Sdf.Layer.CreateAnonymous('portable.usda');layer.TransferContent(originals[source]);layer.documentation='PersonaRobotBench portable robot-only signing animation. Source environment and generated runtime paths excluded; see THIRD_PARTY_NOTICES.md.'
            def relocate(ref):
                if not ref:return ref
                resolved=Path(Sdf.ComputeAssetPathRelativeToLayer(originals[source],ref)).resolve(strict=True)
                if resolved not in mapping:raise ValueError('Unreviewed external dependency')
                return os.path.relpath(mapping[resolved],destination.parent)
            UsdUtils.ModifyAssetPaths(layer,relocate);semantic=layer.ExportToString()
            if any(m in semantic for m in LOCAL_MARKERS):raise ValueError('Private USD paths remain')
            fmt='usdc' if source.read_bytes().startswith(b'PXR-USDC') else 'usda';layer.Export(str(destination),args={'format':fmt})
            if Sdf.Layer.FindOrOpen(str(destination)).ExportToString()!=semantic:raise ValueError('Serialization changed animation/geometry')
            real_source=original_scene if source==neutral_root else source
            records.append({'source':logical(real_source),'source_sha256':hashes[real_source],'published':str(destination.relative_to(output)),
                'published_sha256':sha(destination),'change':'Root: remove source scenery/render products only; all actor time samples retained. All layers: relative refs and sanitized generated documentation.'})
    arrays=filtered_motion(motion,output/'robot_motion.npz')
    manifest_path=ROOT/f'manifests/{dataset}.json';manifest=json.loads(manifest_path.read_text());sample=next(x for x in manifest['samples'] if x['sample_id']==sid)
    if sample['user_id']!=uid or sample['action']!=render['semantic_action'] or sample['explicit_persona']!=render['humanoid_metadata']['explicit_persona']:raise ValueError('Source identity/action/persona mismatch')
    prims={}
    for actor in ACTORS:
        prims[actor]={}
        for link in arrays[actor+'_link_names'].tolist():
            matches=[p for p in render['usd_export_verification']['sample_counts_by_prim'] if p.startswith('/World/Actors/'+actor+'/') and p.split('/')[-1]==link]
            if len(matches)!=1:raise ValueError('Ambiguous physical link');
            prims[actor][link]=matches[0]
    media=[]
    if dataset=='wlasl':
        video=checked({'path':render['video'],'sha256':render['video_sha256']});(output/'media').mkdir();shutil.copyfile(video,output/'media/replay.mp4')
        if sha(output/'media/replay.mp4')!=render['video_sha256']:raise ValueError('Video copy changed')
        media=[{'path':'media/replay.mp4','sha256':render['video_sha256'],'scope':'Previously reviewed neutral robot-only video; no source room'}]
    vendor=ROOT.parent/'video_to_data/robotic_grounding/source/robotic_grounding/robotic_grounding/assets'
    licenses={vendor/'urdfs/g1/LICENSE':'Unitree-G1-BSD-3-Clause.txt',vendor/'urdfs/sharpawave/LICENSE':'Sharpa-Apache-2.0.txt',
        vendor/'urdfs/sharpawave/NOTICE':'Sharpa-NOTICE.txt',vendor/'meshes/sharpa_wave/NOTICE':'Sharpa-mesh-NOTICE.txt'}
    if dataset=='wlasl':licenses[ROOT/'examples/real_human/licenses/WLASL-C-UDA-1.0.pdf']='WLASL-C-UDA-1.0.pdf'
    for p,name in licenses.items():shutil.copyfile(p,output/'licenses'/name)
    label=({'class_id':sample['provenance']['class_id'],'turkish_gloss':sample['provenance']['turkish_gloss'],'split':sample.get('split')}
           if dataset=='autsl' else {'gloss':sample['action'],'variation_id':sample['condition']['variation_id'],'split':sample['provenance']['source_record']['split']})
    metadata={'schema_version':1,'dataset':dataset,'sample_id':sid,'user_id':uid,'semantic_action':sample['action'],
        'released_labels':label,'explicit_persona':sample['explicit_persona'],'latent_style':None,'action_condition':sample.get('condition',{}),
        'user_history':[{'sample_id':s['sample_id'],'semantic_action':s['action']} for s in manifest['samples'] if s['user_id']==uid and s['sample_id']!=sid],
        'history_scope':'Same-user released labels only, not support trajectories or assumed chronology.',
        'frames':render['source_frames'],'fps':render['source_fps'],'timing_kind':retarget['timing_kind'],
        'source_frame_indices':arrays['source_frame_indices'].tolist(),'motion':'robot_motion.npz','animated_scene':'scene/replay.usda',
        'actor_prim_paths':prims,'camera_prim':'/World/Camera',
        'camera_pose_xyzw':render.get('camera_pose_xyzw') or render['camera']['pose_xyzw'],
        'camera_scope':'Preserved rendering camera; not recovered source-room or gravity calibration.',
        'robot_embodiment':render['humanoid_metadata']['robot_embodiment'],'environment_kind':'neutral_robot_display',
        'source_environment_reconstructed':False,'source_texture_included':False,'source_video_included':False,'media':media,
        'scene_status':'PARTIAL_KINEMATIC_ROBOT_ONLY','physics_evaluated':False,'primary_metric':render['primary_metric'],
        'limitations':render['humanoid_metadata']['limitations']+['This portable signing package excludes the source environment. Neutral display is not a reconstructed room.',
            'Human prediction/observability arrays are excluded; anonymous identity/action labels are not inferred demographics.',
            'Source lower-body observations are unavailable; authored neutral leg joints do not demonstrate measured signing posture or balance.']}
    save(output/'sample.json',metadata)
    save(output/'provenance.json',{'render_evidence_sha256':sha(render_path),'visual_review_sha256':sha(review_path),'retarget_evidence_sha256':sha(retarget_path),
        'source_mixed_motion_sha256':sha(motion),'source_manifest_sha256':sha(manifest_path),'original_scene_sha256':sha(original_scene),
        'removed_root_prims':removed,'robot_motion_fields':list(FIELDS),'excluded_motion_fields':sorted(set(np.load(motion,allow_pickle=False).files)-set(FIELDS)),
        'source_video_included':False,'source_texture_included':False,'human_models_or_targets_included':False,'original_files_modified':False,
        'source_annotation':{k:v for k,v in sample['provenance'].items() if k in ('annotation_url','annotation_sha256','source_commit','label_source_url','gloss_source_url','label_source_sha256','gloss_source_sha256')},
        'input_output_files':records,'license_files':[{'source':logical(p),'sha256':sha(p),'published':'licenses/'+name} for p,name in licenses.items()]})
    (output/'load_scene.py').write_text(LOADER.replace('portable_completion','portable_signing'))
    (output/'THIRD_PARTY_NOTICES.md').write_text(notices(dataset))
    (output/'README.md').write_text(readme(dataset,sid,uid,metadata['frames'],metadata['fps']))
    save(output/'checksums.json',{'algorithm':'sha256','files':[{'path':str(p.relative_to(output)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(output.rglob('*')) if p.is_file()]})
    for p,digest in hashes.items():
        if sha(p)!=digest:raise ValueError('Original input changed')
    report=validate_bundle(output)
    with tempfile.TemporaryDirectory(prefix='signing-portable-') as temp:
        isolated=Path(temp)/output.name;shutil.copytree(output,isolated);report['relocated_outside_repository_validation']=validate_bundle(isolated)
    report.update(original_input_hashes_unchanged=True,isaac_load_smoke='NOT_ATTEMPTED_PENDING_GPU_WINDOW',bundle=str(output.relative_to(ROOT)) if output.is_relative_to(ROOT) else output.name)
    return report


def notices(dataset):
    scope=('AUTSL: Sincan and Keles, IEEE Access 2020. Dataset/research terms: https://cvml.ankara.edu.tr/datasets/ ; challenge terms: https://competitions.codalab.org/competitions/27901#learn_the_details-terms_and_conditions . Supplied data redistribution is restricted. This package follows the existing narrow interpretation that independently predicted robot states and robot-only scenes are noncommercial research Results, not supplied Data. This is not an express blanket output license. No source video, background texture or source human prediction is included.'
      if dataset=='autsl' else 'WLASL: Li et al., WACV 2020. https://dxli94.github.io/WLASL/ . C-UDA 1.0 sections 2.2 and 5.5 distinguish computational Results from supplied Data. These independent robot outputs contain no more than minimal anonymous attribution labels from the supplied Data. Retain academic, computational, noncommercial scope. The original human video and its owners rights are not transferred. The agreement is retained in licenses/WLASL-C-UDA-1.0.pdf.')
    return '# Robot-only signing result scope\n\n'+scope+'\n\nUnitree G1: BSD-3-Clause, Copyright (c) 2016-2022 HangZhou YuShu TECHNOLOGY CO.,LTD. (Unitree Robotics). Sharpa: Copyright 2025 Sharpa Group, Apache-2.0. Their original licenses/notices are included under licenses/. These vendor components keep their own licenses, not a blanket dataset or Creative Commons license. Obtained via NVIDIA Video-to-Data revision 8c778f905cb35f76f8e6cd6e2ea486da4fb9e0ef, https://github.com/nvidia-isaac/video_to_data ; exact source/published hashes are in provenance.json.\n\nChanges: body/hand prediction and robot IK upstream; existing accepted robot animation preserved; source environment and generated render products removed from a copied USD root; paths/documentation relocated. Robot mesh geometry is unchanged. No dataset human mesh, MHR/MANO/SMPL-X model, checkpoint, RGB/depth or Isaac binaries are distributed. The simulated G1/Sharpa assembly is not certified hardware; there is no vendor endorsement. These are kinematic results, not sign correctness, balance, collision or persona-conditioned task success.\n'


def readme(dataset,sid,uid,frames,fps):
    return f'''# {dataset.upper()} {sid}: portable humanoid signing animation

Original anonymous user **{uid}**, **{frames} frames at {fps:.9g} fps**.
Open `scene/replay.usda` in a separately installed Isaac Sim and scrub its
0–{frames-1} timeline. Copy the entire directory: every robot USD dependency is
relative and included. `load_scene.py --headless --snapshots NEW_OUTPUT` loads
the package and renders first/middle/last frames without stepping dynamics.
NVIDIA terms must already be accepted by the operator; the script does not
accept them. No dataset download, V2D checkout, human models or API are needed.

This is **neutral robot-only display**, not a recovered source room. AUTSL's
source-textured environment and all associated RGB are excluded. Original
robot states, source ordering and timing are retained. The lower body lacks
observed targets and uses declared neutral joints; camera, balance, finger
actuation, collisions and signing correctness are not established. The primary
personalized goal-state task success remains **NOT_EVALUATED**.

`robot_motion.npz` contains only robot joints/FK and original frame/timing
indices. `sample.json` preserves identity, gloss/class/variation where released,
empty explicit persona where unavailable, and same-user history labels.
History motion and learned style are not bundled; variation stays an action
condition. Human target keypoints, observability fields and body anchors are
excluded. See `checksums.json`, `provenance.json` and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for publication scope.

CPU validation from the repository (USD Python, NumPy and SciPy):

```bash
python scripts/build_shareable_signing_humanoid.py --validate examples/real_human/{dataset}_{sid}_humanoid
```

This is one already processed sample, not 100 finished reconstructions or a
successful personalized policy. Original hand-only samples remain unchanged.
'''


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',choices=SAMPLES);p.add_argument('--output',type=Path)
    p.add_argument('--validate',type=Path);p.add_argument('--report',type=Path);a=p.parse_args()
    if not a.validate and not a.dataset:p.error('--dataset or --validate is required')
    result=validate_bundle(a.validate) if a.validate else build(a.dataset,a.output or ROOT/f'examples/real_human/{a.dataset}_{SAMPLES[a.dataset][0]}_humanoid')
    if a.report:save(a.report,result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
