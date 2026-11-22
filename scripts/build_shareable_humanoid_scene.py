#!/usr/bin/env python3
"""Package the reviewed ActionSense completion as a self-contained animated USD.

No raw dataset archives, human motion targets, model weights or credentials are
copied. This command requires CPU USD Python, NumPy, SciPy and Pillow. It never
launches Isaac, modifies original artifacts, stages files, or pushes Git.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_RENDER=ROOT/'data/isaac/actionsense_scene_completion/full01/render_evidence.json'
DEFAULT_OUTPUT=ROOT/'examples/real_human/actionsense_s00_slice_completed'
ACTORS=('g1','left','right','object')
ROBOT_FIELDS=('root_position_m','root_quaternion_wxyz','joint_positions_rad','joint_names',
              'source_frame_indices','target_times_seconds')+tuple(a+b for a in ACTORS for b in
              ('_link_names','_positions_m','_quaternions_wxyz'))
LOCAL_MARKERS=('/home/','/tmp/','file://')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def save(path,value):Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')


def checked(ref):
    path=Path(ref['path']).resolve(strict=True)
    if not path.is_file() or sha(path)!=ref['sha256']:raise ValueError('Input hash mismatch')
    return path


def logical(path):
    path=Path(path).resolve()
    for prefix,label in [(ROOT/'data','data'),(ROOT.parent/'video_to_data','external/video_to_data'),(ROOT,'repository')]:
        if path.is_relative_to(prefix.resolve()):return label+'/'+str(path.relative_to(prefix.resolve()))
    raise ValueError('Source provenance outside the reviewed repository/data/dependency roots')


def safe_path(base,relative):
    if not isinstance(relative,str) or not relative or Path(relative).is_absolute() or ':' in relative or '\\' in relative:raise ValueError('Expected relative bundle path')
    base=Path(base).resolve();path=base/relative
    if any(p=='..' for p in Path(relative).parts):raise ValueError('Parent traversal is not a sample path')
    for parent in [path,*path.parents]:
        if parent==base.parent:break
        if parent.is_symlink():raise ValueError('Symlink in portable bundle')
    resolved=path.resolve(strict=True)
    if not resolved.is_relative_to(base) or not resolved.is_file():raise ValueError('Bundle dependency escapes boundary')
    return resolved


def extract_robot_motion(source,destination):
    with np.load(source,allow_pickle=False) as data:
        values={key:data[key].copy() for key in ROBOT_FIELDS}
    frames=len(values['source_frame_indices'])
    if frames<2 or values['target_times_seconds'].shape!=(frames,):raise ValueError('Invalid robot clock')
    for name,value in values.items():
        if value.dtype.kind in 'fci' and not np.isfinite(value).all():raise ValueError('Nonfinite robot state: '+name)
    np.savez_compressed(destination,**values)
    return values


def validate_bundle(sample_dir):
    """Resolve only bundle dependencies and verify all saved animation frames."""
    from pxr import Sdf,Usd,UsdGeom,UsdUtils
    from scipy.spatial.transform import Rotation
    sample_dir=Path(sample_dir).resolve();entries=json.loads(safe_path(sample_dir,'checksums.json').read_text())['files']
    listed={}
    for row in entries:
        path=safe_path(sample_dir,row['path'])
        if path in listed or path.name=='checksums.json':raise ValueError('Duplicate/self checksum record')
        if path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:raise ValueError('Bundle checksum mismatch')
        if row['bytes']>=50_000_000:raise ValueError('Per-file publication bound exceeded')
        if any(marker.encode() in path.read_bytes() for marker in LOCAL_MARKERS):raise ValueError('Private absolute path retained in bundle')
        listed[path]=row
    actual={p.resolve() for p in sample_dir.rglob('*') if p.is_file() and p.name!='checksums.json'}
    if actual!=set(listed):raise ValueError('Unlisted bundle file')
    metadata=json.loads(safe_path(sample_dir,'sample.json').read_text())
    if metadata['dataset']!='actionsense' or metadata['sample_id']!='S00_split2_label008' or metadata['user_id']!='S00':raise ValueError('Unexpected reviewed sample')
    if metadata['primary_metric']['status']!='NOT_EVALUATED' or metadata['physics_evaluated']:raise ValueError('Kinematic output is not task success')
    stage_path=safe_path(sample_dir,metadata['animated_scene'])
    layers,assets,unresolved=UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(stage_path)))
    if unresolved:raise ValueError('Unresolved USD dependency')
    dependencies={Path(x.realPath).resolve() for x in layers if x.realPath}|{Path(x).resolve() for x in assets}
    if not dependencies<=set(listed):raise ValueError('USD resolves to unlisted or external dependency')
    for layer in layers:
        if any(marker in layer.ExportToString() for marker in LOCAL_MARKERS):raise ValueError('Private USD metadata retained')
        for ref in layer.GetExternalReferences():
            if Path(ref).is_absolute() or '://' in ref:raise ValueError('USD reference is not portable')
    stage=Usd.Stage.Open(str(stage_path))
    count,fps=metadata['frames'],metadata['fps']
    if (stage.GetStartTimeCode()!=0 or stage.GetEndTimeCode()!=count-1 or stage.GetTimeCodesPerSecond()!=fps
            or stage.GetFramesPerSecond()!=fps or UsdGeom.GetStageMetersPerUnit(stage)!=1.
            or UsdGeom.GetStageUpAxis(stage)!='Z' or str(stage.GetDefaultPrim().GetPath())!='/World'):
        raise ValueError('Portable stage clock/units/default prim differs')
    with np.load(safe_path(sample_dir,metadata['motion']),allow_pickle=False) as archive:
        if set(archive.files)!=set(ROBOT_FIELDS):raise ValueError('Robot-only whitelist violated')
        arrays={k:archive[k] for k in archive.files}
    maximum=0.;comparisons=0
    for actor in ACTORS:
        names=arrays[actor+'_link_names'].tolist()
        if set(metadata['actor_prim_paths'][actor])!=set(names):raise ValueError('Actor-link mapping mismatch')
        for name in names:
            attr=stage.GetPrimAtPath(metadata['actor_prim_paths'][actor][name]).GetAttribute('xformOp:transform')
            if not attr or attr.GetTimeSamples()!=list(range(count)):raise ValueError('Animation sample missing')
    for frame in range(count):
        cache=UsdGeom.XformCache(Usd.TimeCode(frame))
        for actor in ACTORS:
            rot=Rotation.from_quat(arrays[actor+'_quaternions_wxyz'][frame],scalar_first=True).as_matrix()
            for index,name in enumerate(arrays[actor+'_link_names'].tolist()):
                wanted=np.eye(4);wanted[:3,:3]=rot[index];wanted[:3,3]=arrays[actor+'_positions_m'][frame,index]
                actual=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(metadata['actor_prim_paths'][actor][name]))).T
                error=float(np.abs(actual-wanted).max());maximum=max(maximum,error);comparisons+=1
                if error>1e-6:raise ValueError('Portable animated FK differs from bound robot motion')
    return {'status':'PASS_PORTABLE_ANIMATED_USD_AND_ROBOT_FK','files':len(entries)+1,
        'total_bytes':sum(p.stat().st_size for p in sample_dir.rglob('*') if p.is_file()),
        'usd_dependency_files':len(dependencies),'unresolved_dependencies':0,'external_dependencies':0,
        'source_frames':count,'fps':fps,'actor_links':sum(len(v) for v in metadata['actor_prim_paths'].values()),
        'world_transform_comparisons':comparisons,'maximum_matrix_abs_error':maximum,
        'human_target_arrays_included':False,'physics_evaluated':False,'primary_metric':metadata['primary_metric']}


def build(render_path,output):
    from PIL import Image,ImageDraw
    from pxr import Sdf,UsdUtils
    render_path=Path(render_path).resolve();output=Path(output).resolve()
    if output.exists():raise FileExistsError('Use a fresh bundle; old samples are never overwritten')
    render=json.loads(render_path.read_text());review_path=render_path.parent/'visual_review.json'
    review=json.loads(review_path.read_text())
    if render['dataset']!='actionsense' or render['sample_id']!='S00_split2_label008' or render['user_id']!='S00':raise ValueError('Only the reviewed ActionSense completion is supported')
    if render['status']!='PASS_PENDING_VISUAL_INSPECTION' or not render['full_source_sequence_rendered']:raise ValueError('Incomplete source render')
    if (review.get('status')!='PASS_SCOPED_COMPLETION_VISUAL_REVIEW'
            or review.get('render_evidence_sha256')!=sha(render_path)
            or review.get('primary_metric_status')!='NOT_EVALUATED'):raise ValueError('Exact scoped visual review missing')
    completion_path=checked(render['completion_evidence']);completion=json.loads(completion_path.read_text())
    geometry_path=checked(completion['source_geometry_evidence']);geometry=json.loads(geometry_path.read_text())
    retarget_path=checked(render['humanoid_retarget_evidence']);retarget=json.loads(retarget_path.read_text());motion_path=checked(retarget['motion'])
    root_scene=Path(render['animated_usd']).resolve();checked({'path':str(root_scene),'sha256':render['animated_usd_sha256']})
    layers,assets,unresolved=UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(root_scene)))
    if unresolved:raise ValueError('Source USD dependencies unresolved')
    originals={Path(l.realPath).resolve():l for l in layers if l.realPath};dependencies=set(originals)|{Path(x).resolve() for x in assets}
    before={p:sha(p) for p in dependencies|{render_path,completion_path,retarget_path,motion_path}}
    output.mkdir(parents=True);(output/'scene/assets').mkdir(parents=True);(output/'media').mkdir();(output/'licenses').mkdir()
    mapping={root_scene:output/'scene/replay.usda'}
    for i,p in enumerate(sorted(dependencies-{root_scene})):
        mapping[p]=output/'scene/assets'/f'{i:02d}_{p.name}'
    texture_path=checked(geometry['source_artifacts']['rgb']);partition=checked(completion['source_assets']['partition'])
    with np.load(partition,allow_pickle=False) as z:
        shape=(geometry['intrinsics']['height'],geometry['intrinsics']['width']);canvas=Image.new('1',(shape[1],shape[0]));draw=ImageDraw.Draw(canvas)
        ids=np.r_[z['table_face_ids'],z['background_face_ids']]
        for tri in z['source_pixels_xy'][z['original_faces'][ids]]:draw.polygon([tuple(map(int,p)) for p in tri],fill=1)
    texture=np.asarray(Image.open(texture_path).convert('RGB')).copy();visible=np.asarray(canvas,bool);texture[~visible]=0
    records=[]
    for source,destination in mapping.items():
        if source in originals:
            layer=Sdf.Layer.CreateAnonymous('portable.usda');layer.TransferContent(originals[source])
            layer.documentation='PersonaRobotBench portable derived ActionSense/robot scene. See ../../THIRD_PARTY_NOTICES.md; original runtime paths removed.'
            def relocate(ref):
                if not ref:return ref
                resolved=Path(Sdf.ComputeAssetPathRelativeToLayer(originals[source],ref)).resolve(strict=True)
                if resolved not in mapping:raise ValueError('Unexpected USD asset path: '+ref)
                return os.path.relpath(mapping[resolved],destination.parent)
            UsdUtils.ModifyAssetPaths(layer,relocate)
            text=layer.ExportToString()
            if any(x in text for x in LOCAL_MARKERS):raise ValueError('Unexpected local metadata remains')
            fmt='usdc' if source.read_bytes().startswith(b'PXR-USDC') else 'usda'
            if not layer.Export(str(destination),args={'format':fmt}):raise ValueError('USD export failed')
            if Sdf.Layer.FindOrOpen(str(destination)).ExportToString()!=text:raise ValueError('USD serialization changed semantics')
            change='relative references; generated documentation sanitized; fresh USD storage; geometry and animation unchanged'
        elif source==texture_path:
            Image.fromarray(texture).save(destination);change='retain only observed triangle-covered RGB texels; excluded/person/unknown texels set to black, not inpainted'
        else:
            raise ValueError('Unexpected non-USD dependency outside the reviewed texture')
        records.append({'source':logical(source),'source_sha256':before[source],'published_path':str(destination.relative_to(output)),
                        'published_sha256':sha(destination),'bytes':destination.stat().st_size,'change':change})
    arrays=extract_robot_motion(motion_path,output/'robot_motion.npz')
    catalog=json.loads((ROOT/'reports/actionsense_scene_completion_public_catalog.json').read_text())
    card=next(s for s in catalog['samples'] if s['dataset']=='actionsense')
    media=[]
    for item in card['media']:
        if 'inferred_completion_' not in item['public_path']:continue
        source=checked({'path':item['source_file'],'sha256':item['sha256']});dest=output/'media'/Path(item['public_path']).name
        shutil.copyfile(source,dest)
        if sha(dest)!=item['sha256']:raise ValueError('Reviewed media changed during copy')
        media.append({'path':str(dest.relative_to(output)),'label':item['label'],'source_sha256':item['sha256']})
    if len(media)!=5:raise ValueError('Require exact five reviewed completion media')
    v2d=ROOT.parent/'video_to_data/robotic_grounding/source/robotic_grounding/robotic_grounding/assets'
    licenses={ROOT/'examples/real_human/licenses/CC-BY-NC-SA-4.0.txt':'CC-BY-NC-SA-4.0.txt',
        v2d/'urdfs/g1/LICENSE':'Unitree-G1-BSD-3-Clause.txt',v2d/'urdfs/sharpawave/LICENSE':'Sharpa-Apache-2.0.txt',
        v2d/'urdfs/sharpawave/NOTICE':'Sharpa-NOTICE.txt',v2d/'meshes/sharpa_wave/NOTICE':'Sharpa-mesh-NOTICE.txt'}
    for src,name in licenses.items():shutil.copyfile(src,output/'licenses'/name)
    manifest_path=ROOT/'manifests/actionsense.json';manifest=json.loads(manifest_path.read_text())
    target=next(s for s in manifest['samples'] if s['sample_id']==render['sample_id'])
    if target['explicit_persona']!=render['humanoid_metadata']['explicit_persona']:raise ValueError('Released persona differs from reviewed render')
    history=[{'sample_id':s['sample_id'],'user_id':s['user_id'],'semantic_action':s['action']} for s in manifest['samples'] if s['user_id']=='S00' and s['sample_id']!=target['sample_id']]
    prim_paths={}
    for actor in ACTORS:
        prim_paths[actor]={}
        for link in arrays[actor+'_link_names'].tolist():
            candidates=[p for p in render['usd_export_verification']['sample_counts_by_prim'] if p.startswith('/World/Actors/'+actor+'/') and p.split('/')[-1]==link]
            if len(candidates)!=1:raise ValueError('Ambiguous rendered physical link')
            prim_paths[actor][link]=candidates[0]
    sample={'schema_version':1,'dataset':'actionsense','sample_id':target['sample_id'],'user_id':'S00',
        'semantic_action':target['action'],'instruction':'Slice a cucumber.','explicit_persona':target['explicit_persona'],
        'persona_evidence':target['persona_evidence'],'latent_style':None,'user_history':history,
        'history_scope':'Released same-user labels only; support motion is not bundled; no temporal ordering or learned style claimed.',
        'temporary_condition':target.get('condition',{}),'frames':render['source_frames'],'fps':render['source_fps'],
        'timing_kind':retarget['timing_kind'],'motion':'robot_motion.npz','animated_scene':'scene/replay.usda',
        'actor_prim_paths':prim_paths,'camera_prim':'/World/Camera','camera_pose_xyzw':render['camera_pose_xyzw'],'media':media,
        'robot_embodiment':render['humanoid_metadata']['robot_embodiment'],
        'environment_kind':'source_visible_plus_authored_completion','observed_texture':{'retained_pixels':int(visible.sum()),'excluded_pixels':int((~visible).sum()),'unknown_pixels_value':[0,0,0]},
        'scene_status':'PARTIAL','physics_evaluated':False,'primary_metric':render['primary_metric'],
        'limitations':card['limitations'][:7]}
    save(output/'sample.json',sample)
    provenance={'source_dataset_url':'https://action-sense.csail.mit.edu/index.html#usage',
        'source_video_sha256':geometry['source_video_sha256'],'source_frame':geometry['source_frame'],
        'manifest_sha256':sha(manifest_path),'render_evidence_sha256':sha(render_path),'visual_review_sha256':sha(review_path),
        'retarget_evidence_sha256':sha(retarget_path),'mixed_motion_archive_sha256':sha(motion_path),
        'completion_evidence_sha256':sha(completion_path),'original_files_modified':False,
        'source_video_or_human_mesh_or_weights_included':False,'published_motion_fields':list(ROBOT_FIELDS),
        'excluded_motion_fields':sorted(set(np.load(motion_path,allow_pickle=False).files)-set(ROBOT_FIELDS)),
        'input_output_files':records,'licenses':[{'source':logical(p),'sha256':sha(p),'published':'licenses/'+n} for p,n in licenses.items()]}
    save(output/'provenance.json',provenance)
    (output/'THIRD_PARTY_NOTICES.md').write_text(NOTICES)
    (output/'README.md').write_text(README)
    (output/'load_scene.py').write_text(LOADER)
    files=[{'path':str(p.relative_to(output)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(output.rglob('*')) if p.is_file()]
    save(output/'checksums.json',{'algorithm':'sha256','files':files})
    for path,digest in before.items():
        if sha(path)!=digest:raise ValueError('Original input changed during packaging')
    report=validate_bundle(output)
    # Validate the exact same package after copying away from the repository.
    with tempfile.TemporaryDirectory(prefix='persona-portable-') as temp:
        isolated=Path(temp)/output.name;shutil.copytree(output,isolated)
        moved=validate_bundle(isolated)
    report['relocated_outside_repository_validation']=moved;report['original_input_hashes_unchanged']=True
    report['bundle']=str(output.relative_to(ROOT)) if output.is_relative_to(ROOT) else str(output)
    return report


NOTICES='''# ActionSense completion replay: third-party notices

ActionSense-derived motion, observed source-surface geometry/texture, inferred
completion and rendered media: **CC BY-NC-SA 4.0**, noncommercial, attribution
and share-alike. Credit Joseph DelPreto et al., ActionSense, NeurIPS Datasets and
Benchmarks 2022. Source: https://action-sense.csail.mit.edu/index.html#usage .
The included license is licenses/CC-BY-NC-SA-4.0.txt.

Changes: eight-second C01 selection; predicted source surfaces; explicitly
hypothesized tabletop/corridor continuation and smooth colors; synchronized
sensor-based robot motion repair; G1/Sharpa IK and kinematic rendering. Original
person/excluded texels are blacked out in the portable material texture. Hidden
geometry/appearance is not ground truth, and no physical task success is shown.

Unitree G1 converted robot geometry: BSD-3-Clause, Copyright (c) 2016-2022
HangZhou YuShu TECHNOLOGY CO.,LTD. (Unitree Robotics); license retained in
licenses/Unitree-G1-BSD-3-Clause.txt. Sharpa assets: Copyright 2025 Sharpa Group,
Apache-2.0; license and both notices retained in licenses/. These independent
vendor components retain their own terms, not the ActionSense data license.
Obtained from NVIDIA Video-to-Data revision
8c778f905cb35f76f8e6cd6e2ea486da4fb9e0ef; repository:
https://github.com/nvidia-isaac/video_to_data . Source and published component
hashes appear in provenance.json. Geometry is unchanged; USD references and
generated documentation have been relocated/sanitized. This custom simulated
G1–Sharpa assembly is not certified hardware and has no vendor endorsement.

No MANO/SMPL-X/MHR model, human mesh, raw annotation archive, source video,
checkpoint, original survey workbook or Isaac binaries are distributed.
Isaac Sim is obtained separately under NVIDIA's terms.
'''

README='''# Completed ActionSense source-scene example

**S00 / S00_split2_label008 — Slice a cucumber.** This portable package contains
176 animated robot frames at 22 fps, an observed partial source scene, and a
separate inferred table/floor completion layer. It is **PARTIAL kinematic
playback**; personalized goal-state task success is **NOT_EVALUATED**.

Copy this whole directory; all USD and texture dependencies are relative and
included. Open `scene/replay.usda` in Isaac Sim and scrub time codes 0–175 using
the source camera. Alternatively run `load_scene.py` using an installed Isaac
Sim Python environment; it opens this package and displays time-sampled motion
without stepping robot dynamics. No source data, V2D checkout, model weights,
paid API or authentication is needed. The original floating-hand sample remains
separate and unchanged.

`robot_motion.npz` contains only robot poses/joints/FK and frame/timing indices.
`sample.json` retains released subject-mapped persona fields, anonymous history
labels and temporary session workload separately. The bundled history contains
labels rather than support trajectories; latent user style has not been learned.
Metadata and sample IDs are not themselves evidence of persona-conditioned task
success. `checksums.json` and `provenance.json` record exact files and sources.

The completion can be hidden at `/World/SceneCompletion`. Its floor extends up
to 3.237 m from visible support under a high-uncertainty no-hidden-furniture
assumption. Table normal is 49.503 degrees from replay +Z; scale/gravity are not
calibrated. No new collider is introduced by completion. Knife alignment,
physical grasp, cutting, balance and goal-state success remain unvalidated.
The portable texture contains only observed surface texels; other pixels are
black, not recovered hidden texture. Five reviewed videos/images are in `media/`.

CPU validation (NumPy, SciPy, Pillow and USD Python) from the repository:

```bash
python scripts/build_shareable_humanoid_scene.py --validate examples/real_human/actionsense_s00_slice_completed
```

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) before reuse. ActionSense
derivatives are CC BY-NC-SA 4.0; Unitree and Sharpa components keep their own
BSD-3-Clause and Apache-2.0 terms. This is one reviewed sample, not 100 completed
source-scene reconstructions or a successful manipulation policy.
'''

LOADER='''#!/usr/bin/env python3
"""Open this portable animation; optionally save three diagnostic screenshots."""
from pathlib import Path
import argparse,json,traceback
p=argparse.ArgumentParser();p.add_argument('--headless',action='store_true');p.add_argument('--frames',type=int,default=176)
p.add_argument('--snapshots',type=Path,help='Fresh output directory for source frames 0/middle/last, no dynamics');a=p.parse_args()
if a.snapshots:
    a.snapshots=a.snapshots.resolve();a.snapshots.mkdir(parents=True,exist_ok=False)
app=cap=None
if a.snapshots:(a.snapshots/'load_evidence.json').write_text(json.dumps({'status':'RUNNING_INITIALIZATION'})+'\\n')
try:
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':a.headless,'width':960,'height':720,'renderer':'RealTimePathTracing','multi_gpu':False,
        'extra_args':['--enable','isaacsim.replicator.nurec_utils','--/renderer/multiGpu/enabled=false']})
    import omni.usd,omni.timeline
    from isaacsim.replicator.nurec_utils.usd_utils import open_stage
    root=Path(__file__).resolve().parent;meta=json.loads((root/'sample.json').read_text())
    stage=open_stage(str(root/meta['animated_scene']))
    # All temporary camera/render settings go to the session layer. Do not save
    # or mutate the checksum-bound package.
    if stage is None or str(stage.GetDefaultPrim().GetPath())!='/World':raise RuntimeError('Bundle stage did not load')
    stage.SetEditTarget(stage.GetSessionLayer())
    rendered=[]
    if a.snapshots:
        import carb,omni.replicator.core as rep
        import numpy as np
        from PIL import Image
        from isaacsim.replicator.nurec_utils.render import RenderTargetFactory,CameraRenderer
        settings=carb.settings.get_settings();settings.set('/rtx/post/dlss/execMode',2);settings.set('/rtx/dlss/frameGeneration',False)
        target=RenderTargetFactory(False,resolution=(960,720)).create(stage,'portable_completion',camera_path=meta['camera_prim'])
        cap=CameraRenderer.open(stage,'portable_completion',app,target,warmup_steps=64,force_identity_exposure=False)
        for frame in [0,meta['frames']//2,meta['frames']-1]:
            settings.set('/rtx-transient/post/dlss/forceParamReset',True);rep.orchestrator.set_next_rt_subframes(16)
            rgb=cap.render_at_pose(meta['camera_pose_xyzw'],time_code=float(frame))
            if rgb is None or rgb.shape!=(720,960,3):raise RuntimeError('Invalid portable render')
            Image.fromarray(np.asarray(rgb,dtype=np.uint8)).save(a.snapshots/f'frame_{frame:06d}.png');rendered.append(frame)
    else:
        for frame in range(min(a.frames,meta['frames'])):
            omni.timeline.get_timeline_interface().set_current_time(frame/meta['fps']);app.update()
    result={'status':'PASS_PORTABLE_ISAAC_STAGE_LOAD','snapshot_frames':rendered,'physics_evaluated':False,'primary_metric':'NOT_EVALUATED'}
    if a.snapshots:(a.snapshots/'load_evidence.json').write_text(json.dumps(result,indent=2)+'\\n')
    print(json.dumps(result),flush=True)
except BaseException as exc:
    result={'status':'FAIL_PORTABLE_ISAAC_STAGE_LOAD','error':type(exc).__name__+': '+str(exc),'traceback':traceback.format_exc(),'physics_evaluated':False}
    if a.snapshots:(a.snapshots/'load_evidence.json').write_text(json.dumps(result,indent=2)+'\\n')
    print(json.dumps(result),flush=True);traceback.print_exc()
finally:
    try:
        if cap is not None:cap.close()
    finally:
        if app is not None:app.close()
'''


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--render',type=Path,default=DEFAULT_RENDER)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT);parser.add_argument('--validate',type=Path)
    parser.add_argument('--report',type=Path)
    args=parser.parse_args();report=validate_bundle(args.validate) if args.validate else build(args.render,args.output)
    if args.report:save(args.report,report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
