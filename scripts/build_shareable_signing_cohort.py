#!/usr/bin/env python3
"""Package hash-bound reviewed signing humanoid outputs with shared robots.

CPU-only. Original source environments, human targets, and human-model assets
are excluded. The default retains the original seventeen-sample cohort;
--review-manifest selects a new, separately reviewed cohort. This does not
generate/review new motion or change Git state.
"""
from pathlib import Path
import argparse
import json
import re
import shutil
import tempfile

import numpy as np

from build_shareable_humanoid_scene import checked, save, LOCAL_MARKERS
from build_shareable_signing_humanoid import filtered_motion, notices
from humanoid_source_retarget import load_humanoid_tracks
from signing_bundle_runtime import ACTORS, FIELDS, sha, safe_path, compose_sample, validate_inventory, matrices

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT/'examples/real_human/wlasl_07069_humanoid'
REVIEW_REPORTS = ('reports/signing_humanoid_pilot10_render_review.json',
                  'reports/signing100_first4_independent_audit.json')


def reviewed_inputs(manifest=None):
    if manifest is not None:
        frozen = json.loads(Path(manifest).read_text())
        rows = frozen.get('samples', [])
        if (frozen.get('schema') != 'reviewed_signing_bundle_inputs_v1'
                or not isinstance(rows, list) or not 1 <= len(rows) <= 200):
            raise ValueError('Need 1..200 explicitly reviewed signing samples')
        inputs, identities = [], set()
        for row in rows:
            render = checked(row['render_evidence'])
            review = checked(row['visual_review'])
            evidence = json.loads(render.read_text())
            require_review(render, review, evidence, json.loads(review.read_text()))
            identity = (evidence['dataset'], evidence['sample_id'])
            if identity[0] not in ('autsl', 'wlasl') or identity in identities:
                raise ValueError('Unexpected dataset or duplicate source sample')
            identities.add(identity)
            inputs.append((render, review))
        return inputs
    old, new = [json.loads((ROOT/p).read_text()) for p in REVIEW_REPORTS]
    if old['status'] != 'PASS_13_SAMPLED_RENDER_VISIBILITY' or len(old['samples']) != 13:
        raise ValueError('Require frozen reviewed original thirteen')
    if new['status'] != 'PASS_SOURCE_CHAIN_AND_SAMPLED_VISIBILITY_ONLY' or len(new['samples']) != 4:
        raise ValueError('Require reviewed new four')
    inputs = []
    for row in old['samples']:
        render = Path(row['evidence'])
        if row['evidence_sha256'] != sha(render) or row['visual_review'] != 'PASS_SAMPLED_RENDER_VISIBILITY_ONLY':
            raise ValueError('Original cohort render/review changed')
        inputs.append((render, checked(row['review'])))
    for row in new['samples']:
        checked(row['audit'])
        review = checked(row['visual_reviews'][-1])
        inputs.append((review.parent/'render_evidence.json', review))
    identities = [(json.loads(p.read_text())['dataset'], json.loads(p.read_text())['sample_id']) for p, _ in inputs]
    if len(set(identities)) != 17:
        raise ValueError('Duplicate source sample')
    return inputs


def require_review(render_path, review_path, render, review):
    rh = review.get('render_evidence_sha256', review.get('render_evidence', {}).get('sha256'))
    vh = review.get('video_sha256', review.get('video', {}).get('sha256'))
    if (review['status'] != 'PASS_SAMPLED_RENDER_VISIBILITY_ONLY'
            or not review.get('actual_visual_inspection', review.get('actual_visual_review', False))
            or rh != sha(render_path) or vh != render['video_sha256']):
        raise ValueError('Actual hash-bound visual review required')
    if ((review['dataset'], review['sample_id']) != (render['dataset'], render['sample_id'])
            or render['environment_kind'] != 'none_neutral_renderer_background'
            or render['source_environment_reconstructed'] or render['physics_evaluated']
            or render['primary_metric']['status'] != 'NOT_EVALUATED'
            or render['status'] != 'PASS_PENDING_VISUAL_INSPECTION'
            or not render['full_source_sequence_rendered']
            or render['source_frames'] != render['frames_written']):
        raise ValueError('Unreviewed, partial, or non-neutral render')
    if render['rendered_source_offsets'] != list(range(render['source_frames'])):
        raise ValueError('Rendered source frames omitted or reordered')
    reviewed_offsets(review, render['source_frames'])


def reviewed_offsets(review, frames):
    offsets = review.get('reviewed_source_frame_offsets', review.get('sampled_source_offsets',
                         review.get('inspected_frame_indices', review.get('actually_viewed_frame_offsets'))))
    if (not isinstance(offsets, list) or not offsets
            or any(type(i) is not int or not 0 <= i < frames for i in offsets)
            or len(set(offsets)) != len(offsets)):
        raise ValueError('Need explicit unique reviewed frame offsets inside the source sequence')
    return offsets


def mesh_signature(stage):
    """Geometry/topology at every robot mesh, excluding animated link placement."""
    from pxr import UsdGeom
    result = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            path = str(prim.GetPath())
            if not path.startswith('/World/Actors/'):
                raise ValueError('Non-robot mesh in scene')
            mesh = UsdGeom.Mesh(prim)
            result[path] = tuple(str(a.Get()) for a in (mesh.GetPointsAttr(), mesh.GetFaceVertexCountsAttr(),
                mesh.GetFaceVertexIndicesAttr(), mesh.GetNormalsAttr()))
    return result


def copy_shared(output):
    from pxr import Sdf, Gf, Usd, UsdUtils
    validate_inventory(PRIOR) if (PRIOR/'catalog.json').exists() else verify_prior_checksums()
    (output/'shared').mkdir()
    shutil.copytree(PRIOR/'scene/assets', output/'shared/assets')
    src = Sdf.Layer.FindOrOpen(str(PRIOR/'scene/replay.usda'))
    layer = Sdf.Layer.CreateAnonymous('shared_robot_template.usda')
    layer.TransferContent(src)
    paths = []
    layer.Traverse(Sdf.Path.absoluteRootPath, paths.append)
    for path in paths:
        attr = layer.GetAttributeAtPath(path)
        if attr is None:
            continue
        if attr.HasInfo('timeSamples'):
            attr.ClearInfo('timeSamples')
        if str(path).startswith('/World/Actors/') and attr.name == 'xformOp:transform':
            attr.default = Gf.Matrix4d(1)
    layer.startTimeCode = 0
    layer.endTimeCode = 0
    layer.framesPerSecond = 30
    layer.timeCodesPerSecond = 30
    layer.documentation = 'Shared neutral robot display template; no human motion or source environment. Load a catalog sample using load_sample.py.'
    layer.Export(str(output/'shared/robots.usda'))
    layers, assets, missing = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(output/'shared/robots.usda')))
    if assets or missing or len(layers) != 27:
        raise ValueError('Unexpected shared model graph')
    for item in layers:
        if not Path(item.realPath).resolve().is_relative_to(output):
            raise ValueError('External model dependency')
    return mesh_signature(Usd.Stage.Open(str(output/'shared/robots.usda')))


def verify_prior_checksums():
    manifest = json.loads((PRIOR/'checksums.json').read_text())
    for row in manifest['files']:
        p = safe_path(PRIOR, row['path'])
        if p.stat().st_size != row['bytes'] or sha(p) != row['sha256']:
            raise ValueError('Previously published shared assets changed')


def build(output, review_manifest=None):
    from pxr import Usd
    inputs = reviewed_inputs(review_manifest)
    manifest_sha = sha(review_manifest) if review_manifest is not None else None
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Fresh cohort directory required')
    output.mkdir(parents=True)
    expected_meshes = copy_shared(output)
    prior_sample = json.loads((PRIOR/'sample.json').read_text())
    shared_names = {}
    with np.load(PRIOR/'robot_motion.npz', allow_pickle=False) as z:
        shared_names = {actor: z[actor+'_link_names'].tolist() for actor in ACTORS}
    catalog = {'schema_version': 1, 'scene_template': 'shared/robots.usda',
               'actor_prim_paths': prior_sample['actor_prim_paths'], 'actor_link_names': shared_names,
               'primary_metric': 'NOT_EVALUATED', 'samples': []}
    sources = []
    (output/'samples').mkdir()
    for rp, vp in inputs:
        render, review = json.loads(rp.read_text()), json.loads(vp.read_text())
        require_review(rp, vp, render, review)
        ds, sid, uid = render['dataset'], render['sample_id'], render['user_id']
        if ds not in ('autsl', 'wlasl') or not re.fullmatch(r'[A-Za-z0-9_-]+', sid):
            raise ValueError('Unexpected identity')
        tp = checked(render['humanoid_retarget_evidence'])
        target = json.loads(tp.read_text())
        if target['status'] != 'PASS_KINEMATIC_TARGET_FIT' or not target['target_fit_gate']['passed']:
            raise ValueError('Failed fit cannot enter reviewed release')
        tracks = load_humanoid_tracks(tp)  # Actual every-frame articulated FK and fixed wrist mounts.
        if set(tracks.actors) != set(ACTORS) or tracks.frame_count != render['source_frames']:
            raise ValueError('Wrong actor/frame scope')
        mp = checked(target['motion'])
        scene = checked({'path': render['animated_usd'], 'sha256': render['animated_usd_sha256']})
        video = checked({'path': render['video'], 'sha256': render['video_sha256']})
        if mesh_signature(Usd.Stage.Open(str(scene))) != expected_meshes:
            raise ValueError('Shared robot geometry differs from accepted scene')
        manifest_path = Path(target['metadata']['source_manifest'])
        if sha(manifest_path) != target['metadata']['source_manifest_sha256']:
            raise ValueError('Frozen source manifest changed')
        manifest = json.loads(manifest_path.read_text())
        matches = [x for x in manifest['samples'] if x['sample_id'] == sid]
        if len(matches) != 1:
            raise ValueError('Ambiguous source identity')
        row = matches[0]
        if row['user_id'] != uid or row['action'] != render['semantic_action'] or row['explicit_persona'] != target['metadata']['explicit_persona']:
            raise ValueError('Released identity/action/persona changed')
        config = json.loads(checked(target['config']).read_text())
        inferred = config.get('offscreen_upper_target_policy') == 'explicit_model_inference'
        scope = 'PARTIAL_MODEL_INFERRED_COMPLETION' if inferred else 'PASS_KINEMATIC_TARGET_FIT_ONLY'
        key = ds+'/'+sid
        relative = 'samples/'+ds+'_'+sid
        directory = output/relative
        directory.mkdir()
        arrays = filtered_motion(mp, directory/'robot_motion.npz')
        for actor in ACTORS:
            if arrays[actor+'_link_names'].tolist() != shared_names[actor]:
                raise ValueError('Shared model link mapping differs')
            for name, path in prior_sample['actor_prim_paths'][actor].items():
                if render['usd_export_verification']['sample_counts_by_prim'].get(path) != tracks.frame_count:
                    raise ValueError('Accepted USD link mapping differs')
        shutil.copyfile(video, directory/'replay.mp4')
        prov = row['provenance']
        labels = ({'class_id':prov['class_id'], 'turkish_gloss':prov['turkish_gloss'], 'split':row.get('split')}
                  if ds == 'autsl' else {'gloss':row['action'], 'variation_id':row.get('condition',{}).get('variation_id'),
                      'split':prov.get('source_record',{}).get('split')})
        with np.load(mp, allow_pickle=False) as mixed:
            indices = {'left_shoulder':5,'right_shoulder':6,'left_elbow':7,'right_elbow':8,'left_wrist':62,'right_wrist':41}
            offscreen = {name:int(np.count_nonzero(~mixed['target_inside_image'][:,i])) for name,i in indices.items()}
            excluded = sorted(set(mixed.files)-set(FIELDS))
        if any(offscreen.values()) and not inferred:
            raise ValueError('Offscreen targets require explicit inference policy')
        meta = {'key':key,'dataset':ds,'sample_id':sid,'user_id':uid,'semantic_action':row['action'],
            'released_labels':labels,'explicit_persona':row['explicit_persona'],'latent_style':None,
            'action_condition':row.get('condition',{}),
            'user_history':[{'sample_id':s['sample_id'],'semantic_action':s['action']} for s in manifest['samples'] if s['user_id']==uid and s['sample_id']!=sid],
            'history_scope':'Same-user source labels only; no ordering, history trajectories, demographics or learned style inferred.',
            'frames':tracks.frame_count,'fps':tracks.fps,'timing_kind':target['timing_kind'],
            'source_frame_indices':arrays['source_frame_indices'].tolist(),'motion':relative+'/robot_motion.npz',
            'video':relative+'/replay.mp4','video_sha256':sha(video),'camera':render['camera'],
            'overall_status':scope,'kinematic_target_fit':target['target_fit_gate'],
            'requires_model_inference_label':inferred,'offscreen_upper_target_frame_counts':offscreen,
            'visibility_scope':'Image-bound eligibility only, not occlusion confidence; aggregate provenance, no human targets included.',
            'robot_embodiment':render['humanoid_metadata']['robot_embodiment'],
            'environment_kind':'neutral_robot_display','source_environment_reconstructed':False,
            'source_video_included':False,'source_texture_included':False,'physics_evaluated':False,'primary_metric':'NOT_EVALUATED',
            'limitations':render['humanoid_metadata']['limitations']+[
                'Neutral lower-body joints and renderer background do not recover observed legs, floor or source room.',
                'Published arrays are independently predicted robot states. Human targets, confidence/eligibility arrays and source media are excluded.',
                'Only sampled frames were visually inspected. Full videos were decoded; sign semantics and persona-conditioned task success were not evaluated.']}
        save(directory/'sample.json',meta)
        save(directory/'provenance.json',{'render_evidence_sha256':sha(rp),'visual_review_sha256':sha(vp),
            'retarget_evidence_sha256':sha(tp),'source_mixed_motion_sha256':sha(mp),'source_manifest_sha256':sha(manifest_path),
            'original_scene_sha256':sha(scene),'robot_motion_fields':list(FIELDS),'excluded_motion_fields':excluded,
            'all_frame_source_fk_and_mount_validation':'PASS','original_files_modified':False,
            'reviewed_source_offsets':reviewed_offsets(review, tracks.frame_count),
            'source_annotation':{k:v for k,v in prov.items() if k in ('annotation_url','annotation_sha256','source_commit','label_source_url','gloss_source_url','label_source_sha256','gloss_source_sha256')},
            'no_source_video_texture_human_model_or_targets':True})
        catalog['samples'].append({'key':key,'metadata':relative+'/sample.json','overall_status':scope,
                                   'frames':tracks.frame_count,'fps':tracks.fps})
        sources.append({'dataset':ds,'sample_id':sid,'source_render_sha256':sha(rp),'source_retarget_sha256':sha(tp),
                        'all_frame_FK_checked':tracks.frame_count,'video_bytes':video.stat().st_size})
    save(output/'catalog.json',catalog)
    shutil.copyfile(ROOT/'scripts/signing_bundle_runtime.py', output/'load_sample.py')
    shutil.copytree(PRIOR/'licenses',output/'licenses')
    (output/'THIRD_PARTY_NOTICES.md').write_text(notices('autsl')+'\n'+notices('wlasl'))
    (output/'README.md').write_text(README if review_manifest is None else cohort_readme(catalog))
    review_sources = ([{'repository_path':p,'sha256':sha(ROOT/p)}for p in REVIEW_REPORTS]
                      if review_manifest is None else [{'kind':'reviewed_signing_bundle_inputs_v1','sha256':manifest_sha}])
    if review_manifest is not None and sha(review_manifest) != manifest_sha:
        raise ValueError('Review manifest changed while building')
    save(output/'provenance.json',{'reviewed_cohort_reports':review_sources,
        'shared_assets_source':'examples/real_human/wlasl_07069_humanoid/scene/assets',
        'shared_asset_checksums_sha256':sha(PRIOR/'checksums.json'),
        'robot_mesh_geometry_changed':False,'robot_motion_resampled':False,'new_source_reconstruction':False,
        'changes':'Shared dependencies copied once. Prior animation removed from shared template; each exact robot FK sequence composes a new animation at load time.',
        'sources':sources})
    save(output/'checksums.json',{'algorithm':'sha256','files':[{'path':str(p.relative_to(output)),
        'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(output.rglob('*')) if p.is_file()]})
    expected_keys = [x['key'] for x in catalog['samples']]
    report = validate_bundle(output, expected_keys)
    with tempfile.TemporaryDirectory(prefix='signing-cohort-relocated-') as temporary:
        relocated = Path(temporary)/'isolated_bundle'
        shutil.copytree(output,relocated)
        report['relocated_validation'] = validate_bundle(relocated, expected_keys)
    report['isaac_load_smoke'] = 'NOT_ATTEMPTED_PENDING_ROOT_GPU_WINDOW'
    return report


def validate_bundle(output, expected_keys=None):
    from pxr import Sdf, Usd, UsdGeom, UsdUtils
    output=Path(output).resolve();catalog=validate_inventory(output)
    keys = [x['key'] for x in catalog['samples']]
    if not 1 <= len(keys) <= 200 or len(set(keys)) != len(keys):
        raise ValueError('Wrong cohort')
    if expected_keys is not None and keys != expected_keys:
        raise ValueError('Cohort identities/order differ from reviewed inputs')
    for p in output.rglob('*'):
        if p.is_file():
            if p.stat().st_size >= 50_000_000 or any(x.encode() in p.read_bytes() for x in LOCAL_MARKERS):
                raise ValueError('Oversized file or private filesystem path')
    template=safe_path(output,catalog['scene_template'])
    layers,assets,unresolved=UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(template)))
    if assets or unresolved or len(layers)!=27:raise ValueError('Wrong dependency graph')
    for layer in layers:
        if not Path(layer.realPath).resolve().is_relative_to(output):raise ValueError('External dependency')
        if any(Path(r).is_absolute() or '://' in r for r in layer.GetExternalReferences()):raise ValueError('Nonrelative dependency')
        if layer.ListAllTimeSamples():raise ValueError('Shared template retains prior animation')
    maximum=0.;comparisons=0;frames=0
    for row in catalog['samples']:
        stage,sample,arrays=compose_sample(output,row['key']);n=sample['frames'];frames+=n
        if set(p.GetName() for p in stage.GetDefaultPrim().GetChildren()) != {'Actors','Camera','ActorDisplayLight'}:
            raise ValueError('Unexpected scene content')
        if stage.GetEndTimeCode()!=n-1 or stage.GetTimeCodesPerSecond()!=sample['fps']:raise ValueError('Clock changed')
        expected={a:matrices(arrays[a+'_positions_m'],arrays[a+'_quaternions_wxyz'])for a in ACTORS}
        for a in ACTORS:
            for name in arrays[a+'_link_names'].tolist():
                attr=stage.GetPrimAtPath(catalog['actor_prim_paths'][a][name]).GetAttribute('xformOp:transform')
                if attr.GetTimeSamples()!=list(range(n)):raise ValueError('Missing full animation samples')
        for f in range(n):
            cache=UsdGeom.XformCache(Usd.TimeCode(f))
            for a in ACTORS:
                for i,name in enumerate(arrays[a+'_link_names'].tolist()):
                    actual=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(catalog['actor_prim_paths'][a][name]))).T
                    error=float(np.abs(actual-expected[a][f,i]).max());maximum=max(maximum,error);comparisons+=1
                    if error>1e-6:raise ValueError('Published robot animation changed')
    return {'status':'PASS_SHARED_PORTABLE_SIGNING_COHORT_CPU','samples':len(catalog['samples']),
        'source_frames':frames,'files':sum(p.is_file() for p in output.rglob('*')),
        'bytes':sum(p.stat().st_size for p in output.rglob('*') if p.is_file()),'shared_usd_dependencies':27,
        'external_private_dependencies':0,'human_target_arrays_included':False,'source_media_included':False,
        'world_transform_comparisons':comparisons,'maximum_matrix_abs_error':maximum,
        'model_inferred_partial_samples':sum(x['overall_status']=='PARTIAL_MODEL_INFERRED_COMPLETION'for x in catalog['samples']),
        'physics_evaluated':False,'primary_metric':'NOT_EVALUATED'}


def cohort_readme(catalog):
    from collections import Counter
    rows = catalog['samples']
    counts = Counter(row['key'].split('/')[0] for row in rows)
    frames = sum(row['frames'] for row in rows)
    inferred = sum(row['overall_status'] == 'PARTIAL_MODEL_INFERRED_COMPLETION' for row in rows)
    example = rows[0]['key']
    return f'''# Reviewed humanoid signing replays

This incremental collection contains {len(rows)} samples ({counts['autsl']} AUTSL,
{counts['wlasl']} WLASL), retaining all {frames:,} source frames. One G1 + Sharpa
robot asset set is shared. Earlier published collections remain unchanged.

```bash
python load_sample.py --list
python load_sample.py --sample {example} --headless --snapshots NEW_OUTPUT
python load_sample.py --sample {example} --export-usd NEW_REPLAY.usda
```

Snapshots require separately installed Isaac Sim and previously accepted terms.
CPU export needs USD Python and NumPy. Retain the full directory at the exported
file's relative dependency path. The shared template alone has empty link poses;
use the loader to compose an animation. No source dataset, human model, model
inference or paid API is needed.

Each sample includes robot-only joint/FK arrays, a reviewed neutral MP4,
anonymous signer ID, released action/variation labels and available explicit
persona. Missing fields remain missing. History contains same-user labels,
without inferred chronology, demographics or learned style.

{inferred} samples require **PARTIAL_MODEL_INFERRED_COMPLETION** because upper-limb
targets leave the source image. Lower-body joints are neutral where unobserved.
All videos were decoded; only the recorded sampled frames were visually checked.
Kinematic fit and visibility do not establish signing correctness, balance,
collision, contact or physics. Personalized goal-state task success remains
**NOT_EVALUATED** for every sample. See each sample's metadata for its limits.

This is a neutral robot display. Original human videos, background textures,
human targets/models and checkpoints are excluded. See `THIRD_PARTY_NOTICES.md`,
`licenses/`, `provenance.json` and `checksums.json`. Dataset-derived results retain
the narrow noncommercial research scope; robot assets retain separate terms.
'''


README='''# Seventeen reviewed humanoid signing replays

Eight AUTSL and nine WLASL samples share one G1 + Sharpa robot asset set.
All 1,091 source frames and their original clocks are retained. These include
13 upgrades of the original ten-sample pilots and four newly processed source
IDs. The original pilot examples are separate and unchanged.

```bash
python load_sample.py --list
python load_sample.py --sample autsl/signer0_sample25 --headless --snapshots NEW_OUTPUT
python load_sample.py --sample wlasl/17710 --export-usd NEW_REPLAY.usda
```

The snapshot command requires a separately installed Isaac Sim with terms
already accepted by the operator. It generates the complete animation and
renders first/middle/last frames without stepping dynamics. CPU export needs
USD Python and NumPy; retain this entire directory at the exported file's
relative dependency path. No source dataset, human model, V2D checkout, GPU
model inference, or paid API is required. Do not open the shared template by
itself: its link poses are deliberately empty until a sample is composed.

Each sample includes robot-only joint/FK arrays, a reviewed neutral MP4,
anonymous signer identity, released gloss/class/variation and available
explicit persona. Missing persona stays empty. Variation is an action
condition; same-user history entries are labels, not chronological trajectories.

**All nine WLASL samples remain PARTIAL_MODEL_INFERRED_COMPLETION** because
some upper-limb targets lie outside the source image. Lower-body joints are
declared neutral where unobserved. A target-fit PASS and sampled render review
do not establish observed anatomy, semantic signing correctness, collision,
balance, contact or physical execution. The primary personalized goal-state
task success is **NOT_EVALUATED** for all 17 samples.

This is neutral robot display, not recovered source scenery. Human videos,
background textures, landmarks/targets, masks, MHR/MANO/SMPL-X models and
checkpoints are excluded. Robot meshes are shared unchanged. See
`THIRD_PARTY_NOTICES.md`, `licenses/`, `provenance.json` and `checksums.json`.
Dataset-derived robot results retain the narrow noncommercial research scope;
vendor assets retain their separate BSD/Apache terms.
'''


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'examples/real_human/signing_humanoid_cohort17')
    p.add_argument('--validate',type=Path)
    p.add_argument('--review-manifest',type=Path,help='Frozen hash-bound actual reviews for a new cohort; use a fresh --output')
    p.add_argument('--report',type=Path,required=True)
    a=p.parse_args()
    if a.validate and a.review_manifest:
        p.error('--review-manifest is for a new build; --validate checks an existing collection')
    if a.review_manifest and a.output.resolve() == (ROOT/'examples/real_human/signing_humanoid_cohort17').resolve():
        p.error('A new review manifest requires a separate --output')
    r=validate_bundle(a.validate) if a.validate else build(a.output,a.review_manifest)
    save(a.report,r);print(json.dumps(r,indent=2))


if __name__=='__main__':main()
