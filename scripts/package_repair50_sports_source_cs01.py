"""Private immutable-source replay package for 605–607, not task success."""
from pathlib import Path
import hashlib,json,shutil
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom

ROOT=Path('/home/myid/zl00705/RoboBench_interaction_20261010')
OUT=ROOT/'outputs/repair50_20261019/private_replay'
assert ROOT.exists() and not OUT.exists(),'CS01 fresh destination only'
catalog=json.loads((ROOT/'motion_player/index.json').read_text());rows=[];reports=[]
bundle=OUT/'input/motion_player/bundles/sports_source3_private'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for n in [605,606,607]:
    row=next(r for r in catalog['samples'] if r['number']==n);pb=row['playback'];base=ROOT/'outputs/recheck700_20261015/input/motion_player/bundles'/pb['bundle'];original_meta=base/pb['metadata'];meta=json.loads(original_meta.read_text());source=base/meta['motion'];source_sha=sha(source)
    sid=row['sample_id'];assert sid==meta['sample_id'] and row['user_id']=='P'+sid.split('P')[1][:3]
    folder=bundle/'samples'/sid;folder.mkdir(parents=True)
    shutil.copy2(source,folder/'motion.npz');shutil.copy2(original_meta,folder/'original_sample.json')
    for name in ['source.skeleton','retarget_result.json']:shutil.copy2(original_meta.parent/name,folder/name)
    stage=Usd.Stage.Open(str(base/meta['animated_scene']));assert stage
    original_times=[]
    with np.load(source,allow_pickle=False) as z:
        times=z['target_times_seconds'].copy();assert len(times)==meta['frames'];original_times=times.tolist()
        flat=stage.Flatten();filename=folder/'scene.usdc';flat.Export(str(filename));reopened=Usd.Stage.Open(str(filename));maximum=0.;checks=0
        for actor in meta['actors']:
            p=z[actor+'_positions_m'];q=z[actor+'_quaternions_wxyz'];rot=Rotation.from_quat(q[..., [1,2,3,0]].reshape(-1,4)).as_matrix().reshape(*q.shape[:-1],3,3)
            for k,name in enumerate(z[actor+'_link_names'].tolist()):
                xf=UsdGeom.Xformable(reopened.GetPrimAtPath(meta['actor_prim_paths'][actor][name]))
                for i,t in enumerate(times):
                    expected=np.eye(4);expected[:3,:3]=rot[i,k];expected[:3,3]=p[i,k];actual=np.asarray(xf.ComputeLocalToWorldTransform(Usd.TimeCode(float(t*meta['fps'])))).T
                    maximum=max(maximum,float(np.max(abs(actual-expected))));checks+=1
        assert maximum<1e-6 and not reopened.GetCompositionErrors()
    derived=dict(meta,motion=f'samples/{sid}/motion.npz',animated_scene=f'samples/{sid}/scene.usdc',
        replay_package_scope='Source kinematic replay; no physical task or source-persona behavior certification',
        number=n,user_id=row['user_id'],original_motion_sha256=source_sha,original_metadata_sha256=sha(original_meta))
    (folder/'sample.json').write_text(json.dumps(derived,indent=2)+'\n')
    updated=json.loads(json.dumps(row));updated['playback'].update(bundle='sports_source3_private',metadata=f'samples/{sid}/sample.json');rows.append(updated)
    assert sha(source)==sha(folder/'motion.npz')==source_sha
    reports.append(dict(number=n,sample_id=sid,user_id=row['user_id'],evidence_link=f'https://personarobotbench.zhanghaichao.xyz/proxy/8765/status700.html#clip-{n}',
        source_motion_sha256=source_sha,source_metadata_sha256=sha(original_meta),source_arrays_unchanged=True,native_clock_sha256=hashlib.sha256(times.tobytes()).hexdigest(),
        frames=len(times),native_matrix_checks=checks,maximum_matrix_error=maximum,source_identity_binding='VERIFIED',source_persona_behavior='NOT_VALIDATED',
        task_success='NOT_VALIDATED',physics_evaluated=False,private_package=True))
files=[dict(path=str(p.relative_to(bundle)).replace('\\','/'),bytes=p.stat().st_size,sha256=sha(p)) for p in bundle.rglob('*') if p.is_file()]
(bundle/'checksums.json').write_text(json.dumps(dict(files=files),indent=2)+'\n')
(OUT/'input/motion_player/index.json').write_text(json.dumps(dict(schema_version=1,commit=catalog['commit'],numbering='Original frozen IDs; private subset, no renumbering',ranges=[dict(dataset='ntu120',start=605,end=607,portable_samples=3,video_samples=0)],source_index_sha256=sha(ROOT/'motion_player/index.json'),samples=rows),indent=2)+'\n')
(OUT/'input/scripts').mkdir(exist_ok=True);shutil.copy2(ROOT/'scripts/standalone_motion_reader.py',OUT/'input/scripts/standalone_motion_reader.py')
(OUT/'package_report.json').write_text(json.dumps(dict(scope='Private source replay packaging and CPU native-anchor verification only',samples=reports),indent=2)+'\n')
print(json.dumps(dict(path=str(OUT),samples=len(rows),native_matrix_checks=sum(r['native_matrix_checks'] for r in reports))))
