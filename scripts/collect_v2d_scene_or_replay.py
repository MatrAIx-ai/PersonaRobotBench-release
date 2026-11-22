"""Return a bound private scene/replay and verify every file, without deletion.

Artifact collection is never a new model trial, source replay or acceptance.
The local measured episode supplies the expected scene/trace fingerprints.
"""
import argparse
import hashlib
import json
from pathlib import Path,PurePosixPath
import shlex
import subprocess
import time
import uuid
try:
    from .v2d_arctic_policy_reference import verify_inputs,REFERENCES
    from .v2d_laptop_reference import LAPTOP_USE_IDS,REFERENCE_QUERY_ID,REFERENCE_INPUT_SCENE_SHA256,verify_reference_inputs
except ImportError:
    from v2d_arctic_policy_reference import verify_inputs,REFERENCES
    from v2d_laptop_reference import LAPTOP_USE_IDS,REFERENCE_QUERY_ID,REFERENCE_INPUT_SCENE_SHA256,verify_reference_inputs


def manifest(host,root,kind):
    code='import json,hashlib\nfrom pathlib import Path\nroot=Path('+repr(root)+')\n'
    name='render.json' if kind=='replay' else 'build.json'
    code+='report=json.loads((root/'+repr(name)+').read_text())\n'
    if kind=='replay':code+='assert report["status"]=="RENDERED_MEASURED_STATE_CAMERA_OVERRIDE"\n'
    code+='binding=root/"articulated_policy_environment_binding.json"\nenvironment=json.loads(binding.read_text()) if binding.is_file() else None\n'
    code+='native=root/"policy_environment_binding.json"\nnative_environment=json.loads(native.read_text()) if native.is_file() else None\n'
    code+='files=[]\nfor p in sorted(root.rglob("*")):\n if p.is_symlink():raise ValueError("Unexpected artifact symlink")\n if p.is_file():files.append({"path":str(p.relative_to(root)),"size":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()})\nprint(json.dumps({"report":report,"environment_binding":environment,"native_environment_binding":native_environment,"files":files}))'
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12',host,'python3 -c '+shlex.quote(code)],capture_output=True,text=True,check=True,timeout=60)
    return json.loads(r.stdout)


def validate_binding(value,metadata,kind):
    if kind not in ('scene','replay'):raise ValueError('Unknown artifact kind')
    report=value['report'];files={x['path']:x for x in value['files']}
    for name in files:
        p=PurePosixPath(name)
        if p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name:raise ValueError('Artifact path escapes collection root')
    if kind=='scene':
        if report['output_scene_sha256']!=metadata['source_scene_sha256'] or files['initial.usdc']['sha256']!=metadata['source_scene_sha256']:
            raise ValueError('Scene differs from the executed input')
        if report.get('criteria_sha256'):
            if files['object_success.json']['sha256']!=report['criteria_sha256']:raise ValueError('Scene criterion binding differs')
        elif metadata.get('id') in LAPTOP_USE_IDS:
            verify_reference_inputs(report)
            binding=value.get('native_environment_binding')
            expected={'schema':'v2d_shared_policy_environment.v1','scope':'shared_initial_policy_fixture',
                'reference_clip_id':454,'reference_query_id':REFERENCE_QUERY_ID,'family':'use laptop',
                'allowed_query_ids':list(LAPTOP_USE_IDS),'scene_sha256':metadata['source_scene_sha256'],
                'reference_input_scene_sha256':REFERENCE_INPUT_SCENE_SHA256,
                'captured_query_initial_state_preserved':False,'source_motion_used_as_controller':False}
            frozen=metadata.get('environment_binding',{})
            if (binding!=expected or 'policy_environment_binding.json' not in files
                or frozen!={**expected,'binding_sha256':files['policy_environment_binding.json']['sha256']}
                or report.get('source_geometry_points_preserved') is not True):
                raise ValueError('Native laptop fixture/query/source binding differs')
        else:
            binding=value.get('environment_binding') or {};family=binding.get('object_family')
            if family not in REFERENCES or 'articulated_policy_environment_binding.json' not in files:raise ValueError('Missing registered ARCTIC scene binding')
            ref=REFERENCES[family];verify_inputs(report,family)
            expected={'schema':'v2d_shared_articulated_policy_environment.v1','object_family':family,
                'reference_id':ref['reference_id'],'reference_query_id':ref['query'],'allowed_query_ids':ref['ids'],
                'scene_sha256':metadata['source_scene_sha256'],'reference_input_scene_sha256':ref['scene'],
                'reference_urdf_sha256':ref['urdf'],'captured_query_initial_state_preserved':False,'source_motion_used_as_controller':False}
            if binding!=expected or metadata['id'] not in ref['ids'] or report.get('source_geometry_points_preserved') is not True:
                raise ValueError('ARCTIC scene/query/source binding differs')
    else:
        if (report['source_trace_sha256']!=metadata['trace_sha256'] or report['source_scene_sha256']!=metadata['asset_scene_sha256']
            or report['geometry_baseline_sha256'] not in (metadata['source_scene_sha256'],metadata['asset_scene_sha256'])):
            raise ValueError('Replay differs from the measured episode')
        if files['renderer_snapshot.py']['sha256']!=report['renderer_sha256']:raise ValueError('Renderer snapshot binding differs')
        if report.get('framing_helper_sha256') and files['framing_helper_snapshot.py']['sha256']!=report['framing_helper_sha256']:
            raise ValueError('Replay framing helper binding differs')
        if files['measured_replay.mp4']['sha256']!=report['video_sha256']:raise ValueError('Video binding differs')


def collect(host,remote,episode,target,kind):
    episode=Path(episode).resolve(strict=True);metadata=json.loads((episode/'episode.json').read_text(encoding='utf-8'))
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    if sha(episode/'measured_state.npz')!=metadata['trace_sha256']:raise ValueError('Local measured trace changed')
    if sha(episode/'asset_scene.usdc')!=metadata['asset_scene_sha256']:raise ValueError('Local executed scene changed')
    value=manifest(host,remote,kind);validate_binding(value,metadata,kind)
    target=Path(target).resolve();target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():raise FileExistsError('Preserve existing collected artifact directory')
    pending=target.with_name(target.name+'.partial-'+uuid.uuid4().hex)
    subprocess.run(['scp','-q','-r','-o','BatchMode=yes','-o','ConnectTimeout=12',host+':'+remote,str(pending)],check=True)
    for entry in value['files']:
        f=(pending/entry['path']).resolve()
        if f.is_symlink() or not f.is_relative_to(pending.resolve()) or f.stat().st_size!=entry['size'] or sha(f)!=entry['sha256']:
            raise ValueError('Copied artifact failed integrity check; partial copy preserved')
    if manifest(host,remote,kind)!=value:raise ValueError('Remote artifact changed during collection')
    receipt={'status':kind.upper()+'_ALL_REMOTE_FILES_VERIFIED','id':metadata['id'],'remote_root':remote,'files':value['files'],
             'completed_policy_trial':False,'source_or_remote_files_deleted':False,'new_model_calls':0,'new_physics_steps':0}
    (pending/'collection_receipt.private.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    if pending.resolve().parent!=target.parent:raise ValueError('Pending artifact escaped intended directory')
    for i in range(6):
        try:pending.rename(target);break
        except PermissionError:
            if i==5 or target.exists():raise
            time.sleep(.5*(i+1))
    return {'id':metadata['id'],'status':receipt['status'],'local_directory':str(target),'files_verified':len(value['files']),'completed_policy_trial':False}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('host','remote-root','episode','target'):p.add_argument('--'+n,required=True)
    p.add_argument('--kind',choices=('scene','replay'),required=True);a=p.parse_args()
    print(json.dumps(collect(a.host,a.remote_root,a.episode,a.target,a.kind)))
