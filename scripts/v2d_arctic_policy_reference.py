"""Pinned source CAD references for independent G1 policy environments.

Only static asset identity is shared. Each query's source identity, support
and intent remain separately validated; captured query layouts are not claimed.
"""
import hashlib
import json
from pathlib import Path

REFERENCES={
 'ketchup':{'reference_id':455,'query':'s09/ketchup_use_02','ids':[455,463,465,468,471,480,481,484,488,495,499],
  'scene':'31958e340b99c0126098cda272ce1d0ab943f686a45efe68269ccba6353e0709','urdf':'f6eb6e88a98736fc522c13dde67cdf20356e4e2271f7fbf38d66878cac05e39e','variant':'03'},
 'capsulemachine':{'reference_id':458,'query':'s04/capsulemachine_use_01','ids':[456,458,461,467,470,473,479,483,487,491,492,496,498],
  'scene':'b939d52b6d498e2fcfd2adfd25fade9c2c5cab53e7ac559d4b707ecaf0e28f37','urdf':'a7148ac99aea3674a101e882e1e024ced772a0b4fb8473b701bdeae3bf3139ad','variant':'03'},
 'box':{'reference_id':460,'query':'s07/box_use_02','ids':[460,462,469,472,475,477,482,486,490,497],
  'scene':'8738356d5b6f5dedde8a6cdcdde69bba096a584fbc4995814afe9fb892f42b54','urdf':'019a876c327a67427268c03df79a6e4e8b186373bbdfb57d58c50d53052f3e84','variant':'03'},
 'laptop':{'reference_id':454,'query':'s10/laptop_use_02','ids':[457],
  'scene':'303c062af15b75be09caa5af5c33a71d864410ef69268cd3cf4392f20601f3c7','urdf':'c5f3fe710378b6a9186868a192f9032286a39f385714b833c78132d527b74650','variant':'08'}}
GRAB_IDS={456,457,465}
IDS=tuple(sorted(i for ref in REFERENCES.values() for i in ref['ids']))


def family_for(number):
    return next((name for name,ref in REFERENCES.items() if number in ref['ids']),None)


def expected_action(number):
    family=family_for(number)
    if family is None:raise ValueError('Unregistered ARCTIC policy ID')
    return ('grab ' if number in GRAB_IDS else 'use ')+family


def verify_inputs(build,family):
    ref=REFERENCES[family];inputs=build['input_sha256']
    scenes={v for k,v in inputs.items() if k.replace('\\','/').endswith('/scene.usdc')}
    urdfs={v for k,v in inputs.items() if k.replace('\\','/').endswith('/'+family+'.urdf')}
    if ref['scene'] not in scenes or ref['urdf'] not in urdfs:
        raise ValueError('Not the approved source scene/URDF for this object family')


def declare_binding(scene,family):
    scene=Path(scene).resolve(strict=True);build=json.loads((scene.parent/'build.json').read_text());verify_inputs(build,family)
    digest=hashlib.sha256(scene.read_bytes()).hexdigest()
    if digest!=build['output_scene_sha256'] or not build['source_geometry_points_preserved']:raise ValueError('Unbound scene')
    ref=REFERENCES[family]
    return {'schema':'v2d_shared_articulated_policy_environment.v1','object_family':family,
        'reference_id':ref['reference_id'],'reference_query_id':ref['query'],'allowed_query_ids':ref['ids'],
        'scene_sha256':digest,'reference_input_scene_sha256':ref['scene'],'reference_urdf_sha256':ref['urdf'],
        'captured_query_initial_state_preserved':False,'source_motion_used_as_controller':False}


def validate_binding(root,scene,build,number):
    family=family_for(number)
    if family is None:raise ValueError('Unregistered task')
    path=Path(scene).parent/'articulated_policy_environment_binding.json'
    actual=json.loads(path.read_text());expected=declare_binding(scene,family)
    if actual!=expected:raise ValueError('Shared object fixture/query binding mismatch')
    index=json.loads((Path(root)/'motion_player/index.json').read_text())['samples']
    reference=next(r for r in index if r['number']==REFERENCES[family]['reference_id'])
    if reference['sample_id']!=expected['reference_query_id'] or reference['action']!='use '+family:
        raise ValueError('Reference geometry source differs from registry')
    return {**actual,'binding_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
