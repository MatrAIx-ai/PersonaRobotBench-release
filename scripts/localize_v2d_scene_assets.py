"""Private portable USD variant: localize shader textures, preserve physics.

No source motion, transform, collider, material physics or criterion is edited.
OmniPBR.mdl is a renderer-provided SDK module, not a redistributed image asset.
New paths are an explicit derived variant, never a new physical success result.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from pxr import Sdf,Usd,UsdUtils
try:
    from .translate_v2d_policy_object import same_layer_content
    from .audit_v2d_runtime_scene_pair import compare_stages
except ImportError:
    from translate_v2d_policy_object import same_layer_content
    from audit_v2d_runtime_scene_pair import compare_stages


IMAGES={'.png','.jpg','.jpeg','.bmp','.tga','.exr','.hdr'}
SIDECARS=('policy_environment_binding.json','articulated_policy_environment_binding.json','object_success.json')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def localize(scene,output):
    scene=Path(scene).resolve(strict=True);output=Path(output).resolve()
    if output.exists():raise FileExistsError('Fresh portable output required')
    before_sha=sha(scene);build_path=scene.parent/'build.json';build=json.loads(build_path.read_text())
    if build['output_scene_sha256']!=before_sha:raise ValueError('Source build fingerprint changed')
    source_stage=Usd.Stage.Open(str(scene));source_stage.Load()
    if source_stage.GetCompositionErrors():raise ValueError('Source scene has missing or invalid composition; do not drop referenced geometry')
    original=source_stage.GetRootLayer()
    layer=source_stage.Flatten(addSourceFileComment=False)
    flat_stage=Usd.Stage.Open(layer);comparison=compare_stages(source_stage,flat_stage)
    if not comparison['physics_geometry_equivalent']:raise ValueError('Flattening changed composed properties: '+repr(comparison['unallowed_differences'][:5]))
    for prim in source_stage.Traverse(Usd.TraverseInstanceProxies()):
        for attr in prim.GetAttributes():
            if attr.GetConnections()!=flat_stage.GetPrimAtPath(prim.GetPath()).GetAttribute(attr.GetName()).GetConnections():raise ValueError('Flattening changed attribute connections')
    baseline=Sdf.Layer.CreateAnonymous();baseline.TransferContent(layer)
    paths=[];layer.Traverse('/',lambda p:paths.append(p));changes=[];images={};builtins=[]
    for path in paths:
        attr=layer.GetAttributeAtPath(path)
        if attr is None:continue
        if attr.typeName==Sdf.ValueTypeNames.AssetArray:raise ValueError('Asset arrays require a separately verified packager')
        if attr.typeName!=Sdf.ValueTypeNames.Asset or not isinstance(attr.default,Sdf.AssetPath) or not attr.default.path:continue
        if attr.owner.typeName!='Shader':raise ValueError('Only shader image/module assets may be localized: '+str(path))
        if layer.ListTimeSamplesForPath(path):raise ValueError('Time-varying asset paths are outside this static-scene adapter')
        value=attr.default;raw=value.path
        if raw=='OmniPBR.mdl':builtins.append({'attribute':str(path),'module':raw,'provider':'Installed Isaac Sim MDL SDK'});continue
        source=Path(Sdf.ComputeAssetPathRelativeToLayer(original,raw)).resolve()
        if source.suffix.lower() not in IMAGES or not source.is_file():raise ValueError('Missing or unsupported shader image: '+raw)
        digest=sha(source);name='assets/'+digest+source.suffix.lower();images[name]={'source':str(source),'sha256':digest,'size':source.stat().st_size}
        changes.append((path,value,Sdf.AssetPath(name)))
    for path,old,new in changes:layer.GetAttributeAtPath(path).default=new
    for path,old,new in changes:layer.GetAttributeAtPath(path).default=old
    if not same_layer_content(layer,baseline):raise ValueError('Change beyond shader asset defaults')
    for path,old,new in changes:layer.GetAttributeAtPath(path).default=new
    output.mkdir(mode=0o700,parents=True,exist_ok=False)
    for name,item in images.items():
        target=output/name;target.parent.mkdir(exist_ok=True);shutil.copyfile(item['source'],target)
        if sha(target)!=item['sha256'] or sha(item['source'])!=item['sha256']:raise ValueError('Texture changed during localization')
    target=output/'initial.usdc';layer.Export(str(target))
    if sha(scene)!=before_sha:raise ValueError('Original source scene changed')
    for name in SIDECARS:
        source=scene.parent/name
        if not source.is_file():continue
        if name=='object_success.json':shutil.copyfile(source,output/name)
        else:
            binding=json.loads(source.read_text())
            if binding.get('scene_sha256')!=before_sha:raise ValueError('Source scene binding differs')
            binding['scene_sha256']=sha(target);(output/name).write_text(json.dumps(binding,indent=2)+'\n')
    _,assets,unresolved=UsdUtils.ComputeAllDependencies(str(target))
    if set(unresolved)-{'OmniPBR.mdl'}:raise ValueError('Portable scene still has missing file dependencies')
    resolved={Path(p).resolve() for p in assets}
    if resolved!={ (output/name).resolve() for name in images }:raise ValueError('Portable scene depends on unbundled file assets')
    adapter={'schema':'b07_shader_asset_localization.v1','source_scene_sha256':before_sha,'source_scene':str(scene),
        'only_shader_asset_defaults_edited':True,'all_other_authored_fields_verified_identical':True,
        'source_composition_loaded_and_checked':True,'flattened_composed_properties_verified_identical':True,
        'composed_properties_compared':comparison['properties_compared'],'composed_prims_compared':comparison['composed_prim_count_positive'],
        'texture_image_bytes_preserved':True,'images':[{'path':name,**item} for name,item in sorted(images.items())],
        'sdk_modules':builtins,'unresolved_file_dependencies':[],'renderer_supplied_modules':list(unresolved),
        'original_scene_unchanged':True,'source_motion_modified':False,'new_model_calls':0,'new_physics_steps':0,
        'adapter_sha256':sha(__file__),'layer_comparator_sha256':sha(Path(__file__).with_name('translate_v2d_policy_object.py')),
        'composed_comparator_sha256':sha(Path(__file__).with_name('audit_v2d_runtime_scene_pair.py'))}
    build.update(status='ASSET_LOCALIZED_SCENE_NOT_NEW_PHYSICAL_ACCEPTANCE',output_scene_sha256=sha(target),asset_localization=adapter)
    (output/'build.json').write_text(json.dumps(build,indent=2)+'\n')
    return {'status':build['status'],'output_scene_sha256':sha(target),'asset_localization':adapter,'source_motion_modified':False,'physical_acceptance_inferred':False}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scene',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(json.dumps(localize(a.scene,a.output)))
