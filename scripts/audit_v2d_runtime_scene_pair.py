"""Compare composed runtime scenes without treating prototype IDs as physics.

Abstract prototype allocation names may vary between USD exports. Composed live
prims, including instance proxies, must otherwise match. Only the integer Kit
viewport picking ID/widget handle may differ; physics, camera calibration and
render-product bindings are not waived. The runner explicitly binds its sensor
render product to PolicyCamera rather than a widget's active viewport.
"""
import argparse,hashlib,json
from pathlib import Path
try:
    from .translate_v2d_policy_object import same_authored_value
except ImportError:
    from translate_v2d_policy_object import same_authored_value


def compare_stages(a,b):
    from pxr import Usd
    pa={str(p.GetPath()):p for p in a.Traverse(Usd.TraverseInstanceProxies())}
    pb={str(p.GetPath()):p for p in b.Traverse(Usd.TraverseInstanceProxies())}
    differences=[];allowed=[];properties=0
    if pa.keys()!=pb.keys():differences.append({'kind':'composed_path_set','only_positive':sorted(pa.keys()-pb.keys()),'only_negative':sorted(pb.keys()-pa.keys())})
    for name in ['metersPerUnit','upAxis','timeCodesPerSecond','startTimeCode','endTimeCode','defaultPrim']:
        if not same_authored_value(a.GetMetadata(name),b.GetMetadata(name)):differences.append({'kind':'stage_metadata','key':name})
    for path in sorted(pa.keys()&pb.keys()):
        x,y=pa[path],pb[path]
        if x.GetTypeName()!=y.GetTypeName() or x.GetAppliedSchemas()!=y.GetAppliedSchemas():differences.append({'path':path,'kind':'type_or_schemas'})
        if set(x.GetPropertyNames())!=set(y.GetPropertyNames()):differences.append({'path':path,'kind':'property_set'});continue
        for attr in x.GetAttributes():
            name=attr.GetName();other=y.GetAttribute(name);properties+=1
            if attr.GetTypeName()!=other.GetTypeName() or attr.GetTimeSamples()!=other.GetTimeSamples():differences.append({'path':path,'attribute':name,'kind':'type_or_samples'});continue
            if not same_authored_value(attr.Get(),other.Get()):
                row={'path':path,'attribute':name,'kind':'attribute'}
                if (path=='/Render/OmniverseKit/HydraTextures/omni_kit_widget_viewport_ViewportTexture_0'
                    and name in ('viewPickingId','viewportHandle') and type(attr.Get()) is int and type(other.Get()) is int and not attr.GetTimeSamples()):
                    allowed.append({**row,'positive':attr.Get(),'negative':other.Get(),'reason':'Nonphysical Kit widget handle/picking identifier. Sensor is explicitly bound to PolicyCamera; all camera,render-product,physics and geometry properties remain compared.'})
                else:differences.append(row)
            for time in attr.GetTimeSamples():
                if not same_authored_value(attr.Get(time),other.Get(time)):differences.append({'path':path,'attribute':name,'time':time,'kind':'time_sample'})
        for rel in x.GetRelationships():
            properties+=1
            if rel.GetTargets()!=y.GetRelationship(rel.GetName()).GetTargets():differences.append({'path':path,'relationship':rel.GetName(),'kind':'targets'})
    return {'scope':__doc__,'composed_prim_count_positive':len(pa),'composed_prim_count_negative':len(pb),'properties_compared':properties,
        'physics_geometry_equivalent':not differences,'allowed_nonphysical_differences':allowed,'unallowed_differences':differences}


def audit(positive,negative):
    from pxr import Usd
    positive=Path(positive);negative=Path(negative);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    ea=json.loads((positive/'episode.json').read_text());eb=json.loads((negative/'episode.json').read_text())
    a=positive/'asset_scene.usdc';b=negative/'asset_scene.usdc'
    if sha(a)!=ea['asset_scene_sha256'] or sha(b)!=eb['asset_scene_sha256']:raise ValueError('Runtime scene fingerprint changed')
    if ea['source_scene_sha256']!=eb['source_scene_sha256']:raise ValueError('Different source fixtures cannot form this pair')
    result=compare_stages(Usd.Stage.Open(str(a.resolve())),Usd.Stage.Open(str(b.resolve())))
    return {**result,'id':ea['id'],'source_scene_sha256':ea['source_scene_sha256'],'positive_episode_sha256':sha(positive/'episode.json'),
        'negative_episode_sha256':sha(negative/'episode.json'),'positive_asset_scene_sha256':sha(a),'negative_asset_scene_sha256':sha(b),
        'raw_asset_scene_bytes_identical':sha(a)==sha(b),'new_model_calls':0,'new_physics_steps':0,'original_motion_modified':False,'task_acceptance_inferred':False}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('positive','negative','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=audit(a.positive,a.negative)
    with a.output.open('x',encoding='utf-8') as f:json.dump(r,f,indent=2)
    print(json.dumps({k:r[k] for k in ['physics_geometry_equivalent','properties_compared','allowed_nonphysical_differences','unallowed_differences']}))
