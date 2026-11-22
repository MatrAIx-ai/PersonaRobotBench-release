"""Read composed USD collision state, including disabled and uncovered objects."""
import argparse, hashlib, json, socket
from pathlib import Path
from pxr import Usd, UsdGeom, UsdPhysics

def inventory(root):
    entries=[]
    index=json.loads((root/'motion_player/task_models/index.json').read_text())
    for g in index['groups']:
        entries.append((g['task_group'],g['numbers'],root/g['scene']/'initial.usda',root/g['scene']/'scene.json'))
    for r in json.loads((root/'motion_player/interaction/release_index.json').read_text())['rows']:
        entries.append(('authored_'+str(r['number']),[r['number']],root/r['scene']/'initial.usda',root/r['scene']/'scene.json'))
    path=root/'motion_player/interaction/154/initial.usda'
    if path.exists():entries.append(('experimental_154',[154],path,path.with_name('scene.json')))
    for name in ['motion_player/source_locked/clear_board/177','motion_player/source_locked/clear_board/197',
                 'motion_player/source_locked/supply_return/196',
                 'motion_player/task_models/groups/pour_water/source_locked/120',
                 'motion_player/task_models/groups/pour_water/source_locked/159']:
        path=root/name/'fixture.usda'
        if path.exists():entries.append(('source_'+path.parent.name,[int(path.parent.name)],path,path.with_suffix('.json')))
    return entries

def audit(path,spec_path):
    stage=Usd.Stage.Open(str(path));assert stage
    errors=[str(e) for e in stage.GetCompositionErrors()]
    disabled=[];uncovered=[];visual=[];colliders=[];bodies=[];filters=[];particles=[]
    spec=json.loads(spec_path.read_text())
    # Source fixtures carry their task contract in object_scene_spec.
    spec=spec.get('object_scene_spec',spec)
    for prim in stage.Traverse():
        p=str(prim.GetPath())
        if p.startswith(('/World/Robot','/World/Actors')):continue
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            value=UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
            (disabled if value is False else colliders).append(p)
        elif prim.IsA(UsdGeom.Gprim) and prim.GetTypeName() not in ['Points']:
            visual.append(p)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies.append(p)
            if UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get() is False:disabled.append(p+':rigidBodyEnabled')
        for rel in prim.GetRelationships():
            if 'filteredPairs' in rel.GetName() and rel.GetTargets():filters.append({'path':p,'targets':list(map(str,rel.GetTargets()))})
        if prim.GetAttribute('physxParticle:particleSystem').IsValid() or prim.GetRelationship('physxParticle:particleSystem').IsValid():
            targets=prim.GetRelationship('physxParticle:particleSystem').GetTargets()
            system=stage.GetPrimAtPath(targets[0]) if targets else None
            nonparticle=system.GetAttribute('nonParticleCollisionEnabled').Get() if system else None
            self_collision=prim.GetAttribute('physxParticle:selfCollision').Get()
            enabled=prim.GetAttribute('physxParticle:particleEnabled').Get()
            particles.append({'path':p,'particle_enabled_authored':enabled,
                              'non_particle_collision_enabled':nonparticle,'self_collision':self_collision})
            if nonparticle is not True or self_collision is not True or enabled is False:disabled.append(p+':particle_collision')
    for name,obj in spec.get('objects',{}).items():
        p=obj['path']
        if not stage.GetPrimAtPath(p):
            candidate=p.replace('/World/Objects/','/World/SourceSceneCandidate/Objects/')
            if stage.GetPrimAtPath(candidate):p=candidate
        prim=stage.GetPrimAtPath(p)
        if not prim or not any(str(c.GetPath()).startswith(p+'/') or str(c.GetPath())==p for c in map(stage.GetPrimAtPath,colliders)):
            uncovered.append({'name':name,'path':p})
    explained=[];unclassified=[]
    for p in visual:
        name=p.rsplit('/',1)[-1]
        reason=('Interior visual inside an existing rigid collider' if name in ['Flesh','Crumb'] else
                'Ball paint/seam decoration; smooth sphere is the physical surface' if name.startswith('Seam') else
                'Floor paint; physical ground supplies collision' if name=='FloorMarking' else None)
        (explained if reason else unclassified).append({'path':p,'reason':reason})
    return {'scene_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'composition_errors':errors,
            'enabled_collider_count':len(colliders),'enabled_colliders':colliders,
            'disabled_collision_or_body':disabled,'objects_without_enabled_collider':uncovered,
            'visual_geometry_without_collision':visual,'documented_visual_decoration':explained,
            'unclassified_noncolliding_geometry':unclassified,'rigid_body_count':len(bodies),
            'filtered_pairs':filters,'particle_sets':particles,
            'status':'FAIL' if errors or disabled or uncovered or unclassified else 'PASS'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    rows=[]
    for tag,numbers,path,spec in inventory(a.root):
        result=audit(path,spec);result.update(tag=tag,numbers=numbers,scene=path.relative_to(a.root).as_posix());rows.append(result)
        print(tag,result['status'],'colliders',result['enabled_collider_count'],'disabled',len(result['disabled_collision_or_body']),'uncovered',len(result['objects_without_enabled_collider']),'visual',len(result['visual_geometry_without_collision']),flush=True)
    report={'host':socket.gethostname(),'scope':'Composed USD collision enablement; not physical task success or policy qualification',
            'unique_clip_count':len({n for r in rows for n in r['numbers']}),'variants':rows,
            'status':'PASS' if rows and all(r['status']=='PASS' for r in rows) else 'FAIL'}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
