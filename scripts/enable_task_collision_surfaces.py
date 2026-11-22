"""Enable real net/string contact surfaces without changing any robot motion."""
import argparse,hashlib,json
from pathlib import Path
from pxr import Usd,UsdPhysics

def save(path,data):
    newline='\r\n' if b'\r\n' in path.read_bytes() else '\n'
    path.write_bytes((json.dumps(data,indent=2)+'\n').replace('\n',newline).encode())

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);a=p.parse_args()
    base=a.root/'motion_player/task_models';index=json.loads((base/'index.json').read_text());changes=[]
    for group,prefix,count in [('shoot_at_basket','Net',12),('tennis_bat_swing','String',9)]:
        folder=base/'groups'/group;path=folder/'initial.usda';before=hashlib.sha256(path.read_bytes()).hexdigest()
        stage=Usd.Stage.Open(str(path));targets=[v for v in stage.Traverse() if v.GetName().startswith(prefix)]
        assert len(targets)==count
        for prim in targets:UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        stage.GetRootLayer().Save();after=hashlib.sha256(path.read_bytes()).hexdigest()
        specpath=folder/'scene.json';spec=json.loads(specpath.read_text());spec['initial_usd_sha256']=after
        spec['material_model']['collision_surface_revision']='net_and_strings_enabled_v1'
        if group=='shoot_at_basket':spec['material_model']['net']='rigid_collision_rods_not_cloth'
        save(specpath,spec)
        for row in index['samples']:
            if row['task_group']!=group:continue
            row['initial_usd_sha256']=after
            clip=base/'clips'/f"{row['number']:03d}"/'scene.json';data=json.loads(clip.read_text());data['initial_usd_sha256']=after;save(clip,data)
        changes.append({'group':group,'before_sha256':before,'after_sha256':after,'enabled_paths':[str(v.GetPath()) for v in targets]})
    save(base/'index.json',index)
    out=a.root/'reports/modeled_motion';out.mkdir(parents=True,exist_ok=True)
    (out/'collision_changes.json').write_text(json.dumps({'scope':'Only object contact surfaces; source motion untouched','changes':changes},indent=2)+'\n')
    print(json.dumps(changes))
if __name__=='__main__':main()
