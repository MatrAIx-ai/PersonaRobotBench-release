"""CAD previews from delivered USD geometry, not Isaac Sim RTX screenshots."""
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'tmp' / 'matplotlib'))
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from coffee_station.usd_preview import geometry, simplify, mesh_color, rasterize
import numpy as np
import matplotlib.pyplot as plt
from pxr import Usd, UsdGeom
from task_logic import ROOT, CONFIG

def render_stage(path):
    stage = Usd.Stage.Open(str(path))
    cache = UsdGeom.XformCache()
    triangles_all,colors_all = [],[]
    light = np.array([.3,-.5,.8]); light /= np.linalg.norm(light)
    for prim in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
        name = str(prim.GetPath())
        if '/Looks/' in name or name=='/World/Floor' or '/colliders/' in name.lower() or '/collision' in name.lower():
            continue
        if prim.IsA(UsdGeom.Imageable):
            img = UsdGeom.Imageable(prim)
            if img.ComputeVisibility()=='invisible' or img.ComputePurpose() in ('guide','proxy'):
                continue
        geom = geometry(prim)
        if geom is None:
            continue
        points,faces = geom
        points = (np.column_stack([points,np.ones(len(points))]) @ np.array(cache.GetLocalToWorldTransform(prim)))[:,:3]
        points,faces = simplify(points,faces)
        triangles = points[faces]
        normals = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        normals /= np.maximum(np.linalg.norm(normals,axis=1)[:,None],1e-10)
        shade = .6+.4*np.abs(normals @ light)
        triangles_all.append(triangles)
        colors_all.append(np.clip(mesh_color(prim),0,1)[None,:]*shade[:,None])
    return rasterize(np.concatenate(triangles_all),np.concatenate(colors_all),width=1000,height=900)

def main():
    out = ROOT/'previews'; out.mkdir(exist_ok=True)
    fig,axes = plt.subplots(1,3,figsize=(18,6.5),facecolor='#f5f5f0')
    for ax,filename,label in zip(axes,(CONFIG['scene_name']+'_g1.usda','goal_A.usda','goal_B.usda'),
                                 ('Shared initial scene','A · sparkling water delivered','B · orange juice delivered')):
        image = render_stage(ROOT/'scenes'/filename)
        ax.imshow(image); ax.axis('off'); ax.set_title(label,fontsize=14,pad=12)
        if filename.endswith('_g1.usda'):
            plt.imsave(out/'scene_g1.png',image)
    fig.suptitle(CONFIG['title']+'\n“'+CONFIG['instruction']+'”',fontsize=19,weight='bold')
    note = 'CAD renders of delivered USD geometry · Example goals are direct placements, not policy executions'
    note += '\nTeal: sparkling water · Orange: juice · Blue: still water · Brown: cola. Label textures appear in Isaac Sim.'
    fig.text(.5,.035,note,ha='center',fontsize=10,color='#52606b')
    fig.subplots_adjust(top=.78,bottom=.13,left=.02,right=.98,wspace=.04)
    fig.savefig(out/'persona_comparison.png',dpi=140); plt.close(fig)
    print('Rendered previews for',CONFIG['title'])

if __name__ == '__main__':
    main()
