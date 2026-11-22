"""Render a CAD preview from the actual USD geometry (not an Isaac Sim RTX render)."""
import os
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/shared_desk_mpl")
from pathlib import Path
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch, Arc
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from pxr import Usd, UsdGeom, UsdShade, Gf
from task_logic import ROOT, CONFIG, initial_state, read_config, evaluate

OUT = ROOT / "previews"
PALETTE = {"mouse": "#1685a6", "notebook": "#e36b32", "mug": "#24a78a", "keyboard": "#273440"}

def geometry(prim):
    if prim.IsA(UsdGeom.Mesh):
        mesh = UsdGeom.Mesh(prim)
        points = np.array(mesh.GetPointsAttr().Get())
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = np.array(mesh.GetFaceVertexIndicesAttr().Get())
        triangles, start = [], 0
        for n in counts:
            face = indices[start:start+n]
            triangles.extend((face[0], face[i], face[i+1]) for i in range(1, n-1))
            start += n
        return points, np.asarray(triangles, dtype=int)
    if prim.IsA(UsdGeom.Cube):
        s = UsdGeom.Cube(prim).GetSizeAttr().Get()/2
        points = np.array([[-s,-s,-s], [s,-s,-s], [s,s,-s], [-s,s,-s],
                           [-s,-s,s], [s,-s,s], [s,s,s], [-s,s,s]])
        faces = np.array([[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,4,5],[0,5,1],
                          [1,5,6],[1,6,2],[2,6,7],[2,7,3],[3,7,4],[3,4,0]])
        return points, faces
    if prim.IsA(UsdGeom.Cylinder):
        obj = UsdGeom.Cylinder(prim)
        n, r, h = 24, obj.GetRadiusAttr().Get(), obj.GetHeightAttr().Get()/2
        points = np.array([[r*math.cos(a),r*math.sin(a),z] for z in (-h,h) for a in np.linspace(0,2*math.pi,n,endpoint=False)] + [[0,0,-h],[0,0,h]])
        faces = []
        for i in range(n):
            j=(i+1)%n
            faces.extend([[i,j,n+i],[j,n+j,n+i],[2*n,j,i],[2*n+1,n+i,n+j]])
        return points, np.array(faces)
    if prim.IsA(UsdGeom.Sphere):
        r = UsdGeom.Sphere(prim).GetRadiusAttr().Get()
        points = np.array([[r*math.sin(t)*math.cos(p),r*math.sin(t)*math.sin(p),r*math.cos(t)]
                           for t in np.linspace(0,math.pi,14) for p in np.linspace(0,2*math.pi,24,endpoint=False)])
        faces = []
        for i in range(13):
            for j in range(24):
                k=(j+1)%24
                faces.extend([[i*24+j,(i+1)*24+j,i*24+k],[i*24+k,(i+1)*24+j,(i+1)*24+k]])
        return points, np.array(faces)
    return None

def simplify(points, faces, grid=0.006):
    """Vertex clustering for a manageable preview; the delivered USD stays full resolution."""
    if len(faces) < 3000:
        return points, faces
    _, inverse = np.unique(np.floor(points/grid).astype(int), axis=0, return_inverse=True)
    counts = np.bincount(inverse)
    reduced = np.column_stack([np.bincount(inverse, weights=points[:,i])/counts for i in range(3)])
    f = inverse[faces]
    keep = (f[:,0]!=f[:,1]) & (f[:,1]!=f[:,2]) & (f[:,2]!=f[:,0])
    return reduced, f[keep]

def mesh_color(prim):
    values = UsdGeom.Gprim(prim).GetDisplayColorAttr().Get()
    if values:
        return np.asarray(values[0])
    mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if mat:
        for p in Usd.PrimRange(mat.GetPrim()):
            if p.IsA(UsdShade.Shader):
                for name in ("diffuseColor", "diffuse_color_constant", "base_color"):
                    attr = UsdShade.Shader(p).GetInput(name)
                    v = attr.Get() if attr else None
                    if v is not None and hasattr(v, "__len__") and len(v)>=3:
                        return np.asarray(v[:3])
    return np.array([0.40, 0.43, 0.47])

def rasterize(triangles, colors, width=1900, height=1150):
    """Orthographic CPU rasterizer with a real depth buffer, including instance geometry."""
    forward = np.array([-1.2,1.7,-1.0]); forward /= np.linalg.norm(forward)
    right = np.cross(forward,[0,0,1]); right /= np.linalg.norm(right)
    up = np.cross(right,forward)
    vertices = triangles.reshape(-1,3)
    projected = np.column_stack([vertices @ right, vertices @ up, vertices @ forward])
    low,high = projected[:,:2].min(axis=0),projected[:,:2].max(axis=0)
    factor = min(width*.90/(high[0]-low[0]), height*.90/(high[1]-low[1]))
    center = (low+high)/2
    projected[:,0] = (projected[:,0]-center[0])*factor+width/2
    projected[:,1] = height/2-(projected[:,1]-center[1])*factor
    projected = projected.reshape(-1,3,3)
    rgb = np.empty((height,width,3),dtype=np.uint8); rgb[:] = [245,245,240]
    depth = np.full((height,width),np.inf,dtype=np.float32)
    for tri,color in zip(projected,colors):
        xmin = max(0,int(np.floor(tri[:,0].min()))); xmax = min(width-1,int(np.ceil(tri[:,0].max())))
        ymin = max(0,int(np.floor(tri[:,1].min()))); ymax = min(height-1,int(np.ceil(tri[:,1].max())))
        if xmin>xmax or ymin>ymax:
            continue
        a,b,c = tri
        denom = (b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(denom)<1e-9:
            continue
        yy,xx = np.ogrid[ymin:ymax+1,xmin:xmax+1]
        w0=((b[1]-c[1])*(xx+.5-c[0])+(c[0]-b[0])*(yy+.5-c[1]))/denom
        w1=((c[1]-a[1])*(xx+.5-c[0])+(a[0]-c[0])*(yy+.5-c[1]))/denom
        w2=1-w0-w1
        z=w0*a[2]+w1*b[2]+w2*c[2]
        crop=depth[ymin:ymax+1,xmin:xmax+1]
        mask=(w0>=-1e-6)&(w1>=-1e-6)&(w2>=-1e-6)&(z<crop)
        crop[mask]=z[mask]
        rgb[ymin:ymax+1,xmin:xmax+1][mask]=np.clip(color*255,0,255).astype(np.uint8)
    return rgb

def scene_preview():
    stage = Usd.Stage.Open(str(ROOT/"scenes/shared_desk_g1.usda"))
    cache = UsdGeom.XformCache()
    fig = plt.figure(figsize=(15,10), facecolor="#f5f5f0")
    ax = fig.add_axes([0.02,0.08,.96,0.78])
    ax.set_facecolor("#f5f5f0")
    faces_all, colors_all = [], []
    light = np.array([0.3,-0.5,0.8]); light/=np.linalg.norm(light)
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if "/Looks/" in path or path=="/World/Floor" or "/colliders/" in path.lower() or "/collision" in path.lower():
            continue
        if prim.IsA(UsdGeom.Imageable):
            imageable = UsdGeom.Imageable(prim)
            if imageable.ComputeVisibility()=="invisible" or imageable.ComputePurpose() in ("guide", "proxy"):
                continue
        geom = geometry(prim)
        if geom is None:
            continue
        pts, faces = geom
        matrix = np.array(cache.GetLocalToWorldTransform(prim))
        pts = (np.column_stack([pts,np.ones(len(pts))]) @ matrix)[:,:3]
        pts, faces = simplify(pts, faces)
        triangles = pts[faces]
        normals = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        normals /= np.maximum(np.linalg.norm(normals,axis=1)[:,None],1e-10)
        shade = 0.6+0.4*np.abs(normals @ light)
        colors = np.clip(mesh_color(prim),0,1)[None,:] * shade[:,None]
        faces_all.append(triangles)
        colors_all.append(colors)
    ax.imshow(rasterize(np.concatenate(faces_all),np.concatenate(colors_all)))
    ax.set_axis_off()
    fig.text(0.055,0.95,"Shared desk · Unitree G1 / three-finger hands", fontsize=21,weight="bold",color="#24323c")
    fig.text(0.055,0.91,'Same initial scene. Same instruction: “Set up my desk for work.”',fontsize=13,color="#52606b")
    fig.text(0.055,0.035,"CAD preview from delivered USD geometry · fixed pelvis · Isaac Sim 6.0 target",fontsize=11,color="#52606b")
    fig.savefig(OUT/"scene_g1.png",dpi=160)
    plt.close(fig)

def topdown(ax, state, title, subtitle):
    ax.set_xlim(-0.66,0.66); ax.set_ylim(-0.52,0.48); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(FancyBboxPatch((-0.6,-0.4),1.2,0.8,boxstyle="round,pad=0,rounding_size=0.02",fc="#ebd3b4",ec="#d1b28b",lw=2))
    ax.add_patch(Rectangle((-0.22,0.277),0.44,0.026,fc="#253440",zorder=3))
    ax.add_patch(FancyBboxPatch((-0.10,0.20),0.20,0.18,boxstyle="round,pad=0,rounding_size=0.015",fc="#6e7880",ec="none"))
    ax.text(0,0.33,"MONITOR",ha="center",fontsize=8,color="white",zorder=4)
    for name in ("keyboard","mouse","notebook","mug"):
        x,y,_ = state[name]["position"]
        sx,sy,_ = CONFIG["objects"][name]["size"]
        if name=="mug":
            ax.add_patch(Circle((x,y),0.045,fc=PALETTE[name],ec="white",lw=1.2,zorder=4))
            ax.add_patch(Circle((x,y),0.033,fc="#58341e",zorder=5))
            ax.add_patch(Arc((x+0.054,y),0.06,0.045,theta1=-90,theta2=90,color=PALETTE[name],lw=4,zorder=4))
            ax.text(x,y-0.078,"Mug",ha="center",fontsize=9,color="#283c45")
        else:
            ax.add_patch(FancyBboxPatch((x-sx/2,y-sy/2),sx,sy,boxstyle="round,pad=0,rounding_size=0.01",fc=PALETTE[name],ec="white",lw=1.2,zorder=3))
            if name=="keyboard":
                for row in range(4):
                    for col in range(14):
                        ax.add_patch(Rectangle((x-.207+col*.03,y-.06+row*.03),.022,.022,fc="#71808b",ec="none",zorder=4))
            ax.text(x,y-sy/2-0.033,name.capitalize(),ha="center",fontsize=9,color="#283c45")
    ax.text(0,-0.48,"SEATED USER VIEW  ·  LEFT ←   → RIGHT",ha="center",fontsize=8,color="#5e6c74")
    ax.set_title(title+"\n"+subtitle,fontsize=13,pad=15,color="#24323c")

def comparison():
    fig, axes = plt.subplots(1,3,figsize=(17,6.4),facecolor="#f5f5f0")
    state = initial_state()
    topdown(axes[0],state,"Shared starting scene","Identical for A and B")
    goals = read_config("reference_goals.json")
    for ax, persona in zip(axes[1:],("A","B")):
        state = initial_state()
        for name,pos in goals[persona].items():
            state[name]["position"] = pos
        assert evaluate(state,persona)["success"]
        subtitle = "Mouse left · notebook right · mug away" if persona=="A" else "Mouse right · notebook left · mug upper-right"
        topdown(ax,state,f"User {persona} · correct example",subtitle)
    fig.suptitle('“Set up my desk for work.”',fontsize=23,weight="bold",color="#24323c",y=.97)
    fig.text(.5,.045,"One initial state + one instruction + different personas → different valid arrangements",ha="center",fontsize=12,color="#52606b")
    fig.subplots_adjust(top=.78,bottom=.14,wspace=.10)
    fig.savefig(OUT/"persona_comparison.png",dpi=160)
    fig.savefig(OUT/"persona_comparison.svg")
    plt.close(fig)

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    comparison()
    scene_preview()
    print(f"Wrote USD-derived scene and persona comparison previews in {OUT}")
