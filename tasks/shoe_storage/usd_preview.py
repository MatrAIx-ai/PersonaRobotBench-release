"""Render a CAD preview from the actual USD geometry (not an Isaac Sim RTX render)."""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/persona_tasks_mpl")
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

