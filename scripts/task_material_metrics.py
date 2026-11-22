"""Object-state quantities for the declared coarse PBD model, never joint proxies.

These helpers do not return task PASS. Calibrate the material approximation
and provide complete measured completion windows before using a task scorer.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def local_points(points,position,quaternion_wxyz):
    p=np.asarray(points,float);q=np.asarray(quaternion_wxyz,float)
    if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all() or not np.isfinite(q).all():
        raise ValueError('Missing or nonfinite measured particle/body poses')
    return Rotation.from_quat([*q[1:],q[0]]).inv().apply(p-position)


def water_quantities(points,container_poses,volume_per_particle_ml):
    """Count measured particles inside actual moving vessel interiors."""
    masks={}
    for name,radius,height in [('pitcher',.072,.21),('receiving_cup',.044,.12)]:
        position,quat=container_poses[name]
        p=local_points(points,np.asarray(position),quat)
        masks[name]=(np.linalg.norm(p[:,:2],axis=1)<radius)&(p[:,2]>=0)&(p[:,2]<height)
    if np.any(masks['pitcher']&masks['receiving_cup']):raise ValueError('Ambiguous overlapping vessel containment')
    volumes={name:float(mask.sum()*volume_per_particle_ml) for name,mask in masks.items()}
    volumes['spill_volume_ml']=float((~(masks['pitcher']|masks['receiving_cup'])).sum()*volume_per_particle_ml)
    volumes['total_volume_ml']=len(points)*volume_per_particle_ml
    volumes['scope']='Declared PBD particle-volume model, not calibrated continuum fluid ground truth'
    return volumes


def bread_coverage(points,bread_pose,volume_per_particle_ml,cell_m=.005,kernel_radius_m=.003):
    """Surface coverage and deposited-thickness variation on a 13 cm slice."""
    position,quat=bread_pose;p=local_points(points,np.asarray(position),quat)
    p=p[(p[:,2]>=.012)&(p[:,2]<=.022)&(np.abs(p[:,0])<=.065)&(np.abs(p[:,1])<=.065)]
    axis=np.arange(-.065+cell_m/2,.065,cell_m)
    cells=np.asarray([(x,y) for x in axis for y in axis]);thickness=np.zeros(len(cells))
    for particle in p:
        mask=np.linalg.norm(cells-particle[:2],axis=1)<=kernel_radius_m+cell_m/2
        if mask.any():thickness[mask]+=volume_per_particle_ml*1e-6/(mask.sum()*cell_m**2)
    occupied=thickness>0
    return dict(coverage_fraction=float(occupied.mean()),
                thickness_cv=float(thickness[occupied].std()/thickness[occupied].mean()) if occupied.any() else None,
                grid_resolution_m=cell_m,modeled_deposited_particles=len(p),
                scope='Declared PBD kernel projection; missing settled-contact evidence cannot establish task success')


def peeled_fraction(spec,broken_joint_paths):
    """Count equal-area modeled strips only after measured joint-break events."""
    if broken_joint_paths is None:raise ValueError('Measured joint-break stream required')
    strips=[b for b in spec['material_bonds'] if b['objects'][0]=='food_core']
    if not strips:raise ValueError('No peel strip bonds')
    return sum(b['path'] in broken_joint_paths for b in strips)/len(strips)


def slice_components(spec,broken_joint_paths):
    if broken_joint_paths is None:raise ValueError('Measured joint-break stream required')
    names=[n for n in spec['objects'] if n.startswith('food_segment_')]
    graph={n:set() for n in names}
    for bond in spec['material_bonds']:
        if bond['path'] in broken_joint_paths:continue
        a,b=bond['objects'];graph[a].add(b);graph[b].add(a)
    remaining=set(names);components=[]
    while remaining:
        stack=[remaining.pop()];component=[]
        while stack:
            node=stack.pop();component.append(node)
            for neighbor in graph[node]&remaining:remaining.remove(neighbor);stack.append(neighbor)
        components.append(component)
    return dict(pieces=len(components),components=components,
                uncut_fraction=sum(len(c) for c in components if len(c)>1)/len(names),
                note='Separation, thickness, retention and final rest remain required measurements')
