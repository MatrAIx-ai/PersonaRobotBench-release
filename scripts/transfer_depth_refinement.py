"""Refine model pixels using visible planar/color regions, without task poses."""
import numpy as np
from scipy.ndimage import label, binary_closing, binary_fill_holes
from scripts.transfer_visual_controller import ground_transfer as initial_grounding

def ground_transfer(action,depth,calibration,rgb):
    result=initial_grounding(action,depth,calibration)
    rgb=np.asarray(rgb,dtype=float);depth=np.asarray(depth,dtype=float)
    h,w=depth.shape;y,x=np.mgrid[:h,:w];k=calibration['intrinsics'];m=np.asarray(calibration['camera_world_opencv'])
    optical=np.stack(((x-k['cx'])*depth/k['fx'],(y-k['cy'])*depth/k['fy'],depth),axis=-1)
    world=optical@m[:3,:3].T+m[:3,3]
    finite=np.isfinite(world).all(axis=-1)&(depth>0)
    refinements={}
    for key in ('source_pixel','target_pixel'):
        p=action[key];px,py=p['x'],p['y'];surface=result['surfaces'][key];z=surface['point_world_m'][2]
        planar=finite&(np.abs(world[:,:,2]-z)<.002)
        if key=='source_pixel':
            chroma=rgb/np.maximum(np.linalg.norm(rgb,axis=-1,keepdims=True),1.)
            mask=planar&(np.linalg.norm(chroma-chroma[py,px],axis=-1)<.10)
            components,count=label(mask)
            chosen=int(components[py,px])
            if chosen==0:raise ValueError('Source selection has no planar color component')
            region=components==chosen
        else:
            # Visible green outline, filled to find the area enclosing the model click.
            green=(rgb[:,:,1]>1.18*rgb[:,:,0])&(rgb[:,:,1]>1.06*rgb[:,:,2])&(rgb[:,:,1]>45)
            mask=binary_closing(green&planar,iterations=2)
            components,count=label(mask);region=None
            for i in range(1,count+1):
                candidate=binary_fill_holes(components==i)
                if candidate[py,px]:
                    region=candidate&planar;break
            if region is None:raise ValueError('Target click is not inside a closed visible green outline')
        points=world[region]
        if len(points)<30:raise ValueError('Too few observed region pixels')
        low=points.min(axis=0);high=points.max(axis=0);span=high-low
        if key=='source_pixel' and not np.all((span[:2]>.085)&(span[:2]<.115)):raise ValueError('Visible top face inconsistent with 10 cm cube')
        if key=='target_pixel' and not np.all((span[:2]>.08)&(span[:2]<.4)):raise ValueError('Visible target region has implausible extent')
        center=(low+high)/2;center[2]=np.median(points[:,2])+(-.05 if key=='source_pixel' else .05)
        result['source_center_m' if key=='source_pixel' else 'destination_center_m']=center.tolist()
        refinements[key]={'pixel_count':len(points),'observed_extent_m':span.tolist(),'observed_bounds_min_m':low.tolist(),'observed_bounds_max_m':high.tolist(),'center_world_m':center.tolist()}
    result['region_refinement']=refinements
    result['geometry_source']='Model-selected RGB-D planar regions; metric bounding centers; no task geometry or reference pose access'
    return result
