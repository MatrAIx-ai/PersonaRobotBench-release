"""Read signed PhysX contact patches without fabricating missing observations."""
import numpy as np

def aggregate_normal_force_matrix(matrix,expected_filters):
    matrix=np.asarray(matrix)
    assert matrix.ndim==3 and matrix.shape[1:]==(expected_filters,3) and np.isfinite(matrix).all()
    return np.linalg.norm(matrix,axis=-1).sum(axis=0)

def patch_slip(signed_forces,points,normals,counts,starts,filter_index,
               object_position,object_rotation,previous_object_position,previous_object_rotation,
               hand_position,hand_rotation,previous_hand_position,previous_hand_rotation,dt):
    assert dt>0
    force=np.asarray(signed_forces).reshape(-1);points=np.asarray(points);normals=np.asarray(normals)
    counts=np.asarray(counts);starts=np.asarray(starts)
    assert counts.ndim==2 and starts.shape==counts.shape and np.all(counts>=0)
    assert 0<=filter_index<counts.shape[1]
    indices=[]
    for row in range(len(counts)):
        count=int(counts[row,filter_index])
        if not count:continue
        start=int(starts[row,filter_index]);assert 0<=start and start+count<=len(force)
        candidate=np.arange(start,start+count)
        indices.extend(candidate[np.abs(force[candidate])>1e-8].tolist())
    if not indices:return 0.,False,0
    indices=np.unique(indices);p=points[indices];n=normals[indices]
    lengths=np.linalg.norm(n,axis=-1)
    valid=np.isfinite(p).all(axis=-1)&np.isfinite(n).all(axis=-1)&(lengths>1e-6)
    if not valid.any():return 0.,False,0
    p=p[valid];n=n[valid]/lengths[valid,None]
    obj_local=(p-object_position)@object_rotation
    old_obj=obj_local@previous_object_rotation.T+previous_object_position
    hand_local=(p-hand_position)@hand_rotation
    old_hand=hand_local@previous_hand_rotation.T+previous_hand_position
    relative=(old_hand-old_obj)/dt
    tangent=relative-np.sum(relative*n,axis=-1)[:,None]*n
    return float(np.linalg.norm(tangent,axis=-1).max()),True,len(p)
