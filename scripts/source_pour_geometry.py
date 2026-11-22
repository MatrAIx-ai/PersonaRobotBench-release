"""Conservative convex hull / oriented box clearance, without surface sampling."""
import numpy as np

def box_hull_gap(vertices,axes,hull_lower,hull_upper,centers,rotations,half_extents):
    """Positive gap certifies separation; negative means possible intersection.

    Tests face normals from BOTH bodies. Omitting edge cross axes may cause
    conservative false positives, never a missed convex-body intersection.
    Normals point from the hull toward the box. All inputs remain untouched.
    """
    projections=centers@axes.T
    radii=np.einsum('bki,bi->bk',abs(np.einsum('ki,bij->bkj',axes,rotations)),half_extents)
    upper=projections-radii-hull_upper;lower=hull_lower-projections-radii
    face=np.maximum(upper,lower);index=np.argmax(face,axis=1);row=np.arange(len(centers))
    gap=face[row,index];normal=axes[index]*np.where(upper[row,index]>=lower[row,index],1.,-1.)[:,None]
    vertex=np.einsum('vi,bik->bvk',vertices,rotations);center=np.einsum('bi,bij->bj',centers,rotations)
    upper=center-half_extents-vertex.max(1);lower=vertex.min(1)-center-half_extents
    face=np.maximum(upper,lower);index=np.argmax(face,axis=1);box_gap=face[row,index]
    box_normal=rotations[row,:,index]*np.where(upper[row,index]>=lower[row,index],1.,-1.)[:,None]
    return np.maximum(gap,box_gap),np.where((box_gap>gap)[:,None],box_normal,normal)
