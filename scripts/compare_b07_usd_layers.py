"""Compare typed USD authored layer fields without serializing mesh arrays."""

def same_authored_value(left,right):
    """Compare typed authored data, including numeric sign bits, without ASCII."""
    import numpy as np
    if type(left) is not type(right):return False
    if isinstance(left,dict):
        return left.keys()==right.keys() and all(same_authored_value(left[k],right[k]) for k in left)
    if isinstance(left,(list,tuple)):
        return len(left)==len(right) and all(same_authored_value(a,b) for a,b in zip(left,right))
    if hasattr(left,'GetReal') and hasattr(left,'GetImaginary'):
        return same_authored_value(left.GetReal(),right.GetReal()) and same_authored_value(left.GetImaginary(),right.GetImaginary())
    a,b=np.asarray(left),np.asarray(right)
    if a.dtype.kind in 'biufc' and b.dtype.kind in 'biufc':
        return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
    return bool(left==right)


def same_layer_content(before,after):
    """All specs, authored fields and child order must survive edit/revert."""
    from pxr import Sdf
    paths=[];other=[]
    before.Traverse(Sdf.Path.absoluteRootPath,paths.append)
    after.Traverse(Sdf.Path.absoluteRootPath,other.append)
    if set(paths)!=set(other):return False
    hidden_properties=set()
    for path in paths:
        a=before.pseudoRoot if path==Sdf.Path.absoluteRootPath else before.GetObjectAtPath(path)
        b=after.pseudoRoot if path==Sdf.Path.absoluteRootPath else after.GetObjectAtPath(path)
        if a is None or b is None:
            # Python does not expose relationship-target specs. Compare only
            # their small owning property; never serialize mesh-bearing prims.
            parent=path.GetParentPath()
            if a is not None or b is not None or not parent.IsPropertyPath():return False
            if parent not in hidden_properties:
                blocks=[]
                for source in (before,after):
                    small=Sdf.Layer.CreateAnonymous();Sdf.CreatePrimInLayer(small,parent.GetPrimPath())
                    if not Sdf.CopySpec(source,parent,small,parent):return False
                    blocks.append(small.ExportToString())
                if blocks[0]!=blocks[1]:return False
                hidden_properties.add(parent)
            continue
        if type(a) is not type(b) or set(a.ListInfoKeys())!=set(b.ListInfoKeys()):return False
        if any(not same_authored_value(a.GetInfo(k),b.GetInfo(k)) for k in a.ListInfoKeys()):return False
        for name in ('nameChildren','properties'):
            if hasattr(a,name) and list(getattr(a,name).keys())!=list(getattr(b,name).keys()):return False
    return True
