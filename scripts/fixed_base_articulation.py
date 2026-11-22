"""Preserve PhysX configuration when a fixed joint becomes the robot root."""


def copy_articulation_configuration(source_prim, target_prim):
    """Copy authored articulation properties, including explicit False values.

    Removing ArticulationRootAPI does not remove properties from the old prim.
    PhysX reads these properties at the new root; leaving them on the pelvis
    silently changes the asset's collision configuration.
    """
    copied = []
    for attr in source_prim.GetAttributes():
        if not attr.GetName().startswith('physxArticulation:'):
            continue
        if not attr.HasAuthoredValueOpinion():
            continue
        value = attr.Get()
        if value is None:
            continue
        target_prim.AddAppliedSchema('PhysxArticulationAPI')
        target_prim.CreateAttribute(attr.GetName(), attr.GetTypeName()).Set(value)
        copied.append(attr.GetName())
    return copied
