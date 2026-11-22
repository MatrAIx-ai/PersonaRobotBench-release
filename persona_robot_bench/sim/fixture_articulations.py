"""Apply the benchmark's fixture assist through native articulation DOFs.

This is direct joint positioning, as the existing fixture assist specifies; it
does not turn a passive fixture into an unassisted robot-driven mechanism.
"""
import math

import numpy as np


def _copy_array(value):
    return np.array(value.numpy() if hasattr(value, "numpy") else value, copy=True)


def set_articulated_fixture(adapter, config, value, world_anchored=False):
    """Set one fixture DOF in SI units, preserving sibling state and drive targets.

    Return False for a non-articulated fixture or the articulation's root link
    whose world joint is not a tensor DOF. PhysX permits rigid-pose writes to
    that root. `world_anchored`: the fixture's joint has no parent body.
    Missing non-root DOFs and tensor/API failures still propagate.
    """
    articulation = getattr(adapter, "fixture_articulations", {}).get(config["prim_path"])
    if articulation is None:
        return False
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Fixture position must be finite")
    name = config["joint_path"].rsplit("/", 1)[-1]
    names = list(articulation.dof_names)
    if names.count(name) != 1:
        # PhysX omits a world-anchored root joint from articulation DOFs. For
        # example the monitor exposes only tilt, while its yaw moves the root;
        # a hinged box lid can be a one-link articulation with zero DOFs. A
        # drawer unit whose drawers each slide on a world joint is one such
        # articulation per drawer, and the view at the unit covers only the
        # first; the others are world-anchored roots outside it. Only an
        # exactly identified root may use the rigid-link assist.
        paths = getattr(articulation, "link_paths", [])
        roots = [p[0] for p in paths if p]
        link = config.get("link_path")
        if name not in names and not config.get("parent_fixture") and (
                roots.count(link) == 1 or (world_anchored and link not in {k for p in paths for k in p})):
            return False
        raise ValueError(f"Fixture joint {name!r} is not a unique articulation DOF or its identified root link "
                         f"(DOFs {names}, roots {roots})")
    index = names.index(name)
    # Isaac Sim 6's set_dof_positions/set_dof_velocities also replace *all*
    # corresponding targets with the measured state. Preserve sibling targets,
    # including any authored coupled-joint drive, before using those setters.
    position_targets = _copy_array(articulation.get_dof_position_targets())
    velocity_targets = _copy_array(articulation.get_dof_velocity_targets())
    position_targets[:, index] = value
    velocity_targets[:, index] = 0.
    articulation.set_dof_positions([[value]], dof_indices=[index])
    articulation.set_dof_velocities([[0.]], dof_indices=[index])
    articulation.set_dof_position_targets(position_targets)
    articulation.set_dof_velocity_targets(velocity_targets)
    return True
