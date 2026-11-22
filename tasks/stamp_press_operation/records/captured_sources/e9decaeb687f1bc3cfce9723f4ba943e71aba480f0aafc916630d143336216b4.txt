"""Complete measured initial physical state, independent of the task evaluator."""
from .motion import as_numpy


def physical_snapshot(robot, bodies, stage, readiness):
    fixtures = {}
    for name, body in bodies.items():
        position, orientation = body.get_world_poses()
        linear, angular = body.get_velocities()
        fixtures[name] = {
            "world_position_m": as_numpy(position)[0].tolist(),
            "world_orientation_wxyz": as_numpy(orientation)[0].tolist(),
            "linear_velocity_m_s": as_numpy(linear)[0].tolist(),
            "angular_velocity_rad_s": as_numpy(angular)[0].tolist(),
        }
    lamp = stage.GetPrimAtPath("/World/Looks/red/Surface")
    color = lamp.GetAttribute("inputs:diffuseColor").Get() if lamp else None
    return {
        "fixture_world_states": fixtures,
        "robot_joint_velocities_rad_s": dict(zip(
            robot.dof_names, as_numpy(robot.get_dof_velocities())[0].tolist())),
        "readiness": bool(readiness),
        "indicator_diffuse_color_rgb": list(color) if color is not None else None,
    }
