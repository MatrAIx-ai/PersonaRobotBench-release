"""Dump the live Isaac Lab `Isaac-Velocity-Flat-G1-Play-v0` contract and rollout.

This is the ground truth the standalone driver (v2d_g1_walk_control.py) is
checked against: it instantiates the actual manager-based env from the installed
Isaac Lab, reads the observation terms, action term, joint/body order and the
per-joint gains from the running simulation, then rolls the checkpoint out with
a fixed command. Not part of any episode; no driver imports this.
"""
import argparse
import hashlib
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--usd', type=Path, required=True)
p.add_argument('--policy', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--seconds', type=float, default=12.)
p.add_argument('--vx', type=float, default=.6)
p.add_argument('--vy', type=float, default=0.)
p.add_argument('--wz', type=float, default=0.)
p.add_argument('--device', default='cuda:0')
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=False)

from isaaclab.app import AppLauncher
app = AppLauncher(headless=True, device=a.device).app
result = dict(status='RUNNING', policy_sha256=hashlib.sha256(a.policy.read_bytes()).hexdigest())
try:
    import numpy as np
    import torch
    import isaaclab_tasks  # noqa: F401  registers gym ids
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    cfg = parse_env_cfg('Isaac-Velocity-Flat-G1-Play-v0', device=a.device, num_envs=1)
    # Offline scene: same physics, local USD, no remote look-dev assets.
    cfg.scene.robot.spawn.usd_path = str(a.usd)
    cfg.scene.terrain.visual_material = None
    cfg.scene.sky_light = None
    # Deterministic start and a held command; physics terms are left untouched.
    cfg.events.reset_base.params['pose_range'] = {}
    cfg.events.reset_base.params['velocity_range'] = {}
    cfg.commands.base_velocity.debug_vis = False
    cfg.commands.base_velocity.heading_command = False
    cfg.commands.base_velocity.rel_standing_envs = 0.
    cfg.commands.base_velocity.resampling_time_range = (1e6, 1e6)
    cfg.commands.base_velocity.ranges.lin_vel_x = (a.vx, a.vx)
    cfg.commands.base_velocity.ranges.lin_vel_y = (a.vy, a.vy)
    cfg.commands.base_velocity.ranges.ang_vel_z = (a.wz, a.wz)
    cfg.episode_length_s = 1e6
    env = ManagerBasedRLEnv(cfg=cfg)
    robot = env.scene['robot']
    data = robot.data

    def host(x):
        x = x.torch if hasattr(x, 'torch') else x
        return x.detach().cpu().numpy() if hasattr(x, 'detach') else x.numpy()

    term = env.action_manager.get_term('joint_pos')
    contract = dict(
        step_dt=env.step_dt, physics_dt=env.physics_dt, decimation=cfg.decimation,
        observation_terms=env.observation_manager.active_terms['policy'],
        observation_term_dims=[list(d) for d in env.observation_manager.group_obs_term_dim['policy']],
        action_dim=env.action_manager.total_action_dim,
        action_scale=host(term._scale).tolist() if hasattr(term._scale, 'shape') else term._scale,
        action_offset=host(term._offset)[0].tolist() if hasattr(term._offset, 'shape') else term._offset,
        action_joint_names=list(term._joint_names), joint_names=list(robot.joint_names),
        body_names=list(robot.body_names), default_joint_pos=host(data.default_joint_pos)[0].tolist(),
        default_root_state=host(data.default_root_state)[0].tolist() if hasattr(data, 'default_root_state') else None,
        stiffness=host(data.joint_stiffness)[0].tolist(), damping=host(data.joint_damping)[0].tolist(),
        armature=host(data.joint_armature)[0].tolist(), friction=host(data.joint_friction_coeff)[0].tolist(),
        effort_limit=host(data.joint_effort_limits)[0].tolist(), velocity_limit=host(data.joint_vel_limits)[0].tolist(),
        pos_limits=host(data.joint_pos_limits)[0].tolist(), body_mass=host(robot.root_view.get_masses())[0].tolist())
    (a.out/'contract.json').write_text(json.dumps(contract, indent=2))
    print('REFERENCE_CONTRACT', a.out/'contract.json', flush=True)

    raw = torch.load(a.policy, map_location='cpu', weights_only=True)
    state = raw.get('model_state_dict') or raw['actor_state_dict']
    prefix = 'actor.' if 'actor.0.weight' in state else 'mlp.'
    layers = []
    for index in (0, 2, 4, 6):
        weight, bias = state[f'{prefix}{index}.weight'], state[f'{prefix}{index}.bias']
        linear = torch.nn.Linear(weight.shape[1], weight.shape[0])
        linear.weight.data.copy_(weight); linear.bias.data.copy_(bias)
        layers.append(linear)
        if index != 6:
            layers.append(torch.nn.ELU())
    actor = torch.nn.Sequential(*layers).to(a.device).eval()

    obs, _ = env.reset()
    rows, observations, actions = [], [], []
    feet = [robot.body_names.index(n) for n in ('left_ankle_roll_link', 'right_ankle_roll_link')]
    for step in range(round(a.seconds/env.step_dt)):
        with torch.inference_mode():
            policy_obs = obs['policy'] if isinstance(obs, dict) else obs
            action = actor(policy_obs)
        observations.append(policy_obs[0].detach().cpu().numpy().copy())
        actions.append(action[0].detach().cpu().numpy().copy())
        obs, _, terminated, truncated, _ = env.step(action.clone())
        rows.append(dict(t=(step+1)*env.step_dt, root_position=host(data.root_pos_w)[0].tolist(),
            root_quaternion=host(data.root_quat_w)[0].tolist(), root_lin_vel_b=host(data.root_lin_vel_b)[0].tolist(),
            root_ang_vel_b=host(data.root_ang_vel_b)[0].tolist(), joint_velocities=host(data.joint_vel)[0].tolist(),
            foot_positions=host(data.body_pos_w)[0, feet].tolist(),
            joint_positions=host(data.joint_pos)[0].tolist(),
            command=host(env.command_manager.get_command('base_velocity'))[0].tolist(),
            terminated=bool(terminated[0]), truncated=bool(truncated[0])))
    np.savez_compressed(a.out/'rollout.npz', observations=np.array(observations), actions=np.array(actions))
    (a.out/'rollout.json').write_text(json.dumps(rows))
    xyz = np.array([r['root_position'] for r in rows])
    result.update(status='MEASURED', steps=len(rows), start_xyz=xyz[0].tolist(), end_xyz=xyz[-1].tolist(),
        min_root_z=float(xyz[:, 2].min()), max_root_z=float(xyz[:, 2].max()),
        terminations=int(sum(r['terminated'] for r in rows)), command=rows[-1]['command'],
        mean_vel_x_b=float(np.mean([r['root_lin_vel_b'][0] for r in rows[100:]])))
except BaseException as error:
    import traceback
    result.update(status='FAIL', error=traceback.format_exc())
    print(result['error'], flush=True)
finally:
    (a.out/'result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != 'error'}), flush=True)
    app.close()
