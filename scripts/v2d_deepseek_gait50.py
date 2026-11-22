"""Exact Gait-only derivative with a pre-action simulated-time guard."""
from pathlib import Path
from v2d_deepseek_adaptation import git, sha, require, BUDGET_PROFILE
from v2d_deepseek_early94 import BASELINE, TRANSPORT, expected_sources as early94_sources

CLIPS = set(range(49, 99))
HELPER_SHA256 = '74cc537ce553b84c449856929befd5dae67cc3d6aed100d8bab0abfcf960cef6'
TIME_POLICY = 'whole_episode_ticks_pre_action_no_partial_action_v1'
REPLACEMENTS = {
    'scripts/components_gait.py': (
        ('outcome = run_loop(env, planner, max_actions=64, max_sim_seconds=180)',
         'from v2d_gait_budget import run_bounded_gait_loop\n            outcome = run_bounded_gait_loop(env, planner, max_actions=64, max_sim_seconds=180)\n            report["simulation_budget_policy"] = "'+TIME_POLICY+'"\n            report["simulation_budget_stop"] = outcome.get("budget_stop")'),
    ),
    'scripts/components_gait_run.py': (
        ("'v2d_model_config.py','deepseek_provider.py')", "'v2d_model_config.py','deepseek_provider.py','v2d_gait_budget.py')"),
        ("'seed':'unseeded; deterministic CPU PhysX given identical actions',", "'simulation_budget_policy':'"+TIME_POLICY+"',\n              'seed':'unseeded; deterministic CPU PhysX given identical actions',"),
    ),
    'persona_bridge/v2d_gait_run.py': (
        ('"scripts/components_gait.py", "scripts/components_gait_run.py",',
         '"scripts/components_gait.py", "scripts/components_gait_run.py", "scripts/v2d_gait_budget.py", "scripts/v2d_model_config.py", "scripts/deepseek_provider.py",'),
    ),
}


def expected_sources(root):
    sources = early94_sources(root)
    for name, replacements in REPLACEMENTS.items():
        raw = sources[name]
        for before, after in replacements:
            require(raw.count(before.encode()) == 1, 'Gait50 source anchor differs: '+name)
            raw = raw.replace(before.encode(), after.encode(), 1)
        sources[name] = raw
    helper = Path(__file__).with_name('v2d_gait_budget.py').read_bytes()
    require(sha(helper) == HELPER_SHA256, 'Gait50 budget helper differs')
    sources['scripts/v2d_gait_budget.py'] = helper
    return sources


def verify(row, evidence, data):
    require(row['producer'].get('kind') == 'release_checkout' and
            row['producer'].get('commit') is None, 'Gait50 release producer differs')
    require(row['dataset'] == 'gait3d' and row['clip_id'] in CLIPS and
            row['clip_id'] in data['clip_ids'], 'Unadmitted Gait50 source')
    require(data['baseline_commit'] == BASELINE and data['transport_commit'] == TRANSPORT,
            'Gait50 baseline or transport differs')
    require(data['execution_budget'] == BUDGET_PROFILE and
            data['simulation_budget_policy'] == TIME_POLICY, 'Gait50 budget policy differs')
    root = Path(data['root']).resolve(strict=True)
    head = git(root, 'rev-parse', 'HEAD').decode().strip()
    require(head == data['derived_commit'], 'Gait50 producer commit differs')
    require(git(root, 'merge-base', BASELINE, head).decode().strip() == BASELINE,
            'Gait50 ancestry differs')
    require(not git(root, 'status', '--porcelain', '--untracked-files=no').strip(),
            'Gait50 producer has tracked edits')
    expected = expected_sources(root)
    changed = set(git(root, 'diff', '--name-only', BASELINE, head).decode().splitlines())
    require(changed == set(expected) == set(data['file_sha256']), 'Gait50 changed unrelated files')
    for name, raw in expected.items():
        require((root/name).read_bytes() == raw and sha(raw) == data['file_sha256'][name],
                'Gait50 source differs from reviewed transformation: '+name)
    require(sha(git(root, 'diff', '--binary', BASELINE, head)) == data['patch_sha256'],
            'Gait50 patch hash differs')
    return root, head
