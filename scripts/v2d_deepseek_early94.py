"""Reviewed transport/budget derivative for the released Gait3D and AUTSL routes.

The original release, criteria, source motion, physics modules and checkers are
unchanged. Exact substitutions below affect model orchestration only. Admission
does not assert a successful execution or reproduction of the paper protocol.
"""
import json
from pathlib import Path

from v2d_deepseek_adaptation import git, sha, require, FILES, BUDGET_PROFILE

BASELINE = 'f58b4a7bf185c5c76f1a6adb6073928496b7ca46'
TRANSPORT = 'dc57f98ab2af30b7eb37fb5dc42311b07c0cd52a'
# TRANSPORT is the original creation receipt's historical ID, not an uploaded
# object. Read the same retained transport files from the published Early94
# producer instead. Its bytes are bound by the packaged producer receipt;
# all budget transformations and derivative file/patch checks stay exact.
RETAINED_TRANSPORT = '721ed8bc928770a555665db6398d372cf87f53e5'
AUTSL = {208,214,221,222,225,226,227,228,230,231,232,233,234,235,236,237,238,241,242,246,247,248,249,250,251,252,253,255,256,257,258,268,281,282,289,290,291,292,293,294,295,296,297,298}
CLIPS = set(range(49, 99)) | AUTSL
REPLACEMENTS = {
    'scripts/components_gait.py': (
        ("'budget': {'max_actions': 30, 'max_decisions': 8, 'max_sim_seconds': 60}",
         "'budget': {'max_actions': 64, 'max_decisions': 5, 'max_sim_seconds': 180}"),
        ('response_schema(), max_decisions=8)', 'response_schema(), max_decisions=5)'),
        ('run_loop(env, planner, max_actions=30, max_sim_seconds=60)',
         'run_loop(env, planner, max_actions=64, max_sim_seconds=180)'),
    ),
    'scripts/components_gait_run.py': (
        ('from components_runtime import resolve_runtime, source_state',
         'from components_runtime import resolve_runtime, source_state\nfrom v2d_model_config import selected_identity\nMODEL, EFFORT = selected_identity()'),
        ("'--reasoning-effort','medium'", "'--reasoning-effort',EFFORT"),
        ("'--max-requests','8'", "'--max-requests','5'"),
        ("'astra_provider.py','interaction_scoring.py'", "'astra_provider.py','interaction_scoring.py','v2d_model_config.py','deepseek_provider.py'"),
        ("'model':'gpt-6-astra','reasoning_effort':'medium','max_model_calls':8,'max_actions':30,'max_sim_seconds':60,",
         "'model':MODEL,'reasoning_effort':EFFORT,'max_model_calls':5,'max_actions':64,'max_sim_seconds':180,\n              'execution_budget_adaptation':" + repr(BUDGET_PROFILE) + ','),
    ),
    'persona_bridge/v2d_registry.py': (
        ('path.resolve() != frozen.resolve() or not path.is_file() or file_hash(path) != file_hash(frozen)',
         'not path.is_file() or file_hash(path) != file_hash(frozen)'),
    ),
    'persona_bridge/v2d_gait_run.py': (
        ('Path(requested).resolve() != (ROOT / RULE).resolve()',
         '(not Path(requested).is_file() or sha(Path(requested)) != sha(ROOT / RULE))'),
    ),
}


def expected_sources(root):
    sources = {name: git(root, 'show', RETAINED_TRANSPORT + ':' + name)
               for name in FILES | {'scripts/components_sign_humanoid.py'}}
    for name, replacements in REPLACEMENTS.items():
        raw = git(root, 'show', BASELINE + ':' + name)
        for before, after in replacements:
            require(raw.count(before.encode()) == 1, 'Early94 source anchor differs: ' + name)
            raw = raw.replace(before.encode(), after.encode(), 1)
        sources[name] = raw
    return sources


def verify(row, evidence, data):
    require(row['producer'].get('kind') == 'release_checkout' and
            row['producer'].get('commit') is None, 'Early94 release producer differs')
    clip = row['clip_id']
    require(clip in CLIPS and clip in data['clip_ids'], 'Unadmitted early94 clip')
    require(row['dataset'] == ('autsl' if clip in AUTSL else 'gait3d'), 'Early94 dataset differs')
    require(data['baseline_commit'] == BASELINE and data['transport_commit'] == TRANSPORT,
            'Early94 baseline or transport differs')
    require(data['execution_budget'] == BUDGET_PROFILE, 'Early94 execution budget differs')
    root = Path(data['root']).resolve(strict=True)
    head = git(root, 'rev-parse', 'HEAD').decode().strip()
    require(head == data['derived_commit'], 'Early94 producer commit differs')
    require(git(root, 'merge-base', BASELINE, head).decode().strip() == BASELINE,
            'Early94 derivative is not based on the release')
    require(not git(root, 'status', '--porcelain', '--untracked-files=no').strip(),
            'Early94 producer has tracked edits')
    expected = expected_sources(root)
    changed = set(git(root, 'diff', '--name-only', BASELINE, head).decode().splitlines())
    require(changed == set(expected) == set(data['file_sha256']), 'Early94 changed unrelated files')
    for name, raw in expected.items():
        require((root/name).read_bytes() == raw and sha(raw) == data['file_sha256'][name],
                'Early94 source differs from exact reviewed transformation: ' + name)
    require(sha(git(root, 'diff', '--binary', BASELINE, head)) == data['patch_sha256'],
            'Early94 patch hash differs')
    return root, head
