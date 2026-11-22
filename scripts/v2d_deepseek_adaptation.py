"""Audit explicit provider and execution-budget derivatives of official WLASL.

The source release row and all source/criterion hashes stay unchanged. This
admission covers transport and offline preparation, not a successful model or
physics trial. Other native routes require their own implementation checks.
"""
import copy
import hashlib
import json
from pathlib import Path
import subprocess

BASELINE = '79a51979912287f4d30ce2cd5276bce867962c1d'
CLIPS = {313, 314, 317, 319, 320, 322, 329, 333, 335, 339}
FILES = frozenset({
    'scripts/astra_provider.py', 'scripts/astra_broker.py', 'scripts/audit_component_inference.py',
    'scripts/v2d_contact_astra_policy.py', 'scripts/components_sign_humanoid_run.py',
    'scripts/v2d_model_config.py', 'scripts/deepseek_provider.py',
    'persona_bridge/v2d_backend.py',
})
PROVIDER_PARENT = '112d64ab3dd85b2487bfb732a0afd1fee010a73c'
BUDGET_PROFILE = {
    'id': 'deepseek-api5-actions64-sim180-v1',
    'max_api_calls': 5, 'max_decisions': 5, 'max_actions': 64, 'max_sim_seconds': 180,
    'call_unit': 'individual_api_request_including_failed_attempts',
    'paper_equivalent': False,
}
TOKEN_POLICY_REVISION = 'deepseek-provider-max-393216-v1'
# Schema 3 additionally admits only these reviewed transport bytes. The
# schema-2 driver and budget substitutions remain exact and unchanged.
TOKEN_PROVIDER_FILES = {
    'persona_bridge/v2d_backend.py': '90db025dbdc7c16f5b278f24816ccd31a8abb55c249a45bafbadb07866ae673f',
    'scripts/astra_provider.py': '2fa05da34f457d885e48aeee3530e3db49a530e89a3f9e7793f2cb7d7e62661f',
    'scripts/deepseek_provider.py': 'f7eb078314ce92ef219db77e2f0152e37e9f5aebdb5fa2b864da7442b8fc2860',
}
# Exact byte substitutions from the previously admitted provider commit.
# Changing a budget must not authorize other edits in the native physics driver.
BUDGET_REPLACEMENTS = {
    'scripts/components_sign_humanoid.py': (
        ("'budget': {'max_actions': 30, 'max_decisions': 6, 'max_sim_seconds': 50}",
         "'budget': {'max_actions': 64, 'max_decisions': 5, 'max_sim_seconds': 180}"),
        ('schema(list(skills), objects, targets), max_decisions=6)',
         'schema(list(skills), objects, targets), max_decisions=5)'),
        ('run_loop(env, planner, max_actions=30, max_sim_seconds=50)',
         'run_loop(env, planner, max_actions=64, max_sim_seconds=180)'),
    ),
    'scripts/components_sign_humanoid_run.py': (
        ('MAX_REQUESTS = 6\n', 'MAX_REQUESTS = 5\n'),
        ("'trial_count': 1, 'max_model_requests': MAX_REQUESTS if args.mode == 'astra' else 0,",
         "'trial_count': 1, 'max_model_requests': MAX_REQUESTS if args.mode == 'astra' else 0,\n"
         "        'execution_budget_adaptation': " + repr(BUDGET_PROFILE) + ','),
    ),
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def git(root, *args):
    return subprocess.check_output(['git', *args], cwd=root)


def require(value, message):
    if not value:
        raise ValueError(message)


def expected_budget_sources(root):
    """Return the only admitted budget revision; no code is executed or written."""
    expected = {}
    for name, replacements in BUDGET_REPLACEMENTS.items():
        raw = git(root, 'show', PROVIDER_PARENT + ':' + name)
        for before, after in replacements:
            require(raw.count(before.encode()) == 1, 'Budget source anchor differs: ' + name)
            raw = raw.replace(before.encode(), after.encode(), 1)
        expected[name] = raw
    return expected


def verify_budget_derivative(root, head, data, *, token_revision=False):
    require(data.get('provider_parent_commit') == PROVIDER_PARENT,
            'Budget adaptation provider parent differs')
    require(data.get('execution_budget') == BUDGET_PROFILE,
            'Budget adaptation profile differs; API calls are not paper CLI invocations')
    require(git(root, 'merge-base', PROVIDER_PARENT, head).decode().strip() == PROVIDER_PARENT,
            'Budget derivative is not based on the admitted provider')
    changed = set(git(root, 'diff', '--name-only', PROVIDER_PARENT, head).decode().splitlines())
    allowed = set(BUDGET_REPLACEMENTS)
    if token_revision:
        require(data.get('token_policy_revision') == TOKEN_POLICY_REVISION,
                'Token policy revision differs')
        allowed |= set(TOKEN_PROVIDER_FILES)
        for name, expected in TOKEN_PROVIDER_FILES.items():
            require(sha((root/name).read_bytes()) == expected, 'Token provider source differs: ' + name)
    require(changed == allowed, 'Budget derivative changed unrelated provider files')
    for name, expected in expected_budget_sources(root).items():
        require((root/name).read_bytes() == expected,
                'Budget derivative changed non-budget source: ' + name)


def verified_producer(row, evidence):
    path = Path(evidence['path'])
    raw = path.read_bytes()
    require(sha(raw) == evidence['sha256'], 'Producer adaptation receipt changed')
    data = json.loads(raw)
    version = data.get('schema')
    if version == 'v2d.deepseek_gait50_adaptation/1':
        from v2d_deepseek_gait50 import verify
        return verify(row, evidence, data)
    if version == 'v2d.deepseek_early94_adaptation/1':
        from v2d_deepseek_early94 import verify
        return verify(row, evidence, data)
    require(version in ('v2d.deepseek_producer_adaptation/1', 'v2d.deepseek_producer_adaptation/2',
                        'v2d.deepseek_producer_adaptation/3'),
            'Unknown adaptation schema')
    require(data.get('baseline_commit') == BASELINE == row['producer'].get('commit'),
            'DeepSeek producer baseline differs from frozen source')
    require(row['clip_id'] in CLIPS and row['clip_id'] in data.get('clip_ids', []),
            'DeepSeek route has not been admitted for this clip')
    root = Path(data['root']).resolve()
    head = git(root, 'rev-parse', 'HEAD').decode().strip()
    require(head == data['derived_commit'] and head != BASELINE, 'Derived producer commit differs')
    require(git(root, 'merge-base', BASELINE, head).decode().strip() == BASELINE,
            'Derived producer is not based on the frozen commit')
    require(not git(root, 'status', '--porcelain', '--untracked-files=no').strip(),
            'Derived producer has tracked edits')
    changed = set(git(root, 'diff', '--name-only', BASELINE, head).decode().splitlines())
    budget_revision = version.endswith(('/2', '/3'))
    allowed = FILES | set(BUDGET_REPLACEMENTS) if budget_revision else FILES
    require(changed == allowed == set(data['file_sha256']),
            'Producer changes extend beyond the provider adapter allowlist')
    if budget_revision:
        verify_budget_derivative(root, head, data, token_revision=version.endswith('/3'))
    for name, expected in data['file_sha256'].items():
        require(sha((root/name).read_bytes()) == expected, 'Derived provider source hash differs: '+name)
    require(sha(git(root, 'diff', '--binary', BASELINE, head)) == data['patch_sha256'],
            'Derived producer patch hash differs')
    return root, head


def bind_rows(rows, path, config):
    require(config['backend'] == 'api' and config['model'] == 'deepseek-flash',
            'DeepSeek adaptation requires deepseek-flash and API transport')
    require(path is not None, 'DeepSeek requires --producer-adaptation')
    path = Path(path).resolve()
    evidence = {'path': str(path), 'sha256': sha(path.read_bytes())}
    data = json.loads(path.read_bytes())
    if data.get('schema') not in ('v2d.deepseek_early94_adaptation/1', 'v2d.deepseek_gait50_adaptation/1'):
        require(all(row['clip_id'] in CLIPS for row in rows),
                'DeepSeek adapter currently admits the ten official WLASL clips only; other routes have not been validated')
    result = copy.deepcopy(rows)
    for row in result:
        verified_producer(row, evidence)
        row['_producer_adaptation'] = evidence
    return result
