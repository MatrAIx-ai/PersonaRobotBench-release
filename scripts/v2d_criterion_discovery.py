"""Read-only, stdlib-only discovery of existing source-bound V2D criteria.

Existence is separate from correctness, runtime readiness, source fidelity and PASS.
Do not infer bindings from a shared scorer filename, gloss, or another clip's result.
"""
from __future__ import annotations
import ast
import hashlib
import json
from pathlib import Path


def _read(path):
    return json.loads(Path(path).read_text())


def _literal(root, relative, name):
    """Read an existing literal registry without importing numerical/GPU modules."""
    for node in ast.parse((root / relative).read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f'Missing literal registry: {relative}:{name}')


def _code_path(value):
    if not isinstance(value, str):
        return None
    value = value.split(':', 1)[0]
    if value.startswith('scripts/') and value.endswith('.py'):
        return value
    if value.startswith('scripts.'):
        return value.replace('.', '/') + '.py'
    return None


def _identity_matches(binding, row):
    """Require the complete identity carried by the record; never gloss-only."""
    return (binding.get('dataset', binding.get('source_dataset')) == row['dataset']
            and str(binding.get('sample_id', binding.get('query_id'))) == str(row['sample_id'])
            and (binding.get('user_id', binding.get('source_user_id')) is None
                 or str(binding.get('user_id', binding.get('source_user_id'))) == str(row['user_id'])))


def discover(root):
    root = Path(root).resolve()
    sources = _read(root / 'motion_player/index.json')['samples']
    by_id = {r['number']: r for r in sources}
    if len(by_id) != len(sources):
        raise ValueError('Duplicate source clip identity')
    result = {n: dict(task_criteria=[], authored_persona_criteria=[], source_persona_criteria=[],
                      discovery_gaps=[]) for n in sorted(by_id)}
    def add(n, kind, binding, checkers, *, field='task_criteria', **extra):
        if n not in by_id:
            return
        paths = list(dict.fromkeys(checkers))
        missing = [p for p in paths if not (root / p).is_file()]
        if not paths or missing:
            result[n]['discovery_gaps'].append(dict(kind=kind, binding_path=binding,
                reason='Referenced checker implementation absent', missing_paths=missing))
            return
        value = dict(kind=kind, binding_path=binding, checker_paths=paths, **extra)
        if value not in result[n][field]:
            result[n][field].append(value)

    # Original exact-sample contracts resolve through the current registry to
    # concrete preprocessing and pytest rule implementations.
    suites = set(_literal(root, 'success_check/task_registry.py', 'SUITES'))
    for n, row in by_id.items():
        rel = f"success_check/configs/task_configs/{row['dataset']}/{row['sample_id']}.json"
        p = root / rel
        if not p.is_file():
            continue
        c = _read(p)
        if not _identity_matches(c.get('sample', {}), row):
            result[n]['discovery_gaps'].append(dict(binding_path=rel, reason='Sample identity mismatch'))
            continue
        group = c.get('task_group_id')
        grel = f"success_check/configs/task_group_configs/{row['dataset']}/{group}.json"
        if not (root / grel).is_file():
            continue
        g = _read(root / grel)
        checker = g.get('checker_id')
        if (g.get('dataset'), g.get('task_group_id')) != (row['dataset'], group) or checker not in suites:
            continue
        add(n, 'exact_source_task_config', rel,
            [f'success_check/rules/test_{checker}.py', f'success_check/preprocessing/{checker}.py'],
            config_paths=[rel, grel], registry_path='success_check/task_registry.py',
            task_group=group, binding_identity=c['sample'], scope='Original declared result-only task contract; runtime measurement adapter may be missing')

    # Existing authored articulation subactions are intentionally narrower than
    # the source use sequence; that scope is retained, not made a rejection gate.
    for p in sorted((root / 'success_check/configs/b05_authored_use').rglob('*.json')):
        c = _read(p); n = c.get('number')
        if n in by_id and _identity_matches(c.get('sample', {}), by_id[n]) and c.get('criteria'):
            rel = str(p.relative_to(root))
            add(n, 'authored_articulation_subaction', rel, ['scripts/arctic_use_subaction_b05.py'],
                config_paths=[rel], binding_identity=c['sample'], criteria_status=c.get('status'), scope=c.get('result_label'))

    # Per-ID object criteria are explicit even when a physical replay failed or
    # no source-bound controller exists (sports criteria are benchmark-authored).
    for p in sorted(root.glob('motion_player/task_models/clips/*/criteria_binding.json')):
        c = _read(p); n = c.get('number')
        code = _code_path(c.get('evaluator')); config = c.get('object_scoring_config')
        if n not in by_id or not code or not config or not (root / config).is_file():
            continue
        spec = _read(root / config)
        if spec.get('task_group') != c.get('task_group'):
            continue
        add(n, 'per_id_object_scoring_contract', str(p.relative_to(root)), [code],
            config_paths=[config], task_group=c.get('task_group'), criteria_status=c.get('status'),
            binding_identity={k: by_id[n][k] for k in ('dataset','sample_id','user_id')},
            scope=c.get('note'))

    # This existing implementation has a literal, enforced single-source binding
    # and builds/consumes its own numeric goal contract. It is not a shared-file
    # existence inference. The current code explicitly requires number == 435.
    rel = 'scripts/arctic_box_use_contract.py'
    if (root / rel).is_file():
        tree = ast.parse((root / rel).read_text())
        build = next((node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'build_contract'), None)
        check = next((node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'check'), None)
        if build and check:
            defaults = {arg.arg: ast.literal_eval(value) for arg, value in zip(build.args.kwonlyargs, build.args.kw_defaults) if isinstance(value, ast.Constant)}
            n = defaults.get('number')
            enforced = any(isinstance(node, ast.Compare) and isinstance(node.left, ast.Name) and node.left.id == 'number'
                           and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq)
                           and len(node.comparators) == 1 and isinstance(node.comparators[0], ast.Constant)
                           and node.comparators[0].value == n for node in ast.walk(build))
            if n in by_id and enforced and by_id[n]['dataset'] == 'arctic' and by_id[n]['action'] == 'use box':
                add(n, 'explicit_single_source_authored_contract', rel, [rel],
                    binding_symbol='build_contract(number=435), require(number == 435)',
                    binding_identity={k: by_id[n][k] for k in ('dataset','sample_id','user_id')},
                    scope='Prospective authored open/reclose cycle; physical controls and runtime adapter remain unverified')

    # Archived interfaces contain direct per-ID binding to current checker code.
    # Missing runtime outputs/contracts are reported separately; PASS is unused.
    patterns = ['reports/v2d_tasks/interface_snapshots/*/clip_*/task_interface.json',
                'motion_player/task_models/candidates/clip_*/task_interface_spec.json']
    for pattern in patterns:
        for p in sorted(root.glob(pattern)):
            d = _read(p); n = d.get('clip_id', d.get('video_id'))
            if n not in by_id:
                continue
            row = by_id[n]
            binding = d.get('source_binding') or d
            if not _identity_matches(binding, row):
                # Some walk/gesture interfaces declare identity under source.
                binding = d.get('source', {})
                if not _identity_matches(binding, row):
                    result[n]['discovery_gaps'].append(dict(binding_path=str(p.relative_to(root)), reason='Interface has no complete matching source identity'))
                    continue
            declared = d.get('checkers', {}).get('task')
            code = _code_path(declared)
            if code:
                contract = d.get('checkers', {}).get('task_contract')
                add(n, 'per_id_task_interface', str(p.relative_to(root)), [code],
                    checker_reference=declared, binding_identity={k: row[k] for k in ('dataset','sample_id','user_id')},
                    config_paths=[contract] if contract and (root / contract).is_file() else [],
                    missing_runtime_config_paths=[contract] if contract and not (root / contract).is_file() else [],
                    interface_status=d.get('interface_status'), scope=d.get('control_scope', 'Existing source-bound checker; interface snapshot does not certify current runtime'))

    # The sign class table explicitly enumerates source IDs and binds each class
    # to code. This is not a gloss-wide application to unlisted calibration clips.
    rel = 'configs/v2d_r2_signing_classes.json'
    if (root / rel).is_file():
        for class_key, c in sorted(_read(root / rel).items()):
            dataset, action = class_key.split(':', 1)
            code = _code_path(c.get('checker'))
            for n in c.get('ids', []):
                row = by_id.get(n)
                if row and row['dataset'] == dataset and row['action'] == action and code:
                    contract = c.get('contract')
                    add(n, 'explicit_sign_class_id', rel, [code], class_key=class_key,
                        binding_identity={k: row[k] for k in ('dataset','sample_id','user_id')},
                        config_paths=[contract] if contract and (root / contract).is_file() else [],
                        missing_runtime_config_paths=[contract] if contract and not (root / contract).is_file() else [])

    # Native sign contracts bind all released source-condition fields, including
    # WLASL variation. Do not use calibration/source-example IDs as query IDs.
    manifests = {ds: {str(s['sample_id']): s for s in _read(root / f'manifests/{ds}.json')['samples']}
                 for ds in ('autsl','wlasl')}
    families = set(_literal(root, 'scripts/components_sign_humanoid.py', 'CONTACT_FAMILIES'))
    for p in sorted((root / 'configs/tasks').glob('*humanoid*.json')):
        c = _read(p); condition = c.get('source_condition', {})
        if not c.get('criteria') or condition.get('dataset') not in manifests:
            continue
        family = c.get('family')
        if family not in families and not (family is None and condition.get('semantic_action') == 'yes'):
            continue
        for n, row in by_id.items():
            if not _identity_matches(condition, row) or condition.get('semantic_action') != row['action']:
                continue
            source = manifests[row['dataset']].get(str(row['sample_id']), {})
            variation = source.get('provenance', {}).get('source_record', {}).get('variation_id')
            if condition.get('variation_id') != variation:
                continue
            rel = str(p.relative_to(root))
            add(n, 'exact_source_native_sign_contract', rel,
                ['scripts/components_sign_humanoid.py', 'scripts/components_sign_humanoid_metrics.py'],
                config_paths=[rel], binding_identity=condition, family=family, scope=c.get('scope'))

    # Current component registries are explicit source-ID/task bindings. Record
    # their implemented authored metrics even when no original sample config
    # exists (notably wiping and complete open/recap jar cycles).
    rel = 'scripts/components_material_registry.py'
    for n, group in _literal(root, rel, 'MATERIAL_GROUPS').items():
        add(n, 'explicit_material_component_id', rel,
            ['scripts/components_spread_clean.py','scripts/components_spread_clean_metrics.py'], task_group=group,
            binding_symbol='MATERIAL_GROUPS', scope='Authored material proxy; source motion is not required')
        add(n, 'authored_material_preference', rel,
            ['scripts/components_spread_clean.py', 'scripts/components_spread_clean_metrics.py'], field='authored_persona_criteria',
            binding_symbol='MATERIAL_GROUPS', scope='Designed A/B preference; not a source-persona trait')
    rel = 'scripts/b01_task_catalog.py'
    contact = _literal(root, rel, 'CONTACT')
    for n in contact.get('clean_plate', []):
        add(n, 'explicit_b01_cleaning_id', rel,
            ['scripts/components_remaining.py','scripts/components_spread_clean_metrics.py'],
            binding_symbol='CONTACT.clean_plate', task_group='clean_plate', scope='Proposed authored cleaning criterion; review remains pending')
    for rel, symbol, checker, name in [
        ('scripts/components_jar_cycle_metrics.py','CLIPS','scripts/components_jar_cycle_metrics.py','jar_cycle'),
        ('scripts/components_tap_metrics.py','CLIPS','scripts/components_tap_metrics.py','tap'),
        ('scripts/components_inventory_registry.py','INVENTORY_CLIPS','scripts/components_inventory_registry.py','inventory')]:
        for n, value in _literal(root, rel, symbol).items():
            row = by_id.get(n)
            if not row:
                continue
            expected_sample = value[0] if name == 'tap' else value if name == 'jar_cycle' else None
            if expected_sample and str(row['sample_id']) != expected_sample:
                continue
            add(n, 'explicit_'+name+'_component_id', rel, [checker], binding_symbol=symbol,
                binding_identity={k: row[k] for k in ('dataset','sample_id','user_id')}, scope='Authored task criterion; no source-motion matching requirement')
            add(n, 'authored_'+name+'_preference', rel, [checker], field='authored_persona_criteria',
                binding_symbol=symbol, scope='Designed A/B preference; not a source-persona trait')

    # Nonempty source-persona contracts are reported as existing criteria only.
    # Their FROZEN or UNVERIFIED statuses are not upgraded to validation claims.
    for p in sorted(root.glob('reports/v2d_tasks/interface_snapshots/*/clip_*/criteria.json')):
        c = _read(p); b = c.get('binding', {})
        if c.get('schema') != 'v2d_persona_criteria.v2' or not c.get('constraints'):
            continue
        for n, row in by_id.items():
            if _identity_matches(b, row):
                add(n, 'source_persona_support_proxy', str(p.relative_to(root)),
                    ['scripts/v2d_persona_contract.py'], field='source_persona_criteria',
                    binding_identity=b, criteria_status=c.get('status'),
                    criterion_count=len(c['constraints']), scope=c.get('scope'),
                    current_runtime_compatible_not_asserted=True)
    # Latest retention scope also accepts an existing task definition reusable
    # across the same dataset/action. This is explicitly template-only: source
    # identity, source persona, runtime preparation and full source semantics do
    # not transfer from the template. Never recursively reuse inferred bindings.
    exact_task_ids = {n for n, value in result.items() if value['task_criteria']}
    by_semantics = {}
    for n in sorted(exact_task_ids):
        row = by_id[n]
        by_semantics.setdefault((row['dataset'], row['action']), []).append(n)
    for n, value in result.items():
        value['exact_source_task_criterion_exists'] = n in exact_task_ids
        if value['task_criteria']:
            continue
        row = by_id[n]
        candidates = by_semantics.get((row['dataset'], row['action']), [])
        if not candidates:
            continue
        variation = None
        if row['dataset'] in manifests:
            query = manifests[row['dataset']].get(str(row['sample_id']), {})
            variation = query.get('provenance', {}).get('source_record', {}).get('variation_id')
        def candidate_rank(template_id):
            records = result[template_id]['task_criteria']
            same_variation = any(record.get('binding_identity', {}).get('variation_id') == variation
                                 and record['kind'] == 'exact_source_native_sign_contract' for record in records)
            explicit_native = any(record['kind'] == 'exact_source_native_sign_contract' for record in records)
            return (not same_variation, not explicit_native, template_id)
        template_id = min(candidates, key=candidate_rank)
        template = by_id[template_id]
        records = result[template_id]['task_criteria']
        selected = next((record for record in records if record['kind'] == 'exact_source_native_sign_contract'
                         and record.get('binding_identity', {}).get('variation_id') == variation), records[0])
        flags = ['QUERY_BINDING_PENDING', 'RUNTIME_READINESS_NOT_ASSERTED', 'FULL_SOURCE_SEMANTICS_UNVERIFIED']
        if row['dataset'] in ('wlasl', 'autsl'):
            flags.append('QUERY_SIGN_VARIATION_AND_FORM_NOT_CERTIFIED_BY_TEMPLATE')
        if row['dataset'] == 'arctic':
            flags.append('AUTHORED_PROXY_SUBTASK_NOT_ORIGINAL_FULL_USE_SEQUENCE')
        add(n, 'reusable_semantic_task_definition', 'motion_player/index.json', selected['checker_paths'],
            task_definition_status='DEFINED_REUSABLE_TASK_CRITERION',
            query_binding_identity={k: row[k] for k in ('dataset','sample_id','user_id','action')},
            template_clip_id=template_id,
            template_binding_identity={k: template[k] for k in ('dataset','sample_id','user_id','action')},
            template_binding_path=selected['binding_path'], template_criterion_kind=selected['kind'],
            config_paths=selected.get('config_paths', []),
            missing_runtime_config_paths=selected.get('missing_runtime_config_paths', []),
            source_variation_id=variation,
            template_variation_id=selected.get('binding_identity', {}).get('variation_id'),
            binding_pending=True, query_contract_exists=False, authored_proxy=True,
            full_source_semantics_unverified=True, source_persona_transferred=False,
            audit_flags=flags, template_scope=selected.get('scope'),
            scope='Existing measurable task definition from a same-dataset/action source; explicit query binding remains pending; no trajectory match is required')
        value['reusable_task_definition_exists'] = True
    for value in result.values():
        value['task_criterion_exists'] = bool(value['task_criteria'])
        value['authored_persona_criterion_exists'] = bool(value['authored_persona_criteria'])
        value['source_persona_criterion_exists'] = bool(value['source_persona_criteria'])
    return result


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    result = discover(a.root)
    content = json.dumps(result, indent=2, ensure_ascii=False) + '\n'
    if a.out:
        a.out.write_text(content)
    else:
        print(content, end='')
