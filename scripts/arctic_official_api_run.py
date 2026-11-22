"""API transport derivation around the unchanged qualified ARCTIC v2 runner.

CPU preparation keeps v2's Codex template intact and adds a separate API recipe.
No native scene, controls, checkers, source profile or task limit is changed.
Only an explicit run starts an actor; original references are never overwritten.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import arctic_official_run_v2 as native
import v2d_official_provider as provider

common = native.common


def derive_recipe(recipe, plan, template_path, output, config):
    """Pure derivation of command/receipt pointers; no simulator or request."""
    common.require(config['backend'] == 'api', 'API wrapper needs backend api')
    derived = copy.deepcopy(plan)
    derived['command'] = provider.replace_batch_flags(plan['command'], config)
    derived['provider'] = copy.deepcopy(config)
    derived['provider_derivation'] = dict(schema='arctic.official_provider_derivation/1',
        template_recipe=common.artifact(template_path), template_plan=recipe['plan'],
        native_controls_unchanged=True, source_profile_unchanged=True,
        checker_unchanged=True, task_limits_unchanged=True, new_model_calls=0, new_simulations=0)
    additions = [common.artifact(Path(__file__)), common.artifact(Path(provider.__file__))]
    derived['inputs'] = [*derived['inputs'], *additions]
    plan_path = output/'provider_model_plan.json'
    common.write(plan_path, derived)
    result = copy.deepcopy(recipe)
    result['plan'] = common.artifact(plan_path)
    result['provider'] = copy.deepcopy(config)
    result['provider_derivation'] = derived['provider_derivation']
    result['code'] = [*result['code'], *additions]
    launch = native.replace_option(recipe['actor_guard_command'], '--plan', plan_path)
    result['actor_guard_command'] = native.replace_option(launch, '--plan-sha256', common.sha(plan_path))
    path = output/'provider_recipe.json'
    common.write(path, result)
    return path, result


def prepare(bindings, expected, clip, output, config):
    provider.verify_current(config)
    template = native.prepare(bindings, expected, clip, output)
    template_path = output/'recipe.json'
    template_before = common.artifact(template_path)
    plan = json.loads(common.verify(template['plan']).read_text())
    path, result = derive_recipe(template, plan, template_path, output, config)
    native.checked_recipe(path, common.sha(path))
    # The unchanged, hash-pinned dispatcher verifies the same native controls
    # against the new plan. --preflight-only performs no model/native execution.
    launch = result['actor_guard_command']
    inner = launch[launch.index('--') + 1:]
    native.call(inner + ['--preflight-only'], plan['producer_root'], output/'provider_preflight.log', 300)
    common.require(common.artifact(template_path) == template_before, 'Original recipe changed during provider derivation')
    return result


def checked_recipe(path, expected, *, require_credentials=False):
    recipe, plan = native.checked_recipe(path, expected)
    common.require(recipe.get('provider', {}).get('backend') == 'api', 'Missing API recipe identity')
    common.require(recipe['provider'] == plan.get('provider'), 'Plan/recipe provider mismatch')
    provider.verify_current(recipe['provider'], require_credentials=require_credentials)
    parent = common.verify(recipe['provider_derivation']['template_recipe'])
    original, original_plan = native.checked_recipe(parent, recipe['provider_derivation']['template_recipe']['sha256'])
    common.require(original['plan'] == recipe['provider_derivation']['template_plan'], 'Foreign template plan')
    expected_command = provider.replace_batch_flags(original_plan['command'], recipe['provider'])
    common.require(plan['command'] == expected_command, 'API derivation changed native command beyond transport')
    for key, value in original_plan.items():
        if key not in ('command', 'inputs'):
            common.require(plan.get(key) == value, 'API derivation changed native plan: ' + key)
    common.require(plan['inputs'][:len(original_plan['inputs'])] == original_plan['inputs'], 'Original input pins changed')
    return recipe, plan


def run(path, expected):
    checked_recipe(path, expected, require_credentials=True)
    return native.run(path, expected)


def score(path, expected):
    # Scoring has no credential/network dependency; native provenance binds the
    # actual transport. Current environment is irrelevant to an archived result.
    native.checked_recipe(path, expected)
    return native.score(path, expected)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('prepare')
    a.add_argument('--bindings', type=Path, required=True); a.add_argument('--bindings-sha256', required=True)
    a.add_argument('--clip-id', type=int, required=True); a.add_argument('--out', type=Path, required=True)
    a.add_argument('--api-id'); a.add_argument('--api-key-env'); a.add_argument('--api-base-url-env')
    for name in ('run', 'score'):
        a = sub.add_parser(name); a.add_argument('--recipe', type=Path, required=True); a.add_argument('--recipe-sha256', required=True)
    a = p.parse_args(argv)
    if a.command == 'prepare':
        config = provider.resolve('api', a.api_id, a.api_key_env, a.api_base_url_env)
        value = prepare(a.bindings.resolve(), a.bindings_sha256, a.clip_id, a.out.resolve(), config)
    else:
        value = (run if a.command == 'run' else score)(a.recipe.resolve(), a.recipe_sha256)
    print(json.dumps({k:v for k,v in value.items() if k not in ('actor_guard_command', 'code', 'prepare_command')}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
