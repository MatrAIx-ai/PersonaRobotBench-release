"""Provider selection for the official cohort; no inference occurs here.

The same Astra-medium native contracts support either authenticated Codex or
OpenAI-compatible HTTPS transport. Only safe configuration is persisted.
"""
from __future__ import annotations

import hashlib
import os
import re
from types import SimpleNamespace
from urllib.parse import urlsplit

from persona_bridge.v2d_backend import ACTORS, settings


def resolve(backend='codex', api_id=None, api_key_env=None, api_base_url_env=None,
            require_credentials=False, *, model=None, reasoning_effort=None):
    backend = backend or 'codex'
    # Preserve transport defaults while allowing an explicitly validated API actor.
    default_model, default_effort = ACTORS.get(backend, ACTORS['codex'])
    model = default_model if model is None else model
    effort = reasoning_effort or ('high' if model == 'deepseek-flash' else default_effort)
    args = SimpleNamespace(backend=backend, model=model,
                           reasoning_effort=effort, api_key_env=api_key_env,
                           api_base_url_env=api_base_url_env)
    result = settings(args, require_credentials=require_credentials)
    if result['backend'] == 'api':
        base = os.environ.get(result['api_base_url_env'], 'https://api.deepseek.com' if model == 'deepseek-flash' else 'https://api.openai.com/v1').rstrip('/')
        suffix = '/chat/completions' if result['api_protocol'] in ('chat_completions', 'deepseek_chat_completions') else '/responses'
        result['base_url'] = base
        result['endpoint'] = base + suffix
        result['endpoint_sha256'] = hashlib.sha256(result['endpoint'].encode()).hexdigest()
        if require_credentials:
            from astra_provider import api_configuration
            endpoint, _key = api_configuration(result['api_base_url_env'], result['api_key_env'], result['api_protocol'])
            if endpoint != result['endpoint']:
                raise ValueError('Provider endpoint configuration differs')
        default_id = 'api_' + urlsplit(base).hostname.replace('.', '_')
    elif result['backend'] == 'claude_code':
        default_id = 'claude_code'
    else:
        default_id = 'codex'
    label = api_id or default_id
    if not isinstance(label, str) or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', label) is None:
        raise ValueError('API archive label must contain only letters, numbers, dot, underscore or hyphen')
    result['api_id'] = label
    return result


def batch_flags(config):
    result = ['--api-id', config['api_id'], '--backend', config['backend'],
              '--model', config['model'], '--reasoning-effort', config['reasoning_effort']]
    if config['backend'] == 'api':
        result += ['--api-key-env', config['api_key_env'], '--api-base-url-env', config['api_base_url_env']]
    return result


def environment(config, base_env=None):
    """Return a child environment, never an artifact to serialize."""
    result = dict(os.environ if base_env is None else base_env)
    result['PRB_ASTRA_BACKEND'] = config['backend']
    result['PRB_V2D_MODEL'] = config['model']
    result['PRB_V2D_REASONING_EFFORT'] = config['reasoning_effort']
    if config['backend'] == 'claude_code':
        result['PRB_CLAUDE_BIN'] = config['claude_executable']
    if config['backend'] == 'api':
        result['PRB_ASTRA_API_KEY_ENV'] = config['api_key_env']
        result['PRB_ASTRA_API_BASE_URL_ENV'] = config['api_base_url_env']
        result[config['api_base_url_env']] = config['base_url']
        result['PRB_ASTRA_API_PROTOCOL'] = config['api_protocol']
        if 'max_completion_tokens' in config:
            result['PRB_ASTRA_API_MAX_COMPLETION_TOKENS'] = str(config['max_completion_tokens'])
    return result


def verify_current(config, *, require_credentials=False):
    """A frozen recipe cannot silently switch services, protocol or identity."""
    current = resolve(config['backend'], config['api_id'], config.get('api_key_env'),
                      config.get('api_base_url_env'), require_credentials,
                      model=config['model'], reasoning_effort=config['reasoning_effort'])
    if current != config:
        raise ValueError('Provider configuration changed since preparation')
    return current


def replace_batch_flags(command, config):
    """Change transport flags only, retaining the native case and action limits."""
    result = list(command)
    flags = batch_flags(config)
    for key, value in zip(flags[::2], flags[1::2]):
        count = result.count(key)
        if count > 1:
            raise ValueError('Duplicate provider command flag: ' + key)
        if count:
            index = result.index(key)
            if index + 1 >= len(result):
                raise ValueError('Missing provider command value: ' + key)
            result[index + 1] = value
        else:
            result.extend([key, value])
    return result
