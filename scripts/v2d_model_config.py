"""Explicit planner identities. Saved evidence never depends on current env."""
import os

ASTRA = 'gpt-6-astra'
DEEPSEEK = 'deepseek-flash'
DEEPSEEK_PROTOCOL = 'deepseek_chat_completions'


def validate_identity(model, effort, backend=None, *, v2d=False):
    supported = ((model == ASTRA and effort in (('medium',) if v2d else ('medium', 'ultra')))
                 or (model == DEEPSEEK and effort in ('low', 'high', 'max')))
    if not supported:
        raise ValueError('Unsupported planner model/reasoning effort')
    if model == DEEPSEEK and backend not in (None, 'api'):
        raise ValueError('deepseek-flash requires the API backend')
    if model == ASTRA and backend == 'api' and effort != 'medium':
        raise ValueError('Astra API requires medium reasoning')
    return model, effort


def selected_identity():
    model = os.environ.get('PRB_V2D_MODEL', ASTRA)
    effort = os.environ.get('PRB_V2D_REASONING_EFFORT', 'high' if model == DEEPSEEK else 'medium')
    return validate_identity(model, effort, os.environ.get('PRB_ASTRA_BACKEND', 'codex'), v2d=True)


def request_identity(request):
    return validate_identity(request.get('expected_model', ASTRA),
                             request.get('expected_reasoning_effort', 'medium'))
