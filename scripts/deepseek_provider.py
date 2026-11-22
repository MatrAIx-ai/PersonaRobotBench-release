"""DeepSeek native Chat request contract, separate from OpenAI wire fields.

Transport, bounded budgets, exact-byte retention, and action validation are
shared with astra_provider. Reasoning text is retained only as native evidence;
it is never interpreted as an action or proof of the requested effort.
"""
try:
    from .v2d_model_config import DEEPSEEK, validate_identity
except ImportError:
    from v2d_model_config import DEEPSEEK, validate_identity

# DeepSeek Chat API ceiling, verified 2026-11-15. Omitting max_tokens would
# instead select a smaller provider default (64K for high reasoning).
# https://api-docs.deepseek.com/api/create-chat-completion/
MAX_OUTPUT_TOKENS = 393216


def native_request(prompt, request, maximum):
    model, effort = validate_identity(request.get('expected_model'),
                                      request.get('expected_reasoning_effort'), 'api')
    if model != DEEPSEEK:
        raise ValueError('DeepSeek protocol requires deepseek-flash')
    if type(maximum) is not int or not 1 <= maximum <= MAX_OUTPUT_TOKENS:
        raise ValueError('DeepSeek completion tokens must be between 1 and 393216')
    if not isinstance(prompt, str) or 'json' not in prompt.lower():
        raise ValueError('DeepSeek JSON mode requires a JSON instruction')
    return {'model': model, 'reasoning_effort': effort,
            'thinking': {'type': 'enabled'},
            'messages': [{'role': 'user', 'content': prompt}],
            'response_format': {'type': 'json_object'},
            'max_tokens': maximum, 'stream': False}
