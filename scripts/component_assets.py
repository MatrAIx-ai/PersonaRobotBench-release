"""Resolve externally supplied robot assets before starting simulation/inference."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HAND_ASSET = Path('data/isaac/autsl_signer0_sample25_native6_full/converted_assets/right/right_sharpa_wave/right_sharpa_wave.usda')


def resolve_hand_asset(value=None, *, root=ROOT, environ=None):
    environment = os.environ if environ is None else environ
    supplied = value or environment.get('PERSONA_SHARPA_USD')
    path = Path(supplied).expanduser() if supplied else Path(root) / DEFAULT_HAND_ASSET
    path = path.resolve()
    if not path.is_file() or path.suffix.lower() not in ('.usd', '.usda', '.usdc'):
        raise FileNotFoundError(
            f'Converted right Sharpa Wave USD unavailable: {path}. '
            'Provide --hand-asset or PERSONA_SHARPA_USD, keeping its payloads and '
            'textures beside it. See docs/component_assets.md.')
    return path
