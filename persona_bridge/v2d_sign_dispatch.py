"""Trusted explicit sign adapters; default native dispatch stays unchanged."""
import importlib
from pathlib import Path
import sys

TREE211 = 'tree211_source_manual_v1'
SISTER201 = 'sister201_source_manual_v1'
CRY = 'cry_native_task_equivalence_v1'
TRUSTED = {
    'bed389_source_task_equivalence_v1': ('sign_bed389_equivalence', 'components_sign_bed389_astra_run.py'),
    'bed386_qualified_placement_v1': ('sign_bed386_qualification', 'components_sign_bed386_astra_run.py'),
    'released_sign_task_equivalence_v1': ('sign_source_equivalence', 'components_sign_source_equivalence_run.py'),
    CRY: ('sign_cry_qualification', 'components_sign_cry_astra_run.py'),
    TREE211: ('sign_tree211_qualification', 'components_sign_tree211_astra_run.py'),
    SISTER201: ('sign_sister201_qualification', 'components_sign_sister201_astra_run.py'),
}


def adapter(contract, root):
    option = contract.get('native_adapter')
    if option is None:
        return None
    if not isinstance(option, dict) or option.get('id') not in TRUSTED:
        raise ValueError('Unknown trusted native sign adapter')
    sys.path.insert(0, str(Path(root) / 'scripts'))
    selected = option['id']
    importlib.import_module(TRUSTED[selected][0]).validate_qualification(contract, root)
    return selected


def runner_path(contract, root):
    selected = adapter(contract, root)
    name = TRUSTED[selected][1] if selected else 'components_sign_humanoid_run.py'
    return Path(root) / 'scripts' / name


def preparation(contract, root):
    path = runner_path(contract, root)
    sys.path.insert(0, str(path.parent))
    module = importlib.import_module(path.stem)
    return module.prepare, module.verify
