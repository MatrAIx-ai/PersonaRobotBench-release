"""Resolve unchanged private source files inside a relocated physical package.

Original provenance JSON is not rewritten. Never fall back to an original
absolute path, even when it happens to exist on the validation machine.
"""
from pathlib import Path
import hashlib
import json

def _map():
    root=Path(__file__).resolve().parents[1]
    file=root/'source_inputs/relocation.json'
    data=json.loads(file.read_text())
    assert data['schema']=='arctic_private_source_relocation_v1'
    return root,file,data

def resolve_source_path(original):
    root,_,data=_map()
    item=data['files'][str(original)]
    file=(root/item['relative_path']).resolve()
    assert file.is_relative_to(root) and file.is_file()
    assert hashlib.sha256(file.read_bytes()).hexdigest()==item['sha256']
    return file

def source_path_provenance():
    _,file,data=_map()
    return dict(relocation_map_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                mapped_files=len(data['files']),original_absolute_path_fallback=False,
                original_audit_and_processed_bytes_modified=False,
                scope='Path resolution only, not morphology or motion synthesis')
