"""Byte-preserving Linux path aliases for frozen V2D producer processes.

Bubblewrap creates aliases only in the child mount namespace. JSON, USD, Python
sources and SHA-256 bindings are not rewritten. This is a portability layer,
not a security sandbox or a new execution qualification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

LEGACY = Path('/home/haichao/code')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    path = Path(path).resolve(strict=True)
    data = json.loads(path.read_text())
    if data.get('schema') != 'v2d.path_map/1' or not isinstance(data.get('mounts'), list):
        raise ValueError('Expected v2d.path_map/1 with a mounts list')
    mounts = []
    seen = set()
    for row in data['mounts']:
        source = Path(row['source'])
        if not source.is_absolute() or '..' in source.parts or not source.is_relative_to(LEGACY):
            raise ValueError('Legacy aliases must be inside ' + str(LEGACY))
        if str(source) in seen:
            raise ValueError('Duplicate source alias: ' + str(source))
        seen.add(str(source))
        target = Path(row['target']).expanduser()
        target = (path.parent / target if not target.is_absolute() else target).resolve(strict=True)
        expected = row.get('sha256')
        if target.is_file():
            if not isinstance(expected, str) or sha(target) != expected:
                raise ValueError('Missing/mismatched file SHA-256: ' + str(source))
        elif not target.is_dir():
            raise ValueError('Alias is not a regular file or directory: ' + str(source))
        if row.get('commit'):
            actual = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=target, text=True).strip()
            if actual != row['commit']:
                raise ValueError('Producer commit mismatch: ' + str(source))
            if subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=target, text=True):
                raise ValueError('Frozen producer has tracked modifications: ' + str(source))
        # Directory inventories are optional; native hash guards still verify
        # every bound file on use, including when directory aliases are supplied.
        for relative, expected_hash in row.get('files_sha256', {}).items():
            member = Path(relative)
            if member.is_absolute() or '..' in member.parts:
                raise ValueError('Inventory path escapes its mapped directory')
            candidate = (target / member).resolve(strict=True)
            if not candidate.is_relative_to(target) or sha(candidate) != expected_hash:
                raise ValueError('Mapped directory inventory mismatch: ' + relative)
        mounts.append(dict(source=str(source), target=str(target),
                           sha256=expected, commit=row.get('commit')))
    return sorted(mounts, key=lambda r: (len(Path(r['source']).parts), r['source']))


def without_option(arguments, flag):
    result = list(arguments)
    matches = [i for i, item in enumerate(result) if item == flag or item.startswith(flag + '=')]
    if len(matches) != 1:
        raise ValueError('Specify ' + flag + ' exactly once')
    index = matches[0]
    if '=' in result[index]:
        del result[index]
    else:
        if index + 1 == len(result):
            raise ValueError('Missing option value: ' + flag)
        del result[index:index + 2]
    return result


def option(arguments, flag):
    for index, item in enumerate(arguments):
        if item.startswith(flag + '='):
            return item.split('=', 1)[1]
        if item == flag:
            if index + 1 == len(arguments):
                raise ValueError('Missing option value: ' + flag)
            return arguments[index + 1]
    return None


def replace_option(arguments, flag, value):
    result = list(arguments)
    for index, item in enumerate(result):
        if item.startswith(flag + '='):
            result[index] = flag + '=' + str(value)
            return result
        if item == flag:
            result[index + 1] = str(value)
            return result
    return result


def namespace_command(repo, arguments, mounts, entry_alias):
    binary = shutil.which('bwrap')
    if binary is None:
        raise RuntimeError('Install bubblewrap on Linux (Ubuntu: sudo apt install bubblewrap); no model was launched')
    repo = Path(repo).resolve(strict=True)
    home = Path.home().resolve(strict=True)
    command = [binary, '--die-with-parent', '--new-session', '--ro-bind', '/', '/',
               '--dev-bind', '/dev', '/dev', '--proc', '/proc', '--tmpfs', '/tmp',
               '--tmpfs', '/home']
    if home == LEGACY.parent:
        # Preserve login/config files without exposing the original code root.
        command += ['--dir', str(home)]
        for child in sorted(home.iterdir()):
            if child.name != LEGACY.name:
                command += ['--bind', str(child), str(child)]
    elif home.is_relative_to('/home'):
        command += ['--bind', str(home), str(home)]
    command += ['--dir', str(LEGACY)]
    for row in mounts:
        command += ['--ro-bind', row['target'], row['source']]
    # A worktree's .git file can refer to a common Git directory outside its
    # checkout. Mount metadata only; do not alter the worktree or its identity.
    git_roots = [repo] + [Path(m['target']) for m in mounts if Path(m['target']).is_dir() and m.get('commit')]
    git_metadata = set()
    for root in git_roots:
        result = subprocess.run(['git', 'rev-parse', '--path-format=absolute', '--git-common-dir'],
                                cwd=root, capture_output=True, text=True)
        if result.returncode == 0:
            common = Path(result.stdout.strip())
            if common.is_relative_to(LEGACY) and common not in git_metadata:
                command += ['--ro-bind', str(common), str(common)]
                git_metadata.add(common)
    args = list(arguments)
    for flag, writable in [('--out', True), ('--batch', False), ('--manifest', False)]:
        value = option(args, flag)
        if value:
            original = Path(value).expanduser().absolute()
            if writable:
                original.parent.mkdir(parents=True, exist_ok=True)
            parent = original.parent.resolve(strict=True)
            command += ['--bind' if writable else '--ro-bind', str(parent), str(parent)]
            args = replace_option(args, flag, str(parent / original.name))
    # A system interpreter starts the dispatcher. The mapped native runtime
    # remains selected by its original recipe or explicit --runtime-root.
    bootstrap = shutil.which('python3', path='/usr/bin:/bin')
    if bootstrap is None:
        raise RuntimeError('A system Python 3 is required for the portable dispatcher')
    command += ['--ro-bind', str(repo), str(entry_alias), '--chdir', str(entry_alias), '--setenv', 'PRB_PATH_MAP_ACTIVE', '1',
                '--setenv', 'PYTHONDONTWRITEBYTECODE', '1', '--', bootstrap,
                str(Path(entry_alias)/'scripts/v2d_official.py'), *args]
    return command


def launch(repo, arguments, map_path):
    if os.environ.get('PRB_PATH_MAP_ACTIVE'):
        raise ValueError('Nested path-map launch is not supported')
    mounts = load(map_path)
    args = without_option(arguments, '--path-map')
    # A stable namespace-only spelling is needed when a later score command
    # validates code paths recorded by an earlier run. The host directories
    # stay empty: the checkout is mounted into the child only.
    parent=Path('/tmp/prb_v2d_entry')
    parent.mkdir(mode=0o700,exist_ok=True)
    if parent.is_symlink() or parent.stat().st_uid!=os.getuid():
        raise ValueError('Portable entry alias must be owned by the current user')
    alias=parent/'repo';alias.mkdir(mode=0o700,exist_ok=True)
    if alias.is_symlink() or alias.stat().st_uid!=os.getuid() or any(alias.iterdir()):
        raise ValueError('Portable entry alias must be an empty owned directory')
    command = namespace_command(repo, args, mounts, alias)
    result = subprocess.run(command)
    out = option(args, '--out')
    if out and Path(out).is_dir():
        receipt = dict(schema='v2d.path_mapping_receipt/1', mounts=mounts,
                       path_map_sha256=sha(map_path), original_file_bytes_modified=False,
                       source_hash_guards_preserved=True, returncode=result.returncode,
                       scope='Linux process-local filesystem aliases; not model or scene qualification')
        target = Path(out) / 'path_mapping_receipt.json'
        if not target.exists():
            target.write_text(json.dumps(receipt, indent=2) + '\n')
    return result.returncode


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(dict(status='VALIDATED', mounts=load(a.check), new_model_calls=0), indent=2))
