"""Configurable local runtime for bounded component smoke runners.

Configuration contains paths and device selection only. Authentication stays in
the caller's environment and is never serialized into the runtime record.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import subprocess
import sys

LEGACY_ROOT = Path('/home/haichao/code/PersonaRobotBench')
WRAPPER_RELATIVE = Path('outputs/luna_half350/renderer_recovery/run_with_local_driver.sh')
DEPS_RELATIVE = Path('outputs/astra_pipeline_smoke_acb9a01_20261017/python_deps')


def executable(value, label):
    # Preserve a venv interpreter symlink: resolving it can bypass pyvenv.cfg.
    path = Path(value).expanduser().absolute()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f'{label} must name an existing executable file: {path}')
    return path


def optional_path(environ, variable, default, *, executable_file=False):
    value = environ.get(variable)
    if value is not None and value.strip().lower() in ('', 'none'):
        return None
    if value is None:
        if not default.exists():
            return None
        value = default
    if executable_file:
        return executable(value, variable)
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f'{variable} must name an existing directory: {path}')
    return path


@dataclass(frozen=True)
class Runtime:
    root: Path
    python: Path
    wrapper: Path | None
    deps: Path | None
    lock_path: Path
    gpu_index: int
    cuda_visible_devices: str

    def command(self, arguments):
        return ([str(self.wrapper)] if self.wrapper else []) + [str(self.python), *map(str, arguments)]

    def environment(self, job, environ=None):
        result = dict(os.environ if environ is None else environ)
        for key in ('PYTHONHOME', 'PYTHONPATH', 'VIRTUAL_ENV', 'CONDA_PREFIX', 'CONDA_DEFAULT_ENV'):
            result.pop(key, None)
        paths = ([str(self.deps)] if self.deps else []) + [str(Path(job).resolve())]
        result.update(PYTHONPATH=os.pathsep.join(paths), PYTHONDONTWRITEBYTECODE='1',
                      ISAAC_GPU_INDEX=str(self.gpu_index), CUDA_VISIBLE_DEVICES=self.cuda_visible_devices,
                      OMNI_KIT_ACCEPT_EULA='YES', ACCEPT_EULA='Y',
                      OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
        return result

    @contextmanager
    def lock(self):
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open('a') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            yield

    def record(self):
        result = {name: str(value) if isinstance(value, Path) else value
                  for name, value in vars(self).items()}
        result['process_thread_limits']={name:'1' for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')}
        return result


def resolve_runtime(repository, environ=None):
    environ = os.environ if environ is None else environ
    default_root = LEGACY_ROOT if LEGACY_ROOT.is_dir() else Path(repository)
    root = Path(environ.get('PRB_RUNTIME_ROOT', default_root)).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f'PRB_RUNTIME_ROOT must name an existing directory: {root}')
    installed = root / '.venv-isaac6-v2d/bin/python'
    python = executable(environ.get('PRB_ISAAC_PYTHON', installed if installed.is_file() else sys.executable), 'PRB_ISAAC_PYTHON')
    wrapper = optional_path(environ, 'PRB_ISAAC_WRAPPER', root / WRAPPER_RELATIVE, executable_file=True)
    deps = optional_path(environ, 'PRB_RUNTIME_DEPS', root / DEPS_RELATIVE)
    lock = Path(environ.get('PRB_ISAAC_LOCK', root / 'outputs/scale100/isaac_queue.lock')).expanduser().resolve()
    if lock.exists() and not lock.is_file():
        raise ValueError(f'PRB_ISAAC_LOCK must name a file: {lock}')
    if lock.parent.exists() and not lock.parent.is_dir():
        raise ValueError(f'PRB_ISAAC_LOCK parent must be a directory: {lock.parent}')
    try:
        gpu = int(environ.get('PRB_GPU_INDEX', '0'))
    except ValueError as exc:
        raise ValueError('PRB_GPU_INDEX must be a nonnegative integer') from exc
    if gpu < 0:
        raise ValueError('PRB_GPU_INDEX must be a nonnegative integer')
    cuda = environ.get('PRB_CUDA_VISIBLE_DEVICES', str(gpu))
    if not cuda.strip():
        raise ValueError('PRB_CUDA_VISIBLE_DEVICES cannot be empty')
    return Runtime(root, python, wrapper, deps, lock, gpu, cuda)


def source_state(repository):
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repository, text=True).strip()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=normal'], cwd=repository))
    return dict(commit=commit, working_tree_dirty=dirty,
                identity='Exact per-file hashes are authoritative; Git state describes launch time.')
