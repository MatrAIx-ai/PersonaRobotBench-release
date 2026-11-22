"""Package the CPU interfaces without changing main's repository-relative catalog.

persona_bridge imports scripts.task_registry and reads <task>/config JSON beside
its package. Preserve those paths in installed distributions, but include only
the two authored catalog JSON files per registered task, never simulator assets,
task runners, generated results, or local data. The same allowlist builds sdists.
"""
from pathlib import Path
import runpy

from setuptools import find_packages, setup
from setuptools.command.build_py import build_py


ROOT = Path(__file__).resolve().parent
TASK_FOLDERS = sorted({row[2] for row in runpy.run_path(
    str(ROOT / "scripts/task_registry.py"))["ALL_TASKS"]})


class PublicModulesOnly(build_py):
    def find_package_modules(self, package, package_dir):
        modules = super().find_package_modules(package, package_dir)
        if package == "scripts":
            return [item for item in modules if item[1] in {"__init__", "task_registry"}]
        if package in TASK_FOLDERS:
            return []
        return modules


setup(
    packages=find_packages(include=["persona_robot_bench*", "v2d_workflow*", "persona_bridge*"])
    + ["scripts"] + TASK_FOLDERS,
    package_data={
        "persona_bridge": ["instruction.schema.json"],
        **{folder: ["config/task.json", "config/personas.json"] for folder in TASK_FOLDERS},
    },
    cmdclass={"build_py": PublicModulesOnly},
)
