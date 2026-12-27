"""Setuptools build hooks that strip macOS AppleDouble files from wheel artifacts."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
from setuptools.command.build_py import build_py as _build_py

os.environ.setdefault("COPYFILE_DISABLE", "1")


def _purge_appledouble(root: str | Path) -> None:
    base = Path(root)
    if not base.exists():
        return
    for p in list(base.rglob("._*")):
        if p.is_file() or p.is_symlink():
            p.unlink(missing_ok=True)


class _CleanBuildPy(_build_py):
    def run(self) -> None:
        super().run()
        _purge_appledouble(self.build_lib)


class _CleanBdistWheel(_bdist_wheel):
    def finalize_options(self) -> None:
        if self.bdist_dir is None:
            self.bdist_dir = tempfile.mkdtemp(prefix="mlx_wheel_stage_")
        super().finalize_options()

    def write_wheelfile(self, wheelfile_base: str, generator: str = "") -> None:
        if generator:
            super().write_wheelfile(wheelfile_base, generator)
        else:
            super().write_wheelfile(wheelfile_base)
        _purge_appledouble(self.bdist_dir)


setup(cmdclass={"build_py": _CleanBuildPy, "bdist_wheel": _CleanBdistWheel})
