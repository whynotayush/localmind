# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Setuptools/Cython build configuration for compiled native LocalMind extensions."""

from __future__ import annotations

from pathlib import Path

from Cython.Build import cythonize
from setuptools import Extension, find_packages, setup

SRC_ROOT = Path(__file__).resolve().parent / "src"
PACKAGE_ROOT = SRC_ROOT / "localmind"

# Package markers, ASGI entrypoint launcher, and Pydantic BaseSettings declarations stay .py
# so Python package discovery, uvicorn startup, and Pydantic method introspection work cleanly.
_SKIP_FILENAMES = {"__init__.py", "main.py"}
_SKIP_RELPATHS = {"core/config.py"}


def discover_extensions() -> list[Extension]:
    extensions: list[Extension] = []
    for py_file in sorted(PACKAGE_ROOT.rglob("*.py")):
        rel_posix = py_file.relative_to(PACKAGE_ROOT).as_posix()
        if py_file.name in _SKIP_FILENAMES or rel_posix in _SKIP_RELPATHS:
            continue
        rel_parts = py_file.relative_to(SRC_ROOT).with_suffix("").parts
        module_name = ".".join(rel_parts)
        extensions.append(Extension(module_name, [str(py_file)]))
    return extensions


setup(
    name="localmind-protected",
    version="0.1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    ext_modules=cythonize(
        discover_extensions(),
        compiler_directives={
            "language_level": "3",
            "annotation_typing": False,
            "binding": True,
        },
        nthreads=0,
    ),
    zip_safe=False,
)
