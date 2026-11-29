"""Packs the built web UI into the wheel. pyproject.toml holds the rest of the project's metadata.

When web/dist has been built (``npm run build`` in web/), a wheel carries it as ``fewshot/web``, so
``pip install .`` serves the UI. An editable install serves web/dist from the checkout instead.
"""

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

DIST = Path(__file__).resolve().parent / "web" / "dist"


class BuildPyWithUI(build_py):
    """build_py, then a copy of web/dist (if built) into the package as fewshot/web."""

    def run(self) -> None:
        super().run()
        target = Path(self.build_lib) / "fewshot" / "web"
        shutil.rmtree(target, ignore_errors=True)  # a build directory can be reused
        if not self.editable_mode and (DIST / "index.html").is_file():
            shutil.copytree(DIST, target)


setup(cmdclass={"build_py": BuildPyWithUI})
