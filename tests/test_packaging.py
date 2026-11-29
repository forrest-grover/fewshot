"""Packaging and deployment files: declared dependencies, docker-compose and the Dockerfile."""

import ast
import importlib.metadata
import os
import re
import sys
from pathlib import Path

import pytest


def test_rich_is_a_declared_dependency():
    """The CLI's progress bars need rich, so it is a dependency."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "pyproject.toml"), encoding="utf-8") as f:
        assert '"rich"' in f.read()


def test_scripts_import_only_declared_packages():
    """What scripts/ import is the standard library or a declared dependency (the dev extra counts)."""
    tomllib = pytest.importorskip("tomllib")
    root = Path(__file__).resolve().parent.parent
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    declared = {re.sub(r"[-_.]+", "-", re.split(r"[\[<>=!~; ]", d, maxsplit=1)[0]).lower()
                for d in project["dependencies"] + project["optional-dependencies"]["dev"]}
    providers = importlib.metadata.packages_distributions()
    for script in (root / "scripts").glob("*.py"):
        for node in ast.walk(ast.parse(script.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                [node.module] if isinstance(node, ast.ImportFrom) and node.module and not node.level else [])
            for top in {n.split(".")[0] for n in names} - set(sys.stdlib_module_names) - {"fewshot"}:
                dists = {re.sub(r"[-_.]+", "-", d).lower() for d in providers.get(top, [top])}
                assert dists & declared, f"{script.name} imports {top}, which pyproject.toml doesn't declare"


def test_compose_publishes_on_this_machine_and_images_are_pinned():
    """docker-compose.yml publishes the port on 127.0.0.1 only (a reverse proxy faces the network),
    and the Dockerfile's base images name their Debian release."""
    root = Path(__file__).resolve().parent.parent
    compose = (root / "docker-compose.yml").read_text()
    assert 'ports: ["127.0.0.1:8000:8000"]' in compose
    bases = [line.split()[1] for line in (root / "Dockerfile").read_text().splitlines() if line.startswith("FROM ")]
    assert bases == ["node:22-bookworm-slim", "python:3.12-slim-bookworm"]


def test_compose_runs_the_server_locked_down():
    """docker-compose.yml runs the container read-only (the server writes to its volumes and /tmp
    only), without capabilities or a way to gain privileges; CI runs the image the same way."""
    root = Path(__file__).resolve().parent.parent
    compose = (root / "docker-compose.yml").read_text()
    for line in ("read_only: true", 'tmpfs: ["/tmp:size=2g,mode=1777"]', "cap_drop: [ALL]",
                 'security_opt: ["no-new-privileges:true"]'):
        assert f"    {line}\n" in compose, line
    ci = (root / ".github" / "workflows" / "ci.yml").read_text()
    assert "--read-only --tmpfs /tmp:size=2g,mode=1777 --cap-drop ALL --security-opt no-new-privileges:true" in ci


def test_constraints_pin_every_dependency():
    """constraints.txt pins each dependency pyproject.toml declares (extras too) to one exact version,
    without local labels (so the CPU and CUDA builds of torch both match) or CUDA-only packages;
    CI and the Dockerfile install with it."""
    tomllib = pytest.importorskip("tomllib")
    root = Path(__file__).resolve().parent.parent
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    declared = project["dependencies"] + [d for extra in project["optional-dependencies"].values() for d in extra]
    pins = {}
    for line in (root / "constraints.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            name, version = line.split("==")
            assert re.fullmatch(r"[0-9][0-9a-z.]*", version), line
            pins[name] = version
    assert not [n for n in pins if re.fullmatch(r"nvidia-.*|cuda-.*|triton", n)]
    for dep in declared:
        name = re.split(r"[\[<>=!~; ]", dep, maxsplit=1)[0]
        assert re.sub(r"[-_.]+", "-", name).lower() in pins, dep
    assert "-c constraints.txt" in (root / "Dockerfile").read_text()
    assert "-c constraints.txt" in (root / ".github" / "workflows" / "ci.yml").read_text()


def test_tokens_in_workflows_and_docs_would_be_accepted():
    """Every token set literally in CI, compose or the README and docs passes the server's strength rule
    (a weak one makes the server refuse to start, as the Docker CI probe once did)."""
    from fewshot.server_settings import token_problem  # pylint: disable=import-outside-toplevel

    root = Path(__file__).resolve().parent.parent
    files = [*root.glob(".github/workflows/*.yml"), root / "docker-compose.yml", root / "README.md",
             *root.glob("docs/*.md")]
    found = [(f.name, m) for f in files
             for m in re.findall(r"FEWSHOT_TOKEN=([^\s\"'$`)]+)", f.read_text())]
    for name, token in found:
        assert token_problem(token) is None, f"{name} sets FEWSHOT_TOKEN={token}, which the server refuses"


# What a test module touching the store's file-system guarantees mentions.
POSIX_FS = re.compile(r"\bfsutil\b|os\.fsync|os\.link|\bflock\b|\bfile_lock\b|\bdir_lock\b|st_nlink|multiprocessing"
                      r"|os\.replace|os\.rename")


def test_modules_testing_locks_syncs_and_links_run_on_macos():
    """A test module using locks, fsync, atomic renames, hard links or other processes carries the
    posix_fs marker, which the macOS CI job selects (instead of a list of files to keep up to date)."""
    root = Path(__file__).resolve().parent
    marked = {p.name for p in root.glob("test_*.py") if "pytestmark = pytest.mark.posix_fs" in p.read_text()}
    touching = {p.name for p in root.glob("test_*.py")
                if POSIX_FS.search(p.read_text()) and p.name != Path(__file__).name}
    assert touching <= marked, sorted(touching - marked)
    assert {"test_locking.py", "test_durability.py", "test_store.py"} <= marked
    ci = (root.parent / ".github" / "workflows" / "ci.yml").read_text()
    assert "pytest -q -m posix_fs" in ci
