"""Packaging and deployment files: declared dependencies, docker-compose and the Dockerfile."""

import ast
import importlib.metadata
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from fewshot import api
from fewshot.server_settings import ServerSettings
from tests.conftest import served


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


# ---- the web UI in a wheel -------------------------------------------------
def test_ui_dir_prefers_the_ui_packed_into_a_wheel(tmp_path, monkeypatch):
    """The server serves fewshot/web when a wheel carries it, else web/dist beside the package."""
    package = tmp_path / "site" / "fewshot"
    package.mkdir(parents=True)
    monkeypatch.setattr(api, "__file__", str(package / "api.py"))
    assert api.ui_dir() == tmp_path / "site" / "web" / "dist"
    (package / "web").mkdir()
    assert api.ui_dir() == tmp_path / "site" / "web" / "dist"  # an empty folder isn't a UI
    (package / "web" / "index.html").write_text("<html/>")
    assert api.ui_dir() == package / "web"


def test_serve_warns_when_there_is_no_ui(tmp_path, monkeypatch):
    """`fewshot serve` without a built UI says so, and how to build it; with one, it doesn't."""
    monkeypatch.setattr(api, "ui_dir", lambda: tmp_path / "dist")
    r = served(monkeypatch)[0]
    assert "No web UI to serve: none is built, so only the API is (docs at /docs)" in r.output
    assert "cd web && npm ci && npm run build" in r.output
    (tmp_path / "dist" / "assets").mkdir(parents=True)
    (tmp_path / "dist" / "index.html").write_text("<html/>")
    assert "web UI" not in served(monkeypatch)[0].output


def _wheel_files(src, out):
    """The names in the wheel ``pip wheel`` builds from the source tree ``src``."""
    subprocess.run([sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "--no-build-isolation",
                    "-w", str(out), str(src)], check=True, capture_output=True)
    (wheel,) = out.glob("fewshot-*.whl")
    with zipfile.ZipFile(wheel) as z:
        names = set(z.namelist())
    wheel.unlink()
    return names


def test_the_dev_extra_declares_what_the_wheel_test_builds_with():
    """The wheel test builds without isolation, with the installed setuptools, so the dev extra
    declares it (torch happens to pull it in today, but needn't)."""
    tomllib = pytest.importorskip("tomllib")
    root = Path(__file__).resolve().parent.parent
    pyproject = tomllib.loads((root / "pyproject.toml").read_text())
    assert pyproject["build-system"]["build-backend"].startswith("setuptools")
    assert [d for d in pyproject["project"]["optional-dependencies"]["dev"] if d.startswith("setuptools")]


def test_a_wheel_carries_the_built_ui_and_py_typed(tmp_path):
    """A wheel built after the UI carries web/dist as fewshot/web, so a non-editable install serves
    it; built without one (or again after it is gone), it has none. Either way it has py.typed,
    since the package and its client have type annotations, and the license."""
    root = Path(__file__).resolve().parent.parent
    src = tmp_path / "src"
    src.mkdir()
    for name in ("pyproject.toml", "setup.py", "MANIFEST.in", "README.md", "LICENSE"):
        shutil.copy(root / name, src / name)
    shutil.copytree(root / "fewshot", src / "fewshot", ignore=shutil.ignore_patterns("__pycache__", "web"))
    (src / "web" / "dist" / "assets").mkdir(parents=True)
    (src / "web" / "dist" / "index.html").write_text("<html/>")
    (src / "web" / "dist" / "assets" / "app.js").write_text("")
    names = _wheel_files(src, tmp_path / "out")
    assert {"fewshot/py.typed", "fewshot/api.py", "fewshot/web/index.html", "fewshot/web/assets/app.js"} <= names
    assert "fewshot-0.1.0.dist-info/licenses/LICENSE" in names
    shutil.rmtree(src / "web")
    names = _wheel_files(src, tmp_path / "out")  # the same build folder, as setuptools reuses it
    assert "fewshot/py.typed" in names
    assert not [n for n in names if n.startswith("fewshot/web/")]


# ---- docker-compose and the deployment docs --------------------------------
def test_compose_passes_on_every_documented_server_setting():
    """docker-compose.yml passes on each setting docs/deploying.md lists, empty when unset, which
    the server reads as its default (FEWSHOT_ALLOW_NO_TOKEN aside: compose requires a token)."""
    root = Path(__file__).resolve().parent.parent
    documented = re.findall(r"^\| `(FEWSHOT_[A-Z_]+)` \|", (root / "docs" / "deploying.md").read_text(), re.M)
    assert len(documented) == 10
    compose = (root / "docker-compose.yml").read_text()
    for var in set(documented) - {"FEWSHOT_TOKEN", "FEWSHOT_ALLOW_NO_TOKEN"}:
        assert re.search(rf"^      {var}: \$\{{{var}:-\}}", compose, re.M), var
    assert "FEWSHOT_TOKEN: ${FEWSHOT_TOKEN:?" in compose
    assert "      FEWSHOT_HOME" not in compose  # the image sets it to /data
    assert ServerSettings.from_env(dict.fromkeys(documented, ""), host="0.0.0.0") == ServerSettings.from_env(
        {}, host="0.0.0.0")


def test_nginx_sample_passes_the_port_on():
    """The nginx sample sends the browser's Host with its port ($http_host; $host drops it), which
    the cross-site check compares with the Origin, as its refusal says."""
    root = Path(__file__).resolve().parent.parent
    sample = (root / "docs" / "deploying.md").read_text().split("```nginx", 1)[1].split("```", 1)[0]
    assert re.findall(r"proxy_set_header Host (\S+);", sample) == ["$http_host"]
    assert "proxy_http_version 1.1;" in sample  # else nginx buffers a chunked upload despite request buffering off
    assert "nginx: proxy_set_header Host $http_host" in (root / "fewshot" / "guard.py").read_text()
