"""A startup profile left in the shell fails no unit test that drives worker setup."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from collections.abc import Collection
from pathlib import Path

from infra.constants import _STARTUP_PROFILES, ENV_STARTUP_PROFILE

ROOT = Path(__file__).resolve().parents[2]
HARNESS = ROOT / "e2e_test"
# The folders CI runs with no conftest.
UNIT_TEST_FOLDERS = ("infra", "fixtures")
READER = "get_startup_profile"
FIXTURE = "infra.no_startup_profile.no_startup_profile"


def _called(call: ast.Call) -> str | None:
    """The bare name of a call: `read()` and `module.read()` both give `read`."""
    return getattr(call.func, "attr", getattr(call.func, "id", None))


def _names_reader(node: ast.AST, names: Collection[str] = (READER,)) -> bool:
    """Whether `node` names one of `names`, the reader alone unless told: an
    import of it under any name, the bare name or an attribute. No call is
    asked: code that binds the reader under another name or hands it on reads
    through it all the same."""
    return any(
        n.name.rpartition(".")[2] in names
        if isinstance(n, ast.alias)
        else getattr(n, "attr", getattr(n, "id", None)) in names
        for n in ast.walk(node)
    )


def _package(name: str) -> str:
    """The package of a module: `infra` for `infra.worker` and for `infra.__init__`."""
    return name.rpartition(".")[0]


def _source(name: str, node: ast.ImportFrom) -> str:
    """The module a `from` statement of module `name` names: `.worker` is `infra.worker`."""
    if not node.level:
        return node.module or ""
    package = _package(name).split(".")
    return ".".join([*package[: len(package) - node.level + 1], *filter(None, [node.module])])


def _imports(name: str, tree: ast.Module) -> set[str]:
    """Every dotted name module `name` imports: by a statement, absolute or
    relative, or by a call of `import_module` or `importorskip`."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            source = _source(name, node)
            names.add(source)
            names.update(f"{source}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Call) and _called(node) in ("import_module", "importorskip"):
            names.update(
                arg.value
                for arg in node.args[:1]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
            )
    return names


def _binds_fixture(name: str, tree: ast.Module) -> bool:
    """Whether module `name` imports the fixture by a statement of its own body,
    where it holds for every test of the file. An import inside a function or
    under `if TYPE_CHECKING` binds nothing a session sees, and one in a class
    body holds for that class alone."""
    return any(
        isinstance(node, ast.ImportFrom)
        and any(f"{_source(name, node)}.{alias.name}" == FIXTURE for alias in node.names)
        for node in tree.body
    )


def _without_fixture(sources: dict[str, str]) -> list[str]:
    """The test modules of `sources` (dotted name to source text) that reach a
    profile reader and do not import the fixture by a statement of their body.

    A reader is a module that names `get_startup_profile`, of the module that
    defines it each top-level function that names it, and each name the
    `__init__` of a package imports from one of those. A test module reaches
    one by naming `get_startup_profile` or one of those functions itself, as
    an attribute of their module or behind a star import of it too, or by
    importing a reader: by a statement, a star import of a module too, or by
    a call of `import_module` or `importorskip`.

    Not followed, so a file that reaches a reader only so is not found: code
    that reads the environment and names no reader; in the defining module a
    method, an `async` function, and a function that reaches the reader
    through another; a module that names no `get_startup_profile` itself,
    though it calls one of those functions or imports a reader; an
    attribute of a package (`import infra`, then `infra.Worker`); a star
    import of a package or in one; a name a second package hands on or a
    package answers by `__getattr__`; a module named by a computed value, a
    keyword, a relative name handed to `import_module`, `__import__`, a path
    or a plugin name; a reader outside these folders or in a test module. A
    read at import, or in a fixture of a wider scope, is one this fixture
    cannot undo: the search does not look for it.
    """
    modules = {name: ast.parse(source) for name, source in sources.items()}
    tests = {name for name in modules if name.rpartition(".")[2].startswith("test_")}
    readers: set[str] = set()
    # What reads by its own name: the reader, and each function of its module
    # that names it. A test file may reach one with no import that names it:
    # by an attribute of that module, or behind a star import of it.
    reading = {READER}
    for name in modules.keys() - tests:
        tree = modules[name]
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        if any(function.name == READER for function in functions):
            # Nearly every file imports a constant from the module that defines
            # the reader: of that module only the functions that read count.
            reading |= {function.name for function in functions if _names_reader(function)}
            readers.update(f"{name}.{function}" for function in reading)
        elif _names_reader(tree):
            readers.add(name)
    assert readers, "no module reads the startup profile: this search is broken"
    # A package hands on what its modules define: `from infra import Worker`
    # names the reader `infra.worker` as surely as `from infra.worker import Worker`.
    readers |= {
        f"{_package(name)}.{alias.asname or alias.name}"
        for name in modules.keys() - tests
        if name.rpartition(".")[2] == "__init__"
        for node in modules[name].body
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if {_source(name, node), f"{_source(name, node)}.{alias.name}"} & readers
    }
    return sorted(
        name
        for name, tree in modules.items()
        if name in tests
        and (_names_reader(tree, reading) or _imports(name, tree) & readers)
        and not _binds_fixture(name, tree)
    )


def test_a_profile_left_in_the_shell_fails_no_setup_test() -> None:
    """A real session, as CI starts it, over a file that drives worker setup."""
    env = dict(os.environ)
    env[ENV_STARTUP_PROFILE] = next(iter(_STARTUP_PROFILES))
    env["PYTHONPATH"] = "e2e_test"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--noconftest",
            "-p",
            "no:cacheprovider",
            "e2e_test/infra/test_startup_timeout.py",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_a_file_that_imports_a_profile_reader_holds_the_fixture() -> None:
    """No list is kept here: the readers and the files that import one are found."""
    missing = _without_fixture(
        {
            ".".join(path.relative_to(HARNESS).with_suffix("").parts): path.read_text()
            for folder in UNIT_TEST_FOLDERS
            for path in sorted((HARNESS / folder).rglob("*.py"))
        }
    )
    assert not missing, f"import no_startup_profile from infra.no_startup_profile in {missing}"


def test_a_reader_is_found_by_each_way_a_file_imports_it() -> None:
    """The search itself, over a made-up harness: three readers, one that calls
    the reader under another name and one that hands it on, one package, and
    beside the reader a function that reads and one that reads nothing."""
    fixture = "from infra.no_startup_profile import no_startup_profile  # noqa: F401\n"
    harness = {
        "infra.constants": f"def {READER}(): ...\n\ndef bound():\n    return {READER}()\n"
        "\ndef plain(): ...\n",
        "infra.worker": f"from infra.constants import {READER}\n\ndef start():\n    {READER}()\n",
        "infra.gateway": "def launch(): ...\n",
        "infra.pool": f"from infra.constants import {READER} as read\n\ndef fill():\n    read()\n",
        "infra.fleet": f"from infra import constants\n\ndef grow(read=constants.{READER}): ...\n",
        "infra.__init__": "from .gateway import launch\nfrom .worker import start\n",
        # CI runs these folders with no conftest: one holds the fixture for no file.
        "infra.conftest": fixture,
        "infra.test_by_alias": "from infra.pool import fill\n",
        "infra.test_by_a_value_handed_on": "from infra.fleet import grow\n",
        "infra.test_by_module": "from infra.worker import start\n",
        "infra.test_by_module_attribute": "import infra.worker\n\ninfra.worker.start()\n",
        "infra.test_by_star": "from infra.worker import *\n",
        "infra.test_by_package": "from infra import start\n",
        "infra.test_by_relative_module": "from .worker import start\n",
        "infra.test_by_relative_package": "from . import start\n",
        "infra.test_by_importorskip": 'import pytest\n\npytest.importorskip("infra.worker")\n',
        "infra.test_by_the_reader_itself": f"from infra import constants\n\nconstants.{READER}()\n",
        "infra.test_by_function_attribute": "from infra import constants\n\nconstants.bound()\n",
        "infra.test_by_function_star": "from infra.constants import *\n\nbound()\n",
        "infra.test_no_reader": "from infra import launch\nfrom .gateway import launch as other\n",
        "infra.test_no_reading_function": "from infra import constants\n\nconstants.plain()\n",
        "infra.test_holds_the_fixture": "from infra import start\n" + fixture,
        "infra.test_fixture_in_a_function": "from infra import start\n\ndef test_it():\n    "
        + fixture,
        "infra.test_fixture_under_type_checking": "from typing import TYPE_CHECKING\n"
        "from infra import start\n\nif TYPE_CHECKING:\n    " + fixture,
    }
    assert _without_fixture(harness) == [
        "infra.test_by_a_value_handed_on",
        "infra.test_by_alias",
        "infra.test_by_function_attribute",
        "infra.test_by_function_star",
        "infra.test_by_importorskip",
        "infra.test_by_module",
        "infra.test_by_module_attribute",
        "infra.test_by_package",
        "infra.test_by_relative_module",
        "infra.test_by_relative_package",
        "infra.test_by_star",
        "infra.test_by_the_reader_itself",
        "infra.test_fixture_in_a_function",
        "infra.test_fixture_under_type_checking",
    ]
