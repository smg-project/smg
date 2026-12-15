"""Which tagless backends the servicer can ask the engine about, without importing vLLM."""

import ast
import sys
from pathlib import Path
from types import ModuleType

import pytest

_PATH = Path(__file__).parents[1] / "smg_grpc_servicer/vllm/servicer.py"
_PACKAGE = "vllm.v1.structured_output"
_BACKENDS = {
    "outlines": ("backend_outlines", "validate_structured_output_request_outlines"),
    "lm-format-enforcer": (
        "backend_lm_format_enforcer",
        "validate_structured_output_request_lm_format_enforcer",
    ),
}


def _tagless_backend_validates():
    """Run the servicer's top-level statements that bind the table, with the
    functions they call, as the module does on import."""
    tree = ast.parse(_PATH.read_text())
    binds = [
        n
        for n in tree.body
        if any(
            isinstance(t, ast.Name)
            and t.id == "_TAGLESS_BACKEND_VALIDATES"
            and isinstance(t.ctx, ast.Store)
            for t in ast.walk(n)
        )
    ]
    called = {
        c.func.id
        for n in binds
        for c in ast.walk(n)
        if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
    }
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in called]
    namespace = {}
    exec(compile(ast.Module(body=defs + binds, type_ignores=[]), str(_PATH), "exec"), namespace)
    return namespace["_TAGLESS_BACKEND_VALIDATES"]


@pytest.mark.parametrize(
    "shipped",
    [
        pytest.param({"outlines"}, id="vllm-0.35"),
        pytest.param({"outlines", "lm-format-enforcer"}, id="vllm-0.34"),
    ],
)
def test_each_backend_shipped_is_in_the_table(monkeypatch, shipped):
    for name in ("vllm", "vllm.v1", _PACKAGE):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    validates = {}
    for backend, (module_name, function_name) in _BACKENDS.items():
        full_name = f"{_PACKAGE}.{module_name}"
        if backend not in shipped:
            # None in sys.modules makes the import raise ImportError.
            monkeypatch.setitem(sys.modules, full_name, None)
            continue
        module = ModuleType(full_name)
        validates[backend] = lambda request: None
        setattr(module, function_name, validates[backend])
        monkeypatch.setitem(sys.modules, full_name, module)

    assert _tagless_backend_validates() == validates
