"""Every pyCATHY name used by the scripts of lib/ exists in the installed pyCATHY.

Static: the scripts are parsed, not run (most of them run CATHY at import).
"""
import ast
import importlib
import inspect
import pathlib
import warnings

import pytest

pytest.importorskip("pyCATHY")

from conftest import LIB  # noqa: E402

SCRIPTS = sorted(p for p in pathlib.Path(LIB).rglob("*.py") if ".ipynb" not in str(p))


def _parse(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)  # old '\O' escapes in strings
        return ast.parse(path.read_text())


def _pycathy_refs(tree):
    """(module, name) of `from pyCATHY.x import name` and of `alias.name` for pyCATHY module aliases."""
    refs, aliases = [], {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("pyCATHY"):
            for a in node.names:
                refs.append((node.module, a.name, node.lineno))
                aliases[a.asname or a.name] = f"{node.module}.{a.name}"
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith("pyCATHY"):
                    aliases[a.asname or a.name] = a.name
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in aliases:
            target = aliases[node.value.id]
            try:
                is_module = inspect.ismodule(_resolve(target))
            except (ImportError, AttributeError):
                continue  # reported by the import itself
            if is_module:
                refs.append((target, node.attr, node.lineno))
    return refs


def _resolve(dotted):
    try:
        return importlib.import_module(dotted)
    except ImportError:
        mod, _, name = dotted.rpartition(".")
        return getattr(importlib.import_module(mod), name)


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_pycathy_names_exist(script):
    missing = []
    for module, name, line in _pycathy_refs(_parse(script)):
        try:
            _resolve(f"{module}.{name}")
        except (ImportError, AttributeError):
            missing.append(f"line {line}: {module}.{name}")
    assert not missing, "\n".join(missing)


def test_no_removed_api_left():
    """Names removed from pyCATHY must not be called any more."""
    removed = ("load_pickle_backup", "open_loop_run=", "in_CT.read_grid3d")  # damping: see test_run_da
    hits = [
        f"{p.name}:{i}: {line.strip()}"
        for p in SCRIPTS
        for i, line in enumerate(p.read_text().splitlines(), 1)
        if not line.lstrip().startswith("#") and any(r in line for r in removed)
        and p.name != "results_io.py"
    ]
    assert not hits, "\n".join(hits)
