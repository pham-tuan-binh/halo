"""Runtime attribute guard, import allowlist and builtins for cell code."""

from __future__ import annotations

import _string
import abc
import builtins as _builtins
import string
import types
import typing
import weakref
from collections.abc import Callable
from typing import Any

import numpy as np

CELL_MODULE = "__cell__"

ALLOWED_MODULES = frozenset(
    {
        "math",
        "cmath",
        "numpy",
        "itertools",
        "functools",
        "collections",
        "dataclasses",
        "typing",
        "random",
        "statistics",
        "json",
        "re",
        "time",
        "copy",
        "heapq",
        "bisect",
        "fractions",
    }
)
#: Modules (and their submodules) refused even though their package is allowed.
DENIED_MODULES = (
    "numpy.core",
    "numpy.ctypeslib",
    "numpy.f2py",
    "numpy.distutils",
    "numpy.testing",
    "numpy.lib.format",
    "numpy.lib.npyio",
)
#: Imported in the child before lockdown; later imports would need the filesystem.
PRELOAD_MODULES = (
    "math",
    "cmath",
    "numpy",
    "numpy.linalg",
    "numpy.random",
    "numpy.fft",
    "numpy.polynomial",
    "numpy.ma",
    "numpy.char",
    "numpy.strings",
    "itertools",
    "functools",
    "collections",
    "collections.abc",
    "dataclasses",
    "typing",
    "random",
    "statistics",
    "json",
    "re",
    "time",
    "copy",
    "heapq",
    "bisect",
    "fractions",
)
#: Names refused on numpy modules, arrays and array types: file I/O and raw memory.
NUMPY_BLOCKED = frozenset(
    {
        "load",
        "save",
        "savez",
        "savez_compressed",
        "loadtxt",
        "savetxt",
        "genfromtxt",
        "fromfile",
        "tofile",
        "memmap",
        "fromregex",
        "fromtextfile",
        "openfile",
        "DataSource",
        "dump",
        "open_memmap",
        "ctypeslib",
        "f2py",
        "distutils",
        "testing",
        "ctypes",
        "show_config",
        "show_runtime",
        "info",
        "lookfor",
        "format",
        "npyio",
    }
)
#: Names refused on other allowed modules, with the reason shown to the model.
MODULE_BLOCKED = {
    # Both evaluate annotation strings with eval(), outside the attribute guard.
    "typing": {"get_type_hints": "it evaluates annotation strings as unguarded code"},
    "functools": {
        "singledispatch": "its register() evaluates annotation strings as unguarded code",
        "singledispatchmethod": "its register() evaluates annotation strings as unguarded code",
    },
    "time": {
        "sleep": "it does not advance the simulation; use robot.wait(seconds) to let time pass"
    },
}
#: Non-dunder attributes that expose frames or code objects.
BLOCKED_ATTRS = frozenset(
    {
        "gi_frame",
        "gi_code",
        "gi_yieldfrom",
        "cr_frame",
        "cr_code",
        "cr_await",
        "ag_frame",
        "ag_code",
        "ag_await",
        "f_back",
        "f_globals",
        "f_locals",
        "f_builtins",
        "f_code",
        "f_trace",
        "tb_frame",
        "tb_next",
        "func_globals",
    }
)
#: Dunder attributes model code may read.
SAFE_DUNDERS = frozenset(
    {
        "__init__",
        "__name__",
        "__qualname__",
        "__doc__",
        "__len__",
        "__iter__",
        "__next__",
        "__getitem__",
        "__setitem__",
        "__delitem__",
        "__contains__",
        "__eq__",
        "__ne__",
        "__lt__",
        "__le__",
        "__gt__",
        "__ge__",
        "__hash__",
        "__add__",
        "__radd__",
        "__sub__",
        "__rsub__",
        "__mul__",
        "__rmul__",
        "__truediv__",
        "__rtruediv__",
        "__floordiv__",
        "__mod__",
        "__pow__",
        "__matmul__",
        "__neg__",
        "__pos__",
        "__abs__",
        "__repr__",
        "__str__",
        "__format__",
        "__call__",
        "__enter__",
        "__exit__",
        "__post_init__",
        "__bool__",
        "__float__",
        "__int__",
        "__index__",
        "__round__",
    }
)
#: Dunder names (not attributes) never allowed in source.
BLOCKED_NAMES = frozenset(
    {"__builtins__", "__import__", "__build_class__", "__loader__", "__spec__", "__dict__"}
)
GUARD_PREFIX = "__sb_"

SAFE_BUILTINS = (
    "abs",
    "all",
    "any",
    "ascii",
    "bin",
    "bool",
    "bytearray",
    "bytes",
    "callable",
    "chr",
    "classmethod",
    "complex",
    "dict",
    "dir",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "format",
    "frozenset",
    "hash",
    "hex",
    "id",
    "int",
    "isinstance",
    "issubclass",
    "iter",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "object",
    "oct",
    "ord",
    "pow",
    "property",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "staticmethod",
    "str",
    "sum",
    "super",
    "tuple",
    "type",
    "zip",
    "NotImplemented",
    "Ellipsis",
    "aiter",
    "anext",
)
#: A real Ctrl-C must stop an in-process run, so cell code cannot raise one by name.
_HIDDEN_EXCEPTIONS = frozenset({"KeyboardInterrupt"})

# Classes created by a `class` statement in a cell, whose private attributes the cell
# may use. Ownership is recorded at creation, not read from `__module__`, because
# library helpers such as functools.update_wrapper can rewrite `__module__`.
_CELL_CLASSES: weakref.WeakSet[type] = weakref.WeakSet()
# Metaclasses that always return a new class, so registering their result is safe.
_FRESH_METACLASSES = (type, abc.ABCMeta, typing.NamedTupleMeta, typing._ProtocolMeta)


class SandboxAttributeError(AttributeError):
    pass


class SandboxImportError(ImportError):
    pass


def _is_dunder(name: str) -> bool:
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


def _denied(name: str) -> bool:
    return any(name == d or name.startswith(d + ".") for d in DENIED_MODULES)


def module_allowed(name: str) -> bool:
    """Source-level rule: allowed package, no private part, not denied."""
    if not isinstance(name, str) or not name:
        return False
    parts = name.split(".")
    if parts[0] not in ALLOWED_MODULES:
        return False
    if any(p.startswith("_") for p in parts[1:]):
        return False
    return not _denied(name)


def blocked_name_reason(module: str, name: str) -> str | None:
    """Why `module.name` is refused, or None when it is allowed."""
    root = module.split(".")[0]
    if root == "numpy" and name in NUMPY_BLOCKED:
        return "it is file I/O or raw memory access"
    return MODULE_BLOCKED.get(module, {}).get(name)


def _is_numpy_obj(obj: Any) -> bool:
    if isinstance(obj, types.ModuleType):
        return obj.__name__.split(".")[0] == "numpy"
    if isinstance(obj, (np.ndarray, np.generic)):
        return True
    return isinstance(obj, type) and issubclass(obj, (np.ndarray, np.generic))


def _model_owned(obj: Any) -> bool:
    cls = obj if isinstance(obj, type) else type(obj)
    try:
        return any(c in _CELL_CLASSES for c in cls.__mro__)
    except TypeError:
        return False


def check_attr_name(obj: Any, name: str) -> None:
    if not isinstance(name, str):
        raise TypeError(f"Expected attribute name as str, got {type(name).__name__}")
    if name in BLOCKED_ATTRS or (_is_dunder(name) and name not in SAFE_DUNDERS):
        raise SandboxAttributeError(f"attribute {name!r} is not accessible in the robot sandbox")
    if name.startswith("_") and not _is_dunder(name) and not _model_owned(obj):
        raise SandboxAttributeError(
            f"private attribute {name!r} is not accessible in the robot sandbox"
        )
    if name in NUMPY_BLOCKED and _is_numpy_obj(obj):
        raise SandboxAttributeError(
            f"numpy {name!r} is not available in the robot sandbox: it is file I/O or raw memory access"
        )
    if isinstance(obj, types.ModuleType):
        reason = MODULE_BLOCKED.get(obj.__name__, {}).get(name)
        if reason:
            raise SandboxAttributeError(
                f"{obj.__name__}.{name} is not available in the robot sandbox: {reason}"
            )


class _GuardedFormatter(string.Formatter):
    """`str.format` whose `{0.attr}` fields go through the attribute guard."""

    def get_field(self, field_name: str, args: Any, kwargs: Any) -> Any:
        first, rest = _string.formatter_field_name_split(field_name)
        obj = self.get_value(first, args, kwargs)
        for is_attr, key in rest:
            obj = guarded_getattr(obj, key) if is_attr else obj[key]
        return obj, first


_FORMATTER = _GuardedFormatter()


def _guarded_str_method(obj: Any, name: str) -> Any:
    if isinstance(obj, str):
        if name == "format":
            return lambda *args, **kwargs: _FORMATTER.vformat(obj, args, kwargs)
        return lambda mapping: _FORMATTER.vformat(obj, (), mapping)
    if name == "format":
        return lambda s, *args, **kwargs: _FORMATTER.vformat(str(s), args, kwargs)
    return lambda s, mapping: _FORMATTER.vformat(str(s), (), mapping)


def guarded_getattr(obj: Any, name: str, *default: Any) -> Any:
    check_attr_name(obj, name)
    if name in ("format", "format_map") and (
        isinstance(obj, str) or (isinstance(obj, type) and issubclass(obj, str))
    ):
        return _guarded_str_method(obj, name)
    value = _builtins.getattr(obj, name, *default)
    if isinstance(value, types.ModuleType) and not module_allowed(value.__name__):
        raise SandboxAttributeError(
            f"module {value.__name__!r} is not accessible in the robot sandbox"
        )
    return value


def guarded_hasattr(obj: Any, name: str) -> bool:
    try:
        guarded_getattr(obj, name)
        return True
    except AttributeError:
        return False


def _check_mutable(obj: Any) -> None:
    if isinstance(obj, (types.ModuleType, type)) and not _model_owned(obj):
        raise SandboxAttributeError(
            "modifying modules or library classes is not allowed in the robot sandbox"
        )


def guarded_setattr(obj: Any, name: str, value: Any) -> None:
    _check_mutable(obj)
    check_attr_name(obj, name)
    _builtins.setattr(obj, name, value)


def guarded_delattr(obj: Any, name: str) -> None:
    _check_mutable(obj)
    check_attr_name(obj, name)
    _builtins.delattr(obj, name)


def guarded_target(obj: Any, name: str) -> Any:
    """Check `obj.name = ...` / `del obj.name` and return `obj` for the store."""
    _check_mutable(obj)
    check_attr_name(obj, name)
    return obj


def guarded_build_class(func: Any, name: str, *bases: Any, **kwargs: Any) -> Any:
    """`__build_class__` that records classes defined by cell code."""
    cls = _builtins.__build_class__(func, name, *bases, **kwargs)
    meta = kwargs.get("metaclass", type)
    if isinstance(meta, type):
        for base in types.resolve_bases(bases):
            if isinstance(base, type) and issubclass(type(base), meta):
                meta = type(base)
    if meta in _FRESH_METACLASSES and isinstance(cls, type):
        _CELL_CLASSES.add(cls)
    return cls


def _runtime_import_allowed(name: str) -> bool:
    # numpy's C code imports private submodules (numpy._core._methods) through the
    # calling frame's builtins, i.e. through this hook. Source-level imports are
    # already restricted by the AST check, so at runtime only the package matters.
    if not isinstance(name, str) or not name:
        return False
    return name.split(".")[0] in ALLOWED_MODULES and not _denied(name)


def guarded_import(
    name: str, globals: Any = None, locals: Any = None, fromlist: Any = (), level: int = 0
) -> Any:
    """Import hook for cells; refuses packages outside `ALLOWED_MODULES`."""
    if level != 0:
        raise SandboxImportError("relative imports are not allowed in the robot sandbox")
    if not _runtime_import_allowed(name):
        allowed = ", ".join(sorted(ALLOWED_MODULES))
        raise SandboxImportError(
            f"import of {name!r} is not allowed in the robot sandbox; allowed: {allowed}"
        )
    for item in fromlist or ():
        if not isinstance(item, str) or item == "*":
            raise SandboxImportError("star imports are not allowed in the robot sandbox")
        reason = blocked_name_reason(name, item)
        if reason:
            raise SandboxImportError(
                f"'from {name} import {item}' is not allowed in the robot sandbox: {reason}"
            )
    mod = _builtins.__import__(name, globals, locals, fromlist, 0)
    for item in fromlist or ():
        v = _builtins.getattr(mod, item, None)
        if isinstance(v, types.ModuleType) and not _runtime_import_allowed(v.__name__):
            raise SandboxImportError(
                f"'from {name} import {item}' is not allowed in the robot sandbox"
            )
    return mod


def make_builtins(print_fn: Callable[..., None]) -> dict:
    b: dict[str, Any] = {n: _builtins.getattr(_builtins, n) for n in SAFE_BUILTINS}
    for n in dir(_builtins):
        v = _builtins.getattr(_builtins, n)
        if isinstance(v, type) and issubclass(v, BaseException) and n not in _HIDDEN_EXCEPTIONS:
            b[n] = v
    b.update(
        {
            "print": print_fn,
            "getattr": guarded_getattr,
            "hasattr": guarded_hasattr,
            "setattr": guarded_setattr,
            "delattr": guarded_delattr,
            "__import__": guarded_import,
            "__build_class__": guarded_build_class,
            "__sb_getattr__": guarded_getattr,
            "__sb_target__": guarded_target,
            "__name__": "builtins",
        }
    )
    return b


# Tracebacks shown to the model print bare class names for builtins-module classes.
for _cls in (SandboxAttributeError, SandboxImportError):
    _cls.__module__ = "builtins"
