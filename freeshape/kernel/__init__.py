"""The geometry kernel: everything that touches B-rep geometry, behind plain functions.

The rest of FreeShape uses it as `from . import kernel as K` and never imports OCP itself
(tests/test_kernel_isolation.py keeps it that way). Shapes and transforms are handles to pass
back in, not objects to call methods on.

The backend is chosen when FreeShape starts, by the FREESHAPE_KERNEL environment variable:

- occ (the default): OpenCascade, in occ.py. Everything the app uses.
- springrep: springrep, in springrep.py, through the springrep-py bindings (bindings/springrep-py). It supplies the
  core (interface.py) and nearly all of the rest. A kernel function it lacks raises NotSupported, a KernelError, so
  a feature that needs one goes red and says why instead of crashing.

CAPABILITIES names the functions the backend in use really supplies (the UI can grey out the rest), BACKEND its
name. Private helpers stay in their backend's module (tests of OpenCascade's use K.occ._name). On OpenCascade, plugins
written when this was one module still find them here, under the names they had then (__getattr__).
"""
import inspect as _inspect
import os as _os

from . import common as _common, occ, recipes as _recipes, types as _types
from .types import NotSupported

BACKEND = (_os.environ.get("FREESHAPE_KERNEL") or "occ").strip().lower()


def _public(mod):
    return [n for n in dir(mod) if not n.startswith("_")]


def _is_ocp(obj) -> bool:
    """One of OpenCascade's own classes or values, which only the OpenCascade backend hands out."""
    if _inspect.ismodule(obj):
        return True
    mod = getattr(obj, "__module__", None) if _inspect.isclass(obj) else type(obj).__module__
    return (mod or "").startswith("OCP")


def _not_supported(name, fn, why=None):
    def stub(*args, **kwargs):
        raise NotSupported(why or f"The {BACKEND} geometry kernel can't do this yet ({name})")
    stub.__name__ = stub.__qualname__ = name
    stub.__doc__ = fn.__doc__
    stub.__signature__ = _inspect.signature(fn)
    stub.not_supported = True
    return stub


if BACKEND == "occ":
    from .occ import *  # noqa: F401,F403
    CAPABILITIES = frozenset(n for n in _public(occ) if _inspect.isfunction(getattr(occ, n)))

    # Names from when the kernel was one module that have another now
    _OLD_NAMES = {
        "_any_perp": "any_perpendicular", "_blend_calls": "blend_calls", "_blend_pack": "blend_pack",
        "_blend_unpack": "blend_unpack", "_faces_at_edge": "faces_at_edge", "_hlr_key": "hlr_key",
        "_import_step_with_colors": "read_step_with_colors", "_point_in": "material_at",
        "_tool_normal_at": "tool_normal_at", "BRepTools_OuterWire": "outer_wire"}

    def __getattr__(name):
        """OpenCascade's private helpers, for plugins that used them before (FreeShape itself must not:
        tests/test_kernel_isolation.py)."""
        if name in _OLD_NAMES:
            return getattr(occ, _OLD_NAMES[name])
        if name == "_line_param":
            return _common._line_param
        if name == "_smooth_continuation":
            return lambda *args: _recipes.smooth_continuation(occ, *args)
        if name == "STL_MAX_TRIANGLES":
            return _types.STL_MAX_TRIANGLES
        if name.startswith("_") and not name.startswith("__") and hasattr(occ, name):
            return getattr(occ, name)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
elif BACKEND == "springrep":
    from . import springrep as _impl
    _supplied = set()
    for _name in _public(occ):
        _obj = getattr(occ, _name)
        if hasattr(_impl, _name):
            globals()[_name] = getattr(_impl, _name)
            _supplied.add(_name)
        elif _inspect.isfunction(_obj) and _obj.__module__ == occ.__name__:
            globals()[_name] = _not_supported(_name, _obj, _impl.WHY_NOT.get(_name))
        elif not _is_ocp(_obj):
            globals()[_name] = _obj                  # shared types and plain data
    for _name in _public(_impl):                     # what springrep has beyond OpenCascade's names
        if _name not in globals() and not _is_ocp(getattr(_impl, _name)):
            globals()[_name] = getattr(_impl, _name)
            _supplied.add(_name)
    CAPABILITIES = frozenset(n for n in _supplied if callable(globals()[n]) and not _inspect.isclass(globals()[n]))
else:
    raise ImportError(f"FREESHAPE_KERNEL={BACKEND!r}: the geometry kernel is occ (the default) or springrep")
