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
name. Private helpers stay in their backend's module (tests of OpenCascade's use K.occ._name).
"""
import inspect as _inspect
import os as _os

from . import occ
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
