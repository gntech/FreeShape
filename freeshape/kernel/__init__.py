"""The geometry kernel: everything that touches B-rep geometry, behind plain functions.

The rest of FreeShape uses it as `from . import kernel as K` and never imports OCP itself
(tests/test_kernel_isolation.py keeps it that way). Shapes and transforms are handles to pass
back in, not objects to call methods on.

The implementation is OpenCascade's, in occ.py; this package hands on all of its names.
"""
from . import occ
from .occ import *  # noqa: F401,F403

# its private helpers too: some modules and tests reach them as K._name
globals().update({k: v for k, v in vars(occ).items() if k.startswith("_") and not k.startswith("__")})
