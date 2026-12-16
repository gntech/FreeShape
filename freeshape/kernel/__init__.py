"""The geometry kernel: everything that touches B-rep geometry, behind plain functions.

The rest of FreeShape uses it as `from . import kernel as K` and never imports OCP itself
(tests/test_kernel_isolation.py keeps it that way). Shapes and transforms are handles to pass
back in, not objects to call methods on.

The implementation is OpenCascade's, in occ.py; this package hands on its public names. Its private helpers
stay in occ.py (tests of them use K.occ._name), so another backend need supply only public ones.
"""
from . import occ
from .occ import *  # noqa: F401,F403
