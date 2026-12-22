"""Choosing the geometry backend (FREESHAPE_KERNEL), and FreeShape's own pipeline on springrep.

The backend is fixed when freeshape.kernel is first imported, so the springrep runs happen in a fresh process.
"""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from freeshape import kernel as K
from freeshape.kernel import interface

ROOT = Path(__file__).resolve().parent.parent


def _have_springrep():
    try:
        import springrep_py  # noqa: F401
        return True
    except ImportError:
        return False


needs_springrep = pytest.mark.skipif(not _have_springrep(), reason="springrep bindings not installed")


def _run(args, **env):
    e = dict(os.environ, QT_QPA_PLATFORM="offscreen", **env)
    return subprocess.run([sys.executable, *args], cwd=ROOT, env=e, capture_output=True, text=True, timeout=300)


def test_opencascade_is_the_default_and_supplies_everything():
    if os.environ.get("FREESHAPE_KERNEL", "occ") != "occ":
        pytest.skip("another backend chosen for this run")
    assert K.BACKEND == "occ"
    assert set(interface.CORE) <= K.CAPABILITIES


def test_plugins_find_opencascades_helpers_under_their_old_names():
    """Copies of the example plugins already in someone's plugin folder call K._as_wire, for one."""
    if K.BACKEND != "occ":
        pytest.skip("another backend chosen for this run")
    box = K.box(2, 3, 4)
    face, edge = K.faces(box)[0], K.edges(box)[0]
    assert K.same(K._as_wire(K.BRepTools_OuterWire(face)), K.outer_wire(face))
    assert len(K._faces_at_edge(box, edge)) == 2 and K._point_in(box, (1, 1, 1))
    assert K.STL_MAX_TRIANGLES > 0 and K._line_param((0, 0), (1, 0)) and callable(K._smooth_continuation)
    assert all(callable(getattr(K, n)) for n in K._OLD_NAMES)
    assert K.std_plane("Top").gp_ax3().Direction().Z() == 1
    with pytest.raises(AttributeError):
        K._no_such_helper


def test_an_unknown_backend_is_refused():
    r = _run(["-c", "import freeshape.kernel"], FREESHAPE_KERNEL="parasolid")
    assert r.returncode != 0 and "occ (the default) or springrep" in r.stderr


@needs_springrep
def test_springrep_supplies_the_core_and_says_what_it_cant_do():
    r = _run(["-c", textwrap.dedent("""
        import freeshape.kernel as K
        from freeshape.kernel import interface
        assert K.BACKEND == "springrep"
        assert set(interface.CORE) <= K.CAPABILITIES, set(interface.CORE) - K.CAPABILITIES
        assert "export_brep" not in K.CAPABILITIES
        try:
            K.export_brep([K.box(1, 1, 1)], "unused.brep")
        except K.NotSupported as e:
            assert isinstance(e, K.KernelError) and ".brep" in str(e)
        else:
            raise AssertionError("export_brep should not be supported")
        assert not hasattr(K, "BRepAdaptor_Curve") and not hasattr(K, "GeomAbs_Line")   # no OpenCascade handed out
        assert K.ISO_PITCH["M3"] == 0.5 and K.Plane is K.occ.Plane                          # shared data and types
    """)], FREESHAPE_KERNEL="springrep")
    assert r.returncode == 0, r.stderr


@needs_springrep
def test_freeshapes_core_tests_pass_on_springrep():
    # sketch → regions → extrude, fillets, rebuilding after an upstream edit with references re-found, save/load
    r = _run(["-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_core.py"], FREESHAPE_KERNEL="springrep")
    assert r.returncode == 0, r.stdout[-3000:]
