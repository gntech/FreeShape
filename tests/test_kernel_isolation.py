"""OpenCascade stays inside the kernel.

Only freeshape/kernel.py (later the freeshape/kernel/ package) may use OCP directly; everything else goes through
named kernel functions, so another geometry kernel can one day stand in for OpenCascade. Two checks, both ratchets:

* OCP imports: a file not on OCP_IMPORTS may not import OCP.
* Shape methods: calling TopoDS_Shape's own methods (s.IsSame(t), s.ShapeType(), ...) ties code to OCP's shape type
  even with no import, so each file may make at most SHAPE_METHOD_CALLS[file] of them.

When you take OCP out of a file, lower or delete its entry here. The tests fail on stale entries too, so the
lists can only shrink.
"""
import ast
import pathlib

PKG = pathlib.Path(__file__).resolve().parent.parent / "freeshape"

# The kernel itself: all OpenCascade lives here
KERNEL = {"kernel.py"}
KERNEL_DIRS = {"kernel"}

# Files that still import OCP. api.py hands OCP to plugin authors, so it is a public interface and keeps it.
OCP_IMPORTS = {
    "__main__.py",
    "api.py",
    "assembly.py",
    "body_options.py",
    "features.py",
    "frames.py",
    "measure.py",
    "measure_value.py",
    "more_features.py",
    "naming.py",
    "nesting.py",
    "plugin_examples/gridfinity.py",
    "plugin_examples/laser_box.py",
    "plugin_examples/lighten.py",
    "plugin_examples/timing_pulley.py",
    "selection_tools.py",
    "sheetmetal.py",
    "simulation.py",
    "stdparts.py",
    "ui/dialogs.py",
    "ui/mainwindow.py",
    "ui/simulation_ui.py",
}

# TopoDS_Shape's methods: code calling these on a shape assumes the shape is OpenCascade's
SHAPE_METHODS = {
    "IsSame", "IsEqual", "IsPartner", "IsNull", "ShapeType", "Orientation", "Oriented", "Reversed",
    "Complemented", "Composed", "Located", "Location", "Moved", "Move", "TShape", "HashCode", "Nullify",
    "EmptyCopied", "NbChildren",
}

# How many such calls each file may still make
SHAPE_METHOD_CALLS = {
    "assembly.py": 6,
    "body_options.py": 2,
    "features.py": 17,
    "frames.py": 19,
    "history.py": 1,
    "interference.py": 1,
    "mate_connectors.py": 1,
    "measure.py": 3,
    "measure_value.py": 1,
    "more_features.py": 11,
    "naming.py": 7,
    "plugin_examples/lighten.py": 1,
    "ui/dialogs.py": 1,
    "ui/mainwindow.py": 3,
    "ui/simulation_ui.py": 1,
    "ui/viewport.py": 2,
}


def _sources():
    for path in sorted(PKG.rglob("*.py")):
        rel = path.relative_to(PKG).as_posix()
        if rel in KERNEL or rel.split("/")[0] in KERNEL_DIRS:
            continue
        yield rel, ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _is_ocp(name):
    return (name or "").split(".")[0] == "OCP"


def _imports_ocp(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and _is_ocp(node.module):
            return True
        if isinstance(node, ast.Import) and any(_is_ocp(a.name) for a in node.names):
            return True
        # importlib.import_module("OCP.X") / __import__("OCP.X")
        if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            f = node.func
            fname = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            if fname in ("import_module", "__import__") and _is_ocp(str(node.args[0].value)):
                return True
    return False


def _shape_method_calls(tree):
    return sum(1 for node in ast.walk(tree)
               if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
               and node.func.attr in SHAPE_METHODS)


def test_ocp_imported_only_by_the_kernel():
    using = {rel for rel, tree in _sources() if _imports_ocp(tree)}
    new = sorted(using - OCP_IMPORTS)
    assert not new, ("These files import OCP directly; call a kernel.py function instead: " + ", ".join(new))
    stale = sorted(OCP_IMPORTS - using)
    assert not stale, ("These files no longer import OCP; delete them from OCP_IMPORTS: " + ", ".join(stale))


def test_shape_methods_called_only_by_the_kernel():
    counts = {rel: n for rel, tree in _sources() if (n := _shape_method_calls(tree))}
    over = {f: (n, SHAPE_METHOD_CALLS.get(f, 0)) for f, n in counts.items() if n > SHAPE_METHOD_CALLS.get(f, 0)}
    assert not over, ("More TopoDS_Shape method calls than allowed (found, allowed); use a kernel.py function "
                      f"such as K.same(a, b) instead: {over}")
    under = {f: (counts.get(f, 0), n) for f, n in SHAPE_METHOD_CALLS.items() if counts.get(f, 0) < n}
    assert not under, f"Fewer TopoDS_Shape method calls than allowed (found, allowed); lower SHAPE_METHOD_CALLS: {under}"


def test_guard_finds_app_files():
    # The guard must keep finding files: a wrong PKG path would make both tests pass vacuously
    assert PKG.is_dir() and any(True for _ in _sources())
