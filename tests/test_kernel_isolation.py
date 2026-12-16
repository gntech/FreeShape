"""OpenCascade stays inside the kernel.

Only the freeshape/kernel/ package may use OCP directly; everything else goes through
named kernel functions, so another geometry kernel can stand in for OpenCascade. Four checks, all ratchets:

* OCP imports: a file not on OCP_IMPORTS may not import OCP.
* Shape methods: calling TopoDS_Shape's own methods (s.IsSame(t), s.ShapeType(), ...) ties code to OCP's shape type
  even with no import, so each file may make at most SHAPE_METHOD_CALLS[file] of them.
* OCP through the kernel: the kernel imports OCP names, so K.GeomAbs_Line or K.TopTools_ListOfShape hands OCP out
  without an import, and K._pnt / K._np / K._caster convert to and from OCP types. Each file may use at most
  KERNEL_OCP_NAMES[file] of them.
* Private kernel names: K._name is one backend's own helper, which another backend need not have, so each file
  may use at most PRIVATE_KERNEL_NAMES[file] of them. (Tests that test OpenCascade's helpers use K.occ._name.)

When you take OCP out of a file, lower or delete its entry here. The tests fail on stale entries too, so the
lists can only shrink.
"""
import ast
import pathlib
import re

PKG = pathlib.Path(__file__).resolve().parent.parent / "freeshape"

# The kernel itself: all OpenCascade lives here
KERNEL_DIRS = {"kernel"}

# Files that still import OCP: none now. (api.py promises plugin authors that shapes are OCP shapes, but makes
# them through the kernel; a plugin that imports OCP itself needs the OpenCascade kernel.)
OCP_IMPORTS: set[str] = set()

# TopoDS_Shape's methods: code calling these on a shape assumes the shape is OpenCascade's
SHAPE_METHODS = {
    "IsSame", "IsEqual", "IsPartner", "IsNull", "ShapeType", "Orientation", "Oriented", "Reversed",
    "Complemented", "Composed", "Located", "Location", "Moved", "Move", "TShape", "HashCode", "Nullify",
    "EmptyCopied", "NbChildren",
}

# How many such calls each file may still make
SHAPE_METHOD_CALLS: dict[str, int] = {}


# Names on the kernel module that are OCP's, or convert to and from OCP's types
KERNEL_OCP_NAME = re.compile(r"^(gp_|Geom|TopAbs|TopTools|TopoDS|TopExp|TopLoc|BRep|BOP|Bnd|GProp|GC|ShapeUpgrade|"
                             r"ShapeAnalysis|STEP|Stl|IFSelect|_caster$|_as_|_pnt$|_dir$|_vec$|_np$)")

# How many such uses each file may still make
KERNEL_OCP_NAMES: dict[str, int] = {}

# How many K._name uses (not dunders such as K.__file__) each file may still make
PRIVATE_KERNEL_NAMES: dict[str, int] = {}


def _sources():
    for path in sorted(PKG.rglob("*.py")):
        rel = path.relative_to(PKG).as_posix()
        if rel.split("/")[0] in KERNEL_DIRS:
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
    assert not new, ("These files import OCP directly; call a kernel function instead: " + ", ".join(new))
    stale = sorted(OCP_IMPORTS - using)
    assert not stale, ("These files no longer import OCP; delete them from OCP_IMPORTS: " + ", ".join(stale))


def test_shape_methods_called_only_by_the_kernel():
    counts = {rel: n for rel, tree in _sources() if (n := _shape_method_calls(tree))}
    over = {f: (n, SHAPE_METHOD_CALLS.get(f, 0)) for f, n in counts.items() if n > SHAPE_METHOD_CALLS.get(f, 0)}
    assert not over, ("More TopoDS_Shape method calls than allowed (found, allowed); use a kernel function "
                      f"such as K.same(a, b) instead: {over}")
    under = {f: (counts.get(f, 0), n) for f, n in SHAPE_METHOD_CALLS.items() if counts.get(f, 0) < n}
    assert not under, f"Fewer TopoDS_Shape method calls than allowed (found, allowed); lower SHAPE_METHOD_CALLS: {under}"


def _kernel_ocp_names(tree):
    return sum(1 for node in ast.walk(tree)
               if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "K"
               and KERNEL_OCP_NAME.match(node.attr))


def test_ocp_not_reached_through_the_kernel():
    counts = {rel: n for rel, tree in _sources() if (n := _kernel_ocp_names(tree))}
    over = {f: (n, KERNEL_OCP_NAMES.get(f, 0)) for f, n in counts.items() if n > KERNEL_OCP_NAMES.get(f, 0)}
    assert not over, ("More OCP names reached through the kernel module than allowed (found, allowed); add a "
                      f"kernel function that takes or returns plain values instead: {over}")
    under = {f: (counts.get(f, 0), n) for f, n in KERNEL_OCP_NAMES.items() if counts.get(f, 0) < n}
    assert not under, f"Fewer OCP names reached through the kernel than allowed (found, allowed); lower KERNEL_OCP_NAMES: {under}"


def _private_kernel_names(tree):
    return sum(1 for node in ast.walk(tree)
               if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "K"
               and node.attr.startswith("_") and not node.attr.startswith("__"))


def test_private_kernel_names_not_used():
    counts = {rel: n for rel, tree in _sources() if (n := _private_kernel_names(tree))}
    over = {f: (n, PRIVATE_KERNEL_NAMES.get(f, 0)) for f, n in counts.items() if n > PRIVATE_KERNEL_NAMES.get(f, 0)}
    assert not over, ("More private kernel names (K._name) than allowed (found, allowed); make what you need a "
                      f"public kernel function: {over}")
    under = {f: (counts.get(f, 0), n) for f, n in PRIVATE_KERNEL_NAMES.items() if counts.get(f, 0) < n}
    assert not under, f"Fewer private kernel names than allowed (found, allowed); lower PRIVATE_KERNEL_NAMES: {under}"


def test_guard_finds_app_files():
    # The guard must keep finding files: a wrong PKG path would make both tests pass vacuously
    assert PKG.is_dir() and any(True for _ in _sources())
