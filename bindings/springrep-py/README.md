# springrep-py

Python bindings for [springrep](https://github.com/springcraft-ai/springrep), an exact
boundary-representation geometry kernel in safe Rust.

```python
import springrep_py as sr

base = sr.Frame((0, 0, 0), (0, 0, 1), (1, 0, 0))
below = sr.Frame((0, 0, -1), (0, 0, 1), (1, 0, 0))
plate = sr.extrude(sr.Profile.rect((0, 0), 60, 40), base, 8, "plate")
bore = sr.extrude(sr.Profile.circle((0, 0), 12), below, 10, "bore")
part = sr.difference(plate, bore)
print(part.volume(), part.faces_named("bore.side"))
open("part.step", "w").write(part.to_step("part"))
```

A `Brep` is immutable: every operation returns a new one. Its faces, edges and vertices are named by
index (`face_ids()`, `edge_ids()`, `vertex_ids()`), and every face carries the names of the operations
that made it (`face_names(f)`), which later operations keep: a face split in two keeps its names on
both pieces.

## Building

```sh
pip install maturin
maturin develop --release        # or: maturin build --release
```

The Rust toolchain is pinned in `rust-toolchain.toml`, as springrep's is.

It imports as `springrep_py`, leaving the name `springrep` to any official bindings from springrep's
authors.

This package is developed inside FreeShape for now (`bindings/springrep-py`) and has no FreeShape
code in it, so it can move to a repository of its own.

## Licence

MIT or Apache-2.0, at your option, as springrep is.
