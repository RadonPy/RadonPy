# API guide

The API reference is organized by defining module. Imported aliases resolve
to the original definition. Public candidate names are included as a guide
to the current source tree. Stability depends on the API and backend.

| Area | Where to start |
| --- | --- |
| Geometry and molecular structures | {py:mod}`radonpy.core.calc`, {py:mod}`radonpy.core.poly` |
| Force fields and parameter descriptors | {py:mod}`radonpy.ff.gaff2`, {py:class}`radonpy.ff.descriptor.FF_descriptor` |
| Quantum chemistry and molecular dynamics | {py:mod}`radonpy.sim.qm`, {py:mod}`radonpy.sim.md` |
| Property workflows | {py:mod}`radonpy.sim.preset`, {py:class}`radonpy.sim.preset.tg.TGMD` |
| Experimental workflows | {py:mod}`radonpy.dev` |

The class entry shows the constructor signature and parameters. Methods
defined on the class appear below it. Inherited APIs are documented at
their definitions. Named worker functions may appear for source reference.

APIs under `radonpy.dev` are experimental and may change as the
implementation and scientific validation evolve.

Use the [User Guide](user_guide/index.md) for preparation, backend selection
and interpretation. The [backend table](user_guide/backend_support.md) links
engine settings to the supported workflows.
