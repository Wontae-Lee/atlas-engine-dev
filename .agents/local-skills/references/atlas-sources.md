# Atlas source references

Read the row for the area being changed together with the [repository instructions](../../../AGENTS.md).

| Area | Atlas convention and reference |
|---|---|
| Core layout | [Coding guide](../../../docs/contributing/coding-style.md) and [.clang-format](../../../.clang-format) govern first-party C++ formatting. [Device annotation checker](../../../tools/check_device_inline.py) documents why `ATLAS_NODISCARD` comes first. |
| Construction | Compare the consuming builders in [Unit](../../../src/atlas/unit/unit.cu) and [VolumeSink](../../../src/atlas/sink/volume_sink.cu) with the const builder in [TriangleMesh](../../../include/atlas/geometry/triangle_mesh.h). Unit motion uses direct optional members, existing pose operations, and [shared constants](../../../include/atlas/math/constants.h). |
| Examples | [02_intake](../../../examples/interactive/02_intake/main.cpp) sets the writing standard for every frontend. Use the [example workflow](../atlas-examples/SKILL.md) for language APIs, numbering and targets. |
| Bindings | Follow [Unit registration](../../../bindings/python/atlas/unit/unit.h) for nanobind declarations and [array conversion](../../../bindings/python/atlas/detail/array.h) for dtypes and ownership. Preserve Python PascalCase class names and snake_case methods. [Engine selection](../../../bindings/python/atlas/_engine.py) precedes native imports. |
| Test and benchmark conventions | [Unit tests](../../../tests/atlas/unit/unit_tests.cpp) and [rendering tests](../../../tests/interactive/rendering_tests.cpp) use GoogleTest. [Python test support](../../../tests/python/support.py) serves unittest cases. The [smoke benchmark](../../../benchmarks/atlas/smoke/main.cpp) shows the benchmark-specific timing and result-consumption conventions. |
| Build and packaging | [AtlasLibraries.cmake](../../../cmake/AtlasLibraries.cmake) defines target-scoped dependencies. [Presets](../../../CMakePresets.json), [wheel packaging](../../../scripts/build_wheels.sh), [Docker stages](../../../Dockerfile), and [CI](../../../.github/workflows/ci-core.yml) show the current backend and packaging conventions. |
