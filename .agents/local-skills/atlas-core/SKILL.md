---
name: atlas-core
description: Implement, review, or document Atlas computational Core modules in include/atlas and src/atlas, preserving builder semantics, ownership, and shared TBB/CUDA execution.
---

# Atlas Core work

Use the [repository bootstrap](../../../AGENTS.md) for shared coding
instructions. This guide covers Atlas public headers, compiled implementations
and their module documentation.

## Locate the owner

Read the affected header, its implementation when present, and the matching
[Core module document](../../../docs/atlas/README.md). Not every header has a
translation unit: math, buffer aliases, and dispatch machinery are largely
header-defined. Most compiled engine implementations use `.cu`, even for TBB;
[AtlasLibraries.cmake](../../../cmake/AtlasLibraries.cmake) compiles those sources
as C++ in the native build.

| Work | Source and documentation to inspect |
|---|---|
| Particle columns, capacity, compaction | [Fluid](../../../include/atlas/fluid/fluid.h), [FluidState](../../../include/atlas/fluid/fluid_state.h), `src/atlas/fluid/`, `docs/atlas/fluid/` |
| Grid and cell fields | `include/atlas/universe/`, `src/atlas/universe/`, `docs/atlas/universe/`; search membership also uses `searcher/` |
| Geometry and rigid motion | [Unit](../../../include/atlas/unit/unit.h), [Unit builder](../../../src/atlas/unit/unit.cu), `sync/`, `geometry/`, and their module documents |
| Emission, removal, collisions | The corresponding `source/`, `generator/`, `sink/`, `collider/`, or `solver/` headers, sources, and module documents |
| Pipeline phase ordering | [System implementation](../../../src/atlas/system/system.cu), [pipeline contract](../../../docs/architecture/simulation-pipeline.md), `docs/atlas/system/` |
| Backend buffers and dispatch | `include/atlas/buffer/`, `memory/`, `parallel/`, `core/`, and their module documents |
| Persistence | `include/atlas/serialization/`, `src/atlas/serialization/`, [serialization guide](../../../docs/atlas/serialization/serialization.md) |

Paths in the table without links are repository-relative.

## Core construction and motion

The [VolumeSink header](../../../include/atlas/sink/volume_sink.h) declares
the nested Builder and defines device-callable value operations. Its
[implementation](../../../src/atlas/sink/volume_sink.cu) contains the host
builder, validation and ownership transfer. `Unit` and `VolumeSink` consume
their staged members in `build()`; `TriangleMesh::Builder` supports const builds.
Place `ATLAS_NODISCARD` before execution-space and inline specifiers on
device-callable headers, as checked by [the annotation tool](../../../tools/check_device_inline.py).

Keep Unit oscillation settings, including smoothing and elapsed phase, as
optional members of `Unit` and its Builder. Initialize them through the value
constructor. Keep motion state in float and expose pose operations alongside
`Unit::move` and `Unit::rotate`. Use `Sync` for coordinate transforms and
[Core constants](../../../include/atlas/math/constants.h) for angular conversion.

## Keep ownership distinct from device access

- `Fluid` owns capacity-sized columns; `particle_count()` selects the live
  prefix. New particle attributes must participate in the common compaction
  path so all columns retain the same particle ordering.
- `DeviceBuffer` and `HostBuffer` own storage. Kernel captures use raw pointers
  or lightweight views obtained through the memory helpers, not owning buffers
  or host smart pointers. Check the owner lifetime and invalidation after resize.
- [Source](../../../include/atlas/source/source.h) uses `HostVariant` because its
  leaves own buffers and move on the host. [Sink](../../../include/atlas/sink/sink.h)
  uses `DeviceVariant` for copyable device leaves. Extending a family also means
  updating its tag, union, variant case list, concept assertions, and forwarding
  operations; do not choose a variant solely to match another class's spelling.
- [TriangleMesh](../../../include/atlas/geometry/triangle_mesh.h) owns triangles,
  BVH, and query caches; `TriangleMeshView` and `Geometry` borrow that storage.
  Keep the mesh owner alive wherever a view is stored. Use the existing OBJ
  loader and supported cache-refresh operations when editing mesh data.

Use [parallel_for](../../../include/atlas/parallel/parallel_for.h) with the
appropriate execution policy. `ExecutionPolicy::device` means CUDA device work
in the CUDA build and host parallel work in TBB. Lambdas on that shared path
must retain the host/device annotations and capture only suitable values. Do
not infer that a `.cu` suffix requires a CUDA-only implementation.

## Preserve the step contract

`System::update()` runs `emit → search → allocate → solve → advect → remove`,
then increments the step. Search establishes membership consumed by solving;
removal compacts columns and invalidates old indices. During advection, particles
trace against start-of-step collider poses; collider Units advance afterward in
a separate pass. Keep motion and wall-reflection state consistent rather than
animating only a frontend copy.

For changed public state or physics, inspect affected constructors and callers,
module documentation, and the relevant tests before deciding what else needs
updating. Persistence and frontend adapters need changes only when the requested
API or stored behavior crosses those boundaries. The bootstrap's execution
restrictions still govern builds, tests, and generated headers; this skill does
not authorize running them.
