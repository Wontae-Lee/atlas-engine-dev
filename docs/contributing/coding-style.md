# Coding style

The project's [.clang-format](../../.clang-format) defines whitespace and
wrapping. The [Core module guides](../atlas/README.md) document the builders,
dispatch, and ownership conventions used by each module.

## Implementation and file layout

Keep the steps of an algorithm visible at the call site. Put helpers beside
the type that owns the behavior. Extract a helper when it has a distinct role,
such as a kernel, builder, interaction, or policy. Give it a name that explains
the operation.

Follow the nearest sibling module when laying out a class. Core headers use
`#pragma once` and `.h` declarations. Definitions usually live in a matching
`.cu` file under `src/atlas/`. A few host-only modules use `.cpp`. Keep
header-inline device code and internal helpers in the owning module. The
[Core primitives file map](../atlas/core/core.md) illustrates the pairing.

## Names and declarations

| Element | Convention |
|---|---|
| Types | Use `PascalCase`. Keep established domain acronyms such as `BVH`, `LBVH`, `SAHBVH`, and `AABB`. |
| Functions and variables | Use `snake_case`. Private data members generally begin with an underscore. |
| Counts | Use the suffix `_count` for methods, fields, and locals, as in `particle_count` and `species_count`. |
| Function declarations | Place pointer and reference symbols next to the type. Put the function return type on the preceding line and indent with four spaces. |

Use the class context to keep names short. For example, `apply_collision`
identifies the operation at the call site. When an algorithm has several steps,
give each step a verb that describes its role. A public type, method, or header
rename requires a migration plan.

## Class layout

Order member functions by role. Start with constructors and the destructor,
follow with the core operations, and finish with setters and getters. Follow
the nearest sibling for member storage. Otherwise group members by type in
the order `bool`, integer, floating-point, `HostBuffer<T>`, then
`DeviceBuffer<T>`.

### Construction and numeric settings

Supply known initial values to the constructor or existing builder. When adding
a configurable field, follow it through the object member, constructor, builder
setter and storage, validation, and `build()`. Preserve the builder's documented
reuse or reset behavior. If zero or false is a valid setting and absence changes
behavior, represent absence explicitly with `std::optional<T>`.

For motion and single-precision geometry use `float`, matching literals such as
`0.5f`, and existing constants and pose operations. Counts, indices, seeds,
and interface values keep their own types. Use an explicit conversion at the
boundary where it is required. See [Unit construction](../../src/atlas/unit/unit.cu)
and [math constants](../../include/atlas/math/constants.h).

## Control flow and state ownership

Place validation where the object owns the contract. A guard may update state
owned by its algorithmic step. Shared solver, universe, fluid, and searcher
state must be changed by the step responsible for it. If an algorithm repairs
state by resetting, zeroing, or clamping a value, make that behavior explicit.

Review changes to solver behavior, memory layout, and ownership in the context
of the [solver phase that uses the data](../atlas/solver/solver.md). Remove
temporary logging, assertions, counters, timing code, and instrumentation-only
fields before merging.

## Core documentation

New and changed code under `include/atlas/` and `src/atlas/` carries English
Doxygen documentation.

### Declaration and member comments

Document public and protected functions, free functions, types, concepts,
enumerators, macros, template parameters, and data members. Select the Doxygen
tags that explain the declaration, including `@brief`, `@param`, `@tparam`,
`@return`, `@throws`, `@note`, `@warning`, and `@see`.

Use `/** ... */` for multiline documentation. A one-line note preceding a
declaration uses `///`. A trailing note on a member or enumerator uses `///<`.
This constructor comment describes the coordinate frame and what happens to
its arguments.

```cpp
/**
 * @brief Constructs a static Unit from a geometry and a pose, with no kinematics.
 *
 * The resulting body has no velocity or acceleration, so @ref update leaves
 * it fixed. Both arguments are moved in.
 *
 * @param geometry The collision shape, in its local frame.
 * @param sync     The local-to-world pose to place it at.
 */
```

Describe units, valid ranges, and the meaning of null arguments or zero
counts. For views and buffers, give the owner and lifetime. For shared
host/device functions, identify where execution is valid. The [Unit
declarations](../../include/atlas/unit/unit.h) show how these details fit
alongside the constructors and accessors.

### Algorithm comments

Inside functions, use `//` to explain phase boundaries, host/device transitions,
numerical guards, and compiler workarounds. Document deliberate physical
approximations and default values where someone implementing the equation
would expect a different result. Examples include the dropped NTC remainder,
the `1.0f` fallback for absent Solid properties, and the bounds check where a
species ID selects the destination of an atomic write.

## Backend portability

Use `DeviceBuffer<T>`, `HostBuffer<T>`, `device_shared_ptr<T>`, and
`parallel_for<ExecutionPolicy>(...)` in shared code. Give device-reachable
code the attributes defined in `core/macros.h`. Where backend-specific code
is necessary, use the configured `ATLAS_BACKEND_CUDA` or `ATLAS_BACKEND_TBB`
boundary. CMake defines exactly one. See the [architecture overview](../architecture/overview.md)
and the [toolchain selection](build.md#select-a-toolchain).

## Runnable examples

Use [the intake example](../../examples/interactive/02_intake/main.cpp) as the
writing standard for every example frontend. Keep settings, construction,
execution, and cleanup visible in source order in the language's entry point.
Place a short comment above a stage when readers need to understand its
purpose, units, or ordering. Use supported JSON fields in Interactive, Core
builders in C++, and the Python binding's public API in Python.

Keep one-use setup, case selection, and reporting simple. Add a CLI, progress
display, or exception wrapper when that behavior is part of the requested
example. The existing C++ and Python template and cylinder programs still
accept step counts. Their READMEs describe those commands for running the
current versions. See the [examples index](../../examples/README.md) for the
available cases and targets.

---

[← Contributing a change](workflow.md) · [Contents](../README.md) · [Testing Atlas →](testing.md)
