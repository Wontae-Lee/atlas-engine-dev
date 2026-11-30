# Atlas architecture

A simulation has two kinds of state. Particles carry properties such as position
and velocity as they move. The surrounding grid holds properties such as the
number of particles and the solver assigned to each cell. Atlas Core owns both
and advances them together in C++. Its public interfaces are in
[`include/atlas/`](../../include/atlas/) and their implementations are in
[`src/atlas/`](../../src/atlas/).

## Who owns each part of a simulation?

| Component | Responsibility |
|---|---|
| [Fluid](../atlas/fluid/fluid.md) | Stores one fixed-capacity column per particle property. The first `particle_count()` entries in each column belong to live particles. |
| [Universe](../atlas/universe/universe.md) | Owns the spatial grid and cell fields. Fluid and Universe both expose state by column type. |
| Source, Generator, Collider, Sink, Codec, Solver | Define how particles enter, collide, leave, or are assigned to a solver. Most dispatch to concrete policies through [tagged unions](../atlas/core/core.md) on TBB and CUDA. |
| [System](../atlas/system/system.md) | Owns the Fluid, Universe, searcher, policies, and timestep. A call to `update()` advances them through the [six simulation phases](simulation-pipeline.md). |

## Construction and validation

Build the particle state and the grid before assembling a System.
`Fluid::Builder` checks the lengths of the initial live columns, particle
capacity, statistical weight, and material indices. `Universe::Builder` derives
the grid, checks its dimensions and cell count, and installs the initial cell
columns. Each policy builder enforces the rules for its parameters. Material
leaves are direct value types. The dictionary builder requires a nonempty
collection but accepts material entries without checking every physical property.

`System::Builder` requires a Fluid, a Universe, a positive timestep, a non-null
entry for each configured solver, and one generator per source. On success, the
System takes ownership of the assembled objects and provisions the cell states
its solvers require.

Interactive reaches those builders through `CoreFactory`, also called
`SystemFactory`. Its JSON decoder checks field types, shapes, and required
fields. The factory translates the decoded configuration into builder calls.
Both `validate` and `create` therefore report the same Core construction errors.
See the [simulation configuration](../frontends/interactive.md#simulation-json).

## Ownership boundaries

Host smart pointers keep policies and shared resources alive. Backend buffers
own simulation data. A view or raw pointer borrows its owner's storage and is
valid only while that storage stays in place. For example, a geometry view
borrows the triangle and BVH buffers from a host-owned `TriangleMesh`. Its
buffers live in host memory on TBB and in device memory on CUDA.

Consumers access live state through the System's Fluid and Universe. Python and
Interactive decide when to analyze, serialize, report, or render that state.
Core's update loop runs independently of these decisions. See the
[frontend boundaries](frontends.md) for ownership on the application side.

---

[← Building Atlas](../contributing/build.md) · [Contents](../README.md) · [Simulation pipeline →](simulation-pipeline.md)
