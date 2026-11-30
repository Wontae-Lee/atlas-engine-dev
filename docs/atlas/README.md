# Core C++ modules

The [C++ template](../../examples/cpp/00_template/main.cu) builds a simulation
from Core objects. Start with the objects a simulation owns, then follow how
particles enter the domain, collide, and leave. The final sections cover the
primitives these algorithms share and the state a caller can inspect or save.

<a id="follow-a-particle-through-one-step"></a>

## Simulation state

One call to `System::update()` runs emit, search, allocate, solve, advect, and
remove. The [simulation pipeline](../architecture/simulation-pipeline.md)
identifies the inputs and outputs of each phase.

| Module | Subject |
|---|---|
| [System](system/system.md) | Assemble a simulation, advance a timestep, and access the resulting state. |
| [Fluid](fluid/fluid.md) | Store particle attributes in parallel arrays and compact the survivors after removal. |
| [Universe](universe/universe.md) | Define the uniform grid and its per-cell fields. |
| [Material](material/material.md) | Look up a particle species by ID and supply its mass and collision parameters. |

## Geometry and boundaries

A boundary combines a local shape with a pose and a rule for interacting with
particles. An emitter also needs a generator to initialize the particles it adds.

| Module | Subject |
|---|---|
| [Geometry](geometry/geometry.md) | Query primitive shapes and triangle meshes in local coordinates. |
| [Sync](sync/sync.md) | Transform points, directions, and rays between local and world coordinates. |
| [Unit](unit/unit.md) | Place a shape in the world and prescribe its translation, rotation, or angular oscillation. |
| [Source](source/source.md) | Append particle positions sampled from a surface or volume. |
| [Generator](generator/generator.md) | Assign velocities and species to the slots the source just filled. |
| [Collider](collider/collider.md) | Trace a particle's motion and reflect it in the moving wall's frame. |
| [Sink](sink/sink.md) | Identify particles that reach a removal surface, volume, or traced boundary. |

## Cell collisions

Before a solver can collide a pair, it needs to know which particles share a
cell. An optional codec assigns solvers by cell. The last two modules supply
the random draws used to select partners and sample scattering angles.

| Module | Subject |
|---|---|
| [Searcher](searcher/searcher.md) | Classify particles by cell and expose the index ranges a solver can traverse. |
| [Codec](codec/codec.md) | Map a cell's estimated Knudsen number to a solver index. |
| [Solver](solver/solver.md) | Select collision candidates, apply the DSMC kernel, and update velocities. |
| [Random](random/random.md) | Seed a reproducible stream and draw uniform values. |
| [Sampling](sampling/sampling.md) | Sample indices, species, velocities, and directions from random inputs. |

<a id="supporting-modules"></a>

## Math and backend primitives

The same simulation algorithms run on the TBB and CUDA backends. These modules
define the values a kernel can capture, how it accesses storage, and which
operations dispatch to each backend.

| Module | Subject |
|---|---|
| [Core utilities](core/core.md) | Dispatch a tagged union on the host or inside a device kernel. |
| [Math](math/math.md) | Work with vectors, matrices, quaternions, and scalar constants. |
| [Spatial](spatial/spatial.md) | Intersect rays with bounds and build acceleration structures for triangle meshes. |
| [Container](container/container.md) | Store fixed-size arrays inline or own typed state objects on the host. |
| [Buffer](buffer/buffer.md) | Own a variable-size array on the host or the selected backend. |
| [Memory](memory/memory.md) | Manage object lifetimes, obtain kernel pointers, and transfer data. |
| [Parallel](parallel/parallel.md) | Run loops, fills, sorts, and atomic updates under an execution policy. |
| [Scan](scan/scan.md) | Turn per-element counts into exclusive offsets. |

## Snapshots and diagnostics

| Module | Subject |
|---|---|
| [Serialization](serialization/serialization.md) | Save particle and grid snapshots, decode them on the host, and restore their Core objects. |
| [Logging](logging/logging.md) | Configure diagnostic output and use the host-side error guards. |

---

[← Frontend boundaries](../architecture/frontends.md) · [Contents](../README.md) · [System →](system/system.md)
