# Atlas Engine handbook

## Contents

### Part I · Getting started

1. [Build dependencies](contributing/dependencies.md)
2. [Building Atlas](contributing/build.md)

### Part II · Engine architecture

3. [Atlas architecture](architecture/overview.md)
4. [Simulation pipeline](architecture/simulation-pipeline.md)
5. [Frontend boundaries](architecture/frontends.md)

### Part III · Core C++ reference

6. [Core C++ modules](atlas/README.md)

   - **Simulation state** · [System](atlas/system/system.md) · [Fluid](atlas/fluid/fluid.md) ·
     [Universe](atlas/universe/universe.md) · [Material](atlas/material/material.md)
   - **Geometry and boundaries** · [Geometry](atlas/geometry/geometry.md) · [Sync](atlas/sync/sync.md) ·
     [Unit](atlas/unit/unit.md) · [Source](atlas/source/source.md) · [Generator](atlas/generator/generator.md) ·
     [Collider](atlas/collider/collider.md) · [Sink](atlas/sink/sink.md)
   - **Cell collisions** · [Searcher](atlas/searcher/searcher.md) · [Codec](atlas/codec/codec.md) ·
     [Solver](atlas/solver/solver.md) · [Random](atlas/random/random.md) · [Sampling](atlas/sampling/sampling.md)
   - **Math and backend primitives** · [Core](atlas/core/core.md) · [Math](atlas/math/math.md) ·
     [Spatial](atlas/spatial/spatial.md) · [Container](atlas/container/container.md) ·
     [Buffer](atlas/buffer/buffer.md) · [Memory](atlas/memory/memory.md) ·
     [Parallel](atlas/parallel/parallel.md) · [Scan](atlas/scan/scan.md)
   - **Snapshots and diagnostics** · [Serialization](atlas/serialization/serialization.md) ·
     [Logging](atlas/logging/logging.md)

### Part IV · Frontends

7. [Python bindings](frontends/python.md)
8. [Interactive execution and rendering](frontends/interactive.md)

### Part V · Contributing

9. [Contributing a change](contributing/workflow.md)
10. [Coding style](contributing/coding-style.md)
11. [Testing Atlas](contributing/testing.md)

### Part VI · Operations

12. [Docker images](operations/docker.md)
13. [Continuous integration](operations/ci.md)
14. [Releases and publication](operations/releases.md)

## Worked examples

- [Project quick starts](../README.md#choose-a-workflow)
- [Numbered examples and build targets](../examples/README.md)
- [Dynamic intake with moving wings](../examples/interactive/02_intake/README.md)
