# Simulation pipeline

A call to `System::update()` advances the simulation by one timestep. Particles
emitted at the beginning of the step can collide, move, and leave the domain
during that same step. The System increments its step counter after removal.

## Phases of one timestep

| Phase | Operation | Result used by later phases |
|---|---|---|
| 1. `emit` | Each Source appends particles to the live range. Its paired Generator fills their velocity and species. | Fluid contains the new particles as well as the survivors from the previous step. |
| 2. `search` | The spatial hashing searcher classifies live positions by grid cell. | Sorted indices, cell ranges, and the per-cell `number_particle` field describe current membership. |
| 3. `allocate` | The optional Codec reads cell temperature and particle count. | `allocated_solver` selects the solver for each cell. With no Codec the existing selections persist. |
| 4. `solve` | Solvers run in order, using cell membership and particle velocity and species. | Collision updates affect particle velocities and solver-owned cell statistics. |
| 5. `advect` | The System traces each particle's motion against the configured colliders. | Positions and reflected velocities are ready for sink evaluation. Collider Units advance after the particle traces finish. |
| 6. `remove` | Sinks evaluate positions and velocities. The System marks survivors and compacts the particle columns. | The new live range and `particle_count()` are ready for the next step. |

## Why the order matters

Search includes newly emitted particles so the collision kernels see the current
cell population. Allocation then supplies the cell's solver index before any
solver runs. Compaction can reorder every particle column, so search indices
computed before removal belong to that step's collision pass.

Moving boundaries also depend on this order. Source Units advance after
emission, collider Units after all particle traces, and sink Units after
removal. Every particle in the advection pass therefore sees the same
start-of-step collider poses. For a sweep longer than the engine tolerance
with no collision, the position advances by `velocity * dt`.

## Reading a completed step

Core exposes counts of particles spawned per source and removed per sink in
the most recent step. Interactive samples them after `update()` returns,
accumulates totals in the session, and passes both the sample and its statistics
to the optional CSV writer. The [System reference](../atlas/system/system.md)
covers individual phase methods and snapshot persistence.

---

[← Atlas architecture](overview.md) · [Contents](../README.md) · [Frontend boundaries →](frontends.md)
