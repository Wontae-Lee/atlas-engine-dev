# Source

A `Source` appends positions to the [Fluid](../fluid/fluid.md) during emission.
It samples a surface or volume once in its [Unit](../unit/unit.md)'s local
coordinates and transforms those points at the current pose for each emission.
The paired [Generator](../generator/generator.md) initializes velocities and
species for the same particle slots.

<a id="why-hostvariant-not-devicevariant"></a>

## Source ownership

Each source owns a Unit and a cache of local sample points. On CUDA the cache is
a `thrust::device_vector<Float3>` whose lifetime is managed on the host.
`Source` therefore stores its leaf in a move-only `HostVariant`. Its `spawn`
and `advance` methods dispatch to the selected leaf on the host.

### Leaf contract — `ConceptSource`

```cpp
template <typename S>
concept ConceptSource = requires(S s, const S cs, FluidPositionState* p, std::size_t off, float dt) {
    { cs.spawn(p, off) } -> std::same_as<int>;
    { s.advance(dt) }    -> std::same_as<void>;
};
```

Each leaf owns a `Unit`, a `tolerance`, a `spacing`, and the
`DeviceBuffer<Float3>` cache. The cache is built **once** at `build()` time:
grid-sample the geometry bound (`sample_axis_count(lower, upper, spacing)`) and
keep the points passing the leaf's predicate:

| Leaf | accept predicate |
|---|---|
| `SurfaceSource` | `geometry().is_on_surface(local, tolerance)` |
| `VolumeSource`  | `geometry().is_inside(local, tolerance)` |

`spawn(positions, offset)` launches a **device** kernel: for each cached local
point it writes `unit.sync().sync_to_world(point)` into `positions->data()` at
`offset + i` and returns the number written. `advance(dt)` advances the unit; the
cache is in local space so it stays valid.

Both leaf builders take a `Unit`, `tolerance`, and `spacing`.
`Builder::validate()` requires a Unit, finite non-negative tolerance, and finite
positive spacing. `build()` moves the Unit into the source, creates its sample
cache, and resets the builder. The resulting `Source` owns its cache; the
spawn kernel borrows its buffer during the call.

## Emission flow

`System::emit()` visits source/generator pairs in their configured order. Each
source appends as many positions as fit in the fluid's free slots. The paired
generator initializes velocity and species for exactly those slots. When the
buffer fills, subsequent sources emit zero particles for that step.

After updating the live particle count, the system advances all source Units by
`dt`. The next emission uses the new pose with the same local sample cache.
If the fluid lacks a position state, the phase returns before emission or motion.

<a id="files"></a>

## Source files

| File | Role |
|---|---|
| [include/atlas/source/source.h](../../../include/atlas/source/source.h) | `Source` umbrella (`HostVariant`) + `ConceptSource` |
| [include/atlas/source/source_type.h](../../../include/atlas/source/source_type.h) | `enum class SourceType { surface, volume }` |
| [include/atlas/source/surface_source.h](../../../include/atlas/source/surface_source.h) | `SurfaceSource` leaf + `Builder` |
| [include/atlas/source/volume_source.h](../../../include/atlas/source/volume_source.h) | `VolumeSource` leaf + `Builder` |
| [src/atlas/source/*.cu](../../../src/atlas/source) | leaf `Builder` + cache build + spawn kernel |

---

[← Unit](../unit/unit.md) · [Contents](../../README.md) · [Generator →](../generator/generator.md)
