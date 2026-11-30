# Codec

A `Codec` selects the solver for each cell during the [allocation phase](../system/system.md#allocate).
`KnudsenCodec` estimates a Knudsen number from the cell's particle count and
writes the chosen solver index into `UniverseAllocatedSolverState`.

The move-only `Codec` dispatches on the host through `HostVariant`. Its
`KnudsenCodec` leaf holds the four representative scalars and split thresholds
by value, so the allocation kernel can capture the leaf directly.

## `allocate`

`allocate()` computes a Knudsen number and writes a solver index in the same
kernel. The intermediate Knudsen number stays local to each cell's computation.

```cpp
void allocate(const UniverseTemperatureState* temperature,
              const UniverseNumberParticleState* number_particle,
              UniverseAllocatedSolverState* allocated_solver) const;
```

`KnudsenCodec` reads `number_particle` and writes `allocated_solver` in place.
It returns immediately if either pointer is null, if the output is empty, or if
the two buffers have different lengths. The `temperature` argument belongs to
the shared codec interface. This leaf ignores it and accepts a null pointer.

## `KnudsenCodec`

Each grid cell uses the same two host/device functions and representative values.

```cpp
float knudsen_number(float particle_count) const;   // uses the four representative scalars
int   solver_index(float kn) const;                 // buckets against _kn_split
```

`knudsen_number` turns the cell's particle count into a number density
(`particle_count * representative_statistical_weight / representative_cell_volume`),
derives the mean free path from the collision cross-section, and divides by the
characteristic length. `solver_index` then buckets that number against the split
table, yielding one of five solver indices. It counts the thresholds the value
meets or exceeds via a `!(kn < split)` test, so a NaN `kn` — for which every
comparison is false — advances at every threshold and saturates to `split_count`.

The split table is **fixed** at `{0.01, 0.1, 1.0, 10.0}` — `split_count` is a
`static constexpr int` of 4 and there is no way to override it. It lives in a
`Container<float, split_count>`, not a `DeviceBuffer<float>`, because the leaf
must be **trivially copyable** for the device lambda to capture it, exactly as
the collider leaves are.

`allocate()` copies the leaf into the kernel and calls both:

```cpp
const KnudsenCodec codec = *this;
parallel_for<ExecutionPolicy::device>(0, cell_count, [=] ATLAS_ALL_DEVICE(const int cell) {
    allocated_solver_ptr[cell] = codec.solver_index(codec.knudsen_number(number_particle_ptr[cell]));
});
```

```cpp
auto codec = KnudsenCodec::builder()
    .with_representative_characteristic_length(1.0f)
    .with_representative_collision_cross_sectional_area(1.0f)
    .with_representative_statistical_weight(fluid.statistical_weight())
    .with_representative_cell_volume(universe.cell_volume())
    .build();
```

All four scalars are **representative values** standing in for the whole domain,
so the leaf holds them by value instead of chasing a handle each step.

## `Codec`

```cpp
template <typename C>
concept ConceptCodec = requires(const C codec,
                                const UniverseTemperatureState* temperature,
                                const UniverseNumberParticleState* number_particle,
                                UniverseAllocatedSolverState* allocated_solver) {
    { codec.allocate(temperature, number_particle, allocated_solver) } -> std::same_as<void>;
};

class Codec {
public:
    CodecType type;
    union { KnudsenCodec knudsen; };
    void allocate(...) const;              // dispatch via HostVariant::apply
};
```

`Codec` is **move-only** (copy is deleted) with move/destroy delegated to
`HostVariant`. Construct from a leaf: `Codec c(KnudsenCodec::builder()…build());`

<a id="adding-a-leaf"></a>

## Adding a codec

Add a `CodecType` value, a leaf header (implement `allocate`, add a `Builder`), a
union member and a `HostVariantCase`. The `static_assert(ConceptCodec<…>)` in
`codec.h` catches a missing or mistyped `allocate`.

<a id="files"></a>

## Source files

| File | Role |
|---|---|
| [include/atlas/codec/codec.h](../../../include/atlas/codec/codec.h) | `ConceptCodec` + `Codec` umbrella (`HostVariant`) |
| [include/atlas/codec/codec_type.h](../../../include/atlas/codec/codec_type.h) | `enum class CodecType { knudsen }` |
| [include/atlas/codec/knudsen_codec.h](../../../include/atlas/codec/knudsen_codec.h) | `KnudsenCodec` leaf + `Builder` |
| [src/atlas/codec/knudsen_codec.cu](../../../src/atlas/codec/knudsen_codec.cu) | leaf + `Builder` implementation |

---

[← Searcher](../searcher/searcher.md) · [Contents](../../README.md) · [Solver →](../solver/solver.md)
