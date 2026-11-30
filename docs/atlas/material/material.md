# Material

A particle's species ID indexes a `Material` in the dictionary attached to its
[Fluid](../fluid/fluid.md). `MaterialDictionary` owns a `DeviceBuffer<Material>`.
DSMC kernels read the two partners' mass and scattering properties from this
table. The Maxwell–Boltzmann generator also uses it to obtain species masses.

## The leaves

`Molecule`, `Atom`, `Ion`, and `Neutron` are distinct types with the same eight
`float` fields, constructor arguments, and getters. `Solid` stores only mass.
All five leaves are trivially copyable and can be captured by value in a kernel.

```cpp
Molecule(float mass,                    // kg
         float translational_energy,    // J
         float rotational_energy,       // J
         float vibrational_energy,      // J
         float reference_diameter,      // m   (VHS/VSS d_ref)
         float reference_temperature,   // K   (VHS/VSS T_ref)
         float viscosity_index,         // -   omega; 0.5 = hard sphere
         float scattering_parameter);   // -   alpha; 1.0 = isotropic (VHS)
```

The last four fields are the Variable Hard Sphere / Variable Soft Sphere
(VHS/VSS) cross-section parameters the DSMC kernels consume. `_viscosity_index`
and `_scattering_parameter` carry in-class defaults `0.5f` / `1.0f` so a
default-constructed leaf is a hard sphere rather than a degenerate one.

`Solid` is the wall/boundary species. It stores only `mass()` and returns a
constant `1.0f` from every other getter.

## `ConceptMaterial` and the umbrella

`ConceptMaterial<M>` requires all eight getters, each returning exactly `float`.
Five `static_assert`s in `material.h` check every leaf conforms — adding a
property means adding a getter to the concept *and* to every leaf, or the build
breaks.

```cpp
template <typename M>
concept ConceptMaterial = requires(const M m) {
    { m.mass() }                   -> std::same_as<float>;
    { m.translational_energy() }   -> std::same_as<float>;
    { m.rotational_energy() }      -> std::same_as<float>;
    { m.vibrational_energy() }     -> std::same_as<float>;
    { m.reference_diameter() }     -> std::same_as<float>;
    { m.reference_temperature() }  -> std::same_as<float>;
    { m.viscosity_index() }        -> std::same_as<float>;
    { m.scattering_parameter() }   -> std::same_as<float>;
};
```

`Material` is a **`DeviceVariant`** umbrella — the trivially-copyable variant,
*not* `HostVariant` — because no leaf owns a `DeviceBuffer`; the whole point is
that a `Material` lives in a `DeviceBuffer<Material>` and is read inside device
kernels. It holds `MaterialType type` plus a raw `union` of the five leaves; the
special members are `= default` and trivially copyable *only because* every leaf
is. The comment in the header is explicit: do not add a leaf that owns a
resource.

```cpp
class Material final {
public:
    MaterialType type = MaterialType::molecule;
    union { Molecule molecule; Atom atom; Ion ion; Neutron neutron; Solid solid; };

    ATLAS_ALL_DEVICE Material() noexcept;                 // activates molecule
    template <typename Payload> explicit Material(const Payload&) noexcept;

    float mass() const noexcept;                          // and the seven others
};
```

Every getter dispatches through `MaterialVariant::visit(*this, Functor{}, 0.0f)`:
a plain visitor functor (e.g. `MaterialMass`) is invoked on whichever leaf
`type` selects. They are functors rather than lambdas specifically because nvcc
forbids an extended `__host__ __device__` lambda in class scope. The `0.0f` is a
fallback for a tag that matches no case, which cannot happen for a normalized
tag — `DeviceVariant::normalize` folds any out-of-range `type` back to
`molecule`. The leaf-payload constructor deduces the tag from the argument type
via `MaterialVariant::construct_payload`, so `Material m(Solid(mass))` just
works; a non-leaf argument trips a `static_assert` inside `DeviceVariant`.

Which getters actually feed physics (all reads are in the DSMC kernels under
`include/atlas/solver/dsmc/kernel/`, plus mass in the generator):

| Property | Read by |
|---|---|
| `mass` | `dsmc_scatter.h`, `variable_hard_sphere_kernel.h`, `maxwell_boltzmann_generator.cu:124` |
| `reference_diameter` | `hard_sphere_kernel.h`, `variable_hard_sphere_kernel.h` |
| `reference_temperature`, `viscosity_index` | `variable_hard_sphere_kernel.h` |
| `scattering_parameter` | `variable_soft_sphere_kernel.h` |
| `translational/rotational/vibrational_energy` | Snapshot serialization |

## `MaterialDictionary`

Owns the device species table as a `DeviceBuffer<Material>` where element `i` is
species `i`. It is **move-only** — copy is deleted because copying a
`thrust::device_vector` is a host→device→host round trip. It is a host-side
handle; only the buffer it wraps lives in device memory. Build it through the
nested `Builder`, which stages `Material`s in a `HostBuffer<Material>` (append
order = species id), then `build()` validates (at least one material, else
`std::runtime_error`), range-constructs the device buffer in a single upload,
and clears the staging buffer so the builder is reusable.

```cpp
auto dictionary = MaterialDictionary::builder()
    .with_material(Material(Molecule(m0, /* … */)))
    .with_materials(host_buffer)          // batch append, HostBuffer<Material>
    .build();                             // or .make_host_shared()
```

`Fluid` holds a `MaterialDictionaryHostPtr`
(`host_shared_ptr<MaterialDictionary>`); the DSMC solver reads
`fluid.materials()->materials()` and, if the fluid carries no dictionary,
refuses to solve (`DsmcSolver::solve` logs and returns).
`MaxwellBoltzmannGenerator` resolves per-species mass through the same handle.

<a id="deliberately-absent"></a>

<a id="current-limits-and-unused-declarations"></a>

## Material properties used by the solver

The DSMC kernels use the partners' mass and scattering properties. The snapshot
writer also preserves translational, rotational, and vibrational energy properties.
Collisions do not update those three material constants.

`Solid` stores mass and returns `1.0f` for its other getters. These finite,
nonzero placeholders satisfy the common device interface. A solid represents a
boundary. Use gas species when assigning materials to collision partners.

`Ion` and `Neutron` expose the same scalar properties as `Molecule`. Core and
Interactive can instantiate both through the shared interface. Electromagnetic
interactions and nuclear reactions would require additional state and physics.

<a id="extending"></a>

## Adding a material type or property

- **New leaf type.** Add a `MaterialType` enumerator, a leaf header satisfying
  `ConceptMaterial`, a union member in `Material`, and a `DeviceVariantCase` in
  the `MaterialVariant` alias binding the tag to that member. The leaf must be
  trivially copyable and own no resource, or `Material` stops being trivially
  copyable and the `= default` members become ill-formed. The
  `static_assert(ConceptMaterial<NewLeaf>)` line catches a missing getter at
  compile time.
- **New shared property.** Add the field + constructor parameter + getter to
  every leaf, add the requirement to `ConceptMaterial` (this is what forces you
  to touch all five leaves), add a visitor functor and a `visit`-based accessor
  on `Material`, and extend the serialization schema/round-trip if it must
  persist.
- **Divergent physics for `Ion`/`Neutron`.** Give the leaf its own fields and
  getter bodies; no umbrella change is needed as long as it still satisfies
  `ConceptMaterial`.

<a id="files"></a>

## Source files

| File | Role |
|---|---|
| [include/atlas/material/material_type.h](../../../include/atlas/material/material_type.h) | `enum class MaterialType : int { molecule, atom, ion, neutron, solid }` — the discriminant |
| [include/atlas/material/molecule.h](../../../include/atlas/material/molecule.h) | `Molecule` leaf — eight `float`s (polyatomic) |
| [include/atlas/material/atom.h](../../../include/atlas/material/atom.h) | `Atom` leaf — same eight fields (monatomic) |
| [include/atlas/material/ion.h](../../../include/atlas/material/ion.h) | `Ion` leaf — same eight fields (charged; charge not modelled) |
| [include/atlas/material/neutron.h](../../../include/atlas/material/neutron.h) | `Neutron` leaf — same eight fields (neutral nuclear) |
| [include/atlas/material/solid.h](../../../include/atlas/material/solid.h) | `Solid` leaf — mass only; all other getters return `1.0f` |
| [include/atlas/material/material.h](../../../include/atlas/material/material.h) | `ConceptMaterial`, the `Material` umbrella (`DeviceVariant`), the eight visitor functors, `MaterialVariant` |
| [include/atlas/material/material_dictionary.h](../../../include/atlas/material/material_dictionary.h) | `MaterialDictionary` (owns `DeviceBuffer<Material>`) + nested `Builder` |
| [src/atlas/material/material_dictionary.cu](../../../src/atlas/material/material_dictionary.cu) | `MaterialDictionary` / `Builder` out-of-line definitions |

---

[← Universe](../universe/universe.md) · [Contents](../../README.md) · [Geometry →](../geometry/geometry.md)
