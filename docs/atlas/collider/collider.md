# Collider

A collider resolves a particle's encounter with a moving wall. Its Unit supplies
the shape, pose, and surface velocity. During [advection](../system/system.md#advect),
the System tests the swept path against collider bounds, resolves the nearest
hit, then advances the walls after tracing the particle population.

<a id="design"></a>

## Wall queries and reflection

`Collider` is a **`DeviceVariant`** (see `core/device_variant.h`): a `type` tag
plus a `union` of leaf colliders. Because every leaf is trivially copyable, the
whole `Collider` is trivially copyable and can live in a `DeviceBuffer<Collider>`
and dispatch on the device.

<a id="leaf-contract--conceptcollider"></a>

### Leaf contract

Each leaf satisfies [`ConceptCollider`](../../../include/atlas/collider/collider.h).

| Operation | Contract |
|---|---|
| `bound() → const AABB&` | Supplies the cached world-space bounding box used to cull walls before tracing. An invalid box, as for an infinite plane, bypasses this culling step. |
| `trace(position, velocity, dt) → HitSurface` | Tests the particle sweep against the Unit's geometry and returns a world-space hit or a miss. |
| `collide(hit, position, velocity, dt)` | Resolves the chosen hit and updates the particle's position and velocity in place. |
| `advance(dt)` | Advances the Unit pose. The isothermal leaf also refreshes its cached world bound for the next step. |

The System owns the per-particle loop. All particles in a step see the same
initial wall pose. Relative motion at the hit uses the wall's surface velocity.

### `IsothermalCollider`

`IsothermalCollider` owns a `Unit` by value and the reflection parameters
`momentum_accommodation_coefficient`, `restitution`, `diffuse_sampling`. Its
`reflect()` blends specular and cosine/uniform-diffuse reflection weighted by the
momentum accommodation coefficient. Surface velocity is taken from the unit via
`Unit::surface_velocity(point)`.

Constructed through `IsothermalCollider::Builder`
(`with_unit`, `with_momentum_accommodation_coefficient`, `with_restitution`,
`with_diffuse_sampling`), then wrapped: `Collider c(isothermal);`.
`Builder::validate()` requires a Unit, finite accommodation in `[0, 1]`, and
finite non-negative restitution. `build()` moves the Unit into the collider and
resets staged values. The collider owns that Unit by value; `System` stores
colliders in a backend buffer and exposes read-only pose snapshots to consumers.

<a id="adding-a-leaf"></a>

## Adding a collider

1. Write a trivially-copyable leaf satisfying `ConceptCollider` (own a `Unit`,
   implement `bound`, `trace`, `collide`, and `advance`, add a `Builder`).
2. Add its `enum` value to `ColliderType`.
3. Add the union member and a `DeviceVariantCase` to `ColliderVariant`.
4. Add `static_assert(ConceptCollider<NewLeaf>);`.

Because leaves are trivially copyable, `DeviceVariant` is the correct umbrella
here (contrast `Source`, which needs `HostVariant`).

<a id="files"></a>

## Source files

| File | Role |
|---|---|
| [include/atlas/collider/collider.h](../../../include/atlas/collider/collider.h) | `Collider` umbrella (`DeviceVariant`) + `ConceptCollider` |
| [include/atlas/collider/collider_type.h](../../../include/atlas/collider/collider_type.h) | `enum class ColliderType` |
| [include/atlas/collider/isothermal_collider.h](../../../include/atlas/collider/isothermal_collider.h) | `IsothermalCollider` leaf + `Builder` |
| [include/atlas/collider/diffuse_sampling.h](../../../include/atlas/collider/diffuse_sampling.h) | `enum class DiffuseSampling` |
| [src/atlas/collider/isothermal_collider.cu](../../../src/atlas/collider/isothermal_collider.cu) | `IsothermalCollider::Builder` implementation |

---

[← Generator](../generator/generator.md) · [Contents](../../README.md) · [Sink →](../sink/sink.md)
