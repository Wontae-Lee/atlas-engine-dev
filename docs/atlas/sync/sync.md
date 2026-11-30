# Sync

`Sync` represents a rigid pose with a translation and an orientation quaternion.
It caches both the rotation matrix and its transpose so point, direction, and
ray queries can transform between local and world coordinates.

A [Unit](../unit/unit.md) pairs the pose with a shape. Sources map their cached
sample points into world coordinates for emission. Sinks transform particle
positions into the shape's frame for containment tests. Colliders transform
particle rays into that frame for intersection.

<a id="the-type-and-why-it-has-this-shape"></a>

## Pose representation

`Sync` is **not** a tagged-union module. There is one concrete type, no
`DeviceVariant`/`HostVariant` umbrella and no leaves, because a pose has exactly
one representation. What it shares with the union modules is the reason it can be
captured by value into a device lambda: it is trivially copyable, owns no external
resource, and every accessor is annotated `ATLAS_ALL_DEVICE` (`__host__
__device__`). `Unit` embeds a `Sync` *by value* (`unit.h:402`), and the source
kernels copy the pose out of the unit into a local `Sync` so the device lambda
captures the transform rather than a reference to the host-side unit
(`src/atlas/source/surface_source.cu:89`).

```cpp
class Sync final {
public:
    Float3 translation;                  ///< World-space position of the body origin.
    Quaternion orientation;              ///< Body orientation; assumed unit.
    Float3x3 orientation_matrix;         ///< Cached local-to-world rotation.
    Float3x3 inverse_orientation_matrix; ///< Cached world-to-local rotation (transpose).
};
```

### The matrix cache and its invariant

The two matrices are a cache derived from `orientation`. The invariant is that
after any write to `orientation` you must call `rebuild_matrices()` to restore
consistency. The setters (`set_orientation`, `set_pose`) and the constructor do
this for you; the members are public so a caller that writes `orientation`
directly can rebuild the cache itself. `Unit::rotate` left-multiplies the
quaternion, normalizes the result, and calls `set_orientation` to refresh both
matrices.

The inverse is stored as the plain transpose. That is only a valid inverse while
the quaternion stays unit, so the whole design rests on the unit-quaternion
assumption. The Builder rejects the zero quaternion but does **not** renormalize
a non-unit one.

<a id="not-implemented"></a>

### Transform API

Every transform comes in two forms: an out-parameter form (`void f(in, out&)`,
no temporary in hot device code) and a value-returning convenience overload that
just calls the out-parameter form. Points get rotate-then-translate; directions
get rotate only (translation-invariant free vectors); rays transform the origin
as a point and the direction as a vector, preserving parameterization. The actual
arithmetic lives in `atlas::rotate_translate` / `rotate_subtract` / `rotate`
(from `math/math.h`), so `Sync` is only the pose bookkeeping around those.

| Method | Direction | Applies |
|---|---|---|
| `sync_to_world(point)` | local → world | `M * p + t` |
| `sync_to_local(point)` | world → local | `Mᵀ * (p - t)` |
| `sync_dir_to_world(dir)` | local → world | `M * d` |
| `sync_dir_to_local(dir)` | world → local | `Mᵀ * d` |
| `sync_to_world(ray)` / `sync_to_local(ray)` | both | origin as point, direction as vector |

### Builder

`Sync::Builder` is the standard project builder: one fluent setter
(`with_rigid_pose`), a private `validate()` that throws, and the terminals
`build()` (value) and `make_host_shared()`. The default staged pose is the
identity (`_translation = 0`, `_orientation = (1,0,0,0)`), so a Sync can be built
with no setter call. `validate()` throws `std::runtime_error` on a non-finite
translation, a non-finite orientation, or the zero quaternion. `make_host_shared`
returns a `SyncHostPtr` suitable for `Unit::Builder::with_sync`.

<a id="deliberately-absent"></a>

## Pose inputs

Supply a normalized quaternion for a rigid rotation. The builder checks for
finite components and rejects the zero quaternion. It stores the input
orientation as supplied. Scale is outside the rigid transform represented by
`Sync`.

`Unit::Builder::with_sync` accepts a host shared pointer and copies the pose.
Later changes to that input object do not change the Unit.

<a id="extending"></a>

## Adding a transform

- **Add a transform** (e.g. transform a plane or an AABB): add the out-parameter
  form plus a value-returning overload that delegates to it, annotate both
  `ATLAS_ALL_DEVICE ATLAS_FORCE_INLINE`, and route the math through the existing
  `math/math.h` free functions so the pose type stays pure bookkeeping. Keep the
  local↔world pair symmetric (both directions) even if only one is needed yet —
  that symmetry is why several methods currently sit unused.
- **Add a builder input** (e.g. accept Euler angles): add a `with_*` setter that
  stages into a private field, extend `validate()` to throw on the new failure
  mode, and construct through the existing `Sync(translation, orientation)`
  constructor so `rebuild_matrices()` runs exactly once. Nothing is caught by a
  `static_assert`; correctness rests on `validate()` throwing and on the
  unit-quaternion assumption holding.
- **Mutating the pose after build**: prefer the existing setters, or write
  `translation` / `orientation` directly and call `rebuild_matrices()` yourself
  after touching `orientation` — the setter keeps both matrices in sync.

<a id="files"></a>

## Source files

| File | Role |
|---|---|
| [include/atlas/sync/sync.h](../../../include/atlas/sync/sync.h) | The `Sync` value type, its transform methods, and the nested host-side `Builder`; the `SyncHostPtr` / `SyncDevicePtr` aliases. |
| [src/atlas/sync/sync.cu](../../../src/atlas/sync/sync.cu) | Out-of-line definitions of `Sync::builder`, `Builder::with_rigid_pose`, `Builder::validate`, `Builder::build`, and `Builder::make_host_shared`. |

---

[← Geometry](../geometry/geometry.md) · [Contents](../../README.md) · [Unit →](../unit/unit.md)
