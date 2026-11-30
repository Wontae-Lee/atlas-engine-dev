# Core

A tagged union stores one active concrete type, called a *leaf*, and an enum
that identifies it. For example, a `Sink` can hold a surface, volume, or tracing
sink. Atlas uses `DeviceVariant` and `HostVariant` to construct and visit these
leaves. The class that owns the tag and union is called the *umbrella*.

Select the dispatcher according to where the umbrella must run and what its
leaves own. `macros.h` defines the `ATLAS_HOST`, `ATLAS_DEVICE`, and
`ATLAS_ALL_DEVICE` qualifiers for these execution spaces.

## The storage contract

Both dispatchers are **stateless** helper templates — they hold no data of their
own. The umbrella class owns the storage and must expose two things by public
name:

- a data member literally named `type`, of the discriminant enum, and
- an anonymous `union` with one member per leaf.

Each *arm* of a variant is a `DeviceVariantCase<TagValue, Member>` (or
`HostVariantCase`) that pairs an enumerator with a **pointer-to-member** into that
union, e.g. `DeviceVariantCase<SinkType::surface, &Sink::surface>`. The dispatcher
recovers the umbrella type and the leaf payload type from the pointer-to-member
via `member_pointer_traits`, so it never needs those spelled out separately.

`DefaultTag` is the third template parameter. Construction normalizes an
unrecognized tag to this case, so the case must appear in the list. A query
on an existing umbrella visits the member named by its stored tag. If that tag
matches no case, `visit` returns the caller's fallback.

<a id="the-decision-rule"></a>

## Choosing a dispatcher

Use `DeviceVariant` when a kernel needs to capture or dispatch the umbrella.
Its leaves must be trivially copyable and support device operations. `Sink`,
`Collider`, `Material`, `Geometry`, and `DsmcKernel` satisfy this contract.

Use `HostVariant` for a move-only umbrella that selects and invokes its leaf on
the host. For example, `Source` and `Generator` leaves own backend buffers
whose CUDA copy operations run only on the host. `Codec` also dispatches on the
host. Its `KnudsenCodec` leaf is trivially copyable, so the leaf can be captured
by its own allocation kernel.

The distinction affects where a caller can store the object. A `DeviceVariant`
umbrella can travel by value in a `DeviceBuffer` or a device lambda. A
`HostVariant` umbrella stays on the host and can pass pointers or copyable
values to the kernels it launches.

## Operations

`DeviceVariant<Owner, Tag, DefaultTag, Cases...>` exposes:

| Method | Effect |
|---|---|
| `contains(tag)` | `true` iff some arm has that tag. |
| `normalize(tag)` | `tag` if `contains(tag)`, else `DefaultTag` — the total-dispatch guard. |
| `construct(owner, tag, args…)` | Sets `owner.type = normalize(tag)`, then placement-news the matching leaf from `args`. **Assumes no member is currently active** (initialization, not reassignment). |
| `construct_payload(owner, payload)` | Deduces the arm from the leaf's *type* and copies it in; an unsupported type is a `static_assert` failure. |
| `copy_construct(owner, other)` | Copies `other`'s active leaf into an uninitialized `owner`. |
| `assign(owner, other)` | Self-assign is a no-op; otherwise `destroy` then `copy_construct`, so the active tag may change. |
| `destroy(owner)` | Runs the active leaf's destructor; `owner.type` is left unchanged and must not be used to read storage until a leaf is reconstructed. |
| `visit(owner, visitor, fallback)` | Returns `visitor(active leaf)`, or `fallback` if the tag matches no arm. Const leaf. |
| `apply(owner, visitor)` | Invokes `visitor` on the active leaf for a side effect (mutable and const overloads); silently skips if the tag matches no arm. |
| `visit_type(tag, visitor, fallback)` | Dispatches on a tag with *no object in hand*, passing a `type_tag<payload>` so the visitor can recover the leaf type for a size/type query. |

`HostVariant<Owner, Tag, DefaultTag, Cases...>` mirrors that surface —
`contains`, `normalize`, `construct` (perfect-forwarding), `construct_payload`
(matches on the *decayed* payload type), `destroy`, `visit`, and both `apply`
overloads — but **replaces the copy path with a move path**, because its leaves
are move-only:

| Method | Effect |
|---|---|
| `move_construct(owner, other)` | Sets `owner.type = other.type` **verbatim (not normalized)** and move-constructs the matching leaf from `other`'s. |
| `move_assign(owner, other)` | Self-move is a no-op; otherwise `destroy(owner)` then `move_construct`, so the active tag may change. |

There is deliberately no `copy_construct` / `assign` on `HostVariant`: the leaves
are move-only by construction, which is the entire reason this variant exists.

### `DeviceTypeSwitch` — type-only dispatch, no storage

`device_variant.h` also ships `DeviceTypeSwitch<Tag, DefaultTag, Cases...>`, whose
arms are `DeviceTypeCase<Tag, TagValue, Payload>` — a tag paired with a *type*, and
no pointer-to-member and no union. It maps tags to types with no object involved:

- `visit(tag, visitor, fallback)` — dispatch on a runtime tag, handing the visitor
  a `type_tag<payload>`;
- `holds<Payload>` — compile-time predicate: is this type one of the arms?
- `tag_of<Payload>()` — recover the tag of a known type, or `DefaultTag` if absent.

Use it when a caller needs the tag↔type mapping alone (e.g. to size a leaf or pick
an enumerator from a type) without touching a live umbrella object.

<a id="the-structural-constraint-a-real-trap"></a>

## Declaring the union and its dispatcher

Forming a pointer-to-member such as `&Sink::surface` requires the umbrella type to
be **complete**. But the umbrella's own constructors call *into* the variant
(`SinkVariant::construct(*this, …)`), and the `using SinkVariant = DeviceVariant<…,
&Sink::surface, …>` alias needs those member pointers. The two therefore cannot be
interleaved. The layout every real umbrella uses — and the one the tests pin down
— is:

1. **Fully define the umbrella class**, but only *declare* the constructors (and
   any member that reaches back into the variant) inside it.
2. **Then** write the `using XVariant = DeviceVariant<…&X::leaf…>` alias, now that
   `X` is complete.
3. **Then** define those constructors and methods out of line, in terms of the
   alias.

`dsmc_kernel.h` does exactly this:

```cpp
class DsmcKernel final {
public:
    DsmcKernelType type = DsmcKernelType::hard_sphere;
    union {
        HardSphereKernel         hard_sphere;
        VariableHardSphereKernel variable_hard_sphere;
        VariableSoftSphereKernel variable_soft_sphere;
    };

    ATLAS_ALL_DEVICE DsmcKernel() noexcept;                       // declared only
    ATLAS_ALL_DEVICE explicit DsmcKernel(DsmcKernelType) noexcept;// declared only
    ATLAS_ALL_DEVICE DsmcKernel(const DsmcKernel&) noexcept = default;
    ATLAS_ALL_DEVICE DsmcKernel& operator=(const DsmcKernel&) noexcept = default;
    ATLAS_ALL_DEVICE ~DsmcKernel() noexcept = default;
    // …visitor-dispatched methods declared only…
};

// Alias comes AFTER the class is complete, so &DsmcKernel::hard_sphere is well-formed:
using DsmcKernelVariant = DeviceVariant<
    DsmcKernel, DsmcKernelType, DsmcKernelType::hard_sphere,
    DeviceVariantCase<DsmcKernelType::hard_sphere,          &DsmcKernel::hard_sphere>,
    DeviceVariantCase<DsmcKernelType::variable_hard_sphere, &DsmcKernel::variable_hard_sphere>,
    DeviceVariantCase<DsmcKernelType::variable_soft_sphere, &DsmcKernel::variable_soft_sphere>>;

// Constructors defined out of line, now that the alias exists:
ATLAS_ALL_DEVICE ATLAS_FORCE_INLINE
DsmcKernel::DsmcKernel() noexcept {
    DsmcKernelVariant::construct(*this, DsmcKernelType::hard_sphere);
}
```

Define the class before the alias so that pointers to its members refer to a
complete type. Constructor bodies that use the alias follow its declaration.

<a id="hostvariant-hazards"></a>

## Managing host leaf lifetimes

The move-based lifecycle has sharper edges than the copy-based one, because the
leaves own resources. The tests in `tests/atlas/core/host_variant_tests.cpp` pin
these down:

- **`construct` does not destroy the current member.** It assumes no member is
  active and placement-news over the storage. On a `HostVariant`, re-constructing
  over a live buffer-owning leaf **leaks** that leaf's resource. Callers must
  `destroy` first — the test `ConstructNormalizesUnknownTagToDefault` calls
  `ShapeVariant::destroy(shape)` before `ShapeVariant::construct(...)` for exactly
  this reason, whereas the `DeviceVariant` version needs no such `destroy` because
  its leaves own nothing.
- **`move_construct` has no default-tag fallback.** Unlike `DeviceVariant::
  copy_by_tag` (which reconstructs at `DefaultTag` on an unknown tag),
  `move_by_tag` simply constructs nothing if the tag names no arm, leaving
  `owner.type` pointing at an uninitialized member. It also copies `other.type`
  verbatim rather than normalizing it. This is safe only because callers move from
  validly-tagged objects; do not feed it a corrupt tag.
- **The moved-from source keeps its tag but is emptied.** After
  `move_construct`, the source's leaf is in its moved-from state (its owned buffer
  released) and should only be destroyed afterward — never read.
- **Self-move-assign is a guarded no-op.** `move_assign` checks `&owner == &other`
  and returns without destroying or reconstructing, so no double free.
- **Cross-tag assignment destroys the old leaf first.** `move_assign` runs
  `destroy(owner)` then `move_construct`, so assigning a differently-tagged value
  destructs the previous leaf exactly once before installing the new one.

`DeviceVariant`'s copy path (`assign`) is analogously self-assign-guarded and
destroys-then-copies, but because its leaves are trivial there is no resource to
leak — its only comparable hazard is that `construct` likewise assumes an inactive
member.

<a id="adding-a-leaf"></a>

## Adding a variant case

Adding a leaf to an existing umbrella (see `collider.md`, `sink.h`,
`dsmc_kernel.h` for worked examples):

1. **Write the leaf** satisfying that umbrella's `Concept…` (`ConceptCollider`,
   `ConceptSink`, `ConceptDsmcKernel`, …). For a `DeviceVariant` umbrella it must
   be **trivially copyable and own no `DeviceBuffer`**; for a `HostVariant`
   umbrella it is move-only.
2. **Add its enumerator** to the discriminant enum.
3. **Add the union member** to the umbrella class.
4. **Add the matching case** to the `using XVariant = …<…>` alias:
   `DeviceVariantCase<Enum::new_leaf, &X::new_leaf>` (or `HostVariantCase`).
5. **Add `static_assert(Concept…<NewLeaf>);`** so a missing method is a compile
   error, not a silent gap.

To add an umbrella type, [choose a dispatcher](#choosing-a-dispatcher) and
[declare the class before its variant alias](#declaring-the-union-and-its-dispatcher).
Define constructors that use the alias after that declaration.

<a id="files"></a>

## Source files

| File | Role |
|---|---|
| [include/atlas/core/device_variant.h](../../../include/atlas/core/device_variant.h) | `DeviceVariant`, `DeviceVariantCase`, `DeviceTypeSwitch`, `DeviceTypeCase`, `type_tag`, `dependent_false_v`, `member_pointer_traits` — the host+device, copy-based dispatcher for trivially-copyable leaves |
| [include/atlas/core/host_variant.h](../../../include/atlas/core/host_variant.h) | `HostVariant`, `HostVariantCase`, `host_member_pointer_traits`, `host_variant_dependent_false` — the host-only, move-based dispatcher for buffer-owning leaves |
| [include/atlas/core/macros.h](../../../include/atlas/core/macros.h) | Execution-space qualifiers (`ATLAS_HOST`, `ATLAS_DEVICE`, `ATLAS_ALL_DEVICE`) and helper macros (`ATLAS_FORCE_INLINE`, `ATLAS_UNROLL`, `ATLAS_NODISCARD`, `ATLAS_MAYBE_UNUSED`, `RESTRICT`, `ATLAS_DEBUG`, `ATLAS_IF_DEBUG`) |

All three are header-only; there is no `src/atlas/core/`.

---

[← Sampling](../sampling/sampling.md) · [Contents](../../README.md) · [Math →](../math/math.md)
