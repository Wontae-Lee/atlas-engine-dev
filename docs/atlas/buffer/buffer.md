# Buffer

`HostBuffer<T>` owns an array in host memory. `DeviceBuffer<T>` owns an array
on the configured backend. CUDA gives the two aliases different underlying
containers. Under TBB, both use `std::vector<T>`. Kernels borrow pointers to
the elements while the owner manages allocation and lifetime.

<a id="the-two-aliases"></a>

<a id="not-implemented"></a>

## Storage by backend

Each alias resolves to a different concrete type per backend, selected by the
`ATLAS_BACKEND_CUDA` macro that CMake defines (exactly one of
`ATLAS_BACKEND_CUDA` / `ATLAS_BACKEND_TBB` is present):

```cpp
#if defined(ATLAS_BACKEND_CUDA)
template <typename T> using DeviceBuffer = thrust::device_vector<T>;
template <typename T> using HostBuffer   = thrust::host_vector<T>;
#else
template <typename T> using DeviceBuffer = std::vector<T>;
template <typename T> using HostBuffer   = std::vector<T>;
#endif
```

| | CUDA backend | Host backend |
|---|---|---|
| `DeviceBuffer<T>` | `thrust::device_vector<T>` (GPU memory) | `std::vector<T>` |
| `HostBuffer<T>` | `thrust::host_vector<T>` | `std::vector<T>` |

<a id="devicebuffert--the-thing-a-kernel-may-not-capture"></a>

### Accessing device elements

A CUDA `DeviceBuffer<T>` owns a GPU allocation through `thrust::device_vector`.
The host manages its size and lifetime. Device code borrows the elements using
`raw_pointer_cast` on `begin()` or `data()`. TBB uses host memory and the same
pointer-based kernel interface.

The CUDA container's copy constructor and assignment run on the host. An object
that owns such a buffer therefore has to pass a pointer or a view into a kernel.
[Host-side variant dispatch](../core/core.md#choosing-a-dispatcher) lets a source
or generator own buffers while its leaf launches kernels.

Element type `T` must satisfy thrust's requirements for device storage; for a
buffer that is memcpy'd to or from the host it must be trivially copyable.

<a id="hostbuffert--why-it-stays-thrusthost_vector-under-cuda"></a>

### Bulk copies to the host

Under CUDA, constructing a `HostBuffer` from the iterator range of a
`DeviceBuffer` copies that range in bulk.

```cpp
const HostBuffer<int> flags(fluid.active().begin(), fluid.active().end());
```

`thrust::host_vector` recognizes device iterators and transfers the range in one
operation. Passing those iterators directly to `std::vector` would transfer each
element separately. The [snapshot writer](../serialization/serialization.md)
uses a `HostBuffer` to stage whole columns. The Python array bindings copy
directly into NumPy-owned host memory.

`System::Builder` keeps copyable `Collider` and `Sink` values in host buffers.
Other uses include species ratios, mesh triangles (`TriangleContainer4`), and
host staging arrays. Move-only generators, sources, and solvers travel through
host smart pointers.

<a id="host-vs-device"></a>

<a id="deliberately-absent"></a>

## Container interface and transfers

Both aliases expose their underlying container's `begin()`, `size()`, `resize()`,
and iterator-pair constructors. Under CUDA, `DeviceBuffer` owns device memory
and `HostBuffer` owns host memory. A host/device transfer is explicit. The
[Memory](../memory/memory.md) module provides transfer and pointer helpers.
[Parallel](../parallel/parallel.md) and [Scan](../scan/scan.md) operate on the
resulting ranges.

<a id="extending"></a>

## Adding a buffer backend

A backend that supplies new buffer types needs to preserve two properties.

- Any new `DeviceBuffer` backing must keep its copy operations host-only (or
  otherwise non-device-capturable) so the `HostVariant`-vs-`DeviceVariant`
  decision stays valid; and its elements must be reachable through
  `raw_pointer_cast` for device code.
- Any new `HostBuffer` backing must make **iterator-pair construction from a
  `DeviceBuffer` a single bulk transfer**, not a per-element copy — this is the
  reason the alias tracks the backend at all.

A new backend is introduced by adding a branch under a new `ATLAS_BACKEND_*`
macro in *both* headers (and the matching branches in `memory/`, `parallel/`,
`scan/`), keeping exactly one backend defined per build. No `static_assert` or
`validate()` guards this module; correctness is enforced downstream — a
`DeviceBuffer`-owning leaf placed in a `DeviceVariant` fails to compile because
the required copy is host-only, and that compile error is the check.

<a id="files"></a>

## Source files

| File | Role |
|---|---|
| [include/atlas/buffer/device_buffer.h](../../../include/atlas/buffer/device_buffer.h) | `DeviceBuffer<T>` alias — the backend's device-side owning container |
| [include/atlas/buffer/host_buffer.h](../../../include/atlas/buffer/host_buffer.h) | `HostBuffer<T>` alias — host-side owning container that copies cheaply to/from a `DeviceBuffer` |

There is no `src/atlas/buffer/`; both files are header-only alias definitions.

---

[← Container](../container/container.md) · [Contents](../../README.md) · [Memory →](../memory/memory.md)
