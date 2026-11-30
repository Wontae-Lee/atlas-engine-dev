# Memory

The memory module defines the smart pointers returned by builders and the
operations used to cross the host/device memory boundary. Use `raw_pointer_cast`
to borrow an element pointer for a kernel. Use the `copy_*` helpers for small
synchronous transfers between host and backend storage. The headers select the
implementation for the configured backend.

## `raw_pointer_cast.h` — the fancy-pointer boundary

`device_ptr<T>` is `thrust::device_ptr<T>` under CUDA and a plain `T*` on the
host backend. `DeviceBuffer<T>::data()` hands out a `device_ptr<T>`; a device
lambda cannot capture a `thrust::device_ptr` and dereference it as a raw
address, so kernel code first calls `raw_pointer_cast` to get the bare `T*`.

```cpp
template <typename T> constexpr T*       raw_pointer_cast(T* p) noexcept;
template <typename T> constexpr const T* raw_pointer_cast(const T* p) noexcept;
#if defined(ATLAS_BACKEND_CUDA)
template <typename T> T*       raw_pointer_cast(device_ptr<T> p) noexcept;
template <typename T> const T* raw_pointer_cast(device_ptr<const T> p) noexcept;
#endif
```

The raw-pointer overloads are the identity; they exist so a call site can write
`raw_pointer_cast(buffer.data())` without knowing which backend produced the
pointer. This is the most-used symbol in the module (~110 call sites across the
generators, solvers, views, and codecs). All overloads are
`ATLAS_ALL_DEVICE` — callable from host and device.

## `copy.h` — small synchronous transfers

Every overload is `ATLAS_HOST ATLAS_FORCE_INLINE` and issues **one** synchronous
`cudaMemcpy` (via `thrust::copy_n`) under CUDA, or a `std::copy_n` on the host
backend. `count == 0` short-circuits before touching `src`. These are for
pulling a scalar or a small run back to the host to drive control flow, not for
bulk data movement.

```cpp
template <typename T> void copy_device_to_host(const T* src, T* dst, std::size_t count);
template <typename T> void copy_device_to_host(device_ptr<const T> src, T* dst, std::size_t count);   // CUDA only
template <typename T> void copy_device_to_host(const DeviceBuffer<T>& src, T* dst, std::size_t count);

template <typename T> void copy_host_to_device(const T* src, T* dst, std::size_t count);
template <typename T> void copy_host_to_device(const T* src, device_ptr<T> dst, std::size_t count);   // CUDA only
template <typename T> void copy_host_to_device(const T* src, DeviceBuffer<T>& dst, std::size_t count);
```

The two live call sites both use the raw-pointer `copy_device_to_host` to read a
single reduced `int` back to the host:

- `src/atlas/fluid/fluid.cu:95` — the survivor count that drives compaction.
- `src/atlas/solver/dsmc/dsmc_solver.cu:199` — the candidate-pair count that
  decides whether the collision kernel launches.

In both, the raw device address comes from
`raw_pointer_cast(buffer.data())`, so the raw-pointer overload is selected and
the `device_ptr` / `DeviceBuffer` overloads are never reached (see *Not
implemented*).

## `memory.h` — pointer aliases and the managed pointer

Builders use the host aliases and factories to return standard C++ owners.

```cpp
template <typename T> using host_shared_ptr = std::shared_ptr<T>;
template <typename T> using host_unique_ptr = std::unique_ptr<T>;
template <typename T, typename... Args> host_shared_ptr<...> make_host_shared(Args&&...);
template <typename T, typename... Args> host_unique_ptr<...> make_host_unique(Args&&...);
```

The substance of the header is `device_shared_ptr<T>`, a hand-rolled
reference-counted owning pointer whose payload **and** strong counter both live
in `cudaMallocManaged` storage. That is the whole reason it exists rather than a
`std::shared_ptr`: a copy of the pointer object can be captured **by value** into
a device lambda and dereferenced on the GPU, while the refcount stays coherent
across host and device because the bump/drop go through
`ATLAS_ATOMIC_ADD`/`ATLAS_ATOMIC_SUB` (true `atomicAdd`/`atomicSub` in device
code, plain arithmetic on the host).

`device_refcount` is a non-owning handle over the managed `int*` counter; it does
the atomic arithmetic but never allocates or frees. A null counter makes every
operation a safe no-op.

Teardown is deliberately **asymmetric**:

- On the **host**, dropping the last reference runs `~T()` and `cudaFree` on both
  the object and the counter (`release_host_side`).
- On the **device**, destructors and assignments only decrement the counter —
  `cudaFree` is illegal from a kernel, so managed storage is reclaimed by the
  host copy that outlives the device work, never by a device-side drop to zero.

`make_device_shared` allocates both blocks with `cudaMallocManaged`, placement-
constructs the object, seeds the count to 1, and rolls back a half-succeeded
allocation, returning an **empty** pointer on failure (the caller must check).

On the host backend, `device_shared_ptr` collapses to `std::shared_ptr` and
`make_device_shared` to `std::make_shared`, so call sites compile unchanged
without any CUDA toolkit.

<a id="deliberately-absent"></a>

<a id="not-implemented"></a>

## Ownership and synchronization

`device_shared_ptr` supports strong ownership of a single object. Synchronize
device work before destroying the last owning host pointer. `release_host_side`
checks the count and frees the allocation without taking a lock. The `copy_*`
helpers perform individual synchronous transfers, such as reading a scalar for
host control flow. Use the buffer interfaces for bulk transfers.

<a id="extending"></a>

## Adding a pointer or transfer overload

- **To make a module carry a device-capturable owner**, wrap it in
  `device_shared_ptr<T>` via `make_device_shared<T>(args...)`. `T` must be
  destructible (`static_assert` in `make_device_shared`) and, to actually be
  dereferenced inside a kernel, usable from device code. A host owner must
  outlive device work so it can reclaim managed storage.
- **To add a transfer shape**, add an overload to `copy.h` alongside the
  existing three per direction, guarding any `device_ptr`-typed overload with
  `#if defined(ATLAS_BACKEND_CUDA)` (on the host backend `device_ptr<T>` *is*
  `T*`, so an unguarded overload would redeclare the raw-pointer one).
- **To support a new fancy pointer in `raw_pointer_cast`**, add the overload
  under the CUDA guard for the same reason; keep the raw-`T*` identity overloads
  unguarded so host-backend call sites still compile.
- There is no `validate()` or umbrella here — this module is plumbing, not a
  tagged-union leaf family, so the mistake caught at compile time is the
  duplicate-overload / redeclaration one the backend guards prevent, plus
  `make_device_shared`'s destructibility `static_assert`.

<a id="files"></a>

## Source files

| File | Role |
|---|---|
| [include/atlas/memory/memory.h](../../../include/atlas/memory/memory.h) | Smart-pointer aliases + `make_*` factories; the managed `device_shared_ptr` / `device_refcount` under CUDA |
| [include/atlas/memory/copy.h](../../../include/atlas/memory/copy.h) | `copy_device_to_host` / `copy_host_to_device` overloads over raw pointers, `device_ptr`, and `DeviceBuffer` |
| [include/atlas/memory/raw_pointer_cast.h](../../../include/atlas/memory/raw_pointer_cast.h) | `device_ptr<T>` alias + `raw_pointer_cast` to strip the fancy-pointer wrapper |

---

[← Buffer](../buffer/buffer.md) · [Contents](../../README.md) · [Parallel →](../parallel/parallel.md)
