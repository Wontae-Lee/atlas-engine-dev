# Parallel

Atlas uses `parallel_for` for per-particle and per-cell work. A kernel captures
pointers to backend storage and applies the same operation at each index. The
execution policy and the configured backend determine whether the operation runs
sequentially, through TBB, or through Thrust. The module also provides fills,
sorts, and atomic updates.

## `ExecutionPolicy` and the backend split

```cpp
enum class ExecutionPolicy { serial, host, device };
```

The three values name *intent*, not hardware. Each `parallel_*` function is a template on
`ExecutionPolicy P` and branches on it with `if constexpr`, so the unused arms are never
instantiated:

- Under `ATLAS_BACKEND_CUDA`, `device` → `thrust::device` (a real GPU launch), `host` →
  `thrust::host`, `serial` → `thrust::seq`.
- Under `ATLAS_BACKEND_TBB` there is no CUDA toolkit at all: `serial` runs a plain loop /
  `std::` algorithm, and `host` **and** `device` both become a `tbb::parallel_for`. On the
  host backend a `DeviceBuffer` *is* host memory, so `device` sorting/filling on the host is
  correct — the pointers are ordinary host pointers.

Because `device` still resolves to a host-thread run under TBB, every device lambda in the
engine is annotated `ATLAS_ALL_DEVICE` (`__host__ __device__` under CUDA, nothing under TBB)
rather than `__device__`.

<a id="parallel_for--the-workhorse"></a>

## Dispatching work with `parallel_for`

Two overloads, disambiguated by whether the first argument is integral (`is_integral_index`
SFINAE):

```cpp
template <ExecutionPolicy P, typename IndexType, typename Function, is_integral_index<IndexType> = 0>
void parallel_for(IndexType start, IndexType end, const Function& func);   // [start, end)

template <ExecutionPolicy P, typename InputIt, typename Function,
          std::enable_if_t<!std::is_integral_v<InputIt>, int> = 0>
void parallel_for(InputIt first, InputIt last, const Function& func);      // [first, last)
```

The **index overload** is what the engine uses: under CUDA it is `thrust::for_each` over a
`counting_iterator`, so `func(i)` runs per index; under TBB it is a `tbb::parallel_for` over
a `blocked_range`, letting TBB pick the grain size. `end <= start` returns without launching.
`func` runs concurrently, so it must touch only atomics or indices it alone owns.

The **iterator overload** dereferences and passes `func(*it)`; under TBB the range must be
random-access so the `blocked_range` can index `first + i`.

## `parallel_fill`

```cpp
template <ExecutionPolicy P, typename Iterator, typename T>
void parallel_fill(Iterator first, Iterator last, const T& value);
```

`thrust::fill` under CUDA, a TBB `std::fill`-per-block otherwise. Empty range returns early
to avoid a needless kernel launch. Used to clear fluid and universe state.

## `parallel_sort` / `parallel_sort_by_key`

```cpp
template <ExecutionPolicy P, typename RandomIt>
void parallel_sort(RandomIt first, RandomIt last);

template <ExecutionPolicy P, typename KeyIt, typename ValueIt>
void parallel_sort_by_key(KeyIt keys_first, KeyIt keys_last, ValueIt values_first);
```

Only `device` under the CUDA backend takes the GPU path (`thrust::sort` /
`thrust::sort_by_key`). Every other combination lowers the iterators to raw pointers via
`atlas::raw_pointer_cast` and sorts contiguous host memory. The lowering lives in
`detail::host_sort_range` / `detail::host_sort_by_key_range` **specifically so the CUDA
device branch never instantiates a host sort on a device iterator** — a `thrust::device_ptr`
would not survive `raw_pointer_cast(&*it)`.

`host_sort_by_key` sorts an *index permutation* rather than swapping key/value pairs in
place: it `std::iota`s a permutation, sorts it by the key each index points at, snapshots
both arrays, then scatters through the permutation. This needs only a less-than on keys and
never requires the values to be comparable or swappable, at the cost of `O(count)` extra
memory (two full-length copies). Neither `std::sort` nor `tbb::parallel_sort` is stable, so
equal keys may be reordered. The `bool Parallel` template argument (`P != serial`) picks
`tbb::parallel_sort` vs `std::sort`.

<a id="not-implemented"></a>

## `atomic_add`

```cpp
template <typename T>
ATLAS_ALL_DEVICE T atomic_add(T* address, const T value);   // returns the prior value
```

One portable fetch-and-add. In a `__CUDA_ARCH__` pass it forwards to CUDA `atomicAdd`
(whose overloads decide which types the GPU supports); otherwise it uses
`__atomic_fetch_add` with `__ATOMIC_RELAXED`. It returns the *prior* value, so a caller can
use it as a unique reservation index. Relaxed ordering makes the RMW atomic but imposes no
ordering on surrounding memory, and the return value must not be relied on to synchronize
other memory. It is not aggregated into `parallel.h`; a translation unit that needs it
includes `atlas/parallel/atomic.h` directly. The primitive is currently exercised by its
focused tests and remains available to backend-portable kernels.

<a id="deliberately-absent"></a>

## Algorithm guarantees

The loop and fill primitives operate over the supplied range. TBB chooses the
grain size and Thrust chooses the launch configuration. The sort operations on
both backends can reorder equal keys. The atomic primitive is fetch-and-add.
For compaction, compute offsets with an [exclusive scan](../scan/scan.md) and
scatter elements with `parallel_for`.

<a id="extending"></a>

## Adding a parallel primitive or execution policy

- **A new parallel primitive** (e.g. `parallel_transform`, `atomic_min`): add a header
  beside the others, follow the same shape — a single `ExecutionPolicy P` template, an
  `if constexpr` split on `P` inside `#if defined(ATLAS_BACKEND_CUDA)` / `#else`, an early
  return for the empty range, and `ATLAS_FORCE_INLINE`. Add it to `parallel.h` unless, like
  `atomic_add`, it is device-only and better included on demand.
- **A new `ExecutionPolicy` value**: add the enumerator, then extend the `if constexpr`
  chain in *every* `parallel_*` function under both backends — there is no default arm to
  catch a missing case, so an unhandled policy simply falls into the existing `else`
  (currently the `seq` / `serial` path). There is no `static_assert` guarding exhaustiveness;
  the check is manual.
- **A new atomic type**: nothing in `atomic_add` restricts `T`; correctness is delegated to
  the backend. On the device the CUDA `atomicAdd` overload set decides what compiles; on the
  host `__atomic_fetch_add` requires a lock-free integral/pointer type. A type the backend
  does not support fails to compile at the call site rather than at a `static_assert`.

<a id="files"></a>

## Source files

| File | Role |
|---|---|
| [include/atlas/parallel/parallel.h](../../../include/atlas/parallel/parallel.h) | Umbrella header; pulls in `parallel_for`, `parallel_fill`, `parallel_sort`. Deliberately excludes `atomic.h`. |
| [include/atlas/parallel/parallel_for.h](../../../include/atlas/parallel/parallel_for.h) | `ExecutionPolicy` enum, `is_integral_index`, and the two `parallel_for` overloads (index range, iterator range). |
| [include/atlas/parallel/parallel_fill.h](../../../include/atlas/parallel/parallel_fill.h) | `parallel_fill` — writes one value across a range. |
| [include/atlas/parallel/parallel_sort.h](../../../include/atlas/parallel/parallel_sort.h) | `host_sort_by_key`, the `detail::` host lowering helpers, and `parallel_sort` / `parallel_sort_by_key`. |
| [include/atlas/parallel/atomic.h](../../../include/atlas/parallel/atomic.h) | `atomic_add` — one portable fetch-and-add for host and device. |

There is no `src/atlas/parallel/`; the module is header-only, and every function is
`ATLAS_FORCE_INLINE` because it is a thin compile-time dispatch over a backend primitive.

---

[← Memory](../memory/memory.md) · [Contents](../../README.md) · [Scan →](../scan/scan.md)
