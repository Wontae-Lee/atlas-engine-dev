# Scan

`atlas::exclusive_scan` turns counts into starting offsets. For counts
`[2, 0, 3]` and an initial value of zero it produces `[0, 2, 2]`. The first
group occupies slots 0 and 1, the second is empty, and the third begins at 2.

[Fluid compaction](../fluid/fluid.md) uses a scan of survivor flags during
removal. The [DSMC solver](../solver/solver.md) also uses a scan in its optional
candidate-flattening path.

<a id="deliberately-absent"></a>

<a id="the-shape"></a>
<a id="policy-dispatch-and-the-backend-split"></a>

## Policy dispatch

```cpp
template <ExecutionPolicy P, typename InputIt, typename OutputIt, typename T, typename BinaryOp>
OutputIt exclusive_scan(InputIt first, InputIt last, OutputIt result, T init, BinaryOp binary_op);
```

`exclusive_scan` computes, for each position, the reduction of everything
strictly before it: `result[0] == init`, `result[i] == binary_op(init, in[0..i-1])`.
`result` may alias `first` for an in-place scan. An empty range (`first == last`)
returns `result` unchanged, before any backend call.

The dispatch is compile-time on the `ExecutionPolicy P` template parameter, split
by backend macro:

- **`ATLAS_BACKEND_CUDA` + `P == device`** → `thrust::exclusive_scan(thrust::device, …)`.
  The iterators must be device iterators; this runs on the GPU.
- **`ATLAS_BACKEND_CUDA` + any other `P`** → `detail::host_exclusive_scan`.
- **`ATLAS_BACKEND_TBB` (any `P`)** → `detail::host_exclusive_scan` unconditionally;
  there is no device branch to compile.

`detail::host_exclusive_scan` lowers any fancy iterator to a raw pointer via
`atlas::raw_pointer_cast(&*it)` and calls `std::exclusive_scan`. It is a separate
function specifically so the CUDA device branch never instantiates it with a
device iterator (a device iterator has no host-dereferenceable `&*it`). It
requires contiguous, host-addressable ranges.

The host scan is **sequential** on purpose: the ranges Atlas scans are a few
thousand per-cell counts, and a parallel scan over that size does not repay its
own synchronization. This is a deliberate simplification, documented in the
header.

## `scan_plus` — the defaulted combine op

```cpp
#if defined(ATLAS_BACKEND_CUDA)
template <typename T> using scan_plus = thrust::plus<T>;
#else
template <typename T> using scan_plus = std::plus<T>;
#endif
```

The two behave identically, but only `thrust::plus` carries the
`__host__ __device__` annotations a device scan needs without leaning on
`--expt-relaxed-constexpr`. The defaulting overloads pass this down.

<a id="the-two-defaulting-overloads"></a>
<a id="not-implemented"></a>

## Default arguments

```cpp
// (4-arg) default op = scan_plus<value_type>
template <ExecutionPolicy P, typename InputIt, typename OutputIt, typename T>
OutputIt exclusive_scan(InputIt first, InputIt last, OutputIt result, T init);

// (3-arg) default op AND default init = value_type{} (0 for arithmetic)
template <ExecutionPolicy P, typename InputIt, typename OutputIt>
OutputIt exclusive_scan(InputIt first, InputIt last, OutputIt result);
```

Both forward to the 5-argument primary. The 4-argument form is the "counts to
offsets" case both live call sites use, always with `init == 0` and
`P == ExecutionPolicy::device`.


<a id="extending"></a>

## Adding a combine operation or execution policy

- **A new combine operation** (e.g. a max-scan): call the 5-argument primary
  directly with your own functor. On a device scan the functor must be
  `__host__ __device__`; model it on `scan_plus`, not a bare `std::` functor,
  or nvcc will reject the device instantiation without `--expt-relaxed-constexpr`.
- **A new execution policy value**: add it to `ExecutionPolicy` in
  `parallel/parallel_for.h`; `exclusive_scan`'s `if constexpr (P == device)`
  leaves every other value on the host path automatically, so no change here is
  needed unless the new policy wants its own backend call.
- There is no `validate()` or `static_assert` in this module. Mis-pairing an
  iterator with a policy (a host pointer under `P == device`, or a device
  iterator on a host path) fails at compile time inside thrust or `std`, not with
  a local diagnostic.

<a id="files"></a>

## Source files

| File | Role |
|---|---|
| [include/atlas/scan/exclusive_scan.h](../../../include/atlas/scan/exclusive_scan.h) | The whole module: `scan_plus` alias, `detail::host_exclusive_scan`, and the three `exclusive_scan` overloads. No `src/` counterpart — it is header-only templates. |

---

[← Parallel](../parallel/parallel.md) · [Contents](../../README.md) · [Serialization →](../serialization/serialization.md)
