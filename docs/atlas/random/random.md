# Random

`default_random_engine` produces a reproducible sequence of integers from a seed
on both backends. `uniform_real_distribution` maps the output into a floating-point
interval. Each thread can keep its own engine state. The [sampling module](../sampling/sampling.md)
also uses constants from `seed.h` to derive draws from an index and seed.

## `default_random_engine`

A hand-written Park-Miller LCG, deliberately **not** aliased to
`thrust::default_random_engine`. It uses the same recurrence thrust does, but
implementing it locally is what lets both backends agree bit-for-bit — the TBB
backend never links Thrust at all.

```cpp
class default_random_engine final {
    using result_type = std::uint32_t;
    static constexpr result_type multiplier   = 48271u;
    static constexpr result_type modulus      = 2147483647u;   // 2^31 - 1, prime
    static constexpr result_type default_seed = 1u;

    default_random_engine() noexcept;                  // seeds with default_seed
    explicit default_random_engine(result_type s) noexcept;
    void seed(result_type s) noexcept;
    result_type operator()() noexcept;                 // advance, return new state
    void discard(unsigned long long count) noexcept;
    static constexpr result_type min() noexcept;       // 1
    static constexpr result_type max() noexcept;       // modulus - 1
};
```

Contracts that the signature cannot show:

- **The state is never zero.** `48271·0 mod m == 0`, so a zero state would emit
  zero forever. `seed()` reduces its argument modulo `m` and maps a zero result
  onto `default_seed == 1`. Callers that seed from a hash key (the generators do,
  via `shuffle_key`) are therefore safe even when the key hashes to zero. This is
  why `min()` is `1`, not `0`.
- **64-bit intermediate.** `48271 · state` overflows 32 bits, so `operator()`
  forms the product in `std::uint64_t` before the modulo. That is the only reason
  for the temporary.
- **Trivially copyable, every member `ATLAS_ALL_DEVICE`.** The engine is a
  value captured into device lambdas; each thread owns its own.

Particle generators seed an engine for each slot from its shuffled index and seed.
The DSMC scatter path also uses a seeded engine for collision angles. Passing an
engine by reference to sampling functions advances that local stream. Use
`seed(s)` to restart a stream or `discard(n)` to advance it by `n` draws.

## `uniform_real_distribution<T = float>`

Maps one engine draw onto a canonical variate and rescales it to `[min, max)`.
Also implemented locally rather than aliased, for the same both-backends-agree
reason. `T` defaults to `float`, matching the single-precision device kernels.

```cpp
template <typename T = float>
class uniform_real_distribution final {
    uniform_real_distribution() noexcept;                    // [0, 1)
    uniform_real_distribution(T min_value, T max_value) noexcept;
    result_type operator()(default_random_engine& engine) const noexcept;
    result_type min() const noexcept;
    result_type max() const noexcept;
};
```

- **The interval stays half-open.** The engine yields `[1, m-1]`, so
  `(x - 1) / (m - 1)` lands in `[0, 1)`. But rounding the quotient to `float`
  can round the largest states up to exactly `1`; `operator()` nudges that case
  back to `1 - 2^-24` (`nextafter_below_one()`). Callers that take `log(u)` —
  `generate_standard_normal_pair`'s Box-Muller — rely on `u < 1`.
- **Ordering is the caller's job.** The two-argument constructor does not check
  `max >= min`; a reversed pair simply yields draws outside the nominal interval.


The default distribution covers `[0, 1)`. Use the two-argument constructor
to choose the endpoints. `min()` and `max()` return those configured values.

## `seed.h` — stateless hashing constants

Atlas prefers *stateless* device randomness: rather than thread an RNG object
across kernels, most partner-selection and spatial code derives a value straight
from integer indices, cell ids, and a per-time-step "stream" through a hash.
`seed.h` is where every otherwise-opaque magic number for those hashes lives, so a
run (and a restart) reproduces. The values are pure named `constexpr`s — this file
declares no function — grouped into four families:

The exception is a draw whose seed would be *physical state* rather than an index.
The DSMC scatter angle is the one such case: hashing the pair's own velocities made
`cos(chi)` a fixed function of the pre-collision state and inherited the sine hash's
magnitude sensitivity. `dsmc_scatter` therefore seeds a `default_random_engine` from
`DSMC_COLLISION_SCATTER_SALT` and draws from it.

- **Sine-hash** (`RANDOM_HASH_PHASE_COEFF_{X,Y,Z}`, `RANDOM_HASH_VALUE_SCALE`,
  the `SALT_*` and `NORMAL_SCALE_FOR_MIX` decorrelators) — the GLSL
  `fract(sin(dot(seed,k))·scale)` one-liner, consumed by
  `sample_hashed_unit_interval(const Float3&, float)` in `sampling.h`.
- **SplitMix64 finalizer** (`SHUFFLE_HASH_*`) — consumed by `shuffle_key` in
  `sampling.h`, which every generator calls to build its per-slot key.
- **DSMC per-cell stream** (`DSMC_CELL_STREAM_MULTIPLIER`, the collision
  `*_SALT`s) — consumed by the DSMC solver so neighboring cells draw uncorrelated
  partners. `DSMC_COLLISION_SCATTER_SALT` is the odd one out: it seeds the
  scatter's `default_random_engine` rather than feeding a hashed draw directly.
- **Morton bit-spread** (`MORTON_EXPAND_BITS_*`) — consumed by the LBVH to
  interleave a 10-bit coordinate into a 30-bit Morton code.
- **Defaults** — `DEFAULT_UNSIGNED_INT_SEED` (the fallback seed all four
  generators' builders reset to) and the `UNIT_INTERVAL_SHIFT`/`SCALE` pair for
  the 53-bit double-exact draw.

Every constant in `seed.h` has at least one consumer outside the file; none is
orphaned.

<a id="deliberately-absent"></a>

<a id="not-implemented"></a>

## Choosing a random stream

Atlas implements the same recurrence and uniform distribution on TBB and CUDA.
The generator is a lightweight Monte Carlo engine with a predictable sequence.
Keep a local engine when a generator or collision scatter needs successive draws.
For a single draw keyed by a cell or particle index, the [sampling module](../sampling/sampling.md)
provides stateless hashes. It also supplies transforms from uniform draws to
normal variates, directions, and weighted choices.

<a id="extending"></a>

## Adding an engine, distribution, or seed constant

- **A different generator or period**: change `multiplier` / `modulus` /
  `default_seed` in `default_random_engine`, keeping the never-zero invariant
  (`min() == 1`) — the distribution derives its `range` from `max() - min() + 1`,
  so it follows automatically. Both backends pick up the change identically since
  there is only the one implementation.
- **A new distribution shape**: prefer a free function in `sampling/` that takes
  `default_random_engine&` and transforms a `uniform_real_distribution` draw
  (that is how normal, unit-vector, and weighted-choice sampling already work),
  rather than adding a distribution class here.
- **A new hashed-randomness site**: add its magic numbers to `seed.h` as named
  `constexpr`s next to their family and document each with a `@see` to the
  consuming function — do not inline a bare literal at the call site, which is the
  convention this file exists to enforce.
- There is no `validate()` or `static_assert` in this module. The one hard
  invariant — a non-zero state — is enforced at runtime by `seed()` mapping a
  zero-congruent seed onto `default_seed`; a mis-ordered distribution interval is
  not checked and is the caller's responsibility.

<a id="files"></a>

## Source files

| File | Role |
|---|---|
| [include/atlas/random/default_random_engine.h](../../../include/atlas/random/default_random_engine.h) | `default_random_engine` — a Park-Miller minimal-standard LCG (`x = 48271·x mod 2^31-1`) |
| [include/atlas/random/uniform_real_distribution.h](../../../include/atlas/random/uniform_real_distribution.h) | `uniform_real_distribution<T=float>` — maps an engine draw onto `[min, max)` |
| [include/atlas/random/seed.h](../../../include/atlas/random/seed.h) | Named `constexpr` constants for the engine's *stateless* hashing/mixing (sine-hash, SplitMix64, per-purpose salts, Morton bit-spread) |

There is no `src/atlas/random/` — the whole module is inline in headers, as
`ATLAS_ALL_DEVICE` device-reachable code must be.

---

[← Solver](../solver/solver.md) · [Contents](../../README.md) · [Sampling →](../sampling/sampling.md)
