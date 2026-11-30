# Logging

Use `atlas::info()`, `warn()`, `error()`, and `debug()` for host diagnostics.
A streaming expression builds one timestamped line with its source location.
Use `atlas::check()` or `error_if()` when a failed condition must throw.
Those guards can throw even when logging output is disabled.

<a id="the-shape"></a>

## Levels, line construction, and guards

### `LoggingLevel` — one enum, two roles

```cpp
enum class LoggingLevel : uint8_t {
    all = 0, debug = 1, info = 2, warn = 3, error = 4, off = 5
};
```

Ordered by increasing severity so a single `uint8_t` comparison decides
visibility: a message of level `m` is emitted while the threshold `t` satisfies
`t <= m` (`is_leq` in the source). Smaller means *more verbose*. The type is a
threshold when stored globally (`all` admits everything, `off` suppresses
everything) and a per-message level when attached to a line (only `debug`,
`info`, `warn`, `error` are meaningful there). The fixed `uint8_t` underlying
type is load-bearing: `is_leq` casts through it.

### `Logger` — RAII line accumulator

`Logger` is meant to live exactly as long as one streaming expression. Each
`operator<<` appends to an internal `std::stringstream`; the destructor formats
and emits the finished line once — but only if the buffer is non-empty *and*
`should_log(_level)` passes. `operator<<` is `const` and the buffer `mutable`,
so a temporary returned by value from `warn()` et al. can still be streamed into.
Copy is deleted; move exists solely so the factories can return by value. The
captured `std::source_location` is the factory's call site (file/line/function),
not the destructor's, so lines point at user code.

`emit_log_line` produces `[LEVEL] YYYY-MM-DD HH:MM:SS file:line: function:
message`, selects the per-level stream, and flushes. A global `std::mutex`
serializes the whole write (and re-checks the threshold under the lock) so lines
from different threads never interleave; an individual `Logger` object is still
not safe to share across threads.

### `Logging` — process-wide config facade

All-static, never instantiated. Under the mutex it overrides the per-level
destination stream (`set_info_stream` / `set_warn_stream` / `set_error_stream` /
`set_debug_stream`, or `set_all_stream` for all four), sets the global threshold
(`set_level`), or flips it to the extremes (`mute` → `off`, `unmute` → `all`).
Passing `nullptr` to a stream setter restores the default: `info`/`warn`/`debug`
default to `std::cout`, `error` to `std::cerr`. Streams are not owned and must
outlive their use.

### The disabled build (`#else`)

When `ATLAS_ENABLE_LOGGING` is undefined, the header instead defines a
`NullLogger` whose `operator<<` discards everything, a `make_null_logger()`
returning a shared `constexpr` instance, an all-no-op `Logging` class, and
factory functions returning the null sink. Streamed *arguments are still
evaluated* (their side effects run); only formatting and output are elided. Select this behavior explicitly with
`-DATLAS_LOGGING=OFF`. The debug-only check macros use a separate switch,
`NDEBUG`, described below.

### `check` / `error_if` — log-and-throw guards

```cpp
template <typename ExceptionT = std::runtime_error>
ErrorIfProxy<ExceptionT> error_if(bool cond, std::source_location loc = ...) noexcept;
template <typename ExceptionT = std::runtime_error>
ErrorIfProxy<ExceptionT> check(bool cond, std::source_location loc = ...) noexcept;
```

`ErrorIfProxy` collects an optional message via `operator<<` and, if armed,
throws `ExceptionT` from its destructor at the end of the full expression:
`atlas::check<std::invalid_argument>(x > 0) << "bad x";`. `error_if` arms on
`cond == true`; `check` arms on `cond == false` (assertion form). Before throwing
it emits an `error` line **only when `ATLAS_ENABLE_LOGGING` is defined** (guarded
by `#ifdef` inside the destructor); the throw happens either way, substituting
`"ATLAS error"` when no message was streamed. The destructor is
`noexcept(false)` by design — do not construct one while an exception already
propagates.

The `ATLAS_CHECK(cond)` / `ATLAS_ERROR_IF(cond)` macros expand to `check` /
`error_if` in debug builds and to the `NoopErrorProxy` (via `(void)sizeof(cond)`,
which type-checks but does not evaluate `cond`) when `NDEBUG` is defined. Note
this gate is `NDEBUG`, *independent* of `ATLAS_ENABLE_LOGGING`.

<a id="deliberately-absent"></a>

## Stream ownership and synchronization

The consumer can redirect output with `set_*_stream`. The installed stream must
outlive its use by the logger. `Logger` accumulates text with `operator<<` for
one expression. Each completed line is written and flushed under a mutex, so
threads can emit separate lines without interleaving their text. Keep each
`Logger` local to its expression. `should_log` checks the level before building
a line, and `emit_log_line` checks it again under the mutex. The consumer's
stream handles file output or any additional buffering.

<a id="extending"></a>

<a id="not-implemented"></a>

## Adding diagnostic output

- **Emit at a new level from engine code.** Call the matching factory and stream
  into it: `atlas::info() << "resolved regime " << name;`. Nothing else is
  required — the line appears when logging is enabled and the threshold admits its level.
- **Redirect or silence output** (consumer side): install a stream with
  `Logging::set_all_stream(&my_stream)` or one of the per-level setters, and
  raise the bar with `Logging::set_level(LoggingLevel::warn)` (or `mute()`).
- **Add a guarded precondition:** `atlas::check<SomeException>(cond) << "why";`.
  Pick the exception as the template argument (default `std::runtime_error`); the
  proxy logs at `error` and throws at the end of the full expression. Use the
  `ATLAS_CHECK` macro form only where you want the check to vanish under `NDEBUG`.
- **Add a new `LoggingLevel`:** insert it in severity order between `all` and
  `off` (the ordering is the contract `is_leq` relies on), then extend the
  `stream_for` and `level_to_string` switches in `logging.cpp` and add a factory
  plus its `NullLogger` twin in the header. There is no `static_assert` guarding
  the ordering — keep the enumerators monotonically increasing by severity by
  hand.

<a id="files"></a>

## Source files

| File | Role |
|---|---|
| [include/atlas/logging/logging.h](../../../include/atlas/logging/logging.h) | The entire public surface: `LoggingLevel`, the `Logger` RAII accumulator (and its `NullLogger` disabled twin), the `Logging` config facade, the level factories, `should_log` / `emit_log_line`, and the `ErrorIfProxy` / `check` / `error_if` guards with their `ATLAS_CHECK` / `ATLAS_ERROR_IF` macros. |
| [src/atlas/logging/logging.cpp](../../../src/atlas/logging/logging.cpp) | Out-of-line definitions compiled only under `ATLAS_ENABLE_LOGGING`: the file-scope stream pointers, threshold, and mutex; `should_log`, `emit_log_line`, `Logger::~Logger`, and the `Logging` setters. |

The CMake wiring (`cmake/AtlasLibraries.cmake`) builds `atlas-logging` and adds
`ATLAS_ENABLE_LOGGING` to `atlas-core` **only when `ATLAS_LOGGING=ON`**. Both Debug and Release inherit this setting from the
[base preset](../../../CMakePresets.json). Linking `atlas::core` then pulls in
`atlas::logging` transitively.

---

[← Serialization](../serialization/serialization.md) · [Contents](../../README.md) · [Python bindings →](../../frontends/python.md)
