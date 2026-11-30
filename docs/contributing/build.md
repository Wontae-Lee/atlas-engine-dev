# Building Atlas

Each configure preset selects a backend, compiler, and build type. Its matching
build preset uses the same build directory. Install the [build dependencies](dependencies.md)
before running these commands from the repository root.

## Select a toolchain

| Backend | Compiler | Execution and storage |
|---|---|---|
| TBB | Native C++ compiler by default | CPU parallel algorithms use TBB. Buffers use `std::vector`. |
| TBB | nvcc with `ATLAS_HOST_COMPILER=nvcc` | CPU execution with nvcc compilation checks for shared host/device code. |
| CUDA | nvcc and a compatible host compiler | Thrust algorithms and device storage on the GPU. |

Both backends compile the shared engine sources. The `.cu` suffix identifies
files also compiled by nvcc. Native TBB compiles them as C++ with the
host/device annotations disabled. Serialization, logging, and external
dependencies use the host C/C++ toolchain.

Choose `tbb-nvcc-debug` to check nvcc restrictions such as the placement of an
extended `__host__ __device__` lambda in a member function. Native TBB CI uses
the host compiler. Either nvcc configuration needs a CUDA toolkit. A CUDA
simulation also needs a GPU at run time.
If you use a development container, the [Docker toolchain images](../operations/docker.md#development-and-packaging-images)
provide the compiler and backend libraries.

## Choose a preset and target

The project requires CMake 3.20 or later. Using the version-3 presets requires
CMake 3.21 or later and Ninja. Configure and build presets share names. Each
debug configure preset also has a test preset prefixed with `ctest-`.

| Backend and compiler | Debug | Release |
|---|---|---|
| TBB, native host compiler | `tbb-debug` | `tbb-release` |
| TBB, explicit GCC/G++ | `tbb-gcc-debug` | `tbb-gcc-release` |
| TBB, nvcc | `tbb-nvcc-debug` | — |
| CUDA, nvcc | `cuda-debug` | `cuda-release` |

Debug presets enable logging, GoogleTest/CTest, Python bindings, benchmarks,
examples, Interactive execution, and rendering.

Release presets use the same features as debug, but disable `BUILD_TESTING`
and `ATLAS_GOOGLE_TEST`. Logging, Python, benchmarks, examples, Interactive,
and rendering remain enabled. Both configurations therefore need the optional
frontend dependencies. Python packaging uses `pyproject.toml` with its own
narrow feature selection.

To build and run the C++ cylinder example, configure a release directory,
select the executable target, and run it for 40 steps. The final command
builds the complete set of Interactive examples in the same directory.

```bash
cmake --preset tbb-release
cmake --build --preset tbb-release --target atlas_example_cpp_01_cylinder
./build/tbb-release/examples/cpp/01_cylinder/atlas_example_cpp_01_cylinder 40
cmake --build --preset tbb-release --target atlas_examples_interactive
```

`atlas_examples_cpp` builds both C++ examples, `atlas_examples_interactive`
builds all windowed examples, and `atlas_examples` builds all native examples.
The [examples guide](../../examples/README.md) lists individual targets and
links each `00_template` writing guide. Python examples are scripts and do not
have executable CMake targets. Omit `--target` to build all enabled targets.

To compile all enabled targets and run the native tests with GCC, use the debug
preset and its matching CTest preset.

```bash
cmake --preset tbb-gcc-debug
cmake --build --preset tbb-gcc-debug
ctest --preset ctest-tbb-gcc-debug
```

## Configure Core without frontends

A direct CMake configuration enables the project features by default. To build
only the engine, disable the tests, benchmarks, examples, and frontends. This
configuration also works in the minimal development containers without adding
the graphics development packages required by the full presets.

```bash
cmake -S . -B build/tbb-gcc -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ \
    -DATLAS_DEVICE_SYSTEM=TBB -DATLAS_HOST_COMPILER=native \
    -DBUILD_TESTING=OFF -DATLAS_GOOGLE_TEST=OFF \
    -DATLAS_PYTHON=OFF -DATLAS_BENCHMARKS=OFF -DATLAS_EXAMPLES=OFF \
    -DATLAS_INTERACTIVE=OFF -DATLAS_INTERACTIVE_RENDERING=OFF
cmake --build build/tbb-gcc
```

Use a fresh build directory when switching compilers or backends. For a CUDA
build, use the `cuda-*` presets. Set `CMAKE_CUDA_ARCHITECTURES` explicitly when
building for another GPU. Otherwise CMake detects the local GPU or falls back
to `89-real`. Docker runtime builds provide their own explicit list.

## Options and constraints

| Option | Effect |
|---|---|
| `ATLAS_DEVICE_SYSTEM` | Selects `TBB` (default) or `CUDA`. Both require TBB for host parallel algorithms. |
| `ATLAS_HOST_COMPILER` | Selects `native` (default) or `nvcc` for TBB. |
| `ATLAS_LOGGING` | Enables engine logging. |
| `BUILD_TESTING`, `ATLAS_GOOGLE_TEST` | Together enable the native test targets and CTest registration. |
| `ATLAS_PYTHON` | Builds the Python extension using Python 3.9+ development headers and nanobind. See the [Python frontend](../frontends/python.md). |
| `ATLAS_BENCHMARKS` | Builds the benchmark targets for the selected backend. |
| `ATLAS_EXAMPLES` | Builds the native example targets available for the enabled features. |
| `ATLAS_INTERACTIVE` | Builds the native execution library and `atlas-interactive` executable. |
| `ATLAS_INTERACTIVE_RENDERING` | Adds the OpenGL renderer to Interactive. Switch it off for headless execution without graphics dependencies. CMake turns it off whenever `ATLAS_INTERACTIVE` is off. See the [Interactive frontend](../frontends/interactive.md). |

---

[← Build dependencies](dependencies.md) · [Contents](../README.md) · [Atlas architecture →](../architecture/overview.md)
