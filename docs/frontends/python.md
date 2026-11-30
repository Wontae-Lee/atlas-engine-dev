# Python bindings

The `atlas-engine` distribution exposes Atlas Core as the `atlas` Python
package. Construct a `System`, call `update()` to advance by one timestep,
then read particle or cell state from the System. Both the TBB and CUDA
extensions expose the same Python classes and return NumPy arrays in host
memory.

## Installing from PyPI

Install the package in the Python environment where the simulation will run.

```bash
python -m pip install atlas-engine
```

The project publishes TBB wheels for supported Linux x86_64 interpreters.
When pip builds from a source distribution, install the
[native build dependencies](../contributing/dependencies.md) first. For a
checkout or a combined TBB/CUDA wheel, see [Building the module](#building-the-module)
and [Packaging a wheel](#packaging-a-wheel-and-installing-it-later).

## Default engine

Choose a backend before importing any native classes or computational
submodules. This example selects the CPU extension in the published wheel.

```python
import atlas

print(atlas.available_engines())
atlas.set_default_engine("tbb")
print(atlas.get_default_engine())
```

`available_engines()` lists installed extensions. If `"cuda"` is installed,
select it to run on a GPU with a compatible driver. When both extensions are
installed, the default is `tbb`. A CUDA-only installation defaults to `cuda`.
Requesting a missing extension raises an error. Parallel floating-point results
can differ between backends.

`ATLAS_DEFAULT_ENGINE=tbb` or `ATLAS_DEFAULT_ENGINE=cuda` sets the process
default. Importing `atlas` or querying that default leaves the engine choice
open. The first import of a native class or computational submodule loads the
extension. After that, `set_default_engine()` accepts the current engine and
raises `RuntimeError` for a different one. Start a new process to switch.

## Constructing and advancing a System

Public creation APIs are PascalCase classes. Import them from `atlas` or
from the module that owns the type. Free math, sampling, and serialization
functions use snake_case. The following System has an empty Fluid, a cubic
grid, and a spherical volume sink.

```python
from atlas import Float3, Fluid, Sphere, System, Unit, Universe, VolumeSink

shape = Sphere(Float3(0.5), 0.1)
boundary = VolumeSink(Unit(shape))
simulation = System(
    Fluid(buffer_size=16),
    Universe(Float3(0), Float3(1), cell_size=0.5),
    dt=0.01,
    sinks=[boundary],
)

simulation.update()
print(simulation.fluid.particle_count)
positions = simulation.fluid.positions()
print(simulation.universe.cell_count)
print(simulation.searcher.cell_count)
```

`System(...)` consumes the Fluid and Universe arguments. Read and modify
them through `simulation.fluid` and `simulation.universe` as soon as the
constructor returns, even if the original Python variables are still in scope.
The System also owns its searcher. `simulation.searcher` exposes classification
results, while `update()` drives solver execution. The [simulation
pipeline](../architecture/simulation-pipeline.md) describes one update.

### Runnable Python examples

From the repository root, run one of the numbered examples against the
installed package. The template starts with two moving particles. The cylinder
example adds DSMC flow. The argument sets the number of update steps.

```bash
python examples/python/00_template/main.py 40
python examples/python/01_cylinder/main.py 40
```

The [template writing guide](../../examples/python/00_template/README.md)
explains how to construct a new simulation in its own example directory.

## NumPy state and mesh arrays

`Fluid.from_arrays()` accepts contiguous host arrays with the following shapes
and element types. Mesh construction also accepts NumPy vertex and face arrays.

| Input | Shape | NumPy dtype |
|---|---|---|
| Fluid positions and velocities | `(N, 3)` for `N` live particles | `np.float32` |
| Initial species IDs | `(N,)` | `np.uint64` |
| Mesh vertices | `(V, 3)` for `V` vertices | `np.float32` |
| Mesh face indices | `(F, 3)` for `F` triangle faces | `np.int64` |
| Optional face normals | `(F, 3)` | `np.float32` |

Fluid, Universe, and searcher read-back methods return owned host copies.
Use the appropriate state setter to apply edits to the simulation. On CUDA,
requesting an array transfers the requested data from device to host memory.
The native renderer has a separate [Core buffer transfer
path](interactive.md#rendering-and-lifetime).

`Fluid.load()` and `Universe.load()` restore snapshots from a string or
`pathlib.Path`. `Universe.from_geometry()` derives a grid from a shape.
`TriangleMesh` accepts an OBJ path, triangle list, or vertex/index arrays.
`Plane` accepts a normal and offset or a point and normal.

## Registered modules

Public modules follow the directory structure of `include/atlas/` and
re-export the corresponding native classes and functions.

| Public module | Registered API |
|---|---|
| `math` | Vectors, matrices, quaternions, constants, and free math functions |
| `spatial` | Ray, hit results, AABB queries and transforms, BVH, LBVH, and SAHBVH |
| `geometry` | Geometry queries, primitives, and meshes |
| `sync`, `unit` | Pose transforms and moving geometry |
| `material` | Material types, species classes, and MaterialDictionary |
| `fluid`, `universe` | State owners, array access, creation, and snapshot loading |
| `source`, `generator` | Emission sources and velocity/species generators |
| `solver`, `codec` | DSMC kernels and solver, and the Knudsen codec |
| `collider`, `sink` | Isothermal reflection and volume, surface, or tracing removal |
| `system` | Simulation assembly, component access, persistence, and stepping |
| `searcher` | Spatial hashing and host copies of search results |
| `random`, `sampling` | Random engines, distributions, seeds, and sampling helpers |
| `serialization` | Binary snapshot reading, writing, and state restoration |

Nested paths such as `math.vector`, `math.matrix`,
`spatial.bounding_volume_hierarchy`, `solver.dsmc`, and `solver.dsmc.kernel`
expose the same registered types as their parents. Concrete classes such as
`Sphere`, `Molecule`, `VolumeSource`, and `UniformGenerator` are Python
subclasses of their umbrella type. For a constructed sphere,
`type(shape) is Sphere` and `isinstance(shape, Geometry)` both hold.
Operations specific to a leaf type, such as `IsothermalCollider.reflect()`
and its accommodation coefficient, belong to that class.

Core's template infrastructure (`core`, `buffer`, `container`, `memory`,
`parallel`, and `scan`), device views, logging, and low-level kernel
implementations are internal to the native side.

### Math API

| Type | Operations |
|---|---|
| `Bool3` | Default, copy, and component construction, writable components, component-wise `&`, `\|`, and `~`. Reduce with `all()`, `any()`, or `none()`. Implicit truth conversion raises `TypeError`. |
| `Int3` | Component access, checked indexing (including negative indices), arithmetic, comparisons, extrema, and zeroing. |
| `Float3` | Checked indexing, scalar and vector arithmetic, comparisons, dot and cross products, length, normalization, reflection, projection, and tangent queries. |
| `Float3x3` | Nine writable components, flat or row/column indexing, arithmetic, determinant, transpose, inverse, and linear solves. `try_inverse()` and `solve()` return `None` on failure. |
| `Quaternion` | Component, axis-angle, Euler, and matrix construction, writable components, indexing, arithmetic, normalization, interpolation, rotation, and matrix conversion. |

Free math helpers include `dot`, `cross`, `clamp`, `normalized_or`,
`orthonormal_basis`, `spherical_direction`, matrix operations, and
`solve_quadratic`. Exported constants include `pi`, `SQRT_TWO`,
`boltzmann_constant`, `gravity`, `eps`, `tol`, `far`, and `inf`. See the
[math export list](../../bindings/python/atlas/math/__init__.py).

## Building the module

For native development, enable `ATLAS_PYTHON` and use a Python 3.9+ interpreter
with development headers. From the repository root, configure the dependencies
and build the TBB extension target.

```bash
git submodule update --init --recursive external/nanobind external/tinyobj external/protobuf
cmake -S . -B build/tbb \
    -DATLAS_DEVICE_SYSTEM=TBB \
    -DATLAS_PYTHON=ON \
    -DBUILD_TESTING=OFF -DATLAS_GOOGLE_TEST=OFF \
    -DATLAS_BENCHMARKS=OFF \
    -DATLAS_EXAMPLES=OFF \
    -DATLAS_INTERACTIVE=OFF \
    -DATLAS_INTERACTIVE_RENDERING=OFF
cmake --build build/tbb --target atlas_python
```

The target produces the private `_core_tbb` extension (`_core_cuda` in a CUDA
build). An importable package includes the public modules under
`bindings/python/atlas`. An editable installation combines these components in the current Python environment.

```bash
python -m pip install -e .
python -c "import atlas; print(atlas.math.Bool3)"
```

### Registration layout

| Source | Responsibility |
|---|---|
| [module.cpp](../../bindings/python/atlas/module.cpp) | Defines the extension entry point, version, and native submodule registration order. |
| [math/vector/bool3.h](../../bindings/python/atlas/math/vector/bool3.h) | Registers `Bool3` in `atlas::python::math::register_bool3`. Other types and functions have matching registration headers. |
| [math/__init__.py](../../bindings/python/atlas/math/__init__.py) | Re-exports native names through `atlas.math`. The root package lazily resolves PascalCase exports. |
| [CMakeLists.txt](../../bindings/python/atlas/CMakeLists.txt) | Builds the selected extension with an engine-specific nanobind domain. |
| [_engine.py](../../bindings/python/atlas/_engine.py) and [_core.py](../../bindings/python/atlas/_core.py) | Validate and load the chosen extension once, then forward public imports. |

To expose a type, add its registration header under the matching C++ module
path, call it from `module.cpp`, and re-export its name in the module's
`__init__.py`. Include the nanobind caster for each STL argument or return
type. `System` uses an in-place `__init__` to consume move-only arguments
once. Other owner constructors use `nb::new_` to return a native object
as the requested Python subtype.

`bindings/python/atlas/detail/array.h` handles NumPy transfers.
`detail/ownership.h` retains native resources referenced by Geometry, Unit,
Source, Collider, Sink, and System. State-name dispatch lives beside its
owner in `fluid/fluid_state.h` and `universe/universe_state.h`. BVH, searcher,
serialization, collider, and sink adaptations live in their feature directories.
Source distributions include native sources and headers. Repository-root
include patterns keep local CMake build trees out of release archives.
Wheels contain the built extension and its Python modules.

## Packaging a wheel and installing it later

For a redistributable wheel, use the `wheel` Docker stage. It supplies
scikit-build-core, nanobind, build, auditwheel, and patchelf. Initialize the
submodules first because the build script compiles the mounted checkout.
This command produces the CPU-only wheel. Omit `ATLAS_WHEEL_BACKENDS` to
produce both wheel variants.

```bash
git submodule update --init --recursive \
    external/nanobind external/tinyobj external/protobuf

docker build --target wheel -t atlas-wheel .
docker run --rm -v "$PWD":/workspace -w /workspace \
    -e ATLAS_WHEEL_BACKENDS=TBB \
    atlas-wheel -c 'bash scripts/build_wheels.sh'
```

| Wheel directory | Contents and requirements |
|---|---|
| `dist/tbb/` | The `_core_tbb` extension and its TBB runtime. Runs on the CPU without a GPU or driver. |
| `dist/cuda/` | Both native extensions, built with the same Python interpreter. Selecting CUDA requires a GPU and matching host NVIDIA driver. Selecting TBB loads only the TBB extension. |

The [wheel script](../../scripts/build_wheels.sh) builds TBB first, even for a
CUDA-only output request. It passes the raw TBB extension to the CUDA build
through `ATLAS_PYTHON_TBB_EXTENSION`. Direct CMake or scikit-build builds
produce only the selected engine unless given this path. Both wheel variants
share a distribution name. Install the combined CUDA wheel to make both engines
available in one environment.

The script uses auditwheel to repair the distribution and bundle runtime
dependencies such as `libtbb` and, for CUDA, `libcudart`. The NVIDIA driver
(`libcuda.so.1`) comes from the host. Nanobind's `STABLE_ABI` produces an
`abi3` wheel on Python 3.12+ for that and later interpreters. Earlier Pythons
use version-specific wheels, such as `cp311`.

```bash
python -m pip install dist/tbb/atlas_engine-*.whl
python -c "import atlas; print(atlas.math.Bool3)"
```

For a local TBB wheel outside Docker, install the build tools and invoke the
build frontend. This wheel uses the host's `libtbb` because it skips auditwheel
repair.

```bash
python -m pip install "scikit-build-core>=0.10" "nanobind>=2.0" build
python -m build --wheel -C cmake.define.ATLAS_DEVICE_SYSTEM=TBB
```

### Checking an installed wheel

Run the binding suite in the environment containing the installed wheel.

```bash
python -X faulthandler -m unittest discover -s tests/python -v
```

Coverage includes constructor identity, module exports, state and snapshot
lifetimes, native ownership after garbage collection, spatial queries,
serialization, error handling, and deterministic steps. For a combined wheel,
set `ATLAS_DEFAULT_ENGINE=tbb` and `ATLAS_DEFAULT_ENGINE=cuda` in separate
runs. The parity test launches each engine in its own subprocess. See the
[Python test guide](../../tests/python/README.md).

---

[← Logging](../atlas/logging/logging.md) · [Contents](../README.md) · [Interactive execution and rendering →](interactive.md)
