# Build dependencies

A native TBB build needs a C++20 toolchain and TBB. A CUDA build also needs
nvcc. Which Python, test, and graphics dependencies you need depends on the
targets you enable. The full debug and release presets include Python and
windowed Interactive examples.

## Requirements by build

| Configuration | Requirements |
|---|---|
| All builds | A C compiler, a C++20 compiler, CMake 3.20 or later, TBB, and the required source submodules. The Ninja presets require CMake 3.21 or later. |
| Native TBB | A host C/C++ toolchain. Atlas uses `std::vector` for buffers and TBB for parallel algorithms. |
| CUDA or TBB compiled with nvcc | A CUDA toolkit and a compatible host compiler. Running CUDA simulations also requires a supported GPU and driver. |
| Python bindings | Python 3.9 or later with development headers and the nanobind submodule. |
| Interactive execution | The nlohmann/json submodule for configuration and JSONL commands. The headless execution library can be built independently of the renderer. |
| Interactive rendering | OpenGL, GLEW, GLFW, and GLM. The CUDA renderer can use CUDA/OpenGL interop. |

On Ubuntu, install the host packages for the full presets with

```bash
sudo apt-get install -y build-essential cmake ninja-build libtbb-dev python3-dev \
    libgl1-mesa-dev libglew-dev libglfw3-dev libglm-dev
```

## Source dependencies

Each directory under `external/` is pinned by the repository. To populate the
build dependencies in a fresh checkout, run the following command.

```bash
git submodule update --init --recursive -- external/
```

| Library | Release in this checkout | Used for |
|---|---|---|
| tinyobjloader | `v2.0.0rc13` | OBJ meshes through the v2 `ObjReader` API |
| googletest | `v1.18.0` | Native test suites |
| googlebenchmark | `v1.9.5` | Benchmark executables |
| protobuf | `v36.2` | Snapshot serialization and generated C++ bindings |
| nlohmann/json | `v3.12.0` | Interactive configuration and JSONL messages |
| nanobind | `v2.15.0` | Python bindings with Python 3.9 support |

Recursive initialization also populates the nested dependencies of the pinned
libraries. Git records the exact submodule revisions in the parent checkout.

When adding a dependency, check which native builds, Python wheels, and Docker
images need it.

## CUDA compilation

When nvcc is selected, CMake requires the compiler and discovered CUDA toolkit
to have the same major and minor version. The Docker CUDA images use toolkit
13.4.1 by default.
CUDA 13 moves CCCL, including Thrust, below the toolkit's `include/cccl`
directory. CMake propagates that directory when present so host-compiled Atlas
translation units see the same headers as nvcc. CUDA 12 uses the direct include
layout.

CMake defines exactly one of `ATLAS_BACKEND_CUDA` and `ATLAS_BACKEND_TBB`.
Buffer, memory, and parallel primitives use that definition to select storage
and execution behavior. Both backends use the host C/C++ toolchain for
serialization, logging, and external dependencies.

For container builds, `tbb-dev` provides native GCC/G++ and `cuda-dev` adds
nvcc. The `tbb` and `cuda` runtime images include the installed Python package
and native Atlas applications. See [Docker operations](../operations/docker.md)
for image targets, Ubuntu versions, and runtime commands.

---

[Contents](../README.md) · [Building Atlas →](build.md)
