# Docker images

Use a TBB image for CPU simulations and a CUDA image for GPU simulations.
Both runtime images contain Python, NumPy, one Atlas engine, native
executables, examples, and mesh assets. A published image is ready to run.
To include local source changes, build the corresponding target from the
repository [Dockerfile](../../Dockerfile).

## Published images

After a successful publication, the `linux/amd64` images can be used without
a source checkout or local compilation:

```bash
docker pull ghcr.io/wontae-lee/atlas-engine-dev:tbb-ubuntu22.04
docker run --rm ghcr.io/wontae-lee/atlas-engine-dev:tbb-ubuntu22.04 python /opt/atlas/examples/python/01_cylinder/main.py
docker run --rm --gpus all ghcr.io/wontae-lee/atlas-engine-dev:cuda-ubuntu24.04 python /opt/atlas/examples/python/01_cylinder/main.py
```

The engine tags are `tbb-ubuntu22.04`, `tbb-ubuntu24.04`, `cuda-ubuntu22.04`, and
`cuda-ubuntu24.04`. Tags prefixed with the package version, such as
`<version>-tbb-ubuntu22.04`, are also produced. The short `tbb` and `cuda` aliases
use Ubuntu 22.04. A tag is available only after it has been published, and
anonymous pulls require a public package.

For workflow controls, permissions, and tag updates, see
[Docker publication](releases.md#docker-publication).

## Runtime images

| Target | Base | Installed Atlas engine | Host GPU requirement |
|---|---|---|---|
| `tbb` | Ubuntu | TBB Python runtime plus native executables | OpenGL-capable display only when opening a window |
| `cuda` | NVIDIA CUDA runtime on Ubuntu | CUDA Python runtime plus native executables | NVIDIA GPU/driver and Container Toolkit; display access when opening a window |

The default final target is `tbb`. Its build and runtime do not require the
CUDA toolkit. The CUDA image uses a matching CUDA development image to build
the package; its final image contains runtime libraries instead of the compiler.
Neither image needs a GPU during its build.

Build the desired image from a checkout with its submodules populated:

```bash
git submodule update --init --recursive
docker build --target tbb -t atlas:tbb .
docker build --target cuda -t atlas:cuda .
```

The build downloads Ubuntu packages, Python build dependencies, and CMake
dependencies such as Abseil. After the build, run the included DSMC example
with the matching image.

```bash
docker run --rm atlas:tbb python /opt/atlas/examples/python/01_cylinder/main.py
docker run --rm --gpus all atlas:cuda python /opt/atlas/examples/python/01_cylinder/main.py
```

### CUDA host setup

CUDA execution requires a compatible NVIDIA driver on the host and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
configured for Docker. The CUDA development image supplies nvcc for compilation.
The host Container Toolkit exposes the GPU to the running container.
The CUDA 13.4 image needs a driver compatible with CUDA 13.x; NVIDIA specifies
an R615 or newer driver for new 13.4 features in its
[release notes](https://docs.nvidia.com/cuda/archive/13.4.1/cuda-toolkit-release-notes/index.html).
If `docker run --gpus all` reports `failed to discover GPU vendor from CDI`,
check that `nvidia-ctk` is installed on the host. On Ubuntu, follow NVIDIA's
installation guide to install `nvidia-container-toolkit`, then configure Docker
with `sudo nvidia-ctk runtime configure --runtime=docker` and restart the Docker
daemon with `sudo systemctl restart docker`. This changes host Docker settings;
rebuilding the Atlas image does not resolve a missing host runtime.

## Python and files

Python and the package live in `/opt/venv`, which is already on `PATH`.
`python` starts that interpreter, and `pip` installs into that environment.
The default command is `python`, so an interactive session needs only:

```bash
docker run --rm -it atlas:tbb
docker run --rm -it --gpus all atlas:cuda
```

The working directory is `/workspace`. Mount your script and data directory
there, then pass a normal Python command:

```bash
docker run --rm -v "$PWD":/workspace atlas:tbb python simulation.py
docker run --rm --gpus all -v "$PWD":/workspace atlas:cuda python simulation.py
```

Outputs written under `/workspace` persist in that mounted host directory.
Bundled Python examples are under `/opt/atlas/examples/python`, and the
repository's mesh assets are under `/opt/atlas/assets`. A shell is available
with `docker run --rm -it atlas:tbb bash`.

Each image sets `ATLAS_DEFAULT_ENGINE` to its installed engine. Changing that
environment variable only changes which engine Python tries to load. Switch
images when switching backends. See the [Python engine selection rules](../frontends/python.md#default-engine).

## Native executables

Installed executables are on `PATH` under `/opt/atlas/bin`. The default
container command starts Python. Choose a native executable to start an
Interactive session or open an example window.

| Executable | Input and behavior |
|---|---|
| `atlas-interactive` | Reads JSONL commands on stdin. Use `--config` to create a session on startup. A display is needed for `render_open`. |
| `atlas_example_interactive_00_template` | Opens the template window using `00_template/config.json`. |
| `atlas_example_interactive_01_cylinder` | Opens the cylinder window using `01_cylinder/config.json`. |
| `atlas_example_interactive_02_intake` | Opens the traveling-wave case using `02_intake/config_2.json`. Its installed directory also contains `config_1.json` and the OBJ assets. |

The configuration paths in the table are relative to `/opt/atlas/examples/interactive`.

### Start a JSONL session

To control a cylinder session from standard input, run

```bash
docker run --rm -i atlas:tbb atlas-interactive \
    --config /opt/atlas/examples/interactive/01_cylinder/config.json
```

For an intake JSONL session, set the working directory to the installed intake
directory so that the relative OBJ paths resolve. Select the case by filename.

```bash
docker run --rm -i -w /opt/atlas/examples/interactive/02_intake atlas:tbb \
    atlas-interactive --config config_1.json
```

### Open an example window

The cylinder executable needs the host display socket and display environment.
A local X11 session can expose both to the TBB image with this command.

```bash
docker run --rm -it \
    -e DISPLAY \
    -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
    atlas:tbb atlas_example_interactive_01_cylinder
```

Host display authorization policies still apply. The CUDA server needs
`--gpus all`; the CUDA window additionally needs
`NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display`. These images do
not yet include a headless OpenGL context or network frame transport. See
[Interactive frontend](../frontends/interactive.md) for the JSON control and rendering APIs.

## Build options

| Build argument | Default | Purpose |
|---|---|---|
| `UBUNTU_VERSION` | `22.04` | Ubuntu base version; `24.04` is also configured |
| `CUDA_VERSION` | `13.4.1` | CUDA version for the CUDA development and runtime bases |
| `CMAKE_CUDA_ARCHITECTURES` | `75-real;80-real;86-real;89-real;90` | CUDA machine-code targets and compute 90 PTX |
| `BUILD_JOBS` | `2` | Parallel compile jobs during package and runtime builds |

Ubuntu 24.04 images use the same targets:

```bash
docker build --target tbb --build-arg UBUNTU_VERSION=24.04 -t atlas:tbb-ubuntu24.04 .
docker build --target cuda --build-arg UBUNTU_VERSION=24.04 -t atlas:cuda-ubuntu24.04 .
```

When overriding `CUDA_VERSION`, choose an NVIDIA tag available for the selected
Ubuntu version in both `devel` and `runtime` variants. The default architecture
list makes GPU targets explicit even when building without a GPU. To build for
a specific target, override it with CMake's architecture syntax:

```bash
docker build --target cuda \
    --build-arg CMAKE_CUDA_ARCHITECTURES=89 \
    --build-arg BUILD_JOBS=4 \
    -t atlas:cuda-sm89 .
```

Select architectures supported by the chosen CUDA toolkit and the GPUs that
will run the image. The architecture list affects build time and image size.

## Development and packaging images

| Target | Contents |
|---|---|
| `tbb-dev` | GCC/G++, TBB development libraries, CMake, Ninja, Python development headers, and a Python virtual environment |
| `cuda-dev` | The same host development tools plus the CUDA toolkit and nvcc |
| `dev` | Compatibility alias for `cuda-dev` |
| `wheel` | CUDA development tools plus the wheel packaging/repair tools used by `scripts/build_wheels.sh` |

These targets start Bash with a toolchain for building Atlas from a mounted
checkout. Mount the source tree at `/workspace` when starting a container.

```bash
docker build --target tbb-dev -t atlas:tbb-dev .
docker run --rm -it -v "$PWD":/workspace atlas:tbb-dev
docker build --target cuda-dev -t atlas:cuda-dev .
docker run --rm -it --gpus all -v "$PWD":/workspace atlas:cuda-dev
```

Add GPU access when running CUDA code. The [native build guide](../contributing/build.md)
covers CMake commands and the [Python packaging guide](../frontends/python.md#packaging-a-wheel-and-installing-it-later)
covers redistributable wheels.

---

[← Testing Atlas](../contributing/testing.md) · [Contents](../README.md) · [Continuous integration →](ci.md)
