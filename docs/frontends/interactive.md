# Interactive execution and rendering

Interactive runs Atlas simulations as sessions. The JSONL executable accepts
one JSON request per input line, and a native application can issue the same
commands directly in C++. Each session owns its simulation state. Either
entry point can step it, request statistics, or show it in a window.

## Building and starting

For a windowed example, follow the [intake instructions](../../examples/interactive/02_intake/README.md).
The example loads the configured meshes, opens a window on the initial wing
pose, and starts advancing the session. For scripted use, build the JSONL
service from the repository root. The command below builds the TBB executable
with graphics disabled. The [dependency guide](../contributing/dependencies.md)
lists its native requirements.

```bash
git submodule update --init --recursive external/tinyobj external/protobuf external/json
cmake -S . -B build/interactive-headless-tbb -G Ninja \
    -DATLAS_DEVICE_SYSTEM=TBB -DATLAS_INTERACTIVE=ON \
    -DATLAS_INTERACTIVE_RENDERING=OFF -DATLAS_PYTHON=OFF \
    -DATLAS_EXAMPLES=OFF -DATLAS_BENCHMARKS=OFF \
    -DBUILD_TESTING=OFF -DATLAS_GOOGLE_TEST=OFF
cmake --build build/interactive-headless-tbb --target atlas-interactive-app
./build/interactive-headless-tbb/src/interactive/atlas-interactive \
    --config examples/interactive/01_cylinder/config.json
```

Startup returns a `create` response with `request_id: "startup"` and the new
`session_id`. To advance the cylinder session once and inspect it, enter these
lines on stdin, using the returned ID. Responses go to stdout and Core logs go
to stderr.

```jsonl
{"request_id":"advance","session_id":1,"command":"step"}
{"request_id":"inspect","session_id":1,"command":"status"}
{"request_id":"stop","command":"shutdown"}
```

Omit `--config` to create sessions by command. A rendering-enabled build
(`ATLAS_INTERACTIVE_RENDERING=ON`) also accepts window commands where a
graphics display is available. The [build guide](../contributing/build.md)
covers backend and preset selection.

## Simulation JSON

The smallest simulation defines a timestep, particle storage, and a grid. The
following configuration has an empty Fluid with capacity for 64 particles.

```json
{
  "dt": 0.01,
  "fluid": {"buffer_size": 64},
  "universe": {"lower_corner": [-1, -1, -1], "upper_corner": [1, 1, 1], "cell_size": 0.25}
}
```

Add initial particle columns to track moving particles or add emitters to
introduce them during a run. A complete object requires `dt`, `fluid`, and
`universe`. The `solvers`, `emitters`, `colliders`, and `sinks` arrays and the
`codec` object are optional. Vectors have three numeric components.
Quaternions are scalar-first, in `[w, x, y, z]` order. For a working example,
use the [two-particle configuration](../../examples/interactive/00_template/config.json).
The [annotated JSONC reference](../../examples/interactive/00_template/reference.jsonc)
shows additional fields with comments. The service reads strict JSON.

| Object | Fields | Meaning |
|---|---|---|
| `fluid` | `buffer_size` (required), `particle_count`, `statistical_weight`, `materials`, `position`, `velocity`, `species`, `temperature`, `translational_energy`, `rotational_energy`, `vibrational_energy` | Fixed particle capacity, live prefix, species table, and optional initial columns. Each supplied initial column has one value per live particle. |
| `materials[]` | `type`, `mass`, `translational_energy`, `rotational_energy`, `vibrational_energy`, `reference_diameter`, `reference_temperature`, `viscosity_index`, `scattering_parameter` | Select `molecule`, `atom`, `ion`, `neutron`, or `solid`. Solid construction uses its mass. Array order determines species indices. |
| `universe` | `cell_size` (required), `lower_corner` and `upper_corner`, or `geometry`. Optional fields include `temperature`, `bulk_velocity`, `field_force`, `gravity`, `thermal_energy`, `knudsen_number` | Domain and fixed grid. A geometry derives the bounds when supplied. Each supplied cell column must match the derived cell count. |
| `solvers[]` | `kernel`, `majorant_sample_pairs`, `majorant_exhaustive_limit` | Choose `hard_sphere`, `variable_hard_sphere`, or `variable_soft_sphere`. Solvers run in array order. |
| `emitters[]` | `source`, `generator` | The source places particles and its paired generator initializes their state. |
| `source` | `type`, `unit`, `tolerance`, `spacing` | `surface` or `volume` emission boundary. |
| `generator` | `type`, `species_ratios`, `species_numbers`, `temperature`, `bulk_velocity`, `seed`, distribution-specific fields | `uniform` uses `min_value` and `max_value`. `jittering` uses `base_value` and `jitter_radius`. `maxwell_sigma` uses `sigma`. `maxwell_boltzmann` can use `species_mass` or the Fluid material dictionary. |
| `colliders[]` | `unit`, `momentum_accommodation_coefficient`, `restitution`, `diffuse_sampling` | The isothermal wall supports `uniform` or `cosine_weighted`. |
| `sinks[]` | `type`, `unit`, `tolerance` | `surface`, `volume`, or `tracing` removal boundary. |
| `codec` | `representative_characteristic_length`, `representative_collision_cross_sectional_area`, `representative_statistical_weight`, `representative_cell_volume` | Optional Knudsen-based per-cell solver selector. |

### Geometry and mesh coordinates

A moving boundary has a `unit` with a required `geometry`. Geometry
coordinates are local to the Unit.

| `type` | Fields |
|---|---|
| `box` | `lower_corner`, `upper_corner` |
| `circle` | `center`, `normal`, `radius` |
| `cylinder` | `center`, `radius`, `height`, optional `open` |
| `plane` | `normal`, `offset` |
| `sphere` | `center`, `radius` |
| `square` | `center`, `normal`, `side_length` |
| `triangle` | `a`, `b`, `c` |
| `triangle_mesh` | `triangles`, each a three-vertex array, or `file` (OBJ path), plus optional `translation` |
| `polygonal_prism` | `center`, `side_count`, `radius`, `height` |

For a triangle mesh, supply either an OBJ `file` or a nonempty `triangles`
array. `CoreFactory` uses `TriangleMesh::load_from_obj()` for OBJ files and
retains the mesh for the session. Relative file paths resolve from the process
working directory. When using the JSONL service with the intake configurations,
start it from the built or installed intake example directory containing
`assets/`, or supply absolute OBJ paths.

Mesh `translation` defaults to `[0, 0, 0]`. It shifts vertices before the Unit
pose is applied. For a hinge at point `p` in an OBJ assembly, set the mesh
translation to `-p` so the hinge lies at the local origin. Set the Unit
translation to `p` to place that origin at the hinge in world coordinates.
With the identity orientation, the two translations restore the original mesh
placement. Rotating the Unit now turns the mesh about the hinge. See the
[intake hinge layout](../../examples/interactive/02_intake/README.md#initial-geometry-and-hinges).

### Unit pose and angular motion

A Unit accepts `translation`, `orientation`, `velocity`, `acceleration`,
`angular_velocity`, and `angular_acceleration`. To prescribe repeated opening
and closing, configure `angular_oscillation` in place of the angular velocity
and acceleration. The following Unit makes a smooth four-second cycle around
the world x axis.

```json
{
  "geometry": {"type": "box", "lower_corner": [0, 0, 0], "upper_corner": [1, 0.1, 0.1]},
  "angular_oscillation": {
    "axis": [1, 0, 0],
    "amplitude": 0.34906585,
    "period": 4.0,
    "smooth": true,
    "elapsed": 0.0
  }
}
```

| Field | Meaning |
|---|---|
| `axis` | Required finite, nonzero world-space rotation axis. |
| `amplitude` | Required signed maximum angular displacement in radians. |
| `period` | Required positive duration of a complete cycle in simulation seconds. |
| `smooth` | Optional boolean, default `true`. Selects the smooth or constant-speed motion profile. |
| `elapsed` | Optional number, default `0.0`. Initial time in the cycle, in seconds. Core requires a finite value in `[0, period)`. |

The configured orientation sets the zero-angle reference. At construction,
the Unit applies the angle and angular derivatives for `elapsed`. Its linear
position stays at the configured starting translation. Giving neighbouring
wings the same `period` and successively larger `elapsed` values produces the
traveling wave in the [second intake case](../../examples/interactive/02_intake/config_2.json).

Let $A$ be the amplitude, $T$ the period, and $t$ the simulation time plus
`elapsed`. With `smooth` enabled, the angle is
$A(1 - \cos(2\pi t/T))/2$. Starting from cycle time zero, the Unit leaves
the reference pose at rest, reaches $A$ halfway through the period, and
returns to rest at the reference pose after one period.

With `smooth` disabled, let $p = (t \bmod T)/T$. The angle is $2 A p$
for $p < 0.5$ and $2 A(1-p)$ for the second half-cycle. Angular speed is
constant within each half. At a reversal the velocity takes its new value,
$+2A/T$ at phase zero and $-2A/T$ at phase one-half. The ordinary
acceleration field is zero. The instantaneous reversal has no finite
acceleration.

Each simulation step advances the pose, including any configured linear
motion. Pause freezes automatic updates. Restart restores the configured
elapsed time, pose, and derivatives. Moving-wall reflections use the Unit's
surface velocity and the renderer draws its current pose. See the
[Unit reference](../atlas/unit/unit.md).

## JSONL commands

Each request has a `command`, an optional caller-supplied `request_id`, and a
`payload` object for command arguments. The decoder also accepts arguments at
the top level. The process-scoped commands are `validate`, `create`, and
`shutdown`. All others require a `session_id`. Responses echo the
`request_id` and include `success`, plus `message`, `error`, `session_id`, or
`status` where applicable.

| Command | Payload | Effect |
|---|---|---|
| `validate` | `target`, `config` | Build and discard a Core object. |
| `create` | `config`, optional `output` | Build a session and return its ID and ready status. |
| `step` | optional `step_count` (default 1) | Advance the selected session immediately. |
| `start` | none | Let the application loop advance this session. |
| `pause` | none | Stop automatic updates. |
| `status` | none | Return state, step, simulation time, live particle count, and the numbers of configured sources and sinks. |
| `save` | `path` | Flush CSV output and save a Core snapshot under the requested directory. |
| `restart` | none | Rebuild from the original configuration, reset statistics, and return to the ready state. |
| `render_open` | none | Open a window for this session in a rendering build. |
| `render_close` | none | Close the selected session's window. |
| `close` | none | Release a session, closing its window first if selected. |
| `shutdown` | none | Close rendering and request process shutdown. |

### Validating a configuration

Supported targets are `material`, `geometry`, `unit`, `fluid`, `universe`,
`solver`, `source`, `generator`, `emitter`, `collider`, `sink`, `codec`, and
`simulation`. A generator target wraps `generator` and optional `materials`
inside `config`. An emitter target wraps `source`, `generator`, and optional
`materials`. A simulation target takes a complete simulation object.

```jsonl
{"request_id":"check","command":"validate","payload":{"target":"universe","config":{"lower_corner":[-1,-1,-1],"upper_corner":[1,1,1],"cell_size":0.25}}}
```

A successful reply to this request is
`{"request_id":"check","success":true,"message":"valid"}`. The decoder checks
syntax, types, vector dimensions, enum spellings, and the required fields of
partial targets. Core builders check particle and cell column lengths and
the constraints specific to each geometry or policy. Material leaves are
direct Core values. A dictionary builder requires a nonempty supplied
dictionary, but `validate material` accepts some nonphysical scalar properties.

Full-simulation validation uses the same Core construction path as `create`.
A decoding or builder exception returns `success: false` and an `error` string.
A failed creation leaves the session table intact. The transport continues
reading after a malformed request.

### Inspecting and saving a run

Start the service without `--config` to try the following sequence. The first
line creates an empty simulation and enables CSV output. Use the ID returned
by `create` for the remaining session commands.

```jsonl
{"request_id":"new","command":"create","payload":{"config":{"dt":0.01,"fluid":{"buffer_size":64},"universe":{"lower_corner":[-1,-1,-1],"upper_corner":[1,1,1],"cell_size":0.25}},"output":{"csv_enabled":true,"output_directory":"results","csv_filename":"statistics.csv"}}}
{"request_id":"advance","session_id":1,"command":"step","payload":{"step_count":3}}
{"request_id":"inspect","session_id":1,"command":"status"}
{"request_id":"save","session_id":1,"command":"save","payload":{"path":"snapshots"}}
{"request_id":"reset","session_id":1,"command":"restart"}
{"request_id":"close","session_id":1,"command":"close"}
{"request_id":"stop","command":"shutdown"}
```

After the three manual updates, `status` reports step 3. CSV rows in
`results/statistics.csv` record completed steps and include the current and
cumulative numbers of particles spawned by each source and removed by each sink. The `save` command
flushes CSV output and writes `fluid.bin` and `universe.bin` under
`snapshots/time_step_3/`. Restart rebuilds the simulation at step 0 and begins
a fresh CSV file at the same path.

## Components and ownership

The execution library `atlas::interactive` provides commands and sessions.
`JsonLinesTransport` reads and writes the protocol, and `JsonCodec` translates
it to typed requests and responses. A native caller can supply its own
`SimulationConfig` or decode a file through the same codec. The
[example writing guide](../../examples/interactive/00_template/README.md)
shows how to put a scene and its entry point into a numbered executable target.

`InteractiveApplication` routes simulation commands to `Server`, which owns
sessions and their IDs. Each Session retains the original configuration, its
Core System, statistics, run state, and optional CSV writer. `CoreFactory`
(also named `SystemFactory`) translates configuration into Core builder calls
and retains mesh resources. A rendering build adds the
`atlas::interactive-rendering` library and links it into the service.
See [frontend boundaries](../architecture/frontends.md) for the ownership
relationship between the application, sessions, and renderer.

## Rendering and lifetime

To frame a native scene, construct a `Camera(position, target, up)` and pass
it to `RenderManager(initial_camera)`. The up direction defaults to
`(0, 1, 0)`. Projection setters control the remaining camera settings. Each
new window receives a copy of the configured camera. A default-constructed
manager uses the standard view. Camera state belongs to the presentation layer.

The manager displays one session at a time. Opening an already selected
session succeeds. To open another, close the active window first. For a
rendering-enabled service use `render_open` and `render_close` with the
selected session's ID. Closing the native window or issuing `render_close`
leaves the session available to run or step. Closing the selected session
or shutting down releases the graphics resources first.

### From live state to a frame

1. `InteractiveApplication::update()` advances running sessions through the
   Server and asks the manager to draw when a frame is due.
2. `Session::scene_view()` supplies live particle buffers, Universe bounds,
   and current boundary poses and geometry. For a file-backed mesh it borrows
   the same locally translated Core mesh used by the simulation.
3. `RawStateProvider` uses `StateBridge` to upload particles to reusable OpenGL
   buffers. TBB uploads from host-accessible memory. CUDA normally copies
   between registered device buffers and recreates registrations when buffers
   grow. It stages through host memory if registration is unavailable.
4. `ParticleLayer` draws particles. `GeometryLayer` uses the boundary poses to
   draw geometry, displaying infinite planes as patches sized from the Universe.
   Borrowed geometry references are cleared after the frame. Views of Core
   data must expire before a resize, restart, or session destruction.

Headless builds still handle simulation and validation commands. Window
commands return the error `Rendering is unavailable in this build.` Native rendering
commands go through `InteractiveApplication` because a direct `Server` owns
no renderer. The implemented presentation path is the native window.
`OffscreenTarget` has no headless OpenGL context and `FrameStream` has no
concrete encoder or network transport.

---

[← Python bindings](python.md) · [Contents](../README.md) · [Contributing a change →](../contributing/workflow.md)
