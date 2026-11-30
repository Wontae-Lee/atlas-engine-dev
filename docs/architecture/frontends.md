# Frontend boundaries

Python and Interactive are two ways to run the same [Core update
pipeline](simulation-pipeline.md). Each calls Core directly. Application
concerns such as the Python interpreter, JSON decoding, and window management
belong to their respective frontend.

## Entry points and state access

| Entry point | Advance time | Read state |
|---|---|---|
| [Python binding](../frontends/python.md) | Select an installed engine before importing native classes, construct `System`, then call `system.update()`. | Inspect Fluid and Universe properties or request owned NumPy snapshots. |
| [Interactive JSONL service](../frontends/interactive.md#jsonl-commands) | Send `step` for a fixed number of updates, or `start` for automatic stepping. | Request session status or configure CSV output. |
| [Native Interactive example](../../examples/interactive/02_intake/main.cpp) | Send typed requests to `InteractiveApplication::handle()` and drive the application with `update()`. | A window shows the selected session's current geometry poses and live particles. |

## From configuration to a live session

A JSONL request arrives through `JsonLinesTransport` and `JsonCodec`. The
decoder checks field types and structure. A native caller can submit a typed
request directly. In both cases `InteractiveApplication` forwards simulation
commands to `Server`.

On `create`, the Server assigns an ID and creates a Session. Its `CoreFactory`
(also exposed as `SystemFactory`) maps the typed `SimulationConfig` to Core
builder calls. The builders enforce the engine's numerical and physical rules.
Each Session owns one live System, its run state, statistics, and optional CSV
writer. The Server can keep several such sessions alive at once.

## Simulation and window lifetimes

`InteractiveApplication::update()` first delegates to `Server::update()` to
advance running sessions. When rendering is enabled, the application then
asks its `RenderManager` to draw the selected session if a frame is due. The
manager owns the window and renderer. For each frame, `Session::scene_view()`
supplies temporary, read-only particle and geometry views. This leaves the
simulation clock and all OpenGL resources with separate owners.

Closing the window releases graphics resources. The session remains available
for stepping, pausing, or opening another window. Closing the selected session
or shutting down the application releases its renderer first. The headless
build uses the same session and command path without an OpenGL dependency.
The [Interactive guide](../frontends/interactive.md) shows how to configure a
session and operate it with or without a window.

---

[← Simulation pipeline](simulation-pipeline.md) · [Contents](../README.md) · [Core C++ modules →](../atlas/README.md)
