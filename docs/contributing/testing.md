# Testing Atlas

Select checks by the behavior that changed. Core, Interactive, and Python have
separate suites, and a windowed example also needs a display for inspection.

## Suites and coverage

| Changed behavior | Suite and environment |
|---|---|
| Core algorithms, builders, or state | `tests/atlas/<module>/`. The `atlas_tests` executable collects every Core case. A directory such as `sink/` also builds a focused executable, `atlas_tests_sink`. Exercise TBB and check CUDA on a suitable toolchain and GPU. |
| Interactive execution, JSON protocol, or session lifecycle | `atlas_tests_interactive`. The suite links the execution library and can run with rendering disabled. |
| Render views, poses, or triangle meshes | `atlas_tests_interactive_rendering`. Enable rendering to build the geometry tests. They generate line vertices without opening a window. |
| Python bindings | Run the standard-library `unittest` suite against an installed wheel. Backend selection and parity cases use fresh processes because native types bind to the first loaded engine. See the [wheel and test commands](../../tests/python/README.md). |
| Benchmark changes | Use the small benchmark smoke configuration to check execution. Measure performance in a separate benchmark run under recorded conditions. |

## Run a native suite

Native tests require `BUILD_TESTING=ON` and `ATLAS_GOOGLE_TEST=ON`. The debug
presets enable both. From the repository root, configure a debug build, build
the target, then select its registered cases in CTest.

```bash
cmake --preset tbb-debug
cmake --build --preset tbb-debug --target atlas_tests_sink
ctest --preset ctest-tbb-debug -R '^atlas_tests_sink\.'
```

## Native test conventions

- Include `<gtest/gtest.h>` directly. GoogleTest supplies the program entry
  point. Name files `<subject>_tests.cpp` and cases `TEST(Subject, Behavior)`.
- Keep fixtures and local aliases in an anonymous namespace. Define extended
  host/device lambdas in namespace-scope helpers when compiling Core tests with
  nvcc. The generated private GoogleTest body cannot enclose an extended lambda.
- Mirror the module directories under `tests/atlas/`. CMake discovers new
  `.cpp` files there and registers each case with a target-name prefix.

## Example checks

The current C++ and Python `00_template` and `01_cylinder` programs take an
optional positional step count. For changes to those programs, verify the
documented initial state at zero steps and a bounded run such as 40 steps.
Include invalid arguments when changing parsing.

Windowed Interactive examples load their configuration directly. Start the
affected executable without arguments on a display or Xvfb, inspect its initial
frame, and close the window after it has advanced. For install changes, launch
the installed executable from a different working directory to check config and
asset lookup.

For `02_intake`, the default `config_2.json` should show a traveling wave around
the ring, including the last-to-first wing pair. To inspect synchronized motion,
select `config_1.json` in `main()`, rebuild, and launch. Restore the intended
selection after the check. For bounded display-free stepping, use the
[Interactive JSONL service](../frontends/interactive.md#jsonl-commands). Run
from the directory containing the copied intake assets when using its relative
OBJ paths.

Report completed checks with their target and backend. The [CI guide](../operations/ci.md)
lists the checks configured for each workflow.

---

[← Coding style](coding-style.md) · [Contents](../README.md) · [Docker images →](../operations/docker.md)
