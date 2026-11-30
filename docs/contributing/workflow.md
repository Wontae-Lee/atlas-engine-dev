# Contributing a change

Before editing, identify which component owns the behavior and which public API
exposes it. Start with the [architecture overview](../architecture/overview.md) and the
[Core module index](../atlas/README.md) or frontend guide for the code you plan
to change. Native C++, Python, and Interactive share a computational Core.
When a change crosses an API boundary, trace it from the caller through to the
object that owns the data.

## What to document

| Change | Update |
|---|---|
| Core API, ownership, or numerical behavior | The matching guide under [Core modules](../atlas/README.md). Include units, defaults, and migration steps for a breaking API change. |
| Order of operations in `System::update()` | The [simulation pipeline](../architecture/simulation-pipeline.md). |
| Responsibilities shared between components | The [frontend boundaries](../architecture/frontends.md) and the affected [Python](../frontends/python.md) or [Interactive](../frontends/interactive.md) guide. |
| Example target, configuration, or entry point | The example README and the [examples index](../../examples/README.md). Check that each published command works with the documented version. |

When adding or moving a chapter, update the [handbook contents](../README.md)
and the navigation links in the adjacent chapters. For a new Core module,
also add its guide to the corresponding group in the [Core module index](../atlas/README.md).

## Prepare the change for review

Use the [coding style](coding-style.md) for implementation and examples. Refer
to the [build guide](build.md) for toolchains and the [testing guide](testing.md)
for checks relevant to your change. Report which backend and targets were
actually checked. Group related changes together so a reviewer can follow the
public behavior, implementation, and validation in one patch.

## Repository instructions for coding agents

[AGENTS.md](../../AGENTS.md) gives the repository rules and selects the skills
for each task. The [shared task map](../../.agents/common-skills/AGENTS.md)
covers reusable code and writing conventions. [Atlas-local skills](../../.agents/local-skills/)
cover engine ownership, frontend integration, and example targets.

---

[← Interactive execution and rendering](../frontends/interactive.md) · [Contents](../README.md) · [Coding style →](coding-style.md)
