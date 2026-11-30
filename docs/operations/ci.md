# Continuous integration

Atlas validates native and Python changes in separate GitHub Actions workflows.
Both run on pull requests targeting `main`, on manual dispatch, and when the
release workflow calls them. For changes pushed directly to `main`, start a
manual run to obtain validation results.

## Validation jobs

| Workflow | Environment | Checks and artifacts |
|---|---|---|
| [Core CI](../../.github/workflows/ci-core.yml) | GCC/G++, TBB, Ubuntu 22.04 and 24.04 | Builds `atlas_tests`, runs the aggregate CTest cases, and uploads CTest logs on failure. |
| [Python CI](../../.github/workflows/ci-python.yml) | TBB, Ubuntu 22.04 with Python 3.10 and Ubuntu 24.04 with Python 3.12 | Builds a wheel from the source distribution, checks metadata and imports, then runs the binding tests and cylinder example. Uploads distributions and logs. |

To run validation without starting a release, open **Actions**, select
**Core CI** or **Python CI**, then select **Run workflow** on `main`.
The corresponding GitHub CLI commands are

```bash
gh workflow run ci-core.yml --ref main
gh workflow run ci-python.yml --ref main
```

## Coverage limits

Core CI configures `ATLAS_INTERACTIVE=OFF`. To check session commands or mesh
rendering, use the [Interactive suites](../contributing/testing.md#suites-and-coverage).
Docker CUDA jobs cover image construction, Python imports, host-side API calls,
and native linkage. Exercising a CUDA simulation requires a GPU, and checking
a window requires a display.

## Publication jobs

| Workflow | Result |
|---|---|
| [Publish Python](../../.github/workflows/publish-python.yml) | Builds a source distribution and TBB manylinux wheels. A manual dispatch from `main` with `publish` enabled uploads them to PyPI. |
| [Publish Docker](../../.github/workflows/publish-docker.yml) | Builds and checks TBB and CUDA runtime images for Ubuntu 22.04 and 24.04. A publication run pushes them to GHCR. |
| [Release](../../.github/workflows/release.yml) | Runs both validation workflows on the selected `main` commit, creates the version commit and tag, and runs the publishers against that commit. Both must finish before it creates the GitHub Release. |

Manual publication defaults to a dry run. See the [release guide](releases.md)
for version requirements, workflow permissions, and publication recovery.

---

[← Docker images](docker.md) · [Contents](../README.md) · [Releases and publication →](releases.md)
