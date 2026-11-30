# Releases and publication

A release starts on `main` and publishes one version to PyPI, GHCR, and GitHub.
The [Release workflow](../../.github/workflows/release.yml) checks the selected
commit before it changes the repository. Both publication jobs use the commit
identified by the new tag.

## Release version and metadata

Choose a new `X.Y.Z` greater than the current version. The selected commit
must be the latest on `main`, and the tag `vX.Y.Z` must be available. Before
dispatch, the following three fields must agree on the current version.

| File | Version field | Use |
|---|---|---|
| [CMakeLists.txt](../../CMakeLists.txt) | `project(... VERSION ...)` | Project version for ordinary CMake builds, including native-built bindings. |
| [pyproject.toml](../../pyproject.toml) | `[project].version` | Python package version. Wheel builds pass it to CMake as `SKBUILD_PROJECT_VERSION`. |
| [CITATION.cff](../../CITATION.cff) | `version` | Version cited for this release. |

## Run the release

1. Open **Actions → Release → Run workflow**, select `main`, and enter the new
   `X.Y.Z` version.
   The workflow checks the selected commit and version, then runs Core and
   Python CI against that commit.
2. After both checks pass, the workflow runs `python scripts/bump_version.py X.Y.Z`. It
   pushes the release commit and lightweight `vX.Y.Z` tag together. If `main`
   advances during the run, the atomic push fails. Repository rules must permit
   the Actions token to push the release commit.
3. The package and image jobs check out the new release commit. They build
   the distributions for PyPI and the images for GHCR.
4. Once both publications succeed, the workflow creates a GitHub Release
   with generated notes. Edit the notes on GitHub if needed. For the archive
   DOI, follow [Zenodo and citation](#zenodo-and-citation).

The [version script](../../scripts/bump_version.py) updates the three fields,
sets `date-released` in `CITATION.cff`, and clears the previous release's DOI.
It rejects a repeated version or ambiguous metadata. If writing or verifying
the update fails, it restores the original files. The workflow owns the commit,
tag, and push.

If publication fails after the atomic push, the release commit and tag remain
available. Use that commit to finish the failed publication and create the
GitHub Release once both publishers have succeeded.

## Python publication

[`publish-python.yml`](../../.github/workflows/publish-python.yml) first builds
and validates a source distribution. It then builds TBB manylinux x86_64 wheels
for the configured CPython versions with cibuildwheel, checks their metadata,
and uploads both artifact groups. Its manual `publish` input can publish them
to PyPI through trusted publishing when dispatched from `main`.

In PyPI, configure a Trusted Publisher for each entry-point workflow.

| Field | Manual publication | Release workflow |
|---|---|---|
| Repository owner | `Wontae-Lee` | `Wontae-Lee` |
| Repository | `atlas-engine-dev` | `atlas-engine-dev` |
| Workflow filename | `publish-python.yml` | `release.yml` |
| Environment | `pypi` | `pypi` |

PyPI [does not currently accept a reusable workflow as a Trusted
Publisher](https://docs.pypi.org/trusted-publishers/troubleshooting/#reusable-workflows-on-github).
The release therefore reuses the build jobs, downloads their artifacts within
the same workflow run, and performs the small upload job directly in
`release.yml` with `id-token: write`. Its reusable Python build call also grants
`id-token: write` because the called workflow defines a separate manual publish
job with that permission; GitHub validates the whole called workflow before
evaluating that job's condition.
CUDA wheels are not published by this workflow; local combined TBB/CUDA wheel
construction is documented in the [Python guide](../frontends/python.md).

For a dry run, open **Actions → Publish Python → Run workflow**, select a ref,
and leave **Publish the validated distributions to PyPI** disabled. Manual
publishing is accepted only from `main`; a full release runs through the
manually dispatched `release.yml` after its version check.

## Docker publication

The [Docker publication workflow](../../.github/workflows/publish-docker.yml)
builds the TBB and CUDA images for both Ubuntu 22.04 and 24.04. All four
combinations target `linux/amd64`.

Each image is loaded and checked before upload. The checks cover Python package
dependencies, installed engine and version, NumPy and math imports, native
executable linkage, and the maintained simulation example for TBB. CUDA images
are built and inspected without claiming a GPU runtime test.

The registry is `ghcr.io/wontae-lee/atlas-engine-dev`. Choose a tag by the
version or source identity you need.

| Tag pattern | Meaning |
|---|---|
| `<version>-<engine>-ubuntu<version>` | Versioned runtime image |
| `<engine>-ubuntu<version>` | Moving backend/Ubuntu alias |
| `<engine>-ubuntu<version>-sha-<commit>` | Source commit identity |
| `tbb`, `cuda` | Ubuntu 22.04 short alias |

The release workflow grants `packages: write` and publishes the already checked
images. Manual dry runs are available through **Actions → Publish Docker** with
its publish input disabled. GHCR package visibility and repository access remain
under the repository owner’s control.

Runtime commands and build arguments are documented in the
[Docker guide](docker.md).

## Zenodo and citation

The DOI badge uses the concept DOI, which represents all Atlas releases. A
release-specific DOI is issued only after Zenodo archives the GitHub Release.
The release workflow intentionally does not wait for that DOI or rewrite the
existing tag.

After Zenodo creates the archive, record the DOI in `CITATION.cff` on `main` as a
separate metadata change when appropriate. The next invocation of
`bump_version.py` removes that release-specific DOI while preparing the next
version. Keep the concept DOI in the README badge and the release-specific DOI
in `CITATION.cff`.

---

[← Continuous integration](ci.md) · [Contents](../README.md)
