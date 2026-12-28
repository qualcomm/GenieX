# Contributing to geniex

Thanks for your interest in contributing! Whether you're fixing a typo, adding a backend, or landing a new feature, this guide takes you from `git clone` to a merged PR. The same rules apply to external and internal contributors — this is the single source of truth.

The commit and PR rules are **SemVer-driven**: they must encode enough information for [`/release`](.claude/skills/release/SKILL.md) (and future automation) to derive the next version tag. The full tag procedure lives in [notes/release.md](notes/release.md).

## Getting started

Prerequisites:

- **[Bazelisk](https://github.com/bazelbuild/bazelisk)** — builds the Go CLI and fetches all CLI-side dependencies. The Bazel version is pinned in [.bazelversion](.bazelversion). Install: `winget install --id Bazel.Bazelisk` (Windows) or `bazelisk` from your package manager (Linux).
- **CMake** — builds the SDK bridge and native plugins via presets in [sdk/CMakePresets.json](sdk/CMakePresets.json).
- **Docker** — the Linux and Android SDK builds run inside prebuilt toolchain images (`qualcomm/geniex-toolchain-linux`, `qualcomm/geniex-toolchain-android`). A full Windows Snapdragon build additionally needs the Hexagon SDK, OpenCL SDK, and Windows Driver Kit.

Clone with submodules — the SDK vendors `third-party/llama.cpp`, `third-party/whisper.cpp` and `third-party/geniex-qairt`:

```bash
git clone --recursive https://github.com/qualcomm/GenieX.git
```

> [!IMPORTANT]
> **Build the SDK before the CLI.** In the default local-SDK mode the CLI links against `sdk/pkg-geniex/`, which must already exist. Full per-platform build commands (Windows ARM64, Linux, Android) live in [notes/build.md](notes/build.md); Python bindings in [bindings/python/README.md](bindings/python/README.md).

## Running tests

- **Go / CLI** — run via coverage rather than plain `test` (every package ships a placeholder test to stay in the coverage denominator):

  ```bash
  bazelisk coverage //... --combined_report=lcov
  ```

  Rendering the HTML report: [notes/build.md § Test coverage](notes/build.md#test-coverage).

- **SDK / plugins (Python)** — end-to-end pytest suite driven through the public binding. Model-free checks run anywhere; model and device cells need Snapdragon hardware (see [tests/README.md](tests/README.md)):

  ```bash
  pytest tests -m api                                  # model-free, runs anywhere
  pytest tests -m "api or (llama_cpp and device_cpu)"  # adds llama_cpp CPU cells
  GENIEX_DEVICE_TEST=1 pytest tests                    # full matrix, Snapdragon only
  ```

GitHub runners cover the API and llama_cpp CPU cells (windows-arm64). On real QDC hardware, PRs run a windows + android smoke tier via [pr-check.yml](.github/workflows/pr-check.yml); the full matrix (adds linux and the `nightly` models) runs nightly and on rc / stable tags via [test.yml](.github/workflows/test.yml).

## Project structure

| Directory        | Contents                                                                       |
|------------------|--------------------------------------------------------------------------------|
| [sdk/](sdk/)     | Native C-ABI core (`include/geniex.h`), backend plugins (`llama_cpp`, `qairt`), Rust model-manager, benchmark. |
| [cli/](cli/)     | Go CLI (`cmd/`, `internal/`, `server/`, `release/`), built with Bazel.         |
| [bindings/](bindings/) | Language bindings: `android/`, `go/`, `python/`, `python-llama-cpp/`, `python-qairt/`. |
| [docs/](docs/)   | Documentation site (Mintlify).                                                 |
| [examples/](examples/) | Sample usage (`python/`, `sdk/`). The Android demo app lives in [qualcomm/ai-hub-apps](https://github.com/qualcomm/ai-hub-apps). |
| [tests/](tests/) | SDK/plugin pytest suite + Go CLI black-box tests + QDC device harness.          |
| [scripts/](scripts/)   | Bazel helper rules.                                                      |
| [third-party/](third-party/) | Vendored `llama.cpp`, `whisper.cpp` and `geniex-qairt` submodules. |
| [notes/](notes/) | Developer playbooks (build, run, release, bench, AI).                           |

## Making a change

### Branches

Format: `<type>/<short-topic>`. Base branch is `main`.

| Type      | Use for                                    | Example                     |
|-----------|--------------------------------------------|-----------------------------|
| `feat`    | New feature work.                          | `feat/ccache-sdk-build`     |
| `fix`     | Non-urgent bug fix targeting main.         | `fix/windows-dll-directory` |
| `hotfix`  | Urgent fix for a shipped release.          | `hotfix/signing-regression` |
| `chore`   | Tooling, deps, infra.                      | `chore/claude-framework`    |
| `docs`    | Documentation only.                        | `docs/release-procedure`    |
| `ci`      | CI config only.                            | `ci/add-windows-runner`     |
| `release` | Long-lived release-prep branches (rare).   | `release/0.5`               |

Personal dev branches like `<name>/dev/<topic>` are allowed for shared WIP. Tag policy (which channels may be cut from which branches) lives in [notes/release.md](notes/release.md).

### Commits — Conventional Commits

```
<type>(<scope>)[!]: <subject>

<body>            # optional; only when the "why" is non-obvious
<footer>          # optional; BREAKING CHANGE, issue refs, Signed-off-by
```

Every commit MUST use one of these types. `/release` uses them as the first hint for the SemVer bump (it still reads the diff).

| Type       | Meaning                                      | Bump               |
|------------|----------------------------------------------|--------------------|
| `feat`     | New user-visible feature.                    | MINOR              |
| `fix`      | Bug fix.                                     | PATCH              |
| `perf`     | Performance improvement, no behavior change. | PATCH              |
| `refactor` | Internal restructure, no behavior change.    | PATCH              |
| `docs`     | Documentation only.                          | PATCH              |
| `chore`    | Build, deps, tooling, misc.                  | PATCH              |
| `test`     | Test-only change.                            | PATCH              |
| `ci`       | CI config only.                              | PATCH              |
| `revert`   | Revert a prior commit.                       | no bump by default |

- **Scope** — one per commit, naming the area touched: `cli`, `sdk`, `python`, `android`, `go`, `bindings`, `server`, `build`, `release`, `ci`, `dx`, `docs`. Use `bindings` only when a change spans more than one language binding at once; a single-language change uses `go` / `python` / `android`. Introduce a new scope in the same PR that introduces the area.
- **Subject** — imperative mood (`add`, not `added`), ≤ 72 characters, no trailing period, describes *what* not *why*. Banned subjects (reviewers reject them — they make version derivation impossible): `update code`, `fix bug`, `misc`, `wip`, `tmp`, empty, placeholder, non-ASCII.
- **Body** — omit by default; add only when the "why" is non-obvious. Don't restate the diff. No co-authors, no emojis.
- **Breaking changes** — mark with `!` after the type/scope (`feat(cli)!: rename --model flag`) or a `BREAKING CHANGE:` footer. **Pre-1.0 rule:** the leading `X` in `vX.Y.Z` stays `0` until the first stable public release, so breaking changes bump **MINOR**, not MAJOR, while `X = 0`.

If local history is messy before opening a PR, tidy it with `git rebase -i` (keep `-s` on every rewritten commit).

### Sign your commits (DCO)

This project uses the [Developer Certificate of Origin](https://developercertificate.org/). Every commit must carry a `Signed-off-by` line — add it with `-s`:

```bash
git commit -s -m "fix(sdk): guard null plugin handle"
```

The DCO check in CI rejects PRs whose commits are not signed off.

Keep each change focused — split independent changes into separate PRs.

## Code style & linting

Run the same checks CI runs before you commit. The authoritative list is [.github/workflows/_lint.yml](.github/workflows/_lint.yml); as of today:

| Language | Scope                                              | Command                                          |
|----------|----------------------------------------------------|--------------------------------------------------|
| C/C++    | touched files, excluding `third-party/`, `sdk/build/`, `sdk/include/external/`, `sdk/plugins/qnn/libs/` | `clang-format-18 -i <file>` |
| Python   | `bindings/python/**/*.py`, `tests/**/*.py`         | `ruff check --fix <file> && ruff format <file>` (ruff 0.6.9) |
| Go       | `cli/`                                             | `go mod tidy` (commit the `go.mod`/`go.sum` diff) |
| Rust     | `sdk/model-manager/`                               | `cargo fmt --manifest-path sdk/model-manager/Cargo.toml --all` |

When CI adds a check, this section needs no edit — the workflow is the source of truth.

### Changing public SDK headers

Public headers live under [sdk/include/](sdk/include/). Changing them requires updating every binding's FFI surface **in the same PR** — otherwise the binding crashes at load or first call.

| Binding        | FFI surface                                                                                                                    |
|----------------|-------------------------------------------------------------------------------------------------------------------------------|
| Python ctypes  | [bindings/python/geniex/_ffi/_api.py](bindings/python/geniex/_ffi/_api.py), [_types.py](bindings/python/geniex/_ffi/_types.py) |
| Go cgo         | [bindings/go/](bindings/go/)                                                                                                   |
| Android JNI    | [bindings/android/app/src/main/cpp/](bindings/android/app/src/main/cpp/)                                                       |

### Logging

Library code MUST route log output through the existing channels — no raw `std::cerr`, `printf`, Go `log`/`fmt.Println`, Python `print`, or direct `android.util.Log`.

| Area             | Use                                                          |
|------------------|--------------------------------------------------------------|
| SDK C/C++        | `GENIEX_LOG_TRACE/DEBUG/INFO/WARN/ERROR` macros              |
| Go (CLI+binding) | `log/slog`                                                   |
| Python           | `logging.getLogger("geniex")` (or a child logger)            |
| Android / JNI    | `android.util.Log` in Kotlin; JNI forwards through `geniex_set_log` |

The user-facing control is `GENIEX_LOG` (`trace`/`debug`/`info`/`warn`/`error`/`none`), read by each binding's logger.

## Opening a PR

- **Base**: `main`.
- **Title**: MUST follow the Conventional Commits format above — reviewers and agents reject titles that don't.
- **Body**: `## Summary` (one bullet per change) and a `## Test plan` with only the checks CI doesn't show. Add `Closes #<issue>` when the issue is in this repo.
- **Checks**: draft PRs run lint only; marking ready runs the full graph in [pr-check.yml](.github/workflows/pr-check.yml) (SDK build, CLI / Python / Android / Docker builds, unit tests, QDC smoke tier). [qcom-preflight-checks.yml](.github/workflows/qcom-preflight-checks.yml) adds Semgrep, copyright/license, commit-email, and dependency review; the DCO app checks sign-offs. Resolve anything they flag before merge.
- **Reviewers**: request review from [CODEOWNERS](CODEOWNERS).

## Reporting issues

Open an issue at [github.com/qualcomm/GenieX/issues](https://github.com/qualcomm/GenieX/issues). A good bug report includes a minimal repro, your environment (OS, device, backend, model), and relevant logs (`GENIEX_LOG=debug`). Feature requests are welcome as issues too — describe the use case, not just the implementation.

For **security vulnerabilities**, do **not** open a public issue — follow [SECURITY.md](SECURITY.md).

## Community & Code of Conduct

Participation is governed by our [Code of Conduct](CODE-OF-CONDUCT.md). Be respectful and constructive.

## Releases

See [notes/release.md](notes/release.md). The [`/release`](.claude/skills/release/SKILL.md) skill applies its decision procedure and guardrails.
