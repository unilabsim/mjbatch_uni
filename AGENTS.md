# AGENTS.md

## Project notes

- Python package `src/mjbatch` backed by a C++ extension (`src/mjbatch/csrc`) built with
  `scikit-build-core` and nanobind against `mujoco-core`.
- Useful checks: `uv run pytest`, `uv run pyright`, and the non-mutating parts of `make check`
  (`ruff format --check`, `ruff check`).
- When changing MuJoCo version pins in `pyproject.toml`, also update the `auditwheel`/`delocate`
  library names there and run `bash typings/generate_mujoco_stubs.sh` (CI checks that stubs match).

## CI policy

- GitHub Actions (`.github/workflows/ci.yml`) runs PR/push `test` jobs on `ubuntu-latest` and
  `windows-latest` only. The `macos-15` test jobs were removed from GitHub-hosted CI because they were
  too slow.
- PyPI release jobs (`sdist`, `wheels`, `publish`) always stay on GitHub-hosted runners; never move
  release publishing to a local machine or to `m4`.
- macOS PR tests run natively (no Docker) on an Apple Silicon Mac mini reachable as SSH host `m4`,
  configured under `~/ws/ci`.

## Maintainer rule: verify on m4 before PRs

If the developer is a maintainer of this repository (`unilabsim/mjbatch_uni`), the equivalent macOS CI
MUST pass on `m4` for the exact commit before opening a PR or pushing updates to an existing PR branch.
Do not open or update a PR relying only on GitHub CI for macOS.

Treating the developer as a maintainer (any one is sufficient):
- `gh api repos/unilabsim/mjbatch_uni --jq '.permissions.maintain // .permissions.admin // .permissions.push'`
  returns `true`.
- The developer states that they are a maintainer of this repository.

Steps:
1. Commit locally. Push the commit to a ref on `origin` that `m4` can fetch without touching an open PR:
   - For a new PR, pushing the feature branch itself is fine (open the PR only after step 2 passes).
   - For a branch that already has an open PR, push to a temporary preflight branch first, e.g.
     `git push origin HEAD:refs/heads/preflight/<name>` (then delete it after updating the PR).
2. Run on m4 via SSH:

   ```bash
   ssh m4 "~/ws/ci/run_ci.sh <branch-or-ref>"
   ```

   `<branch-or-ref>` can be a branch name, `refs/pull/<N>/head`, or a commit SHA on GitHub (m4 fetches it
   into `~/ws/ci/mirror.git`). Set `PY_VERSIONS="3.13"` (env) to run a subset of Python versions.
3. Confirm the script exits 0 and prints `CI PASSED` with `sha=` equal to the local `git rev-parse HEAD`.
   Logs are written to `~/ws/ci/logs/<slug>.log` on `m4`. Record the m4 result (commit SHA, macOS arm64,
   Python versions) in the PR body or the final summary to the maintainer.
4. Push to the real PR branch (or run `gh pr create`) and clean up any temporary `preflight/*` branch.

If `m4` is unreachable or fails for infrastructure reasons, stop and tell the maintainer rather than
skipping the macOS run, unless the maintainer explicitly waives it for that PR.

### m4 server layout (`~/ws/ci`)

- Xcode Command Line Tools installed system-wide (`clang`/`clang++`, macOS SDK, `/usr/bin/git`), with
  `xcode-select` pointing at `/Library/Developer/CommandLineTools`.
- `bin/uv` and `tools/` (venv with `cmake`, `ninja`, `nodejs-wheel-binaries` from PyPI): user-local
  tools, no Homebrew, no Docker. `bin/node` symlinks `tools/`'s node binary so `uv run pyright` finds a
  global `node` without running `nodeenv` (nodejs.org is unreachable from `m4`). Python interpreters
  (`3.11`, `3.13`, `3.14t`) are installed under `~/.local/share/uv/python` and managed by `uv`; if
  downloading a new interpreter via `uv python install` stalls, place its extracted `python/` directory
  there manually.
- `m4` reaches GitHub fine (~600 KB/s), but its IPv4 route to PyPI's Fastly CDN stalls. `run_ci.sh` sets
  `UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple/` (override via env if needed) and
  `UV_PYTHON_PREFERENCE=only-managed`.
- `mirror.git`: bare mirror of `https://github.com/unilabsim/mjbatch_uni` (public, fetched over HTTPS).
- `runs/<slug>/`: per-ref git worktree (`.venv` and `build/` reused per ref); `logs/<slug>.log`: full log.
- `run_ci.sh`: fetches and resolves the ref to a commit SHA, checks it out, and for each Python in
  `PY_VERSIONS` (default `3.11 3.13 3.14t`) runs the same steps as GitHub's `test` job with `UV_PYTHON`
  pinned: `uv sync`, `ruff format --check src tests benchmarks examples`,
  `ruff check src tests benchmarks examples`, `pyright`, and `pytest`.
