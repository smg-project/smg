# Contributing to SMG

Thank you for your interest in contributing to Shepherd Model Gateway. This
document is the front door. The detailed guides live in the
[smg-docs](https://github.com/smg-project/smg-docs) repository under
[`src/lib/content/contributing/`](https://github.com/smg-project/smg-docs/tree/main/src/lib/content/contributing).

- **Code of Conduct**: [`CODE_OF_CONDUCT.md`](./CODE_OF_CONDUCT.md) — applies to
  every interaction in this repo and in community spaces.
- **Governance**: For how the project is governed — roles, decision making, and how maintainers are added — see [GOVERNANCE.md](GOVERNANCE.md).
- **How to contribute code**: [Contributing guide](https://github.com/smg-project/smg-docs/blob/main/src/lib/content/contributing/index.md)
- **Development environment**: [Development setup](https://github.com/smg-project/smg-docs/blob/main/src/lib/content/contributing/development.md)
- **Code style**: [Code style](https://github.com/smg-project/smg-docs/blob/main/src/lib/content/contributing/code-style.md)
- **Review guidelines**: [`REVIEW.md`](./REVIEW.md)
- **PR template**: [`.github/PULL_REQUEST_TEMPLATE.md`](./.github/PULL_REQUEST_TEMPLATE.md)

---

## Quick start

```bash
# 1. Fork on GitHub, then clone your fork
git clone git@github.com:<your-user>/smg.git
cd smg

# 2. Install toolchain
rustup toolchain install nightly
rustup component add rustfmt --toolchain nightly
rustup component add clippy rustfmt

# 3. Install the pre-commit, commit-msg and pre-push hooks (rustfmt, clippy, DCO, no-AI-attribution, branch naming)
pip install pre-commit
pre-commit install

# 4. Create a branch (lowercase <type>/<desc> or <username>/<desc>; the rule is scripts/branch-name-check.sh)
git checkout -b feat/my-change

# 5. Build and test
cargo build
cargo test
```

Full setup details are in the [development setup guide](https://github.com/smg-project/smg-docs/blob/main/src/lib/content/contributing/development.md).

---

## The pre-PR gate

Every PR must pass these five checks **locally** before requesting review:

| # | Command | Expectation |
|---|---------|-------------|
| 1 | `cargo +nightly fmt --all` | No output (silent success) |
| 2 | `cargo clippy --all-targets --all-features -- -D warnings` | Zero warnings, zero errors |
| 3 | `cargo test` | `test result: ok` with 0 failures |
| 4 | `make python-dev` *(if `config/types.rs`, `protocols/`, or `bindings/` changed)* | Successful compilation |
| 5 | Commit format | Conventional commit, DCO sign-off present, no AI attribution |

"Probably passes" is not passing. Paste the output or re-run.

Check 2's `--all-features` enables the `opencv-video` feature, which links
system OpenCV. Install it once with `bash scripts/install_opencv.sh`, or lint
without the feature using `cargo clippy --workspace --all-targets -- -D warnings`.

---

## Commits

We use [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<scope>): <short summary>

<optional body explaining why>

Signed-off-by: Your Name <your.email@example.com>
```

- **Types**: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `chore`, `ci`
- **Scope**: the crate or subsystem (`mesh`, `grpc_client`, `worker`, `protocols`, …)
- **One logical change per commit.** Prefer many small commits to one mega-commit.
- **Every commit must be DCO-signed.** Use `git commit -s`. The
  [DCO](https://developercertificate.org/) certifies that you wrote the code or
  have the right to submit it.
- **No AI attribution.** `Co-Authored-By: Claude` / `noreply@anthropic.com` and
  similar are rejected by the `no-ai-co-author` pre-commit hook.

---

## Words for disaggregated serving

The gateway's prefill-decode code uses one word per thing, so a reader never has to guess which of three meanings is meant:

- the two halves of one disaggregated dispatch are its **sides** (the prefill side, the decode side; `PdSide`, `PrefillBound`, `DecodeBound`);
- a worker's prefill-decode function is its **role** (`WorkerRole::{Single, Prefill, Decode}`), and the set of workers of one role is a **pool**;
- a single worker, a stream or a call is called what it is (`worker`, `UpstreamStream`).

"Leg" is not used for any of these: it meant all three at once, and it does not come back in code, comments, test names or log lines. Metric names and labels keep their published spelling.

## Where a module's tests live

A package that holds a `tests/unit` folder keeps no unit test under `src`, as `crates/grand_central` does. A module's tests live in `tests/unit/<the source file's path under src, without .rs>/tests.rs`, or in `tests/mod.rs` there with one file per topic. For a `mod.rs` or a `lib.rs`, that path is the folder's: the tests of `src/plugins/wit/mod.rs` live in `tests/unit/plugins/wit/tests.rs`. The source file keeps three lines that name that file: `#[cfg(test)]`, `#[path = "..."]` with the path from the source file's own folder, and `mod tests;`. The pre-commit hook `unit-test-layout` (`scripts/check_unit_test_layout.py`) checks this rule.

A package in mid-move says so by a file `tests/unit/MOVING.md`. In such a package a unit test that has not moved yet may still stand under `src`, and a test that has moved follows the rule above. The last change of the move deletes the file: once nothing under `src` waits to move, the hook reports the file itself as a fault.

In a package without that folder, unit tests sit in `#[cfg(test)] mod tests` at the bottom of the file they test. When they outgrow the file, the whole module moves out of line under one name: `x.rs` declares `#[cfg(test)] mod tests;` once, and the tests live in `x/tests.rs`. Past about 1,500 lines, and once the tests fall into named topics, `x/tests.rs` becomes a directory: `x/tests/mod.rs` declares one file per topic (`x/tests/eof.rs`, `x/tests/usage.rs`; the directory already says they are tests, so the files carry no `_tests` suffix; a topic keeps a distinct name when the bare word would shadow a crate or a sibling module, so the Symphony cases are `symphony_chat.rs`, not `symphony.rs`), and the recorded fixtures the tests read sit in `x/tests/fixtures/`. A directory `x/` whose only child is production code is a submodule tree with one leaf: fold the leaf back into `x.rs`, or give the tree the children its name promises. A move is `git mv` plus the `mod` and `use` lines, never a test body change, so the diff reads as renames and the test list before and after is the same.

## Pull requests

- **Fill in the [PR template](./.github/PULL_REQUEST_TEMPLATE.md)** — especially
  the `Test Plan` section. "Ran `cargo test`" is not a test plan; name the
  scenarios the reviewer can reproduce.
- **Keep PRs small.** Aim for ≤400 lines changed. Above that, split or coordinate
  with reviewers in advance.
- **One concern per PR.** Refactor *or* feature — not both.
- **Link the issue.** `Closes #1234` or `Refs: #1234`.
- **Respond to review comments with a commit SHA and a one-line reason.**
  Example: `Fixed in abc1234 — capped total_chunks at 1024 before allocation`.
  Silence or "Fixed!" makes reviewers re-hunt your work.

---

## Using code agents (Claude Code, Cursor, Copilot, etc.)

Agents are welcome and useful. Three ground rules:

1. **You own the PR, not the agent.** Read every line before opening.
2. **Show the gate output.** The agent must paste real `cargo fmt` / `clippy` /
   `test` output, not "I have run the tests."
3. **No AI attribution in commits, PR bodies, or review replies.** The hook
   will reject it; so will the reviewer.

---

## Reviewing

- Use the severity markers from [`REVIEW.md`](./REVIEW.md): 🔴 Important, 🟡 Nit,
  🟣 Pre-existing.
- Cite `file:line` in every substantive comment.
- Run `/smg:review-pr` to map changed files to subsystem checklists before you
  start.
- Approve small clean PRs fast; the faster turnaround, the fewer giant PRs
  reviewers face later.

---

## Running CI on your own runners

Every self-hosted `runs-on` label in `.github/workflows/` reads from a repository
variable with the upstream label as its fallback, e.g.

```yaml
runs-on: ${{ vars.SMG_RUNNER_CPU || 'k8s-runner-cpu' }}
```

Upstream sets none of these variables, so CI keeps using the labels above with no
change. A fork that runs CI on its own runners only has to set the variables it
needs (**Settings → Secrets and variables → Actions → Variables**) — no workflow
edits, so upstream syncs stay conflict-free.

| Variable | Upstream fallback | Used for |
| --- | --- | --- |
| `SMG_RUNNER_CPU` | `k8s-runner-cpu` | lint, build, unit tests, summaries |
| `SMG_RUNNER_DOCKER` | `cpu-e5` | docker / engine image build and push |
| `SMG_RUNNER_GPU` | `k8s-runner-gpu` | GPU jobs with no fixed GPU count |
| `SMG_RUNNER_GPU_1` | `1-gpu-h100` | 1-GPU e2e jobs |
| `SMG_RUNNER_AMD_GPU_1` | `1-gpu-mi300x` | AMD row of the 1-GPU chat e2e job (off unless `SMG_RUN_AMD_LEGS` is `true`) |
| `SMG_RUNNER_GPU_2` | `2-gpu-h100` | 2-GPU e2e jobs |
| `SMG_RUNNER_GPU_4` | `4-gpu-h100` | 4-GPU e2e and benchmark jobs |
| `SMG_RUNNER_AMD_GPU_4` | `4-gpu-mi300x` | AMD benchmarks, started by hand alone (require `SMG_RUN_AMD_LEGS=true`) |
| `SMG_RUNNER_AMD_GPU_8` | `8-gpu-mi300x` | AMD BFCL and nightly PD runner; automatic AMD selection requires `SMG_RUN_AMD_LEGS=true` |
| `SMG_RUN_AMD_BFCL` | `false` | Required for every AMD BFCL selection, including explicit dispatch; keep off until shared-host admission and owned teardown are qualified |
| `SMG_RUN_AMD_PR_BENCHMARK` | `false` | Advisory AMD performance measurements of `PR Test (SMG)`; also requires `SMG_RUN_AMD_LEGS=true` and a manual run that asks for the [model benchmarks](#benchmark-workflows). Keep off until the native environment, performance budget and shared-host admission are qualified |

GitHub-hosted labels (`ubuntu-latest`, `macos-latest`) are left as-is — every
fork already has those.

### Container-mode GPU runners

The GPU jobs declare their container image through a variable:

```yaml
container: ${{ vars.SMG_CI_GPU_CONTAINER_IMAGE }}
```

Unset, the expression is the empty string and the job runs directly on the runner
— what upstream does today. Forks whose GPU runners are container-only (an
Actions Runner Controller scale set with `containerMode: kubernetes` refuses jobs
without a `container:`) set it to a CUDA-capable image and the same jobs run
unchanged.

Only the GPU jobs carry it: they are the ones that need a CUDA toolchain, and
keeping the seam narrow keeps the blast radius small. It can be extended to the
CPU jobs if someone needs it.

**What the image has to provide.** When the variable is set, the GPU job's steps
run *inside* the image, so it is not enough for it to be CUDA-capable:

| requirement | needed by |
| --- | --- |
| `bash`, `pip`, `pytest` | all four GPU jobs |
| `python3` | `go-bindings-benchmark` |
| a usable `docker` client with daemon access | `benchmarks`, `go-bindings-benchmark` |
| CUDA runtime matching the engine under test | all four |

A slim CUDA base image will fail during setup rather than at test time. Pin the
image **by digest** (`repo/image@sha256:...`) rather than by tag: the value is
read at job start, so a mutable tag silently changes the CI environment with no
workflow change to review.

### Optional shared AMD functional runner

`SMG_AMD_SHARED_GPUS=true` routes only the AMD one-GPU chat row to
`SMG_RUNNER_AMD_SHARED_GPU_1` (fallback `1-gpu-mi300x-shared`). Existing AMD
enablement gates still apply. The flag defaults off; benchmarks, PD and NVIDIA
jobs retain their existing paths.

The reusable workflow's `gpu_lease` input is not tied to chat tests: any
compatible single-host AMD caller can supply `gpu_lease: true`, its existing
`gpu_tier`, `resources: '{"nodes":1,"gpus_per_node":1}'`, and the matching
pre-admitted runner label. `resources` describes the reservation; `gpu_tier`
remains the existing test/model selection input. The runner's lease size must
match `gpus_per_node`. Actions admission currently supports one host only;
`nodes: 2` is rejected before container creation. With `gpu_lease: false`,
resources are unused and existing runner behavior is unchanged. Test paths and
filters remain normal workflow inputs;
adding a caller requires no new admission implementation. The chat row is the
first opt-in consumer, not an allowlist in the lease mechanism.

Infra may deploy first with sharing disabled. SMG does not need to wait for the
Router workflow PR to merge; each consumer enables and rolls back independently
after its own qualification.

The existing mixed AMD runner uses an independent preclaim service: it takes
an exclusive host lease before its Listener starts, and the job-start hook verifies
that same lease. Preserve its registrations, labels, services and recovery logic.
Before enabling sharing, every exclusive admission path must reject retained
shared claims while holding the host lock. Deploy the infra-managed
[preclaim implementation](https://github.com/andyluo7/vllm-router-ci/pull/11)
and qualify its exact source before enabling sharing; merging this workflow
does not update the host service.
A workflow-step check is too late to protect admission because its container
already exists. Keep `SMG_AMD_SHARED_GPUS` off until that host-side work is qualified.

Enable only after deploying and qualifying shared admission from
[vllm-router-ci](https://github.com/andyluo7/vllm-router-ci). The dedicated runner
must acquire its GPU lease **before accepting the job**, then use the installed
Actions container hook to supply render devices, CPU/RAM limits and `/models`.
The reusable job supplies an image without legacy Docker options and checks the
lease marker and mounted render-device count without importing an engine. Do
not attach this label to a legacy runner
or allocate devices in a workflow step: the job container already exists then.

The shared container has private PID, IPC and network namespaces. Before enabling,
run concurrent jobs and cancel one to verify the other's resources are unaffected.
CPU workflow checks do not establish that live-runtime result. Roll back by
disabling the flag, then draining the dedicated shared runners. Retain host-side
claim guards until all shared claims have been resolved.

### Benchmark workflows

The `benchmark-*` workflows are gated so a fork does not silently burn its
runners on them:

```yaml
if: github.repository == 'smg-project/smg' || vars.SMG_RUN_BENCHMARKS == 'true'
```

They stay off in a fork until you set `SMG_RUN_BENCHMARKS` to `true`. Only
`benchmark-radix-tree` runs on the self-hosted CPU pool, so it also needs
`SMG_RUNNER_CPU`; the other four are on `ubuntu-latest` and need nothing else.

The model benchmarks never start by themselves: no push, pull request, label or
schedule runs them. In `PR Test (SMG)` (`.github/workflows/pr-test-rust.yml`)
the advisory `benchmarks` job and its AMD sibling `benchmarks-amd` run only in
a manual run of the workflow that sets its `benchmarks` input (the Actions tab,
or `gh workflow run pr-test-rust.yml --ref <branch> -f benchmarks=true`),
whatever the commit changed: a manual run takes neither the docs-only nor the
version-only shortcut. A manual run has a concurrency group of its own: no
push to the branch cancels it. `Nightly Benchmark (AMD)`
(`.github/workflows/nightly-benchmark-amd.yml`) has no schedule either: start
it from the Actions tab or with `gh workflow run nightly-benchmark-amd.yml`.

A pull request's bench binary is gated against the base's by `scripts/bench_gate.py`,
with the thresholds of `.github/bench-gates/*.toml`. A gated bench binary's sources, the
bench file and what it includes (the gate file's `sources`), stay byte-identical unless
the change is to what they measure: the bench profile links one codegen unit under thin
LTO, so a row linked into the binary changes the inlining of the code the other rows
time, and the gated rows move with the measured crate untouched. A new row goes to a
bench target of its own, with a gate file of its own when it is to be gated. The gate
builds the base's binary with the pull request's bench sources, so the rows compare the
measured code alone, and its report names the case where those sources do not build on
the base.

The `release-*`, `nightly-*` and `stale` workflows are deliberately **not**
opt-in — a fork should not publish artifacts or manage upstream's issues.

---

## Releases

A release is cut from `main` onto a `release/<x.y>` branch and moves there by pull requests
(cherry-picks from `main`, candidate and final bumps); `main` never pauses, and nothing is
published without a maintainer's dispatch. The steps, the `make release-*` targets and the
gate are in [`scripts/release/README.md`](./scripts/release/README.md).

---

## Reporting security issues

Please do **not** open a public issue for security vulnerabilities. Contact the
maintainers privately — see [`CODEOWNERS`](./.github/CODEOWNERS) for the current
maintainer list, or reach out in the `#security` channel of the
[Lightseek Slack](https://slack.lightseek.org).

---

## Getting help

- **Questions**: [GitHub Discussions](https://github.com/smg-project/smg/discussions)
- **Bugs**: [GitHub Issues](https://github.com/smg-project/smg/issues/new)
- **Chat**: [Slack](https://slack.lightseek.org) · [Discord](https://discord.gg/wkQ73CVTvR)

---

## License

By contributing to SMG, you agree that your contributions will be licensed under
the [Apache License 2.0](./LICENSE).
