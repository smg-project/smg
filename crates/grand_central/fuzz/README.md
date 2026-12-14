# Fuzzing Grand Central policy specs

Coverage-guided fuzz targets for Grand Central's policy spec, built with [cargo-fuzz](https://github.com/rust-fuzz/cargo-fuzz) on libFuzzer.
A target reads the fuzzer's input as YAML the way a host reads its spec file, and holds one contract on every input.
A document is refused with a non-empty message by the reader or by the validator, or it validates, builds an engine and makes one decision, without a panic.
The checks are in `src/lib.rs`, whose module doc states them.
An assertion the harness makes names its class after the word `breach`: `empty-reader-message` or `empty-validator-message`.
Any other panic is the reader's, the validator's or the engine's own.

Validation is over Grand Central's stock catalog.
That catalog refuses what only a host can state: a tenant, a held request, a named profile, an issued session id.
A gateway's own catalog takes those, so the checks behind them are out of this harness's reach.
The decision is shallow on purpose, as `src/decision.rs` states.
Its workers are idle, and its request states no tenant, header or session key, so a first binding whose matcher asks for more does not match it.

This directory is its own Cargo workspace.
It needs a nightly toolchain and is not a member of the repository's workspace, which stays on the pinned stable release.

## Targets

| target | input | what it reaches |
|---|---|---|
| `spec_bytes` | the raw bytes, read as YAML | the reader on any text, and whatever the bytes spell past it |
| `spec_shaped` | one of the bases with up to `MAX_EDITS` edits, chosen by the bytes | the validator and the engine, on documents that stay close to specs the crate holds |

## Running

```sh
rustup toolchain install nightly
cargo install cargo-fuzz --locked

cd crates/grand_central/fuzz
./run.sh                              # both targets, 10 minutes each, one at a time
./run.sh --minutes 30 --jobs 2 spec_shaped
```

The build also needs `protoc`: Grand Central's `in-process` feature builds the worker's messages with `prost-build`.

The script takes these options, and the targets to run after them:

```text
./run.sh [--minutes N] [--jobs J] [--sanitizer none|address] [--max-len BYTES] [--label NAME] [--summary-only] [target ...]
```

By default it runs every target for 10 minutes, one job at a time, with no sanitizer and inputs of at most 8192 bytes.
`--label` names a run, and is `run` by default.
`--summary-only` prints the table of a run already made.

`run.sh` builds the targets and seeds `corpus/spec_bytes/` from the spec fixtures, `../tests/specs/*.yaml`.
It seeds nothing for `spec_shaped`, whose empty input is already the first base unedited.
It then runs each target for the bounded time and prints a Markdown table, one row per target:

```text
| target | minutes | executions | exec/s | edges | corpus units | crashes | classes |
```

It exits 1 when any target has a crash, never ran, or ended with an error and no artifact.
It exits 2 for an unknown option or a number outside 1 to 999999.
Logs go to `logs/<label>/<target>.log` and crash inputs to `artifacts/<label>/<target>/`.
The growing corpus is under `corpus/<target>/`, shared by every label.
For each `spec_shaped` crash, `run.sh` also writes the document its bytes meant to `documents/<label>/spec_shaped/<artifact-name>.yaml`.
It writes one only for a crash of that run, and keeps a document already there, so a later run does not write one from other bases.
With `CARGO_TARGET_DIR` set, the instrumented build goes to `$CARGO_TARGET_DIR/grand-central-fuzz`.

One target by hand, with libFuzzer's own options after `--`:

```sh
cargo +nightly fuzz run --sanitizer none spec_bytes -- -max_total_time=600
```

The sanitizer is off by default, because the fuzz crate forbids `unsafe` code and Grand Central denies it.
`--sanitizer address` turns it on.
The nightly workflow `grand-central-fuzz.yml` runs both targets for ten minutes a night and on demand.
It uploads the artifacts, the logs and the documents.

## The input

`spec_bytes` reads its input as YAML, whatever the bytes are.

`spec_shaped` starts from a **base**: a spec the Grand Central crate already holds.
The bases are the documents of the `SOURCES` in `src/shaped.rs`.
Those are the `.yaml` files of `../tests/specs`, and every fenced `yaml` block that writes `profiles` in `../tests/corpus`, `../README.md`, `../REFERENCE.md` and `../docs/`.
The bytes pick one base and up to `MAX_EDITS` edits, which is 8.

An edit walks down the document as far as the bytes say.
There it sets a scalar, removes the node, or grafts or inserts what a base holds at the same **slot**.
A value's slots are its key and each of its parent's slots with `/*` appended, so every profile is in `profiles/*`.
A key is always one a base writes, so a field no base writes is out of this target's reach.
The same bytes give the same document, and empty bytes give the first base unedited.

So the bases depend on the crate's files.
A `yaml` block that writes `profiles`, added to or removed from the crate's README, REFERENCE or `docs/` pages, changes the bases.
A file added to `tests/specs` or `tests/corpus` changes them too.
Either change also changes what every stored `spec_shaped` corpus input and artifact means.

## When a target crashes

libFuzzer writes the input under `artifacts/<label>/<target>/crash-<hash>`, or `timeout-` or `oom-` in place of `crash-`.
The log holds the panic message, above libFuzzer's own report.
A breach of the harness's own starts with `breach <name>:`.

1. Reproduce: `cargo +nightly fuzz run --sanitizer none <target> artifacts/<label>/<target>/crash-<hash>`.
2. Minimize: `cargo +nightly fuzz tmin --sanitizer none <target> artifacts/<label>/<target>/crash-<hash>`.
3. Keep the YAML of a `spec_shaped` crash.
   Its artifact is bytes that mean a document only beside the bases of the commit that found them.
   `run.sh` wrote that document under `documents/<label>/spec_shaped/`.
   At that commit, `cargo +nightly fuzz fmt --sanitizer none spec_shaped <artifact>` prints it too.
   That YAML replays through `spec_bytes` at any later commit.
4. File it: an issue with the YAML document, the panic message and the commit.
   The fix adds the document as a test beside the code it fixes.

A crash that is no defect but a wrong check in the harness is fixed in `src/lib.rs`, with a unit test in `tests/unit/tests.rs`.
