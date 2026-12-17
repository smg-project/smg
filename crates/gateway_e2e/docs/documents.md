# Policy documents and routing flags

`gateway-e2e documents` checks policy files, controller refusals, and the
policies that routing flags produce. Refusal and print-only cases need no
worker or traffic. Printed flag cases may also declare `decisions` to verify
that `smg` makes the same placement decisions from the flags and from the
printed spec. Run this command separately from `gateway-e2e run`, which runs
the behaviour cells. The `gateway-cells` CI job runs both against the binaries
it builds, and a failed case fails it.

From the repository root on Unix, build the binaries and run all cases
or name the ones to run.

```sh
cargo build -p smg -p mock-worker -p gateway-e2e --bin smg --bin mock-worker --bin gateway-e2e
cargo build -p smg-grand-central --features controller,discovery --bin smg-grand-central
bin="${CARGO_TARGET_DIR:-target}/debug"
"$bin/gateway-e2e" documents
"$bin/gateway-e2e" documents --jobs 2 syntax/unknown-key flags/resident-tokens
```

The two named cases should end with `2 cells: 2 passed, 0 failed`.
The harness looks for `smg`, `smg-grand-central` and `mock-worker` beside
itself, and resolves the controller or mock worker only when a selected case
needs it. Use `--gateway-bin`, `--controller-bin` or `--mock-worker-bin` to
check other builds. `--jobs` limits how many cases run at once. It defaults to
half the available cores, rounded down and limited to 1–8.
Each refusal or print command has 30 seconds to exit. Under `decisions`, each
worker or gateway start has 30 seconds to become ready and each request has
15 seconds.

`cargo test -p gateway-e2e --lib documents::tests` always reads every case.
It also tests the runner with short shell programs. A wrong status, an
accepted controller spec, and a phrase on the wrong stream must each fail.
The next case must still run.

Build `smg`, `smg-grand-central` and `mock-worker` in the same profile first
to exercise the real-binary tests. One runs every case and keeps the run
directory on failure. Another verifies that every controller refusal passes
`smg --check-policy-spec` and fails fast when `smg-grand-central` accepts a
valid spec. A third checks five refusals twice, failing when the last required
phrase is replaced with the case name. A fourth verifies that real flag-versus-
spec decision divergence fails and writes `decisions.json`.

## Add a case

Create `documents/<group>/<case>/` under the crate. Its name on the command
line is `<group>/<case>`. Put `case.yaml` and the file it names in that
directory. Use a plain file name. Each file may be at most 128 KiB.
The harness reads every case before running the selection. Repeating a
name runs that case once. An unknown name stops the run before it starts.

### Refused

Give the smallest document that breaks one rule. For example,
[`syntax/unknown-key`](../documents/syntax/unknown-key/case.yaml) names a
[`spec.yaml`](../documents/syntax/unknown-key/spec.yaml) that spells
`filter` as `filters`.

```yaml
kind: refused
command: smg --check-policy-spec
spec: spec.yaml
exit: 1
contains:
  - "profiles.main.filters"
  - "unknown field `filters`"
```

Three commands are supported for `kind: refused`:

- `smg --check-policy-spec`: takes `spec`. Copies the input byte for byte and
  runs `smg --check-policy-spec --grand-central on --policy-spec FILE`. Checks
  `contains` against stderr.
- `smg-grand-central --spec-file`: takes `spec`. First checks that
  `smg --check-policy-spec` exits 0 so the refusal stays controller-only, then
  runs `smg-grand-central` on ephemeral loopback ports (`127.0.0.1:0`) with
  `--spec-file FILE`, no workers and no traffic. Fails immediately if the
  controller logs that it applied the spec (including if it exits after
  applying). Checks `contains` against stdout, where controller startup logs
  write.
- `smg --print-policy-spec`: takes `flags` (one or more arguments) instead of
  `spec`. Runs `smg --print-policy-spec` and checks `contains` against stderr.

For file-based refusals, files with a `json` extension in any letter case
become `input.json`. All others become `input.yaml` (so malformed YAML can
live in `spec.txt` without tripping repository YAML linters). The command runs
in the case's output directory. This keeps both the case name and the original
filename out of parse errors, where they could satisfy a required phrase.

The exit status must equal `exit`, a nonzero number from 1 to 255.
List at least one nonblank string in `contains`. Every string must occur
literally in the checked stream, with the same case, in any order. Include the
field path and the reason so an unrelated refusal fails the case.

Warnings alone leave the exit status at zero. For example, putting a
`pd-pair` binding after an unconditional `single` binding can give a warning.
[`bindings/pair-behind-single`](../documents/bindings/pair-behind-single/spec.yaml)
matches every prompt size with `min: 0`. The gateway refuses the second
binding because a request field would choose between two plans.

Queues are listed inline. [`queues/no-lower-queue`](../documents/queues/no-lower-queue/spec.yaml)
asks one queue to preempt work when no lower queue allows it.

A rate limit may set both request and token amounts.
[`rates/duplicate-amount`](../documents/rates/duplicate-amount/spec.json)
writes the same key twice. Keep both copies in the file so the gateway's
reader sees the duplicate.

### Printed

Give each argument its own entry in `flags`. Quote numbers and other
values that YAML might read as a different type. For example,
[`flags/resident-tokens`](../documents/flags/resident-tokens/case.yaml)
checks that a load metric sets the token cost of a request.

```yaml
kind: printed
flags: [--policy, power_of_two, --power-of-two-load-metric, "resident_tokens:256"]
expected: spec.yaml
```

Write the complete expected policy in [`spec.yaml`](../documents/flags/resident-tokens/spec.yaml).
The harness passes the arguments directly to `smg --print-policy-spec`.
It parses stdout and the expected file as YAML. Mapping order, comments
and spacing may differ. Sequence order and scalar types matter.

The gateway can print a complete document and still exit with an error.
After a successful print and comparison, the harness passes the original
stdout to the policy check without the routing flags. Both commands must exit 0.

A printed case may also declare `decisions` with `workers` (each with a plain
`name` and optional stated `load`) and `requests` (each with optional `count`,
per-request `loads`, `headers`, `prompt`, expected `status`, expected `worker`,
and expected `error_code`). The harness starts mock workers, posts any stated
loads, and runs the same requests through `smg launch --grand-central on <flags>`
and through `smg launch --grand-central on --policy-spec printed.yaml`. Every
request must produce the exact same status, routed worker, and error code on
both gateways. Both gateways run on one runtime thread
(`--runtime-worker-threads 1`), so Grand Central holds each stated load before
the next request. A case with stated loads whose `flags` set
`--runtime-worker-threads` to any other value is refused.

## Read the results

The result lines and exit codes follow `gateway-e2e run`. Each case gets an
`ok` or `FAIL` line. The summary counts cases as cells. Exit 0 means all
passed, 1 means a case failed, and 2 means the run could not start, for
example because a name was unknown.

A passing run removes its private temporary directory. A failed run prints
its location. `--out DIR` names the run directory instead. The run keeps it,
and it must be new or empty.

Look under `<group>/<case>/` for `input.yaml` or `input.json`
on a file refusal, or for `printed.yaml` and `print.stderr` on a print.
Each gateway file check writes `check.stdout` and `check.stderr`. A controller
refusal also writes `controller.stdout` and `controller.stderr`. A refused
print writes `print.stdout` and `print.stderr` instead, and no input file.
If the YAML values differ, the harness also saves the parsed expectation as
`expected.yaml` beside `printed.yaml`.
When `decisions` runs, worker and gateway logs live in `worker-<name>.log`,
`flags.log` and `spec.log`; a decision mismatch saves `decisions.json`.
