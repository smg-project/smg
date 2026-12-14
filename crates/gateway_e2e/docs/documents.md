# Policy documents and routing flags

`gateway-e2e documents` checks policy files and the policies that routing
flags produce. Each case runs `smg` once or twice. It needs no worker,
listener, controller or traffic. Run this command separately from
`gateway-e2e run`, which runs the behaviour cells. The `gateway-cells` CI
job runs both against the `smg` it builds. A failed case or cell fails the
job on a pull request and produces a warning on other events.

From the repository root on Unix, build the two binaries and run all cases
or name the ones to run.

```sh
cargo build -p smg -p gateway-e2e --bin smg --bin gateway-e2e
bin="${CARGO_TARGET_DIR:-target}/debug"
"$bin/gateway-e2e" documents
"$bin/gateway-e2e" documents --jobs 2 syntax/unknown-key flags/resident-tokens
```

The two named cases should end with `2 cells: 2 passed, 0 failed`.
The harness looks for `smg` beside itself. Use `--gateway-bin PATH` to check
another build. `--jobs` limits how many cases run at once. It defaults to
half the available cores, rounded down and limited to 1–8.
Each command has 30 seconds to exit.

`cargo test -p gateway-e2e --lib documents::tests` always reads every case.
It also tests the runner with short shell programs. A wrong status and a
phrase written only to stdout must both fail. The next case must still run.

Build `smg` in the same profile first, then add `-- --include-ignored` to
exercise both tests that use the real gateway. One runs every case and
keeps the run directory if a case fails.
The other checks five refusals twice. Each must pass as written, then fail
when the test replaces the last required phrase with the case name.
The failure must identify that missing phrase.

After the document cases pass, the `gateway-cells` job runs these two tests
explicitly. A failure at this step fails the job on every event.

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

The only supported command is `smg --check-policy-spec`. The controller has
no standalone document check. Even `smg spec apply --dry-run` needs a running
controller. The harness copies the input byte for byte and runs
`smg --check-policy-spec --grand-central on --policy-spec FILE`.
Files with a `json` extension in any letter case become `input.json`.
All others become `input.yaml`. The command runs in the case's output
directory. This keeps both the case name and the original filename out
of parse errors, where they could satisfy a required phrase.

The exit status must equal `exit`, a nonzero number from 1 to 255.
List at least one nonblank string in `contains`. Every string must occur
literally in stderr, with the same case, in any order. Include the field
path and the reason so an unrelated refusal fails the case.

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

## Read the results

The result lines and exit codes follow `gateway-e2e run`. Each case gets an
`ok` or `FAIL` line. The summary counts cases as cells. Exit 0 means all
passed, 1 means a case failed, and 2 means the harness could not run the
checks, for example because a name was unknown or `smg` could not start.

A passing run removes its private temporary directory. A failed run prints
its location. `--out DIR` names the run directory instead. The run keeps it,
and it must be separate from the fixtures and either new or empty.

Look under `<group>/<case>/` for `input.yaml` or `input.json`
on a refusal, or for `printed.yaml` and `print.stderr` on a print.
Each check writes `check.stdout` and `check.stderr`.
If the YAML values differ, the harness also saves the parsed expectation as
`expected.yaml` beside `printed.yaml`.
