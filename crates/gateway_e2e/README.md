# gateway-e2e

End-to-end cells for the policy spec.

A cell starts the real gateway binary in front of mock workers, sends it scripted traffic, and holds every answer against what the cell expects.
A cell is data: no cell is code.
It is a folder holding `spec.yaml`, `cell.yaml`, and any replacement spec files its `spec` steps name:

| File | What it holds |
|---|---|
| `spec.yaml` | One small policy spec: the smallest that shows the case. |
| `cell.yaml` | The mock workers, the traffic script and the expected answers. |

The cells stand under [`cells/`](cells), grouped by the part of the spec they show.

The repository's `e2e_test/` suite is another thing: it checks the gateway's API answers against real engines.
These cells check what a policy spec makes the gateway do: which worker serves a request, what is refused, what waits.

## Run the cells

Build the four programs, then run every cell:

```sh
cargo build -p smg -p mock-worker -p gateway-e2e --bin smg --bin mock-worker --bin gateway-e2e
cargo build -p smg-grand-central --features controller,discovery --bin smg-grand-central
./target/debug/gateway-e2e run
```

```text
1 cell, 8 at once; the run folder: /tmp/gateway-e2e-1765252800-4242-512000000
ok   plans/single-least-load (1.3 s)
1 cell: 1 passed, 0 failed
```

`gateway-e2e` finds `smg`, `mock-worker` and `smg-grand-central` beside itself.
Name another binary with `--gateway-bin`, `--mock-worker-bin` or `--controller-bin`.
The controller is built on a line of its own: its features stay out of the gateway's build.
A run looks for the controller only when a cell it runs states `controller`.
A name with no folder is read in the folder the run starts in, and never on the search path.

| Command | What it does |
|---|---|
| `gateway-e2e run` | Runs every cell. |
| `gateway-e2e run plans/single-least-load` | Runs the cells named. |
| `gateway-e2e run --jobs 2 --out e2e-out` | Runs up to two cells at once, and keeps the run folder at `e2e-out`. |
| `gateway-e2e run --cells my-cells` | Runs the cells of another folder. The folder may be one cell itself. |
| `gateway-e2e list` | Lists the cells, each with what it shows. |
| `gateway-e2e mutants` | Runs each cell under each of its mutants and fails where a cell still passes ([`docs/mutants.md`](docs/mutants.md)). |
| `gateway-e2e coverage` | Counts the cells that use each path and choice of the policy spec ([`docs/coverage.md`](docs/coverage.md)). |

The exit code is 0 when every cell passed, 1 when a cell failed, 2 when the run could not be made or its report could not be written, 3 when bed cleanup failed after the run (including when a cell also failed), and 130 or 143 when stopped by SIGINT or SIGTERM.

Each cell gets a gateway and mock workers of its own, on free loopback ports.
No program takes a proxy from the environment, nor a setting by which a gateway asks its callers for a key or a token.
Those are the gateway's own key, the tenants' keys, the control plane's keys, and the issuer, audience and key set of its tokens.
A gateway that took one would shut its worker list to the harness.
The harness follows no redirect: a cell reads the answer of the program it asked.

The suite checks every selected cell before creating any cell's run folder or replacing files from an earlier run.
A cell's run folder holds each program's log, the spec the gateway ran, and `seen.json` with every answer, per-request receipt, and decision-origin trace the run read.
A run drains open requests and writes `seen.json` once its script ends, even when a script step fails.
A cell whose bed never came up leaves the spec's copy and the logs its programs had written.
A run writes over the files that an earlier run of the same cell left in the run folder, and removes nothing else there.
On SIGINT or SIGTERM, the harness ends every running program, waits for it to exit, keeps the run folder, and exits with a failure.
Each program's process id is written to `<name>.pid` in the cell's run folder as it starts and removed once the harness has reaped it.
If the harness is killed outright (for example with SIGKILL) or a program cannot be reaped, its `.pid` file remains so any surviving programs can be found and stopped.
A later run removes stale `.pid` files and refuses a cell's run folder while a `.pid` file there names a live process.
A pid can name another process once its program has ended, so check its command line (for example `ps -o args= -p <pid>`) before stopping it.

The harness runs on Unix only.
Every folder and file a run makes is open to its owner alone.
Without `--out`, the run makes a new run folder under the system's temporary folder, open to its owner alone, and removes it once every cell passed and every bed program was reaped with its `.pid` file removed.
Where a cell failed, a program could not be reaped or its `.pid` file removed, or a signal stopped the run, the run folder stays and the run's last line names it.
A run folder named with `--out` is never removed: name one to keep the logs of a passing run.
The first line names the run folder as the run writes to it, with every link on its path followed.
A link on that path that leads to nothing refuses the run: the folder such a path will name is not known yet.
The run folder stands apart from the cells folder: one that is the cells folder, lies inside it or holds it is refused.
A cell's run folder is the folder of its name in the run folder itself.
A run removes or writes files only in a cell's run folder that the harness owns: one it makes, one that stands empty, or one that holds the marker file `.gateway-e2e-run` of an earlier run.
Any other folder there is refused before a file in it is touched, whatever path leads to it: name an empty folder, or one an earlier run made.
No cell runs where a link stands on that path of a cell the run names: its files would land somewhere else.
That holds whether the link leads to a folder or to none yet.
Nor does a cell run where a cell's file, or a link on the way to it, stands in the run folder.
Such a way holds a link: on the cell's folder, on its cell file or any of its spec files, or on what one of them leads to.
A run removes its earlier files in the run folder, so it would remove that file, or that link.
Every cell of the cells folder is read for this before the first one runs, whichever cells the run names.
A folder is known there by what it is on the file system, not by the spelling of its path.
Each named cell's run folder is made before the first cell runs.
Two cells that have one folder there refuse the run: a file system that folds case holds two such names for one.
A path that these checks cannot read refuses the run as well: a read that fails is not taken for a pass.
A run that is refused so ends with exit code 2, and so does a run with a name that no cell carries.

## A failed cell

A cell that fails prints one line for each expectation that did not hold, and one for each finding of the rules every cell keeps ([`docs/invariants.md`](docs/invariants.md)).
This is a copy of the first cell that expects the wrong worker:

```text
FAIL plans/single-least-load (1.3 s)
     - `burst`: `busy` served 0 of the 20 answers, where the cell expects 20 (by worker: idle 20)
     - `busy` says it received 0 requests of the gateway, where the cell expects 20
     - `idle` says it received 20 requests of the gateway, where the cell expects 0
     its logs and what it saw: /tmp/gateway-e2e-1765252800-4242/plans/single-least-load
1 cell: 0 passed, 1 failed
```

## Write a cell

Make a folder under `cells/`, with a `spec.yaml` and a `cell.yaml`.
This is the cell `plans/single-least-load`, shortened:

```yaml
shows: Under a least-load profile the gateway sends each request to the worker that reports the shorter queue.

workers:
  - name: idle
  - name: busy
    args: [--engine, realistic, --timing, linear, --max-running, "1", --decode-base-ms, "10000"]

script:
  - send: { as: backlog, to: busy, count: 6, prompt_tokens: 16000, open: true }
  - until:
      report_read: { worker: busy, running: 1, waiting: 5 }
  - send: { as: burst, count: 20 }

expect:
  - answers:
      of: burst
      status: 200
      worker: { idle: 20 }
  - received: { idle: 20, busy: 0 }
  - metric:
      name: smg_worker_requests_total
      labels: { worker: "${idle}" }
      is: 20
```

A cell file that holds a word the format does not have, or a name that nothing defines, is refused before any program starts.
Every word of `cell.yaml` is in [`docs/format.md`](docs/format.md): the top of the file, the steps of `script`, the entries of `expect`, and counts and placeholders.
The format reference marks words the harness cannot run yet as "Not supported yet".
A cell that writes one is refused before any program starts, by the word's name.
One written as `null` is refused too.

Names in `answers.headers` ignore ASCII case. Names in `metric.labels` are case-sensitive.
A cell that repeats a name in either map is refused.
So is a cell file over 128 KiB; a spec over 128 KiB, the gateway's own bound, is refused before the copy in its run folder is replaced.

A cell whose admission has a load limit starts with one request, in a band that no count of the cell reads.
The engine enters a worker in a load limit's pool at a request's first ask, from the load report it has kept by then, which can be none (#11676).
The load report the gateway shows can reach the engine later, so a wait on `report_read` does not tell that the limit counts the worker.
After that request the cell waits for `smg_policy_admission_load_limit_workers` at 1, the workers the engine counts, and `smg_policy_admission_load_limit_use_ratio` at 0, its use.
Once #11676 is fixed, the cells drop that first request.
`admissions/queue-depth` starts without it: a worker that joins counts as idle until its first load report.
Its first request still goes in that band: the idle record can reach the engine after the cell sees the worker healthy.

## What is not here yet

- A controller runs one replica; a standby follows.
- A cell runs single workers or prefill/decode pairs; `encode` workers (EPD), disaggregated roles under `controller` and a send `to` a pair worker follow.
- No word reads the order in which a pair's prefill workers serve: `in_turn` reads the decode worker an answer names (#13259).
- No check yet holds the cells against the spec's schema, word by word.
