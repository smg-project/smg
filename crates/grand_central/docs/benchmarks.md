# Benchmarks and regression gates

The crate's benchmarks time a decision and the work around it: the view build, the store's writes, placement, the plugins and the service.
Seven Criterion regression gates each hold rows of one benchmark against a pull request's base, and [`grand-central-perf`](../../grand_central_perf/README.md) is the main cost gate over the engine's decision cells.
This page lists the benchmarks and the gates, and says how a gate judges.

## Run a benchmark

```sh
cargo bench -p smg-grand-central --locked --bench decision
```

- `--bench` names one target of the tables below.
  Each is a `[[bench]]` entry of the crate's manifest.

- Some targets need a Cargo feature, which their rows name.
  Add `--features` with that name.

- `in_process`, `decide_stream`, `asked_placing`, `asked_answered` and `asked_decode` are programs of their own.
  The second reads environment variables and the others take arguments: the head of each file lists them.

- The `in_process` cells named `host_...` and `pair_host_...` add a stage of the host's own to a preset.
  [What a stage costs](extending.md#what-a-stage-costs) reads them.

- Every other target runs under Criterion.
  A filter after `--` is a regular expression: only the rows whose ids match it run.

- The head of each bench file says what its rows time.

```sh
cargo bench -p smg-grand-central --locked --bench decision -- '^engine/view_build/'
cargo bench -p smg-grand-central --locked --features in-process --bench in_process -- --cell power_of_two --workers 64 --callers 1 --decisions 1000000
```

## What the benchmarks time

Many rows come at three sizes: 8, 64 and 512 candidates, or members of a pool.

### In `benches/`

| Target | What it times |
|---|---|
| `decision` | The view build, and one decision under each preset but `bucket`. Also a held dispatch credit, an overloaded pool, a keyed request, and a spec's parse and validation. |
| `affinity` | The view build that writes the affinity column, and the `cache_aware` preset's decision over it. |
| `bucket` | The `bucket` preset's decision, and a prefill placement with its booking. |
| `power_of_two` | One decision under each form of the `power_of_two` preset. Also one under a `least-cost` scorer over resident tokens, queued requests and requests in flight. |
| `prefix_hash` | One decision under the `prefix_hash` preset for a request keyed by its prompt's prefix: the key's owner takes it, or is passed over. |
| `store` | The store's health table: a gateway veto's write, a veto's read, and a removal that clears a worker's vetoes. |
| `store_view` | A veto's write beside standing vetoes, and a membership write: beside such vetoes, under declared lists, in a fleet of pairs and beside a worker of many models. |
| `store_journal` | What the replication journal costs the store: a status write and a membership write with and without it, and a reader's copy out of the log. |
| `in_process` (feature `in-process`) | The in-process engine over a host's worker objects, one cell a run: one or more lists of workers under one policy spec, with the request its callers make. |

### In `benches/decision/`

| Target | What it times |
|---|---|
| `shadow` | One live decision followed by its shadow over the same rows. |
| `spec_index` | One validation of a policy spec by its `index:` keys. With the `in-process` feature, also one apply of a spec that grew by a profile a generation. |
| `affinity_rows` | The `cache_aware` preset's decision over rows a host names in the affinity column's place. |
| `contention` | Concurrent decisions: one thread, then eight, decide over one view through one engine, and each books its pick. |
| `vetoed` | One decision for a request with a session key under the `consistent_hashing` preset: over the `decision` target's fleet, and over that fleet with every row over its thresholds. |
| `draw` | One decision under the four presets whose pickers draw first, over fleets with every row ready, one row in seventeen not ready and every second row not ready. |
| `predictor` | The sent-prefix predictor's read and its write, on a predictor at its bound. |
| `dispatch_credit` | Scoring with a profile's tally of sends over a whole pool, and what dispatch reports cost a `least-load` profile. |
| `signals` | One decision under a registered scorer that reads two signals of every row. |
| `has_room` | One decision under a `has-room` rule the spec writes, beside the same profile without the rule. |
| `load_report_reader` | A registered scorer's read of each row's load report: off the row, and through the build's reader. |

### In `benches/placement/`

| Target | What it times |
|---|---|
| `pair_table` | One pair decision by what its pair table holds, from no table to a wide one: with most decodes routable, with one, or with none. |
| `epd` | The `epd` plan's encode items, decided one by one, and a hash ring that learns and changes its members. |
| `encode_pair` | The `epd` plan in one decision: the pair, then the encode items, beside the pair alone. |
| `decode_later` | The decode side decided later, for a prefill a host holds. |
| `pair_classes` | One derivation of the pair classes over a model's prefills and decodes. |
| `encode_classes` | One derivation of the encode classes over a fleet, and one membership write of a store that holds that fleet. |

### In `benches/plugins/`

| Target | What it times |
|---|---|
| `wasm_plugin` (feature `wasm`) | A decision whose filter, scorer and picker are one WebAssembly plugin, beside a floor of built-in stages. Also a guest out of fuel, and lifecycle events. |
| `grpc_plugin` (feature `controller`) | A decision under a profile bound to one gRPC plugin served in the bench's process, beside a floor of built-in stages. Also a bypassed decision and lifecycle events. |

### In `benches/service/`

| Target | What it times |
|---|---|
| `elector` | The election's costs: the fence read before every decision, a holder's renewal, a follower's look, and a decision beside a renewing thread. |
| `decide_stream` (feature `controller`) | A served controller's decision over loopback. The wire rows (round-trip percentiles, latency at an offered rate, decisions a second) do not run yet. Count cells read allocator calls a decision. |
| `asked_placing` (features `follower`, `controller`) | A request its host's own engine decides under a controller, over a session the bench serves: the placing, the kept side and the end told. Read by instructions. |
| `asked_answered` (features `follower`, `controller`) | A request the bench's controller answers: the call's two halves with the wait between them, the kept side, its dispatch and its end under the lease. Read by instructions. |
| `asked_decode` (features `follower`, `controller`) | A pair's decode asked again of the bench's controller behind its prefill: the call's second half on the kept decode side. Read by instructions. |
| `kv_adapter` (feature `worker-host`) | A turn's two batches of cache events (its blocks stored, then evicted) through the worker host's adapter, beside the same writes on a bare index. |
| `store_journal_parked` | A status write of the store's journal that wakes the replication feed's parked thread. Linux only, and it needs two CPUs. |

## Many callers in wall-clock time

The `in_process` program runs its callers by the clock under `--seconds`.
Every caller asks its requests back to back until one deadline, so all of them stand in each other's way to the end.

```sh
cargo bench -p smg-grand-central --locked --features in-process --bench in_process -- --cell random --entry place --callers 32 --seconds 3 --limit tenant --tenants 1 --limit-mode enforce --end-tokens 1
```

- `--callers` is the number of threads.
  Run a case at each count beside the same line with no `--limit` and no `--admission`: that run is its control.

- `--limit tenant --tenants 1` has every request charge one tenant's counter, and `--tenants 1024` spreads them over as many.
  `--end-tokens 1` keeps a run inside its budget of tokens.

- `--admission enforced` holds the requests' band behind a gate that stands open.
  `--admission enforced-mix` has the callers take tickets and turns of one load limit, in one band.

- `--put-out 1` has the queue of the requests' band say `can_preempt`, and each request is placed by the plain call.
  `--put-out 2` places each request through the call that takes the wait, in a queue under that one that says `preemptible: before_first_byte`: it is listed.

- `--put-out 3` asks the call that takes the wait under a spec without the word.
  `--put-out 4` puts one request out in each turn of `enforced-turn`.

- `--admission enforced-queue` has every request take a ticket.
  Its load limit holds `--room` requests, one by default and fewer than the callers, or one under a single caller.

- `--order` names the order of the requests' band by its queue's `order` word, in a queue that ages.
  A run of `enforced-queue` takes it, and so does a run that times one caller's ticket.

- `--sizes` has the requests of `enforced-queue` state prompts of that many sizes.
  Its load limit then counts tokens, and `--room` is of the largest prompt: fewer than the callers hold of the mean one.

- Under `enforced-queue`, `--tenants` has the requests state as many tenants: an order that reads a ticket's size or its tenant then has tickets to choose among.

The line says the decisions a second and the time of one decision, of a stretch that reads no clock inside.
It says `p50_ns` and `p99_ns`, the middle and the 99th percentile of one decision's time, of a second stretch that reads the clock once a decision.
`clock_ns` is what that read takes: it stands inside every span.

A line of `enforced-mix` counts its requests by kind, and times each call of the engine by kind.
Its `turned_per_s` is the turns taken up a second on their own: its decisions a second count each pass too.
Its decisions a second hold each caller's wait for its turn, so they say little of the engine.
A line of `enforced-queue` says the same, with its `room` and, where the run names them, its `order`, `sizes` and `tenants`.
Under `--room 1` its turns pass one behind another, each behind the wake of one parked caller.

What such a line cannot say:

- A time needs a quiet machine.
  On a busy one a caller loses its core for a while, and the 99th percentile shows that first.

- The callers do none of a host's work between two requests.
  So they stand in each other's way more than a host's requests do.

- No caller is held to a core, and no gate holds these lines.

## The gates

A gate is a file under `.github/bench-gates/`.
It names the rows it runs, a threshold for each pattern of ids, and the bench source files the base side takes from the pull request.
An entry can mark its ids `whole_pass`: such an id times a whole pass over many functions.

| Gate | Bench target | Rows it holds | Threshold by row |
|---|---|---|---|
| [Engine](../../../.github/bench-gates/grand-central-engine.toml) | `decision` | Every row. | 10–15% |
| [Affinity](../../../.github/bench-gates/grand-central-engine-affinity.toml) | `affinity` | The decisions, and the view build at 64 and 512 candidates. The view build at 8 runs and is reported only. | 10% |
| [Bucket](../../../.github/bench-gates/grand-central-engine-bucket.toml) | `bucket` | Every row. | 10–20% |
| [Power of two](../../../.github/bench-gates/grand-central-engine-power-of-two.toml) | `power_of_two` | Each form of the preset. The `least-cost` rows do not run. | 10% |
| [Prefix hash](../../../.github/bench-gates/grand-central-engine-prefix-hash.toml) | `prefix_hash` | Every row. | 10–15% |
| [Store](../../../.github/bench-gates/policy-store.toml) | `store_view` | The floor (a view build), the veto's write and three membership writes at 512 members, two writes of a fleet of pairs, and one beside a worker of 1,024 models. | 10–40% |
| [Store journal](../../../.github/bench-gates/policy-store-journal.toml) | `store_journal` | Every row. | 10–30% |

- Each gate file gives the reason for each threshold.

- The gateway's own placement benchmark has a gate too, at 10%: [Gateway policy selection](../../../.github/bench-gates/policy-selection.toml).
  A change to this crate alone does not start it.

In this repository a gate runs for a pull request to `main` or to a release branch that changes one of these:

- the crate's sources under `src/`;

- the crate's manifest;

- the bench sources its gate file names, the gate file or its workflow (the five engine gates share one workflow: a change to one's sources or file starts all five);

- the gate script, `scripts/bench_gate.py`.

The same workflows run each benchmark once on a push to `main` that changes one of those paths, each week and on demand.
Those runs compare nothing.
Where the base has no such bench file, the two store gates judge nothing either: the pull request's benchmark runs once.
[Benchmark workflows](../../../CONTRIBUTING.md#benchmark-workflows) says how a fork turns the workflows on.

Beside the gate files, the main cost gate is [`crates/grand_central_perf`](../../grand_central_perf/README.md).
It runs Grand Central's bench programs base against head at 8, 64 and 512 workers.
[Its workflow](../../../.github/workflows/benchmark-grand-central-perf.yml) runs for a pull request to `main` that changes a path it lists.
That run fails on the 12-cell layout check (`test_layout.py`), allocation calls, steady valgrind instruction counts, a gated cell gone from the head, and scaling (`growth.toml`).
Resident memory and time are reported only, and the speed bars are not read there.

## How a gate judges

1. The gate builds the benchmark twice: from the pull request and from its base.
   The base side takes the gate file's bench sources from the pull request.
   Where those do not build there, the base keeps its own.

2. Two executables of the same bytes pass with no run.
   So do two whose loaded image the gate script reads as the same.

3. Otherwise each side runs three times on one runner, the two sides' runs interleaved.
   A run gives a median for each id it measured.

4. An id takes the threshold of the first pattern of the gate file that matches it.
   An id with no threshold is reported and cannot fail.

5. An id with a threshold that both sides ran can fail only where two things hold.
   Its pull request median is slower than its base median by more than the threshold, or at all where the base median is zero.
   Every pull request run is slower than every base run.

6. Such an id that meets both is measured once more on each side.
   Where that round reads no more than half the threshold, the id is a suspect.

7. With `count = true` in its file, a gate then counts the instructions of an id that still fails, where its base median is not zero.
   The count runs under callgrind, where the runner has it and the run's budget has room.
   All but the store journal's gate set it.

8. A count that reads level can take the failure back.
   The id is reported as a `placement`, or it is measured in full a second time where the run's budget has room.
   The rules stand in [the gate script](../../../scripts/bench_gate.py).

9. An id with a threshold that the base ran and the pull request did not fails as `missing`.
   Take a benchmark's old id out of its gate pattern in the change that removes or renames it.

## Read a gate's report

The report stands in the job's summary and, as `bench-gate/gate.md`, in the job's artifact.
In these workflows its first line says `PASS` or `FAIL`.
Where the gate ran the benchmark, each id has a row that ends in one of these verdicts:

| Verdict | What it says | Fails the job |
|---|---|---|
| `ok` | Not slower by more than the threshold, and no `improvement`. | No |
| `improvement` | Faster by more than the threshold, with every pull request run faster than every base run. | No |
| `regression` | Slower by more than the threshold with every pull request run slower than every base run, and no later control took it back. | Yes |
| `missing` | The base ran an id with a threshold and the pull request did not. | Yes |
| `suspect (runs overlap)` | Slower by more than the threshold, but the two sides' runs overlap. | No |
| `suspect (not confirmed by the re-measurement)` | The runs stand apart, but the round measured once more reads no more than half the threshold. | No |
| `placement` | Within twice the threshold, on the same count of instructions with its measured function moved, or on a level count for a `whole_pass` id. Still a row to read. | No |
| `not repeated` | A second full measurement did not fail the id again. | No |
| `report only` | No pattern of the gate file matches the id. | No |
| `new` | The pull request ran an id the base did not. | No |
| `missing (report only)` | The pull request did not run an id that no pattern matches. | No |

A failing row's verdict begins with `FAIL`.
An id whose base median is zero has no percentage: any slower median reads as slower by more than the threshold, and any faster one as faster by more.

## Add or change a benchmark

- Leave a gated bench file's sources as they are unless the change is to what they measure.
  A row added there can change the inlining of the code the other rows time.

- The engine's and the store's gate files say when a row may join their bench file.
  Any other new row goes to a bench target of its own: a `[[bench]]` entry in the manifest, and a row in the tables above.

- The crate's page test reads those tables against the manifest's `[[bench]]` entries, and the gates' table against the gate files.

- A gate for a new target is a gate file of its own.

- The contributing guide states the rule of a gated file's sources: [Benchmark workflows](../../../CONTRIBUTING.md#benchmark-workflows).

## What no gate holds

- A target the gates' table does not name has no gate.
  Among them are the plugins' benchmarks and the service's.

- A gate judges a change against its base on one runner.
  It sets no bound on a decision's absolute time.

- No gate holds the lines of [many callers](#many-callers-in-wall-clock-time): a change that touches a rate limit's counter or a hold's tickets shows them before and after.
