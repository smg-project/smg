# Grand Central perf

`grand-central-perf` measures what one decision of Grand Central costs, base against head.
Its cells are each a part of a decision's road, and it runs each at 8, 64 and 512 workers.
For each cell it reports allocation calls, resident memory and time, and instructions where `perf stat` or valgrind can count them.

It is the Grand Central twin of [`gateway-perf`](../gateway_perf/README.md), and it uses that crate's library for the method.
The gateway harness measures a whole gateway under load.
This one runs Grand Central's own bench programs: the engine in process, with the bench's loop around each decision.

## Quick start

```bash
# The head's bench programs, from the checkout as it stands.
cargo run --release -p grand-central-perf -- build

# The base's, built by the same cargo lines in a detached worktree beside the checkout.
cargo run --release -p grand-central-perf -- base origin/main

# Every cell at every pool size, three interleaved repeats a side.
cargo run --release -p grand-central-perf -- run
```

The base's worktree stands at `<checkout>.grand-central-perf-base` while it builds, and goes with the build.
Cargo reads the configuration of every folder above the one it starts in, so under the checkout the head's `.cargo/config.toml` would build the base too.
A checkout builds one base at a time, from whatever folder of it `base` is run.

Each build goes into a folder of its own under the side's `.builds`, and the side's `current.build` names it once every program of it stands.
A run keeps the build it opened, whatever is built meanwhile: it may name the side's folder or a build's own.
A build holds its folder alone until the side names it: named by its own path before that, the folder is no side.
A later build removes the builds that no run holds, and no other folder: a build's folder holds the harness's `held.lock`.
Every file the harness keeps beside programs has a dot in its name, or is `commit`: a table gives no program such a name.

A run writes `cells.json`, `head-cells.json`, `results.json`, `results.txt`, `summary.md`, `numbers.md`, `scaling.md`, `gate.md`, `bars.md` and `failures.md` under `target/grand-central-perf/<stamp>/`.
It holds the folder by `run.lock` while it runs: a second run that names the folder stops.
`summary.md` is the table a reviewer reads first: the gated metrics of each cell at each pool size, the rows over a gate first.
`numbers.md` holds the tables for a pull request's `## Numbers` section.
`failures.md` names each id over a gate that fails the run, with its base, its head and its gate.

`scaling.md` gives each cell's instructions a candidate at 512 workers over the same at 64, the largest first.
A ratio over 1 is work that grows faster than the pool, such as a sort or a second pass.
A ratio is the middle of the head's repeats, and its spread is the largest repeat's less the smallest.
A repeat whose count is zero or less at either size gives no ratio, and one repeat gives no spread.
Where base and head name one folder, the spread takes the base's repeats too: the method's own noise.
A cell the head did not count at both sizes has no ratio, and the page says why.

`results.txt` holds one line a figure, which a search can find.
Each of the head's ids gives `RESULT metric=gc_perf.<cell>.<workers>.<metric> value=<middle> unit=<unit> spread=<largest less smallest repeat>`.
A figure rounds as its table rounds, and a figure of one repeat has no `spread`.
Each cell with a ratio gives `RESULT metric=gc_perf.<cell>.instructions_a_candidate_512_over_64`.
The last line is the largest ratio, `gc_perf.instructions_a_candidate_512_over_64_largest`, with `cell=<cell>`.
The run prints these lines before its pages, so the print ends on what fails the run.
`scaling.md` ends with the growth gate ([`growth.toml`](growth.toml)): flat cells stay at most `1.02` at 512/64 (and at 512/8 via `[[growth]]` entries where the pool stays above small-list thresholds) and full-pass cells stay at most `1.02` per candidate, outside per-cell `[[bound]]` entries and issue-tagged allowances.


`grand-central-perf report --out <folder>` prints the pages of a finished run again, writes its `results.txt` anew where the folder allows it, and ends with the run's code.
Give it the `--gates`, `--bars`, `--growth` and `--fail-on` the run was given.

Useful switches of `run`:

| Switch | What it does |
|---|---|
| `--cells plain,turn-fifo` | Runs these cells with the cell each is read beside, and that cell's own: by the head's table, or the base's where the head's names none. |
| `--set nightly` | Runs the cells of one set of the head's table in the place of `--cells`. `pull-request`, the default, is the whole run. |
| `--sizes 8,512` | Runs these pool sizes, or `--sizes full` for 8, 16, 64, 256 and 512. A size outside the pools a cell states refuses the run. |
| `--repeats 5` | Interleaved repeats a side. The default is the gate file's `repeats`, 3. |
| `--counts 2000,6000` | Two run lengths in the place of the table's. A cell that states its own keeps them. |
| `--counters off` | Counts no instructions. The default counts them where `perf stat` can. |
| `--counters valgrind` | Counts instructions under valgrind's cachegrind, which needs no hardware counter. |
| `--counted-counts 2000,6000` | Two run lengths for the counted runs alone. A cell that states its own keeps them. |
| `--counted-repeats 1` | Counts instructions in the first repeat of each side alone. |
| `--confirm-counted` | Re-counts cells that fail an instruction gate or growth bound in the next repeat to confirm. |
| `--counted-jobs 3` | Runs that many counted runs at once, beside the plain runs. |
| `--cores 2-5` | Pins every run to these cores. |
| `--growth <file>` | A growth bounds file in the place of `growth.toml` (empty disables the growth gate). `run` refuses an explicit file whose `[[growth]]` rules for a selected cell name a size the run skips or a metric it does not count, unless the file also has a rule for the same `(cell, from, to)` with the counted metric; the harness's own `growth.toml` lists such rules as not judged. |
| `--base`, `--head` | The two folders of programs. Name one folder twice to read the method's own noise. |
| `--fail-on allocation_calls_per_decision` | Only these metrics' gates fail the run; the others are reported. The default is every gated metric. A metric no gate compares with a base is an error. |

The exit code is 0, 1 where a gated id of a metric the run fails on regressed or is missing on the head, a growth bound failed, or a bar is missed, or 2 where the run failed or a cell carries a warning.
A run has no deadline of its own: the job that calls it sets one.

## The cells

A cell is one line of one of Grand Central's own bench programs.
[`cells.toml`](cells.toml) names each current cell, its program and its command, and describes one turn.
`grand-central-perf cells` prints the table.

| Cell | The part of a decision's road |
|---|---|
| `plain` | A plain decision under a preset: no admission and no limit. |
| `rate-limit` | A rate limit by tenant in `enforce`: looked at, charged and placed. |
| `rate-limit-kinds` | The same limit with a budget for every kind of token: a counter of six numbers, each kind corrected at the end. |
| `rate-limit-refused` | A request that a rate limit sheds. |
| `pair` | A prefill and a decode, under a host that keeps no gate. |
| `has-capacity` | That pair under a host that answers `has-capacity` and `has-room` by a read of each worker. |
| `has-capacity-one-in-eight`, `has-capacity-half`, `has-capacity-all-but-one`, `has-capacity-all` | That pair with that share of prefills at their limit, ending in `PrefillsFull` at `all`. |
| `has-capacity-set` | `has-capacity`'s whole pass with a host that supplies refusal hints to draws. |
| `pair-two` | A pair whose sides pick of two, under that host, with every place open. |
| `half-full`, `all-but-one-full`, `all-full` | That pair with half, all but the first, or every decode full. |
| `gate-flip` | That pair, whose host refuses one place and opens it again at each decision. |
| `pair-decode-later` | A decode asked after its prefill over a varying prefill pool and 8 decodes. |
| `all-overloaded` | A decision over a pool whose every worker is overloaded. |
| `admitted` | A request with room under an admission in `enforce`. |
| `ticket` | A request that finds its load limit full, takes a ticket and gives it up. |
| `scheduler-pass` | Such a ticket, whose give-up wakes the order over 32 tickets that stand. |
| `turn-fifo`, `turn-first-fit`, `turn-best-fit`, `turn-smallest-first`, `turn-tenant-fair` | A queued turn under each order: a request fills the load limit, two take tickets, one is given up and the other is placed in its turn. |
| `eviction` | An arrival that puts a placed request out, takes a ticket and is placed in its turn. |
| `sessions`, `sessions-first` | A session that comes back, and a session's first request. |
| `sessions-no-key` | That document with a request that carries no session header. |
| `sessions-ruled` | A returning sticky session under `session-affinity` and `least-load` (`best`) with a route `admits` rule. |
| `consistent-hashing`, `consistent-hashing-no-key` | A keyed decision on the `consistent_hashing` preset's ring, and an unkeyed one through `place`. |
| `consistent-hashing-by-header`, `consistent-hashing-by-header-no-key` | The same keyed and unkeyed ring decisions behind a binding matching the session-key header. |
| `random`, `round-robin`, `passthrough` | A plain decision under each of those presets, which one pick of its picker decides. |
| `least-load` | A plain decision under the `least_load` preset, which reads every worker's report. |
| `least-load-unread` | That decision over a stating gRPC fleet whose pushed reports state unread prompt tokens, beside `least-load`. |
| `bucket`, `pair-bucket` | A single request and a pair under the `bucket` preset: its scorer leads a pair's prefill alone. |
| `prefix-hash` | A request with no routing key under the `prefix_hash` preset, keyed by its prompt's first 256 tokens. |
| `manual` | A returning routing key under the `manual` preset, placed by its pin. |
| `cache-aware`, `cache-aware-held` | A conversation's turn under the `cache_aware` preset, whose holder the host's token tree names, or its cache-event index. |
| `cache-aware-text`, `cache-aware-text-shared` | That turn by its text over the host's string tree, alone and in a mesh, where the tree also keeps each prompt's end for the other gateways. |
| `cache-aware-no-holder` | That preset over a prompt no worker holds, beside an index that holds another prompt's block. |

Every shipped preset has a cell that runs it as its own document through `place`: `plain` is `power_of_two`'s.
A unit test names a preset that has none.

The rest of the table measures individual stages, composed profiles and the work around a decision.
Only `--cell composed` accepts `--profile`, `--keep-all`, `--constant` and `--plain-stages`.
Profiles that score `resident-work` get a resident token count for each worker.

| Cells | What each isolates |
|---|---|
| `pick-...` | One picker alone, with no filter, and `least-load` where the picker needs a scorer. |
| `filter-...`, `score-...` | One built-in filter or scorer alone, under the `best` picker, beside `pick-best`. |
| `score-session-affinity-pinned` | `session-affinity` alone under `best` over a keyed returning request with its session's pin armed, beside `score-session-affinity`. |
| `plugins-1`, `plugins-4`, `plugins-16` | That many host filters that keep every worker and scorers that score one: the framework's cost a stage. |
| `filters-16`, `plugins-16-plain-stages` | The filters' share of `plugins-16`, and its stages with no word of their own. |
| `compose-...` | A profile a user writes, beside the preset it differs from. |
| `limit-...`, `tenants-...` | Each amount of a rate limit and lookups over 1, 1,000 or 50,000 tenant counters populated before timing. |
| `listed-tenants-1024`, `named-tenants-1024` | A tenant limit over 1,024 tenants that the spec lists by id, and the same limit naming each with an amount of its own: the lookup of a named tenant's budget. |
| `canary-half`, `shadow-twin`, `bindings-16`, `bindings-256` | A canary, a shadow, and many bindings of other models, whose match a list keeps from its first request. |
| `decide-at`, `list-new`, `spec-validate`, `spec-apply` | A plain decision, then the added cost of publishing a list, validating a document and applying it. |

The engine takes the published worker reports before warm-up, even with `--upkeep-thread 0`.
`--rebuild validate|apply|list` requires one caller counting decisions at `decide_at` with one list, one engine, no admission or limit, and no custom caller.
Each rebuild uses a fresh list because a reused list would accumulate an entry per generation.

In a counted run, `warmup_conversions=` counts list conversions before the callers start.
`conversions=` counts later conversions, including those during each caller's untimed requests.
Rebuilds omit both counts because the list changes every turn.

The host registers its stages once per run.
Only the generation changes in `spec-validate` and `spec-apply`.
`spec-apply` reads the worker registry and reuses the unchanged profile's stages without new worker joins.
Subtract `list-new` from `spec-validate` for validation and `spec-validate` from `spec-apply` for application.
All three include the first decision on the new list.

Tickets, `--put-out 2` and `3`, and tenant or refusing limits need a single request's cell with no custom caller.
Every timed request must match the cell's first binding for limits there, implicit `--labels`, `--shadow twin` or `--canary`.
Moving a limit elsewhere leaves those other requirements in force.
`--refusal-block` requires a rate limit that refuses the request on its own binding, `enforced-issue` or `enforced-full`.
Rate limits can refuse requests before worker selection, so those runs may finish warm-up without converting the whole list of reports.

Memory growth (`rss_anon_kb_per_10k_decisions`) measures a session in `sessions-first` and `sessions-million`, and a tenant counter in `tenants-new`.
`tenants-new` keeps its 20,000 and 60,000 decisions under any `--counts` override.
The shorter run covers the warm-up seeds, and the next 40,000 requests each create a counter within the limit of 65,536.
Memory per worker is the slope of `rss_anon_peak_mb` between two pool sizes.

Use `--tenants` with `--admission enforced-queue` or a plain `place` request that charges a tenant limit on its own binding.
The wait requests under `--put-out 2` and `--put-out 3` carry no tenant.
For counted runs above 65,536 tenants, each caller must cover the warm-up seeds, at least 4,096 or eight per worker, whichever is larger.
The total across callers must fit 65,536 counters, including each caller's 256 untimed requests.

A cell states its `smallest_size` or `largest_size` where its bench refuses a pool outside it.
The ticket, turn and eviction cells run at two workers or more, `tenants-new` at 2,532 at the most, and `cache-aware-held` at 1,024 at the most.
A run asked a size outside refuses before it measures, and names the cell: `cell cache-aware-held runs at 1024 workers at the most, not at 4096`.

A cell's `set` is `pull-request`, the default, or `nightly`.
A run that names no cell, or `--set pull-request`, runs the pull-request cells, and on the base alone each base pull-request cell that the head leaves out.
`--set nightly` runs `spec-apply` and `sessions-million` with their controls, as a run of named cells does.
No workflow runs `--set nightly`.

Several cells name a control, the cell they are read beside.
`admitted` beside `plain` is what the admission adds to a decision.
`has-capacity` beside `pair` is what the host's gate adds, `half-full` beside `pair-two` what full places add, and `scheduler-pass` beside `ticket` what the pass over 32 tickets adds.
The two tickets of a `turn` cell are equal, so its order has nothing to choose: the figure is what the order costs to keep.

Both sides use the head's control for a shared cell, even if the base led to that cell.
The base keeps its original comparison when the head skips the cell or drops its control.
The missing figure on the head fails a gate that requires it.

Every cell today is a line of the `in_process` bench: the engine in process, over a host's worker objects.
Two parts have no cell yet: a controller round trip, whose bench is another program, and the speed bar's rates at 96 callers.

### Changing a cell

The table travels with the tree.
`build` and `base` copy it beside the programs they build, and a run reads each side's own copy.
So a change that renames a switch of a bench edits the cell's line in the same change, and the base still runs by its old line.
A checkout or binary folder without `cells.toml` uses the original 17 commands frozen in [`table.rs`](src/table.rs).
Newer cells run only on the head when the base has no table.

A cell is the same cell on both sides by its name, and both sides run it by the head's two run lengths.
The Numbers and the gate's page flag cells whose commands or programs differ between the two sides.
Their results reflect both the benchmark change and the code change.

A whole run keeps dropped pull-request cells on the base alone.
Cells moved to nightly also stay on the base alone unless a cell running on the head needs them as controls.
Every other selected cell present in both tables runs on both sides.
The harness chooses the plan that adds only the moved cells every valid plan needs.
If no such plan exists, or the search for it passes 10,000 steps, the run stops before timing and names the cells.

A cell counts one workload on both sides only where the untimed part of its bench leaves both in one state.
`sessions` states its own two lengths, 40,000 and 80,000, for that.
The bench states every session once untimed. An older bench met its last session at its 37,894th counted request.

Between the two lengths every request comes back on either bench, so the differences count one workload on both sides.
Such a base's time still holds 1,485 first requests among the long run's 80,000: the time is reported, and judged by nothing.

A unit test checks switch names against the benchmark parser. It cannot tell whether the benchmark accepts their values together.
After `grand-central-perf build`, exercise the combinations from the repository root with Python 3.11 or later.

```sh
head_dir=target/grand-central-perf/head
IN_PROCESS="$head_dir/$(cat "$head_dir/current.build")/in_process" python3 crates/grand_central_perf/tests/test_in_process.py
```

A count must not follow where a build puts the strings a decision compares.
`test_layout.py` holds that for every cell whose count the gate judges, at the smallest pool size, under valgrind:

```sh
IN_PROCESS="$head_dir/$(cat "$head_dir/current.build")/in_process" python3 crates/grand_central_perf/tests/test_layout.py
```

It runs each cell plain and with strings planted outside every decision's path (`--planted`), twice each.
A cell whose two counts agree within one instruction is steady, and a steady cell's count may move by two instructions at the most.
`CELLS=a,b` names cells in the place of every gated one, and `JOBS` the counted runs at a time.

A change that turns a word of the policy spec turns its cells' lines and sentences here too.
The table, the bars and this page write the spec's words as they stand today.

## What a cell gives

Ids are `<cell>/<workers>/<metric>`.

| Metric | What it is | Judged |
|---|---|---|
| `user_instructions_per_decision` | User instructions of the whole process, by `perf stat`. | Gate, 1 % |
| `valgrind_instructions_per_decision` | Instructions of the whole process, counted under valgrind (`--counters valgrind`). | Gate, 1 %; 3 % for `cache-aware-text` and `cache-aware-text-shared` at 8 workers |
| `allocation_calls_per_decision` | Allocation calls of the callers' threads, as the bench prints them, to four decimals. | Gate, 1 % |
| `rss_anon_peak_mb` | The largest anonymous resident set read while the long run ran. | Gate, 35 % |
| `hwm_mb`, `rss_file_mb` | The kernel's high-water mark, and the file-backed part. | Report only |
| `rss_anon_kb_per_10k_decisions` | What 10,000 more decisions add to the anonymous set. | Report only |
| `ns_per_decision` | The long run's own mean time for one decision. | Report only |
| `..._added_per_decision` | A cell less its control, on the same side in the same repeat. | Speed bar, for the time |

A cell at one pool size is two plain runs of two lengths, and two counted runs more where instructions are counted.
For instructions and allocation calls, what one decision costs is the difference of the two runs over the difference of their lengths.
The setup and the untimed first decisions are in both runs, so they are in neither figure.
A count follows a decision's code and its data, and not where its strings lie.
For 2 to 31 bytes, glibc's x86-64 `memcmp` costs 18 instructions.
It costs 4 to 9 more where a 32-byte read of an operand could cross a page.
So the `in_process` bench defines `memcmp` and `bcmp` for its whole program ([`short_compare.rs`](../grand_central/benches/common/short_compare.rs)).
For those lengths they cost 14 to 18 instructions, by the length and the bytes alone.
A compare of 32 bytes or more goes on to the library's.
Two builds of one engine then differ as one build counted twice does: by 0.002 % in the middle of 255 gated ids.
Before, two builds read `round-robin` 0.8 % apart ([`gates.toml`](gates.toml) has the figures).
A conversation's caller prepares its prompts by the run's length: `cache-aware`, `cache-aware-held` and the two `cache-aware-text` cells prepare the longer run's in both runs (`--prepared`), and state their own lengths.
The time is the long run's mean, and the memory is the whole process's: the difference takes nothing out of them.
Memory is read from `/proc/<pid>/status` from outside the process, with half a millisecond between two reads.
Only Linux has that file, so elsewhere `run` stops at once with an error that names it.
A megabyte here is 1,024 kB, as in `gateway-perf`'s tables.

`perf stat` needs a hardware counter. On a machine without one, such as most hosted runners, a run reports allocation calls, memory and time, and no instructions.
There, `--counters valgrind` counts the instructions that valgrind runs, on the processor it emulates.
Its figure has an id of its own, so no table reads it beside `perf stat`'s.

## On pull requests

[`benchmark-grand-central-perf.yml`](../../.github/workflows/benchmark-grand-central-perf.yml) runs every pull-request cell at every size on a pull request that touches Grand Central's code or its benches.
It builds both sides on a hosted runner and counts instructions under valgrind.
It posts `failures.md` and `summary.md` as a comment that each run updates, and writes `failures.md`, `summary.md`, `scaling.md`, `numbers.md` and `gate.md` to the job's summary.
It fails on the head build's layout check (`test_layout.py`, on the 12 cheap cells in its `CELLS`), allocation calls over their 1 % gate, steady valgrind instruction counts over their 1 % gate, dropped gated cells, 512/64 and 512/8 `[[growth]]` bounds in `growth.toml` (including rules that fail as missing), and run errors.
Failing instruction or growth cells are re-counted in a second repeat (`--confirm-counted`) before failing.
The nine unsteady clock and queue cells stay report-only under valgrind, along with memory and time.

## The thresholds

The head is judged three ways.

**The gate** ([`gates.toml`](gates.toml)) judges the head against the base, by the verdict rule of the `gateway_perf` library.
An id regresses only where its change is worse than its threshold and every repeat of the head is worse than every repeat of the base.
A change for the worse beyond the threshold whose repeats overlap is suspect, never a failure.
A gated id that the base has and the head has not is missing, and fails.

**The growth gate** ([`growth.toml`](growth.toml)) judges each cell's 512-worker instructions against 64 workers, plus explicit `[[growth]]` `(cell, metric, from, to, under)` bounds such as 512/8 on flat cells (a `64 -> 512` `[[growth]]` entry replaces the cell's default 512/64 row for that metric).
Flat cells stay at most `1.02`, full-pass cells stay at most `1.02` per candidate, a `[[bound]]` entry replaces its cell's 512/64 bound of that kind (`per_candidate_under` for a `full_pass` cell, else `flat_under`), and known scaling offenders stand under issue-tagged allowances.
A judged row fails only where no repeat of the head is within its bound.
A `[[growth]]` rule whose cell ran without positive counts at both sizes is listed under "Not judged:" on `scaling.md`, and fails as `FAIL missing` when the file was given by `--growth` (unless another rule in the file covers the same `(cell, from, to)` for the run's counted metric) or, for the harness's own `growth.toml`, when the cell ran at both sizes in a run that counted the rule's metric; otherwise it stays not judged (as the builtin valgrind 512/8 rules do under a `perf` run).

**The speed bar** ([`bars.toml`](bars.toml)) judges the head against numbers.
Its sentences stand under "Cost" on Grand Central's `docs/admission.md` and `docs/rate-limit.md`.
An admission adds under 1 microsecond to a request with room, a queued turn under 5, a rate limit under 1.
A bar is missed where no repeat of the head is under it, or where a repeat of its cell gave no such figure.
A `turn` cell does more than the bar's sentence names, so a cell under the bar keeps the sentence.
`docs/admission.md` counts a ticket and its turn by the bench's cells under `enforced-issue` and `enforced-turn`.
A `turn` cell is the second, less a plain decision, so a cell over the bar misses it as that page reads it.

Times follow the machine's load, so read the bars on a quiet machine.
Instructions and allocation calls do not.

## What it shares with gateway-perf

The harness uses these public names of the `gateway_perf` library as they are:
the results file's shape (`cells::Results`), the interleaved order, `median`, the spread, the gate file's parser, the verdict rule and its table, and the `perf stat` reader.

Six things it could not take from that library:

- `base::build_base` builds the gateway's binary alone. This crate builds bench programs by its own lines.
- The `perf stat` probe there runs on any core and reads the first row that names instructions. This crate probes on the run's own cores and reads every row, as a counted run does: a machine with two kinds of cores prints a row a kind.
- The reader of `/proc/<pid>/status` is private there.
- `report::numbers_table` prints the gateway's own metrics alone.
- The gate takes relative thresholds alone. The speed bar's bounds are numbers, so they have a file of their own.
- The reader of jemalloc's exit statistics does not fit: the bench programs' allocator is built without statistics. Allocation calls come from the bench's own count.
