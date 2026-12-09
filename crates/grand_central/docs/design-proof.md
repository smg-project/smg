# Grand Central: how the design is proven

Section 13 of [the design](design.md), on a page of its own: section 13 and its parts are below, and any other section number names a section that `design.md` holds or points to.

## 13. How it is proven

Rule 6 says classic is the reference.
Rule 7 says the proof is inside the crate.

A gateway may run a document that names a builder's own stages: the builder hands its stage table at the start, and the supplied document is checked against that table (section 12).
Such a document has no classic twin to be compared with: rule 6 speaks of the document that a set of routing flags means.
Its proof is a case of its own (rule 7).

### 13.1 Classic's recorded answers

A *sheet* is a file of recorded lines: for one set of workers and one request, the answer the classic code gave.
A *recorder* is an ignored test beside classic's own code that runs it and writes the sheet.
The sheets are in `crates/grand_central/tests/classic/sheets/`.
A crate test replays each line through the crate and compares.

On main: 24 sheets, 646 lines.

| | Sheets | Lines |
|---|---|---|
| replayed and passing | 23 | 641 |
| recorded, replayed by nothing (`constraint_decider`) | 1 | 5 |
| replayed through the engine (`InProcess`) | **10**, and 31 lines of `prefix_hash` | **227** |
| replayed lines held to an answer of the crate's own, not classic's | | 8 |

A replay of all twenty decision sheets through `InProcess` over worker objects is in work and not on main yet.
On main ten sheets and 31 lines of `prefix_hash` replay through it.
The ten are the three hard-demand sheets (`retry_wire`, `media_refs`, `context_window`; 28 lines), `sticky_rank` (8 lines), `encode_pair` (75 lines), `pair_named` (23 lines), `pair_sticky` (25 lines), `sticky_families` (14 lines), `ruled_turns` (8 lines) and `ruled_pair_turns` (15 lines).

The replay in work was run locally on 2026-11-22, on main (`096c0f5ea`), over the 408 lines that recorded a decision then.
They are 397 of the 564 lines that point 1 below counts today, and the 11 of a rank sheet that has left with its rule.
The engine answers 286 as classic recorded and 28 differently, and 94 cannot be asked yet.

Of the 94, 25 are declined because the request states a hard demand, 16 need a word a request cannot state, 52 are encode requests and 1 is refused at validation.
Runs with one input left off the worker objects (the requests in flight, the load reports, the status, the ring) lose lines, so the replay can fail.

Five things follow, and they are the first work of section 16.

1. **Only the three hard-demand sheets, `sticky_rank`, `encode_pair`, `pair_named`, `pair_sticky`, `sticky_families`, `ruled_turns`, `ruled_pair_turns` and 31 lines of `prefix_hash` (227 lines) go through the engine** in main's own tests.
   The other replays of a decision sheet call the decision function over hand-built candidates.

   Twenty sheets (564 lines) record a decision, and each has to replay through `InProcess` over worker objects.
   The other four (82 lines: `overload` 25, `pair_index` 31, `minimum_tokens` 18, `sticky_rank` 8) record an answer of the host.

   The engine reads the overload verdict that the host's load monitor wrote on the worker object.
   It is handed each prefill's partners with a pair's two lists.
   It names the rank a worker registered, never one of the ranks behind a worker that stands for all of them.
   In a host's own process those answers are classic's own code, which stays, so the 82 lines hold there with no replay.
   For the two rank sheets that rests on a rule of the gateway's change (section 9.2).

   On main `pair_index` replays through the pairing rule a controller derives its pair classes by (`PairClasses::derive`), `sticky_rank` replays over rank objects through `InProcess`, and `overload` (25 lines) replays as recorded through the worker crate's load monitor, built as a host builds it, where the worker is one object for all its ranks.
   Eleven of its lines answer differently where each rank is a worker object, by the one rule stage 4's line names (section 16).
   `minimum_tokens` (18 lines) replays as recorded through the rank cache of that load monitor, where the worker is one object for all its ranks or the object of its one rank.
   No test replays it through the engine's pick among rank objects, which stage 4's line counts (section 16).
2. **23 lines were held to the crate's own answer** (`minimum_tokens` 10, `overload` 6, `sticky_rank` 4, `prefix_hash` 2, `manual` 1).
   The 16 of `minimum_tokens` and `overload` were held by the old engine's store.
   The 6 of `overload` replay as classic recorded now, through the host's load monitor (point 1).
   The 10 of `minimum_tokens` replay as classic recorded now too, through that monitor's rank cache (point 1); three of them are rules of the scorer and the picker, which the engine shares where it picks among rank objects.
   The 4 of `sticky_rank` are held the same through `InProcess`, by the ring and the picker.
   The other three were the engine's.
   The 2 of `prefix_hash` differ from classic there too (a key folds whole blocks).
   One of them turns in the crate on a ring its caller lends (decision 3).
   The other measures which tokens are in a prompt's head, which is then the caller's recipe: it is proven at stage 3, by a gateway test of classic's own function.
   The 1 of `manual` replays as classic recorded now: a sessions rule runs on the two sides of a pair, each side by its own session and under its own cap.
   One answer under a cap differs from classic's, by decision 13 (section 15): the engine moves a prefill side's pin where the pair forms, and classic where it selects the prefill.

   Each of the 23 is made equal to classic or named as an accepted difference, and the rows above say where each stands.
   Two lines recorded since are held to the crate's answer too: one of `cache_aware` and one of `bucket`, each by the rule its module's entry states.
   With the 4 of `sticky_rank` and the 2 of `prefix_hash` they are the 8 of the table.
   The line of `bucket` is a worker that serves its model again behind a registration it missed: the engine lists it at once, and classic at the next registration.
3. **Four policies have no sheet over a healthy pool**: `random`, `passthrough`, `least_load` and `consistent_hashing`.
   Their only recorded lines are over pools in trouble.
   New recorders are decision 2.

4. **One limit on "as classic recorded".**
   A pair's refusal names its side in the engine's answer (`Shed::side`).
   The four pair sheets that hold a refusal have theirs compared by reason and by role, where classic names the role.

   They hold 54 recorded refusals on 27 lines, and all 54 agree on both: the pair's decision judges one list for its refusal, as classic's selection does (section 8.2).
   The wait at the prefill admission's bound is the replay's own word: the engine reads no bound, so the replay holds that admission's part behind the engine's pick, as a host does.

   The limit: the 12 ring lines of `all_vetoed` name their workers by the key's order on the engine's own ring.
   They prove the walk past a vetoed worker, not that a key lands on classic's worker (decision 3).
   With a ring its caller lends, the 12 answer as recorded over hand-built candidates (`the_classic_ring_rows_replay_on_a_ring_their_caller_lends`).
   That the lent ring is classic's own is proven at stage 3.
5. **Decision 3 (a) parts the `prefix_hash` sheet in two.**
   31 of its 47 lines say where their requests stand on a ring: 30 list their workers in a request's ring order and one has nothing to hash.
   They replay on a ring their caller lends and hold their recorded answers, the held ten-token line among them.
   That replay calls the decision function over hand-built candidates.
   Through `InProcess::place` over worker objects, with the ring lent and no place stated, the 31 hold their recorded answers too: the engine cuts each request into its heads and the line's ring answers for each (`the_classic_prefix_hash_rows_replay_through_the_one_call_with_no_place_stated`).
   The other 16 measure which tokens are in a prompt's key (15 lines) or how 2,000 prompts spread over eight workers (1 line); the second held line is one of the 15.

   With a lent ring a request's place is the host's to state, so these 16 test the host's recipe.
   In the crate they stay on the crate's own ring with its own hashes, which a caller that lends no ring still runs: 15 hold classic's shares, as on main, and one is held apart.

   A gateway runs that ring for some requests, among them a shadow profile whose live profile reads the ring too, at another place: such a shadow is lent no ring (`Engine::unlent`).
   A single binding's shadow beside a live profile that reads no ring is lent it, and stated its own place.
   So is a pair side's shadow where neither live side reads a ring: two that cut a request by two head rules are each stated the places of their own heads.

   Classic's key recipe and its ring lookup are functions that classic and the lender both call (`PrefixHashPolicy::ring_key` and `HashRing::walk_from` in `model_gateway/src/policies/`), and gateway tests place the policy's own requests through classic and through the engine, worker for worker (`model_gateway/tests/unit/routers/common/placement/tests.rs`) **[built]**.
   A gateway test that puts all 47 lines through both is not written **[planned]**.

Hosted CI's first test line of the crate enables the feature `client`.
It takes `controller`, which takes the feature the engine is behind, so that line runs the engine's own tests.
Decision 11 says how this was closed.

### 13.2 Speed

Classic's cost is counted in the gateway's decision bench: instructions for one decision, for each classic policy at 8, 64 and 512 workers.
That count is the mark the engine has to meet.

The crate's bench of the engine over worker objects is `crates/grand_central/benches/in_process.rs` **[built]**: a cell is one document over a host's worker lists, with the request its callers make.
Every change to a policy shows its cell before and after, with classic's count beside it ([Benchmarks and regression gates](benchmarks.md#run-a-benchmark) says how a cell is run).

### 13.3 On a cluster

The engine has run beside classic on a cluster twice: 72 engines, 1,024 clients, single requests in conversations of several turns.
"Same worker" is the share of a conversation's next turns that went to the worker of the turn before.
A controller has run on a cluster too, with gateways under it and over mock workers: the last part of this section.

**Through the gateway's option, 2026-11-23.**
One gateway ran with `--grand-central` off and with it on (section 9.3), over the same fleet.
With the option on, the engine ran the document that the routing flags mean.
For `cache_aware` on the earlier head the flags themselves made it.
For the other rows it was supplied as a file: the document the earlier head's gateway prints for those flags, with its profile renamed.
Two builds of the change that brought the engine back were run, both before it merged: an earlier head, and the head that merged as `4da61bd83`.
A run measures 480 seconds behind a warm-up of 120, with no bursts.
No request failed.
A cell is the mean of its side's runs.

| Policy | Build | Runs a side | Who decided | Requests a second | First token p50 / p95 / p99 ms | Same worker |
|---|---|---|---|---|---|---|
| `power_of_two` | earlier head | 3 | classic | 302.15 | 397.02 / 661.99 / 803.00 | 0.0157 |
| `power_of_two` | earlier head | 3 | engine | 302.19 | 397.66 / 662.58 / 802.89 | 0.0157 |
| `least_load` | earlier head | 2 | classic | 301.80 | 363.17 / 573.02 / 678.75 | 0.0160 |
| `least_load` | earlier head | 2 | engine | 302.46 | 364.60 / 577.24 / 688.19 | 0.0163 |
| `cache_aware` | earlier head | 2 | classic | 420.03 | 207.15 / 420.97 / 522.69 | 0.9963 |
| `cache_aware` | earlier head | 2 | engine | 419.55 | 207.93 / 424.22 / 528.68 | 0.9964 |
| `cache_aware` | merged head | 2 | classic | 420.28 | 207.18 / 423.07 / 525.23 | 0.9965 |
| `cache_aware` | merged head | 2 | engine | 419.43 | 208.10 / 422.53 / 527.16 | 0.9965 |

A difference is told apart here when it is larger than each side's spread: the largest of a side's runs less its smallest.
The spreads stand in parentheses, classic's first.
With two runs a side, told apart means seen twice, not proven.

- `power_of_two`: not told apart on any measure of the table.

- `cache_aware` on the merged head: not told apart on any measure.
  The engine served 0.85 requests a second fewer, inside classic's own spread (1.44 and 0.42).

- `cache_aware` on the earlier head: the engine served 0.48 requests a second fewer (0.11 %; 0.38 and 0.10), and its p99 was 6.0 ms later (1.15 %; 2.67 and 5.26).
  Its p50 and p95 are not told apart.

- `least_load`: the first token is later with the engine, by 1.4 ms at p50 (0.39 %; 0.84 and 0.24), 4.2 ms at p95 (0.74 %; 1.44 and 0.58) and 9.4 ms at p99 (1.39 %; 5.47 and 1.13).
  The requests a second are not told apart.

One measured run of the earlier head is left out of the table.
Under a supplied `cache_aware` document that head applied no cache event: 397.97 requests a second, same worker 0.8942.
The merged head applies them, as its rows show.

Those runs held no pair, no encode request, no bursts, no other policy and no controller.

**Through the earlier integration, 2026-11-22.**
One run for each line, through the gateway integration that stage 0 took out.
It showed the faults of the engine's own record of sent prefixes (section 4.5), under a document whose prefix stage reads that record alone.
The two-tree lines ran on a build 32 commits later than the others, so their speed is not proven to be the record's alone.

| Load | Who decided | First token p50 / p95 ms | Same worker |
|---|---|---|---|
| steady | classic, by cache events | 207.95 / 423.78 | 0.9960 |
| steady | engine, by its own record | 240.55 / 532.34 | 0.8944 |
| steady | engine, record as two trees (a closed draft) | 206.41 / 420.10 | 0.9979 |
| bursts | classic, by cache events | 480.34 / 848.99 | 0.9982 |
| bursts | engine, by its own record | 834.53 / 1497.56 | 0.5150 |
| bursts | engine, record as two trees (a closed draft) | 482.12 / 853.12 | 0.9988 |
| steady, the record beside cache events (a 90-second look) | engine, by its own record | 359.44 / 578.56 | 0.0647 |
| steady, the record beside cache events | engine, record as two trees (a closed draft) | 208.81 / 424.85 | 0.9970 |

In the steady run with the old record, 12,050 of 12,936 next turns moved where the earlier prompt was 14,000 tokens or more, and 1,881 of 139,710 where the later prompt was under 13,000.
Classic ran with cache events in every line; its own token tree was not run on the cluster.

The two-tree record costs memory: the gateway held 380 to 839 MiB in the steady run with it, against 282 to 476 MiB with the old record, and 283 to 707 MiB against 250 to 425 MiB under bursts.
It is bounded by the tree's size bound and the time between two eviction passes.

**Under a controller.**
One controller ran with one gateway under it, and with three where a line says so, over mock workers: no time below is a model's.
Two builds of main ran: `39b1c1f16` for the limit of 240 requests a minute, `46bd3ac71` for the rest.
Each result is one run, counted over a measured window after a warm-up.

One tenant flooded a limit of 240 requests a minute by tenant, while three other tenants each asked 119 to 136 a minute.

- One gateway, `enforce`: the flooding tenant got 240 answers in each of four whole minutes.
  Each of its 1,511 refusals in those minutes was a 429 under `policy_rate_limit_exceeded` with a `Retry-After` of 1 second, and no other tenant was refused.
  Between the controller's first and last read of those minutes, 239 seconds apart, its counters moved by 2,384 passed and 1,501 refused.
  The clients' rows of the same seconds count the same.
- One gateway, `count-only`: nobody was refused, the flooding tenant got 1,298.2 answers a minute, and the controller counted 4,214 requests under `would-refuse`.
- Three gateways, `enforce`: the tenant got 240 answers across the three in each of three whole minutes: one limit for all three, not one each.
  With a `share` of 0.333 written it got 240, 241 and 240: the controller's count reads no `share`.
- Three gateways, `enforce`, the `share` of 0.333, and the controller's pod deleted under the load: every answer of the run was a 200 or the limit's 429.
  Each gateway decided by its own engine for 18 to 19 seconds, and its own counter passed 143 to 148 requests and refused 13 to 15.
  The tenant got 653 answers in the whole minute of the change, against 240 in the minute before it and 239 and 241 in the two after it.
  Three counters passed its requests in that minute: the old controller's, then the gateways' own, then the new controller's, and a counter starts full.
- A limit of 60 requests a minute, one client: 60 answers in each of two whole minutes.
  Each of its 118 refusals carried a `Retry-After` of 1 second, and each of the 118 requests it sent after that wait was answered.
- A limit of 120,000 tokens a minute, eight clients that each asked 2,000 prompt tokens a request: 45 and 47 answers in two whole minutes, and 952 refusals.
  That is fewer than the 60 a minute that 2,000 tokens a request would give: the run kept no token count, so what a request was charged was not read.

A hold ran over six mock workers that each ran eight requests at a time; the controller read their load every ten seconds.
One admission held the bands below 0 at a capacity of 8 a worker, over the workers' running and queued requests and the controller's own sends.
Its one queue's longest wait (`timeout_ms`) was 60 seconds, the queue's `size` 500 requests, and its `Retry-After` 10 to 30 seconds.
A bulk tenant in band -100 sent from 48 clients with no pause between requests.
An interactive tenant in band 0 sent from 16 clients, 15 with three gateways, that paused one to three seconds.

| The hold | Bulk answers a minute | Bulk refusals | Interactive first token p50 / p95 ms |
|---|---|---|---|
| `count-only` | 1,087.0 | 0 | 432.04 / 2,323.77 |
| `enforce` | 286.7 | 0 | 26.83 / 948.34 |
| `enforce`, three gateways | 285.0 | 0 | 27.22 / 886.39 |
| `enforce`, the controller's pod deleted under the load | 258.8 | 4 | 26.87 / 623.53 |

- Under `count-only` the controller refused nobody and counted 2,156 requests under `would-hold`, every one in band -100.
- Under `enforce` the controller held every bulk request of the window on a ticket: 860 held, none passed at once, and nobody refused.
  Each of the 813 tickets that ended in the window ended by its turn.
  A ticket waited 8.09 seconds on average, the waits' sum over the tickets' count, and the bulk tenant's first token came at 8,164.09 ms p50.
- Three gateways shared one hold: each gateway's bulk requests were answered 94 to 96 times in every whole minute.
- A longest wait of 2 seconds, the bulk tenant alone: a wait that ran out was refused at the longest wait and not before.
  The run's 223 refusals were each a 429 under `policy_hold_timeout` after 2,003 to 2,028 ms, with a `Retry-After` of 10 to 30 seconds.
- A queue's `size` of 4, the bulk tenant alone: a full hold refused at once.
  The run's 216 refusals were each a 429 under `policy_hold_full` with a `Retry-After` of 10 to 30 seconds.
  A refusal of the measured window took 2.2 ms at p50, and the controller never held more than 4 tickets.
- The controller's pod deleted under the load: the gateway decided by its own engine from 2.2 to 15.2 seconds after the delete, and under the controller again at 16.2 seconds.
  It placed no bulk request by itself in that gap: its own metrics count 48 requests held on tickets of its own.
  In each of the 14 seconds in which its own engine decided, the requests that began were the interactive tenant's alone.
  All 126 interactive requests of the gap were answered.
  Of the 48 bulk requests in flight or waiting at the delete, 44 were answered and 4 got the 429 under `policy_hold_timeout` at the longest wait of 60 seconds.
  Each of the 4 was answered at its next try.

In each run above but the two that deleted the controller's pod, the controller decided every selection of the measured window.

With no admission, a load tool sent requests for a prefill-decode pair to three gateways under the one controller, at a fixed rate.
At 63,999 requests a second across the three, no request failed.
The three gateways' `smg_router_request_duration_seconds` read 0.65 to 0.76 ms at p50 and 1.09 to 1.26 ms at p99.
That series times a request in a gateway's pair router, from before its placement to its answer, with the ask of the controller and both mock workers' answers in it.
The controller used 1.11 cores.
The gateways' own engines decided 646 of the window's 4,060,620 selections; in a run of the same step before it, 4,480 of 4,223,976.
The controller's `smg_grand_central_decide_busy_total` and `smg_grand_central_decide_budget_outlasted_total` stayed at 0 through both runs, and a gateway keeps no count of why it decided by itself.
The runs give no cause for those selections.

A limit by tenant of 1,000,000 requests a minute, over 1,024 tenants, was compared with no limit.
Each side ran two steps at 31,998 requests a second, and no request failed.
Each cell below holds the two steps.
The CPU and the bytes are a request's, with the controller's idle use taken off; the bytes are what its network interfaces received and sent.

| The controller | CPU a request, ms | Resident memory, MiB | Bytes received a request | Bytes sent a request |
|---|---|---|---|---|
| With no limit | 0.0199, 0.0197 | 49.6, 49.9 | 316.6, 320.93 | 226.33, 226.3 |
| With the limit | 0.0203, 0.0201 | 50.5, 50.2 | 329.77, 333.65 | 228.59, 229.26 |
