# The built-in stages

A profile of a policy spec names its stages: some filters, some scorers and one picker.
This page lists every stage of the stock catalog, with its rule, its parameters and their defaults.

[The reference tables](reference-tables.md) have the short tables.
The [policy spec's page](policy-spec.md) shows where a profile names its stages.

## Filters

A *hard* filter may drop every worker.
A *soft* filter steps aside when it would drop the last ones.

<!-- filters: begin -->
| Name | Kind | What it reads | What it keeps |
|---|---|---|---|
| `healthy` | Hard | The ready, draining, breaker and stall flags, and the asking host's veto mask. | Ready workers clear of those vetoes. |
| `not-overloaded` | Hard | The worker's overload verdict and the host's overload lift. | Workers that are not overloaded, and every worker under the host's lift. |
| `has-capacity` | Hard | The same verdict and the host's prefill slot. | Workers that pass `not-overloaded` and have a slot where required. |
| `has-room` | Soft | Written bare, the host's bit for a room in the decode running window. Written with a rule, the values the rule names. | Workers with room. |
| `not-tried` | Soft | Earlier attempts and the host's exclusions. | Workers outside both lists, while any remain. |
<!-- filters: end -->

No filter takes a parameter under its bare name.
`has-room` can be written with a rule.
`has-capacity` can be written with `limits`, `refuse_when_all_overloaded`, and `refusal`.

### When every worker is overloaded

- Where `has-capacity` or `not-overloaded` refuses every usable worker on overload alone, the profile's own scorers and picker choose among those workers.
- A pair checks each side separately.
  Even when every prefill is overloaded, the decode profile keeps its overload check if any eligible partner of the chosen prefill passes.
- Under a steering policy with `has-capacity`, admission waits if every compatible prefill is overloaded and out of slots.
  The prefill picker takes no turn while the request waits.
- With `refuse_when_all_overloaded: true` on `has-capacity`, the request is refused instead: 503 (or `refusal.status`) `worker_overload_protection_shed`, with `Retry-After` and any `refusal.headers` of the refusing profile.
- The binding's older `overload.shed_when_all_vetoed: true` refuses the same way.
  A profile that writes `false` conflicts with that setting.
- The binding's own profiles, its canary and every profile a request can name share one rule.
  A bare `has-capacity` inherits the rule, so one `true` makes the binding refuse.
  Conflicting explicit values fail validation.
- A [compare profile](policy-spec.md#a-compare-profile) uses the rule it would have if promoted.
  Its setting never changes the live decision.
  A former profile can still be an override if another binding keeps it.
  An audit uses the overrides in the audited revision.
- A request a sessions rule pins or places, or under a `manual` picker, goes to the worker with the fewest requests in flight, and the pick pins no key.
- A profile that lists neither filter does no overload steering or refusal.

### `not-overloaded`

- If the binding's admission lists [load limits](admission.md#the-load-limits) for a role, any closed limit makes that worker overloaded.
  Other roles use the worker's overload flag.

- For that flag, registered thresholds override the program defaults of 8 queued requests and 0.8 active KV usage.

- A worker of the `external` runtime takes no default when it registers.
  A standalone controller judges it by its registration's thresholds alone.

- The binding's `overload` block switches that default on or off.

- [Overload](policy-spec.md#overload) has the rules for each host.

### The host's two bits

`has-capacity` and the bare `has-room` each read a bit the host sets.

- The room `has-room` asks about is a free one, or the room the request holds there already.

- A row the store builds reads both bits open.

- For capacity, the host that asks gates it at its own commit.

- On a pair's prefill side, a shed under `has-capacity` says a wait for room.
  Where the side's own run sheds, a picker's decline aside, it is named for a prefill with an open partner that stands but for its limit.

- It is named too where every prefill the pair's default may take is at its limit, under a profile that lists it as a hard filter.

- Behind the pair's default and its question of saturation, where no prefill at the request's places stands but for the limit, the side's stage is read with it set aside.

- The limit's place on that side changes no answer there, under filters whose word on a row does not turn on how often they are asked.

### `has-room` with a rule

`has-room` takes a rule the spec writes:

```yaml
apiVersion: smg.policy/v1
profiles:
  default:
    filter:
      - healthy
      - has-room:
          used: { load.resident_tokens: 1, sent.tokens: 1, request.prompt_tokens: 1 }
          capacity_per_worker: 200000
          headroom: 0.05
    score: [least-load]
    pick: best
```

- A worker has room where `used <= (1 - headroom) * capacity_per_worker`.

- `used` adds each named value times its coefficient, in the document's units.

- Before its engine's first snapshot, a gRPC worker can report waiting tokens with no count of requests.
  A token sent in the 20 ms before such a report arrived can be in both `load.waiting_uncached_tokens` and `sent.tokens`.

- `has-room` counts that token once, at the larger coefficient, if the worker says that it has exactly one rank and both coefficients are above zero.
  For any other worker it counts twice.

- It also counts twice where the profile sets no `sent_report_delay_ms` and the token was counted ahead of its send.
  The report can come before the worker has the request.

- That is a pair's decode, from the decision that issues it.
  Under a controller without load limits it is also a `single` request, from its issue.

- Such a token counts twice until a report sampled after it was counted, even if the worker has the request already.

- The names are the ones `least-cost` reads, and two of the request's own.

- `request.prompt_tokens` is the request's size: its token count, and for a request of text alone its bytes over four.

- `request.max_output_tokens` is the most tokens the request's answer may hold.

- Under a capacity that is a number, `used` names at least one field or signal of the worker.
  The request's own values alone are refused there: every worker would read the same sum.

- A worker that lacks a named value has no room: one with no report under a `load.` name, or one whose report does not count its resident tokens.

- The filter stays soft.
  Where no worker has room, every worker stands, and the filter sheds nothing.

- A `sent.` name reads the profile's count of sends, so the profile may set `sent_ttl_ms`.

- `capacity_per_worker` is a number above zero, or a declared signal written `signal.<name>`.

- A worker whose capacity reads zero or less has no room, and so has one whose capacity has no fresh value.

- `headroom` is from 0 to under 1, and zero where the rule leaves it out.

- An empty map is refused by the part it lacks.

- A null under the name is refused with both forms named: a rule with `used` and `capacity_per_worker`, or the bare name, which reads the host's bit.
  That holds whichever reader takes the document.

- A profile that names the rule is asked a filter at a time.
  The bare name still folds into the one test of a row.

## Scorers

Every scorer takes a `weight`: a finite number above zero, 1 by default.
The weights' sum and its reciprocal must be finite.
A fraction's range includes its ends unless its line says otherwise.

<!-- scorers: begin -->
| Name | What it reads | What it favors |
|---|---|---|
| `least-load` | Load reports, requests in flight, and the sends that no report shows yet. | The shortest estimated wait. |
| `least-requests` | Requests in flight. | The lowest count. |
| `fewest-sessions` | Each worker's count of active sessions. | The fewest keys with requests in flight. |
| `session-affinity` | The session table's pins for a single-plan request's key, or a host-set session hit. | The preferred pin, or the failover pin when no preferred survivor remains: it scores 1 and the others 0. |
| `prefix-affinity` | The matched prefix depth and the request's size, with requests in flight, optionally active KV usage or backend backlog. Under a temperature, the request's seed. | The deepest holders that meet its spill and pressure rules. Under a temperature, the holders of a match drawn by depth. |
| `kv-pressure` | Nothing of its own: its score is flat. | No worker. It sets the gate that `prefix-affinity` and `warmup-slice` read. |
| `warmup-slice` | A worker's admission age, its cache's growth and size, the prefix depth and requests in flight. | Young or thin workers, for a share of the misses. Some single requests warm nobody: see [below](#warmup-slice). |
| `bucket` | The prefill prompt's size and the tokens booked on each worker. | The owner of the prompt's size range, or a usable owner near it. |
| `consistent-hash` | The routing key, or a prefix key where the stage sets one. | The key's owner on a ring, then its successors. |
| `resident-work` | Reported resident context, requests, the host's counts and the sends no report shows yet. | The lowest total work. |
| `least-cost` | The fields its `terms` name. | Workers within the cost margin of the least weighted sum. |
<!-- scorers: end -->

`least-requests`, `fewest-sessions` and `session-affinity` take a weight and nothing else.

### A request that states a route's rule

A host can state a rule with a request: which workers the request may be sent to.
Seven scorers compare a worker with the others they are handed.
`prefix-affinity` and `consistent-hash` (under `bounded_load`) read the mean requests in flight, and `warmup-slice` reads the fewest requests in flight.

`least-load`, `resident-work` and `least-cost` cost a worker with no report over the least cost among the workers that report.
`least-cost` does so where its `unreported` says `over-least`, and it ties the workers within its `margin` of the least cost.
`session-affinity` scores the failover pin only when no preferred survivor remains among the workers handed.

Under a profile that holds one of them, a single request that states a rule is decided among the workers the rule takes.
So the mean, and the least cost, count no worker the request cannot be sent to.
The `cache_aware`, `least_load`, `power_of_two` and `prefix_hash` presets are such profiles.
The engine asks the rule of every worker of the list first.
It does so in a host's own process: a served controller is sent no rule, and decides over the whole list.

The `power_of_two` preset spares a first attempt that states no demand and no budget that cost, over sixteen workers or more.
Its two workers are drawn among the ones the rule takes: the rule is asked of each worker a draw lands on, and of no other.
Where it takes too few workers for two draws to hold, or under load limits, it is asked of the list as above.
So it is over a list that holds a worker of several ranks, and under a spec that names another kind of single place beside such a profile.

A rule that takes few workers runs its draws out often.
So behind draws that did not hold, the list's next requests under a rule try no draw: one, then three, seven and fifteen, until a draw holds again.
A list of 64 workers or more waits later and for fewer requests, and one of 4,096 or more does not wait.

Another rule's draw that holds ends that wait.
So a list keeps, for a while, that a rule taking few of its workers sent it a request.
A request under a rule then has the rule asked of two workers drawn at random ahead of its draw, and of a third where the two differ.
Where the rule refuses most of them, no draw is tried: the rule is asked of the list at once.
So on a list whose requests state two rules, the one that takes few workers pays those calls and not a draw at each request.

A pair and an encode request that state a rule are decided so too, where such a scorer may order a side of the pair.
The engine asks the rule of every prefill and of every decode first, and each list is decided among the workers the rule takes of it.
`bucket` holds a pair the same way by its prefills: its balance test reads the most and the least booked tokens over the prefills the rule takes.

Under `power-of-two` or `power-of-two-count-first`, the pickers that draw two workers, a pair's rule is asked of the pick instead.
The two are drawn among every worker the filters keep, so one of them can be a worker the rule refuses.

### `least-load`

- The wait is estimated from queued and running token work, the drain rate and active KV pressure.

- With no reports the scorer uses the counts of requests in flight.

- A report can state running prefill work across every rank (`estimated_running_prefill_tokens`), or a single-rank pushed report can state whole unread prompts (`prefill_pending_tokens`).
  An engine's queue leaves out the prompts that it is reading; these figures do not.

- On a `single` or `prefill` worker, `estimated_running_prefill_tokens` adds reported `waiting_uncached_tokens` across ranks (requiring `waiting_uncached_tokens` for additive queue pricing), whereas `prefill_pending_tokens` already covers queued prompts.
  If an idle single-rank pushed report states zero running tokens alongside positive `prefill_pending_tokens`, the pending count stands.

- Work is the largest of that unread total, the queue's tokens, and sends up to the arrival window.
  Sends after that window add on top, as do sends counted ahead of dispatch unless the profile sets a report delay.

- Workers are compared by it only if each reporting worker in the pool states it, or if both do when a draw or pass keeps two.
  Otherwise all of them are priced as if none stated it.

- To that work each running and unaccounted local request adds a quarter of `mean_prefill_tokens` on `single` workers.
  On `prefill` workers only unaccounted local requests add `mean_prefill_tokens`, since the unread total covers running prefill work.

- `prefill_pending_tokens` counts whole prompts, their cached part too, so no other stage reads these unread figures.
  To score by the queue's tokens alone, use `least-cost` over `load.waiting_uncached_tokens`.

- It reads its sends from the profile's tally of sends.
  `StageBuild::dispatch_credit` hands a registered scorer that tally, and the `sent.` terms of `least-cost` read it.
  So a profile records each send once.

- The profile's `sent_ttl_ms` ends a send for this scorer too.

- A send that states no size counts at `mean_prefill_tokens`.

- A worker with exactly one rank can [estimate its waiting tokens](#has-room-with-a-rule) before its engine's first snapshot.
  A token that both the estimate and a send hold counts once, by the rule of `has-room`.

- It counts twice while the tally holds a send of no stated size to the worker.

| Parameter | Default | Bound |
|---|---|---|
| `kv_pressure_weight` | 0.15 | Finite, zero or above. |
| `mean_prefill_tokens` | 1024 | Above zero. |
| `default_throughput` | 2000 tokens a second | Finite, above zero. |

`default_throughput` is always used for `single` and `decode` workers, whose reports do not contribute to the peer mean.
Other roles without a live rate drain at the eligible compared peers' mean rate, falling back to `default_throughput` when none reports one.
On `single` workers, each reported running request, and each in-flight request when unreported beside reporting peers, counts at a quarter of `mean_prefill_tokens`.
Queued requests of unknown size, unsized sends and the other roles count all of `mean_prefill_tokens`.
So do unaccounted in-flight requests where the workers are not compared by their unread prompts.

When active KV pricing is enabled for a decode pool, unaccounted decode requests count at the compared decoders' mean active KV per request, floored at `mean_prefill_tokens`.
That mean uses only clean samples (`local <= reported`) when any exist, and falls back to `reported.max(local)` across reporting decoders otherwise.
Under `power_of_two` forms that draw two workers (`LeastRequests` uses `count-first` instead), the mean covers only those two decoders.
Excess active KV already allocated for pre-enqueue transfers is absorbed before charging them, keeping `mean_prefill_tokens` as the floor.

### `prefix-affinity`

- A hit the index names counts at any depth.

- A predicted hit must exceed `threshold`.
  One that the engine's record cuts at `view.max_block_hashes` blocks counts as the whole of a longer prompt, since nothing says where it ends.
  Under a small setting, long prompts that share only their instructions then follow each other.

- For a request decided inside a tree the host lends, the stage reads the match's own share: the match's tokens or UTF-8 bytes over the request's.

- Where that share is over `threshold`, every worker the match names is a holder, though the match is under one block.

The cache-aware scorer sequence (`prefix-affinity`, `kv-pressure`, `least-load`, with or without `warmup-slice` ahead of it) also lets an eligible idle peer take a hit.
A holder with no gateway-local requests in flight yields only when its complete backend report shows more waiting uncached tokens than both the retained prefix's token price and 1,024 tokens.
The peer must have no local requests and no backend running or queued requests, according to its complete report.
Missing or partial reports do not trigger this rule.
Other scorer sequences do not opt into this rule by reading load reports for another purpose.

Under a `decay` above zero a holder's backlog takes from its match:

- A holder stands at `match / (1 + decay * x)`.
  `x` is its waiting uncached tokens above the least among the holders that report, in blocks, over the request's blocks.

- The holders of the highest standing lead, each within the spill rule at the price of its own match.

- A holder with no report is not decayed and sets no floor.
  Where no holder reports, nobody is decayed.

- A report of a queue's depth alone reads as no backlog, as in the classic policy: that holder sets the floor.

- The workers a tree's match names stand at 1 each before the decay.

- A backlog is read in 32 bits, from the row's report.
  The classic policy holds it in 64 and reads its monitor's last snapshot.

- A decay weighs every holder, as the classic policy decays each one.
  Over a sampled pool, a request that at most the sample of workers hold is decided over the sample and those holders.
  One that more hold reads the whole pool.

Under a `temperature` above zero the stage draws which match leads, among the workers that hold a part of the prefix:

- A holder weighs `exp((held - deepest) / (spread * temperature))`.
  `held` is the depth the stage ranks the holder by.
  `spread` is the deepest match less the shallowest.

- So a deepest holder weighs 1 and a shallowest `exp(-1 / temperature)`.
  A worker that holds nothing is never drawn.

- The holder drawn names its match.
  Every holder of that match leads, within the spill rule, and the profile's load scorer orders them.

- Holders of one match are one group, so nothing is drawn.
  Nothing is drawn either where nobody holds the prefix.
  The KV limits apply after the draw.

- The draw reads the request's seed and the holder's id, so a decision replays.

- The draw weighs every holder, as the classic policy reads each one under a temperature.
  Over a sampled pool, a request that at most the sample of workers hold is decided over the sample and those holders.
  One that more hold reads the whole pool.

- Under a `decay`, `held` is the decayed match.

Under an `accounting_ttl_ms` above zero a request the profile sent names its worker before the engine reports its blocks:

- The engine's record of sent prefixes names the worker a prefix was sent to, for that many milliseconds after its last send.
  Each send arms the time again.

- The engine reads the time under a `tree` index, for a model whose index of cache events holds a block, on a request hashed by token blocks.

- Under a `hash` index, for a model with no such block, and on a request hashed by its text, the record names as with no time.

- On a pair plan each side reads under its own profile's time.

- A stage whose `source` is `merged` reads the time.
  Under another source the stage is the one with no time.

- For a stage that reads a time, a depth the record states counts at any share of the request, as a hit of the index does.
  Past the index's own depth it takes no decay, and its worker sets no floor.

- Such a stage is handed every holder.
  Its profile keeps its sample, and a request is named each worker the index or the record names.
  Under its accounting time the classic policy reads a sample of 16 beside the holders, over more than 32 workers with cache events.

- One time names a block's whole group.
  A worker sent the block long before is named beside the one sent it now.

- Where the deepest block a worker was sent is older than the time, the record names nobody on the request, though a shallower block is newer.

- The record keys every block.
  The classic policy keys a dispatch at its first block, at every doubling and at its end, so the record can state a deeper match between two of those.

Under `spill.uncached_credit: true` a send to a worker that holds the request's head counts the prompt left to prefill:

- The profile's tally of sends counts the send at its tokens less the tokens its decision says the worker holds.

- The count is never under the mean prefill of the profile's `least-load`, or that parameter's default where the profile has none.
  It is never over the whole prompt.

- A decode's send, a send that states no size and a send whose decision states no holding count whole.

- Every reader of the tally reads the remainder: `least-load`, the `sent.` terms of `least-cost` and of `has-room`, and a stage that a host [registers](extending.md#register-a-rust-stage).
  `resident-work` keeps a tally of its own, which counts each send whole.

- Two profiles that differ in the word, or in that mean prefill, keep two tallies.

- The decision states what the worker holds as a share of the request's blocks.
  The classic policy subtracts the held tokens themselves.

- The classic policy credits a remainder to a pick among the deepest holders its gate keeps, and the whole prompt to any other pick.
  The engine credits by what the picked worker holds, whichever way it was picked.

- A host that tells the engine a dispatch itself states no holding.
  Each send counts whole there.

- Beside a hash index a single request is decided inside a placement map its host lends.
  Its pick of a worker the request's head names states the head in tokens, for the tally alone.
  Any other pick there states nothing and counts whole.

- The classic policy credits a holder of its map the boundary it holds.
  It observes no match ratio under a hash index, and a host observes none from a map's head.

- A profile with no reader of the tally keeps none.
  The word validates there and does nothing.

- A served controller files what its pick states on the lease's record, under a document that credits.
  The dispatch it tells later counts the remainder by that statement.
  A lease issued under a document that credits nothing counts whole.

The classic `cache_aware` policy decays by the same rule under `--overlap-decay` and draws by the same rule under `--selection-temperature`.
It books a dispatch for `--selection-accounting-ttl-ms` beside its index of cache events, and credits a pick on a holder with its remainder under `--balance-uncached-credit`.
The gateway's settings write the four flags here.
Beside `--cache-index hash` they leave the decay out: the classic hash decision reads none.
The classic policy draws from a generator of its thread, so its picks do not replay.

| Parameter | Default | Bound or values |
|---|---|---|
| `threshold` | 0.3 | 0 to 1. |
| `decay` | 0: no decay | Finite, 0 or above. |
| `temperature` | 0: no draw | Finite, 0 or above. |
| `source` | `merged` | `index` reads cache events alone. `predictor` reads sent prefixes alone. |
| `accounting_ttl_ms` | 0: no time | 0 to 18,446,744,073,709,551,615 milliseconds. The engine reads 1,073,741,823 at most, about 12.4 days. |
| `proportional` | `false` | `true` scores non-leading holders proportionally by match ratio, or decayed standing ratio under `decay`, under their own spill margin. Refused when `temperature` is above zero. |
| `spill.abs` | 64 requests | 0 to 4,294,967,295. |
| `spill.rel` | 1.5 | Finite, 1 or above. |
| `spill.prefix_margin_tokens` | 0 | 0 to 4,294,967,295. |
| `spill.uncached_credit` | `false` | `true` counts a send to a holder at the prompt left to prefill. |

### `kv-pressure`

- The affinity stages judge each worker by the active KV occupancy it reports.
  It is past `ceiling` when its own is above that, and past `spread` when it is more than `spread` above the coldest worker's.

- Where a worker that holds the prefix and has the highest score for a request is past a limit, `prefix-affinity` scores every worker alike, so load decides.
  Any other request is scored as if the limits were off.

- `warmup-slice` passes over a worker past a limit: it neither warms, nor counts as a holder, nor as the least loaded.

- The classic policy stops both for the whole pool where one worker is past a limit.
  [Decision 20](design-decisions.md#decision-20-the-requests-that-the-kv-limits-leave-to-load) keeps that difference.

- Each limit at 1 or above is off.

- A profile has one gate: its `kv-pressure` entries write the same limits, or the document is refused.
  Limits that are off count as the same.

| Parameter | Default | Bound |
|---|---|---|
| `spread` | 1 | Finite, above zero. |
| `ceiling` | 1 | Finite, above zero. |

### `warmup-slice`

- The slice gives young or thin workers a share of the misses.

- A request that gives no token ids takes no turn: one hashed by its text, or one that states no prompt.
  The slice takes no miss for it and diverts no hit.
  The classic policy warms on its road of cache events alone.

- Nobody warms while the model's index of cache events holds no block: not at a single request, and not on a pair's side.

- A pair's side warms nobody either while the index holds no block for its own workers, though it holds blocks for the other side's.
  The classic policy slices a miss to a young worker there.

- Under a `tree` index a single request warms nobody either where `prefix-affinity` reads sent prefixes alone (`source: predictor`) and no other stage reads the index's holders.
  The slice takes no miss there and diverts no hit.

- A pair's side still warms under such an index.
  So does a profile with a plugin's stage, or with warm-up stages that rule differently.

- It can divert shallow hits to refill a thin cache.

- It favors a warming worker on a miss only while no eligible peer has fewer requests in flight.
  The classic policy holds a warming worker to the spill gate instead.

| Parameter | Default | Meaning |
|---|---|---|
| `secs` | 60 | The age rule. Zero switches it off. |
| `share` | 0.25 | The share of eligible misses, 0 to 1. |
| `blocks` | 1024 | The growth rule. |
| `thin_ratio` | 0.5 | A share of the median index size, 0 to 1. Zero switches the thin-cache rule off. |
| `divert_every` | 8 | At most one hit in this many is diverted to a thin worker. Zero switches the diversion off. |
| `miss_share` | 0.3 | The overlap treated as a miss, 0 to 1. |

### `bucket`

- The scorer spills to the least booked worker when both spread thresholds are crossed.

- At a phase other than prefill every worker ties.
  A non-prefill binding or side that can run `bucket`, including via `override: allowed`, warns once at start and under [`--check-policy-spec`](run-in-the-gateway.md#check-the-file-before-a-start).

- The standalone controller serves this stage: it reports each lease's issue and dispatch to it.

- A worker that an update takes off a model keeps its place and its size range under that model.
  Its sizes go to the worker below it meanwhile, else to the one above.
  When it serves the model again, it takes its range back and no other range moves.

- The next worker that registers, of any model or role, settles the kept places at each model's next prefill request.
  A worker that is back by then keeps its place, and any other loses it: the sizes are split evenly among the workers left.

- A model whose last worker left keeps its booked sizes, and its next workers' ranges are cut from them.

| Parameter | Default | Bound |
|---|---|---|
| `abs_threshold` | 64 tokens | 0 to 4,294,967,295. |
| `rel_threshold` | 1.5 | Finite, 1 or above. |
| `adjust_interval_s` | 5 | Above zero. The booking window and the adjustment cadence. |

**Limits.**
The stage keeps the booked sizes of at most 64 models that have no worker.
Each of them keeps its window of bookings, so 64 such windows may stand.
Past that, the model that lost its workers first starts again from an even split.

**Differences from the gateway's built-in `bucket`.**
A worker that lost its place and serves its model again is listed at once, behind the others, and the sizes are split evenly again.
The built-in policy gives such a worker no size range until another worker registers.
The built-in policy keeps every model's booked sizes for as long as the gateway runs.

### `consistent-hash`

By default the ring has no prefix or load bound.
A load bound can pass the owner over.
While the binding steers, an unbounded ring can [keep a session on its overloaded owner](policy-spec.md#a-ring-that-holds-a-key-across-the-overload-veto).

| Parameter | Default | Bound |
|---|---|---|
| `prefix_tokens` | Unset | At least one block of `view.block_size`, and at most `view.max_block_hashes` blocks. A host that lends its ring holds neither bound in a profile its ring places. |
| `bounded_load.factor` | 1.25, with the `bounded_load` block present | Finite, 1 or above. |
| `bounded_load.abs_margin` | 10, with the block present | 0 to 4,294,967,295. |
| `session_key_keeps_overloaded_owner` | `true` where allowed, otherwise `false` | `true` requires `consistent-hash` as the only scorer, without `prefix_tokens` or `bounded_load`, and `best` without parameters. |

### `resident-work`

- The scorer uses the counts of requests in flight when no compared report counts resident tokens.

- `request_tokens` is required.
  It is a whole number, zero included: the token cost added for each request.

### `least-cost`

| Parameter | Default |
|---|---|
| `terms` | Required. |
| `margin` | Zero. |
| `unreported` | Required when a term reads a report or a signal. |

**The terms.**
`least-cost` adds each named value times its coefficient, in the document's units.

- `candidate.in_flight` comes from the host.

- The report gives `load.running`, `load.queued`, `load.waiting_uncached_tokens`, `load.kv_usage_permille`, `load.active_kv_permille` and `load.resident_tokens`.

- `sent.requests` and `sent.tokens` come from the profile's count of sends.

- A name written `signal.<name>` reads a signal the spec declares.

- Resident tokens are present only when the report counts them.

- Waiting tokens are missing when they read zero beside a queue: a report of a queue's depth alone carries no token count.

For example, `terms: { load.queued: 11, candidate.in_flight: 2.5 }` adds 11 for each queued request and 2.5 for each request in flight.

**The sends.**
`sent.requests` counts the requests the deciding host sent the worker that no report of it shows yet.
`sent.tokens` counts the prompt tokens of those sends.

- A send counts the tokens it stated, and a send of text alone its bytes over four.

- A send that states no tokens and no text adds no tokens.

- Both values are present for a worker with no report.

- A stage that names `sent.tokens` asks its host for each request's size (`Needs::prompt_size`), as one that names `request.prompt_tokens` does.

- So a host that can send a request on without reading its prompt reads the text under such a document.

For example, `terms: { load.queued: 11, sent.requests: 11 }` prices a request just sent like one the report already shows queued.

**When a send starts counting.**
A send counts from its dispatch, where its host says that the request went out.
A pair's decode counts earlier, from the decision that issues its side.

- That is the pair's first decision, which names the decode beside its prefill.

- Under `plans.pd-pair.decode: after-prefill` it is the decode's own decision.
  A decode sent with no such decision counts from its dispatch.

- A controller issues a side again where a late dispatch files its lease again: both sides of a pair, or its decode alone behind the prefill's end.
  The decode counts from that issue too.

- So a pair decided while an earlier pair's prefill runs reads that pair's decode as sent.

- A decode that is issued and never sent counts until an event of the next list ends it.

- A report sampled between that decision and the decode's dispatch ends the count early.
  A profile's `sent_report_delay_ms` of a prefill's time or more keeps the decode counted through such a report.

- A `least-load` that a host builds by hand counts every send from its dispatch, a pair's decode among them.

**When a send stops counting.**
A send with an entry of its own stops counting at the first of these events, or where the far bound below lets it go:

- A report sampled at or after the send.
  Where the profile sets `sent_report_delay_ms`, the report is at least that long after it.

- The profile's `sent_ttl_ms`.

- The worker is removed, joins again, is replaced or changes its number of ranks.

A row folds what stands past 8,192 entries: its newest sends keep an entry each, and one or two folds hold the older ones.
A folded send stops counting when the newest send of its fold does.
A row with 49,152 folded sends folds no more: where it would fold, it lets go the oldest sends outside its folds, down to 8,192 of them.

These rules hold for the reports:

- A standalone controller's decision is given its load monitor's newest snapshot, and a send ends at a report there too.
  Under a document that holds a stage that keeps reports, a decision reads the snapshot kept after those stages hear its new reports.

- A `least-cost` that names a `sent.` term asks the host for load reports even where no term reads one, because a report ends sends.

- A profile that sets `sent_ttl_ms` needs a stage or bound admission load limit that reads sends, and a `least-cost` with a `sent.` term is one.

**A worker that lacks a value.**
With `unreported: { over-least: { request_cost: 13 } }`, a row missing a named value costs 13 for each request in flight above the least reported cost.
Where no row reports, it costs that above zero.

- The reported costs include their `sent.` terms.

- A row priced over the least takes no `sent.` term of its own.

- `unreported: missing-as-zero` sums the available named values and keeps a row's sends in its sum.

**The margin.**
The absolute margin and the relative share of the least cost's magnitude add together.
Each row within that margin scores 1.
With this scorer alone, `best` draws from those rows before the others.

**The bounds.**

- A coefficient can be positive or negative, and must not be zero.

- Every numeric setting is finite.

- The weight, a coefficient's magnitude, the absolute margin and the request cost are at most `1e15`.

- The relative margin is at most `1e6`.

- Both parts of the margin and the request cost are zero or above.

### A request hashed by its text

A host with no token ids can hash a request's text in their place.

- It cuts the text into fixed windows of bytes and hashes each whole window, as many as the spec's stages read.
  A text shorter than one window, and not empty, is hashed whole.

- A window is the model's block size times four: 64 bytes at the default 16.

- The request says `hash_kind: text` and states the window's size in bytes as its `block_size`.

- It states no token count: its `prompt_tokens` is 0, and its `prompt_bytes` is the text's length in bytes.

- Its `prompt_chars` is the length in characters, where a stage of the document reads a request's size.

The stages read such a request's size in three ways:

- A reader with no classic twin prices it by its bytes over four (`prompt_size()`): the request term of `has-room`, `cache_aware`, and the `sent.` terms for its send.

- `least-load` and `resident-work` credit its send at their own mean prefill.

- `bucket` sizes it by its characters.

Over the wire these rules hold:

- A frame carries the bytes over four as its one count.
  So a controller's stages read that number, `bucket` among them.

- A text request that carries hashes and states no window is refused.

- A caller of the crate's shared link is refused it on its own side, and the stream it shares stays up.

- The serial client sends it, reads the stream's refusal and opens another stream at its next ask.

Under an index of the kind `tree`, `prefix-affinity` reads these hashes through the record of sent prefixes on a pair's side, under `source: merged` or `predictor`.
So it does for a single request whose profile is handed a whole column, as one that shows its rows to a plugin is.

Under those two sources another single text request can be decided inside the string tree its host lends, where the host names the request's entry in that tree.
A host that holds no text names it in its token tree by the hashes of its windows, as the stock controller does: that match is stated in bytes.
With no tree lent, or no entry named, the engine names it no holder.
Under the kind `hash` no tree is asked for.

- Cache events are token blocks, so the index of cache events is never asked for a text request.
  A host that lends no string tree has its token tree read for one beside an index that holds a block too.

- Where `prefix-affinity` reads the record of sent prefixes, it speaks for every worker of a text request's list, whatever the index holds for the worker.

- Under an index of the kind `hash` the record keys no text request: [Index](policy-spec.md#index) has the rule.

- A text request under a cache partition is hashed under the partition's whole identity, the extra key included.
  So it shares no window with a request of another partition.

## Pickers

<!-- pickers: begin -->
| Name | What it reads | How it picks |
|---|---|---|
| `best` | The combined scores. | The highest first, with a seeded draw inside the score's tie band. |
| `round-robin` | The worker list and the ordered set of survivors. | The list's next worker, or the next turn of a rotation over the survivors. |
| `random` | The survivors and the request's seed. | It draws a worker and then alternates. |
| `power-of-two` | The scores of two random draws. | The better of the two. Where the host supplies suitable engine groups, it draws from two engines, takes the better row's engine and picks that engine's best row. |
| `count-first` | The counts of requests in flight, then the combined score. | The lowest count, by score among the rows at it. It orders higher-count alternates by count. |
| `power-of-two-count-first` | Two random rows. | By the count of requests in flight, then by the combined score on equal counts. |
| `passthrough` | The survivors' order. | The first worker in the host's order. |
| `manual` | The binding's session assignment and pins. | The assigned or pinned worker. It uses `min_load` with no rule or for `delegate`. |
| `best-with-temperature` | The combined scores and the request's seed. | It draws a worker by score under its temperature, then each alternate among the workers left. |
<!-- pickers: end -->

- `best` takes `sample`, unset by default.
  Write `best: { sample: 16 }` for a sample.
  Valid sizes are 1 to 64.

- `power-of-two` and `power-of-two-count-first` require a scorer.

- The validator refuses scorers with `manual`.

- `best-with-temperature` requires `temperature`: a finite number, zero or above.

- The other pickers take no parameter.

### `best-with-temperature`

- A worker's weight is `exp((score - best) / (spread * temperature))`.
  `best` is the highest combined score among the workers compared.
  `spread` is the highest less the lowest.

- So the best worker weighs 1 and the lowest `exp(-1 / temperature)`.
  A lower temperature favors the best worker more.

- The pick is drawn by weight from the request's seed, so a decision replays.
  Each alternate is drawn the same way among the workers left.

- At `temperature: 0` the picker is `best`: the same targets for the same seed.
  Even at zero temperature, `best-with-temperature` cannot be used with `session_key_keeps_overloaded_owner: true`.

- Where one pick decides a single request's place ([design, section 5.6](design-engine.md#56-one-decision-step-by-step-built)), `best` takes a single draw and names no alternate.
  This picker does not: at zero it still draws by the request's seed and names its alternates.

- Where every score lies within the profile's tie band, the workers weigh alike.
  Elsewhere the band is not read: above zero, two workers that `best` ties are told apart by their scores.

- Beside a `prefix-affinity` scorer the draw still covers every worker, one that holds none of the prefix among them.
  That scorer's own `temperature` draws among the holders alone.

The classic `cache_aware` policy weighs by the same formula.
It tempers the overlap alone, among the workers that hold the request's prefix, and load then settles the group it drew.
This picker tempers the combined score over every worker the filters keep, so load is drawn too.
The gateway's `--selection-temperature` is therefore written on [`prefix-affinity`](#prefix-affinity), not here.

### `round-robin`

- A single request's first attempt, held to no part of its list, takes its list's next worker where the filters keep it.

- It does so at every list size where the list has a counter of its own, else from 16 workers.

- Otherwise the picker advances a rotation for the set of survivors.

### `best` with a sample

- The sampled path needs stages that can work on a draw.
  When a stage reads affinity, it also needs a host that names prefix holders and warming rows.

- A scorer works on a draw when it scores each drawn row from that row alone.
  These do: `least-load`, `least-requests`, `fewest-sessions`, `resident-work`, `least-cost` and `kv-pressure`.
  So do `prefix-affinity` and `warmup-slice` while the KV gate is off.
  The scores are normalized over the drawn rows.

- Under `proportional: true`, a `temperature` or a `decay` above zero, `prefix-affinity` weighs every holder, and the host names every holder and every warming row.
  Where neither list is longer than the sample, both join the draw.

- A longer list reads the whole pool: past the sample a holder costs less there than behind a draw.

- Without `proportional`, a `temperature`, or a `decay`, the host names a sample of holders at most, the deepest first.
  A sample full of holders that the profile's filters refuse is read past once: four more samples are asked.
  Those that pass are named, a sample at most.

- A profile that names `session-affinity`, `bucket` or `consistent-hash` uses the full path.

- The rows a profile is named follow its path.
  On its sample it is named the sample's rows, and every holder under `proportional`, a `temperature` or a `decay`.
  On the full path it is named every holder, or none where it holds a plugin stage.

- A second binding of one model's requests, a canary and a compare profile ask for the same rows as the profile beside them.
  [What a match on the request changes](policy-spec.md#what-a-match-on-the-request-changes) lists what makes two profiles' rows the same.

- It runs at 16 or more rows and more than twice the sample size.

- It makes at most twice the sample size in draws, to keep up to the sample size in distinct usable rows.

- The named lists join the draw.

- Small pools, an empty draw, a missing named view for an affinity profile, or stages that need the whole pool use the full path.

Two more rules hold for scores:

- `power-of-two` scores its compared set.

- A normalized scorer can cast its full weight as a vote between two rows.
