# The policy spec

A policy spec tells Grand Central how to choose a worker for each request.
It is one document, in YAML or JSON.
This page lists its fields, with their defaults and limits.
[The field reference](spec-field-reference.md) gives each field's type and bounds, in one table for each section.

The [README](../README.md) is the first page to read.
[REFERENCE.md](../REFERENCE.md) holds the rest of the detail, and calls the policy spec "the policy document".

## A small spec

```yaml
apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy]
    score: [least-load]
    pick: best
```

This spec has one *profile*, named `default`.
A profile is one way to choose a worker: some filters, some scorers and one picker.
The spec has no bindings, so its one profile serves every request that one worker answers alone; a pair or an encode request needs a binding of its plan.

These rules hold for the whole spec:

- `apiVersion` must be `smg.policy/v1`, and the spec needs at least one profile.

- YAML and JSON use the same types.

- In YAML, quote a string that looks like a number or a boolean.

- A key without a value is null.
  Write `[]` or `{}` for an empty list or map.

- The [JSON schema](../policyspec.schema.json) includes reserved fields and the stock stage names.

- The schema does not hold every rule of validation.
  A binding can pass the schema while it names a profile the spec never declares.
  A spec the schema admits can still be refused.

- Validate a spec in the host that will run it.
  That check says which fields and stages can run there.

## Top-level fields

| Field | What it holds | Default |
|---|---|---|
| `apiVersion` | The format's version. Only `smg.policy/v1` is accepted. | Required |
| `generation` | The spec's number, an unsigned 64-bit integer. | `0` |
| `profiles` | The profiles by name, from 1 to 65535. | Required |
| `view` | What a decision may read. See [The view](#the-view). | See there |
| `index` | Prefix index settings by model. See [Index](#index). | Empty |
| `signals` | Named values of a worker's report. See [Signals](#signals). | Empty |
| `plugins` | The plugins the profiles name, each loaded by the host. See [Plugins](#plugins). | Empty |
| `sessions` | The sticky rules by name. See [Sessions](#sessions). | Empty |
| `admissions` | The admissions the bindings name, by name. See [Admissions](#admissions). | Empty |
| `tenants` | The tenant ids that bindings can name, each with its optional [priority and cap](#tenants). | Empty |
| `plans.pd-pair` | The rules of a pair. See [Prefill and decode](#prefill-and-decode). | See there |
| `bindings` | The bindings, in order. See [Bindings](#bindings). | Empty |
| `explain.sample` | Each deciding thread keeps every Nth decision it counts, a pick or a refusal (a shed), for explain. The count can start over: see [Explain](metrics.md#explain). N is 0 to 4294967295. | `0`: keeps none |

A `generation` of zero asks the service to number the spec.
See [Updating a policy spec](guarantees.md#updating-a-spec).

Inside a gateway or another host's process, a decision counts toward `explain.sample` only where the request has an id.
See [Explain and metrics](metrics.md#explain).

## Profiles

A *stage* is one filter, one scorer or one picker.
A profile names its stages in these fields:

| Field | What it holds | Default |
|---|---|---|
| `filter` | The filters, in order. | Empty |
| `score` | The scorers. | Empty |
| `pick` | The one picker. | Required |
| `sent_ttl_ms` | How long a send stays in [the tally of sends](#the-tally-of-sends), in milliseconds. Above zero. | Unset |
| `sent_report_delay_ms` | How long after a send a load report must be sampled before it can end that send, in milliseconds. Above zero. | Unset |

A stage is written as a bare name, or as a mapping of one name to its settings:

```text
score:
  - least-load: { weight: 3 }
  - least-requests
```

[The stages page](stages.md) lists every stage with its settings.

A profile's name is any text of one character or more.
One prefix is kept, `audit/`: a controller adds the profiles of an [audit](guarantees.md#an-audit) under it.
A controller refuses an operator's spec with a profile named under `audit/`, from its file or an apply, and so does an SMG gateway's start, each by that profile's name.
A host that links the library asks it itself ([Embed the engine](embedding.md#decide-in-your-own-process)).

### The tally of sends

A profile can keep a *tally of sends*: what the host sent each worker since that worker's last load report.
A stage reads the tally as [What a factory can ask](extending.md#what-a-factory-can-ask) says.

A send enters the tally at its dispatch.
A pair's decode enters earlier, at the decision that names the decode's worker, so a pair decided meanwhile reads it.
[The stages page](stages.md) gives the rule under "When a send starts counting".

A send with an entry of its own leaves the tally at the first of these events, or where the far bound below lets it go:

- A load report of the worker, sampled at or after the send.
  Where the profile sets `sent_report_delay_ms`, the sample must come at least that long after the send.

- The worker is removed, joins again, is replaced or changes its number of ranks.

- The end of `sent_ttl_ms`, where the profile sets it.

The tally counts every send to a worker, and to each rank of a data-parallel worker, until one of these ends it or the far bound below lets it go.
Past 8,192 sends to one worker, or to one rank of a data-parallel worker, the newest keep an entry each.
The older ones are merged into one or two entries.
Folded sends end together: at a report sampled at or after the newest of them, or when that one reaches `sent_ttl_ms`.
So a folded send can count for longer than it would alone.

The far bound is 49,152 folded sends, counted for each rank of a worker by itself: a worker of one rank has one count.
A rank that holds them folds no more: where it would fold, it lets go the oldest sends outside its folds, down to 8,192 of them.

A profile that sets `sent_ttl_ms` or `sent_report_delay_ms` is refused unless one of its stages or a bound admission load limit reads the tally.
Of the built-in stages, these read it:

- `least-load`
- `least-cost` with a `sent.` term
- a `has-room` rule with a `sent.` term

`resident-work` keeps a tally of its own, which `sent_ttl_ms` does not reach.

## The view

The `view` block bounds what a decision reads of a request and of a worker.

| Field | What it holds | Limits | Default |
|---|---|---|---|
| `headers` | The request headers a stage may read. | Up to 256 unique lowercase names. | Empty |
| `priority` | The header that states a request's priority, its values and its default. | A header name as for `headers`, with at most 64 values. | See [Tenants](#tenants) |
| `block_size` | The fallback block size, in tokens. | Above zero. | Unset |
| `boundaries` | Token positions that prefix keying uses. | Above zero, strictly ascending. | Empty |
| `max_block_hashes` | How many prefix block hashes a request carries. | 1 to 8190. | 4096 |
| `labels` | The worker labels a stage may read and a binding may list. | Up to 64 unique names. | Empty |
| `zones` | The zones a stage may tell apart. | Up to 256 unique names. | Empty |
| `runtimes` | The runtime families a stage may tell apart. | Up to 64 unique names. | Empty |
| `routing_key` | Where a request's routing key is read from: one block for the spec. | One to eight entries, with up to four client entries and one target entry beside them. | Unset |

Some fields have rules of their own:

- **`headers`.**
  The order matters: the wire names a header by its position in this list.
  Seven names are denied: `authorization`, `proxy-authorization`, `cookie`, `set-cookie`, `x-api-key`, `api-key` and `x-goog-api-key`.
  An embedded host's validation can deny more.

- **`block_size`.**
  It applies when a token request gives no block size.
  Omitted, the prefix stages fall back to 16.
  A text request states its own window, in bytes.
  Where the engine hashes the text itself, that window is four bytes for each token of the block size.

- **`block_size` under a controller.**
  Omitted, a gateway there hashes by the model's size as its controller told it last, or by 16 tokens.
  Set, it wins: with another size than the workers' no block of a prompt matches the controller's index of cache events, for any stage.

- **Prefix rings with `block_size` omitted.**
  Validation checks `prefix_tokens` and `boundaries` against 16.
  Under a larger told size, a block-keyed ring with smaller `prefix_tokens` and reached boundaries yields zero blocks and scores every worker 0.
  Setting `block_size` explicitly keeps those keys.

- **A set `block_size` that is not a model's size of record.**
  The controller's leader writes one warning for each such model, with both sizes.
  That size is its workers' widest stored block, or their widest registration before one is stored.
  The check reads the spec whole, not each model's binding.

- **`boundaries`.**
  A `hash` index entry requires at least one.
  Where a `consistent-hash` scorer sets `prefix_tokens`, that depth and every boundary must hold one whole block at least and `max_block_hashes` whole blocks at most.
  A host that lends its ring may hold neither: see [extending](extending.md#what-a-host-says-on-its-catalog).

- **`labels`.**
  A label is `key` or `key=value`, with no empty side.

- **`runtimes`.**
  A family is a runtime, named as the worker crate names it.
  The standalone controller reads a registered runtime that way.
  An entry in another spelling names no worker.
  Unless the list holds that crate's name too, the runtime's workers read position 0, and `smg_grand_central_members_outside_list` counts them.

- **`routing_key`.**
  Every binding's requests read their key by it.
  [The request's key](#the-requests-key) has its rules.

- **`engines`.**
  The first name of `runtimes`, still read for one release, as the same list.
  A spec that writes both keys is refused.
  What the crate writes back says `runtimes`: a spec it prints, and a refusal of the list.
  A spec keeps its digest under either key.

An applied spec can read fewer block hashes than `max_block_hashes`:

- It reads none when no stage needs hashes.

- It reads none of a kind no stage declares.
  A text request is hashed only where a stage reads text windows.

- A host asks `AppliedSpec::block_hashes_read` with the request's kind before it hashes.

## Index

`index` maps a model pattern to the settings of that model's prefix index.
A pattern is an exact id, `prefix*`, `*suffix` or `*`.
[Route by cache](route-by-cache.md#the-index-block) shows a whole `index:` block.

| Field | What it holds | Default |
|---|---|---|
| `kind` | `tree` or `hash`. | `tree` |
| `ttl_s` | Seconds without use after which a lent placement map (`hash`) drops a placement, or a lent tree (`tree`) a prefix. The crate's own record, of hashes, never expires. | 86400 under `tree`, 180 under `hash` |
| `max_size` | The size bound of a `tree`. The crate's engine bounds its record by it under either kind. | 67108864 |
| `sweep_s` | How many seconds pass between sweeps. | 120 |
| `peer_reads` | How a request names a peer: the worker that its own worker [reads a cached prefix from](route-by-cache.md#read-a-prefix-from-another-worker). The workers of an `InferencePool` read from each other alone. | On, from 2048 tokens |

Each number is above zero.
`max_size` counts a tree in one of two ways, summed over the workers, so a prefix that several workers hold counts once for each of them:

- For text, it counts the characters of the nodes each worker stands on, plus 1024 for each such node.

- Otherwise it counts the tokens each worker holds.

Where several patterns match one model, the most specific wins:

1. An exact id.

2. The longest literal prefix or suffix.

3. `*`.

A spec that holds a `prefix*` and a `*suffix` of equal length is refused.

A host can read these settings for an index of its own.
The gateway does: at each sweep it trims each tree of a model toward `max_size`, each tree by itself.
Writes take a tree past it until the next sweep.
At a `sweep_s` of 4294967295 it starts no sweep, and a tree under that entry is held to no size.
The engine's record keeps its bound at any cadence.

The stock controller reads them the same way for the token tree it keeps of each model.
There a block is one page of the tree, and each sweep holds the tree to `max_size` divided by the spec's `block_size`, in pages, and to one page at least.
A request whose gateway states another block size is counted at the spec's there.

The controller's tree takes no request that holds no whole block.
A request hashed by its text stands there a page a window, and a window counts as a block does.
A text request whose window is no whole number of four bytes is not taken.

The gateway's flags write an index they never sweep with that cadence.
A `tree` then states the largest size, 18446744073709551615, and a `hash` keeps the size the flags name.

Under `hash` the gateway keeps a model's placement map in its trees' place, and lends it to the engine for a request placed alone.
Each sweep takes the placements older than `ttl_s` out of the map.
With no sweep the map is held to no size.

The crate's engine reads `kind`, `max_size` and `ttl_s`, for a pool whose profile reads sent prefixes:

- Under `tree`, the engine bounds the model's record of sent prefixes at `max_size` divided by the block size, and at one placement at least.
  The record holds one placement at most for each block a worker was sent by a decision that writes it.

- At the defaults that is 4,194,304 placements.
  The record takes about 55 bytes a block, so about 230 MB a model.

- Under `tree`, a side of a pair can write the record, and so can a single decision that is handed its column whole.
  A decision that is named its rows writes none.
  Neither does a request decided inside a token tree its host lends: the tree holds it.

- Under `tree`, a `prefix-affinity` stage's `accounting_ttl_ms` above zero makes one more writer.
  It is a single decision that is named its rows, for a model whose index of cache events holds a block.

- Such a placement names its worker for that many milliseconds after its last send, though the engines reported none of it.
  Under `hash` the time is not read.
  [Stages](stages.md#prefix-affinity) has the rule.

- A record read under a time takes four bytes a block more: about 59 bytes a block.

- Under `hash`, the engine keeps the same record under the same bound, keyed at `view.boundaries` alone.
  For a request of token ids it holds one placement at most for each boundary and each worker sent the request.

- Under `hash`, the record holds nothing for a request that carries fewer block hashes than the first boundary has whole blocks, or for one hashed by its text.

- Under either kind, the record holds nothing for a request of token ids that holds no whole block: it carries one hash and states fewer tokens than one block.

- A boundary of more whole blocks than `max_block_hashes` keys nothing.
  A key ends at the last whole block under its boundary, and a request that holds those blocks reaches it.
  As a rule every worker sent a head stays its holder until the bound takes the placement.

- Under `hash`, a host may lend its placement map in the record's place.
  The engine asks for it for a request of the phase `single`, where the profile names the holders' rows under a cap.
  Where the host lends it, the pool keeps no record.

- A request whose host names its token ids is decided inside that map.
  As a rule it is named the live holders of its deepest head that has one the decision's pass keeps.
  Its worker is written at every boundary it reaches.

- A holder lives `ttl_s` seconds from its last touch.
  A removal of its worker takes it sooner.
  So does a fourth holder of its head, where it was touched longest ago.

- Where its host lends the map, the engine reads no index of cache events for the pool.

- The entry read is the one for the model the request names, under the id by which the first worker of its list lists that model.
  A model that workers list behind their primary one keeps its own record under its own entry, and is lent its own placement map.

- A record read for a model behind a first worker's primary one is bounded by the smallest block size any list asked with, for as long as it lives.

- An id and an alias of one model share one record.
  A name no model of that worker answers to reads the record and the entry of the worker's primary model id.

## Signals

`signals` declares named values of a worker's report for the stages to read.
It holds up to 64 names.
A name is a lowercase letter followed by lowercase letters, digits or underscores, at most 63 bytes.

| Field | What it holds | Default |
|---|---|---|
| `unit` | The unit a report must state: 1 to 31 ASCII characters, no space. | Required |
| `max_age_ms` | The oldest value that still reads, from 1 to 3599999. | Unset |
| `across_ranks` | `sum`, `max`, `min` or `mean`. | `sum` |

- The unit is compared byte for byte with the unit a report states.

- A value older than `max_age_ms` reads as no value.

- `across_ranks` says how one worker's value is made where its report holds several ranks.

- A spec with no signals is unchanged, and so is its digest.

See also [Signals a decision can read](embedding.md#signals-a-decision-can-read).

A name reads the value that a worker's load report states under that name and unit.
`has-room`, `least-cost` and an admission's `load_limits` read it as `signal.<name>`: [Named signals](extending.md#named-signals) has the rules of a report's values.

```yaml
apiVersion: smg.policy/v1
signals:
  kv_tokens_used: { unit: tokens, max_age_ms: 5000 }
  kv_tokens_capacity: { unit: tokens, max_age_ms: 5000 }
profiles:
  default:
    filter:
      - healthy
      - has-room:
          used: { signal.kv_tokens_used: 1, sent.tokens: 1 }
          capacity_per_worker: signal.kv_tokens_capacity
          headroom: 0.1
    score: [least-load]
    pick: best
```

## Plugins

`plugins` names the plugins the spec's profiles run, each by the name its host loaded it under.
The stock gateway and the stock controller load no plugin: a host that links the library loads one ([extending](extending.md#name-a-plugin-in-a-spec)).
An entry states no source.
A spec loads no code and dials no address.

| Field | What it holds | Default |
|---|---|---|
| `failure` | What the plugin's stage does when the plugin cannot answer: `open` or `closed`. | `open` |

- A profile names a plugin as it names a stage: under `filter`, `score` or `pick`.
  The place says which stage the plugin serves.

- A filter entry and a pick entry are the plugin's bare name.
  A score entry is the bare name, or `{ name: { weight: 2 } }`.

- A profile names one plugin at one place.

- A plugin hears lifecycle events through one place: its first under `score` or `pick`, with the profiles taken in name order.
  The validator refuses a plugin that hears events where the spec names it under `filter` alone.

- Under `open` a failed filter keeps its workers, a failed scorer scores flat and a failed picker ranks the combined scores.

- Under `closed` a failed filter keeps no worker and a failed picker names none.
  The request is then shed under the plugin's name.

- A scorer scores flat under both words.
  The validator refuses `closed` for a plugin that a profile names under `score`.

- A gRPC plugin's hello lists the stages it serves.
  The validator refuses a spec that names the plugin at a place its hello left out when the host loaded it.

- That word of the load holds for the plugin's life.
  A later stream that lists fewer stages takes the `failure` word at a place it leaves out, with one warning line and no counter.

- So a spec cannot name a gRPC plugin whose hello lists no stage.
  Host code binds a plugin that only hears lifecycle events.

- The validator refuses a name that no loaded plugin bears, and an entry that no profile names.

- It also refuses a profile that names a loaded plugin where `plugins` leaves the plugin out.

- A later spec that changes an entry builds anew the profiles that name its plugin, and no other.
  Where it builds anew the place a plugin hears through, the plugin still hears a request in flight to its end.

- A spec with no plugins is unchanged, and so is its digest.

The stock stage catalog holds no plugin, so it refuses this spec:

<!-- refused -->
```yaml
apiVersion: smg.policy/v1
plugins:
  team-scorer: { failure: open }
profiles:
  default:
    filter: [healthy, not-tried]
    score:
      - least-load
      - team-scorer: { weight: 2 }
    pick: best
```

```text
plugins.team-scorer: no plugin of that name is loaded in this process
```

A host that loaded `team-scorer` runs the spec.
See [Name a plugin in a spec](extending.md#name-a-plugin-in-a-spec).

## Admissions

An *admission* lists load limits, rate limits or both.
A binding names the admission.
`admissions` lists up to 16 of them, each under a name written as a signal's name is.
The validator checks each one's shape.
One that a binding names is on, and one that no binding names does nothing.

One that is on, with a `scheduler`, holds requests in an SMG gateway (with `--priority-scheduler-enabled` off), in the standalone service and in a host whose catalog says `holding_requests`.
The engine judges each request of a held band against the load limits and counts it as `passed`, `held`, `full`, `band-full` or `closed`.
An admission with `load_limits` and no `scheduler` steers placement through `has-capacity` and `not-overloaded` without holding requests.

Each worker is overloaded if any limit for its role closes at the request's priority.
At every priority, `has-capacity` and `not-overloaded` read that verdict.
Only limits with a `sent.` metric or `candidate.in_flight` affect the queue.
Each required pool needs a worker with room under all such limits.

A limit of one that is on runs in the same three hosts.
The engine charges each request once, at its first decision: one request, and the size its host states of its body.
A limit in `enforce` refuses a request it has no room for: the engine sheds it under the name `admission-limit`, with a retry hint, and charges it nowhere.
The SMG gateway returns `policy_rate_limit_exceeded` with status 429 by default and sends a nonzero hint as `Retry-After`.
The engine counts each request by each limit's answer: `passed`, `refused`, `would-refuse`, `no-tenant` or `past-bound`.

The standalone service charges a request at the ask it decides, by the size the ask states.
It counts each limit's whole amount, once for every gateway, and reads no `share`.
A gateway under it still counts what it decides alone, by its `share`.

Under a scheduler, each passing request keeps its booking until its send or release.
An arrival sees earlier picks, but requests that arrive before any pick can pass together.
The standalone service judges at the whole `share`, whatever the spec states: a controller judges each worker once for every gateway.
[What a host says on its catalog](extending.md#what-a-host-says-on-its-catalog) lists what holds in a host that links the library.

An admission with no scheduler keeps no booking at any `share`: its sends count at the send, not at the pick.

With `share` under 1 a gateway keeps to its part of each worker.
A worker's load then reads what its report holds of others, and the gateway's own sends and picks divided by the share.
An example: under a share of a quarter, a worker that can hold 12 takes three of the gateway's requests, and no fourth.
Where the part is no whole number of requests, the request that reaches it still goes: at 2.25, three go.

So gateways whose shares sum to 1 can still take a worker past its ceiling, by the request that reaches each one's part.

`share: auto` gives a host one part of as many as there are hosts that decide alone under the spec.
It is the default: a `share` left out reads `auto`.
The host states that count to the engine, and again as it moves.
Each limit's part follows at the engine's next upkeep, and a counter keeps what it spent.

In a host that states its count, the part is nothing until a first count is stated.
A rate limit then has room for no request: where it refuses one, the retry hint is one second.
The host may pass one request across all its auto load limits if the required workers have capacity.

A missing running window leaves that worker unbounded under `load.max_running`.
The host still waits for the count before passing a second request.
Without a scheduler, `has-capacity` reads those send-reading roles as overloaded on attempt-0 first decisions once that pass is spent, including `PlaceRequest::asked_again`.
Retries (`attempt` above zero) and a pair's decode decided again still read each worker's own load.
The gauge `smg_policy_hosts_wait_seconds` tells how long a spec waited for that count.

A program that links the library states its count: [What a host says on its catalog](extending.md#what-a-host-says-on-its-catalog) has the call.
A host that states no count is one host alone: `auto` reads the whole there, and the host says so in one line at a document's start.
A host that says `finding_share` finds its share instead, from its own requests in flight over the running and waiting its workers report, each summed over a 5 s window.
The standalone service takes the word and judges at the whole share, as it does under a number, and says no such line.

An SMG gateway states its count where it runs a mesh or its Kubernetes discovery names a router selector (`--router-selector`).
It counts the Ready router pods under that selector that are not terminating, else the mesh's live members once per address; never under 1.
Its `/readiness` then answers 503 until a first count is in force, where an admission that a binding names follows the count.
A gateway with neither finds its share as above.
One under a controller's address is one host alone under its own spec.

A host that finds its share takes the whole until a window's reported running and waiting average 16 or more.
Each window spans at least 5 s across two or more snapshots and sets the share to own in-flight over reported total, clamped to 1/64 through 1.
A window with no own traffic keeps the current share, and caps shares above 0.5 to 0.5 after 30 s beside busy peers.
A window under 16 keeps the share unless own traffic shows a higher ratio, and no single load snapshot moves it.

A gateway joining saturated peers starts with a low share and keeps refusing more than its peers while every gateway stays saturated.
The fleet's shares stay summed near one until a busier peer has slack, while scale-down rises once a departed peer's requests finish.
The ratio sums every worker in the registry, and solo sends under 16 in flight can lift a share toward one.
For frequent scale-out under overload or heterogeneous model pools, state a share or count, or run a controller.

Fan-out requests (`n > 1`, `best_of > 1`, or batched inputs) and unbuffered streamed HTTP bodies skip share lowering so a lone gateway keeps its whole share.
Multi-gateway fleets serving those workloads should state a numeric `share`, a count, or a controller.

A standalone gateway warns once where its own requests stay under 60% of that reported total for 30 s while sending traffic.
The warning gives the count of gateways that the ratio suggests, and names the controller that places for all of them.
It warns again only after the ratio rises to 60%.

The gateway cases [`rates/two-gateways-share-auto`](../../gateway_e2e/cells/rates/two-gateways-share-auto) (under 16 in flight) and [`rates/two-gateways-share-half`](../../gateway_e2e/cells/rates/two-gateways-share-half) measure a rate limit across two standalone gateways.

Beneath a controller, `auto` in a spec that the controller pushes parts by the controller's count of its gateways.
A gateway with no count yet reads not ready there, where an admission that a binding names follows the count.
Its `/readiness` answers 503 until its controller's first count, 12 seconds behind a new leader's take while its session holds.
The gateway case [`controller/two-gateways-alone-share-auto`](../../gateway_e2e/cells/controller/two-gateways-alone-share-auto) measures the part, half a budget at each of two gateways, and not that wait: [What works where](what-works-where.md) has the row.
No gateway case measures a load limit's part there yet.

With a written `scheduler` the engine holds a request of a held band that finds no worker with capacity.
A pool on its road has none, or a ticket of its model waits ahead.
The engine does so in a host that says it holds requests, as an SMG gateway whose priority scheduler is off does; any other host refuses a written `scheduler`.

A held request waits on a ticket for its queue's `timeout_ms` at most.
The queue with the higher priority goes first, then the earlier arrival under `fifo`, the default.
At the scheduler's cap of tickets the next request is shed under `admission`.

A request's priority picks its queue in `scheduler.queues` and plays no part in the order within it.
Each queue's `size` and `timeout_ms` set its cap and longest wait.
A queue at its `size` sheds the same way, while the other queues still take tickets.
A queue's `limit_percent` is the percent of each worker's ceiling under which a request of its bands passes.
What the queue leaves over that part stays free for the bands above, and no queue states more than the queue above it.

A queue may state `starvation_threshold_ms` too: once its first ticket has waited that long, one aged bypass per interval goes ahead of higher bands.
Such a ticket is judged by each worker's whole ceiling, whatever its queue's `limit_percent`.

A queue that ages may also state `order`.
Under `first-fit` the earliest ticket in the queue that fits one worker's remaining capacity goes where the queue's first one does not.
Under `best-fit` the ticket that leaves that worker the least remaining capacity goes, at every turn of the queue.
Under `smallest-first` the smallest ticket in the queue goes first.
Under `tenant-fair` a queue's tenants take turns, each with its earliest ticket.

A queue may say `can_preempt: true`.
A request of its bands that would wait then puts one placed request of a lower queue out, as far as that queue's `preemptible` reaches.
A queue's `preemptible` is `never`, `before_first_byte` or `always`: how far a put-out reaches into its own requests.

The standalone service takes a written `scheduler` too.
It holds a request for a gateway that says it holds requests, and sheds any other ask where it would be held.
Such a gateway asks the controller again at the turn the controller tells, with the ticket.
It holds an encode request of an `epd` binding the same way, with an item or with none: the request takes a ticket, and no encoder until its turn.

The pick of a request that passes puts its part on the picked worker until its send is counted.
A waiting request takes a turn first: one goes for each worker with capacity.
A retry keeps no booking, and neither does a decision that a placing call makes again behind a pick it gave up.
Such a request stands on no worker's load from that decision to its send.
The counts are `passed`, `held`, `full` and `closed`, and `band-full` where a queue is at its own `size` while the scheduler has room.

An SMG gateway keeps a held request in its route, with no byte sent, and asks again at the turn.
A full queue (`policy_hold_full`) and a timeout (`policy_hold_timeout`) both send `Retry-After` and default to 429.
A shutdown answers each held request 503 under `server_shutting_down`.
A request put out ahead of its first data frame re-queues on a `single` binding, over gRPC, unless it names its own `rid`.
HTTP, `pd-pair`, `epd`, client-`rid`, refused put-back, and controllers answer 503 under `policy_preempted`, with `X-SMG-Preempted: true` and `Retry-After: 1`.

The gateway refuses a `scheduler` beside its priority scheduler, at start and on a push.
Under default `--max-concurrent-requests -1`, the outer concurrency bound is disabled process-wide while any bound `scheduler` holds requests.
With an explicit positive bound and no controller, it refuses the admission where written schedulers' caps reach that bound.
Under a controller the cap is fleet-wide, so with an explicit positive bound each gateway keeps fewer held requests than that limit instead.

The block, with every word of every entry written.
A value shown is the default or an example, and an empty value has no default:

```text
admissions:                          # at most 16
  batch:                             # an example name
    share: auto                      # a host's part of each worker's ceiling and of the budgets: above 0 to 1, or auto
    rate_limits:                     # at most 4; each a budget for a minute
      - shared: false                # true gives the admission one budget across all tenants
        requests_per_minute:         # unset = no budget
        tokens_per_minute:
        uncached_tokens_per_minute:
        cached_tokens_per_minute:
        output_tokens_per_minute:
        input_tokens_per_minute:
        burst_s: 60                  # 1 to 60; the seconds of each amount that a counter holds
        mode: count-only             # count-only | enforce
        tenants:                     # amounts of their own for named tenants; at most 65536
          team-a:                    # an example id, listed under the top-level tenants
            requests_per_minute:     # any amount the limit states; left out = the limit's own
        refusal:                     # how the limit's refusal is answered
          status: 429                # 400 to 599
          headers: {}                # at most 64, each added to the answer as written
    load_limits:                     # at most 6 over all roles
      single:                        # single | prefill | decode | encode
        - limit: 4                   # required; an example: the most for one worker, signal.<name> or load.max_running
          metrics:                   # required; the two metrics are an example
            - name: load.queued
              multiplier: 1          # above 0
            - name: sent.requests
              multiplier: 1
          headroom_percent: 0        # a whole number, 0 to 99
          reopen_at_percent: 90      # a whole number, 1 to 100
    scheduler:                       # optional; when written, always enforces; each non-encode role under load_limits needs a sent. metric, or candidate.in_flight on single or prefill
      retry_after_s:                 # required; the range of a refusal's retry hint, in seconds
        min:
        max:
      size:                          # the cap over all queues; default the sum of the queues' sizes
      queues:                        # required; 1 to 8
        - priority:                  # one whole number; unset = the top queue, one at most
          size:                      # required; the most tickets of the queue's bands
          timeout_ms:                # required; the longest that a ticket of the queue waits
          limit_percent: 100         # the percent of each worker's ceiling the queue's bands may fill
          starvation_threshold_ms:   # unset = no ageing
          order: fifo                # fifo | first-fit | best-fit | smallest-first | tenant-fair
          can_preempt: false         # true only over a queue that writes preemptible: before_first_byte or always
          preemptible: never         # never | before_first_byte | always: how far a put-out reaches into the queue's own requests
      refusal:                       # how a full queue's refusal and a wait that ran out are answered
        status: 429                  # 400 to 599
        headers: {}                  # at most 64, each added to the answer as written
```

| Field | What it holds | Default |
|---|---|---|
| `load_limits` | Up to six load limits across all roles. | None |
| `scheduler` | Queues for limits that count sends or requests in flight. | None (optional; requires a `sent.` metric, or `candidate.in_flight` on `single` or `prefill`, per non-`encode` role) |
| `share` | A host's part of each worker's ceiling and each budget: above 0 to 1, or `auto`. | `auto` |
| `rate_limits` | The rate limits, at most 4. An empty list reads as left out. | None |

A load limit's `sent.` metrics leave out each send whose request ended, where its host tells that end and its profile sets no `sent_ttl_ms` ([The load limits](admission.md#the-load-limits)).
`load_limits` is a map from a role to a list of one load limit or more: `single`, `prefill`, `decode` or `encode`.
A load limit reads each worker of one pool as the filter `has-room` reads one worker:

| Field | What it holds | Default |
|---|---|---|
| `limit` | The most for one worker, in `metrics` units: from 1e-12 to 1e12, `signal.<name>` (read from 1e-12 to 1e12), or `load.max_running`, its running window ([The load limits](admission.md#the-load-limits)). | Required |
| `metrics` | A list of one or more metrics measured against the limit. | Required |
| `metrics[].name` | A `load.` or `sent.` name, `candidate.in_flight` (`single` or `prefill`), `signal.<name>`, `request.prompt_tokens` or `request.max_output_tokens`. No other `request.` or `candidate.` name, and no name twice. | Required |
| `metrics[].multiplier` | What one unit of the value counts. Above 0, at most 1e15. | `1` |
| `headroom_percent` | The percent of the limit kept free: a whole number from 0 to 99. What is left is the worker's ceiling. | `0` |
| `reopen_at_percent` | The percent of its ceiling at which an overloaded worker has capacity again: a whole number from 1 to 100. | `90` |

A limit is a budget for a minute:

| Field | What it holds | Default |
|---|---|---|
| `shared` | By default each tenant has its own budget. Set `true` for one budget across the admission. See [migration from `by`](rate-limit.md#the-spec). | `false` |
| `requests_per_minute` | The budget in requests, from 1 to 4294967295. | No budget |
| `tokens_per_minute` | The budget in tokens of every kind together, from 1 to 4294967295. | No budget |
| `uncached_tokens_per_minute` | The budget in uncached input tokens, from 1 to 4294967295. | No budget of its own |
| `cached_tokens_per_minute` | The budget in cached input tokens, from 1 to 4294967295. | No budget of its own |
| `output_tokens_per_minute` | The budget in output tokens, from 1 to 4294967295. | No budget of its own |
| `input_tokens_per_minute` | The budget in input tokens, cached or not, from 1 to 4294967295. | No budget of its own |
| `burst_s` | The seconds of each amount that a limit's counter holds, from 1 to 60. | `60` |
| `mode` | `count-only` judges and counts. `enforce` also refuses. | `count-only` |
| `tenants` | Amounts of their own for named tenants, by tenant id: [One tenant's own amounts](rate-limit-tenants.md#one-tenants-own-amounts). | None |
| `refusal` | The answer to a request that the limit refuses: a `status`, and `headers` added as written. | Status 429, no header |

A scheduler holds requests for the limits that count sends.
A written scheduler always enforces.

| Field | What it holds | Default |
|---|---|---|
| `retry_after_s` | The range a refusal's retry hint is drawn from: `min` and `max`, each 1 to 65535 seconds. | Required |
| `size` | The cap: the most requests held in one host over all the queues, from 1 to 65535. | The sum of the queues' sizes, 65535 at the most |
| `queues` | From 1 to 8 queues in any list order. The queue with the higher priority goes first. | Required |
| `refusal` | The answer to a request that a full queue refuses or whose wait ran out: a `status`, and `headers` added as written. | Status 429, no header |

A `refusal` block states how its place's refusal is answered, in a rate limit, a scheduler, and the `has-capacity` filter alike:

```text
refusal:
  status: 529
  headers:
    x-busy: queue
```

For a rate limit, the SMG gateway uses the block for the first amount that could not cover the request.
A full queue uses the scheduler's block.
The gateway keeps that block with the ticket in case the wait times out.
A request put back after preemption has no block for its second wait.
An overload refusal under `has-capacity` uses the refusing profile's block.

The status defaults to 429 in a rate limit or scheduler and to 503 in `has-capacity`, even when the block adds headers.
The status sets the JSON error type and leaves the code, message and retry hint unchanged.
On bound admissions and reached profiles both the gateway and the standalone controller reject `x-smg-*`, `x-request-id`, `request-id`, `traceparent`, `tracestate` and `access-control-*` headers, and the gateway strips them from remote answers.
The standalone controller accepts `refusal` blocks and sends them on `Decision.refusal`.
Older controllers omit that field and the gateway falls back to default status and headers.

The gateway declares support with [`StageRegistry::answering_refusal_blocks`](extending.md#what-a-host-says-on-its-catalog).
It lends each placement an empty cell in `PlaceRequest::refusal_block_kept` and reads the block with `PlaceRequest::refusal_block`.
For hosts without this support, the validator rejects the spec at the first block in a bound admission or reached profile.
[The field reference](spec-field-reference.md#refusal) lists the block's bounds.

A queue states what the scheduler keeps for the priorities it holds:

| Field | What it holds | Default |
|---|---|---|
| `priority` | The queue's priority, a signed 32-bit integer. The reader refuses a range here. | Unset: the top queue, holding every priority above the others (one queue at most) |
| `size` | The most tickets of those bands in one host, from 1 to 65535, and at most a written cap. | Required |
| `timeout_ms` | The longest a ticket of those bands waits, from 1 to 3599999. | Required |
| `limit_percent` | The percent of each worker's ceiling under which those bands' requests pass, but for a starved ticket: a whole number, 1 to 100, at most that of the queue above. | `100` |
| `starvation_threshold_ms` | The age at which the first waiting ticket of those bands is starved, from 1 to under the queue's `timeout_ms`. | Unset: no ageing |
| `order` | Which waiting ticket of a band goes next: `fifo`, `first-fit`, `best-fit`, `smallest-first` or `tenant-fair`. | `fifo` |
| `can_preempt` | Whether a request of those bands that would wait puts one placed request of a lower queue out. `true` only over a queue that writes a `preemptible` other than `never`. | `false` |
| `preemptible` | How far a put-out reaches into the queue's own placed requests: `never`, `before_first_byte` or `always`. | `never` |

- `metrics` names no `candidate.` name other than `candidate.in_flight`, and pairs `request.prompt_tokens` or `request.max_output_tokens` with at least one worker metric or signal limit.
  Every multiplier is above zero, and a signal's value under zero counts as zero: a worker's load is a sum of parts that are not negative.

- A load limit of the `single` role takes one name more, `sent.uncached_tokens`.
  A send counts there at the tokens its worker still has to compute, and a held request at its estimate of that.

- A `prefill` or `decode` load limit also takes it when `pd-pair` and `epd` bindings alone name the admission, locally or at a controller.
  In `decode` it reads whole tokens.
  Any other role refuses it: [A request's size](admission.md#a-requests-size).

- A spec whose load limit reads that name at a depth of 256 blocks or fewer gets one warning at its start, as a match by the estimate does.

- With only reports or signals, leave out `scheduler`.

- A `load.` metric reads the latest record at any age.
  A load limit that reads a signal needs that signal's `max_age_ms`.

- A load limit whose `limit` is a signal counts no worker whose value reads zero or less, as `has-room` gives such a worker no room.

- An admission states `load_limits`, `rate_limits` or both.
  One that is on with neither is refused.

- Load limits may stand without a scheduler.
  When a scheduler is written, each non-`encode` role under `load_limits` needs a limit with a `sent.` metric, or `candidate.in_flight` on `single` or `prefill`.

- Six words of the old admission layout are refused at their paths, with a message naming the new field.
  [The field reference](spec-field-reference.md#the-six-words-of-the-old-layout) lists them and a seventh outside an admission, the `capacity` of a `has-room` rule.

- A queue holds its priority and every number down to the next lower queue's priority.
  The lowest queue holds every number below its own.
  One queue may leave `priority` out: the top queue, holding every number above the others.
  A request whose band no queue takes is never held.

- A request above the highest queue is placed at once, even at a full load limit, and takes no ticket.
  To hold every request, leave `priority` out on the top queue.
  A rate limit still counts it and may refuse it with its own status, 429 by default.

- To hold only the bands under 0, as the old layout did by default, write `priority: -1` on the queue.
  A lone queue with no `priority` holds band 0 and every band above it too; beside `priority: 100` it holds 101 and up.

- No two queues of a scheduler may state the same priority.
  One queue at most states none: the top queue, which holds every priority above the others, and every priority where it stands alone.
  A scheduler lists eight queues at the most.

- The scheduler's cap bounds the tickets of every queue together.
  It is the scheduler's `size`, or the sum of the queues' sizes where it writes none.
  Under a written `size` the queues' sizes may sum to more than it.

- A queue at its own `size` is refused as at a full hold, and counted as `band-full` while the hold has room.

- Under a controller a queue's `size` is the fleet's, as the scheduler's cap is.
  Where its controller gives no answer, a gateway bounds its own tickets by each queue's `size` too.

- An example of `limit_percent`: a worker's ceiling is 10, and the lower queue writes `limit_percent: 80`.
  For that queue's bands the worker is overloaded from a load of 8 on, and the last 2 stay free for the bands above.

- A band's mark on a worker is its queue's `limit_percent` of the worker's ceiling.
  A worker is overloaded for a band at that mark, and reopens at `reopen_at_percent` percent of it.

- No queue states a higher `limit_percent` than the queue above it: the same percent is taken.
  A queue that leaves the word out states 100, so it is refused under a queue that states less.
  The highest queue may state less than 100, and so may a scheduler's one queue.

- An idle worker has capacity for every band.
  A request may pass on arrival even when its size exceeds its band's mark.

- Under a controller a band's mark is one number for the fleet.
  With no controller each gateway takes it inside its `share`.

- A pushed spec that changes `queues` puts no ticket out, and each ticket keeps the wait it was told.
  The later queues count the tickets that wait, each by its band.
  A queue over its later `size` takes no new ticket until enough of them leave.

- Once a queue's first ticket has waited `starvation_threshold_ms`, it is starved.
  Only that ticket is asked its age: tickets behind it wait.
  At most one aged bypass per queue promotes per `starvation_threshold_ms`, lowest band first.

- Once per queue per `starvation_threshold_ms`, a starved ticket with capacity takes its turn ahead of higher bands and arrivals.
  Where none does, or during cooldown, the order goes on without bypassing.
  A starved turn that is taken up counts as `aged` among the tickets' ends.

- Without higher-band competition, a starved ticket that fits its queue's `limit_percent` and size check books there and rechecks on return.
  Otherwise, once per interval, it uses each worker's whole ceiling and skips both its queue's `limit_percent` and the size check of `first-fit` or `best-fit`.

- A queue that states no threshold does not age.
  A threshold stands under its queue's `timeout_ms`, since a ticket ends at that wait.

- A ticket fits where each pool on its road has a worker with capacity for its band.
  `fifo`, `smallest-first` and `tenant-fair` ask no more of a ticket.

- `order: first-fit` and `order: best-fit` also set the ticket's part against one worker's remaining capacity, in each pool on its road.
  The same worker must have room under every limit that counts sends.
  The ticket order checks current loads, including picks awaiting dispatch.

- Under `order: first-fit` a queue's turn reads on where its first ticket does not fit.
  It reads the queue's first 32 tickets at the most, and each one that fits takes its turn.

- Under `order: best-fit` every turn of a queue reads its first 32 tickets again.
  Of those that fit, the one leaving the least room under the tightest load limit goes.
  A tie goes to the earliest.

- For each limit that names a `sent.` metric or `candidate.in_flight`, take the worker with the most room for the band.
  The tightest limit leaves the smallest fraction of that worker's mark.
  Ties follow role order (`single`, `prefill`, `decode`, `encode`), then list order.

- Where no load limit can be the tightest, the tickets that fit tie, and the earliest goes, as under `first-fit`.

- Under `order: smallest-first` the smallest ticket in the queue that fits takes the turn, and a tie goes to the earliest.
  A turn reads the queue's 32 smallest tickets, and each one that fits takes its turn.
  Where one went, the turn reads the 32 smallest that then wait.

- A ticket's size is its tokens left to prefill where a load limit of the admission reads them, and else its prompt's tokens.
  So a long prompt that a worker holds already goes ahead of a shorter one that no worker holds.

- Under `smallest-first`, where none of the queue's 32 smallest tickets fits, its earliest ticket takes its turn if it fits, as under every order.
  So a ticket outside those 32 can go, as where one load limit reads the tokens left to prefill and another the prompt's tokens.

- Behind a controller's change of leader, a ticket that the new leader files ahead of a waiting one is not ordered by size.
  While it is the queue's earliest, the queue goes by arrival.

- Under `order: tenant-fair` a queue's tenants take turns in a ring, each with its earliest ticket.
  The next tenant whose earliest ticket fits takes one turn and goes to the ring's back.
  A tenant whose earliest ticket does not fit keeps its place.

- A ticket's tenant is its request's, as `match.tenant` reads one.
  Requests that state no tenant share one line, which takes turns as one tenant.
  A host that states no tenant refuses the word as not in this build, as it refuses a rate limit by tenant.

- A pass goes down the ring once: it ends at the ring's end, or once 32 tenants gave no turn.
  A tenant that took a turn stands at the ring's back, where the pass comes to it again.

- Behind a pass the queue's earliest ticket takes its turn if it fits, as under every order.
  So a ticket that the pass did not look at can go.

- Such a ticket is one whose tenant stands behind 32 tenants that gave no turn, or one that stands in no line.

- A ticket stands in no line where it was filed while the queue said another order, or ahead of a waiting one behind a controller's change of leader.
  While such a ticket is the queue's earliest, the ring gives no turn.

- Under `smallest-first`, after each aged or half-timeout turn at a queue's head, up to 3 smaller tickets may go before the next arrival-order turn.
  Where a higher queue waits or arrives, only an aged ticket may interleave, subject to the queue's aged rate cap.

- Under `first-fit`, `best-fit` and `tenant-fair`, no ticket passes one that waited half of its queue's `timeout_ms`, rounded up to a whole millisecond.
  Past that age those orders go by arrival until that ticket leaves.

- `starvation_threshold_ms` is optional under every order.
  It promotes ahead of higher bands, and under `smallest-first` also starts the 1:3 interleaving inside the queue.

- Except for a starved ticket, no lower queue goes where no ticket of the highest waiting queue fits.
  A request that arrives takes a ticket behind the waiting ones in its queue, and the order may then choose it.

- `can_preempt` acts only on a request whose host waits for that word.
  An SMG gateway waits for it: the hold's guide says [which requests it never puts out](hold-low-priority-requests.md#which-requests-it-holds).

- A queue's `preemptible` says how far a put-out reaches into its own requests: `never` where it writes none.
  Under `before_first_byte` a request is put out while its client has received nothing.

- The word has no effect where no queue over the queue writes `can_preempt: true`.
  Such a spec loads, and the engine warns of the word at its start, by the word's path.

- Under `always` a request is put out at any time, where its host keeps waiting for a put-out behind the first byte.
  A request that is put out behind its first byte ends: its host ends the stream with an error.

- An embedded host can put a request back if it is put out before its first byte.
  It stands first among the waiting requests of its queue.
  No ticket of its queue passes it, and it is not put out again.

- The ticket of a put-back is filed over the queue's `size` and the scheduler's cap.
  Its longest wait is the queue's `timeout_ms` under the spec in force, less what the request waited on a ticket before.

- The standalone SMG gateway and controller read `always` as `before_first_byte`.
  Before the first data frame, a standalone gateway re-queues on a `single` binding, over gRPC, without a client `rid`.
  Other paths and refused put-backs hold the 200 head back and answer 503 `policy_preempted`.

- A host that stops watching at the first byte calls `Preemptible::commit` before sending it.
  If the call succeeds, no later arrival can put the request out, even while the host still holds the wait.

- An arrival puts one request out, and only where its ticket stands first in its order.
  It puts out a request that has sent nothing, then the lowest queue's, then the one placed last, among 32 looked at.

- The room is not kept for the arrival: the end of the request put out hands the room to the first waiting ticket.

- A limit that sums `load.` and `sent.` metrics can still count the evicted request in the worker's last report.
  The next report can then free room.

- So a queue that says `can_preempt` beside such a load limit states a `timeout_ms` over its host's report interval and a second.

- A report sampled ahead of that request's send and told behind its end holds the room too, under any load limit.
  A worker that reports no more holds it for as long as the load limit counts it.

- A ticket looks once, at its filing.
  A request that gives up and asks again before the room went on can put a second request out.

- An arrival that lacks room on a load limit whose sends count under a profile's `sent_ttl_ms` puts nobody out.
  No send's end frees room there.

- Under load limits of `sent.` metrics alone, a request put out whose send a report already let go frees no room at its end.
  It was put out for nothing, and the arrival waits on.

- A limit with no `sent.` metric or `candidate.in_flight` never causes preemption.

- A request put out whose worker the load limit counts no more frees no room.

- Under `sent.uncached_tokens` an end frees the request's real remainder, which can be less than its booked estimate: the room is then owed.

- A limit states one amount at least, of the six.
  Under a limit by tenant, no-tenant requests share one default fallback budget, and tenants past 65,536 share another.
  Named tenant overrides apply to neither fallback budget.

- A budget of one kind of token runs in a host's own process and under a controller: [the rate limit](rate-limit.md#kinds-of-tokens) says what each kind is.

- A binding names an admission of the section: `admission: NAME`.

- Each role listed under `load_limits` belongs to that binding's plan.

- A load limit of the `encode` role reads what the encoders of an `epd` binding report, and names no `sent.` metric.

- Encoder limits steer selection without holding tickets.
  The gateway and standalone service supply encoder lists for requests with items.

- Under a model with no encoder such a load limit closes nothing.
  Its requests with no item are judged by their pair's load limits alone.
  One with an item passes, and its decision finds it no encoder.

- Where the bindings that name it list `labels`, a load limit counts the workers of its role that carry the labels.
  No report or send of another worker moves it.

- The bindings of one plan that take one model's requests name one admission among them.
  Each names it, or names none.

- The bindings of one admission that take one model's requests state the same `labels`.

- Their profiles of one side state the same `sent_ttl_ms` and `sent_report_delay_ms`.

- An admission with no load limit keeps no order.
  A binding that names it counts as naming none in these three rules.

- A spec with no admissions is unchanged, and so is its digest.

An admission that is on is refused as not in this build in these cases:

- In a build without the `in-process` feature, which holds no engine over worker lists.

- A written `scheduler`, under a host that does not hold requests.

- A limit's `mode: enforce`, where an amount times a `share` written as a number is under 1.

- A load limit of the `encode` role that names a `sent.` metric.
  No count takes an encoder's send.

- Two bindings that name it whose profiles of one side state another `sent_ttl_ms` or `sent_report_delay_ms`, where it has a load limit.

- A limit by `tenant`, under a host that states no tenant.

- A queue's `order: tenant-fair`, under a host that states no tenant.

The specs below write only the words that they need, and each word left out reads its default.

```yaml
apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
admissions:
  batch:
    load_limits:
      single:
        - limit: 4
          metrics:
            - name: load.queued
            - name: sent.requests
    scheduler:
      retry_after_s: { min: 10, max: 30 }
      queues:
        - priority: -1
          size: 500
          timeout_ms: 60000
bindings:
  - match: { model: "*" }
    profile: default
```

Here the spec lists one admission, and no binding names it.
The admission is off, so it changes no decision.

A binding that names the admission switches it on.
Because its admission writes a `scheduler`, it asks to hold requests, so the stock catalog refuses `scheduler`.

<!-- refused -->
```yaml
apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
admissions:
  batch:
    load_limits:
      single:
        - limit: 4
          metrics:
            - name: load.queued
            - name: sent.requests
    scheduler:
      retry_after_s: { min: 10, max: 30 }
      queues:
        - priority: -1
          size: 500
          timeout_ms: 60000
bindings:
  - match: { model: "*" }
    profile: default
    admission: batch
```

```text
admissions.batch.scheduler: a scheduler, under a host that holds no request is not in this build
```

An SMG gateway runs this spec with its priority scheduler off.
Omit `scheduler` to steer placement with `load_limits` alone without holding requests.
Its metrics endpoint shows what each admission counts: [Admissions](metrics.md#admissions) lists the ten families.

The standalone service also runs this admission.
Its engine's load limits read each publication of its own load monitor, and its metrics page shows the same families.

An admission may state limits alone.
Here each tenant has 600 requests and two million tokens a minute, and all tenants together have thirty million tokens.
No binding names the admission, so it is off and nothing is counted:

```yaml
apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
admissions:
  shared:
    rate_limits:
      - requests_per_minute: 600
        tokens_per_minute: 2000000
      - shared: true
        tokens_per_minute: 30000000
bindings:
  - match: { model: "*" }
    profile: default
```

Both limits default to `mode: count-only`, and the first gives each tenant its own budget because it omits `shared`.

[The admission step](admission.md) is the hold's design.
This section is five of its pieces: its shape, the load limits, a gateway's reads, the hold, and the gateway's hold.
A controller's own load limits are the first part of its sixth.
[The rate limit](rate-limit.md) is the limit's design, and this section is the shape of its list and its counter under `count-only`.

## Tenants

`tenants` lists the tenant ids that bindings and canaries can name, and may state each tenant's own priority and its cap.
An entry that states neither only lists its tenant.

A request's priority band is a signed 32-bit number.
The engine keeps a priority table under a spec that states a priority or reads one.
A spec states one where an entry of `tenants` writes `priority` or `max_priority`, or where `view.priority` differs from its defaults.
A spec reads one where a binding uses `match.priority`, an admission queues requests, or a load-limited spec runs a plugin or a host-added stage, or on a gateway with `--grand-central-address`.
Under any other spec a request keeps the number its host states.

With the table, the engine takes the first number stated in this order.

1. Look up the value of the request header named by `view.priority.header` in `view.priority.values`.
   Trim the value and ignore ASCII case when comparing it.
   A missing header or a value outside the table states nothing.
   A value mapped to 0 states 0.

2. Use `PlaceRequest::priority` if the host sets it to a nonzero number.
   An SMG gateway leaves it at 0 and hands the engine the request's headers.

3. Use `priority` from the request's own entry in `tenants`.
   If the entry or its `priority` is missing, use the `priority` of the `"*"` entry.
   A request with no tenant uses that entry too.

4. Use `view.priority.default`.

The engine then cuts that number to the tenant's cap, if one is written.
The cap is the tenant's own `max_priority`, or the `"*"` entry's `max_priority` where absent, with no cap when neither is written.
Listing a tenant without `max_priority` leaves its cap unchanged.
A request may lower its priority freely and may raise it only as far as its cap.
A binding's `match.priority`, an admission's queues and counts, a plugin's view and a gateway's own ticket under a controller all use the cut number.

With `view.priority` unwritten, the header is `x-smg-priority` and the default is 0.
The table reads `system` as 200, `interactive` as 100, `default` as 0 and `bulk` as -100.
With no `max_priority` anywhere, every value in the table can be claimed without writing `tenants`.
To cap all tenants at a lower ceiling, write `tenants: { "*": { max_priority: 0 } }`, and give named tenants higher caps where needed.
A named cap binds only requests of that tenant, so also set a `"*"` cap at or below it if a caller can drop its tenant identity.

At startup the engine lists in one warning any entries in `view.priority.values` whose numbers stand above every cap in the spec.
No request can claim those numbers.

A spec can name its own header and values, and a tenant can have a priority of its own.

```text
view:
  priority:
    header: x-urgency
    values: { rush: 100, batch: -20 }
    default: 0
tenants:
  "auth:team-a":
    priority: -10
    max_priority: 0
  "*":
    max_priority: 100
```

The wildcard cap holds tenants without a cap of their own to 100, while still allowing `rush` to reach 100.
For `auth:team-a`, `rush` is cut to 0, an unmarked gateway request gets -10 and `batch` keeps -20.

- List every id a binding names in `match.tenant` or `canary.tenants` under its own key.
  It is found as `match.tenant` finds one: by its fingerprint, and byte for byte where the request states its text.
  An empty id is refused.
  Up to 65,536 ids may stand beside `"*"`.

- A tenant's `priority` and `max_priority` are signed 32-bit integers.
  The spec refuses a tenant's written `priority` above its cap.

- The section stands with an admission or with none.
  A `priority` or a `max_priority` under a named id needs a host that states tenants.
  Under `"*"` it needs no word from the host, and either needs the `in-process` feature.
  An entry that states neither asks nothing.

- A host built on the core engine alone, without the `in-process` feature, holds no priority table.
  It refuses `match.priority` and a written `view.priority` as not in the build.

- A gateway under a controller sends the number its request asks for, before the cut.
  The controller applies its own cap and counts the cut at the request's first decision.
  Where the gateway decides alone, it applies its own spec's cap.

- An SMG gateway holds each id to its two rules for a tenant id, as it holds a canary's `tenants`.
  A refusal names the path `tenants`, the id and the reason.

- The priority header follows the name rules of `view.headers` and can stand outside that list.
  Its table holds at most 64 values, each nonempty and unique after trimming and ignoring ASCII case.

- With `--policy-spec`, the scheduler's flags set no cap on placement.
  The same rule holds for [edits to the file](run-in-the-gateway.md#edit-the-file-while-the-gateway-runs) and for specs pushed by a controller.

The engine counts a request at its first decision if it lowers the requested priority to the tenant's cap.
[A tenant's highest band](metrics.md#a-tenants-highest-band) has the counter.

## Bindings

A *binding* says which requests a profile serves.
Bindings are ordered, and the first match wins.

```yaml
apiVersion: smg.policy/v1
profiles:
  chat:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
  batch:
    filter: [healthy]
    pick: round-robin
bindings:
  - match: { model: "batch-*" }
    profile: batch
  - match: { model: "*" }
    profile: chat
```

Here a model whose id starts with `batch-` uses the `batch` profile.
Every other model uses `chat`.

A binding's `match` has six fields.

| Field | What it takes | Default |
|---|---|---|
| `match.model` | An exact id, `prefix*`, `*suffix` or `*`. | `*` |
| `match.prompt_tokens` | The prompt's size, from `min` to `max`. Write one bound or both. | Unset: every size |
| `match.uncached_tokens` | The request's estimated uncached tokens, from `min` to `max`. Only a host whose engine takes the estimate takes it. | Unset: every request |
| `match.header` | The `name` of a header in `view.headers`, and the `values` that match. | Unset: every request |
| `match.tenant` | One id listed in `tenants`. Only a host that states tenants takes it. | Unset: every request |
| `match.priority` | The [cut priority band](#tenants), from `min` to `max`, under every catalog. It needs the `in-process` feature. | Unset: every band |

Every field in a binding's `match` must hold for the request.
A single request passes over a binding of `pd-pair` or `epd`.
The first binding that takes a request decides it, and a later one is not read.
A request that no binding takes is declined, as a request for a model that no binding names is.

An empty `bindings` list works with one profile.
That profile then serves every model under the plan `single`.

Under the SMG gateway a realtime session's set-up is a `single` request of its model.
No field of the spec names a set-up as such.
A [header match](#a-header) on a header that only the set-up carries, such as a WebSocket set-up's `upgrade`, can tell it apart.

A binding holds more than its match.
The sections below cover the five match fields beyond `model`: the prompt's size, the estimate, a header, the tenant and the band.
Then come a binding's labels, `overload` and `sessions`, the spec's routing key, and a binding's `compare`, `shadow`, `canary`, `override` and reserved fields.

| Key | What it sets | Section |
|---|---|---|
| `profile` | One name under `single`, or a map naming every side under `pd-pair` or `epd`. | [Plans](#plans) |
| `plan` | Which roles one decision fills. | [Plans](#plans) |
| `labels` | The labels each worker must carry. | [The workers' labels](#the-workers-labels) |
| `admission` | The name of an entry in `admissions`. | [Admissions](#admissions) |
| `overload` | The binding's settings for the overload check. | [Overload](#overload) |
| `sessions` | The name of a rule under `sessions`. | [Sessions](#sessions) |
| `compare` | A second profile that decides next to the live one, and is only counted. | [A compare profile](#a-compare-profile) |
| `shadow` | The workers that get a copy of the binding's requests. | [A shadow](#a-shadow) |
| `canary` | A second profile that decides a share of the requests. | [A canary profile](#a-canary-profile) |
| `override` | Whether a request may name the profile that decides it. | [A request that names its profile](#a-request-that-names-its-profile) |

A host's own calls for keys and compare profiles stand on [the embedding page](embedding.md#keys-and-compare-profiles-a-hosts-calls).

### The prompt's size

A binding can take requests by the size of their prompt.

```yaml
apiVersion: smg.policy/v1
profiles:
  long:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
  short:
    filter: [healthy, not-tried]
    pick: round-robin
bindings:
  - match: { model: "chat-*", prompt_tokens: { min: 4096 } }
    profile: long
  - match: { model: "chat-*" }
    profile: short
```

Here a `chat-` request with a prompt of 4096 tokens or more uses `long`.
Every other `chat-` request uses `short`.

- Both bounds are inclusive.
  A bound left out is open: `{ min: 4096 }` has no upper bound.

- The size is the count of the request's token ids, or the count its host states.
  A request of text alone is sized by its text's bytes over four.
  A request with no prompt has size 0.

- A spec that states the field makes its host read the size of every request.

### The estimated uncached tokens

A binding can take requests by how much of their prompt no worker holds yet.

```text
bindings:
  - match: { model: "chat-*", uncached_tokens: { min: 4096 } }
    profile: cold
  - match: { model: "chat-*" }
    profile: warm
```

Here a `chat-` request whose estimate is 4096 tokens or more uses `cold`.
Every other `chat-` request uses `warm`: a short prompt, and a long one that a worker holds most of.

- Both bounds are inclusive, and a bound left out is open.

- The estimate is the prompt's size less the deepest prefix that a worker of the request's list holds.
  The engine reads that prefix in the model's index of cache events, in whole blocks.

- A pair's estimate reads its prefill list: a prefill computes the prompt.
  What a decode holds is not read.

- An encode request's estimate reads the prefill list of its three lists, whether it states an item or none.
  What a decode or an encoder holds is not read.

- Where the index names no worker of the list, the estimate is the whole prompt.
  So it is for a prompt of text, and for a model whose host hands no such index.
  A request with no prompt has the estimate 0.

- The engine takes one estimate for a request's match, at the call that places it.
  Every decision of that call reads the same number.
  A retry is a new call and takes a new estimate.

- A request that names its worker by the spec's target entry takes no estimate.
  Every decision of its call is matched by its whole prompt.

- A request that an admission holds keeps the depth its estimate read with its ticket: the blocks of its prompt that a worker held.
  The call that places it at its ticket's turn estimates it from that depth, by the model's block size then, and looks no holder up.

- What the index learned while a held request waited moves it to no other binding.
  A ticket issued under a spec with no such match keeps the depth zero.
  Where a spec pushed while it waits states the field, its request's estimate at its turn is the whole prompt.

- A pair's decode that is picked after its prefill takes no estimate.
  Its call is decided by the depth that the pair's first call read, whatever the pair's own prefill stored since.
  A pair placed under a spec with no such match keeps the depth zero, as a ticket does.

- The estimate reads no deeper than `view.max_block_hashes` blocks of a prompt: 4,096 by default.
  What a worker holds past that depth counts as uncached, so a longer warm prompt reads as nearly whole.

- A spec that states the field at a depth of 256 blocks or fewer gets one warning at its start, and a gateway's [`--check-policy-spec`](run-in-the-gateway.md#check-the-file-before-a-start) prints it.
  The warning says the depth in blocks.

- A spec that states the field makes its engine hash every request's prompt whole and look its deepest holder up.

Only a host whose engine takes the estimate takes the field.
The engine's placing calls take it, and their sum says so: `StageRegistry::asking_by_placing_calls`.
An SMG gateway says that sum.
The standalone controller takes the estimate too, on a binding of any plan.
Every other host refuses the field as not in this build.

In a host's own process the field stands on a binding of any plan: `single`, `pd-pair` or `epd`.

There the field stands beside `override: allowed`.
A request that names its profile is estimated once, where the binding that takes it is looked up, and its decision goes by that number.

Under the standalone controller the field stands on `single`, `pd-pair` and `epd` bindings, beside `override: allowed` too.
No frame carries an estimate, so the controller takes one where it decides the frame.
It reads the frame's block hashes in its cache-event index over the model's workers (for pairs and `epd`, the prefill list).

- A pair's decode that is decided after its prefill takes no new estimate: it reuses the estimate stored from the pair's first call.

- A frame is made where no estimate is taken.
  Its key and its places on a hash ring are read off the binding that its whole prompt finds.

- So two bindings that the estimate tells apart read the same key sources, and their profiles read a hash ring alike or not at all.
  The controller refuses a spec where they differ, by the later binding's `sessions` or `profile`.

- Where one binding's canary states a hash ring place of its own, every binding the estimate tells apart has a canary reading that ring alike.
  The controller refuses a difference at the later binding's `canary.profile`, or `profile` where it names none.

- A prompt over a binding's `max` finds no binding where its frame is made, unless a later binding takes every request.
  Such a frame states no key and no ring place, so the controller refuses a key, a profile's ring, or a canary's own ring at `canary.profile`.

- It refuses a key by `view.routing_key` where the spec names the block, and by the binding's `sessions` where it does not.

- A block is of the size the frame states, which is its gateway's.
  With `view.block_size` unset, a gateway uses the size its controller told last, else 16; an explicit `view.block_size` wins.
  With another size no block matches the controller's index, and the estimate is the whole prompt.

- A gateway that decides a request itself, where no answer comes in time, estimates it by its own index.
  That index hears no worker of the controller's list, so the request counts whole there.

- A held request keeps its depth with its ticket there too, and a kept decision record names the binding that the estimate found.

The match's estimate reads the index of cache events alone in this build.
It reads no record of sent prefixes and no tree that a host lends.
Under a hash index whose host lends a placement map, it reads the whole prompt.

### A header

A binding can take requests by a header.

```yaml
apiVersion: smg.policy/v1
view:
  headers: [x-tier]
profiles:
  reserved:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
  shared:
    filter: [healthy, not-tried]
    pick: round-robin
bindings:
  - match: { model: "*", header: { name: x-tier, values: [gold, silver] } }
    profile: reserved
  - match: { model: "*" }
    profile: shared
```

Here a request whose `x-tier` header is `gold` or `silver` uses `reserved`.
Every other request uses `shared`.

- `match.header` names a header that `view.headers` lists.

- With `values`, the header must equal one of them byte for byte.
  With none, the header only has to be present.
  A value listed twice is refused.

- A header with an empty value is present.
  A header whose value is not text counts as absent.
  Where a request sends the header twice, the first one is read.

### The tenant and the priority band

A binding can take requests by their tenant or by their priority band.
Only the tenant match needs a host that states the tenant.

- `match.tenant` is one id listed in `tenants`, compared byte for byte.
  A request with no tenant matches no such binding.

- `match.priority` is a range of priority bands.
  Both bounds are inclusive, and a bound left out is open.
  The range reads the request's priority after the [tenant's cap](#tenants).

- The standalone service reads the tenant and requested priority from each client's frame.
  It applies its tenant's cap to the number in the frame.
  It checks no caller: a frame's tenant is what its client's own check resolved.

- The service accepts a spec with a tenant match even when its clients state no tenant.
  Their requests pass that match and go to the next binding that takes them.

- A host that embeds the engine declares [`stating_tenants`](extending.md#what-a-host-says-on-its-catalog) for tenant matches.

An SMG gateway states the tenant and passes the request's headers to the engine.
It does this for single requests and for pairs over HTTP or gRPC.
A tenant id is the gateway's own key for the caller, in one of four forms.

| Form | The caller |
|---|---|
| `auth:<id>` | A caller with a tenant API key: the key's tenant id. A caller with the shared API key: the key's SHA-256, in hex. |
| `header:<value>` | The value of the trusted tenant header. |
| `ip:<address>` | A caller known by its address alone. |
| `anonymous` | A caller the gateway knows nothing of. |

A tenant API key is written as `tenant_id:key`, with `--tenant-api-key` or in the file that `--tenant-api-keys-file` names.

With the default priority table, `priority: { min: 100 }` takes `interactive` and `system` requests unless a tenant cap lowers them below 100.
Write `tenants: { "*": { max_priority: 0 } }` to cap unlisted callers below 100, and raise named tenants' `max_priority` where needed.

The gateway refuses two kinds of tenant key, at its start and in a spec its controller pushes.
Each refusal names the field's path, its value and the reason.

- A `match.tenant` outside the four forms.
  An id or header value must be 1 to 200 bytes with no surrounding whitespace.
  Header values allow printable ASCII and tabs.
  An IP address must use its canonical spelling.

- A `header:` key while `tenant_resolution.trust_tenant_header` is off: `--trust-tenant-header` switches it on.
  No request has that form then.

Each id of a canary's `tenants` is held to both rules, under the path `canary.tenants`.

A priority range can match any number the spec gives a request after its cap, including numbers outside the four default bands.
The [gateway guide](run-in-the-gateway.md#what-your-flags-already-mean) describes the caps a gateway writes when it builds the spec from its flags.

The gateway matches `tenant_policies` in the `--priority-scheduler-config` file by exact tenant key and accepts `header:` keys only with `--trust-tenant-header`.
In that file `"*"` matches no caller, so use `--priority-scheduler-default-max-class` for unlisted tenants.
Startup with `--priority-scheduler-enabled` and the `--print-policy-spec` command both reject invalid settings, including keys no caller can hold.

When building a spec from flags or starting the scheduler after validation, the gateway warns and skips unreachable keys.
Valid caps and the default still apply.
A supplied spec needs no scheduler settings for `match.priority` or an admission with load limits.

The gateway checks each spec it puts in force against the serving identities then in use.
It warns if a queue lies above the highest band any new request can reach under the spec's priority table and caps.

The gateway passes these facts to the engine.

- A tenant is compared by a 64-bit fingerprint of its key.
  The gateway hands the engine no text of it, and a plugin sees the fingerprint alone.
  Where the gateway asks its controller, the ask states that fingerprint and the band, and no text of the key.

- A plugin sees the tenant's fingerprint when a binding or canary matches by tenant, or an active admission counts or orders by tenant.
  It sees it too when an entry of [`tenants`](#tenants) under a tenant's id writes `priority` or `max_priority`.

- A plugin's priority is the same cut number that a binding or an admission reads.

- A request of a route that resolves no tenant states no caller, as a deep health probe does.
  The priority rules for a request with no tenant apply.

- If the scheduler fails to start, the gateway admits by its plain limit.
  The policy spec still sets the request's priority.

### What a match on the request changes

Five fields read a fact of the request: `match.prompt_tokens`, `match.uncached_tokens`, `match.tenant`, `match.priority` and `match.header`.

- A spec that states none of them costs a request nothing more.

- The engine makes a whole decision for a model whose first binding states one.
  A host that asks for one pick of a picker gets none for that model.

- One kind of spec keeps a plain request's draw of two workers ahead of that decision.
  The engine's placing call finds the request's binding by its model, tenant, priority and prompt size, and that binding's profile draws the worker.

- Each `single` binding of such a spec names a profile like the `power_of_two` preset's: its filters, the `least-load` scorer and the `power-of-two` picker.
  None of them states a `compare` profile, a `canary` or a label.

- No binding of such a spec states `sessions`, or an admission other than report-only load limits ([admission-spec.md](admission-spec.md) names its terms).
  Its `view` lists no header and names no `routing_key`, and it keeps no sample.
  Where a binding says `override: allowed`, no profile of the spec reads who holds a prompt.

- A second kind of spec keeps a plain request's one pick ahead of that decision.
  The placing call finds the request's binding the same way, and that binding's profile picks the worker.

- Each `single` binding of the second kind names a profile that one pick decides, like the `round_robin`, `random` and `passthrough` presets'.
  None of them states a `compare` profile, a `canary` or a label, or names an admission that is on.

- No binding of the second kind states `sessions`, and no stage of the spec counts sends or takes a lease's events.
  Its `view` lists no header and names no `routing_key`, and it keeps no sample.

- Neither kind of spec states `match.uncached_tokens`.
  The estimate is taken of a request that the engine makes, so every request of a spec with that field gets a whole decision.

In this build a spec that states one of the five is refused where it also holds one of these:

| Beside the field | The refusal names |
|---|---|
| A target entry where a request's `match.uncached_tokens` estimate could choose a binding that reads the number and its whole prompt finds none that does. The host states the estimate. | `view.routing_key.sources[M].target` |
| Two bindings of the same requests that do not name one key by `sessions`, in a host whose catalog does not say `keying_by_binding`. | `bindings[N].sessions`, the later binding's |
| A binding whose `compare` profile has `prefix-affinity` or `warmup-slice`. | `bindings[N].compare` |
| A second `consistent-hash` profile of another rule for one model's requests, in a host that lends its ring and makes its own requests. An SMG gateway is no such host. | `profiles.NAME`, the later name |
| Two sides of one `pd-pair` or `epd` binding with `consistent-hash` of two rules, in any other host. | `bindings[N].profile.SIDE`, the later side in the order `decode`, `encode`, `prefill`: a pair's `prefill` |
| A second profile with `consistent-hash` that no binding names, in a spec where no binding says `override: allowed`. | `profiles.NAME`, the later name |
| Two `single` profiles that read different holder rows for one model, in a host whose catalog does not say `asking_by_placing_calls`. | `bindings[N].profile`, the later binding |

Two bindings that one model's requests can take can each name a `consistent-hash` profile of its own rule: heads at two `prefix_tokens`, or heads beside the routing key.
So can a binding's compare profile, and a profile a request names where a binding says `override: allowed`.
A `single` binding's `canary` profile may read the ring by a rule of its own too.
The two sides of one `pd-pair` or `epd` binding read it by one rule.
A second profile that no binding names and no request can name is refused, whatever its rule.

Every request of a model that can take a ring profile is stated its places on the ring: its heads', or its routing key's.
Where the model's bindings read the ring by two rules, a request is stated the places of its own binding's profile.
A request that a profile with no ring decides reads none.
A ring by the routing key places the key of the binding that takes the request.
A compare profile of another rule than its binding's own profile places by a ring of its own.

An SMG gateway and the standalone service take two such bindings.
Through the service a frame states one list of ring places, by the profile that decides its request: the routing key's place, or the places of its prompt's heads.
That profile is the request's own binding's, or the one the request names.
One binding differs: where its own profile places a routing key by its own text, a named request's frame states that key's place alone.

A `pd-pair` or an `epd` binding that names no canary may name a ring profile on a side.
A pair's side walks the ring from the place its request states, and an encode side places each item from where the item's text stands.
On a pair's side a ring by the routing key places the key of the request's own binding.
A request may name a ring profile under such a binding that says `override: allowed`: the ring then places both sides of its pair.

Profiles with `prefix-affinity` or `warmup-slice` can share one model's holder table if they read the same rows.
Profiles that read sent prefixes share the model's record.
Different models can use different rows.

Two such profiles read the same rows where these match:

- Their filters.
  The engine compares the filters it builds itself: two profiles that hold a filter of another kind can be refused though they hold the same.

- The rows each is named: every holder, a `sample` of the same size, or none.
  A profile with a plugin stage is named none.
  [`best` with a sample](stages.md#best-with-a-sample) says which stages keep a profile on its sample.

- The `source` of `prefix-affinity`, and its `accounting_ttl_ms` under `source: merged`.
  Another source reads no time.

- The `secs`, `blocks` and `thin_ratio` of `warmup-slice`.

A profile that draws a `sample` is still named every holder where its `prefix-affinity` sets a `temperature` or a `decay` above zero, or an `accounting_ttl_ms` above zero under `source: merged`.

The rest can differ.
Every `weight` can, and so can the `threshold` and `spill` of `prefix-affinity` and the `share`, `divert_every` and `miss_share` of `warmup-slice`.
A `temperature`, a `decay` and the other scorers can differ where both profiles are still named the same rows.

For `single` bindings, a host that asks by the placing calls, including an SMG gateway, can keep separate tables.
The deciding profile's filters, sample, source and warm-up rule select the rows.
Other hosts refuse the later binding if the profiles need different rows.
A profile that no binding names counts for no model.

Separate tables have three limits.

- What the engine keeps of sent prompts is the model's: one record, and one tree or map its host lends.
  A profile with `source: merged` or `source: predictor` writes its sends there and reads the other's.
  One with `source: index` writes none, and reads cache events alone.

- Each profile's `warmup-slice` diverts its own share of its own requests.
  So a warming worker can take both shares.

- The host reads one more table of the model's workers for each such profile, once a second while that profile's requests come.

A `single` or prefill profile that reads no holders records no send.
Other profiles can learn of that prompt from workers' cache events.

A binding of such a spec can name a `canary`.
[A canary profile](#a-canary-profile) says how its requests are drawn there.

A binding of such a spec can say `override: allowed` too.
[A request that names its profile](#a-request-that-names-its-profile) says which binding's word counts there.

A binding of such a spec can name a sessions rule.
A host whose catalog says `StageRegistry::keying_by_binding` lets bindings that can take the same request name rules of two keys.
Any other host holds them to one key.
[Sessions](#sessions) says how its keys and its pins go there, and which hosts say the word.

Such a spec can name a `view.routing_key` in every host.
[The request's key](#the-requests-key) says how a request's key is read there.

A `single` binding of such a spec can name a `compare` profile.
[A compare profile](#a-compare-profile) says whose is asked behind a request there.

A `pd-pair` or an `epd` binding of such a spec can name a `compare` profile for each side of its pair.
[A pair beside a match on the request](#a-pair-beside-a-match-on-the-request) says whose compare profiles a pair asks there.

### A pair beside a match on the request

A binding under `pd-pair` or under `epd` can state any request field.
A host takes it where the engine runs in its own process, and the standalone service takes it too.
As under `single`, a tenant match needs a host that states tenants, and a priority match works under every catalog.
`match.uncached_tokens` on such a binding needs a host whose engine takes an estimate, including the standalone service: [its rules](#the-estimated-uncached-tokens).

```yaml
apiVersion: smg.policy/v1
profiles:
  long:
    filter: [healthy, not-overloaded, not-tried]
    score: [prefix-affinity]
    pick: best
  short:
    filter: [healthy, not-tried]
    pick: round-robin
  decode:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
bindings:
  - match: { model: "chat-*", prompt_tokens: { min: 4096 } }
    plan: pd-pair
    profile: { prefill: long, decode: decode }
  - match: { model: "chat-*" }
    plan: pd-pair
    profile: { prefill: short, decode: decode }
```

For `chat-` models, `long` prefers a prefill worker that holds the prompt's prefix when the prompt has at least 4096 tokens.
For shorter prompts, `short` takes turns among prefill workers without looking up holders or recording a prefill send.
Both bindings use `decode`, which picks the least loaded worker.

Each `pd-pair` side can use `prefix-affinity` or `warmup-slice`.
For each model, all profiles that read holders on the same side must read the same rows, even in an SMG gateway.
Decode profiles that read holders share their table, including when the host asks for another decode after prefill.

- Each of a pair's decisions is made under the first binding that takes its request: the first one, and a decode picked after its prefill.

- So is the decision of a request with encode items under `epd`.
  That binding's `profile.encode` places each item, and its pair is picked under it.

- Bindings that can take the same requests must agree on the plan but may differ in profiles, canaries, labels, `match` and `sessions`.
  For `pd-pair` and `epd`, they must also agree on `overload` and the [refusal rule](stages.md#when-every-worker-is-overloaded) from profiles, canaries and allowed overrides.

- A fact of a request can choose a pair's decode profile under either plan, beside a `canary` too.
  The canaries of two such bindings may name a decode profile each too: [a canary profile](#a-canary-profile) has the rule.

- A decode picked after its prefill runs the decode profile of the binding its call's request takes, under the spec then in force.
  Where no binding takes that request, the first binding that names the model decides it.
  Its decode profile may then differ from the first decision's.

- Under either plan a fact of a request can choose the labels a pair is held to.
  Each of a pair's decisions holds its sides to the labels of the binding its request takes.

- A request with encode items holds its three lists to the labels of the binding it takes: the prefills, the decodes and the encoders.

- The bindings of one admission that take one model's requests still list the same `labels`.

- A decode picked after its prefill is held to the labels of the binding its call's request takes.
  Where no binding takes that request, it is held to the labels of the first binding that names the model.

- A `pd-pair` or an `epd` binding can name a `compare` profile for a side of its pair there.
  A pair's sides ask the compare profiles of the binding its request takes, and each count is that binding's.
  The pair of a request with encode items asks the same way.

- A decode picked after its prefill asks the decode's compare profile of the binding its call's request takes.
  Where no binding takes that request, it asks the compare profile of the first binding that names the model.

- The spec's [`view.routing_key`](#the-requests-key) reaches a `pd-pair` and an `epd` binding there, in every host.
  Each decision of a pair reads the key by `view.routing_key`, or by the sessions rule of the binding its request takes: a decode picked after its prefill too.

- The pair of a request with encode items reads the key so too.
  The key places that pair's sides alone: each item's encoder is picked by the item's own key.

- An SMG gateway states an encode request's prompt size, its headers and its caller, and its engine takes the estimate.
  So a binding under `epd` matches on any request field there.

- In the standalone service a pair's kept record and its later decode's each name the binding their own frame's facts resolve to.
  A call that states its request again names the pair's own binding.

In this build such a spec is refused where it holds one of these:

| What the spec holds | The refusal names |
|---|---|
| Two profiles that read different holder rows for the same model on the same `pd-pair` side. | The later binding's `bindings[N].profile.prefill` or `bindings[N].profile.decode` |
| An `epd` side whose profile holds `prefix-affinity` or `warmup-slice`. | `bindings[N].profile.prefill`, `bindings[N].profile.decode` or `bindings[N].profile.encode` |
| A side of either plan whose profile holds `consistent-hash`, where its binding names a `canary`, or such a side of that `canary`. | `bindings[N].profile.prefill`, `bindings[N].profile.decode` or `bindings[N].profile.encode`, or the same side under `bindings[N].canary` |
| A `pd-pair` or an `epd` side's `compare` whose profile holds `prefix-affinity`, `warmup-slice` or `consistent-hash`, in any host. | `bindings[N].compare.prefill` or `bindings[N].compare.decode` |
| Two bindings that can take one model's requests, under two plans. | `bindings[N].plan`, the later binding's |
| Two such bindings with two `overload` blocks. | `bindings[N].overload`, the later binding's |

A refusal for `plan` or `overload` also names the earlier binding.
A `pd-pair` or an `epd` binding names a `canary` there under a host that takes a pair's canary: [a canary profile](#a-canary-profile) has the rule of its decode profile.

### The workers' labels

A binding can hold its requests to the workers that carry labels.

```text
view:
  labels: [tier=gold]
bindings:
  - match: { model: "chat-*" }
    labels: [tier=gold]
    profile: reserved
  - match: { model: "chat-*" }
    profile: shared
```

Here every `chat-` request uses `reserved`, on a worker whose `tier` label is `gold`.
The second binding takes none of them.

- `labels` holds the binding's workers to the listed selectors.
  Once the binding takes a request, no later binding is read for it.

- Each entry is a selector that `view.labels` lists, written the same way.
  A worker must carry every one.

- Where no worker of the request's list carries them, the request is shed with no endpoint.
  The shed names `binding-labels`, and a worker that registers with the labels takes the next request.

- A request the engine declines for a subset hint or for its wires is declined ahead of that shed.
  A list of no worker is shed as under any binding.

- A host that asks for one pick of a picker gets none for such a binding.
  The engine makes a whole decision for its requests, with one exception.

- The exception: a binding that states nothing but its labels, under `round-robin`, `random`, `passthrough` or `best`.
  One pick among the workers that carry the labels decides its requests.
  The call that places a request takes it.
  A host's own maker, the standalone service's too, gets a whole decision.

- The pick is their rotation's next turn under `round-robin`.
  Under `passthrough` it is the first of them in the list's order that passes the health tests.
  Under `random` and `best` it is a draw among those that pass, of the calling thread's own sequence.
  A pick names no alternate.

- The exception holds for a profile that one pick decides: no scorer orders a single request's workers, and no filter stands beyond the health tests.
  Under a spec that keeps a sample, or one of whose stages is told when a request is sent or ends, the request is made.

- A request that names its worker by a number counts every worker, the ones the labels leave out too.
  A number that reaches one of those is shed.

- Under `pd-pair` and `epd` the labels hold each list of the request on its own: the prefills, the decodes and the encoders.
  A request with no item is held to no encoder.

- There the shed names the side of the first list that holds no such worker: the prefills, then the decodes.
  A shed for the encoders names no side.

- A hard demand of such a request is judged among the workers the labels left.

- A pair that names a worker counts every worker on each side.
  A number that reaches one the labels leave out sheds the pair under `target-worker`, for that side.

- Where the decode's side alone reads the number, it counts every decode the same way.
  The prefill is the profile's pick among the prefills that carry the labels.
  An encode request named so counts its decodes the same way, and its items go to encoders that carry the labels.

- The standalone service and the SMG gateway take the field.

- A gateway under the service asks it for a single request's worker and for a pair, and the service holds each to the labels.
  The gateway's own engine holds a request it decides itself.

- A sessions rule's pin is followed among the workers that carry the labels.
  A pin on a worker outside them is not followed: the rule places the request among them, and the key keeps both pins.

- A gateway of several routers draws a router family first.
  With Grand Central on, a family none of whose requests a binding places takes no request of the model, where a family of the other kind is placed.

- A model bound to a single plan alone is drawn among the regular families, and a model bound to a pair's among the pair families.
  The draw asks the plan where families of both kinds have weight.
  Where no binding places the model, the pools' sizes stand.

- Under a labelled binding it draws each family that the binding places by the workers that carry the labels.
  A family that holds none takes no request.

- A single plan places a regular family, and `pd-pair` or `epd` a pair family.

- A pair family weighs the labelled workers of its two sides together, where each side holds one.

- A family with encoders adds its labelled encoders under `epd`, and is weighed by its pair alone under `pd-pair`.
  One whose encoders carry no label still takes requests: its route sheds a request that carries an item.

- Two draws count no labelled worker.
  A request that names no model keeps the pools' sizes.
  A model whose first binding asks a fact of the request keeps them among the families that a binding of it places.
  The drawn family then holds the request, or sheds it.

- A family that a second binding places with no label keeps its pools' sizes.
  Where the labelled families hold no labelled worker, that family takes the model's every request.

- With no such family the draw keeps the placed families' sizes, and the drawn family sheds the request.

- A request for a model that an external provider serves reads its binding for one thing: the rate limits of its `admission`.
  The provider's router picks the worker, by no profile and no label.
  [The rate limit page](rate-limit.md#a-model-that-an-external-provider-serves) says how such requests are counted.

- Such a request never waits: the admission's load limits and `scheduler` are not asked.
  A binding of `pd-pair` or `epd` takes none of these requests.

- A call the gateway sends to every worker, or to the first healthy one, reads no binding.

- The gateway's regular HTTP router states a request that names no model under the one model it serves, typed or streamed through unread: that model's binding holds it.
  Where it serves several, it states the wildcard `unknown`, and a labelled binding that names a model does not take it.

- A host that embeds the engine says on its stage catalog that it holds labels.
  [The extending page](extending.md#what-a-host-says-on-its-catalog) names the call.

### Overload

A binding's `overload` block switches a standalone controller's default overload thresholds on or off.
A gateway drops thresholds at local registration and judges overload by its spec's load limits.
The block also says what a decision does when the overload veto refuses every usable worker.

| Field | Default | Meaning |
|---|---|---|
| `enabled` | `true` | Controls a standalone controller's default thresholds and gates followed default-judged vetoes under a controller. A standalone gateway ignores it with one startup warning. |
| `shed_when_all_vetoed` | `false` | `true` sheds a request where the overload veto refuses every usable worker. `has-capacity` with `refuse_when_all_overloaded` says the same on the profile. |

A binding with no block takes the defaults; a block reads as in `overload: { shed_when_all_vetoed: true }`.

**The block needs the filter.**
An explicit `overload` block still checks for the `not-overloaded` filter.
A block with `enabled` or `shed_when_all_vetoed` true asks for that veto.
Such a spec is refused where a profile that can decide the binding's requests does not list the filter.

Those profiles are the binding's own and its canary's.
Under `override: allowed` they also include every profile the binding would load under as its own, since a request may name it.
A compare profile is not one, nor a profile the binding's plan or sessions rule refuses.
So `overload: {}` needs the filter, while a binding with no block does not, though the engine treats the two alike.

Fix such specs before upgrading: a gateway refuses to start from one, and a controller refuses a store whose newest generation holds one.
A standby on the new build stops following a leader's generation that holds one.
An older gateway under such a spec with `shed_when_all_vetoed: true` still shed a request at dispatch when its picked worker was overloaded.

**Where to write a threshold.**
Put limits under `admissions`.
They take precedence over worker flags for the roles they cover.
A spec that names a number under `waiting_requests` or `token_usage` is refused when it is applied, by the field's path.

**Where a worker's thresholds come from.**

- A gateway warns and drops a worker's own thresholds on local registration and update.
  From flags it writes [load limits](run-in-the-gateway.md#turn-it-on-with-your-own-spec): both by default on pairs (and non-IGW HTTP PD token counts), and only stated thresholds on plain workers.

- At a standalone controller, a worker's registration states its thresholds.

- A threshold the registration leaves out takes the controller's default.
  That is 8 queued requests and 0.8 usage where it sets no others.

- A worker of the `external` runtime takes no default when it registers.
  A standalone controller judges it by its registration's thresholds alone.

**What the load monitor judges.**

- A host's load monitor judges two values over a worker's ranks: the sum of queued requests, and the mean active KV usage.

- A rank whose report carries no split of active usage counts its total usage there.

- Reaching either limit sets the veto.

- A worker whose default moves reads not overloaded until a load report judges it again.

**One switch for a process.**
A standalone controller builds its workers with one default set of thresholds, so a spec's bindings say the switch once.

| Host | What it reads | What it refuses |
|---|---|---|
| A gateway that runs the spec in its own process | The shed word, from the spec it starts with. The switch has no reader there. | At its start, a spec whose bindings differ on the shed word. |
| A gateway under a controller | The shed word and the role-scoped switch, from its start spec and each pushed spec; the switch gates followed default-judged vetoes. | No pushed spec. Where the bindings differ on the shed word, its routes steer; where they differ on the switch, default-judged vetoes stay on. |
| A standalone controller | The switch, scoped by role on its worker objects, at each spec that takes force. | A spec whose bindings differ on the switch, by the path of the first binding that differs from the first. |

- A gateway refuses either threshold flag beside a supplied spec.

- A controller refuses bindings that differ at its start, at an apply, a dry run and a rollback, and where a standby is told a spec by its leader.

- The gateway reads its process-wide dispatch rule only from the bindings' `overload` blocks.
  `PolicySpec::shed_word` returns their common value or the position and value of the first binding that differs from the first.

- Where every binding says `enabled: false`, a controller's workers take no default threshold.

- Where a pair binding carries load limits beside a `single` binding with none, `single` workers take no default threshold while pair roles keep them.

- A standalone controller's decision reads the verdict its load monitor writes on the worker.
  Its overload series count that monitor's verdicts.

**When the overload veto refuses every usable worker.**
When the binding and its profiles [refuse overload](stages.md#when-every-worker-is-overloaded), selection disables [`session_key_keeps_overloaded_owner`](#a-ring-that-holds-a-key-across-the-overload-veto).

- A worker under its thresholds that only the liveness check doubts is not refused by this veto.

- For a decode pool that a pair uses, the binding selected at prefill supplies the overload policy.

- That binding supplies an encode pool's word too, where its plan is `epd`.
  Under `false` the items go to encoders over their thresholds where the veto left none open.
  Under `true` they are shed as saturated there.

- One encoder open under the veto keeps it standing for every other: no item is steered past an open encoder.
  A hard filter listed behind the veto that refuses an encoder the veto kept leaves a missing endpoint, under either word.

### Sessions

The spec lists its sticky rules by name under `sessions`.
A rule's name starts with a lowercase letter followed by lowercase letters, digits or underscores, at most 63 bytes in all: `by_talk`, not `by-talk`.
`bindings[].sessions` names the one rule a binding follows.
Several bindings can name the same rule.
[Keep a user on one worker](keep-a-user-on-one-worker.md#a-sessions-rule) shows a whole spec.

The validator checks each rule's shape once and reports a bad field at `sessions.<name>.<field>`.
A rule that no binding names is checked too, passes in silence and pins nothing.
An unlisted name is refused at `bindings[i].sessions` with the reason "a rule the document lists under `sessions`".

The rule pins a key to a worker, and a later request of the key follows that pin where it can.
Among what sends it elsewhere: the rule's cap (`inflight_cap`), a filter that refuses the worker for that request, and a target entry ([The request's key](#the-requests-key)) that names another worker.

- The rule runs under `single`.
  It also runs on the two sides of `pd-pair` and of the pair in `epd`, each side by its own session.

- Under `pd-pair` and `epd` a rule's `sides` can name the one side of the pair it covers, `prefill` or `decode`.
  A side it leaves out is placed by its profile alone, and the rule reads, claims and writes no pin of that side's session.

- Under `epd` it places no encode item.

- A picker that places by session assignment runs on the pair's two sides of `epd`, and is refused on its encode side.

- `rule_placed: untold` runs in every host: on a single request, and on each side of a pair by that side's own word.
  Where an admission with a load limit is on, the admissions count such a request's send in a count of their own, which their load limits alone read.

| `sessions.<name>` field | Default | Meaning |
|---|---|---|
| `assignment` | `delegate` | How a key seen for the first time picks its worker. |
| `ttl_s` | 14400 | Seconds an idle key stays pinned. Above zero. 4294967295 means no expiry. |
| `sweep_s` | 120 | Seconds between sweeps of idle keys. Above zero. With a finite `ttl_s` the sweep is finite too. |
| `inflight_cap` | 2 | Requests of one key a worker holds before the next is placed again. Above zero. 65535 means no cap. |
| `recovery` | `original` | Which pin leads once both of a key's pins are usable again. |
| `rule_placed` | `told` | Whether a request the rule placed alone is the profile's own. |
| `sides` | Left out: both sides | Under `pd-pair` and `epd`, the sides of the pair the rule covers: `prefill`, `decode` or both, each once. An empty list is refused. So is any list under `single`. |
| `issue_session_id` | `false` | Whether a request that brings no key is issued a session id. See [A session id the engine issues](#a-session-id-the-engine-issues). |

**The assignment.**

- `delegate` uses the profile.

- `random` draws a worker.

- `min_load` uses the host's counts of requests in flight.

- `min_group` uses the counts of active sessions.

- With the `manual` picker, `delegate` uses `min_load`.
  A request with no key follows the same assignment and takes no pin.

**The cap.**

- At the cap the rule tries a fresh placement.
  A pin moves only to another worker below the cap.

- The cap reads the key's counts.
  A host that decides over its own rows feeds them.

- In a gateway's own process the cap reads no count for a key from a header that `view.headers` does not list.
  Such a key meets no cap there.

- A pair's decode picked after its prefill is read without the request itself, where its host counts it there under the key the pick reads.
  A pick that reads another key reads that key's count whole, and the host's count moves to that key.

- The standalone controller holds them from its leases, on each worker's object.

**Recovery.**
A key keeps two pins at most.
`recovery` says where a worker newly pinned for the key goes.

- Under `original` it goes behind the pins the key holds.

- Under `latest` it goes ahead of them.

- Where a pin moves at the cap, its new worker goes ahead under either word.

**A request the rule placed alone.**
Under `told` the request is the profile's own: its issue, its dispatch, its completion and its release are told as any request's are.
Under `untold` no stage hears its issue or its dispatch, and no profile's count of sends takes it.
A completion and a release are told the same way under either word.

**How the stock controller counts a key.**

- It counts a key's requests by the leases it holds.
  A request counts on the worker its lease books, from its decision to its end or to that worker's removal.

- Decisions made at the same moment for one key each read the count before the others' leases are on file.
  So a burst of them can pass the cap.

- A request placed with its key counts whatever rule placed it.
  A pair counts on each side's worker, from that side's issue.

- So a cap that a change sets counts the requests that stood before it.

- A lease a host files directly counts for its key under any rule: through `MemoryStore::issue`, `issue_pair` or `restore`.

**When a worker leaves.**
These rules hold where a store tells the session table of its workers, as a standalone controller's does.

- A worker that leaves membership is remembered for the absence's time, and its pins can stand that long.
  That time is the longest `ttl_s` among the rules the bindings name.

- A rule with no expiry counts as four hours, and so does a spec whose bindings name no rule.

- Meanwhile a pin on that worker reads as not routable.
  The key's other pin serves where it can, and else the rule places the request.

- A worker registered again inside that time as the worker it was takes back the pins that still stand, under its new id: the same role, models and wires.
  `recovery` then rules as for two usable pins.

- Another worker under the same registration key takes none.

- A worker that stays away is forgotten at the absence's end: by the store at its tick, and by the engine's session table at the engine's upkeep.

- A gateway's engine runs that upkeep once a second.
  A controller runs it at each pass of its presence sweep.

- The table and the store each keep 4,096 absent workers at most.

- A standby takes the same steps at the writes it follows, and counts the absence by its own clock.
  So does a gateway whose store watches a controller.

**When the table is full.**

- A session table is full at 4,194,304 keys.

- A full table records no new key: the rule places each request of such a key with no pin.
  Each keyed decision turned away at lookup raises `smg_policy_session_table_full_total`, whether placed or shed.
  The keys the table holds keep their pins.

- The table records keys again once keys leave it: at the sweep after their `ttl_s` ends, or with a worker the table forgets.

- Under a rule with no expiry, a key that holds no pin can also leave when its request pins none.
  Such a request is shed, placed by a fallback with no pin, refused at its commit by every target, or released as a late decision.

- The key stays where another request read it, or where a walk took its row out under its own request's decision.
  It then holds its room with no pin until a request of the key pins a worker.

- No such key leaves while a full table turns new keys away, unless its own request recorded it once room came back.

- A gateway's own engine tells its table of no worker that left.
  So there a key that a sent request pinned leaves at its end alone.

- So a table full of such keys stays full under a rule with no expiry.

**Beside a match on the request.**
A spec that [matches on a fact of the request](#what-a-match-on-the-request-changes) can state a rule.
In a host whose catalog says `StageRegistry::keying_by_binding` the bindings one request can be taken by can name rules of two keys.

- The word says that the host keys a request by the request's own binding.
  The engine's own calls do: `InProcess::place` and `InProcess::place_overriding`.

- A request's key is read by `view.routing_key`, or by the sessions rule of the binding that takes the request.
  So two bindings of one model can read two headers, each by its own rule.

- All rules share one session table in the engine.
  The pins are a model's.
  A session is its key within its model and its phase, so the bindings of one model share a key's pin.

- Two rules that read two headers share a pin where the two values are equal.

- Each read goes by the rule of the binding that takes the request: its idle time, its cap and its assignment.
  So a pin written under one rule is read under another's idle time.

- A request whose binding names no rule moves no pin.
  It carries a key only where the spec names a `view.routing_key`.

- A host that derives keys itself asks `AppliedSpec::key_sources_of` with the request's facts.
  For a model whose first binding matches on such a fact, `AppliedSpec::key_sources_for` answers the sources that model's bindings name alike, and none where they differ.

- Over any other catalog such bindings name one key: the same headers in the same order, issuing an id alike, or none.
  The validator refuses two that name two keys by the later one's path, `bindings[N].sessions`, naming the earlier.
  A host that keys by the model then reads that key.

- A binding under `pd-pair` or `epd` can name a rule there too, under such a host.
  Each of the pair's decisions reads the rule of the binding its request takes: the first one, and a decode picked after its prefill.
  So does an encode request's pass.

- The SMG gateway says the word.
  Its catalog says the sum of the placing calls (`StageRegistry::asking_by_placing_calls`).
  The standalone controller says it too, by its clients' word: a decision takes the key a client's frame states.
  [The service page](service.md) says what a client owes for it.

### A session id the engine issues

A rule's `issue_session_id` says whether a request that brings no key is issued one.

- The id is 32 lowercase hex digits.
  It is the request's routing key, and the rule pins it as it pins a key the request brought.

- The id is derived of the host's own id of the request, and is no draw.
  Two requests that bear one own id are issued one session id, and both follow one pin.

- A request that bears no own id of its host is issued nothing.
  It stays keyless.

- A host's own id may be its client's: an SMG gateway takes an inbound request id as its own.
  The session id can be computed from the request's id, and neither is a secret.

- The host hands the id to its client.
  A request that brings it back follows the pin.
  The request that was issued the id bears no such header: a stage that reads that header in the view sees none on it.

- The id comes back under the first header the binding reads a session's key from that takes 32 bytes.

- The target's header takes none where the key reads it too: its value names a worker.
  A rule is refused where no header of the key takes the id.

- The id is read behind every source of the key.
  A request that brings a key is issued none.
  Neither is one that states its own id under a binding that reads it.

- A request that brings a client's value alone is issued an id.
  The spec's `client` entries are not read for it: the id is its key.

- In an SMG gateway each request whose route hands its headers on bears an own id.
  So under the word the spec's `client` entries key a realtime session's set-up alone, which is issued none.
  A spec that wants a client's value to key its requests leaves the word out.

- The id is a routing key and no credential.
  A client that sends another session's id is placed with that session, as with any key.

- A client that never sends its id back leaves one pin a request.
  The pin leaves at the rule's `ttl_s`, four hours by default.
  A table is full at 4,194,304 keys, and a full table records no new key.

- A rule with no expiry takes no issued id: under `ttl_s: 4294967295` no such pin would leave.
  The validator refuses the word there, at `sessions.<name>.issue_session_id`.

The word runs in a host that issues ids.
An SMG gateway does, in its own process and where it asks its controller: it writes the id on its response, under the header named above.
A gateway with no controller issues ids under the spec it starts with, and under an edit of its spec file that it takes, with no restart.
It refuses an edit whose bindings issue ids while no binding of the spec in force issues them and that spec keeps no sample.
[Edit the file while the gateway runs](run-in-the-gateway.md#edit-the-file-while-the-gateway-runs) lists the edits that take a restart.

A realtime session's set-up is issued none: no response of the gateway bears its answer.
A background Responses request that does not stream, on the gRPC route, is issued an id its client never sees.
Its queued answer goes back before the request is placed, and its pin leaves at the rule's `ttl_s`.

A gateway refuses the word as not in this build where the id would come back under `x-request-id`, at `sessions.<name>.issue_session_id`.
It states its own id of the request under that header on every response, so the issued id would not reach the client.
It refuses the spec at its start and where its controller pushes it.
A spec that holds another fault too is refused for this rule first, behind an admission with a `scheduler` that the gateway cannot hold.
A rule that names another header ahead of that one is taken.

The standalone controller takes the word by its clients' word: a frame states the issued id as its request's key, and the controller pins it.
[The service page](service.md) says what a client owes for it.

A host that issues none refuses a spec whose binding names a rule that issues ids.

<!-- refused -->
```yaml
apiVersion: smg.policy/v1
view:
  headers: [x-session-id]
  routing_key:
    sources:
      - header: x-session-id
profiles:
  chat:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
sessions:
  sticky:
    issue_session_id: true
bindings:
  - match: { model: "*" }
    profile: chat
    sessions: sticky
```

```text
sessions.sticky.issue_session_id: issuing a session id is not in this build
```

A host that links the library says that it issues ids when it validates the spec.
[Embed the engine](embedding.md) says what the host owes for the word.

### The request's key

For every binding the host reads the sources in `view.routing_key` in order and takes the first value as the request's key.
A ring places by that key, and a sessions rule pins it.
This ring uses the [v1 default](#a-ring-that-holds-a-key-across-the-overload-veto) for `session_key_keeps_overloaded_owner`, which the `consistent_hashing` preset writes as `true`.

```yaml
apiVersion: smg.policy/v1
view:
  routing_key:
    sources:
      - header: x-smg-routing-key
      - rid: true
      - header: x-forwarded-for
        client: true
      - header: cookie
        client: true
    strip_lineage: true
profiles:
  consistent_hashing:
    filter: [healthy, not-overloaded, not-tried]
    score: [consistent-hash]
    pick: best
bindings:
  - match: { model: "*" }
    profile: consistent_hashing
```

| Field | Default | Meaning |
|---|---|---|
| `sources` | Required | One to eight entries, read in order. Up to four client entries and one target entry can stand beside them. |
| `max_bytes`, on an entry | 128 | The most bytes of a value the source hands, from 1 to 8192. |
| `client`, on an entry | `false` | The header tells one client from another, not one session. |
| `target`, on an entry | `false` | The header names a worker by a number, and hands no key. |
| `strip_lineage` | `false` | Take the turn and retry suffixes off a key: `conv_t2_r1` keys as `conv`. |

**An entry.**

- An entry is `header: <name>`, or `rid: true` for the request's own id, where its host hands the engine one.

- A value longer than `max_bytes` is passed over.
  So is an empty one, and one that is not UTF-8.

- A header is measured against `max_bytes` as sent.
  The request's own id is measured after `strip_lineage` took its suffixes off, where that field is on.

- A suffix's counter has any number of digits.

- In a gateway's own process a ring's prefix form takes a key from a header alone.
  It does not read a key from the request's id.

**A client entry.**

- Its value places a request that has no session key on a plain ring, and does nothing else.
  It lifts no overload veto and pins no session, and the engine counts it under no key.

- An entry marked `client` is read apart, for a request the other entries give no key.

- The first client entry whose header the request carries is read whole.

- A value gives no key where it is empty, or holds a byte other than a tab or printable ASCII.

- `client` is refused beside `rid` and `max_bytes`.
  A block of client entries alone is refused.

- A header may be named both ways, once without `client` and once with it.

**A target entry.**

- The header hands no key.
  Its value is a number that counts the workers that can take the request when it arrives, from 0 and in the order of the request's list.

- The number holds a request only where the profile that decides it scores by `consistent-hash` with no `prefix_tokens`.
  Under any other profile the header is carried for nothing: the request names no worker, and its profile places it.

- A binding with a `canary` holds its single requests to the number where its own profile scores so, whichever of the two profiles decides each.

- Where the canary's profile alone scores so, the number holds the requests the canary takes, by its `tenants` or its `header`.

- A limit: by `percent`, such a canary holds every single request of its binding to the number, also those its own profile decides.
  A share is drawn inside the decision, so nothing ahead of it tells whether the canary takes a request.

- For this count a worker can take the request where it is ready and under no veto.
  It also meets the hard demands its role is held to, and passes its host's rule for the route.

- So a number can name another worker, or none, while a worker ahead of it is down.

- The number is decimal digits, 4294967295 at most, with one `+` ahead of them or none.

- A header that is absent or empty names no worker.
  Neither does a value that holds a byte other than a tab or printable ASCII.

- A request that names no worker is placed as any other.

- A block holds one target entry at most.
  `rid: true`, `client: true` and any `max_bytes` are refused on it.

- A block with no plain entry is refused, so a target entry stands beside one of the one to eight.

- It is read for a request a program places in its own process: a single request, and each side of a pair, whose profile scores by `consistent-hash` with no `prefix_tokens`.

- A request placed with an encode side, under `epd`, names its pair's workers by it, on each side that reads it, and no encoder.

- A standalone controller counts the workers of its own lists, by its own tests of a worker.
  The asking gateway's rule for the route is not asked there.

- The asking host reads the header and states the number in the request's frame.
  The count there also passes over a worker that fails a hard demand its role is held to.

**A single request that names a worker.**

- Where no worker at all can take it, it is placed as a request that names no worker and carries no key.

- Otherwise the worker its number reaches is the only one it can go to.

- Where the value is no number, or fewer workers can take the request, it is shed under `target-worker`.

**A pair that names a worker.**

- A pair states one number, and each side that reads it counts by it.

- The prefill's number counts the prefills that can take the request and pair with a decode that can.
  In a host's own process a prefill at its admission limit still counts.

- The decode's number counts the decodes that can take the request and pair with the pair's prefill, whether the request names that prefill or not.

- Outside HTTP-only workers, a pair on one known runtime goes ahead of a pair with a worker of unknown runtime.
  While a pair ahead can take the request, the two numbers count no pair behind.

- A side that does not read the number is placed as in any pair.
  A pair neither of whose sides reads it names no worker, and takes its estimate as any pair does.

- Where no prefill is counted, the pair is placed as one that names no worker.
  Unlike a single request it keeps its key.

- Otherwise a number that reaches no worker on a side sheds the pair under `target-worker`, and so does a value that is no number.
  Where the decode's side alone reads the number, a pair can first wait for a prefill at its admission limit.

- Where no decode can take the request and the binding does not shed, a decode that its overload thresholds alone hold back counts as a partner.
  The decode's number is then not read.

**A request with an encode side that names a worker.**

- Its pair is counted as a pair is, a side at a time.
  An item's encoder is picked for the item, among the encoders that serve the pair's prefill.

- The count asks no encoder.
  The host's rule for the route says which workers an encoder serves, and which decodes take images.

- Under no rule the number can reach a prefill that no encoder serves, beside one that an encoder does.
  It can reach a decode that takes no images beside one that takes the images the request needs.
  The request is then shed under `target-worker`.

- A request that carries an item leaves the media's part of its hard demands to its encoders.
  Its pair is counted by the rest.

- A request with no item, whose decode needs to take no images, is answered as a pair that names a worker is.
  It is a pair's request there: the pair's own refusals apply, and it is observed as one and asks the same compare profiles.

- The number names no encoder.
  A shed made for the encoders keeps its own name.
  So does one made where no pair of the lists has an encoder that serves it, or a decode that takes the images the request needs.

- Where a prefill is counted, a number that reaches no worker is said first.
  The request is shed under `target-worker`, ahead of what its decision would say of its encoders.

- Where an encoder alone could not take an item, the call asks again, held as it was.
  It makes three decisions at most.

- For a pair held on its prefill alone, a host's rule is asked of that prefill's place behind the first ask given up.
  A refusal there sheds the request under `target-worker`.

- A pair named on both sides books its decode with its prefill, as a pair does: its decode is not picked again behind the prefill.

- Where the decode's side alone reads the number, a request with an item goes to the decode at its number, behind the prefill its profile picks.
  So does a request whose decode needs to take images.

- That number counts the decodes that can be sent to.
  For a request whose decode needs to take images it counts those that take them alone.
  A number that reaches none of them sheds the request under `target-worker`, for the decode's side.

- Under a binding that lists labels, the number still counts those decodes, whatever their labels.
  One that reaches a decode that carries them is placed there, behind a prefill and with an encoder that carry them.
  One that reaches a decode they leave out is shed that way too.

- A standalone controller counts such a request's number as it counts a pair's, under no route's rule.
  Where the prefill's side reads the number, a number that reaches a worker on each side that reads it gets one decision, held to those workers.

- Where the prefill's side reads the number and a prefill is counted, a controller sheds a request whose number reaches no worker on a side, with no decision.
  Where that side reads it and no prefill is counted, the request is decided as one that names no worker.

- A frame that tells the controller its decode is sent later has that decode chosen, not booked.
  A later call that states the number is refused where the decode's side reads it, and the host sends the decode first named.
  One that leaves the number out is decided again.

- A request that names a profile is judged by that profile.
  Its sides say which workers the number holds, at a pair's first frame and at its later call.

- A frame that states a later decode and whose decode must take images is declined, with a number that reaches a pair as with none.

**What a source may be.**

- A source's header need not be in `view.headers`.
  Its value enters a view only where the header is listed there.

- A credential header is refused: `authorization`, `proxy-authorization`, `set-cookie`, `x-api-key`, `api-key`, `x-goog-api-key`, and each header its host denies.

- A key from a header that `view.headers` does not list, `cookie` for one, leaves the host as its fingerprint alone.
  So no stage, plugin or record of the engine sees its text.

**A spec names its sources once.**

- A sessions rule names no key: `sticky_header` and `headers` are refused and point to `view.routing_key.sources`.
  The rule pins the key that `view.routing_key` reads, and a binding that names a sessions rule requires `view.routing_key`.

- A spec with no `view.routing_key` gives its requests no key.
  A `consistent-hash` scorer with no `prefix_tokens` scores every worker 0 for such a request.

- A spec where such a binding names a profile of such a scorer gets one warning at its start, and a gateway's [`--check-policy-spec`](run-in-the-gateway.md#check-the-file-before-a-start) prints it.
  The `encode` side of an `epd` plan is not counted: a ring places an item there by the item's content.

**Beside a match on the request.**
A spec that [matches on a fact of the request](#what-a-match-on-the-request-changes) can name a `view.routing_key` in every host:

- The block is every binding's.
  So a request reads the same sources whichever binding takes it.

- Two bindings of such a spec read two keys by their `sessions` rules alone.
  [Sessions](#sessions) names the hosts that take such rules.

- A target entry is taken with the block.
  The number is read by the spec's one entry, whichever binding takes the request, and holds the request where that binding's profile reads it.

- A `single` binding's canary whose profile reads the number reads it too: for the requests it takes by `header` or `tenants`, and for every request under `percent`.

- Where a binding of the spec matches by `match.uncached_tokens`, the number is read ahead of the request's estimate, under the binding that the request's whole prompt finds.

- A request that names its worker by the number takes no estimate there: each of its decisions is matched by its whole prompt.
  No limit reads that estimate: a load limit of `sent.uncached_tokens` sizes such a request by its own rule, as it sizes any other.

- A request that names no worker is decided by its one estimate, as under any other spec.

- A target entry is refused there where a request's estimate could choose a binding that reads the number and its whole prompt finds one that reads none.
  Such a request could carry a number that nobody reads.
  The refusal names the entry's path, `view.routing_key.sources[M].target`.

- Two bindings that no one request can be taken by are not held against each other.
  Such are two whose `prompt_tokens` or `priority` ranges share no number, and two that name two tenants, or one header with no value in common.

- Under `min`, a later binding of the same requests reads the number only where the matching binding reads it.

- Under `max`, the matching binding reads the number only where each later binding of the same requests reads it.
  Where no binding takes what a `max` leaves, the matching binding reads none.

- The block reaches a binding under `pd-pair` or `epd` there too.
  Each of a pair's two decisions reads the key by the block, under the binding that takes its own request.
  So does an encode request's pair.
  The key places no item: an item's own key picks its encoder.

### A ring that holds a key across the overload veto

With `session_key_keeps_overloaded_owner: true`, a session can stay on its ring owner even when that worker reaches a load threshold.
In `smg.policy/v1` the default is `true` wherever validation allows it and `false` elsewhere.
[Upgrade readers](run-in-the-gateway.md#upgrade-a-saved-ring) before setting `false` to make a session key follow the veto like a client key.
An explicit `false` survives an audit and gives a different policy digest from an omitted setting.

A session key can come from a configured header, `rid` or [an issued session id](#a-session-id-the-engine-issues).
The whole ring walk skips `not-overloaded`, so an overloaded successor can win ahead of a free worker if the owner is down or already tried.
All of these conditions must hold.

- Validation accepts `true` only for a lone ring without `prefix_tokens` or `bounded_load`, under `best` without parameters.
- The binding uses the `single` plan and its [overload rule](stages.md#when-every-worker-is-overloaded) steers.
- Every worker the request may take must be a regular worker.
- If the binding has a sessions rule, the rule delegates and no routable pin takes the request first.
  Its cap is off, or the host holds the key's counts.

The standalone controller holds those counts from its leases.
A host that decides over its own rows sets `session_counted`.

Three more rules hold for a ring:

- With shedding enabled, a vetoed owner passes the request to a usable pin or ring successor, if one exists.

- With a bounded prefix ring, an owner strictly above both load bounds is passed over.
  The mean includes the incoming request.

- Where boundaries supply a shallower key, it is tried before the profile's keyless scoring path.

### A compare profile

A `single` binding can name a second profile, as in `compare: next`.
An apply in audit mode names such compare profiles itself: [An audit](guarantees.md#an-audit).

- Under `pd-pair` and `epd` the field is a map of profiles by side, `prefill`, `decode` or both, as in `compare: { decode: next-d }`.
  A side the map leaves out has none, and neither has the encode side.

- Only the live decision serves the request.
  The engine over worker lists runs the compare profile on the caller's thread before committing that decision.

- The compare profile uses the [overload rule](stages.md#when-every-worker-is-overloaded) it would have if promoted, keeping any side it leaves unchanged.

- Beside a [canary](#a-canary-profile) on its binding, the compare profile is asked for the requests the canary does not decide.

- The compare profile reads the rows, the counts and the session pins the live decision read.
  So a `single` binding's twin of the live profile agrees where its stages keep no state of their own.

- A compare profile's rotation takes its turn only where the profile is asked.

- A compare profile issues no lease and tells no stage.

- A served controller asks the compare profile of a single request's binding behind its live decision.

- A pair's compare profiles are asked where a host's own process decides the pair over its two lists.

- Beside a side its binding's sessions rule or its picker's assignment places, the compare profile decides under the same rule or assignment.
  Under the rule its compare profile starts from the session pins its live side read, and writes none.

- A compare profile with a picker of its own runs its own profile beside a side the assignment alone placed.

- A compare profile that reads a hash ring reads it under the rule or the assignment as beside any other side.

- A served controller asks a pair's compare profiles at the pair's first decision, and at an encode request's.
  It counts each side's word once the pair's leases are filed, and for a pair its profiles shed too.

- At a decode call a served controller asks the decode side's compare profile beside the decode decided again.
  It counts the word once the decode side is issued, and for a call its profile sheds too.
  A decode call behind an encode request is such a call.

- A served pair is answered ahead of the pair's decision where a list holds no worker, or none that its gateway dials.
  So is a pair whose wire modes or subset hint leave it none of those workers.
  Such a pair counts no side.

- A decode call is answered ahead of its decision in the same cases, by its decodes' list alone.
  Such a call counts none.

- A served encode request is answered ahead of its pair's decision where a served pair is.
  So is one with a key where its gateway dials none of the encoders, or its wire modes or subset hint leave it none.
  Such a request counts no side.

- A served request declined for the profile it names is answered ahead of the engine's decision too.
  Such a pair, encode request or decode call counts no side.

- A host's own process counts each side as `skipped` beside a list that holds no worker.
  A served pair, encode request or decode call whose workers its gateway vetoes is decided by its profiles.
  Where they shed it, its compare profiles are counted as `skipped`.

- A request placed with an encode side asks its pair's compare profiles at its first decision, as a pair does.
  The placing call and `InProcess::decide_encode_at` ask them, each side behind the decision.

- There a side's compare profile reads the workers its live side read: the prefills an open encoder serves, and the decodes that take images where the request needs them.

- A side's compare profile is counted once for each decision its pair's profiles made.
  Where an item then finds no encoder, the request is turned away and each side is counted as `skipped`.

- `EncodeLists::decide` and `Engine::decide_encode_pair` ask no side's compare profile.

- One limit stands over a pair's list that holds no worker.
  There an encode request can be answered as its pair alone, ahead of its pair's decision, and count no side.

- That holds for a request that states a subset hint, places or a mask of its own, or a hard demand that leaves a side nobody.
  A pair's own request there counts each side as `skipped`.

- Name a profile that no binding uses live.

- Through v1.18 this key was `shadow`, which now names [a set of workers](#a-shadow): a profile's name written there is refused.
  A gateway or a controller of v1.18 or earlier refuses `compare`.

- A gateway or a controller whose own spec file holds the key that its version refuses does not start.
  A running gateway that is sent such a spec keeps the one it runs.
  A standby stops following its leader and does not become ready.

- So upgrade in three steps, each a rollout of its own: take the key out, upgrade every gateway and controller, write `compare`.
  Take `compare` out in the same way before you go back to v1.18 or earlier.

- With the key, take out the profile that it names and that profile's plugins, and put them back with `compare`.
  Under `override: allowed` a request could otherwise name that profile, and the profiles that a request can name share one rule for a full pool.

- A key written as `null` must go too.
  That edit alone changes no digest, so write a higher `generation` with it.
  Check with `GetPolicySpec` that the leader's document no longer holds the key before you upgrade.

- An audit holds the old key in the document its leader sends.
  A controller of v1.17 or earlier starts it, and a v1.18 leader keeps it across take-over.

- End it before you upgrade: write the leader's spec file with a `generation` above the audit's number.
  Under a v1.17 spec store, enforce its base spec instead.
  Check that `GetPolicySpec` no longer answers the mode `AUDIT`.

- A compare profile can hold a [plugin](#plugins) stage: a `single` binding's, and each side's of a pair.

**Beside a match on the request.**
A `single` binding of a spec that [matches on a fact of the request](#what-a-match-on-the-request-changes) can name a compare profile, in every host:

- The compare profile is its binding's.
  The engine finds a request's binding once, and that binding's compare profile decides behind the live decision.

- A binding's canary is asked first there too.
  The compare profile is asked for the requests the canary does not decide.

- The count is the binding's, by its position, as under any spec.

- A request whose binding names no compare profile asks none, whichever of its model's bindings names one.
  It takes the whole decision all the same, as a request with a compare profile does.

- A compare profile that holds `prefix-affinity` or `warmup-slice` is refused there by its path, `bindings[N].compare`.
  No caller names such a compare profile rows of its own.

- A binding under `pd-pair` or `epd` can name a compare profile for a side of its pair there.
  A pair's sides ask those of their request's binding, and a decode picked after its prefill those of its call's own.
  [A pair beside a match on the request](#a-pair-beside-a-match-on-the-request) has the rule.

- Such a side's compare profile that holds `prefix-affinity`, `warmup-slice` or `consistent-hash` is refused there by the side's path.

- `Engine::shadow`, which a host calls itself, answers none for a model whose first binding matches on such a fact.

**A plugin stage in a compare profile.**

- Each request that asks such a compare profile asks each of its plugin stages once more.
  It waits for each answer on the caller's thread, as it waits for a live profile's plugin stage.

- A plugin named in a live profile and in a compare profile is one plugin with one breaker.
  It is not told which of the two asks it.
  So a compare profile's failures count on that breaker, and an open breaker bypasses the live profile's stage too.

- Under `closed`, a plugin that fails sheds the compare profile's decision under the plugin's name.
  That decision is counted, as `other-outcome` beside a live pick, and the live answer stands.

- The plugin hears the live leases, as every stage does, and none of a compare profile's pick.

- A standing veto its host states is written into the rows such a compare profile reads, a pair's side by side.
  The binding's own profiles decide the same over them.

- At an encode request's first decision no veto is written into a row.
  Beside a veto on a side's list, a compare profile of that side that shows its rows is counted as `skipped`.

- A profile shows its rows where it holds a plugin stage, or a host-registered stage that is shown the whole pool.
  A live side of that kind is declined there under `written-rows`, one of [the engine's own refusal names](extending.md#the-engines-own-refusal-names), and a compare profile of the other kind is asked.

- On a side of a pair the plugin is shown that side's workers: the prefills for the prefill's compare profile, the decodes for the decode's.
  A plugin named on both sides is one plugin with one breaker.

- A prefill's compare profile can be counted as `skipped` after its plugin was asked.
  That happens where its own run sheds and the live decode profile holds a plugin's filter, or a host-registered filter that is shown the whole pool.
  A `single` binding's skipped compare profile asks no plugin.

**What the engine counts.**
The engine counts what each compare profile said, by the binding's position in its spec and one of four kinds:

| Kind | Meaning |
|---|---|
| `agreed` | The same first target, or the same outcome without a pick. |
| `other-target` | Both picked, and the first targets differ. |
| `other-outcome` | One picked, shed or queued where the other did something else. |
| `skipped` | The compare profile was due and not asked. |

- The count is a position's: a binding past the sixteenth counts with the sixteenth.

- A gateway that runs the spec in its own process shows the counts on its metrics endpoint, as `smg_policy_compare_decisions_total`.

- A served controller shows its counts on its own metrics endpoint, under the same name.
  [The service's metrics](metrics.md#the-services-metrics) has what a replica counts.

- Each scrape reads the engine once, and no request does.

- A binding that names a compare profile has its series from the first scrape: the four kinds, for each side it is counted by.

- A single request's decision whose lease fails to issue counts no compare profile.

- [Gateway routing metrics](metrics.md#gateway-routing-metrics) has the series.

**When a compare profile is skipped.**
These rules are a `single` binding's:

- A compare profile is asked over the rows its own profile would be handed.

- Where that profile would be named cached-block rows of its own, the compare profile is skipped and counted.
  So `cache_aware` is skipped as a compare profile behind `least_load` or `random`.

- The same holds where both profiles are named such rows and their samples differ.

- A pool keeps one warm-up rule and one sent-prefix record at most.

- Behind a live profile that is named rows of its own, a compare profile of another warm-up rule or another record is skipped and counted.

- Where both profiles are handed their column whole, a compare profile that reads sent prefixes is skipped and counted unless both read them by one `source`.

- The engine reads this from the bindings' model patterns, plans and order.

- One rule is a request's, inside a lent placement map under `hash`.
  Behind a request that reaches a boundary, the engine may ask the live profile's filters of a head's named holders, and pass a head they refuse.

- A compare profile that reads those rows runs only where the engine can tell its profile would be asked the same way.
  It can tell for two profiles that list the same built-in filters, in any order.

- It can tell too for two profiles it asks no holder's test of, as with a host-registered filter in each that is shown the whole pool.

- For both kinds, the two profiles must agree on `session_key_keeps_overloaded_owner` after defaults apply.

- It cannot tell for a profile whose filters it asks by a call each, as under a `has-room` rule.
  Beside such a live profile the compare profile is skipped and counted, also where both list the same rule.

- A compare profile that reads no cached blocks is asked over the whole pool, as it decides live.

A pair's side has rules of its own:

- A side can be skipped and counted too.
  One such case is a pair its profiles shed.

- A pair's decode compare profile is asked over the partners of the live pair's prefill.

**Budget and faults.**

- The engine over worker lists skips the compare profile of a request whose stated budget is under 1 ms.
  The request keeps the budget for its answer.

- In a host's own process, a request that states no budget skips no compare profile on that account.

- `Engine::shadow`, which a host calls itself, has no such floor for a compare profile of native stages.

- A compare profile that holds a plugin stage is asked only of a request that has more left: that millisecond, and one frame for each of its plugin stages.
  A request with less skips the compare profile, counted as `skipped`.

- The engine over worker lists reads what is left behind the live decision.
  So a live decision that waited for a plugin of its own leaves its compare profile the rest.

- The compare profile's plugins are handed what is left less the millisecond.
  So no ask of a compare profile's outlasts its request's budget.

- A pair's side is held to its own frames, by what is left when that side is asked.
  The prefill's compare profile is asked behind the pair's decision, and the decode's behind the prefill's compare profile.
  So a short budget skips the decode's compare profile first.

- The request waits behind the compare profile's close too.
  A WebAssembly plugin's instance that a compare profile's call dropped is made again there only where what is left holds the whole `init` frame.
  Otherwise the thread's next decision that asks the plugin makes it, under its own budget.

- The drop of a plugin's decision resource keeps a small frame of its own at a compare profile's close, as at any close.

- `Engine::shadow` holds that rule itself, by the budget its caller states.
  It declines such a request under the name `shadow-frames`, and a host counts that decline as skipped.

- `shadow-frames` is one of [the engine's own refusal names](extending.md#the-engines-own-refusal-names).
  The count's label stays `skipped`: no series is new.

- The engine over worker lists catches a compare profile that panics.
  The live decision stands as made, and the engine's fault count rises by one.

- A request waits for one more decision for each compare profile asked.
  A spec that names no compare profile decides as before.

### A shadow

A `shadow` sends copies of a binding's requests to shadow workers, and the client gets the live answer alone.
Use it to try a new engine version, other engine flags or other hardware on live traffic.
To compare two profiles without a second set of workers, use [`compare`](#a-compare-profile), which sends no request.

<!-- refused -->
```yaml
apiVersion: smg.policy/v1
profiles:
  current: { pick: round-robin }
bindings:
  - match: { model: "*" }
    profile: current
    shadow: { percent: 10 }
```

```text
bindings[0].shadow: sending a request's copy to other workers is not in this build
```

An SMG gateway sends the copies of requests that its HTTP router places on single workers, and the standalone controller places copies asked with `DecideRequest.mirror`.
The words above are what a program that sends none answers.
That is a gateway under a controller, or one whose only router serves gRPC workers, pairs or a provider.
A program that embeds the engine can send copies too: [The embedding page](embedding.md#keys-and-compare-profiles-a-hosts-calls) says how.

With `--api-key`, a worker that the gateway's flags or its discovery name is registered with that key, which is the one that clients send.
So a worker of the `shadow` gets it with each copy.
To keep it from such a worker, register the worker by `POST /workers` with a key of its own.

A worker is a shadow worker when it registers with the label `smg.ai/shadow`, whose value names its set and is not empty:

```json
{ "url": "http://10.0.0.7:8000", "labels": { "smg.ai/shadow": "new-version" } }
```

- **It never serves a client**, under any spec and also under one with no `shadow`.
  What the gateway takes from all workers of a model, such as limits, aliases and loads, leaves it out.

- Give the label by `POST /workers`, once every gateway of a mesh knows it.
  To an older gateway any worker is a live one.

- **Keep the pod of a shadow worker out of the discovery's selector.**
  Discovery does not read the label from a pod.
  Once the worker is removed, the next pass adds its pod as a live one.
  Until then, it leaves the address alone and counts a `conflict` in `smg_discovery_skipped_total`.

- To make it a live worker, `PUT` it without the label, or remove it and register it again.
  A `PATCH` cannot take a label out.

- **Each set of the model gets one copy of the same requests**, at one of its workers.
  So two sets, as a new version and other flags, can be compared with the live workers at once.

- **The spec lists no sets.**
  A set comes with its first worker and goes with its last one: no edit and no restart.
  With no shadow worker, nothing is copied.

- Each set has session pins, sent prompts and bounds of its own, so a slow set takes no copy from another.

- The gateway keeps them for each name until it stops, and for 64 names at most.
  So use a set's name again rather than a new one for each trial: the copies to a further name count as `too_many_sets`.

A `shadow` can also name one set by `labels`, as `shadow: { labels: [lane=trial], percent: 100 }`.
Its workers carry each of these labels, which are in `view.labels`, and not `smg.ai/shadow`.
Then nothing else keeps them from clients, so the `labels` of every binding must.

- With `labels`, no worker is on both sides.
  The `labels` of every binding and the `labels` of every `shadow` give one key two different values, as `lane=live` and `lane=trial` do.
  A binding that does not is refused at its `labels`, because one worker can serve several models.

- `percent` copies a share of the requests.
  It is drawn by the routing key, so a session is copied whole or not at all.
  Each request without a key is drawn by chance.

- **`live_workers: 1` copies every request of one live worker**, in place of a `percent`.
  So a set of one worker gets the load of one live worker, however many there are.
  `live_workers: 2` follows two, and a number over the model's live workers follows all.

- For each model, a hash of its workers' addresses picks them, so each gateway picks the same ones.
  A new worker can take the place of one, and one that leaves gives its place to the next.

- Where live workers serve different models, a set that serves several models can follow another worker for each.

- A followed worker that is unhealthy, starting or draining keeps its place.
  It gets almost no requests, so the set gets almost no copies from it, until it recovers or is removed.
  A request that reaches a followed worker only as a retry gets no copy.

- A data-parallel engine counts as one worker.
  Its requests get no copy, as under a `percent`, and count as `worker_edit`.

- A `shadow` with no `labels` writes one of the two.
  `live_workers` stands only where neither the binding nor its `shadow` has `labels`.

- The copies are placed by the binding's own profile and sessions rule, with session pins of their own.
  A session id the gateway issues for the live request reaches the copy's placement too.
  They are under no admission.

- A copy is placed by its request's headers.
  Where a [target entry](#the-requests-key) holds the request to a live worker, the copy is refused.

- No worker [reads a cached prefix](route-by-cache.md#read-a-prefix-from-another-worker) from a worker of the other side, or from one whose `smg.ai/shadow` names another set.

- A `shadow` stands on a `single` binding, with no `canary` and no `override: allowed`.
  Every binding of its spec matches by the model alone.

- A standalone controller requires `labels` on a `shadow`.

**What a gateway does with a copy.**

- It starts the copy as it sends the live request, and the live request waits for nothing of it.
  A retry of the live request sends no second copy.
  A live request that fails before it is sent, as under an old `BackendTLSPolicy`, starts none.

- At most 1,024 copies to a set are in flight, sharing a 64 MiB bound for request data and each collected copy's 64 KiB reserve.
  A copy past either bound is dropped before judging.
  Until the gateway has added a missing model, the body counts twice.

- The copy runs to its end, also after the live answer ends.
  When the live client leaves before its first send ends, it is cut, and both sides count `cut`.
  At `--request-timeout-secs`, it ends as `send_failed` and as `error` on `shadow`.

- The copy counts for no rate limit, no tenant and no series of the live requests.
  Its worker's own load, breaker and request count hold it.
  A copy that runs out of time counts on that breaker as a timeout, 504, as a live request does.

- The client's `Authorization` is not in the copy, and neither are its trace headers.
  The copy carries the key that its worker is registered with, or none.
  `x-request-id` stays, so the two answers can be matched.

- The body of a copy always names the model, also where the client's request does not, because the copy's worker can serve several.

- Both sides of a compared copy count in [`smg_mirror_answers_total`](metrics.md#copies-of-a-shadow), and clean answers record their times.
  A collected pair with a 2xx body over 64 KiB skips comparison and counts `answer_too_large` once, unless the live client left (`cut`) or the copy has another drop reason.

- To compare one request with its copies, set the log target `smg::generation` to `debug`, as with `RUST_LOG=info,smg::generation=debug`.
  An answer that ended well then writes `generation finished`, and each sent copy writes `copy finished` as it ends.

- Both lines have the `request_id` that the client got back under `x-request-id`, the [times](metrics.md#the-times-of-an-answer), and the input, cached and output tokens that the gateway reads.
  The copy's line has its `worker`, `status` and `outcome` too, and its `set` where that has a name.

- A cut copy writes no line, and neither does one whose worker left or was registered again.
  A copy that ended before the cut has its line, though both sides count `cut`.

- `outcome` is `ok` or `error`, as in `smg_mirror_answers_total`, and a copy that failed has no times.
  Where no whole answer came, `status` is 502, or 504 at the time limit.
  A copy is sent only once, so a connection that its worker closed can cause that.

- When the live request is sent again, its line is of the send that answered, while its copies went out with the first.

- Where a non-streamed answer of a copy is over 64 KiB, its line has no tokens and does not show an error in a 200.
  The line is written also where the pair counts `answer_too_large`.
  A `/generate` has no cached tokens on either side.

- The copy's `model` is the served one, where the live line has `unknown` for a request that named none.

- While the log is on, up to 128 KiB of a set's request ids stay outside the 64 MiB.
  So does the event that each streamed copy reads, up to about 2 MiB a copy.

**Which requests get a copy.**

- **Text:** chat, `/v1/messages`, completions and `/generate` over HTTP, with text or token ids, sampling, and a response format.

- **Images that the body holds, in chat and `/v1/messages`:** as base64 of a PNG, JPEG, GIF or WebP, or as a `data:image` URL.

- **Tools that the client runs:** a chat tool of the type `function`, and a tool of `/v1/messages` that is `custom` or has no type.
  Their calls go along, and their results as text or as such images.

- **What a coding agent sends with each request:** the model's thinking, `metadata.user_id`, `output_config`, `safeguards`, and the edit of `context_management` that clears earlier thinking.

- **Nothing else is copied**, and each such request counts as `unjudged` in [`smg_mirror_dropped_total`](metrics.md#copies-of-a-shadow).
  Read that counter first: it says how much of the traffic the second set does not see.
  Under a `shadow` with no `labels`, each set of the request's model counts it.

- Requests with other media get no copy yet: an image named by any other URL or by an id, an image of `/generate`, and any clip or document.
  The second server would fetch a URL once more, and may not hold the file behind an id.

- **An agent that uses the server's own tools is not mirrored.**
  Web search, code execution, an MCP server or a `container` in the body keeps the request on the live side.
  So the token in an MCP server's entry does not reach the second set.

- A field that is not on the gateway's list keeps the request on the live side too, at any depth.
  Examples are a session, an adapter, a cache that another worker holds, `logit_bias`, and a grammar or another field that only one engine knows.

- A request whose model stays `unknown` before placement gets no copy, and counts as `unjudged`.
  That holds for `/generate` without `model` on a multi-model or untagged fleet, and for an alias to `unknown`.
  Under a `shadow` without `labels`, only a set of untagged workers counts it.

- Embeddings, rerank, classify, Responses, decisions, `/v1/systemone` and token counts get none, and neither does a request of an `InferencePool`.
  Each is counted.

- gRPC requests, realtime sessions and audio uploads get none, and are not counted yet.
  Nor is a body that the gateway passes on unread because it is over `--max-buffered-request-bytes` (1 MiB by default): raise it for larger images.

- Under a `shadow` the gateway reads every smaller body whole before it sends it, also where no retries are configured.
  `smg_router_request_body_path_total` counts both kinds of body as it does under retries: `retryable` and `retry_forfeited`.

**When something changes.**

- A live edit of a `shadow` takes force with no restart.
  An edit can add one, take it out, swap the two sets, or change its `labels`, `match`, profile, sessions, `view` or `index`.

- An edit of `percent`, `live_workers`, or what no copy is placed by takes force at the next request and leaves running copies alone.

- Any other edit of a `shadow` pauses new copies, closes running ones with no breaker outcome (counted as `worker_changed`), and resumes once old live requests end.
  Long streams and realtime sessions placed before the edit hold back that resume; the log writes `shadow copies paused` and `shadow copies resumed`.

- A gateway orders this within itself alone.
  To swap two sets that `labels` name under several gateways, take the `shadow` out on every gateway first, and then write the new one.

- A flush of a worker's cache clears its prefixes from the copies' own record of sent prompts too.

- A worker registered again with other labels gets no new copy, and the copies it runs end within about a second, with no outcome on its breaker.
  Drain a live worker before you give it the labels of the `shadow`, or `smg.ai/shadow`: its live requests may still run there.

### A canary profile

A `single` binding can name a canary, as in `canary: { profile: next, percent: 5 }`.
It is a second profile that decides a share of the binding's requests.
A `pd-pair` or an `epd` binding can name one too, by side, in an SMG gateway and in any host that decides in its own process and says the word.
The standalone service says it of itself.
See "On a pair" below.

A canary names its profiles as its binding does, and exactly one of `percent`, `tenants` and `header`.
Under `single` its `profile` is one name.
Under `pd-pair` and `epd` its `profile` is a map naming one or more sides.
The sides are `prefill` and `decode`, with `encode` too under `epd`.

- A canary's decision serves its request.
  A compare profile's decision is only counted.

- `percent` is a share in a hundred, from 1 to 100.
  It is a share of the binding's routing keys, and of its requests that carry none.

- A request that carries a routing key is drawn by its key.
  So a session stays on one side while the share stands, on every gateway.

- A request that carries no key is drawn by its decision's seed.
  The decision's trace keeps the seed, so a decision replays.

- A raised share only moves keys to the canary, and a lowered one only moves keys back.

- The binding's `sessions` rule, its pins and its `overload` block stand for both profiles, and so does the spec's routing key.

- A request that names another profile under [`override: allowed`](#a-request-that-names-its-profile) is decided by that profile.
  The canary draws none of those.
  A request that states the binding's own profile's name is decided as one that names none, so the canary draws its share of those.

- A canary's decision is a live decision: its lease is the one issued.
  Its words are told as every lease's are, to every stage of the spec that takes them, whichever profile decided.
  A compare profile's decision issues no lease and tells no stage.

- Under `single`, [an explain record](metrics.md#what-a-record-names) from the current generation names the canary profile and its stages for a request the canary decided.

- Every request of a binding that names a canary takes the engine's whole decision.

- A binding can name a canary and a `compare` profile.
  The compare profile is asked beside the requests the canary does not decide.
  A request the canary decides asks no compare profile and counts none.

- `compare` names a profile no live decision uses, and a canary's profile decides live.
  To compare the canary's stages on the requests it does not serve, name a copy of its profile as the compare profile.

- A `percent: 5` canary leaves about 95 in a hundred routing keys and about 95 in a hundred keyless requests for the compare profile.
  The compare profile is also due when an override selects another profile and the request skips the draw.

- Beside a compare profile a canary's `percent` stays under 100.
  A canary of every request would leave the compare profile none, so the validator refuses it at `canary.percent`.

**By tenants, by a header.**
These two forms draw nothing.
A request is the canary's by what it states, the same at every decision:

- `tenants` lists tenant ids declared in the [top-level table](#tenants).
  [The canary examples](try-a-change-safely.md#a-canary) show both declarations for a tenant using a tenant API key.
  The canary decides the requests of those tenants.
  An id is compared byte for byte, and an empty one is refused.

- A request that states no tenant is decided by the binding's own profile.

- `tenants` needs a host that states each request's tenant, as [`match.tenant`](#the-tenant-and-the-priority-band) does.
  An SMG gateway states it, and an id there is a tenant key, by that section's rules.
  The standalone service states it.

- `header` names a header and its values, as in `canary: { profile: next, header: { name: x-canary, values: ["on"] } }`.
  The canary decides the requests that carry it.

- The header is read as [`match.header`](#a-header) reads it.
  It is listed in `view.headers`.
  With no `values` its presence is enough, an empty value too.

- A header whose value is not text counts as absent.
  Where a request sends the header twice, the first one is read.

- A session whose requests differ in the header falls on both sides.
  Under a `sessions` rule a pinned key keeps its worker, whichever profile decides.
  So the header moves a session's request only where no pin holds.

- A `compare` profile beside it sees the requests of the other tenants, or the requests without the header.
  That is not a random share.

**Beside a match on the request.**
A canary can stand in a spec that [matches on a fact of the request](#what-a-match-on-the-request-changes), on a binding of each plan:

- A `pd-pair` or an `epd` binding of such a spec names a canary where its host takes a pair's canary: see "On a pair" below.
  Each binding's canary takes its own pairs at their first decision.

- A pair's later decode follows its pair, and its own request may find another binding.
  A pair a canary took is decided there by that binding's canary, and by its own decode profile where it names none.

- The canaries of the `pd-pair` or `epd` bindings that can take one model's requests may name a decode profile each.
  A canary that leaves its decode side out names its binding's own.

- A later call that states the facts of the pair's first decision finds that decision's binding.
  So it runs the decode profile of the canary that took the pair.

- Such a pair's decode side is labelled by the decode profile of the canary of the binding its request takes.

- Beside a canary two such bindings may name a `profile.decode` each of their own too.
  A canary's pair whose later decode finds a binding with no canary runs that binding's own decode profile.
  The placement still names the decode profile of its first call.

- The canaries differ freely in their profiles and in what they take.

- An `epd` binding's canary is its pair's, so an encode request is asked the canary of the binding it takes.
  Such canaries may name an encode profile each: it places each item of a request that its own canary takes.

- The first binding whose match holds takes the request.
  Then that binding's canary takes the request or leaves it.
  A canary decides for its own binding alone.

- A canary by `percent` draws a keyed request by its key there, read off the binding that takes the request.
  The key comes from the spec's `view.routing_key`.
  So a session stays on one side.

- A request that carries no key is drawn by its decision's seed.

- The SMG gateway seeds each decision anew.
  So one prompt sent twice can fall on both sides.

- A host that states a request's seed itself keeps the request on one side while it states that seed.

- `tenants` and `header` draw nothing there, as elsewhere.

- A request the canary leaves is decided as its binding's own profile decides it.

**What a canary profile reads.**
It decides over what the binding's own profile is handed, with two exceptions on a `single` binding:

- It reads the cached-block rows named for the binding's profile, or none.
  So `least_load` can be a canary behind `cache_aware`.
  Two plain rings can differ on `session_key_keeps_overloaded_owner` because neither reads cached blocks.

- Where both profiles read cached blocks and the canary's would be named other rows, the validator refuses it at `canary.profile`.
  The refusal says that the profile reads affinity rows another way than its binding's profile.

- The first exception: on a `single` binding it can read cached-block rows of its own behind a profile that reads none.
  So `cache_aware` can be a canary behind `least_load`, `round_robin` or `random`.

- A request such a canary takes is named the workers that hold its prompt, and its send is recorded for the next request.
  A request it leaves is decided by the binding's profile: it is named no holder, and nothing is recorded of where its prompt went.

- So under the record of sent prefixes the canary profile learns only of the sends it decided.
  It learns of every other prompt from the workers' cache events alone.

- A canary by `percent` so reads a colder table than the same profile reads as the binding's own.
  Read its cache figures as a canary's, not as the figures the profile would have with every request.

- Such a canary stands beside no `compare` profile.
  The validator refuses it at `canary.profile` where its binding names one, and where another binding of the same model keeps the sent-prefix record for its compare profile alone.

- Where an SMG gateway lends the place its trees or its placement map, the canary profile's stages say how those are read.
  A request the canary takes is looked up and stored there, and a request it leaves is neither.

- The second exception: on a `single` binding it can read a hash ring by a place of its own.
  That is another ring form than the binding's profile, another `prefix_tokens`, or a ring behind a profile that reads none.

- A request such a canary takes is placed by the canary profile's place, and every other request by the binding's profile.
  An SMG gateway takes such a canary alone and under a controller.

- Under a controller the frame carries the canary's ring places in `DecideRequest.canary_ring_positions`.
  A controller reading a frame from an older gateway that omits them places the canary-taken request on the canary stage's own ring.

- A spec that names such a canary pays one cost: each request's prompt blocks are hashed when the request is made, also where the gateway's ring places it.

- On a side of `pd-pair` or `epd` it reads a hash ring only by the place the binding's profile states on it.

- It can hold a plugin stage.
  A plugin that the canary's profile alone names is asked for the requests the canary decides and for no other.
  So its breaker and its counters are of those requests.
  It hears every lease's words, as every stage does.

- A profile with a plugin stage is named no rows.
  Where a stage of it reads cached blocks, it is handed the column whole.

- So beside a profile that is named rows it would read them another way, and the validator refuses it.
  A copy of `cache_aware`'s stages with one plugin stage cannot be a canary behind `cache_aware`.

- A canary profile with a plugin stage and no stage that reads cached blocks is taken there.
  It decides without the rows named for the binding's profile.

- When both profiles read sent prefixes, they must use the same `source`.
  On a pair side, both profiles must also use the same `accounting_ttl_ms` under `source: merged`.

- In a spec that [matches on a fact of the request](#what-a-match-on-the-request-changes), a canary may read holders only if the binding's own profile does.
  This applies to each side, even with `source: index`.
  A prefill canary that reads no holders skips the lookup and records no prefill send.

**Through the stock controller.**
The standalone service decides a canary as a host's own process does:

- A share is drawn by the session key or the seed that the asking gateway's frame carries.
  So a key falls on one side at every replica, and behind a change of leader.

- A header is read off the frame by its place in `view.headers`, as `match.header` is.
  A gateway states the places of the spec it runs.
  Until it runs the controller's spec, the canary reads whatever header stands at that place in the gateway's list, or none.

- A tenant is the one the frame states, read as `match.tenant` reads it.
  A frame that states none is decided by the binding's own profile.

- The canary's lease is filed as any lease is, and its words reach every stage that takes them.

- Where either profile of the binding holds a stage that may refuse by a late report, the controller applies its gateways' late reports ahead of every decision of the binding.

- A canary beside a match on the request decides the frames of its own binding.
  A stage that may refuse by a late report may stand in any profile of the model's bindings, own or canary.
  The controller then applies late reports ahead of every decision of that model.

- A pair's canary is asked at the pair's first frame, by that frame's key, seed, tenant or header.
  Under `epd` that frame is the encode request's.
  The pair's lease keeps the answer, and the decode call that names the lease follows it.

**On a pair.**
A `pd-pair` or an `epd` binding names its canary's profiles by side, as in `canary: { profile: { prefill: next-p, decode: next-d }, percent: 5 }`:

- Under `epd` the canary is the pair's.
  It takes the pair of an encode request at both of its decisions, or at neither.
  A request that books its decode with its prefill has one decision, and the canary decides both sides there.

- An `epd` canary can name a profile for the encode side too, as in `canary: { profile: { encode: next-e }, percent: 5 }`.
  That profile places each item of a request the canary takes.

- Every other request's items run the binding's own encode profile.
  So do all items under a canary that names no encode profile.

- The encode pass asks such a canary too, ahead of the pair's first decision and by the same facts of the request.
  So a request's items and its pair fall on one side.

- The encode side's canary profile is held to the binding's own encode profile, by the rules of what a canary profile reads.
  A picker that places by the `sessions` rule is refused there, since no rule places an item.

- A shed of the encode side is traced under the encode profile that decided: the canary's for a request the canary takes.

- It needs a host that asks a pair's later decode with what the pair's first decision held.
  The host says so on its stage catalog: `StageRegistry::following_first_decisions`.

- The SMG gateway says the word.
  Its catalog says the sum of the placing calls (`StageRegistry::asking_by_placing_calls`), and each placing call keeps the word by itself.

- The standalone service says the word of itself, over every catalog.
  Its file of leases keeps whether the canary took the pair, and the pair's decode call follows that word.

- A side left out keeps the binding's own profile.
  `canary.profile` is the `single` plan's word.
  Under a pair's plan it stays refused, as not in this build.

- The canary takes a pair whole or leaves it whole.
  It is asked at the pair's first decision, and at no later one.
  It takes by the session key, by the seed of a pair that carries none, by the request's tenant, or by its header.

- A decode decided again follows its pair.
  The pair says whether its canary decided it, and the canary is asked nothing again.
  That holds for a placement's later decode, for `PairLists::decide` with a held target and for a decode call through the standalone service.

- So a later call that states another key, tenant or header moves no pair to the other side.

- The spec in force names the profile.
  A pair its canary took is decided by the canary's decode profile as that spec names it, and by the binding's own where it names no canary now.
  A pair the canary left stays the binding's own.

- The engine's own two entries hold no pair, and ask the canary again.
  `Engine::decide_decode` asks by its call's request, and a pair with no key under `percent` is the binding's own there.
  `Engine::decide_decode_held` asks by the first decision's seed.

- In a spec that matches on a fact of the request, those two entries ask the canary of the binding the later call's facts find.
  A host that states other facts at the later call may meet another binding's canary.

- A road that holds the pair asks no canary there.
  A pair a canary took runs the canary's decode profile of the binding its later call's facts find, and that binding's own where it names no canary.

- The canaries of those bindings may name a decode profile each.
  So a later call that states the facts of the pair's first decision runs the decode profile of the canary that took the pair.

- Each side's canary profile is held to the rules of what a canary profile reads, against the binding's profile of that side.

- It can hold a plugin stage.
  A plugin that the canary's profiles alone name is asked for the pairs the canary takes and for no other.
  It is asked a side at a time: it is shown the prefills on the prefill side, and the decodes on the decode side.

- A decode decided again asks the decode side's plugin where the canary decides that decode.
  The prefill side's plugin is not asked then.

- An encode request's first decision writes no veto into a row.
  So beside a veto on a side's list, a request the canary takes is declined there where that side's canary profile holds a plugin stage.
  The refusal's name is `written-rows`.

- A pair the canary takes asks no side's compare profile, at either decision.

- [Which profile decided](try-a-change-safely.md#which-profile-decided) shows how to read a pair's `trace.profile` and `profile_name` for picks and refusals.

- A pair says whether the canary decided it, in its decode byte: `DecodePlacing::under_canary`.
  Its first decision writes what the canary answered.
  A decode decided again writes what decided that decode.

- A placement labels each side by the profile that ran it.
  For a pair the canary took, that is the canary's profile of each side it names.
  An encode request's placement labels its pair the same way.

**Not built yet.**
The validator refuses each of these by its own path:

| Path | What is refused |
|---|---|
| `canary.tenants` | A canary by tenants under a host that states no request's tenant. |
| `canary.profile` | A single name under a plan with several sides. |
| `canary.profile.encode` | A picker that places by the `sessions` rule on the canary's encode side. |
| `canary` | A canary under `pd-pair` or `epd` over a catalog that does not say `following_first_decisions`. An SMG gateway and the standalone service say it. |
| `canary.profile` | A profile that reads cached-block rows another way than the binding's profile, as "What a canary profile reads" tells above. |
| `canary.profile.<side>` | A `pd-pair` or `epd` canary that needs its own holder column or a different accounting time. |
| `canary.profile` | A profile with cached-block rows of its own, in a spec that matches on a fact of the request. |
| `canary.profile` | A profile with cached-block rows of its own, beside a `compare` profile. |
| `canary.profile.<side>` | A profile with a hash ring place of its own, on a side of `pd-pair` or `epd`. |
| `canary.profile` | A profile with a hash ring place of its own, under a host that lends its ring and makes its own requests. An SMG gateway is no such host. |

**Limits.**

- A request that carries no key is drawn again at each decision.
  One call can decide a request three times, each by a seed of its own.

- A prefill or a decode request that is decided by itself under a pair's binding reads no canary.
  Neither does an item's encoder that is decided by itself.

- The engine over worker lists draws and decides a canary.
  `Engine::decide`, the call of a host that writes its own rows, runs the binding's own profile for every request.

- Where a canary profile alone reads cached blocks, a host that decides by `Engine::decide` names no rows.
  `Engine::affinity_rows_cap` answers the canary profile's cap there, and the lookup `overlap::decide` names no holder.

- No series has a label for a canary: an SMG gateway counts a canary profile's selections as any other profile's, by [The selection's policy label](metrics.md#the-selections-policy-label).

### A request that names its profile

A binding's `override` says whether a request may name the profile that decides it.

| `override` | Meaning |
|---|---|
| `locked` (default) | The binding's profile decides every request. A name is ignored. |
| `allowed` | A request that names a profile of the spec is decided by that profile. |

The word runs in a host that hands the engine the name a request states.
An SMG gateway and the standalone controller do.
A host whose stage catalog does not say so refuses a spec that writes it, in these words:

<!-- refused -->
```yaml
apiVersion: smg.policy/v1
profiles:
  chat:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
  spread:
    filter: [healthy, not-tried]
    pick: round-robin
bindings:
  - match: { model: "*" }
    profile: chat
    override: allowed
```

```text
bindings[0].override: the profile override header is not in this build
```

A host that hands names says so when it validates the spec.
There a request that names `spread` takes the next worker in rotation.
A request that names no profile is decided by `chat`.

- A request that names another profile uses it and skips the canary draw.

- The binding's `sessions`, [overload rule](stages.md#when-every-worker-is-overloaded) and `compare` stay, and so does the spec's routing key.
  A key keeps its pins under either profile.

- A request may name any profile of the spec that the binding could name.
  It cannot name one the validator would refuse there, such as a profile that a binding names as its `compare`.
  The validator says why for the same spec with the binding's `profile` written as that name.

- A name the binding cannot take declines the request under `profile-override`.
  The request takes the profile it names or none.

- An empty name names no profile.
  The name of the binding's own profile changes nothing of the decision it is stated at.

- A placement and a kept decision name the profile that decided.

- For a binding that says the word, the engine tells its host every profile's needs.
  A named request reads what its profile reads.

- Applying the spec checks which profiles the binding can take.
  A spec without `override: allowed` skips that check.

**Under `pd-pair` and `epd`.**
One name speaks for both sides of the pair.

- A named request uses the named profile for both `profile.prefill` and `profile.decode`.

- A request that names the profile of one side is decided by that profile on both sides.
  No request names one side alone.

- Under `epd` the encode side stays the binding's.
  `profile.encode` picks a named request's encoders too.

- The binding's own profile is the one that both sides hold.
  A binding whose two sides differ has none, and every name is another profile there.

- A profile that cannot decide both sides is one the binding cannot take.
  A `manual` picker is one where the sessions rule's `sides` leaves a side out.

- A pair's placement keeps the name.
  Under `plans.pd-pair.decode: after-prefill` the decode decided again is decided by that profile, under the spec in force at that call.
  The host hands the name once.

- A pair that names its binding's own profile keeps that name too.
  Behind a spec that writes another profile on the binding, its decode decided again is decided by the profile it named.

**Beside a match on the request.**
The binding that takes the request says whether its name counts.

- That binding is the first whose plan covers the phase and whose `match` takes the request.

- Where it says `allowed`, the named profile decides the request.
  Where it says `locked`, the name is ignored.
  A name it cannot take declines the request.

- On a `single` binding, a named profile can read its own holder rows if the host uses the placing calls.
  Other hosts decline a name that needs different rows.
  On `pd-pair`, every host declines a name that would give either side a second set of rows.

- Several bindings can take one model's requests there.
  Where one of them says the word, the engine tells its host every profile's needs for that model.

- A `pd-pair` or an `epd` binding of such a spec can say the word: the named profile decides both sides of its pair.
  A `pd-pair` binding says it beside a pair's `canary` too: no canary draws a request that names another profile.

**Limits.**

- A spec applied between a pair's two decisions may leave the binding unable to take the name.
  The decode decided again is then declined under `profile-override`.

- That decline comes with the prefill sent already.
  The decode that the first decision named still stands, booked nowhere: the host sends to it or answers its client.

- Behind a spec whose binding says `locked`, the name is ignored: the binding's decode side decides.

- The engine keeps a pair's name by a number.
  A process numbers 65,535 distinct profile names that a request may name.
  A pair that names one past them is declined.

- Beside a match, the engine states what a match reads of a named request once more, to find its binding before the decision.
  It does so where the model's first binding states a request field, and makes no request for it.
  A request that names no profile pays nothing.

- A frame carries a name of 256 bytes at most.
  A host's engine decides a request with a longer name itself.
  An SMG gateway hands a longer header value as one byte that no name holds, so its engine and its controller answer alike.

- A pair's decode call states the name again, as the spec in force at that call writes it.
  Where that spec lets no request name the profile, the call states none, and the binding's decode side decides.

- A controller of a protocol older than 3 reads no name.
  It decides each request by its binding's own profile.

- A gateway older than this word refuses a pushed spec that says it, by `bindings[N].override`.
  It keeps the spec it ran.

- An SMG gateway answers a declined name with a 400 under the code `unknown_policy_profile`, and sends no `Retry-After`: the same name is declined again.
  It writes no refusal line for it.

- A controller declines a name that would give two `single` profiles different holder rows for the same model.
  Taking it needs the sum of the placing calls (`asking_by_placing_calls`), which a controller's catalog does not say.

**Who can name a profile today.**

| Host | What it does |
|---|---|
| A host that links the library and decides in its own process | It says that it hands names (`StageRegistry::naming_profiles`). It hands the engine one with `InProcess::place_overriding`. |
| A host that asks a controller | It hands the name with `InProcess::place_asked_overriding`. The frame states it (`DecideRequest.named_profile`) over a session of protocol 3. |
| An SMG gateway | It says the word. The header `x-smg-policy-profile` names a request's profile: its bytes are the name. It is read only under `override: allowed`, and no worker is sent it. |
| The standalone controller | It says the word. It decides a frame by the profile the frame names. |
| A host that decides over its own rows | It has no call that takes a name. Over the stock catalog it refuses the word. |

This is not the gateway's routing-key override (`--routing-key-override`).
That option writes a sessions rule for keyed requests.

### Reserved fields

The validator checks each reserved field for shape and refuses its active use.

| Field | What is refused | Its shape |
|---|---|---|
| `match.tenant` | Any value, under a host that states no tenant. | An id listed in `tenants`. |
| `match.uncached_tokens` | Any bounds, under a host whose engine takes no estimate. | `min` and `max`. |
| `labels` | A list that is not empty, under a host that does not hold labels. | Labels of `view.labels`, each once. |
| `canary.tenants` | Any value, under a host that states no tenant. | Ids listed in `tenants`, each once. |
| `override` | `allowed` in a host that hands the engine no name. | See [A request that names its profile](#a-request-that-names-its-profile). |
| `index.PATTERN.peer_reads` | Any value, under a host that names no peer. | See [Index](#index). |
| `admissions.NAME.scheduler` | A written scheduler, under a host that does not hold requests. | Omit `scheduler` to keep unscheduled `load_limits`. |
| `admissions.NAME.rate_limits` | A limit of an admission that is on, in a build without the `in-process` feature. | See [Admissions](#admissions). |
| `admissions.NAME.rate_limits[N].shared` | A per-tenant limit in an active admission on a host that cannot state tenants. | `true` for one budget across the admission. |
| `admissions.NAME.scheduler.queues[N].order` | `tenant-fair` in an admission that is on, under a host that states no tenant. | `fifo`, `first-fit`, `best-fit`, `smallest-first` or `tenant-fair`. |
| `admissions.NAME.rate_limits[N].mode` | `enforce`, in an admission that is on, where an amount of the limit or of an entry, times a `share` written as a number, is under 1. | A larger amount, or `count-only`. |
| `admissions.NAME.rate_limits[N].refusal`, `admissions.NAME.scheduler.refusal`, and `profiles.NAME.filter[N].has-capacity.refusal` | A block in an admission or profile that is on, under a host that does not answer by it. | A `status`, `headers`, or both. |
| `tenants` | A `priority` or a `max_priority`: under a named id where the host states no tenant, and under any id in a build without the `in-process` feature. | See [Tenants](#tenants). |
| `sessions.<name>.issue_session_id` | `true` on a rule a binding names, in a host that issues no id. | See [A session id the engine issues](#a-session-id-the-engine-issues). |

## Plans

A binding's `plan` says which roles one decision fills.
Each role is one *side* of the plan, with a profile of its own.

| `plan` | Profiles the binding names | What the engine picks |
|---|---|---|
| `single` (default) | `profile`. | One worker in the requested role, with optional alternates. |
| `pd-pair` | `profile.prefill` and `profile.decode`. | A prefill worker and a compatible decode worker, in one decision. |
| `epd` | `profile.encode`, `profile.prefill` and `profile.decode`. | A pair, then an encoder for each encode item. |

A single request passes over a binding of `pd-pair` or `epd`.
A spec writes its `pd-pair` and `epd` bindings first.
Behind one that asks a fact of the request, it writes one of the same plan, `overload` block and models that asks none, ahead of the `single` binding.
A pair's request passes over no binding: it is declined where the first binding that matches it is of the `single` plan.

A start warns where a `pd-pair` or `epd` binding stands behind a `single` binding that shares a model with it.
It does not warn where a binding ahead of the `single` one takes those pairs first.
Such a binding asks nothing of the request, and names every model of the `single` binding or of the pair's.

A pair needs `pd-pair` or `epd`, and a request with encode items needs `epd`.

A host that builds its spec from routing settings can ask which kinds of request it serves for no model: [Embed the engine](embedding.md#decide-in-your-own-process) has the call.

### Prefill and decode

```yaml
apiVersion: smg.policy/v1
profiles:
  prefill:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
  decode:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
plans:
  pd-pair:
    pairing: lenient
bindings:
  - match: { model: "*" }
    plan: pd-pair
    profile: { prefill: prefill, decode: decode }
```

The engine picks the pair in this order:

1. The decode profile's hard filters constrain which prefill workers have a partner.

2. The decode profile then sees the workers compatible with the selected prefill.

3. If it yields no target, the engine can try another prefill from the pick.

`plans.pd-pair.pairing` says how strictly a prefill pairs with a decode.
It rules the pair inside `epd` too.
A gateway under a controller pairs by the word of each spec its controller pushes.

| `pairing` | What it rejects |
|---|---|
| `off` | Nothing of the KV handoff: it skips those descriptor checks. |
| `lenient` (default) | Known differences. |
| `strict` | Also a missing runtime or transport, a hard fact missing on one side, and different versions when both are provided. |

These rules stand beside the modes:

- In every mode, a worker that states a prepared-input contract pairs only with a worker that states the same contract.
  A worker that states none pairs only with a worker that states none.
  `off` does not switch this rule off.

- The rule names that refusal `prepared_input`.
  On a wire other than HTTP, two known runtimes that differ are named first, as `runtime`.

- Under `lenient` and `strict`, both sides may omit a KV layout fact, and a shared explicit protocol settles the handoff after the runtime check.

- In every mode, an HTTP-only worker pairs only with an HTTP-only worker.
  Two workers on any other wire cannot pair when their known runtimes differ, even under `off`.

- The store derives no compatibility.
  Whoever holds the worker objects derives it from them (`PairClasses::derive`), under the pairing mode of the spec in force.

- An embedded host that uses the store can supply the runtime and a KV handoff descriptor.
  The descriptor holds the worker's prepared-input contract too.
  A host that keeps worker objects reads the contract of the worker object alone, whatever a row's descriptor states.

`plans.pd-pair.decode` says when the decode side is picked: `with-prefill` (the default) or `after-prefill`.
See [A decode chosen after its prefill](embedding.md#a-decode-chosen-after-its-prefill).

Workers of the standalone service pair by their labels:

- Over the registration RPC, the pairing descriptor accepts only a bootstrap port.
  The runtime comes from `spec.runtime`.

- The pair rule and the encode classes read that name as the worker crate does.
  Two spellings of one runtime are one runtime to both.
  That crate's word for no runtime states none, like a row that names none.
  Another name it does not know is compared as written.

- The controller's count of members outside the `runtimes` list reads the name the same way.
  So does its registration's check of a scrape family against the runtime.

- A worker registered this way, or found by the controller's own discovery, pairs by what its labels report, as a gateway reads them.

- The labels report its transfer backend or `kv_connector`, its version, its KV layout facts, its operator's `pairing_protocol` and its prepared-input contract.

- The controller's discovery writes a found worker's pairing protocol and KV connector among that worker's labels.

- Use `lenient` or `off` for workers whose labels report no transport.

A host that supplies its own admission facts can also add `has-capacity` and `has-room` to the profiles.

### Encode with a pair

```yaml
apiVersion: smg.policy/v1
profiles:
  encode:
    filter: [healthy, not-overloaded, not-tried]
    score: [consistent-hash]
    pick: best
  prefill:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
  decode:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
bindings:
  - match: { model: "*" }
    plan: epd
    profile: { encode: encode, prefill: prefill, decode: decode }
```

The engine first picks a pair whose prefill can accept the encoders' output.
It then picks an encoder for each item, among that prefill's compatible encoders.
A request with no encode items needs no encoder.

Use this spec with `InProcess::decide_encode_at`.
Pass the request's `EncodeItems` and an `EncodePlaced`.
A host that decides over its own rows calls `Engine::decide_encode_pair`, and supplies the worker offers and the compatibility tables as well.

- The encode profile can key each item by content hash.

- A push handoff can place by one supplied key.

- A prepared-input handoff places one item under a load bound that no field of a spec changes.
  A profile that places by the item's text keeps to the encoders under the bound.

- A prepared-input handoff spreads several items over its light encoders: those with fewer than two requests and under their limit.
  Each takes a contiguous chunk, placed by its first item.
  Where fewer than two are light, one encoder takes every item.
  `EncodePlaced::runs` names each encoder's items.

- Images and videos require a vision-capable encoder, and a request can require a vision-capable decode worker.

- The decision writes the encoder choices to `EncodePlaced`.
  All choices are made before dispatch.

The entry and its refusal names stand in [`encode.rs`](../src/engine/framework/encode.rs).

## Where the rest stands

Updates and refusals stand on the guarantees page, and the presets on a page of their own:

- [Updating a policy spec](guarantees.md#updating-a-spec)
- [Decisions and refusals](guarantees.md#decisions-and-refusals)
- [The presets](presets.md), each as a whole spec
