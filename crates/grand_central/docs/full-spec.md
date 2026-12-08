# The full policy spec in one file

This page shows every field of a policy spec at once, as one annotated file cut into sections.
Each field stands with its default, and a comment says what the field is for.
The file is a shape to read, not a spec to run: where a field takes one of several values, its comment lists them.

[Spec field reference](spec-field-reference.md) has each field's type and bounds.
[The policy spec](policy-spec.md) has each field's rules, and [Write a policy spec](write-a-spec.md) builds a first file step by step.
Where this page and the field reference differ, the field reference is right.

## How to read the file

- A value shown beside a field is that field's default.
- A field with no value is unset by default.
- `# required` marks a field that has no default, and the value beside it is an example.
- A name marked `example` is the operator's own choice.
- `a | b` in a comment lists the values that a field takes.
- A block such as `sessions` is unset by default, and the values inside it are what the block reads once it is written.

## The words the comments use

- A *host* is a program that embeds the engine: an SMG gateway, the standalone service, or a program that links the library.
- A *routing key* is a value in the request, such as a header, that keeps related requests on one worker.
- A *side* is one role of a plan, with a profile of its own.
  The plan `single` has one side, `pd-pair` has `prefill` and `decode`, and `epd` has `encode` too.
  A side's *pool* is its workers, for one model.
- A request's *band* is its priority class as a number: 200, 100, 0 or -100, and 0 where the request names none.
- A load limit's *use* is its `used`, added up over the workers that it counts.
  Its *ceiling* is `(1 - headroom) × capacity_per_worker`, added up the same way.
- A load limit is *crossed* once its use reaches its ceiling, and it clears once its use falls to `reopen` times the ceiling.
  Its *room* is its ceiling less its use.

The [glossary](glossary.md) explains more of the words that these pages use.

## The twelve keys

A spec has twelve top-level keys, in four groups.

| Group | Keys | What they state |
|---|---|---|
| Routing | `profiles`, `plans`, `bindings` | How a worker is picked, and which requests use which profile. |
| Limits and queues | `admissions`, `tenants` | Rate limits, load limits and the queues of held requests. |
| What a stage may read | `view`, `index`, `signals`, `plugins` | Headers, labels, the prefix index, report values and plugins. |
| Bookkeeping | `apiVersion`, `generation`, `explain` | The format's version, the spec's number and the sampling for explain. |

A request takes the first binding that matches it.
That binding names the profiles that pick the request's workers.
It may also name one admission, which holds the rate limits, the load limits and the scheduler.

The sections below follow the order of the file.

## 1. `apiVersion` and `generation`

```text
apiVersion: smg.policy/v1          # required; exactly this string
generation: 0                      # the spec's own number; 0 or above
```

The operator writes `generation`, or the `ApplyPolicySpec` call that stored the spec does.

## 2. `view`: what every decision may read

```text
view:
  headers: []                      # request headers a stage may read; at most 256, lower case
  block_size:                      # token block size for prefix hashes; unset = the host's own
  boundaries: []                   # token positions the hash index and the prefix ring key on
  max_block_hashes: 256            # prefix block hashes a request carries; 1 to 8190
  max_report_age_ms:               # an older load report counts as missing; unset = no limit
  labels: []                       # worker labels a stage may read; at most 64; key or key=value
  zones: []                        # zones a stage may tell apart; at most 256
  runtimes: []                     # runtime families a stage may tell apart; at most 64
```

Credential headers are refused in `headers`.
The key `runtimes` was first named `engines`, and that name is still read for one release.

## 3. `index`: the prefix index of each model

```text
index:
  "*":                             # a model pattern: an exact id, prefix*, *suffix or *
    kind: tree                     # tree | hash
    ttl_s: 180                     # under hash: seconds a placement lives in a map a host lends
    max_size: 67108864             # a tree's size bound, summed over its workers
    sweep_s: 120                   # seconds between sweeps
```

The kind `tree` keeps radix trees over the prefixes seen.
The kind `hash` keeps the record of sent prefixes, keyed at `view.boundaries`.

## 4. `signals`: named values from worker reports

```text
signals:                           # at most 64
  kv_tokens_used:                  # example name
    unit: tokens                   # required; a report must give this unit
    max_age_ms:                    # an older value reads as no value; unset = no age limit
    across_ranks: sum              # sum | max | min | mean, for a report of several ranks
```

A stage reads a signal as `signal.<name>`.

## 5. `plugins`

```text
plugins:
  my_scorer:                       # example name; a plugin loaded under this name
    failure: open                  # open | closed; closed is refused for a scorer
```

The field `failure` says what the plugin's stage does when the plugin cannot answer.

## 6. `profiles`: how one worker is picked

A profile runs its filters in order, scores the workers that are left, and picks one.

```text
profiles:                          # required; 1 to 65535 profiles
  default:                         # example name
    filter:                        # the filters, in order; default []
      - healthy                    # a filter by its name
      - not-overloaded
      - has-room:                  # the one filter that takes a rule
          used:                    # required; each value times its coefficient, added up
            load.running: 1
          capacity_per_worker: 8   # required; a number above 0, or signal.<name>
          headroom: 0              # the share of the capacity kept free; 0 to under 1
    score:                         # the scorers; default []
      - least-load:                # a scorer with its weight and settings
          weight: 1                # every scorer takes a weight above 0; 1 is the default
      - prefix-affinity            # a scorer by its name alone; weight 1
    pick: best                     # required; one picker
    sent_ttl_ms:                   # how long a send counts; unset = sends do not expire by age
    sent_report_delay_ms:          # how long after a send a report must be sampled to end it; unset
```

### The names a profile can use

| Stage kind | Names |
|---|---|
| Filter | `healthy`, `not-overloaded`, `has-capacity`, `has-room`, `not-tried`, or a plugin's name |
| Scorer | `least-load`, `least-requests`, `fewest-sessions`, `session-affinity`, `prefix-affinity`, `kv-pressure`, `warmup-slice`, `bucket`, `consistent-hash`, `resident-work`, `least-cost`, or a plugin's name |
| Picker | `best`, `round-robin`, `random`, `power-of-two`, `count-first`, `power-of-two-count-first`, `passthrough`, `manual`, `best-with-temperature`, or a plugin's name |

[Stages](stages.md) says what each one does.

### The value names of `used`

The map `used` of `has-room` and of a load limit takes these value names, or `signal.<name>`.

```text
candidate.in_flight
load.active_kv_permille
load.kv_usage_permille
load.queued
load.resident_tokens
load.running
load.waiting_uncached_tokens
request.max_output_tokens
request.prompt_tokens
sent.requests
sent.tokens
```

### Scorer and picker settings

Every scorer takes `weight`, a number above 0 that is `1` by default.
The scorers `least-requests`, `fewest-sessions` and `session-affinity` have no other setting.
The other scorers and two pickers have the settings below, each written as the field reference writes it.

| Stage | Setting | Default | What it is |
|---|---|---|---|
| `least-load` | `kv_pressure_weight` | `0.15` | The weight of the penalty that grows as active KV usage nears full. |
| `least-load` | `mean_prefill_tokens` | `1024` | The token work assumed for a request whose count is unknown. |
| `least-load` | `default_throughput` | `2000` | The drain rate assumed where no worker reports one, in tokens a second. |
| `prefix-affinity` | `threshold` | `0.3` | A match from the record of sent prefixes must cover more than this share of the request. |
| `prefix-affinity` | `decay` | `0` | How much a holder's waiting backlog lowers its match; 0 is off. |
| `prefix-affinity` | `temperature` | `0` | The temperature of the random pick among the workers that hold part of the prefix; 0 is off. |
| `prefix-affinity` | `source` | `merged` | Which record the stage reads: `index`, `predictor` or `merged`. |
| `prefix-affinity` | `accounting_ttl_ms` | `0` | A sent prefix counts for its worker for this many milliseconds, before the worker reports it; 0 is off. |
| `prefix-affinity` | `spill.abs` | `64` | The cap of the second spill bound's margin, in requests. |
| `prefix-affinity` | `spill.rel` | `1.5` | The first spill bound: this multiple of the workers' mean of requests in flight. |
| `prefix-affinity` | `spill.prefix_margin_tokens` | `0` | Raises a holder's margin to one request for every N tokens of its match; 0 does not count the match. |
| `prefix-affinity` | `spill.uncached_credit` | `false` | Whether a request sent to a holder adds only the part of its prompt outside the match to the sent tokens. |
| `kv-pressure` | `spread` | `1` | The KV-use spread above which load wins over affinity; 1 or above is off. |
| `kv-pressure` | `ceiling` | `1` | The KV use of the hottest worker at which load wins over affinity; 1 or above is off. |
| `warmup-slice` | `secs` | `60` | How long after it joins a worker counts as young, in seconds; 0 is off. |
| `warmup-slice` | `share` | `0.25` | The share of misses offered to young or thin workers. |
| `warmup-slice` | `blocks` | `1024` | The index growth that ends a worker's youth, in blocks. |
| `warmup-slice` | `thin_ratio` | `0.5` | The share of the median index under which a worker is thin. |
| `warmup-slice` | `divert_every` | `8` | At most one hit in this many goes to a thin worker; 0 is off. |
| `warmup-slice` | `miss_share` | `0.3` | The overlap share at or under which a hit counts as a miss. |
| `bucket` | `abs_threshold` | `64` | The first spread threshold, in booked tokens. |
| `bucket` | `rel_threshold` | `1.5` | The second spread threshold, as a ratio. |
| `bucket` | `adjust_interval_s` | `5` | The window in which bookings count, and how often the size ranges are adjusted, in seconds. |
| `consistent-hash` | `prefix_tokens` | Unset | The depth at which a request with no routing key is keyed by its prefix, in tokens. |
| `consistent-hash` | `bounded_load.factor` | `1.25` | The relative part of the bounded-load rule. |
| `consistent-hash` | `bounded_load.abs_margin` | `10` | The absolute part of the bounded-load rule, in requests. |
| `resident-work` | `request_tokens` | Required | What one request adds to a worker's resident tokens. |
| `least-cost` | `terms` | Required | The value names whose weighted sum is a worker's cost. |
| `least-cost` | `margin` | `0` | How far above the least cost a worker still ties for the top score: a number, or a map of `absolute` and `relative`. |
| `least-cost` | `unreported` | Unset | What a worker costs when a value is missing: `missing-as-zero`, or `over-least` with `request_cost`. A term that reads a report or a signal requires it. |
| `best`, a picker | `sample` | Required when the map is written | How many workers the picker scores as a random sample; 1 to 64. |
| `best-with-temperature`, a picker | `temperature` | Required | The temperature of the random pick by score; 0 picks as `best` does. |

A spec writes a stage's settings in a map under the stage's name.
A dotted name of the table, such as `spill.abs`, is a key of a map inside that one.

```text
score:
  - prefix-affinity:               # a scorer's settings: a map under its name
      weight: 1                    # every scorer takes weight; above 0
      threshold: 0.3
      spill:                       # the table's spill.abs is the key abs of this map
        abs: 64
        rel: 1.5
        prefix_margin_tokens: 0
        uncached_credit: false
  - consistent-hash:
      bounded_load:                # the table's bounded_load.factor, written the same way
        factor: 1.25
        abs_margin: 10
  - least-cost:
      terms:                       # required; value names with their coefficients
        load.queued: 1
        sent.requests: 1
      margin:                      # a number, or this map
        absolute: 0
        relative: 0
      unreported:                  # unset by default, required beside these terms: missing-as-zero, or this map
        over-least:
          request_cost: 13         # required in over-least; an example
pick:
  best:                            # a picker's setting, written the same way
    sample: 16                     # required when the map is written; 1 to 64
```

## 7. `admissions`: rate limits, load limits and the scheduler

An admission is a named set of limits that a binding refers to.
It can state rate limits, load limits with their scheduler, or both.
A binding that names an admission switches it on, and one that no binding names does nothing.

```text
admissions:                        # at most 16
  batch:                           # example name
    share: 1                       # the part of the room and of the budgets one host may use; above 0 to 1

    # ----- rate limits: each a budget for a minute -----
    rate_limits:                   # at most 4; default []
      - by: tenant                 # tenant | admission: whose budget the limit is
        requests_per_minute:       # unset = no budget
        tokens_per_minute:         # tokens of every kind together
        uncached_tokens_per_minute:  # input tokens that the worker computes
        cached_tokens_per_minute:  # input tokens that the worker takes from its cache
        output_tokens_per_minute:  # tokens of the answer
        burst_s: 60                # 1 to 60; the seconds of each amount that a counter holds
        mode: count-only           # count-only | enforce: only judge and count, or also refuse

    # ----- load limits: what the workers can hold -----
    load_limits:                   # at most 4; default []
      - pool:                      # the side whose pool the limit reads; default the one side of single
        used:                      # required; summed as has-room sums it
          load.queued: 1
          sent.requests: 1
        capacity_per_worker: 4     # required; one worker's capacity, or signal.<name>
        headroom: 0                # the share of the capacity kept free; 0 to under 1
        reopen: 0.9                # the share of the ceiling at which a crossed limit clears

    # ----- the scheduler: the queues that hold requests for the load limits -----
    scheduler:                     # required with a load limit, and written only with one
      mode: count-only             # count-only | enforce: only judge and count, or also hold requests
      retry_after_s:               # required; the range of a refusal's retry hint, in seconds
        min:
        max:
      size:                        # the most requests held over all queues; default the sum of the queues' sizes
      queues:                      # required; 1 to 4
        - priority:                # the queue's bands; default every band
            min:
            max:
          size:                    # required; the most requests of the queue's bands held at one time
          timeout_ms:              # required; the longest that a request of the queue's bands waits
          reserved_share: 0        # the share of every ceiling that the bands under the queue leave free
          starvation_threshold_ms: # the age at which a waiting request is tried first; unset = no ageing
          order: fifo              # fifo | first-fit | best-fit | smallest-first | tenant-fair; all but fifo need ageing
          can_preempt: false       # true: its request that would wait may put out one placed request of a lower band
```

On a load limit a gateway's part is `share` of what the workers' reports leave of the ceiling, and its requests that no report states yet count against it.
It keeps its other requests inside that part, and one request more may pass it where the room holds that request.
So gateways whose shares sum to 1 can still exceed the room, by one request each.
A request can be as large as the room, so at the worst that is as many rooms as there are gateways.

A rate limit's full counter holds `burst_s` seconds of each amount, so one minute can take the amount and one full counter more.
With a `share`, each gateway's counter holds `burst_s` seconds of its own part of the amount.

The scheduler's `mode` governs the hold alone, and each rate limit has a `mode` of its own.
A rate limit refuses or counts and holds no request, so the scheduler serves load limits alone.

A request whose band no queue takes is never held.
A queue that states no `priority` takes every band, so it is its scheduler's one queue.
A queue that states its `size` and `timeout_ms` alone reserves nothing, does not age, and its order is `fifo`.
Every other order needs `starvation_threshold_ms`: the validator refuses one in a queue that does not age.

A queue may say `can_preempt: true` only where another queue's band lies under it.
A request of its bands that would wait may then put out one placed request of a lower band, before the first data frame of its answer.
The request put out is refused with a retry hint of one second, and its room goes to the first waiting request.
That room can come late or not at all: [The policy spec](policy-spec.md#admissions) lists the cases.

The word acts where the scheduler's `mode` is `enforce`, and only on a request whose host waits for that word.
A Rust program that links the library runs the word through `InProcess::preemptible`: in its own process, and for a request that a controller's answer placed.
The standalone service, as a controller, chooses the request and tells the gateway that holds it.

An SMG gateway waits for the word too, alone and beneath a controller, until an answer's first data frame.
[The hold guide](hold-low-priority-requests.md#which-requests-it-holds) lists the requests that it never puts out.
No case proves the word yet on an `epd` binding or beneath a controller: [What works where](what-works-where.md) has each row.

For one release a spec that writes a word of the old layout is refused at that word, with its new place named.
Seven of the words stood directly under an admission's name: `enabled`, `mode`, `priority`, `queue_size`, `queue_timeout_ms`, `retry_after_s` and `bands`.
The two others are the `capacity` of a load limit and of a `has-room` rule.

Elsewhere those names are fields in use: a rate limit's `mode` and the scheduler's, a queue's `priority` and `match.priority`, and the scheduler's `retry_after_s`.
Two fields named `enabled` are written as before: a binding's `overload.enabled`, and the form `admission: { enabled: false }` on a binding, which names no admission.

The value name `sent.uncached_tokens` belongs to a load limit alone.
A load limit of the `single` side takes it in a host's own process and in the standalone service.
A load limit of the `prefill` or `decode` side takes it in a host's own process, where `pd-pair` and `epd` bindings alone name its admission.
Every other load limit refuses it.

## 8. `tenants`

```text
tenants:                           # at most 1,024 ids
  "*":                             # every request that no id names, and a request of no tenant
    max_priority:                  # the tenant's highest priority band; unset = no bound
```

The engine cuts the band that a tenant's request states down to `max_priority`.

## 9. `plans`

```text
plans:
  pd-pair:
    pairing: lenient               # off | lenient | strict: how strictly a prefill pairs with a decode
    decode: with-prefill           # with-prefill | after-prefill: when a pair's decode side is picked
```

The block states the rules of the `pd-pair` plan once, for every binding of that plan.
It takes no other plan's name, and its `pairing` rules the pair inside an `epd` binding too.

## 10. `bindings`: which requests use what

The bindings are read in order, and the first match wins.
With no binding, the spec's one profile serves every request that takes one worker.

```text
bindings:                          # default []; not empty where the spec has several profiles
  - match:                         # which requests the binding applies to; default { model: "*" }
      model: "*"                   # an exact id, prefix*, *suffix or *
      phase: []                    # single | prefill | decode | encode; [] = every phase
      tenant:                      # the tenant the request resolved to
      priority:                    # the request's priority band, a closed range
        min:
        max:
      header:                      # a request header
        name:                      # required in header; lower case; listed in view.headers
        values: []                 # [] = the header being present is enough
      prompt_tokens:               # the request's prompt size, a closed range
        min:
        max:
      uncached_tokens:             # the request's estimated uncached tokens, a closed range
        min:
        max:
      labels: []                   # chooses no request: a worker must carry every label; each listed in view.labels

    plan: single                   # single | pd-pair | epd: which roles one decision fills
    profile:                       # the profile of a single decision
    profiles: {}                   # a map of side to profile name: single, or every side of the plan
    admission:                     # an admission's name; the form { enabled: false } is still read, and names none
    override: locked               # allowed | locked: may a request name the profile that decides it
    shadow:                        # a profile's name, or a map by side: it decides beside the live one and is only counted

    canary:                        # a second profile that decides a share of the requests
      profile:                     # the canary's profile under the single plan
      profiles: {}                 # or the canary's profiles, as a map of side to profile name
      percent:                     # the percent of routing keys the canary decides; 1 to 100
      tenants: []                  # the tenants whose requests the canary decides
      header:                      # a request header that selects the canary, as match.header
        name:
        values: []

    overload:                      # the binding's settings for the overload check
      enabled: true                # whether the host's overload thresholds keep a worker out at all
      shed_when_all_vetoed: false  # refuse with 503 when every usable worker is over, instead of falling back
      waiting_requests:            # kept only so that a number written here is refused
      token_usage:                 # kept only so that a number written here is refused

    routing_key:                   # where the binding's requests take their routing key from
      sources:                     # required; read in order, and the first with a value is the key
        - header: x-smg-routing-key  # example; a request header to read
          max_bytes: 128           # the longest value the source accepts, in bytes; 1 to 8192
        - rid: true                # reads the request's own id; default false
        - header: x-forwarded-for  # example
          client: true             # the header tells one client from another, not one session; default false
        - header: x-smg-target-worker  # example
          target: true             # the header picks one worker by its number and gives no key; default false; one at most
      strip_lineage: false         # cut the turn and retry suffixes off a key

    sessions:                      # the sessions rule
      sticky_header:               # the header whose value is the session key; required without routing_key
      headers: []                  # the headers looked up in order for the key; [] = only the sticky header
      ttl_s: 14400                 # how long an idle key stays pinned, in seconds
      sweep_s: 120                 # the seconds between sweeps of idle keys
      assignment: delegate         # delegate | random | min_load | min_group: how a new key finds its worker
      inflight_cap: 2              # requests of one key in flight before the next one is placed again
      issue_session_id: false      # whether a request that carries no key is given one
      recovery: original           # original | latest: which of a key's two pins wins
      rule_placed: told            # told | untold: is a request the rule placed reported to the stages
      sides:                       # a list such as [prefill]: prefill, decode or both; unset = both sides
```

The field `match.labels` chooses no request: it holds the binding's requests to the workers that carry every label.
A canary sets exactly one of `percent`, `tenants` and `header`.
The field `match.uncached_tokens` is read where the engine estimates it: in an SMG gateway, and in the standalone service on a `single` binding.

### A `pd-pair` and an `epd` binding

A `single` binding names its profile as `profile`, or as `profiles` with the key `single`.
A `pd-pair` binding names a profile for `prefill` and for `decode`, and an `epd` binding names one for `encode` too.
Under those two plans a shadow is a map by side, of `prefill`, `decode` or both.
A canary's `profiles` take the same sides, and `encode` too under `epd`.

```text
bindings:                          # the words whose form differs under these two plans; the others stand as above
  - match:
      model: "chat-*"              # example
    plan: pd-pair
    profiles:                      # both sides, each with a profile's name
      prefill: prefill-live        # example names
      decode: decode-live
    shadow:                        # prefill, decode or both; a profile that no live decision uses
      decode: decode-shadow
    canary:
      profiles:                    # prefill, decode or both; a side left out keeps the binding's own
        prefill: prefill-next
      percent: 5

  - match:
      model: "vision-*"            # example
    plan: epd
    profiles:                      # all three sides
      encode: encode-live
      prefill: prefill-live
      decode: decode-live
```

## 11. `explain`

```text
explain:
  sample: 0                        # keep every Nth pick or refusal for explain; 0 = none
```

## One idea, several places

The spec writes some ideas in more than one place.
This table lists them, so that a reader can hold the places side by side.

| Idea | Where the spec writes it |
|---|---|
| A worker is too busy | `has-room` in a profile's filter, `load_limits` in an admission, and `overload` on a binding. |
| A queue's size | Each queue's own `size`, and the scheduler's `size` over all its queues. |
| Priority | A queue's `priority`, `match.priority` on a binding, and a tenant's `max_priority`. |
| Whether anything is held or refused | A binding that names the admission, the scheduler's `mode` for holding, and each rate limit's own `mode` for refusing; each `mode` is `count-only` by default. |
| A binding's profile | `profile` for the `single` plan, and `profiles` by side. |

A queue that states no `priority` holds every band: `{ max: -1 }` holds the bands under 0 alone.
A tenant's own rate budget is not written under `tenants`: it is an admission and a binding that matches the tenant.
