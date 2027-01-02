# The full policy spec in one file

**Main reads this target spec but for the keys and names below; [What changed against the spec on main](#what-changed-against-the-spec-on-main) lists the changes, and main has made some already.**
**Unread on main: `candidate.in_flight` in a `decode` load limit.**

The page shows every key of the target spec at once, as one annotated file.
Each key is shown with its default, and a comment says what the key is for.
The file is a shape to read, not a spec to run.

[The target design](design-target-spec.md) explains each part with an example.
The spec that main reads today is on [Spec field reference](spec-field-reference.md) and on [The policy spec](policy-spec.md).

## The words the comments use

- A *gateway* is the program that reads the spec and decides.
- A *role* is what a worker does for a request: `single`, `prefill`, `decode` or `encode`.
  The plan `single` has one role, `pd-pair` has `prefill` and `decode`, and `epd` has `encode` too.
- A request's *priority* is a number: a bigger number is more urgent, and `view.priority` says how it is read.
- A worker's *load* under a load limit is each metric times its multiplier, added up.
- A worker is *overloaded* from reaching a non-cap load limit until its load falls to `reopen_at_percent` of it (90 by default) and below it.
- A worker is *full* while it is at an admission's cap on requests in flight and is not overloaded.
  A request waits for a full worker, and no filter refuses for it.
- To *evict* a request is to stop it at its worker, so that a more urgent one can go.
- A *routing key* is a value in the request, such as a header, that keeps related requests on one worker.

## The spec

```text
# How to read this file:
#   a value beside a key is the key's default, and a key with no value is unset by default
#   `required` marks a key that has no default: the value beside it is an example
#   `example` marks a name that is the operator's own choice
#   `a | b` lists the values that a key takes
#   a block such as `canary` is unset by default: its values are what it reads once it is written

# ====================================================================================================
# 1. apiVersion and generation
# ====================================================================================================
apiVersion: smg.policy/v1          # required; exactly this string
generation: 0                      # the spec's own number; 0 or above

# ====================================================================================================
# 2. view: what every decision may read
# ====================================================================================================
view:
  headers: []                      # request headers a stage may read; at most 256, lower case
  block_size:                      # token block size for prefix hashes; unset = the gateway's own
  boundaries: []                   # token positions the hash index and the prefix ring key on
  max_block_hashes: 4096           # prefix block hashes a request carries; 1 to 8190
  labels: []                       # worker labels a stage may read; at most 64; key or key=value
  zones: []                        # zones a stage may tell apart; at most 256
  runtimes: []                     # runtime families a stage may tell apart; at most 64

  priority:                        # how a request's priority is read; one table for the spec
    header: x-smg-priority         # the request header that states the priority
    values:                        # the header's values, each with its priority
      system: 200
      interactive: 100
      default: 0
      bulk: -100
    default: 0                     # the priority where neither the header nor the tenant states one

  routing_key:                     # where a request's routing key is read from; one definition for the spec
    sources:                       # required in routing_key; read in order, and the first with a value is the key
      - header: x-smg-routing-key  # example; a request header to read
        max_bytes: 128             # the longest value the source accepts, in bytes; 1 to 8192
      - rid: true                  # reads the request's own id; default false
      - header: x-forwarded-for    # example
        client: true               # the header tells one client from another, not one session; default false
      - header: x-smg-target-worker  # example
        target: true               # the header picks one worker by its number and gives no key; default false; one at most
    strip_lineage: false           # cut the turn and retry suffixes off a key

# ====================================================================================================
# 3. index: the prefix index of each model
# ====================================================================================================
index:
  "*":                             # a model pattern: an exact id, prefix*, *suffix or *
    kind: tree                     # tree | hash
    ttl_s: 86400                   # the seconds that an unused prefix or placement lives
    max_size: 67108864             # a tree's size bound, summed over its workers
    sweep_s: 120                   # seconds between sweeps
    peer_reads:                    # how a request names a peer: the worker its own worker reads a cached prefix from
      enabled: true                # false = no request names one
      min_tokens: 2048             # the fewest tokens a peer must hold past the worker's own share of the prompt
      domain_label:                # example: rack; overrides pairing_protocol; name only a peer with the worker's own value of it
      locality_label:              # example: node; prefer peers with the reader's value at equal depth
      max_source_kv_permille: 900  # skip peers whose active KV occupancy is at or above this permille ceiling (1..1000)
      skip_when_idle: false        # true = skip peer reads while a complete, verified report shows the reader idle
      idle_min_tokens:             # higher token floor when a complete, verified report shows the reader idle; unset = min_tokens

# ====================================================================================================
# 4. signals: named values from worker reports
# ====================================================================================================
signals:                           # at most 64
  kv_tokens_used:                  # example name
    unit: tokens                   # required; a report must give this unit
    max_age_ms:                    # an older value reads as no value; unset = no age limit
    across_ranks: sum              # sum | max | min | mean, for a report of several ranks

# ====================================================================================================
# 5. plugins
# ====================================================================================================
plugins:
  my_scorer:                       # example name; a plugin loaded under this name
    failure: open                  # open | closed; closed is refused for a scorer

# ====================================================================================================
# 6. profiles: how one worker is picked
# ====================================================================================================
profiles:                          # required; 1 to 65535 profiles
  default:                         # example name
    filter:                        # the filters, in order; default []
      - healthy                    # a filter by its name
      - has-capacity:              # the one filter that asks whether a worker is overloaded
          limits: []               # its own limits, each written as a load limit is, with no reopen_at_percent;
                                   # [] = the admission's; the two built in (load.queued at 8, KV usage at 800 thousandths)
                                   # apply where it writes no limit on a load;
                                   # a worker's registration sets those two numbers first, then the gateway's two threshold flags;
                                   # a session's request reads the two built in and the admission's caps on candidate.in_flight
          refuse_when_all_overloaded: false   # where every worker is overloaded: true = refuse; false = send anyway;
                                   # a worker at an admission's cap alone is full, not overloaded: a request waits for it
          refusal:                 # how that refusal is answered
            status: 503            # the answer's status
            headers: {}            # headers added to the answer; Retry-After is computed
    score:                         # the scorers; default []
      - least-load:                # a scorer with its weight and settings
          weight: 1                # every scorer takes a weight above 0; 1 is the default
      - prefix-affinity            # a scorer by its name alone; weight 1
    pick: best                     # required; one picker
    sent_ttl_ms:                   # how long a send counts toward a worker's load; unset = no send ends by its age
    sent_report_delay_ms:          # a load report ends a send's count only if it was taken this long after the send; unset

# ====================================================================================================
# 7. sessions: the sticky rules, each under a name
# ====================================================================================================
sessions:                          # a map of name to rule; a binding names one
  sticky:                          # example name; a rule names no key: its key is the spec's view.routing_key
    ttl_s: 14400                   # how long an idle key stays pinned, in seconds
    sweep_s: 120                   # the seconds between sweeps of idle keys
    assignment: delegate           # delegate | random | min_load | min_group: how a new key finds its worker
    inflight_cap: 2                # requests of one key in flight on its worker before the next goes through the stages again
    issue_session_id: false        # whether a request that carries no key is given one;
                                   # the id comes back under the first header of view.routing_key that accepts its 32 bytes
    recovery: original             # original | latest: which of a key's two pins wins
    rule_placed: told              # told | untold: whether the stages count a request that the sticky rule placed by itself
    sides:                         # the sides of a pair that the rule covers, such as [prefill]: prefill, decode or both; unset = both

# ====================================================================================================
# 8. admissions: rate limits, load limits and the scheduler
# ====================================================================================================
admissions:                        # at most 16
  batch:                           # example name
    share: auto                    # auto | a number above 0, at most 1: the part of the limits and budgets that one gateway uses,
                                   # where several decide by themselves. With auto, the share is 1 divided by the gateway count.
                                   # The controller supplies the count for the specs it pushes.
                                   # For a local spec, the gateway counts Ready, non-terminating pods under --router-selector.
                                   # Without a selector, it counts live mesh members once per address.
                                   # The count is at least one. With neither source, the gateway takes the whole.

    # ----- rate limits: each a tenant's own budget for a minute, or one budget for all tenants -----
    rate_limits:                   # at most 4, default []
                                   # the requests of no tenant share one budget, of the limit's own amounts
      - requests_per_minute:       # unset = no budget; a limit states one amount at least
        tokens_per_minute:         # tokens of every kind together: the prompt is charged at the decision, the answer at its end
        input_tokens_per_minute:   # all prompt tokens
        output_tokens_per_minute:  # tokens of the answer
        cached_tokens_per_minute:  # prompt tokens the worker reuses
        uncached_tokens_per_minute: # prompt tokens the worker computes
        mode: count-only           # set enforce to refuse requests over budget
        burst_s: 60                # each budget holds 1 to 60 seconds of each amount
        shared: false              # true = one budget for all tenants; such a limit writes no tenants
        tenants:                   # amounts of their own for named tenants; default {}
          team-a:                  # example; a tenant's id, listed under the top-level tenants; "*" is no entry here
            requests_per_minute: 300   # override any of the six amounts and inherit the rest
        refusal:                   # how a request over a budget is answered; two limits of one admission that can
                                   # refuse with the same amount write the same block
          status: 429              # the answer's status
          headers: {}              # headers added to the answer; Retry-After is computed, and left out where no retry helps

    # ----- load limits: how much one worker may carry, by role -----
    load_limits:                   # a map by role: single | prefill | decode | encode; at most 4 limits over all roles
                                   # each role that writes limits names a metric that moves at a send: a sent. name, or candidate.in_flight
      prefill:                     # the role whose workers the limits below measure
        - limit: 200000            # required; the most for one worker: a number above 0, signal.<name>, or load.max_running,
                                   # the worker's own running window (a worker that states none is not bound)
          metrics:                 # required; what is measured: each metric times its multiplier, added up
            - name: load.waiting_uncached_tokens   # required; one name of the list below
              multiplier: 1        # what one unit of the metric counts; above 0
            - name: sent.tokens    # a second metric: what the gateway sent since the worker's last report
          reopen_at_percent: 90    # a worker that reached the limit is overloaded until its load falls to this percent of it;
                                   # at 100 it has capacity again as soon as its load is under the limit;
                                   # a whole number, 1 to 100
          headroom_percent: 0      # the percent of the limit kept free; a whole number, 0 to 99
      decode:
        - limit: 800               # 800 thousandths of the KV cache, which is 80 percent
          metrics:
            - name: load.kv_usage_permille
            - name: sent.requests
              multiplier: 10       # example: each request that no report shows yet counts 10 thousandths

    # ----- the scheduler: the queues in which requests wait -----
    scheduler:                     # written only where requests are to wait, and then it holds them; load limits may be written with none
      retry_after_s:               # required; the range of a refusal's retry hint, in seconds
        min:
        max:
      size:                        # the most requests held over all queues; default the sum of the queues' sizes
      refusal:                     # how a request is answered that a full queue refuses, or that waited its queue's timeout_ms
        status: 429                # the answer's status
        headers: {}                # headers added to the answer; Retry-After is computed
      queues:                      # required; 1 to 8; the queue of the higher priority goes first
        - priority:                # one priority value, and no two queues share one; unset = the top queue, one at most
                                   # a queue takes its priority and every number under it, down to the next queue;
                                   # a request whose number is over the highest queue never waits;
                                   # the unset top queue holds every number above the others
          size:                    # required; the most requests held in the queue at one time
          timeout_ms:              # required; the longest that a request waits in the queue
          limit_percent: 100       # the queue's own ceiling: its requests pass while a worker is under this percent of each load limit;
                                   # a whole number, 1 to 100; not above that of the queue over it
          starvation_threshold_ms: # age and minimum interval for one aged turn ahead of higher priorities (and 1:3 interleaving under smallest-first); unset = off
          order: fifo              # fifo | first-fit | best-fit | smallest-first | tenant-fair: which waiting request goes next;
                                   # past half of timeout_ms a request is passed no more; smallest-first instead lets up to 3 smaller go per arrival-order turn, from that age or from starvation_threshold_ms;
                                   # first-fit and best-fit go as fifo where no load limit names a request. metric
          can_preempt: false       # true: its request that would wait may evict a request of a lower queue;
                                   # true is refused where no queue under it writes preemptible: before_first_byte or always
          preemptible:             # never | before_first_byte | always: how far an eviction reaches into the queue's own requests;
                                   # unwritten: never

# ====================================================================================================
# 9. tenants
# ====================================================================================================
tenants:                           # at most 65,536 ids; a tenant that a binding, a canary or a rate limit names is listed here
  "*":                             # every tenant, for a key that its own entry does not write, and a request of no tenant
    priority:                      # the tenant's own priority, for a request whose header states none;
                                   # first written of the tenant's entry, "*", and view.priority.default
    max_priority:                  # the cap: a request is raised only as far as this, and may always state less;
                                   # the tenant's own entry, or "*" where absent; with neither written, no cap
  team-a: {}                       # example; the rate limit above names this tenant, so it is listed; an entry may write no key

# ====================================================================================================
# 10. plans
# ====================================================================================================
plans:
  pd-pair:
    pairing: lenient               # off | lenient | strict: how strictly a prefill pairs with a decode
    decode: with-prefill           # with-prefill | after-prefill: when a pair's decode worker is picked

# ====================================================================================================
# 11. bindings: who (which requests) and what (things defined above, by their names)
# ====================================================================================================
bindings:                          # read in order, and the first match wins; default []; not empty where the spec has several profiles
                                   # the bindings of the plans pd-pair and epd come first: the spec check says so, and refuses nothing
  - match:                         # who: which requests the binding takes; default { model: "*" }
      model: "*"                   # an exact id, prefix*, *suffix or *
      tenant:                      # the tenant the request resolved to
      priority:                    # the request's priority, a closed range
        min:
        max:
      header:                      # one request header
        name:                      # required in header; lower case; listed in view.headers
        values: []                 # [] = the header being present is enough
      prompt_tokens:               # the request's prompt size, a closed range
        min:
        max:
      uncached_tokens:             # the request's estimated uncached tokens, a closed range
        min:
        max:

    plan: single                   # what, from here on; single | pd-pair | epd: which roles one decision fills
    profile:                       # a profile's name, or a map of role to profile name
    admission:                     # one admission's name; unset = none
    sessions:                      # the name of a rule of the block sessions; unset = no sticky rule
    labels: []                     # a worker must carry every label to serve the binding's requests; each listed in view.labels
    override: locked               # allowed | locked: may a request name the profile that decides it
    compare:                       # a profile's name, or a map by role: it decides beside the live one and is only counted

    shadow:                        # the workers that get a copy of the binding's requests, on a host that sends copies
      labels: []                   # a worker must carry every label to get the copies; each listed in view.labels; unset = each set of workers with the label smg.ai/shadow
      percent: 100                 # the percent of routing keys whose requests are copied; 1 to 100; without labels this or live_workers
      live_workers:                # copy every request of this many live workers, in place of percent; 1 or more

    canary:                        # a second profile that decides a share of the requests
      profile:                     # a profile's name, or a map of role to profile name
      percent:                     # the percent of routing keys the canary decides; 1 to 100
      tenants: []                  # the tenants whose requests the canary decides
      header:                      # a request header that selects the canary, as match.header
        name:
        values: []

# ====================================================================================================
# 12. explain
# ====================================================================================================
explain:
  sample: 0                        # keep every Nth pick or refusal for explain; 0 = none
```

## One note for each block

A spec has thirteen top-level keys.
A request takes the first binding that matches it.
That binding names the profile that picks the request's worker, and it may name one admission and one sticky rule.

| Key | In one sentence |
|---|---|
| `apiVersion`, `generation` | The format's version, and the spec's own number. |
| `view` | What every decision may read: headers, labels and zones, and how a request's priority and its routing key are read. |
| `index` | The prefix index of each model, which records which worker has which prompt. |
| `signals` | Named values of a worker's report, which a stage or a load limit reads as `signal.<name>`. |
| `plugins` | The plugins that a profile names, and what a stage does when its plugin cannot answer. |
| `profiles` | How one worker is picked: the filters drop workers, the scorers rate the rest, and one picker picks. |
| `sessions` | The sticky rules, each under a name: a rule keeps the requests of one session on one worker. |
| `admissions` | Rate limits, load limits and the scheduler, under a name that a binding points to. |
| `tenants` | The tenants that the spec names, each with its own priority and its highest priority. |
| `plans` | The rules of the plan `pd-pair`, stated once for every binding of that plan. |
| `bindings` | Who and what: which requests a binding takes, and the plan, profile, admission and sticky rule that serve them. |
| `explain` | Which decisions are kept, so that an operator can read why a worker was picked. |

## The names that the spec takes

### The stages of a profile

| Stage kind | Names |
|---|---|
| Filter | `healthy`, `has-capacity`, `not-tried`, or a plugin's name |
| Scorer | `least-load`, `least-requests`, `fewest-sessions`, `session-affinity`, `prefix-affinity`, `kv-pressure`, `warmup-slice`, `bucket`, `consistent-hash`, `resident-work`, `least-cost`, or a plugin's name |
| Picker | `best`, `round-robin`, `random`, `power-of-two`, `count-first`, `power-of-two-count-first`, `passthrough`, `manual`, `best-with-temperature`, or a plugin's name |

[Stages](stages.md) says what each stage of main does.

### The names of a metric

A metric of a load limit, and of a limit of `has-capacity`, takes one of these names:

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
sent.uncached_tokens
signal.<name>
```

`candidate.in_flight` counts the gateway's own requests in flight on a worker.
The two `request.` names read the request that is being decided.
The key `limit` takes one name of its own: `load.max_running`, the worker's own running window.

### The value names of `least-cost`

The `terms` of the scorer `least-cost` take these names, as on main:

```text
candidate.in_flight
load.active_kv_permille
load.kv_usage_permille
load.queued
load.resident_tokens
load.running
load.waiting_uncached_tokens
sent.requests
sent.tokens
signal.<name>
```

## How a stage's settings are written

Every scorer takes `weight`, a number above 0 that is `1` by default.
The scorers `least-requests`, `fewest-sessions` and `session-affinity` have no other setting.
The other scorers and two pickers have the settings below, as on main.

| Stage | Setting | Default | What it is |
|---|---|---|---|
| `least-load` | `kv_pressure_weight` | `0.15` | The weight of the penalty that grows as active KV usage nears full. |
| `least-load` | `mean_prefill_tokens` | `1024` | The token work assumed for a request of unknown size; `single` workers charge a quarter per reported running or unreported in-flight request when a peer reports. |
| `least-load` | `default_throughput` | `2000` | The drain rate assumed where no worker reports one, in tokens a second. |
| `prefix-affinity` | `threshold` | `0.3` | A match from the record of sent prefixes must cover more than this share of the request. |
| `prefix-affinity` | `decay` | `0` | How much a holder's waiting backlog lowers its match; 0 is off. |
| `prefix-affinity` | `temperature` | `0` | The temperature of the random pick among the workers that have part of the prefix; 0 is off. |
| `prefix-affinity` | `source` | `merged` | Which record the stage reads: `index`, `predictor` or `merged`. |
| `prefix-affinity` | `accounting_ttl_ms` | `0` | A sent prefix counts for its worker for this many milliseconds, before the worker reports it; 0 is off. |
| `prefix-affinity` | `spill.abs` | `64` | The cap of the second spill bound's margin, in requests. |
| `prefix-affinity` | `spill.rel` | `1.5` | The first spill bound: this multiple of the workers' mean of requests in flight. |
| `prefix-affinity` | `spill.prefix_margin_tokens` | `0` | Raises a holder's margin to one request for every N tokens of its match; 0 does not count the match. |
| `prefix-affinity` | `spill.uncached_credit` | `false` | Whether a request sent to a holder adds only the part of its prompt outside the match to the sent tokens. |
| `kv-pressure` | `spread` | `1` | A worker's KV use above the coldest worker's; load decides a request whose preferred holder is past it; 1 or above is off. |
| `kv-pressure` | `ceiling` | `1` | A worker's KV use; load decides a request whose preferred holder is past it; 1 or above is off. |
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
| `consistent-hash` | `session_key_keeps_overloaded_owner` | `true` for a lone ring without `prefix_tokens` or `bounded_load` under bare `best`, otherwise `false` | While the binding steers, a session key can [keep its overloaded owner](policy-spec.md#a-ring-that-holds-a-key-across-the-overload-veto). |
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

## A binding under `pd-pair` and `epd`

Under the plan `single` a binding's `profile` is one name.
Under `pd-pair` it is a map with a profile for `prefill` and for `decode`, and under `epd` for `encode` too.
A `compare` profile and a canary's `profile` are written the same way.

```text
bindings:
  - match:
      model: "chat-*"              # example
    plan: pd-pair
    profile:                       # both roles, each with a profile's name
      prefill: prefill-live        # example names
      decode: decode-live
    admission: batch
    sessions: sticky
    compare:                       # prefill, decode or both; a profile that no live decision uses
      decode: decode-trial
    canary:
      profile:                     # prefill, decode or both; a role left out keeps the binding's own
        prefill: prefill-next
      percent: 5

  - match:
      model: "vision-*"            # example
    plan: epd
    profile:                       # all three roles
      encode: encode-live
      prefill: prefill-live
      decode: decode-live
```

## What changed against the spec on main

The target spec breaks the format that main reads.
No release has shipped that format, so nothing reads the old layout: a spec is rewritten.
[The target design](design-target-spec.md#what-changes-against-main) has the same changes part by part.

| On main | In the target spec | What changed |
|---|---|---|
| The filter `not-overloaded` | Removed | `has-capacity` asks the question, and its two numbers stay built in: `load.queued` at 8, and KV usage at 800 thousandths. |
| The filter `has-room`, with `used`, `capacity_per_worker` and `headroom` | Removed | `has-capacity` writes `limits` of its own. |
| The filter `has-capacity`, with `refuse_when_all_overloaded` and `refusal` | `has-capacity`, with `limits`, `refuse_when_all_overloaded` and `refusal` | It reads load limits, for each worker by itself. |
| `admissions.<name>.share` defaults to `auto`. Pushed specs use the controller's count. Local specs count Ready, non-terminating pods under `--router-selector`, otherwise live mesh members by address. With neither, each takes the whole. | `share`, `auto` by default | Under `auto` a gateway takes one part in as many as there are gateways. A number still states the part. |
| `rate_limits[].shared` or the deprecated `rate_limits[].by` | `rate_limits[].shared` | For one release, a limit can still use `by: tenant` for `shared: false` or `by: admission` for `shared: true`. |
| `rate_limits[].tenants`, overriding only amounts the limit states | `rate_limits[].tenants` | Named tenants may override any of the six amounts. |
| `candidate.in_flight` in `single` and `prefill` alone (`request.prompt_tokens` and `request.max_output_tokens` are read) | `candidate.in_flight` in `decode` too, `request.prompt_tokens` and `request.max_output_tokens` | New names of a metric. |
| Under a scheduler, each listed non-`encode` role's load limits name a `sent.` name, or `candidate.in_flight` on `single` or `prefill` | Each role's limits name at least one `sent.` name or `candidate.in_flight` | An admission of caps on `candidate.in_flight` alone stands. Every multiplier is above 0. |
| `scheduler`, optional with load limits (written where requests wait) | `scheduler`, written only where requests wait | Load limits already stand with no scheduler on main. |
| `queues[].preemptible`, `never` by default; only an embedded host puts an evicted request back | `queues[].preemptible` | The gateway also puts a request evicted before its first byte back in its queue, and under `always` ends a started stream with an error. |
| `tenants` | `tenants` | A tenant that a binding, a canary or a rate limit names is listed there. |
| `bindings[].match.phase` | Removed | A single request passes over a binding of `pd-pair` or `epd`. A spec writes those bindings first. |
| `bindings[].match.labels` | `bindings[].labels` | Moved out of `match`: labels choose workers, not requests. |
| `bindings[].profile` and `bindings[].profiles` | `bindings[].profile` | One key: a name, or a map of role to profile name. |
| `bindings[].canary.profile` and `bindings[].canary.profiles` | `bindings[].canary.profile` | One key, as the binding's. |
| `bindings[].admission: { enabled: false }` | Removed | The key takes an admission's name alone. |
| `bindings[].overload`, with its four fields | Removed | Its one live choice is `refuse_when_all_overloaded`, on the filter. |
