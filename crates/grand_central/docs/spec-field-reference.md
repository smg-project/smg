# Spec field reference

This page lists every field of a policy spec, in the order of the file.
Each row gives the type from the crate's [JSON schema](../policyspec.schema.json) and the bounds and defaults the crate uses.
Where the schema states no default, the row gives what the crate reads when the field is absent.
It is a page to look a field up on: [Write a policy spec](write-a-spec.md) explains the file, and [the policy spec](policy-spec.md) has each field's rules.

A spec that writes a field these tables do not list is refused, and the refusal names the field.
The one exception is the settings of a stage that a host registers itself: [A stage with parameters](extending.md#a-stage-with-parameters) covers those.
The schema does not state every rule, so a spec that fits these tables can still be refused.

In the tables, "Unset" means that the field has no default and is read as absent.

## The top level

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `apiVersion` | string | Exactly `smg.policy/v1` | Required | The format's version. |
| `generation` | integer | 0 or above | `0` | The spec's number: written by the operator, or by the `ApplyPolicySpec` call that stored the spec. |
| `view` | map | See below | Empty | What the host builds into every decision's view. |
| `index` | map of model pattern to index settings | A pattern is an exact id, `prefix*`, `*suffix` or `*` | Empty | Each model's prefix-index settings. |
| `signals` | map of name to signal | At most 64; a name is a lower-case letter, then lower-case letters, digits and `_`, 63 bytes at most | Empty | The named report values the spec's stages read. |
| `plugins` | map of name to plugin | Each a plugin loaded under that name | Empty | The plugins the spec's profiles name. |
| `profiles` | map of name to profile | 1 to 65535; a name of one character or more | Required | The profiles. |
| `sessions` | map of name to rule | A name is written as a signal's: `by_talk` is taken, and `by-talk` is refused | Empty | The sticky rules that bindings can name. |
| `admissions` | map of name to admission | At most 16; a name is written as a signal's | Empty | The holds and rate limits that bindings refer to. |
| `tenants` | map of tenant id to tenant | Up to 65,536 nonempty ids plus the key `"*"` | Empty | What the spec states of each tenant. |
| `plans` | map | See below | See below | The plans' rules. |
| `bindings` | list of bindings | Not empty where the spec has several profiles | `[]` | The bindings in order; the first match wins. With none, the spec's one profile serves every request that takes one worker. |
| `explain` | map | See below | See below | Which decisions are kept for explain. |

## `view`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `headers` | list of strings | At most 256, unique, lower case; credential headers refused | `[]` | The request headers that a stage may read. |
| `priority` | map | See below | See below | How a request states its priority: a header, and the table of the header's values. |
| `block_size` | integer | 1 or above | Unset: the host's own | The token block size used to hash prefixes until a worker publishes its own. |
| `boundaries` | list of integers | Each 1 or above, ascending | `[]` | The token positions the hash index and the prefix-hash ring key on. |
| `max_block_hashes` | integer | 1 to 8190 | `4096` | How many prefix block hashes a request carries into the view. |
| `labels` | list of strings | At most 64, unique; each `key` or `key=value` | `[]` | The worker labels a stage may read. |
| `zones` | list of strings | At most 256, unique; each not empty | `[]` | The zones a stage may tell apart. |
| `runtimes` | list of strings | At most 64, unique; each not empty | `[]` | The runtime families a stage may tell apart. The key's first name, `engines`, is still read for one release. |
| `routing_key` | map | See below | Unset | Where every binding's requests read their routing key. |

### `view.routing_key`

Every binding uses this block where the view names it.
Without it, a spec gives its requests no key, and no binding may name a sessions rule.
The validator checks the block once and reports an entry's errors under `view.routing_key.sources[M]`.

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `sources` | list | 1 to 8 plain entries, plus up to 4 client and 1 target; 13 at most | Required | The sources, read in order; the first with a value is the key. |
| `sources[].header` | string | Lower case; credential headers refused | Unset | A request header to read. |
| `sources[].rid` | boolean | | `false` | `true` reads the request's own id. |
| `sources[].max_bytes` | integer | 1 to 8192 | `128` | The longest value the source accepts, in bytes. |
| `sources[].client` | boolean | | `false` | The header tells one client from another, not one session. |
| `sources[].target` | boolean | | `false` | The header picks one worker by number, among those that can serve the request, and gives no key. Only a profile that scores by `consistent-hash` with no `prefix_tokens` reads it. |
| `strip_lineage` | boolean | | `false` | Whether to cut the turn and retry suffixes off a key, so that `conv_t2_r1` is keyed as `conv`. |

### `view.priority`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `header` | string | A header name by the rules of `view.headers`; credential headers refused | `x-smg-priority` | The request header that states a priority. |
| `values` | map of string to integer | At most 64, none empty, each once; a value is read trimmed and with no regard to ASCII case | `system: 200`, `interactive: 100`, `default: 0`, `bulk: -100` | The header's values, each with the priority it states. A value that the table lacks states nothing. |
| `default` | integer | A signed 32-bit integer | `0` | The priority when the header, host and tenant supply none. |

Under a spec that states or reads priority, the engine takes the first priority supplied by the header table, a nonzero `PlaceRequest::priority`, the tenant's `priority` or `view.priority.default`.
It then applies the [tenant's cap](policy-spec.md#tenants).

## `index.<pattern>`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `kind` | string | `tree` or `hash` | `tree` | Radix trees over the prefixes seen, or the record of sent prefixes keyed at `view.boundaries`. |
| `ttl_s` | integer | 1 or above | `86400` under `tree`, `180` under `hash` | Seconds without use after which a lent map (`hash`) drops a placement or a lent tree (`tree`) a prefix; `4294967295` never drops a prefix. The crate's own record never expires. |
| `max_size` | integer | 1 or above | `67108864` | A tree's size bound, summed over its workers: tokens, or for text the characters plus 1024 a node. For the record of sent prefixes, divide it by the block size. |
| `sweep_s` | integer | 1 or above | `120` | The seconds between sweeps; `4294967295` starts no sweep. |
| `peer_reads` | map | See below; refused under a host that names no peer | The defaults below | How a request names the worker that its own worker reads a cached prefix from. |

### `index.<pattern>.peer_reads`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `enabled` | boolean | | `true` | Whether a request names a peer. |
| `min_tokens` | integer | 1 or above | `2048` | The fewest tokens a peer must hold past the worker's own share of the prompt. |
| `domain_label` | string | Not empty | Unset: `pairing_protocol` when stated | A worker label overriding `pairing_protocol`: a request names only a peer with its worker's own value. Workers of an `InferencePool` still read from each other alone. |

## `signals.<name>`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `unit` | string | 1 to 31 ASCII characters, no space | Required | The unit that a report must give for its value to be accepted. |
| `max_age_ms` | integer | 1 to 3599999 | Unset: no age limit | The age past which a value reads as no value. |
| `across_ranks` | string | `sum`, `max`, `min` or `mean` | `sum` | How one value is made for a worker whose report has several ranks. |

## `plugins.<name>`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `failure` | string | `open` or `closed`; `closed` is refused for a scorer | `open` | What the plugin's stage does when the plugin cannot answer. |

## `profiles.<name>`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `filter` | list | Each a name, `has-room` with its rule, or `has-capacity` with its setting | `[]` | The filters, in order. |
| `score` | list | Each a name, or a name with its weight and settings | `[]` | The scorers. |
| `pick` | string or map | One picker | Required | The picker: a name, or `best` or `best-with-temperature` with settings. |
| `sent_ttl_ms` | integer | 1 or above | Unset: sends do not expire by age | How long a send counts, in milliseconds. |
| `sent_report_delay_ms` | integer | 1 or above | Unset | How long after a send a report must be sampled to end it, in milliseconds. |

### `has-capacity` with a setting

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `limits` | list of limits | At most 6 limits; each has `limit`, `metrics`, optional `headroom_percent` (0 to 99); no `reopen_at_percent` or `sent.*` | `[]` | Stateless per-worker limits for this filter alone. Empty falls back to admission limits or built-in defaults. |
| `refuse_when_all_overloaded` | boolean | Explicit values must agree within each [live or compare profile decision](stages.md#when-every-worker-is-overloaded) and with a block that sheds | unset | Answer 503 (or `refusal.status`) when load limits close every worker. Unset inherits the binding's rule. With `false` the profile picks among them. |
| `refusal` | map | See [below](#refusal); multiple explicit blocks in one profile must agree | Status 503 and no header | How a request refused on overload is answered. |

### `has-room` with a rule

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `used` | map of value name to coefficient | At least one; no coefficient of 0; each from -1e15 to 1e15 | Required | The worker's used amount: each named value times its coefficient, added up. |
| `capacity_per_worker` | number, or `signal.<name>` | A number above 0 | Required | What a worker can hold, in the units of `used`. |
| `headroom` | number | 0 to under 1 | `0` | The share of the capacity kept free. |

A rule that writes the old word `capacity` is refused at that word, and the refusal names `capacity_per_worker`.
The old word stays known for one release, as [an admission's old words](#the-six-words-of-the-old-layout) do.

The value names of `used` are these, or `signal.<name>`:

| Value name |
|---|
| `candidate.in_flight` |
| `load.active_kv_permille` |
| `load.kv_usage_permille` |
| `load.queued` |
| `load.resident_tokens` |
| `load.running` |
| `load.waiting_uncached_tokens` |
| `request.max_output_tokens` |
| `request.prompt_tokens` |
| `sent.requests` |
| `sent.tokens` |

## Scorer settings

Every scorer has a `weight` setting: a number above 0, `1` by default.
`least-requests`, `fewest-sessions` and `session-affinity` have no other setting.

| Scorer | Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|---|
| `least-load` | `kv_pressure_weight` | number | 0 or above | `0.15` | The weight of the penalty that grows as active KV usage nears full. |
| `least-load` | `mean_prefill_tokens` | integer | 1 or above | `1024` | The token work assumed for a request of unknown size; `single` workers charge a quarter per reported running or unreported in-flight request when a peer reports. |
| `least-load` | `default_throughput` | number | Above 0 | `2000` | The drain rate assumed where no worker reports one, in tokens a second. |
| `prefix-affinity` | `threshold` | number | 0 to 1 | `0.3` | A match from the record of sent prefixes must cover more than this share of the request. |
| `prefix-affinity` | `decay` | number | 0 or above | `0`: off | How much a holder's waiting backlog lowers its match. |
| `prefix-affinity` | `temperature` | number | 0 or above | `0`: off | The temperature of the random pick among the workers that hold part of the prefix. |
| `prefix-affinity` | `source` | string | `index`, `predictor` or `merged` | `merged` | Which record the stage reads: cache events (`index`), sent prefixes (`predictor`), or both (`merged`). [Route by cache](route-by-cache.md#where-prefix-affinity-learns-what-a-worker-has-cached) says what each request reads. |
| `prefix-affinity` | `accounting_ttl_ms` | integer | 0 or above | `0`: off | A sent prefix counts for its worker for this many milliseconds, before the worker reports it. |
| `prefix-affinity` | `spill.abs` | integer | 0 or above | `64` | The cap of the second spill bound's margin, in requests. |
| `prefix-affinity` | `spill.rel` | number | 1 or above | `1.5` | The first spill bound: this multiple of the workers' mean of requests in flight. |
| `prefix-affinity` | `spill.prefix_margin_tokens` | integer | 0 or above | `0` | Raises a holder's margin to one request for every N tokens of its match, N being this setting; 0 does not count the match. |
| `prefix-affinity` | `spill.uncached_credit` | boolean | | `false` | Whether a request sent to a holder adds only the part of its prompt outside the match to the sent tokens. |
| `prefix-affinity` | `proportional` | boolean | | `false` | Scores non-leading holders by `0.5 + 0.5 * matched / best`, or `0.5 + 0.5 * stands / lead` under `decay`. Refused when `temperature > 0`. |
| `kv-pressure` | `spread` | number | Above 0; 1 or above is off | `1` | A worker's KV use above the coldest worker's. Load decides a request whose preferred holder is past it. |
| `kv-pressure` | `ceiling` | number | Above 0; 1 or above is off | `1` | A worker's KV use. Load decides a request whose preferred holder is past it. |
| `warmup-slice` | `secs` | integer | 0 or above; 0 is off | `60` | How long after it joins a worker counts as young, in seconds, unless its index grows by `blocks` blocks first. |
| `warmup-slice` | `share` | number | 0 to 1 | `0.25` | The share of misses offered to young or thin workers. |
| `warmup-slice` | `blocks` | integer | 0 or above | `1024` | The index growth that ends a worker's youth, and the median index size from which the thin-cache rule applies, in blocks. |
| `warmup-slice` | `thin_ratio` | number | 0 to 1; 0 leaves only the age rule | `0.5` | The share of the median index under which a worker is thin. |
| `warmup-slice` | `divert_every` | integer | 0 or above; 0 is off | `8` | At most one hit in this many goes to a thin worker. |
| `warmup-slice` | `miss_share` | number | 0 to 1 | `0.3` | The overlap share at or under which a hit counts as a miss. |
| `bucket` | `abs_threshold` | integer | 0 or above | `64` | The first spread threshold, in booked tokens; the scorer moves to the least booked worker when both are crossed. |
| `bucket` | `rel_threshold` | number | 1 or above | `1.5` | The second spread threshold, as a ratio. |
| `bucket` | `adjust_interval_s` | integer | 1 or above | `5` | The time window in which bookings count, and how often the size ranges are adjusted, in seconds. |
| `consistent-hash` | `prefix_tokens` | integer | 1 or above | Unset | The depth at which a request with no routing key is keyed by its prefix, in tokens. |
| `consistent-hash` | `bounded_load.factor` | number | 1 or above | `1.25` | The relative part of the bounded-load rule. |
| `consistent-hash` | `bounded_load.abs_margin` | integer | 0 or above | `10` | The absolute part of the bounded-load rule, in requests. |
| `consistent-hash` | `session_key_keeps_overloaded_owner` | boolean | `true` requires a lone ring without `prefix_tokens` or `bounded_load` and a bare `best` | `true` where allowed, otherwise `false` | While the binding steers, a session key can [keep its overloaded owner](policy-spec.md#a-ring-that-holds-a-key-across-the-overload-veto). |
| `resident-work` | `request_tokens` | integer | 0 or above | Required | What one request adds to a worker's resident tokens. |
| `least-cost` | `terms` | map of value name to coefficient | At least one; no coefficient of 0; each from -1e15 to 1e15 | Required | The fields whose weighted sum is a worker's cost. |
| `least-cost` | `margin` | number, or a map of `absolute` and `relative` | `absolute` 0 to 1e15; `relative` 0 to 1e6 | `0` | How far above the least cost a worker still ties for the top score. |
| `least-cost` | `unreported` | `missing-as-zero`, or `over-least` with `request_cost` | `request_cost` 0 to 1e15 | Unset | What a worker costs when a value is missing; required for terms that read a report or a signal. |

The `terms` of `least-cost` take the value names of `has-room` except the two `request.` names, or `signal.<name>`.
The `least-cost` weight is at most 1e15.

## Picker settings

| Picker | Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|---|
| `best` | `sample` | integer | 1 to 64 | Required when the map is written | How many workers the picker scores as a random sample, once the pool has more than twice this many worker rows, and at least 16. |
| `best-with-temperature` | `temperature` | number | 0 or above | Required | The temperature of the random pick by score; 0 picks as `best` does. |

## `sessions.<name>`

A sessions rule reads its key from `view.routing_key`.
A binding that names a sessions rule while the spec omits `view.routing_key` is refused.

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `ttl_s` | integer | 1 or above; `4294967295` for ever | `14400` | How long an idle key stays pinned, in seconds. |
| `sweep_s` | integer | 1 or above | `120` | The seconds between sweeps of idle keys. |
| `assignment` | string | `delegate`, `random`, `min_load` or `min_group` | `delegate` | How a key seen for the first time finds its worker. |
| `inflight_cap` | integer | 1 to 65535; `65535` is no cap | `2` | How many requests of one key a worker has in flight before the next one is placed again. |
| `issue_session_id` | boolean | | `false` | Whether a request that carries no key is given one. |
| `recovery` | string | `original` or `latest` | `original` | Which of a key's two pins wins once both can be used again. |
| `rule_placed` | string | `told` or `untold` | `told` | Whether a request that the rule placed by itself is reported to the profile's stages. |
| `sides` | list of strings | `prefill`, `decode` or both, each once | Unset: both sides | The sides of a pair the rule covers. |

## `admissions.<name>`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `load_limits` | map from role to list of load limits | At least one per listed role, at most six in all | Unset | Each role (`single`, `prefill`, `decode` or `encode`) must belong to every plan that uses the admission. |
| `scheduler` | map | Optional; when written, each non-`encode` role under `load_limits` needs a `sent.` metric, or `candidate.in_flight` on `single` or `prefill` | Unset | Queues for limits that count sends or requests in flight. |
| `share` | number or `auto` | Above 0, at most 1; `auto` is one part of as many as the host counts, and the whole in a host that states no count | `auto` | The part of each worker's ceiling and a rate limit's budget one host may use. |
| `rate_limits` | list of rate limits | At most 4 | `[]` | The rate limits, each a budget for a minute. |

An admission that a binding names is on.
One that no binding names is checked for its shape and does nothing.
Limits that read only reports or signals steer placement without holding requests.

### `admissions.<name>.load_limits.<role>[]`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `limit` | number, `signal.<name>` or `load.max_running` | A number from 1e-12 to 1e12 | Required | The most for one worker, in the units of `metrics`. A signal's value above 0 reads from 1e-12 to 1e12. `load.max_running` reads each worker's own running window. |
| `metrics` | list of metrics | At least one | Required | A worker's load, measured against the limit. A `sent.` metric leaves out each send whose request ended, where its host tells that end and no `sent_ttl_ms` is set. |
| `metrics[].name` | string | A `load.` or `sent.` name, `candidate.in_flight` (`single` or `prefill`), `signal.<name>`, `request.prompt_tokens` or `request.max_output_tokens`. No other `request.` or `candidate.` name. No name twice in one load limit | Required | The worker or request value this metric reads. |
| `metrics[].multiplier` | number | Above 0, at most 1e15 | `1` | What one unit of the value counts. |
| `headroom_percent` | number | A whole number, 0 to 99 | `0` | The percent of the limit kept free: what is left is the worker's ceiling. |
| `reopen_at_percent` | number | A whole number, 1 to 100 | `90` | The percent of its ceiling at which an overloaded worker has capacity again. |

`load.max_running` counts requests, so its metrics should count requests too: `load.running`, `load.queued` or `sent.requests`, or `candidate.in_flight` on its own.
Summing `candidate.in_flight` with `load.running` or `load.queued` counts a running or queued request twice.
A worker that states no running window always has capacity under such a limit.
One worker's metrics sum to at most 1e27: more is over every ceiling a role can state, so no judgment changes.
The reader knows no unit of a metric, and takes a token metric under it unchecked.

Two names in `metrics` have role or host limits of their own.
`sent.uncached_tokens` works for the `single` role in a host's own process and in the standalone service.
It also works for `prefill` and `decode` in both modes when `pd-pair` and `epd` bindings alone name the admission.
Every other load limit refuses it.

`candidate.in_flight` works for the `single` and `prefill` roles under a host that says `counting_worker_load`.
Every other load limit refuses it.
On `prefill`, `candidate.in_flight` is refused beside `order: first-fit` or `order: best-fit`.
It counts every load guard this host holds on the worker, across routes, models, bindings and classic placements, rather than only this admission's requests.

A request counts from its pick until its load guard drops: for a pair, the guard of its prefill.
No load report clears it, and the guard's drop frees its place at once.
A batch of N sub-requests is admitted as one request and can push the count up to N-1 past the limit.
Requests that arrive at the same instant are each checked before any of them is placed, so together they can pass the limit.

### `admissions.<name>.scheduler`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `retry_after_s` | map of `min` and `max` | Each 1 to 65535, `min` at or under `max` | Required | The range a refusal's retry hint is drawn from, in seconds. |
| `size` | integer | 1 to 65535 | The sum of the queues' sizes, 65535 at the most | The most requests held at one time over all the queues: in one gateway, or at a controller for all its gateways. |
| `queues` | list of queues | 1 to 8 | Required | A request's priority picks its queue. A request above the highest queue priority never waits, unless the top queue leaves `priority` out. |
| `refusal` | map | See [below](#refusal) | Status 429 and no header | How a request is answered that a full queue refuses, or that waited its queue's `timeout_ms`. |

### `admissions.<name>.scheduler.queues[]`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `priority` | integer | A signed 32-bit integer that no other queue of the scheduler states | Unset: the top queue, holding every priority above the others (one queue at most) | The queue holds its priority and every lower number above the next queue's priority. The lowest queue holds every number below its own. |
| `size` | integer | 1 to 65535; at most the scheduler's `size` where one is written | Required | The most tickets of the queue's bands at one time, beside the scheduler's cap over every queue. |
| `timeout_ms` | integer | 1 to 3599999 | Required | The longest that a request of the queue's bands waits. |
| `limit_percent` | integer | 1 to 100; at most the `limit_percent` of the queue above | `100` | The percent of each worker's ceiling under which a request of the queue's bands passes, but for a starved ticket. |
| `starvation_threshold_ms` | integer | 1 to under the queue's `timeout_ms` | Unset: no ageing | The age and minimum interval at which one waiting request of the queue is tried ahead of higher bands, by each worker's whole ceiling. |
| `order` | string | `fifo`, `first-fit`, `best-fit`, `smallest-first` or `tenant-fair` | `fifo` | Selects the first request, the earliest fit on one worker, the tightest fit on one worker, the smallest request, or the next tenant's earliest request. |
| `can_preempt` | boolean | `true` only where a queue under the queue writes `preemptible: before_first_byte` or `always` | `false` | Whether a request of the queue's bands that would wait evicts one placed request of a lower queue, as far as that queue's `preemptible` reaches. |
| `preemptible` | string | `never`, `before_first_byte` or `always`; without effect where no queue over the queue writes `can_preempt: true` | `never` | How far an eviction reaches into the queue's requests. One whose client received nothing waits again, first among those of its queue. Under `always` any other ends with an error. |

A request whose band no queue takes is never held.

Under a controller a queue's `never` holds, and its other two values act alike: a request is evicted before its first byte alone, and ends.
On a `single` binding, over gRPC, a standalone gateway re-queues before first byte unless the request names its own `rid`; other paths answer 503.
The gateway reads `always` as `before_first_byte`.

A queue that states no `priority` is the top queue: it takes every band above the other queues.
One queue at most leaves it out.
A queue that states its `size` and `timeout_ms` alone reads every load limit whole, does not age, and its order is `fifo`.

### `admissions.<name>.rate_limits[]`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `shared` | boolean | `false` or `true` | `false` | Each tenant has its own budget. Set `true` for one budget across the admission. |
| `by` | string | `tenant` or `admission` | Unset | Deprecated for one release. Use `shared: false` for `tenant` and `shared: true` for `admission`. A limit cannot set both keys. |
| `requests_per_minute` | integer | 1 to 4294967295 | Unset: no budget | The budget in requests a minute. |
| `tokens_per_minute` | integer | 1 to 4294967295 | Unset: no budget | The budget in tokens of every kind together a minute. |
| `uncached_tokens_per_minute` | integer | 1 to 4294967295 | Unset: no budget of its own | The budget in uncached input tokens a minute: the part of a prompt that the worker computes. |
| `cached_tokens_per_minute` | integer | 1 to 4294967295 | Unset: no budget of its own | The budget in cached input tokens a minute: the part of a prompt that the worker takes from its cache. |
| `output_tokens_per_minute` | integer | 1 to 4294967295 | Unset: no budget of its own | The budget in output tokens a minute: the tokens of the answer. |
| `input_tokens_per_minute` | integer | 1 to 4294967295 | Unset: no budget of its own | The budget in input tokens a minute: the whole prompt, cached or not. |
| `burst_s` | integer | 1 to 60 | `60` | The seconds of each amount that a limit's counter holds: what bounds a burst. |
| `mode` | string | `count-only` or `enforce` | `count-only` | Whether the limit refuses, or only judges and counts. |
| `tenants` | map of tenant ids to amounts | At most 65536 ids, each listed under the spec's `tenants`; no `"*"`; none under `shared: true` | `{}` | Amounts of their own for named tenants: see [below](#admissionsnamerate_limitstenantsid). |
| `refusal` | map | See [below](#refusal); the limits in `enforce` of one admission that state one amount answer alike | Status 429 and no header | How a request over the limit's budget is answered. |

### `admissions.<name>.rate_limits[].tenants.<id>`

An entry gives one tenant amounts of its own under the limit.
It states one amount at least, and only amounts that the limit itself states.

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `requests_per_minute` | integer | 1 to 4294967295 | The limit's own | The tenant's budget in requests a minute. |
| `tokens_per_minute` | integer | 1 to 4294967295 | The limit's own | The tenant's budget in tokens of every kind together a minute. |
| `uncached_tokens_per_minute` | integer | 1 to 4294967295 | The limit's own | The tenant's budget in uncached input tokens a minute. |
| `cached_tokens_per_minute` | integer | 1 to 4294967295 | The limit's own | The tenant's budget in cached input tokens a minute. |
| `output_tokens_per_minute` | integer | 1 to 4294967295 | The limit's own | The tenant's budget in output tokens a minute. |
| `input_tokens_per_minute` | integer | 1 to 4294967295 | The limit's own | The tenant's budget in input tokens a minute. |

The tenant's bucket holds the limit's `burst_s` seconds of each of its amounts.

### `refusal`

A rate limit, a scheduler and the filter `has-capacity` each take the block, with the same two keys.

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `status` | integer | 400 to 599 | 429 in a rate limit and in a scheduler; 503 in `has-capacity` | The status of the answer to a request that the place refuses. |
| `headers` | map of names to texts | At most 64, and 8192 bytes of names and texts; a lowercase header name, written once, outside those below; a text of printable ASCII with no space at either end | `{}` | The headers added to that answer, as written: none is computed from a budget. |

No block names a header that the answer's host writes itself:

- the retry hint, `retry-after`;
- the headers of the answer's body: `content-length`, `content-type`, `content-encoding` and `transfer-encoding`;
- those of its connection: `connection`, `keep-alive`, `proxy-connection`, `te`, `trailer` and `upgrade`.

The retry hint of a refusal stays computed, and the code in the answer's body stays as it is.
A limit in `count-only` refuses nobody, so its block answers nothing and no other limit's block is held to it.

A host says on its stage registry that it answers by the block: `StageRegistry::answering_refusal_blocks`.
Under any other host a block in an admission or profile that a binding reaches is refused.
The refusal names the block's path: `admissions.<name>.rate_limits[N].refusal`, `admissions.<name>.scheduler.refusal`, or `profiles.<name>.filter[N].has-capacity.refusal`.
The engine hands such a host the block of the place that refused, beside the refusal: [Admissions](policy-spec.md#admissions) has the rules.

### The six words of the old layout

A spec that writes one of these words is refused at the word's path, and the refusal names its new place.
The words stay known for one release, as do [a load limit's old words](#a-load-limit-of-the-list-form).
A seventh old word stands outside an admission: the `capacity` of a `has-room` rule, refused the same way and written `capacity_per_worker`.

An admission of the old layout that wrote no `priority` held the bands under 0: its queue writes `priority: -1`.
The refusal of `queue_size` says so, and `queue_timeout_ms` moves into that same queue.

A queue's `reserved_share` is refused at its path like the six words above, and is listed beside them in the table below.
Its refusal names `limit_percent`: 100 less the percent that the queues above it reserved.

The reader refuses `enabled` on an admission as an unknown field.

| Old word | Type | Bounds | Written now |
|---|---|---|---|
| `admissions.<name>.mode` | null | A value is refused | Removed: a written `scheduler` always enforces. |
| `admissions.<name>.priority` | null | A value is refused | Each queue's own `priority`: a queue that states none takes every band alone, and beside `priority: 100` holds 101 and up. |
| `admissions.<name>.queue_size` | null | A value is refused | A queue's `size`, and that queue's `priority: -1` where the admission wrote no `priority`; the cap over all queues is `scheduler.size`. |
| `admissions.<name>.queue_timeout_ms` | null | A value is refused | A queue's `timeout_ms`, in the queue that takes the `size`. |
| `admissions.<name>.retry_after_s` | null | A value is refused | `scheduler.retry_after_s` |
| `admissions.<name>.bands` | null | A value is refused | `scheduler.queues`: an entry's `queue_size`, `queue_timeout_ms` and `queue_order` are a queue's `size`, `timeout_ms` and `order`. |
| `admissions.<name>.scheduler.queues[].reserved_share` | null | A value is refused | A queue's own `limit_percent`: 100 less the percent that the queues above it reserved. |

### A load limit of the list form

A list under `load_limits` is refused with words that name the map by role.
Each old word of a load limit is refused at its path, and the refusal names the word written now.

| Old form | Written now |
|---|---|
| `load_limits: [ ... ]` | A map by role: each load limit under `single`, `prefill`, `decode` or `encode` |
| `pool: decode` | The role's key, `load_limits.decode` |
| `used: { load.queued: 1 }` | `metrics: [{ name: load.queued, multiplier: 1 }]` |
| `capacity_per_worker: C`, or `capacity: C` | `limit: C` |
| `headroom: h` | `headroom_percent: 100h` |
| `reopen: r` | `reopen_at_percent: 100r` |

The new form cannot say two things that the list form took.
A multiplier at or under 0 is refused.
A headroom or a reopen mark that is not a whole percent is refused: write the nearest whole one in its field's bounds.
So `headroom: 0.999` is written `headroom_percent: 99`, and `reopen: 0.001` is written `reopen_at_percent: 1`.

## `tenants.<id>`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `max_priority` | integer | A signed 32-bit integer | Unset: that of the `"*"` entry, else no cap | The tenant's cap: the engine cuts a request's priority to it. A request may state less. |
| `priority` | integer | At most the tenant's cap, where one applies | The `priority` of `"*"`, else `view.priority.default` | The priority a request asks for when its header and host supply none. |

The key `"*"` is every request that no id names, and a request of no tenant too.
A binding's `match.tenant`, each of its `canary.tenants` and each id of a rate limit's `tenants` must be listed by their own ids.
An entry that writes neither field only lists its tenant.

A tenant's cap is its own `max_priority`, or the `"*"` entry's `max_priority` where absent.
With neither written, there is no cap.
A request may always ask for less.

## `plans.pd-pair`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `pairing` | string | `off`, `lenient` or `strict` | `lenient` | How strictly a prefill pairs with a decode. |
| `decode` | string | `with-prefill` or `after-prefill` | `with-prefill` | When a pair's decode side is picked. |
| `overflow` | map | See below | Unset: off | Optional bidirectional single-worker overflow when one pool is saturated and the peer pool has KV headroom. |

### `plans.pd-pair.overflow`

When set, a saturated prefill or decode pool can dispatch a request locally to one capable worker in the opposite pool without KV transfer.
Only workers labelled `supports_local_overflow=true` take local picks, and only the gRPC PD router opts in (HTTP PD stays paired).
Controller-backed policies reject this block at validation, and the validator requires `decode_kv_ceiling_permille < decode_surge_kv_threshold_permille`.

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `prefill_load_threshold` | integer | 1 or above | `4` | Per-worker prefill load (`max(in_flight, running) + queued`) at which every prefill counts as saturated for prefill-to-decode overflow. |
| `max_overflow_prompt_tokens` | integer | 1 or above | `12288` | Longest prompt in tokens eligible for prefill-to-decode local overflow. |
| `decode_kv_ceiling_permille` | integer | 0 to 1000, strictly below `decode_surge_kv_threshold_permille` | `450` | Maximum KV cache usage in permille on a decode worker receiving prefill-to-decode overflow. |
| `decode_surge_kv_threshold_permille` | integer | 1 to 1000 | `680` | KV cache usage in permille at which every decode worker counts as surging for decode-to-prefill overflow. |
| `prefill_kv_ceiling_permille` | integer | 0 to 1000 | `650` | Maximum KV cache usage in permille on a prefill worker receiving decode-to-prefill overflow. |

## `bindings[]`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `match` | map | See below | `{ model: "*" }` | Which requests the binding applies to. |
| `profile` | string or map of side to profile name | One name under `single`, every side under `pd-pair` or `epd` | Required | The profile that decides each side. |
| `plan` | string | `single`, `pd-pair` or `epd` | `single` | Which roles one decision fills. A single request passes over a binding of `pd-pair` or `epd`. |
| `labels` | list of strings | Unique, listed in `view.labels` | `[]`: no restriction | The binding's workers must carry every label. |
| `overload` | map | See below | Unset | The binding's settings for the overload check. |
| `sessions` | string | The name of a rule under `sessions` | Unset | The sticky rule the binding follows. |
| `compare` | string, or a map of side to profile name | | Unset | A second profile that decides next to the live one, and is only counted. |
| `shadow` | map | See below | Unset | The workers that get a copy of the binding's requests, on a host that sends copies. |
| `canary` | map | See below | Unset | A second profile that decides a share of the requests. |
| `override` | string | `allowed` or `locked` | `locked` | Whether a request may name the profile that decides it. |
| `admission` | string | A name in `admissions` | Unset | The admission the binding's requests are under. |

### `bindings[].match`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `model` | string | An exact id, `prefix*`, `*suffix` or `*` | `*` | The request's model id, after any model alias is applied. |
| `tenant` | string | An id listed in `tenants` | Unset | The tenant the request resolved to. |
| `priority` | map of `min` and `max` | Signed 32-bit integers | Unset | The request's priority band, as a closed range. |
| `header.name` | string | Lower case; listed in `view.headers` | Required in `header` | A request header. |
| `header.values` | list of strings | Unique | `[]`: the header being present is enough | The values that match. |
| `prompt_tokens` | map of `min` and `max` | 0 to 4294967295 | Unset | The request's prompt size, as a closed range. |
| `uncached_tokens` | map of `min` and `max` | 0 to 4294967295; where the engine estimates it: an SMG gateway, and the standalone controller on `single`, `pd-pair` and `epd` bindings | Unset | The request's estimated uncached tokens, as a closed range: its prompt size less the deepest prefix the index of cache events holds for a worker, or for a prefill. |

### `bindings[].overload`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `enabled` | boolean | | `true` | Whether the host's overload thresholds keep a worker out at all. |
| `waiting_requests` | null | A number is refused | Unset | Kept only so that a number written here is refused, with the field's path. |
| `token_usage` | null | A number is refused | Unset | Kept only so that a number written here is refused, with the field's path. |
| `shed_when_all_vetoed` | boolean | | `false` | Whether to refuse with 503 when every usable worker is over its thresholds, instead of falling back. |

A block with `enabled` or `shed_when_all_vetoed` true is refused where a profile that can decide the binding's requests does not list `not-overloaded`.

### `bindings[].shadow`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `labels` | list of strings | Unique, listed in `view.labels`, one value of a key | Each set of workers with the label `smg.ai/shadow` | The workers that get the copies carry every label. |
| `percent` | integer | 1 to 100 | `100` with `labels`, else unset | The percent of routing keys, and of requests with no key, that are copied. |
| `live_workers` | integer | 1 or more | Unset | Every request of this many live workers of the model is copied. |

A `shadow` with no `labels` sets exactly one of `percent` and `live_workers`.

[A shadow](policy-spec.md#a-shadow) says what it is refused beside.

### `bindings[].canary`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `profile` | string or map of side to profile name | One name under `single`, one or more sides under `pd-pair` or `epd` | Required | Each side left out uses the binding's profile for that side. |
| `percent` | integer | 1 to 100 | Unset | The percent of routing keys, and of requests with no key, that the canary decides. |
| `tenants` | list of strings | Unique ids listed in the spec's `tenants` | `[]` | The tenants whose requests the canary decides. |
| `header.name`, `header.values` | as in `match.header` | | Unset | A request header that selects the canary. |

A canary sets exactly one of `percent`, `tenants` and `header`.

A canary whose profile alone scores by `consistent-hash` with no `prefix_tokens` has a limit beside a target entry.
By `percent` it holds every single request of its binding to the number, also those the binding's own profile decides.
By `tenants` or `header` the number holds the canary's requests alone.

## `explain`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `sample` | integer | 0 or above | `0`: none | Keep every Nth pick or refusal for explain. |
