# Spec field reference

This page lists every field of a policy spec, in the order of the file.
Each row gives a field's type, its bounds and its default, as the crate's [JSON schema](../policyspec.schema.json) states them.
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
| `admissions` | map of name to admission | At most 16; a name is written as a signal's | Empty | The holds and rate limits that bindings refer to. |
| `overload_limits` | map of role to limits | See below; only under a host that builds its workers from the spec it runs in its own process | Empty | Each role's limits on what a worker's load report states, which keep a worker out of selection. |
| `tenants` | map of tenant id to tenant | At most 1,024 ids, each of one character or more; the key `"*"` stands beside them | Empty | What the spec states of each tenant. |
| `plans` | map | See below | See below | The plans' rules. |
| `bindings` | list of bindings | Not empty where the spec has several profiles | `[]` | The bindings in order; the first match wins. With none, the spec's one profile serves every request that takes one worker. |
| `explain` | map | See below | See below | Which decisions are kept for explain. |

## `view`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `headers` | list of strings | At most 256, unique, lower case; credential headers refused | `[]` | The request headers that a stage may read. |
| `block_size` | integer | 1 or above | Unset: the host's own | The token block size used to hash prefixes until a worker publishes its own. |
| `boundaries` | list of integers | Each 1 or above, ascending | `[]` | The token positions the hash index and the prefix-hash ring key on. |
| `max_block_hashes` | integer | 1 to 8190 | `256` | How many prefix block hashes a request carries into the view. |
| `max_report_age_ms` | integer | 1 to 3599999 | Unset: no limit | The age past which a load report counts as missing for the stages that read it. |
| `labels` | list of strings | At most 64, unique; each `key` or `key=value` | `[]` | The worker labels a stage may read. |
| `zones` | list of strings | At most 256, unique; each not empty | `[]` | The zones a stage may tell apart. |
| `runtimes` | list of strings | At most 64, unique; each not empty | `[]` | The runtime families a stage may tell apart. The key's first name, `engines`, is still read for one release. |

## `index.<pattern>`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `kind` | string | `tree` or `hash` | `tree` | Radix trees over the prefixes seen, or the record of sent prefixes keyed at `view.boundaries`. |
| `ttl_s` | integer | 1 or above | `180` | Under `hash`, how many seconds a placement lives in a map that a host lends; the crate's own record never expires one. |
| `max_size` | integer | 1 or above | `67108864` | A tree's size bound, summed over its workers: tokens, or for text the characters plus 1024 a node. For the record of sent prefixes, divide it by the block size. |
| `sweep_s` | integer | 1 or above | `120` | The seconds between sweeps; `4294967295` starts no sweep. |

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
| `filter` | list | Each a name, or `has-room` with its rule | `[]` | The filters, in order. |
| `score` | list | Each a name, or a name with its weight and settings | `[]` | The scorers. |
| `pick` | string or map | One picker | Required | The picker: a name, or `best` or `best-with-temperature` with settings. |
| `sent_ttl_ms` | integer | 1 or above | Unset: sends do not expire by age | How long a send counts, in milliseconds. |
| `sent_report_delay_ms` | integer | 1 or above | Unset | How long after a send a report must be sampled to end it, in milliseconds. |

### `has-room` with a rule

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `used` | map of value name to coefficient | At least one; no coefficient of 0; each from -1e15 to 1e15 | Required | The worker's used amount: each named value times its coefficient, added up. |
| `capacity` | number, or `signal.<name>` | A number above 0 | Required | What a worker can hold, in the units of `used`. |
| `headroom` | number | 0 to under 1 | `0` | The share of the capacity kept free. |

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
| `least-load` | `mean_prefill_tokens` | integer | 1 or above | `1024` | The token work assumed for a request whose count is unknown. |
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
| `kv-pressure` | `spread` | number | Above 0; 1 or above is off | `1` | The KV-use spread above which load wins over affinity. |
| `kv-pressure` | `ceiling` | number | Above 0; 1 or above is off | `1` | The KV use of the hottest worker at which load wins over affinity. |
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

## `admissions.<name>`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `enabled` | boolean | | `false` | The switch. |
| `mode` | string | `count-only` or `enforce` | `count-only` | Whether the admission holds requests, or only judges and counts. |
| `priority` | map of `min` and `max` | Signed 32-bit integers, both inclusive | `{ max: -1 }` | The priority bands the admission may hold. |
| `load_limits` | list of load limits | At most 4 | `[]` | The load limits of the hold. |
| `queue_timeout_ms` | integer | 1 to 3599999 | Unset; required with a load limit | The longest a held request waits. |
| `queue_size` | integer | 1 to 65535 | Unset; required with a load limit | The most requests the admission holds at one time: in one gateway, or at a controller for all its gateways. |
| `retry_after_s` | map of `min` and `max` | Each 1 to 65535, `min` at or under `max` | Unset; required with a load limit | The range a refusal's retry hint is drawn from, in seconds. |
| `bands` | list of entries | At most 4; only with a load limit | `[]` | What a range of the held bands states of its own tickets, and the room it reserves. |
| `share` | number | Above 0, at most 1 | `1` | The part of a load limit's room and a rate limit's budget one host may use. |
| `rate_limits` | list of rate limits | At most 4 | `[]` | The rate limits, each a budget for a minute. |

### `admissions.<name>.load_limits[]`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `pool` | string | A side of the plan of each binding that names the admission | The one side of `single` | The side whose pool the load limit reads. |
| `used` | map of value name to coefficient | At least one; no coefficient of 0 | Required | The pool's used amount, summed as `has-room` sums it. A `sent.` term leaves out each send whose request ended, where its host tells that end and no `sent_ttl_ms` is set. |
| `capacity` | number, or `signal.<name>` | A number above 0 | Required | One worker's capacity, in the units of `used`. |
| `headroom` | number | 0 to under 1 | `0` | The share of the capacity kept free. |
| `reopen` | number | Above 0, at most 1 | `0.9` | The share of the ceiling at which a crossed load limit clears. |

One value name of `used` is a load limit's own: `sent.uncached_tokens`, on the `single` side, in a host's own process and in the standalone service.
A load limit of the `prefill` or `decode` side takes it too in a host's own process, where `pd-pair` bindings alone name its admission.
Every other load limit refuses it.

### `admissions.<name>.bands[]`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `priority` | map of `min` and `max` | Inside the admission's `priority`; no band in two entries | Required | The entry's bands. |
| `queue_size` | integer | 1 to the admission's `queue_size` | The admission's | The most tickets of the entry's bands at one time, beside the admission's own cap over every band. |
| `queue_timeout_ms` | integer | 1 to 3599999 | The admission's | The longest a held request of the entry's bands waits. |
| `reserved_share` | number | 0 to under 1; an admission's shares sum under 1; above 0 only where a held band lies under the entry | `0` | The share of every load limit's ceiling that the bands under the entry leave free, but for a starved ticket. |
| `starvation_threshold_ms` | integer | 1 to under the longest wait of the entry's bands | Unset: no ageing | The age at which the first waiting request of the entry's bands is tried ahead of every higher band, against each load limit's whole ceiling. |
| `queue_order` | string | `fifo` or `first-fit`; `first-fit` needs `starvation_threshold_ms` | `fifo` | Which waiting request of a band goes next: the first one, or the earliest that fits where the first one does not. |

A band that no entry names reads the admission's own `queue_size` and `queue_timeout_ms`, and reserves nothing.
It does not age, and its order is `fifo`.

### `admissions.<name>.rate_limits[]`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `by` | string | `tenant` or `admission` | `tenant` | Whose budget the limit is. |
| `requests_per_minute` | integer | 1 to 4294967295 | Unset: no budget | The budget in requests a minute. |
| `tokens_per_minute` | integer | 1 to 4294967295 | Unset: no budget | The budget in tokens of every kind together a minute. |
| `uncached_tokens_per_minute` | integer | 1 to 4294967295 | Unset: no budget of its own | The budget in uncached input tokens a minute: the part of a prompt that the worker computes. |
| `cached_tokens_per_minute` | integer | 1 to 4294967295 | Unset: no budget of its own | The budget in cached input tokens a minute: the part of a prompt that the worker takes from its cache. |
| `output_tokens_per_minute` | integer | 1 to 4294967295 | Unset: no budget of its own | The budget in output tokens a minute: the tokens of the answer. |
| `mode` | string | `count-only` or `enforce` | `count-only` | Whether the limit refuses, or only judges and counts. |

## `overload_limits`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `regular` | list of limits | At most 4 | `[]` | The limits of a worker of no pair. |
| `prefill` | list of limits | At most 4 | `[]` | The limits of a prefill worker. |
| `decode` | list of limits | At most 4 | `[]` | The limits of a decode worker. |
| `encode` | list of limits | At most 4 | `[]` | The limits of an encode worker. |

The host judges a worker's limits at each of its load reports, and keeps the verdict for `not-overloaded` to read: no request reads a limit.
A role that lists limits takes them in the place of the host's default thresholds (`--worker-overload-waiting-requests` and `--worker-overload-token-usage` on a gateway); a role that lists none keeps them.
A worker's own registered thresholds apply as well, and `bindings[].overload.enabled: false` switches the limits off with the defaults.
A gateway builds each worker's limits at its start: an edit of its watched spec file that changes them, or a signal they read, is refused until a restart.

The two flags read as `load.queued` and `load.active_kv_permille`: a queue of 48 is `{ used: { load.queued: 1 }, capacity: 48 }`, a KV usage of 0.95 `{ used: { load.active_kv_permille: 1 }, capacity: 950 }`.
A permille is rounded to a whole number and is at most 1000, so the second limit keeps a worker out from a usage of 0.9495.

### `overload_limits.<role>[]`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `used` | map of value name to coefficient | At least one; a `load.` field or `signal.<name>`; no coefficient of 0 | Required | What the worker holds, summed as `has-room` sums it. |
| `capacity` | number, or `signal.<name>` | A number above 0 | Required | What the worker can hold, in the units of `used`. |
| `headroom` | number | 0 to under 1 | `0` | The share of the capacity kept free: the line is the capacity less it. |
| `reopen` | number | Above 0, at most 1 | `1` | The share of the line a vetoed worker's sum must fall under before the worker is let back. |

A worker is kept out where some limit's sum is at or above its line, and let back where every limit's sum is under its reopen mark.
The mark holds a worker kept out for any cause, a registered threshold or another limit included: a worker is let back once, not limit by limit.
A limit whose values the report lacks, or whose capacity reads 0 or less, keeps no worker out.
A signal's value older than its `max_age_ms` is a value the report lacks.

## `tenants.<id>`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `max_priority` | integer | A signed 32-bit integer | Unset: no bound | The tenant's highest priority band: the engine cuts the band a request of the tenant states to it. |

The key `"*"` is every request that no id names, and a request of no tenant too.

## `plans.pd-pair`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `pairing` | string | `off`, `lenient` or `strict` | `lenient` | How strictly a prefill pairs with a decode. |
| `decode` | string | `with-prefill` or `after-prefill` | `with-prefill` | When a pair's decode side is picked. |

## `bindings[]`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `match` | map | See below | `{ model: "*" }` | Which requests the binding applies to. |
| `profile` | string | A profile's name | Unset | The profile of a `single` decision. |
| `plan` | string | `single`, `pd-pair` or `epd` | `single` | Which roles one decision fills. |
| `profiles` | map of side to profile name | `single`, or every side of the plan | Empty | The profile of each side. |
| `overload` | map | See below | Unset | The binding's settings for the overload check. |
| `routing_key` | map | See below | Unset | Where the binding's requests take their routing key from. |
| `sessions` | map | See below | Unset | The sessions rule. |
| `shadow` | string, or a map of side to profile name | | Unset | A second profile that decides next to the live one, and is only counted. |
| `canary` | map | See below | Unset | A second profile that decides a share of the requests. |
| `override` | string | `allowed` or `locked` | `locked` | Whether a request may name the profile that decides it. |
| `admission` | string, or `{ enabled: false }` | An admission's name | Unset | The admission the binding's requests are under. |

### `bindings[].match`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `model` | string | An exact id, `prefix*`, `*suffix` or `*` | `*` | The request's model id, after any model alias is applied. |
| `phase` | list of strings | `single`, `prefill`, `decode`, `encode` | `[]`: every phase | The phases the binding covers. |
| `tenant` | string | Not empty | Unset | The tenant the request resolved to. |
| `priority` | map of `min` and `max` | Signed 32-bit integers | Unset | The request's priority band, as a closed range. |
| `header.name` | string | Lower case; listed in `view.headers` | Required in `header` | A request header. |
| `header.values` | list of strings | Unique | `[]`: the header being present is enough | The values that match. |
| `prompt_tokens` | map of `min` and `max` | 0 to 4294967295 | Unset | The request's prompt size, as a closed range. |
| `uncached_tokens` | map of `min` and `max` | 0 to 4294967295; where the engine estimates it: an SMG gateway, and the standalone controller on a `single` binding | Unset | The request's estimated uncached tokens, as a closed range: its prompt size less the deepest prefix the index of cache events holds for a worker, or for a prefill. |
| `labels` | list of strings | Unique | `[]`: no restriction | Worker labels: the binding's requests go only to workers that carry them. |

### `bindings[].overload`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `enabled` | boolean | | `true` | Whether the host's overload thresholds and overload limits keep a worker out at all. |
| `waiting_requests` | null | A number is refused | Unset | Kept only so that a number written here is refused, with the field's path. |
| `token_usage` | null | A number is refused | Unset | Kept only so that a number written here is refused, with the field's path. |
| `shed_when_all_vetoed` | boolean | | `false` | Whether to refuse with 503 when every usable worker is over its thresholds, instead of falling back. |

### `bindings[].routing_key`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `sources` | list | 1 to 8 plain entries, plus up to 4 client and 1 target; 13 at most | Required | The sources, read in order; the first with a value is the key. |
| `sources[].header` | string | Lower case; credential headers refused | Unset | A request header to read. |
| `sources[].rid` | boolean | | `false` | `true` reads the request's own id. |
| `sources[].max_bytes` | integer | 1 to 8192 | `128` | The longest value the source accepts, in bytes. |
| `sources[].client` | boolean | | `false` | The header tells one client from another, not one session. |
| `sources[].target` | boolean | | `false` | The header picks one worker by its number among the workers that can serve the request, and gives no key. |
| `strip_lineage` | boolean | | `false` | Whether to cut the turn and retry suffixes off a key, so that `conv_t2_r1` is keyed as `conv`. |

### `bindings[].sessions`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `sticky_header` | string | Lower case; listed in `view.headers` | Required without `routing_key` | The header whose value is the session key. |
| `headers` | list of strings | Unique; each listed in `view.headers` | `[]`: only the sticky header | The headers looked up in order for the key. |
| `ttl_s` | integer | 1 or above; `4294967295` for ever | `14400` | How long an idle key stays pinned, in seconds. |
| `sweep_s` | integer | 1 or above | `120` | The seconds between sweeps of idle keys. |
| `assignment` | string | `delegate`, `random`, `min_load` or `min_group` | `delegate` | How a key seen for the first time finds its worker. |
| `inflight_cap` | integer | 1 to 65535; `65535` is no cap | `2` | How many requests of one key a worker has in flight before the next one is placed again. |
| `issue_session_id` | boolean | | `false` | Whether a request that carries no key is given one. |
| `recovery` | string | `original` or `latest` | `original` | Which of a key's two pins wins once both can be used again. |
| `rule_placed` | string | `told` or `untold` | `told` | Whether a request that the rule placed by itself is reported to the profile's stages. |
| `sides` | list of strings | `prefill`, `decode` or both, each once | Unset: both sides | The sides of a pair the rule covers. |

### `bindings[].canary`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `profile` | string | A profile's name | Empty | The canary's profile under the `single` plan. |
| `profiles` | map of side to profile name | | Empty | The canary's profiles, by side or by the key `single`. |
| `percent` | integer | 1 to 100 | Unset | The percent of routing keys, and of requests with no key, that the canary decides. |
| `tenants` | list of strings | Unique; each not empty | `[]` | The tenants whose requests the canary decides. |
| `header.name`, `header.values` | as in `match.header` | | Unset | A request header that selects the canary. |

A canary sets exactly one of `percent`, `tenants` and `header`.

## `explain`

| Field | Type | Bounds | Default | Meaning |
|---|---|---|---|---|
| `sample` | integer | 0 or above | `0`: none | Keep every Nth pick or refusal for explain. |
