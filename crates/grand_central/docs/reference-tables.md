# Reference tables

This page lists names and numbers to look up; the other pages explain them.
For a term's meaning, see [the glossary](glossary.md).

## Filters

A *hard* filter may remove every worker.
A *soft* filter is skipped when it would remove the last workers.

<!-- filters: begin -->
| Name | Kind | What it keeps |
|---|---|---|
| `healthy` | Hard | Ready workers that are not draining, with no open circuit breaker, no liveness veto and no veto from the gateway that asks. |
| `not-overloaded` | Hard | Workers that are not overloaded, and every worker while the overload veto is lifted. |
| `has-capacity` | Hard | Prefill workers under the gateway's limit of prefill requests in flight, with no older request queued; with no limit set, every worker. |
| `has-room` | Soft | Decode workers that can run one more request now or have a place reserved for it; with a rule from the spec, workers whose load fits the rule's capacity. |
| `not-tried` | Soft | Workers that no earlier attempt of the request tried, and that the [host](glossary.md#first-words) did not just fail to reach. |
<!-- filters: end -->

By default, a decision lifts the overload veto when its filters left no worker and it runs them again.
While the binding steers, `session_key_keeps_overloaded_owner: true` can also lift the veto for a session key.
[Overload](policy-spec.md#overload) and [a ring that holds a key across the overload veto](policy-spec.md#a-ring-that-holds-a-key-across-the-overload-veto) have the rules.

`has-capacity` and the bare `has-room` each read a yes or no that the gateway sets for the worker.
[A worked example](prefill-decode-and-encode.md#a-worked-example) explains both, and [the stages page](stages.md#filters) has each filter's rules.

## Scorers

Every scorer has a `weight`: a number above zero, 1 by default.

<!-- scorers: begin -->
| Name | What it favors | Its settings |
|---|---|---|
| `least-load` | The shortest estimated wait. | `kv_pressure_weight`, `mean_prefill_tokens`, `default_throughput` |
| `least-requests` | The fewest requests in flight. | None |
| `fewest-sessions` | The fewest sessions with a request in flight. | None |
| `session-affinity` | The worker that the request's session is pinned to. | None |
| `prefix-affinity` | The workers whose cache holds the longest prefix of the prompt, within its spill and KV pressure limits. | `threshold`, `decay`, `temperature`, `source`, `accounting_ttl_ms`, `spill.*` |
| `kv-pressure` | No worker: it sets the KV pressure limits that `prefix-affinity` and `warmup-slice` read. | `spread`, `ceiling` |
| `warmup-slice` | Young workers and workers with a thin cache, for a share of the cache misses. | `secs`, `share`, `blocks`, `thin_ratio`, `divert_every`, `miss_share` |
| `bucket` | At prefill, the worker whose range of prompt sizes includes the prompt; the stage gives each worker a range. | `abs_threshold`, `rel_threshold`, `adjust_interval_s` |
| `consistent-hash` | The owner of the request's key on a hash ring, then the next workers on the ring. | `prefix_tokens`, `bounded_load.factor`, `bounded_load.abs_margin`, `session_key_keeps_overloaded_owner` |
| `resident-work` | The least resident work: the context tokens of a worker's running requests, plus `request_tokens` for each of its requests. | `request_tokens`, required |
| `least-cost` | The workers within `margin` of the lowest weighted sum of the fields that `terms` names. | `terms`, `margin`, `unreported` |
| `latency-feedback` | Workers near the fleet's fast EWMA latency baseline without recent transport or 5xx failures. | `alpha`, `failure_penalty_ms`, `decay_ms` |
<!-- scorers: end -->

[The stages page](stages.md#scorers) has each setting's default and bounds.

## Pickers

<!-- pickers: begin -->
| Name | How it picks |
|---|---|
| `best` | The highest combined score; a tie is broken at random, by the request's seed. |
| `round-robin` | The next worker in rotation. |
| `random` | A random worker. |
| `power-of-two` | The better-scored of two random workers; it needs a scorer. |
| `count-first` | The fewest requests in flight, then the highest score. |
| `power-of-two-count-first` | Of two random workers, the one with fewer requests in flight; it needs a scorer. |
| `passthrough` | The first worker in the host's order. |
| `manual` | The worker that the binding's sessions rule assigns or pins; its profile lists no scorer. |
| `best-with-temperature` | A random worker, weighted by score; a lower `temperature` favors the best worker more. |
<!-- pickers: end -->

With `sample`, from 1 to 64, `best` can score a random sample of a large pool's workers instead of every worker.
[The stages page](stages.md#pickers) has each picker's rules.

## The controller's flags

The *controller* is the standalone Grand Central service.
Where several replicas run, one is the *leader*, which decides, and each other is a *standby*, which follows the leader and can replace it.
The leader holds the election's *lease* and renews it.

| Flag | Default | What it sets |
|---|---|---|
| `--help`, `--version` | None | Shows help or the version, and exits. |
| `--controller-id` | The value of `HOSTNAME` | The controller's name. |
| `--spec-file` | None | The spec, as a YAML or JSON file that the controller watches for changes. |
| `--spec-store` | None | The spec, as a directory that the controller manages through the calls `ApplyPolicySpec` and `RollbackPolicySpec`. |
| `--gateway-listen` | `0.0.0.0:30100` | The listener for gateways. |
| `--control-listen` | `0.0.0.0:30101` | The listener for operators' calls. |
| `--replication-listen` | `0.0.0.0:30102` | The listener for standbys. |
| `--admin-listen` | `0.0.0.0:30103` | The HTTP listener for health checks and `/metrics`. |
| `--identity-as-told` | Empty | The listeners that accept a caller's identity as stated, unverified, in the `x-smg-principal` metadata entry. |
| `--tls-cert`, `--tls-key` | None | The server certificate chain and its key, for the gRPC listeners. |
| `--gateway-client-ca`, `--control-client-ca`, `--replication-client-ca` | None | A client CA for one listener, which then requires a client certificate. |
| `--lease-file` | None | Elects the leader through a lease file, for replicas on one host. |
| `--lease-name` | None | Elects the leader through a Kubernetes `Lease` of this name, in a build with the `kubernetes` feature. |
| `--lease-namespace` | The Kubernetes client's namespace | The namespace of that `Lease`, in a build with the same feature. |
| `--advertise-address` | The gateway listener's address, unless that is a wildcard | The address at which gateways and standbys reach this replica. |
| `--lease-duration-ms` | 3000 | The milliseconds a lease may stay unrenewed before a standby takes it. One out of sync with its leader waits two renew periods more. |
| `--lease-renew-deadline-ms` | 2000 | The milliseconds a leader keeps leading after the start of its last renewal. |
| `--lease-renew-period-ms` | 1000 | The milliseconds between two renewals by the leader, and between two checks by a standby. |
| `--load-monitor-interval` | 10 | The whole seconds between two polls of a worker's load, 1 at the least. |
| `--load-monitor-interval-ms` | None | The milliseconds between two polls of a worker's load, 100 at the least. Where set, it is the interval and the seconds are not read. |
| `--worker-overload-waiting-requests` | 8 | The default overload threshold for a worker's queued requests. |
| `--worker-overload-token-usage` | 0.8 | The default overload threshold for the share of a worker's KV cache in use. |
| `--shutdown-settle-secs` | 5 | The seconds the listeners keep accepting calls after readiness fails, so that probes see the change first. |
| `--shutdown-grace-period-secs` | 30 | The seconds a whole shutdown may take; the listeners and their streams close when it runs out. |
| `--decide-shards` | The available CPUs, at most 8 | The number of threads that make decisions, from 1 to 256; one model's decisions run on one thread. |
| `--runtime-worker-threads` | The async runtime's default | The number of the async runtime's worker threads, from 1 to 4096. |
| `--log-level` | `info` | The log level: `debug`, `info`, `warn` or `error`. |
| `--log-json` | Off | Writes logs as JSON. |

Choose exactly one of `--spec-file` and `--spec-store`.
A controller built with worker discovery also accepts the gateway's discovery flags, under the same names.
[The service page](service.md#start-the-service) has each flag's rules, and [the discovery flags](service.md#worker-discovery).

## What the gateway answers

With a policy spec or a controller, an SMG gateway can also answer a request in these ways.
When the gateway decides locally, a `refusal` block can change the status and add headers for the three 429 responses and overload refusals (default 503).
The JSON `error.type` follows the status.
The error code and retry hint stay the same.

| Status | Code | When |
|---|---|---|
| 400 | `unknown_policy_profile` | The request's `x-smg-policy-profile` header names a profile that its binding cannot use. |
| 409 | `WORKER_CONTROLLER_OWNED` | A caller adds, changes or removes a worker on a gateway under a controller, which owns the worker list. |
| 409 | `LOADS_CONTROLLER_OWNED` | A caller reads `/loads` or `/get_loads` on a gateway under a controller, which polls no worker's load. |
| 429 | `policy_hold_full` | The hold that the request would wait in is full, or the request's queue holds as many requests as its `size` allows. |
| 429 | `policy_hold_timeout` | A held request waited longer than its queue's `timeout_ms`. |
| 429 | `policy_rate_limit_exceeded` | The request is over a rate limit of the spec. |
| 500 | `grand_central_decision_failed` | Grand Central could not decide the request: a fault of the gateway, not a state of its workers. |
| 501 | `no_policy_plan_for_model` | No binding takes the request: none matches it, or each that matches is passed over. A pair's request is refused too where a `single` binding matches it first. |
| 503 | `policy_preempted` | A request of a queue with `can_preempt` put this placed request out before its answer's head. The answer bears `X-SMG-Preempted: true` and `Retry-After: 1`. Behind the head it ends instead. |
| 503 | `server_shutting_down` | At shutdown, a request that waits in a hold or would have waited in one gets the gateway's usual shutdown answer. |

The gateway's own tenant rate limiter answers 429 under `tenant_rate_limit_exceeded`, so a client can tell it from a spec's limit.
The gateway's own request queue answers 429 `admission_queue_full` and 503 `admission_queue_timeout`, ahead of any decision.
Over gRPC, with a spec or without, the gateway answers 503 `selection_queue_timeout` to a request that gets no worker within `--queue-timeout-secs` of the request queue's permit.
Time on a ticket between two asks does not count.
The overload refusal's 503 carries `worker_overload_protection_shed`.

To keep a pair's request from the 501, a spec writes its `pd-pair` and `epd` bindings first.
Behind one that asks a fact of the request, it writes one of the same plan, `overload` block and models that asks none, ahead of the `single` binding.

[How a decision works](how-a-decision-works.md#the-three-outcomes) has the gateway's answers to the other refusals.

## Refusal names

A refusal carries the name of the stage or the check that stopped the decision.
The series `smg_policy_sheds_total` counts the refusals by that name and by their reason: [the metrics page](metrics.md#refusals-by-reason-and-name) has it.
Grand Central refuses under these names of its own, which no built-in stage has:

| Name | When |
|---|---|
| `binding` | No binding takes the request, or a pair's request meets a binding of the `single` plan first. |
| `profile-override` | The request names a profile that its binding cannot use. |
| `binding-labels` | No worker that could serve the request carries all of the binding's `labels`. |
| `target-worker` | The request names a worker by number, and that worker cannot serve it. |
| `admission` | The hold that the request would wait in is full, or the request's queue holds as many requests as its `size` allows. |
| `admission-limit` | The request is over a rate limit of its admission. |
| `admission-closed` | The request would wait in a hold, but its host is shutting down. |
| `admission-preempted` | A placed request was put out and not put back: behind its first byte, by its controller, or with no ticket filed. `smg_policy_admission_preempted_total` counts it, and `smg_policy_sheds_total` does not. |
| `partners` | A prefill worker was picked, and no decode worker can [pair with it](prefill-decode-and-encode.md#how-a-pair-is-picked). |
| `partnered` | In a pair, the workers that passed one side's filters have no partner left on the other side: no worker they can pair with. |
| `prefill-gone` | The decode is [picked again after the prefill](prefill-decode-and-encode.md#pick-the-decode-after-the-prefill), and since the first pick its prefill worker left the worker list, its registration changed, or a new leader took over. |
| `decode-later` | The decode would be picked again after the prefill, and that pick cannot keep a requirement of the request, such as a decode worker that accepts images. |
| `encoders` | No encoder is available to the request now, or none is registered; a retry may find one. |
| `encode-media` | No registered encoder accepts the request's kind of media. |
| `encode-vision` | The request has an image or a video, and no registered encoder that could otherwise serve it accepts images. |
| `decode-vision` | The decode worker must accept images, and no pair that an encoder serves has such a decode worker. |
| `ec-compatible` | No registered encoder can hand its output to a prefill worker of a pair. |
| `wires` | No worker serves a protocol that the gateway speaks, or none has the runtime that the request needs. |
| `vision` | The request has an image or a video, and no worker accepts images. |
| `references` | No worker processes the media references with the requested options. |
| `pipeline` | The workers that process media by reference all use another pipeline than the request needs. |
| `cache-partition` | No worker passes every required cache partition field to its engine. |
| `context-window` | Every worker's context window is smaller than the request's input or its completion needs. |
| `decoding` | A retry with an output constraint found no worker that handles the constraint as its first worker did. |
| `realtime` | The request sets up a realtime session, and no worker accepts one. |
| `written-rows` | A worker is under a veto that a plugin stage of the profile cannot see, as on the prefill or decode side of an `epd` request. |
| `shadow-frames` | A shadow profile with a plugin stage was skipped, because the request had too little time left for the plugin's calls; no request is refused by it. |
| `budget` | Earlier decisions of the same call used up the request's time budget. |
| `controller` | On a gateway under a controller, the controller refused the request under a name that the gateway does not pass on. |

The other names of the set are `subset-hint`, `places`, `affinity-column`, `none`, `encode-column`, `encode-scope`, `encode-items` and `admits`.
A spec that names a stage by one of these names is refused.
[The extending page](extending.md#the-engines-own-refusal-names) has the whole set in one table.

## The controller's limits

A gateway opens its session at the controller with a `Hello` message.
More messages can follow it, which list the gateway's requests in flight and its pins.

| Limit | Value |
|---|---|
| A request ID | 1 to 256 bytes |
| The headers of one request | 256 |
| The `Decide` streams of one gateway | 256 |
| The wait for a gateway's `Hello` | 5 seconds |
| The wait for all the messages that follow a `Hello` | 30 seconds |
| The requests in flight that those messages list, and the pins | 65,536 each |
| How long a gateway counts as present after its session ends | 10 seconds, and up to 20 while a session it replaced still runs |
| The gateways present at once | 4,096 |
| The vetoes of one gateway | 4,096 |
| The `WatchWorkers` streams that one caller keeps open at one replica | 4 |
| The size of a spec | 128 KiB |
| The dry runs of a spec that wait at once, and the writes | 32 each |
| The specs that a spec store keeps | The newest 8 |
| The keys in the table of pins | 4,194,304 |
| The tenants that one rate limit counts | 65,536 |
| The tenant ids that a spec's `tenants` lists | 65,536, and the key `"*"` beside them |
| The decisions a second through one counter of a rate limit: one tenant's, or the one of a limit `by: admission` | No faster with more threads: a counter stands under one lock |
| The turns a second out of an engine's holds | One lock keeps the order of an engine's tickets, so their turns are handed out one at a time |

[Limits of the service](guarantees.md#limits-of-the-service) lists the other limits on the controller's calls.

## More to look up

- [The policy spec](policy-spec.md) has every field of a spec, and [`policyspec.schema.json`](../policyspec.schema.json) is its schema.
- [Explain and metrics](metrics.md) lists every series.
- [The calls](service.md#the-calls) lists every call of the controller.
