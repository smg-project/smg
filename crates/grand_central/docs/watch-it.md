# Watch it

This page is for an operator on call for gateways that run Grand Central, with or without a controller.
A *controller* is one replica of Grand Central's standalone service, which gateways ask in remote mode.
The page says which series to watch, what to alert on, and how to read one decision.
Read [How a decision works](how-a-decision-works.md) first: it ends with a list of terms.

## Read one decision

Grand Central can keep a sample of its decisions, to be read later.
Set it at the top level of the spec:

```text
explain: { sample: 10 }
```

Under `sample: N`, each thread that makes decisions keeps every Nth of its own picks and refusals.
1 keeps each of them, and 0, the default, keeps none.

### In the gateway

Read a kept decision by its request's id:

```sh
curl -s http://GATEWAY/policy/explain/REQUEST_ID | python3 -m json.tool
```

The request's id is the `x-request-id` header of its response.
A refusal's response carries that header too.
Where a request's body sets `rid` and its route reads the body, the decision is kept under that value instead.
So for a request with a `rid`, ask by the `rid` first, and then by the header's id.
The answer is the *decision record*:

| Field | What it tells you |
|---|---|
| `decision.pick.targets[0].url` | The worker the request went to. |
| `decision.shed.reason` | Why a refused request was refused. |
| `decision.shed.amount` | For a rate limit's refusal, the amount that had no room, in the contract's word: `LIMIT_AMOUNT_TOKENS` for tokens. |
| `decision.trace.top` | Up to three scored workers, with their scores. |
| `profile_name`, `filter_names`, `scorer_names`, `picker_name` | The profile that decided, and its stages, in the spec's own names. |

- A [canary](policy-spec.md#a-canary-profile) is a second profile that decides a share of a binding's requests.
  For a request the canary decided, `profile_name` names the canary's profile.
- A refusal made before any profile ran names the plan alone, in `plan_name`.
- The record contains no request headers and no session keys.
- The gateway keeps one ring of 1,024 records, and a new spec starts with an empty ring.
- Two kinds of decision are never kept.
  One is a pair's second pick of its decode worker, made after the prefill was sent (`decode: after-prefill`).
  The other is a request decided together with its media items, under an `epd` plan.
- An id with no record answers 404 with one of three codes: `GRAND_CENTRAL_OFF`, `EXPLAIN_SAMPLE_OFF` or `DECISION_NOT_KEPT`.

[The try-it page](try-it.md#5-send-a-request-and-read-its-decision) reads one record step by step.
[Run Grand Central inside the gateway](run-in-the-gateway.md#reading-a-decision) says who may call this route.

### Under a controller

A gateway's `/policy/explain/{id}` shows only the decisions the gateway made by itself.
For a request the controller decided, ask the controller that leads, through its `Explain` call.
`Explain` is the gRPC call `smg.policy.v1.GrandCentral/Explain` on the control listener (`--control-listen`), and it takes a `gateway_id` and a `request_id`.

The `gateway_id` is the gateway's name: `<HOSTNAME>-<port>`, with its own listen port.
With no `HOSTNAME`, under port 0, or where the controller would not take that name, the gateway takes a random `smg-<uuid>` at each start.
The gateway logs its name once at its start, in the line `Grand Central: gateway <name> follows the workers of the controller at <address>`.
The gateway's 404 for such an id ends with that name.

[The service's page](service.md#the-calls) lists the controller's calls; no command-line tool for them is bundled.
The controller serves no reflection, so a client needs the contract file, [`grand_central.proto`](../contracts/grand_central.proto).
The `request_id` is a `bytes` field: a JSON client sends it in base64.

The controller decides on a number of *shards* (`--decide-shards`), and each model's requests all go to one of them.
Each shard keeps a ring of 1,024 records of its own.
At R picks and refusals a second on one shard, a full ring covers about `1024 × N / R` seconds.
A change of leader makes the old records unreadable.

## Series of every gateway that runs Grand Central

These are new with Grand Central:

| Series | What it shows |
|---|---|
| `smg_policy_faults_total{kind}` | Panics Grand Central caught and counted: `decision`, `event` or `upkeep`. |
| `smg_policy_shadow_decisions_total{binding,side,kind}` | [Shadow](policy-spec.md#a-shadow-profile) decisions, by the binding's position in the spec, the side of its plan, and the result: `agreed`, `other-target`, `other-outcome` or `skipped`. |
| `smg_policy_admission_*` | What a spec's admissions count: [the metrics page](metrics.md#admissions) has the ten families. |
| `smg_policy_sheds_total{reason,name}` | Requests that Grand Central refused, by the reason and by the stage or check that stopped the decision: [the metrics page](metrics.md#refusals-by-reason-and-name) has the five reasons. |
| `smg_policy_placed_without_controller_total{reason}` | On a gateway under a controller: the requests it placed by itself, by why: [the metrics page](metrics.md#requests-a-gateway-placed-by-itself) has the nine reasons. |
| `smg_policy_without_controller_seconds` | On a gateway under a controller: how long it has had no session with one, and 0 while a session stands. |
| `smg_policy_worker_list_age_seconds` | On a gateway under a controller: how long ago it last wrote its worker list, whole or by one change. [The metrics page](metrics.md#a-gateway-without-its-controller) has both gauges. |
| `smg_policy_spec_generation` | This gateway's spec number: 1 at start when none or 0 is stated, then the next for each spec taken after, whatever it states. Not compared with a controller's. |
| `smg_policy_spec_apply_total{result}` | The specs this gateway's engine was handed: `applied` where it took one, its start's spec among them, and `rejected` where it refused one and kept the spec it ran. |
| `smg_policy_hosts` | The count of hosts that an admission's `share: auto` divides by: the gateways that its mesh or its Ready pods under `--router-selector` count, or its controller's count, and 0 with neither. |
| `smg_policy_session_table_full_total` | Keyed decisions a full session table turned away at lookup: [the metrics page](metrics.md#the-session-tables-size) has when it counts. |

Most of the gateway's other series keep their names, such as `smg_worker_selection_total{policy}` and `smg_cache_aware_match_ratio`.
Under a spec of your own, `smg_worker_selection_total` counts a request under its profile's name, or under `controller` where a controller placed it; [the metrics page](metrics.md#the-selections-policy-label) has the other cases.
The four `smg_*_policy_branch_total` series and `smg_kv_index_lookup_seconds` are not written under Grand Central.
[Run Grand Central inside the gateway](run-in-the-gateway.md#what-changes-for-your-metrics) lists all eight families that stop.

`smg_manual_policy_cache_entries` counts the keys in the session table, where `sessions` rules of any kind pin each routing key to a worker.
`smg_policy_session_table_full_total` counts keyed decisions that a full session table turned away at lookup.

To compare a spec with the built-in policies, read the request series, which keep their names: `smg_router_request_errors_total` and `smg_router_request_duration_seconds`.
The first token has two series: the gRPC routers write `smg_router_ttft_seconds`, for streamed answers alone, and the HTTP pair route writes `smg_pd_ttft_seconds`.

## Series of the controller

The controller serves `/metrics` over HTTP on its admin listener (`--admin-listen`, port 30103 by default).
The series to watch first:

| Series | What it shows |
|---|---|
| `smg_grand_central_state{state}` | 1 for the current state: `starting`, `leader`, `syncing`, `follower` or `draining`. |
| `smg_grand_central_replication_synced` | 1 on a standby that is in sync with its leader. On a leader it is 0. |
| `smg_grand_central_replication_lag_seconds` | Seconds since a standby was last in sync with its leader. It is 0 on a leader, and on a standby that has not been in sync yet. |
| `smg_grand_central_election_step_failures_total{kind}` | Election steps that failed: an error while this controller held the lease (`renew`) or held none (`take`), or a renewal past its deadline (`renew_late`). |
| `smg_grand_central_worker_list_unproven` | 1 while this controller leads and its worker list is unproven: [The controller restarts](what-breaks-when-a-part-fails.md#the-controller-restarts) says what its gateways see. |
| `smg_grand_central_hello_leases_total{result}` | The requests in flight that gateways listed to this controller when they connected, `restored` or `not_restored`. |
| `smg_grand_central_hello_pins_total{result}` | The session pins that they listed, `restored` or `not_restored`. |
| `smg_grand_central_decide_busy_total{reason}` | `Busy` answers, by reason. The gateway then decides the request by itself, or keeps it waiting and asks again. |
| `smg_grand_central_decide_no_decision_total{cause}` | `Busy` answers with no reason, by cause; `document_awaited` means the controller has no spec. |
| `smg_grand_central_decide_budget_outlasted_total` | Decisions dropped at the last check, because too little time was left to decide or to send the request. |
| `smg_grand_central_load_poll_failures_total{reason}` | Load polls over a connection that failed. |
| `smg_grand_central_load_scrape_failures_total{reason}` | Load reads over HTTP that brought no report. |
| `smg_grand_central_members_outside_list{list}` | Workers that name a runtime family or a zone missing from the spec's `view.runtimes` or `view.zones` list. The label says `engines` for the runtime list. |
| `smg_policy_spec_generation` | The running spec's number. |
| `smg_policy_spec_apply_total{result}` | Spec changes, `applied` or `rejected`. |
| `smg_worker_health_checks_total{worker_type,result}` | The controller's health checks of its workers. |
| `smg_grand_central_circuit_breakers_open` | The workers whose circuit breaker on the controller is open. A filter that reads it, such as `healthy`, keeps them out of a decision. |

The two spec series appear once the controller has applied its first spec.
The controller also serves `smg_policy_faults_total`, `smg_policy_shadow_decisions_total`, `smg_policy_sheds_total`, `smg_policy_session_table_full_total`, the admission series and `smg_policy_hosts`, the count of gateways that its frames stated last.
Only the leader checks its workers' health, so sum `smg_worker_health_checks_total` over every controller.
[The metrics page](metrics.md#the-services-metrics) has every series of the controller, with its label values.

## What to alert on

These alerts follow from what the series mean; set the thresholds for your fleet:

| Alert | Why |
|---|---|
| `smg_policy_faults_total` rises. | Grand Central caught a panic: a decision, an event or its upkeep failed. |
| No controller shows `leader` in `smg_grand_central_state`. | No controller decides. Each gateway decides by itself, except for the low-priority requests an admission holds under `enforce`: those wait, and get a 429 at their longest wait. |
| `smg_grand_central_replication_synced` stays at 0 on a standby. Check `smg_grand_central_replication_off` and the standby's log. | That standby cannot serve gateways their worker list, and a planned hand-over waits for a standby in sync. |
| `smg_grand_central_election_step_failures_total` rises. | The lease store fails or answers late. A leader whose renewals keep failing stops leading at its renew deadline, and a standby whose looks fail cannot take over. |
| `smg_grand_central_hello_leases_total{result="not_restored"}` rises. | A leader did not restore requests in flight that a gateway listed, mostly on workers it does not list. They still run, uncounted on their workers. |
| On a gateway under a controller, the share of `smg_worker_selection_total` under `policy="controller"` falls, leaving out `worker_type="encode"`. | That gateway decides by itself: its controller is late or away, or has no spec. An encoder never counts under `controller`. |
| On a gateway under a controller, `smg_policy_placed_without_controller_total` rises under `no-session`, `late`, `no-credit` or `unsent`. | The link to the controller fails: the controller is away or slow. Leave out `no-target-held`, which rises with prefill queueing. |
| On a gateway under a controller, `smg_policy_without_controller_seconds` stays above 0. | That gateway has no session with a controller: it decides by itself, and nothing updates its worker list. `smg_policy_worker_list_age_seconds` is the age of that list's last write. |
| `smg_grand_central_decide_busy_total` rises fast. | Gateways are deciding by themselves, without the controller's fleet-wide counts, or keeping held requests waiting and asking again. |
| `smg_grand_central_decide_no_decision_total{cause="document_awaited"}` rises. | The controller has no spec. |
| `smg_policy_spec_apply_total{result="rejected"}` rises. | A spec was refused, and the old spec still runs. A gateway under a controller counts a refused spec again at each reconnect. |
| `smg_grand_central_spec_store_refused` is above 0. | A controller's start refused stored specs newer than the one it runs: a counter's rate misses these, counted before the first scrape. Read and fix them, then apply. |
| On a gateway under a controller, `smg_policy_spec_apply_total{result="applied"}` does not rise after a spec change that the controller applied. | That gateway did not take the pushed spec, unless it ran that spec already. Its `rejected` count tells a refusal. |
| `smg_grand_central_load_poll_failures_total` or `smg_grand_central_load_scrape_failures_total` rises. | Load reports stop arriving: [the section below](#when-load-reports-stop) says what follows. |
| `smg_grand_central_circuit_breakers_open` is above 0. | Requests to those workers failed in a row, as the gateways reported. A filter that reads the breaker, such as `healthy`, keeps each out until its timeout ends. |
| `smg_policy_admission_load_limit_workers` is 0 while `smg_policy_admission_load_limit_use_ratio` is 1: the controller's series, where there is one. An `encode` load limit that knows no encode worker reads 0 in both, and holds nothing. | A *load limit*, one check of an admission's `load_limits`, counts no worker, so no worker has capacity: under `enforce`, the admission holds its low-priority requests. |
| `smg_policy_admission_rate_limit_requests_total{result="refused"}` rises. | A rate limit refuses requests. The label `amount` says which amount had no room. |
| `smg_policy_sheds_total{reason="no-endpoints"}` rises. | Requests find no worker. The label `name` says which stage or check left none. |

### When load reports stop

- With no `view.max_report_age_ms` in the spec, a report counts at any age: scorers keep reading each worker's last report.
- With it, an older report no longer counts: `least-load`, for one, then scores by counts of requests in flight.
- A load limit that reads a `load.` name counts only the workers with a fresh report, so with none left no worker has capacity.
- A load limit that reads `sent.` terms alone counts every worker, with or without a report.
- [The age of a load report](policy-spec.md#the-age-of-a-load-report) lists the stages that follow the limit.

## Log entries

- A gateway warns once for each refusal that it answers 503 `no_available_workers`, 503 `no_media_ref_capable_worker`, 501 `no_policy_plan_for_model` or 404 `model_not_found`.
  The line holds the request's id, the model, the pools' state and the refusal's reason, where it names one.
- Each of the four answers writes at most 10 such lines a second for one model, and 10 for every unknown model name together.
  A line past that is counted, and the next one written carries the count as `suppressed`.
- A 429 of a hold or of a rate limit gets no such line: the admission series count it.
- The controller warns once in a gateway's session when the failed requests that gateway decided by itself reach their cap for one worker.
  The warning names the gateway and the worker.
- That cap is one failure fewer than the controller's own circuit breaker for the worker needs to open: nine in a row by default.
- Two gateways that give the controller the same name end each other's session in turn.
  Each then warns, at every reconnect, that another gateway uses its name, and shows the name as `gateway_id`.
- A gateway that refuses a spec its controller pushed warns with the reason, and keeps the spec it ran before.

## What is not counted yet

- No series has a label for a canary: a canary profile's selections count as any other profile's do, and [The selection's policy label](metrics.md#the-selections-policy-label) has each case.
- The controller's own circuit breakers publish the count of the open ones alone: no series names a worker, or counts a breaker's moves.
- Four planned names have no writer yet: `smg_policy_lease_expired_total`, `smg_policy_leases`, `smg_policy_fallback_total` and `smg_policy_deadline_misses_total`.
- No series tells by number whether a gateway runs its controller's spec: each numbers its specs itself, so their `smg_policy_spec_generation` gauges are not compared.
