# Explain and metrics

Grand Central can keep a sample of its decisions to be read later, and its standalone service exports metrics.
This page covers both.
It also lists the plugins' stats and the gateway's routing metrics.

The [policy spec's page](policy-spec.md) has the `explain` field.
The [service's page](service.md#the-calls) has the `Explain` call.

## Explain

Set `explain: { sample: N }` to keep a sample of picks and sheds.
Zero turns it off.
One keeps every pick or shed that is counted.

**On the service.**

- Each decider counts the picks and sheds it answers and keeps every Nth.

- Each decider allocates its 1024-slot ring on its first sampled write and overwrites its oldest records.

- With sampling on, a decision takes its decider's ring lock only when it keeps a record.
  That write can wait for an `Explain` read of the ring.

- With sampling on, every decision costs its decider about 229 instructions more, and each kept decision about 468 beyond that.
  Both are counts of one bench cell: a single request under a controller, over 64 workers.
  What a sample costs in a host's own process is not counted.

- At R counted decisions a second on that decider, a full ring covers about `1024 × N / R` seconds.

- A new generation restarts counting.
  Older samples can still be read under the same term.

- A term change restarts counting too, and makes old samples unavailable.

**In a host's own process.**

- Each calling thread counts its own picks and sheds and keeps every Nth.
  Its count starts over each time the thread counts under another engine or a later spec.

- The engine counts a request only where an ID names it: the request's own, one its host states for it, or the value of a header its host names.

- A sample is of a single request's decision or of a pair's first decision.
  An encode request decided with its items is not sampled, and neither is a decode decided again.

- The spec in force holds one ring of 1,024 records, which every thread shares.
  A later spec starts with an empty ring, and `InProcess::explained` reads the ring of the one in force.

### The lookup

- The remote lookup uses `gateway_id` and `request_id`.

- For `gateway_id`, use the gateway's subject on the gateway listener.
  `Explain` hashes it the same way as the decide stream.

- In a host's own process `InProcess::explained` finds a record by its request's ID alone.

### What a record names

- A record's names are the plan, the profile, and that profile's picker, filters and scorers in their declared order.
  `DecisionRecord::names` reads them from the engine it is given.

- Under a binding's [canary](policy-spec.md#a-canary-profile) the profile is the one that decided: the canary's for a request it took.

- A shed made ahead of every profile names the plan alone.
  A subset hint of zero on a pool with members is one example.

- In process, `Trace::made_under()` gives the profile's position, or `None` for such a shed.

- On the wire, read `trace.no_profile` first.
  When it is true, the decision was made ahead of every profile and `trace.profile` is 0.

- The name fields are empty for unmatched decisions and records from older generations.

### What a record holds

- The `Explain` call's record echoes the lookup key and gives the decision and its trace without a lease.

- It keeps up to three top scores.

- The control call keeps the record's original binding position and trace.
  `binding` is 0 when no binding matched or when the first binding matched.

- The record leaves the decision ID, full candidate list, view digest, plugin projections and lifecycle outcome unset.

- It omits request facts, headers and session keys.

## The service's metrics

The controller renders one `/metrics` page at a time on a blocking thread.
Up to 32 scrapes can wait.
Further scrapes receive HTTP 503 until a place opens.

The admin `/metrics` endpoint exports the following series.
A spec source adds the four spec series.

| Metric | What it measures |
|---|---|
| `smg_grand_central_state` | One gauge per `state` (`starting`, `leader`, `syncing`, `follower`, `draining`). The current state is 1. |
| `smg_grand_central_start_time_seconds` | Startup time since the Unix epoch. |
| `smg_grand_central_replication_synced` | 1 for a synced standby. |
| `smg_grand_central_replication_off` | 1 on a replica under a shared lease that follows no leader and copies nothing from it. |
| `smg_grand_central_settings_mismatches` | Open gateway and replication streams whose settings differed from the controller's when they connected and have not converged. |
| `smg_grand_central_replication_lag_seconds` | Seconds since the standby last applied a frame and stood at the head its leader stated, as a rule. 0 when leading or before such a frame. |
| `smg_grand_central_replication_restores_asked_total` | Standby's restore requests. |
| `smg_grand_central_lease_takeovers_total` | Takes of another replica's lease, by `synced`: the standby's sync as of first seeing the record or its loss; no standby counts unsynced. Fresh and own leases go uncounted. |
| `smg_grand_central_election_step_failures_total` | Election steps of this replica that failed, by `kind` (`renew`, `renew_late` or `take`). |
| `smg_grand_central_worker_list_unproven` | 1 while this replica leads and its worker list is unproven. 0 otherwise. |
| `smg_grand_central_hello_leases_total` | Leases that welcomed gateways listed on the pages of their `Hello`, by `result` (`restored` or `not_restored`). A pair's side counts as one. |
| `smg_grand_central_hello_pins_total` | Session pins that those pages listed, by `result` (`restored` or `not_restored`). |
| `smg_grand_central_load_polls_total` | The load monitor's poll decisions for workers on a connection, by `mode` (`poll`, `fallback`, `suppressed`). |
| `smg_grand_central_load_poll_failures_total` | Failures of a poll over a connection, by `reason`. |
| `smg_grand_central_load_scrapes_total` | Load reads over HTTP that brought a report: the native load route or the `/metrics` gauges. The ranks of one engine share one read. |
| `smg_grand_central_load_scrape_failures_total` | Load reads over HTTP that brought none, by `reason`. The poll and scrape label values are `transport`, `answer`, `deadline`, `no_load`, `unsupported`, and `client`. |
| `smg_grand_central_load_rows_total` | Rank load rows of polled answers that the load monitor published. |
| `smg_grand_central_load_values_dropped_total` | Named values that the list bounds removed from the load monitor's polled answers. |
| `smg_policy_spec_generation` | Standing spec generation, as a gauge's float: exact up to 2^53. |
| `smg_policy_spec_apply_total` | Applies by `result` (`applied` or `rejected`). |
| `smg_grand_central_spec_file_differs` | 1 while this replica's standby is synced, no restore without a generation stands, and its spec file differs from the generation it runs: another digest or `generation` line. 0 otherwise. |
| `smg_grand_central_spec_file_fault` | 1 from a failed or refused reading of this replica's spec file until one passes. A refusal for its `generation` line alone reads 0. |
| `smg_grand_central_decide_busy_total` | Busy answers by wire `reason`. |
| `smg_grand_central_decide_no_decision_total` | Unspecified Busy by `cause` (`fault`, `pair_side`, `prompt_text`, `decider_gone`, `lease_ids_spent`, `document_awaited`, or `no_member`). `no_member`: a side issued on a worker whose slot neither the decision's world nor the store's lookup names. |
| `smg_grand_central_decide_hashes_cut_total` | Requests that reached a decision with a hash list longer than the generation reads. |
| `smg_grand_central_decide_answers_dropped_total` | Dropped answers by `cause` (`stream_gone` or `queue_full`). |
| `smg_grand_central_decide_asked_again_total` | Requests whose `again` mark the decider acted on, by `earlier_lease` (`none` or `ended`). |
| `smg_grand_central_decide_candidates_undialed_total` | Candidates removed by the asking gateway's wire constraints. |
| `smg_grand_central_decide_budget_outlasted_total` | Decisions cut at the final decision check because the budget or dispatch span was too short. |
| `smg_grand_central_decide_seconds` | Histogram from receipt to the decider's last clock read before answering, by `outcome`. It excludes early stream refusals, including a full queue. The stream may send a `decision` as `Busy`. |
| `smg_cache_aware_match_ratio` | Histogram of the chosen worker's cached prefix overlap ratio (0..1) on decile buckets under `selection="engine"`. Absent until a decision states an overlap; pairs count once for prefill. |
| `smg_cache_aware_policy_branch_total` | Cache-aware execution branch of single named-holder picks under `selection="engine"`, by `branch`. Absent until a pick is classified. |
| `smg_selection_decisions_total` | Cache-aware single named-holder picks under `selection="engine"`, by prefix `outcome`. Absent until a pick is classified. |
| `smg_grand_central_members_outside_list` | Members whose runtime family or zone a configured list does not hold, by `list`: `engines` for `view.runtimes`, or `zones`. A member that names none is not counted. |
| `smg_grand_central_overload_flips_total` | Overload verdicts of a worker that changed, either way. The monitor takes every verdict off and counts each one when it stops or rebuilds its groups. |
| `smg_grand_central_lifecycle_faults_total` | Panics contained while applying dispatch, completion, release, dispatch expiry or a decode call's issue. |
| `smg_policy_faults_total` | Panics the engine held and counted, by `kind` (`decision`, `event` or `upkeep`). |
| `smg_policy_copies_faults_total` | Panics the controller's copies engine held and counted, by `kind` (`decision`, `event` or `upkeep`). |
| `smg_policy_compare_decisions_total` | Compare decisions beside live ones, by `binding`, `side` and `kind`. |
| `smg_worker_health_checks_total` | Health probes of the controller's workers that completed, by `worker_type` and `result` (`success` or `failure`). |
| `smg_engine_running_requests` | Running requests by `worker`, `model`, `dp_rank` and `role`. All engine load gauges require the registered worker's own report. |
| `smg_engine_waiting_requests` | Waiting requests with the same labels. For a gateway registered as a worker, request counts and KV capacity sum by rank. |
| `smg_engine_token_usage` | KV token usage ratio (0.0–1.0) with the same labels. For a gateway rollup, capacity-weighted when every rank row reports capacity; plain mean otherwise. |
| `smg_engine_cache_hit_rate` | Prefix cache hit rate (0.0–1.0) with the same labels. Averages across downstream rows sharing a rank. |
| `smg_engine_kv_capacity_tokens` | KV cache capacity in tokens with the same labels. Absent until every row of the rank reports a positive token capacity. |
| `smg_workers_overloaded` | Overloaded workers by `model`. Each worker counts once per distinct label. A label with no overloaded workers shows 0 until its last worker leaves. |
| `smg_worker_stalled` | Liveness veto on a worker, by `worker` and `reason` (`unreachable` or `wedged`): 1 while this replica leads and routing skips the worker, absent otherwise. |
| `smg_grand_central_circuit_breakers_open` | Workers whose circuit breaker on this controller is open and inside its timeout. A filter that reads the breaker, such as `healthy`, keeps them out of a decision. |
| `smg_kv_index_blocks` | Blocks the controller's KV index holds, by `worker`. Present for each registered worker with an indexed lane, and `0` for rows refused at the 1,024-worker limit. |
| `smg_kv_index_entries` | Distinct blocks held by the controller's KV index, by `model`. Shares the process model label limit. |
| `smg_kv_event_batches_total` | KV event batches by `worker` and `disposition` (`applied`, `snapshot`, `stale`, `load_only`, `not_indexed`). |
| `smg_kv_event_resyncs_total` | KV event rank resyncs by `worker` and `reason`. Active event streams seed the six core reasons at zero. |
| `smg_kv_event_gaps_total` | KV event sequence gaps by `worker` and `outcome` (`replay_requested`, `unrecovered_kept`, `unrecovered_cleared`). Active event streams seed all three at zero. |
| `smg_kv_event_missed_batches_total` | KV event batches skipped without replay, by `worker`. Active event streams seed this counter at zero. |
| `smg_kv_event_stream_errors_total` | KV event streams that failed after connecting, by `worker` and gRPC status code `error`. |
| `smg_kv_event_subscription_failures_total` | Times the KV index refused the worker's row at the 1,024-worker per-model limit, by `worker` and `reason` (`intern_failed`). A refused restatement counts again. Absent until the first refusal. |
| `smg_kv_event_degraded_ranks` | Degraded ranks per `worker`: 1 while the index may be stale after an unreplayed gap or partial relay snapshot (`unknown_before`), or while refused at the 1,024-worker limit; 0 otherwise. |
| `smg_kv_events_unavailable` | 1 while a worker answers `UNIMPLEMENTED` or `FAILED_PRECONDITION` to `SubscribeKvEvents`, 0 on active event streams. Leaves with the worker. |

After a failed poll, the engine load gauges disappear unless the report and its newest running or waiting work were sampled within the last 30 seconds.
While that report stands, the gauges keep their last values.
The controller drops it when the worker answers again or leaves, or on the first poll finding either the report or that work 30 seconds old.
A rank the load report excludes (omitted by a newer poll with no push since) shows no engine load gauges and adds nothing to a gateway rollup.

The `worker` label masks URL user information and drops the query and fragment.
When this changes the URL, the controller appends the registry ID in brackets to distinguish workers with the same masked address.
A replacement at the same URL has no engine load gauges until it reports its own load.
Per-worker KV series leave the page when their worker leaves the registry.
For a data-parallel engine, each rank row exports its own `smg_kv_index_blocks`, `smg_kv_event_degraded_ranks` and `smg_kv_event_subscription_failures_total`, while the shared event stream's counters and availability gauge sit under rank 0.

All six gauges and `smg_kv_index_entries` share the gateway's limit of 1,024 distinct model IDs per process.
New IDs beyond that limit and IDs longer than 256 bytes share the label `other`.

**`smg_worker_health_checks_total`.**
This is the series a gateway publishes for its own probes, under the same name, description and labels.

- Each replica counts the probes of the terms it leads.
  A standby's count stands still, so the sum over the replicas is the fleet's.

- A worker type and a result appear at their first probe, as on a gateway.
  The load counters stand at 0 from the start.

- A probe whose outcome comes back after its term ended is counted and moves no worker.

- A probe is not counted when its worker left before the outcome came back.
  The count names a worker's type by the worker, and adds no label value a gateway does not write.

**`smg_grand_central_election_step_failures_total`.**
The election's thread counts each failed step, where its log writes one line for a run of them.

- `renew` is an error while this replica holds the lease: at a look, at a renewal or at a release.

- `renew_late` is a renewal that landed more than the renew deadline after the take or renewal before it began.
  This replica led nothing from that deadline until a renewal landed in time.
  A take that returned past the deadline shows here too, at its first renewal.

- `take` is an error while this replica holds no lease: at a look or at a take.
  It also counts a failed write that raises a release's term to a term this replica was told.

- All three stand at 0 from the start.

**`smg_grand_central_worker_list_unproven`.**
While it reads 1, the leader answers `Busy` to a request that finds no worker, and to every request once it holds a watch.
[The controller restarts](what-breaks-when-a-part-fails.md#the-controller-restarts) has the rules, and the 120 seconds that bound it.
It is read from the store at each scrape, and a replica that does not lead reads 0.

**`smg_grand_central_hello_leases_total` and `smg_grand_central_hello_pins_total`.**
A session counts both at its `Welcome`, from what the pages behind its gateway's `Hello` listed.

- `restored` is the count the `Welcome` states: `leases_restored` or `pins_restored`.

- `not_restored` is the rest of what the pages listed: mostly a lease or a pin on a worker this replica does not list.
  Every pin counts so under a spec whose bindings name no sessions rule.

- Each welcomed `Hello` counts, so a gateway that connects again to the same leader counts its leases and pins again.

- A `Hello` that sends no page counts nothing: one that lists nothing, or one of a protocol before the pages.

**`smg_grand_central_settings_mismatches`.**
At connection time the controller compares the peer's spec, Grand Central build, protocol version and circuit breaker settings.
For replicas it also compares load polling, overload thresholds and worker discovery settings.
For Consul the digest includes the resolved service URL, datacenter and check interval, and no credentials.

The controller skips peers that send no digest, including older peers and clients without a running engine.
A host that never names its breaker settings (`Link::state_breaker_settings`) sends none either; a keeper names them from its `Objects`.
Each mismatch logs one warning naming the peer and counts until the stream ends.

A mismatch in the spec alone clears once a gateway accepts the standing generation or a standby acknowledges it.
Only peers running no spec or one of the last 64 specs this controller ran or keeps on file clear this way.
While the gauge is positive, `/readiness` includes the same count as `settings_mismatches`.
The stream stays open and the readiness status stays the same.

**`smg_grand_central_decide_seconds`.**
The histogram includes queue time and has bounds from 10 µs to 100 ms.
The decider's answer sets `outcome` to `decision` or `busy`.
The stream can answer `Busy` before a request reaches a decider or replace a decision if the term or dispatch check fails.
Both kinds of `Busy` increase `smg_grand_central_decide_busy_total` without increasing the histogram's `busy` count.

**`smg_grand_central_decide_no_decision_total`.**
Its `document_awaited` counts the requests of a controller that holds no spec.

- Such a controller has no spec source or a first spec still awaited by its new leader.

- It answers each request `Busy` with no reason, and the request's gateway decides it, or asks again where the request holds a ticket.
  A first ask of a band the gateway's own spec holds waits on the gateway's own ticket.

- A leader that answers so while its worker list is unproven counts under no cause.
  `smg_grand_central_decide_busy_total` holds those answers under `unspecified`.
  `smg_grand_central_worker_list_unproven` reads 1 meanwhile.

- A `DecideRequest.mirror` ask answered by a decider updates none of `smg_grand_central_decide_seconds`, `smg_grand_central_decide_busy_total`, `smg_grand_central_decide_no_decision_total` or `smg_grand_central_decide_asked_again_total`.
  A `Busy` the stream gives such an ask, before a decider or at the term fence, still counts in `smg_grand_central_decide_busy_total`.

**`smg_policy_faults_total`.**
This is the family an embedded gateway publishes.

- It is read from the store at each scrape and counted over the live engine across policy specs.
  So it never starts again at a new policy spec.

- `decision` is a decision that panicked, a compare profile's beside a live decision among them.
  A live decision's panic also counts as `fault` in `smg_grand_central_decide_no_decision_total`.

- `event` is a stage that panicked at a change of membership.

- A stage's panic at a lease's word is held by the controller itself.
  It counts as `fault` where it unwinds the decision that told the word.
  That is the issue of a single request's or a pair's lease, or the release of a decode call's issue the decision takes back.

- At every other word it counts in `smg_grand_central_lifecycle_faults_total`, a decode call's issue among them.
  So does one at the release of a lease a decision gives up.
  A panic at a mirror lease's word is logged without moving `smg_grand_central_lifecycle_faults_total`.

- `upkeep` is a run of the engine's upkeep, a load report read, or a worker read isolated during an admission restate that panicked.

**`smg_policy_copies_faults_total`.**
This series counts panics held by the controller's copies engine, the second engine it keeps for a binding's [`shadow`](policy-spec.md#a-shadow), with the same `kind` values (`decision`, `event` or `upkeep`).
A controller without a `shadow` in its policy spec keeps each kind at zero.

- Its counts stand for the store's life across `shadow` reloads, removals and later returns, without moving live `smg_policy_faults_total`.
  Each kind stands at zero from startup.

- Panics finishing on a retained world after `shadow` leaves still count here.

**`smg_policy_compare_decisions_total`.**
This is the family an embedded gateway publishes, with its labels and their values.
[Compare decisions](#compare-decisions) has them.

- Each binding that names a compare profile has its series from the first scrape under its spec, at zero: the four kinds, for each side it names one at.

- A controller asks the compare profile of a single request, and each side's at a pair's first decision and at an encode request's.
  At a decode call it asks the decode side's, beside the decode decided again.

- Each scrape reads the engine's counts and adds what each grew by.
  No request reads or writes a series.

- A new policy spec starts its counts at zero.
  The series do not fall: a count under the new spec is added whole.

- What the spec before it counted after its last scrape is in no series.

- The count is a replica's own.
  A standby decides no request, and a new leader counts from the time it leads.

- The fleet's count is the sum over the replicas' endpoints.

**The engine's own families.**
The page ends with the families of a spec's admissions, the refusals by reason and name, `smg_policy_hosts`, `smg_policy_hosts_wait_seconds` and `smg_policy_session_table_full_total`.
The engine writes them as text at each scrape, so the table above lists none, and no recorder of the controller holds one.
[Admissions](#admissions) and [Refusals by reason and name](#refusals-by-reason-and-name) have the first two, [The spec's generation](#the-specs-generation) has the host gauges, and [The session table's size](#the-session-tables-size) has the session counter.
On the controller's page `smg_policy_hosts` reads the count of gateways that its frames stated last.

## Plugin stats

Plugin stats are available through the host APIs.
Declared counters are separate from these host stats.

| Kind | What its stats count |
|---|---|
| Both kinds | Answers, declines, exhausted decision budgets, breaker bypass and openings, stalls and observed events. |
| WebAssembly, also | Traps, fuel use and exhaustion, invalid replies, skips of a request the packed form cannot carry, instantiations, lost events and unread timing. |
| gRPC, also | Plugin Busy, invalid replies, overlarge pools, cold or refused frames, misses and their attribution, connections, stream failures, late answers and dropped observe events. |

[WebAssembly stats](../src/plugins/wasm/plugin.rs) · [gRPC stats](../src/plugins/grpc/plugin.rs)

## Gateway routing metrics

The table below sets the classic gateway's metrics beside those of a gateway that embeds the engine.

- `Same` carries the classic names over.

- The last column also records families whose embedded writers are pending.

- Four names in it are planned, and no code writes them yet: `smg_policy_lease_expired_total{kind}`, `smg_policy_leases{kind,state}`, `smg_policy_fallback_total{reason}` and `smg_policy_deadline_misses_total`.

- The standalone controller already publishes `smg_policy_spec_generation` and `smg_policy_spec_apply_total{result}` when it has a spec source.

- The engine in a gateway writes the same two names for the spec it runs: [The spec's generation](#the-specs-generation) has the rules.

- The shipped dashboard uses the classic names.

- The standalone controller keeps the `smg_grand_central_` prefix for its process metrics, including role, replication and load polling.

| Classic gateway | Embedded gateway | Class and plan |
| --- | --- | --- |
| `smg_worker_selection_total{policy}` | Same | Kept. Under the engine `policy` holds the name a single request's or a pair side's entry states in the routing evidence, or would state. See [The selection's policy label](#the-selections-policy-label). |
| `smg_worker_overload_fallback_total` | Same | Kept (`stage="selection"`): accepted overload-lifted decisions, including encoders on liveness-lifted pairs. A pair counts at most once: its encoders and a decode picked again after its prefill add no second count. |
| `smg_worker_liveness_fallback_total` | Same | Kept (`stage="selection"`): accepted local or controller decisions that lift liveness. A pair counts at most once: a decode picked again after its prefill adds no second count. |
| `smg_worker_overload_shed_total` | Same | Kept. The embedded writer will use the decision's outcome. |
| `smg_pd_admission_queued`, `smg_pd_admission_wait_seconds`, `smg_pd_admission_waits_total`, `smg_pd_admission_sheds_total`, `smg_pd_admission_window`, `smg_pd_prefill_admission_inflight`, `smg_pd_prefill_admission_queued`, `smg_pd_prefill_admission_rejections_total`, `smg_pd_prefill_admission_wait_seconds` | Same | Kept. The gateway owns admission. |
| `smg_routing_key_source_total{source}` | Same | Kept. Under the engine a placed request counts once for each side whose sessions rule read its key as an override. Silent where a controller decides. |
| `smg_cache_aware_policy_branch_total{selection,branch}`, `smg_selection_decisions_total{selection,outcome}`, `smg_selection_time_to_first_token_seconds{model,selection,outcome}` | Same | Kept (`selection="engine"`) for single named-holder picks. Gateway emits all three in process; controller emits the two counters. See [Selection decisions](#selection-decisions). |
| `smg_manual_policy_branch_total{branch}`, `smg_consistent_hashing_policy_branch_total{branch}`, `smg_prefix_hash_policy_branch_total{branch}` | — | — |
| `smg_policy_inflight_reconciled_total{policy}` | — | Planned rename to `smg_policy_lease_expired_total{kind}`. No code writes the new name yet. |
| `smg_cache_aware_match_ratio{selection}` | Same | Kept (`selection="engine"`). With a controller, the gateway observes its own placements and the controller observes its picks on its page. [The match ratio](#the-match-ratio) has the rules. |
| `smg_kv_index_lookup_seconds` | — | Written by the classic `cache_aware` policy alone, at its index lookup. |
| `smg_cache_placement_entries` | Same | Kept under a hash index: each sweep of the placement maps the gateway lends the engine writes it, as the classic policy's placement sweep does. |
| `smg_cache_tree_tokens`, `smg_cache_tree_chars`, `smg_cache_tree_tenants` | Same | Kept for the trees the gateway lends the engine. See [The tree sizes](#the-tree-sizes). |
| `smg_manual_policy_cache_entries` | Same | Kept. Under the engine it shows the size of the engine's session table. See [The session table's size](#the-session-tables-size). |
| — | `smg_policy_session_table_full_total` | New with the engine: keyed decisions a full session table turned away at lookup. See [The session table's size](#the-session-tables-size). |
| — | `smg_peer_prefix_sources_total`, `smg_peer_prefix_source_tokens_total` | New with the engine: prompts given a peer to read from, and the tokens those peers held past the workers' own share. See [Read a prefix from another worker](route-by-cache.md#read-a-prefix-from-another-worker). |
| `smg_cache_aware_prefix_margin_held_total` | — | Open. An embedded successor requires the scorer to report whether the margin held without an extra read. Otherwise the counter ends with classic routing. |
| — | `smg_policy_compare_decisions_total{binding,side,kind}` | New with the engine: compare decisions beside live ones. See [Compare decisions](#compare-decisions). |
| — | `smg_policy_faults_total{kind}` | New with the engine: panics the engine held and counted. See [Faults of the engine](#faults-of-the-engine). |
| — | `smg_policy_admission_requests_total{admission,band,result}`, `smg_policy_admission_tickets_total{admission,band,end}`, `smg_policy_admission_held{admission}`, `smg_policy_admission_wait_seconds{admission}`, `smg_policy_admission_load_limit_use_ratio{admission,model,role,load_limit}`, `smg_policy_admission_load_limit_workers{admission,model,role,load_limit}`, `smg_policy_admission_load_limit_workers_without_window{admission,model,role,load_limit}`, `smg_policy_admission_rate_limit_requests_total{admission,rate_limit,result,amount}`, `smg_policy_admission_rate_limit_counters{admission,rate_limit}`, `smg_policy_admission_rate_limit_tokens_total{admission,rate_limit,kind}` | New with the engine: what a spec's admissions count. See [Admissions](#admissions). |
| — | `smg_policy_admission_preempted_total{admission,band,by_band}` | New with the engine: the placed requests that a request of a queue that says `can_preempt` put out. See [Admissions](#admissions). |
| — | `smg_policy_sheds_total{reason,name}` | New with the engine: the refusals it answered, by reason and name. See [Refusals by reason and name](#refusals-by-reason-and-name). |
| — | `smg_policy_placed_without_controller_total{reason}` | New with the engine, on a gateway under a controller: the requests the gateway placed by itself, by why. See [Requests a gateway placed by itself](#requests-a-gateway-placed-by-itself). |
| — | `smg_policy_without_controller_seconds`, `smg_policy_worker_list_age_seconds` | New with a controller: how long the gateway has had none, and the age of its worker list. See [A gateway without its controller](#a-gateway-without-its-controller). |
| — | `smg_policy_spec_generation`, `smg_policy_spec_apply_total{result}` | New with the engine: the spec the gateway's engine runs, and the specs it was handed. See [The spec's generation](#the-specs-generation). |
| — | `smg_policy_hosts`, `smg_policy_hosts_wait_seconds` | New with the engine: the count of hosts that an admission's `share: auto` divides by, and the wait for a first count. See [The spec's generation](#the-specs-generation). |
| — | `smg_router_controller_ask_duration_seconds{kind,outcome}` | New with a controller: the round trip of each ask a gateway sends it for a single request or a pair. See [The controller's round trip](#the-controllers-round-trip). |
| — | — | Planned addition. An embedded writer is pending for `smg_policy_leases{kind,state}`. |
| — | — | Planned renames of the standalone controller's `smg_grand_central_decide_busy_total` to `smg_policy_fallback_total{reason}` for fallback and of its `smg_grand_central_decide_budget_outlasted_total` to `smg_policy_deadline_misses_total` for decision deadlines. No code writes the new names yet. |
| `smg_router_requests_total`, `smg_router_request_errors_total`, `smg_router_request_duration_seconds`, `smg_router_tokens_total`, `smg_router_ttft_seconds`, `smg_router_dispatch_wait_seconds`, `smg_router_dispatch_wait_after_body_seconds`, `smg_router_tpot_seconds`, `smg_http_responses_total`, `smg_http_request_duration_seconds`, `smg_http_inflight_request_age_count`, `smg_http_connections_active` | Same | Kept. Request and HTTP metrics. |
| `smg_tenant_tokens_total`, `smg_tenant_token_usage_outcomes_total` | Same | Kept. Opt-in per-tenant HTTP token usage and outcome metrics (`--tenant-token-metrics-enabled`, regular HTTP workers, configured `tenant_api_keys` tenants). |
| `smg_admission_inflight`, `smg_admission_inflight_limit`, `smg_admission_queue_depth`, `smg_admission_queue_rejected_total`, `smg_scheduler_admit_total`, `smg_scheduler_inflight`, `smg_scheduler_queue_depth` | Same | Kept. Admission and scheduling (`smg_admission_inflight_limit` is the active standing-concurrency bound, `0` when disabled, omitted under the priority scheduler). |
| `smg_engine_running_requests`, `smg_engine_waiting_requests`, `smg_engine_token_usage`, `smg_engine_cache_hit_rate`, `smg_worker_health`, `smg_worker_cb_state`, `smg_worker_health_checks_total`, `smg_worker_retries_total`, `smg_worker_retries_exhausted_total` | Same | Kept. Worker reports and resilience. Under a remote controller, the controller exports the engine load gauges and `smg_worker_health_checks_total`: see [The service's metrics](#the-services-metrics). |
| `smg_kv_event_lag_seconds`, `smg_kv_event_gaps_total`, `smg_kv_event_resyncs_total`, `smg_kv_event_missed_batches_total`, `smg_kv_event_stream_errors_total`, `smg_kv_event_degraded_ranks`, `smg_kv_index_entries` | Same | Kept on standalone gateways (`smg_kv_event_lag_seconds` skips relay snapshot chunks and replayed batches). Under a remote controller, the controller exports all except `smg_kv_event_lag_seconds`, which no process exports: see [The service's metrics](#the-services-metrics). |
| `smg_symphony_outputs_total`, `smg_symphony_malformed_total`, `smg_symphony_refused_total`, `smg_symphony_calls_suppressed_total`, `smg_tokenizer_cache_lookups_total` | Same | Kept. Output parsing and tokenization. |
| `smg_tokio_worker_busy_ratio`, `smg_tokio_event_loop_stalls_total`, `smg_tokio_event_loop_delay_seconds`, `smg_tokio_alive_tasks`, `smg_tokio_global_queue_depth`, `smg_log_dropped_lines` | Same | Kept. Runtime and logging. |
| `smg_allocator_resident_bytes`, `smg_allocator_allocated_bytes` | Same | Kept. Available when the gateway runs with jemalloc statistics. |
| `smg_pd_prefill_duration_seconds`, `smg_pd_kv_transfer_duration_seconds`, `smg_pd_decode_ttft_seconds`, `smg_pd_ttft_seconds`, `smg_pd_rendezvous_failures_total`, `smg_pd_bootstrap_failures_total`, `smg_pd_kv_transfer_failures_total`, `smg_pd_kv_connector_mode_total` | Same | Kept. Prefill and decode dispatch. |
| `smg_rl_control_calls_total`, `smg_rl_control_call_duration_seconds`, `smg_rl_fanout_total`, `smg_rl_fanout_duration_seconds`, `smg_rl_cache_cleanup_failures_total` | Same | Kept. RL control-plane calls, fan-outs and failed gateway or controller prefix-cache cleanups after RL flushes. |

### The times of an answer

The gateway records these times for an answer that ended well, by `router_type`, `backend_type`, `model` and `endpoint`.
Their clock starts when the answering attempt is sent to the worker.
Where an HTTP connection breaks ahead of the answer, the gateway sends the attempt again and the clock runs on.

| Series | What it holds |
|---|---|
| `smg_router_ttft_seconds`, `smg_router_time_to_first_token_seconds` | The time to the first token of a streamed answer. |
| `smg_router_tpot_seconds`, `smg_router_request_time_per_output_token_seconds` | The time from the first token to the end, divided by the output tokens less one. |
| `smg_router_generation_duration_seconds` | The time to the answer's end, streamed or not. |

The gRPC routers take the worker's first chunk for the first token.
The HTTP route to a single worker takes the first event with text or reasoning.
A worker that looks for a marker in its output can hold that text back by a few tokens.

The HTTP route records no time that its stream does not show:

- No first token where the answer opens with a tool call, or where its first 16 events hold no text.
- No first token on `/v1/messages`, or where the request sets `include_reasoning` or `stream_reasoning` to `false`.
- No first token where a completion asks for its prompt back (`echo`): the stream can open with the prompt.
- No time per token without a first token, or where the gateway does not read the answer's usage.
  It reads the usage for the tenants' token metrics, under a spec that limits tokens, and while the log target `smg::generation` is at `debug`.
- No time at all on `/v1/responses`, or where the request's body is passed on unread.
- No time at all where the answer to a request for a stream is no event stream.
- No time at all for an answer that says it failed: an error, or a finish reason of `error`, `abort` or `failed`.
  The gRPC routers do record an answer that ended in `abort`.

The gateway looks for a failure in a stream's events up to the first output, or the first that it cannot read, and in 16 at most.
On `/v1/messages`, with `echo` and with the reasoning turned off as above, neither ends that search: it reads the 16.
A failure behind the end of the search is not seen, and that answer's times are recorded.

Many workers send the usage of a stream only when the request asks for it.
The gateway asks for it itself on chat and completions, under a spec that limits tokens.
In every other case the client has to ask.

### The selection's policy label

Under the engine `smg_worker_selection_total` counts a single request, and each side of a pair, under the `policy` its entry states in the gateway's routing evidence.
[Routing evidence per request](../../kv_index/README.md#routing-evidence-per-request) has that entry's rules.
Such a selection with no entry is counted under the name its entry would state.
An untraced request has none, nor has a decode picked behind its prefill.

- Under the gateway's own routing settings a pair's side is counted under the name the settings give that side's policy.
  A classic pair's side is counted under that name too, where classic counts the side.

- The settings' own policy document names a pair's two profiles `prefill` and `decode`.
  Neither name is counted there.

- Under a supplied policy document a single request and a pair's side are counted under their profile's own name.

- Custom profile names are capped at 1,024 distinct names per process and 256 bytes each.
  Overflow or longer names share the label `other` with a profile named `other`.
  Built-in presets, `encode`, `prefill` and `decode` take no custom slot.

- A request that a controller placed is counted under `controller`, and so is each side of a pair it placed, under any policy document.

- An encoder of an encode request is counted under the name the settings give the encode side's policy, under any policy document.

- An entry with no worker counts no selection.

- A placed request whose entry states no `policy` is counted under the policy the settings name, the main one or the side's.
  Under a supplied policy document that name runs nothing.

- `worker_type` holds `prefill` and `decode` for a pair's two selections, whatever `policy` holds.

### The controller's round trip

`smg_router_controller_ask_duration_seconds` records one sample per frame the gateway queues for a single request, a pair or a pair's later decode.
It measures from the start of the ask until the answer arrives or the wait ends.

- `kind` is `single` for a single request's ask, `pair` for a pair's ask and `decode` for its decode asked again after the prefill.
- `outcome` is `answered` when the gateway reads a decision or `Busy` within the wait.
  It is `unanswered` if the wait expires, the gateway cancels it, the session ends or the gateway cannot read the reply.
- If a ticket keeps the first ask alive, the first wait records `unanswered`.
  Waiting again on that frame adds no observation.
  A new frame counts separately.
- No sample is recorded if the session ends before the frame is queued or the link has no credit.
  A request or decode the gateway places without asking also adds no sample.
- The name takes the duration buckets (`--prometheus-duration-buckets`): give the list edges under a millisecond to read a round trip on a local network.

The gateway normally waits 5 ms.
An ask with a controller ticket can wait longer if the ticket has more time left.
Without those longer waits, an `answered` p99 near 5 ms means the controller is close to missing the deadline.
The [host placement counter](#requests-a-gateway-placed-by-itself) counts each locally placed attempt once, when the gateway first hands it to the transport.

### A gateway without its controller

A gateway under a controller writes two gauges of its link to that controller.
Its engine writes them as text at each scrape, and a gateway under no controller writes neither.

- `smg_policy_without_controller_seconds` is how long the gateway has had no session with a controller.
  It reads 0 while a session stands.

- Before the first session it counts from the gateway's start.
  Behind a session's end it counts from that end.

- A session is the gateway's open link to its controller, and the gateway pings it every 5 seconds.
  A ping that goes 5 seconds with no answer ends the session, so the gauge leaves 0 within 10 seconds of a controller going silent.

- A controller that holds its session and answers no ask leaves the gauge at 0.
  `smg_policy_placed_without_controller_total{reason="late"}` counts the requests the gateway then places by itself.

- `smg_policy_worker_list_age_seconds` is how long ago the gateway last wrote the worker list it follows.
  A write is a whole list its controller sent, or one change to it.

- The gauge is absent until the gateway has written a first list.

- A controller tells a change and no heartbeat.
  So on a fleet that stands still the age grows while the session stands.

- While the gateway has no session, nothing writes its list: no change of its workers or of their statuses reaches it.
  The first gauge then says for how long, and the second how old the list's last write is.
  [The controller does not answer](what-breaks-when-a-part-fails.md#the-controller-does-not-answer) says how such a gateway decides.

- No request reads or writes either gauge.
  The link's keeper tells the engine at a session's start and end, and at each write of the list.

### The match ratio

Under the engine `smg_cache_aware_match_ratio` is observed from the overlap a pick states.

- A host observes the match ratio from the overlap a single pick of `InProcess` states of the chosen worker (`Pick::overlap`).

- The gateway observes it from the placement the one call answers (`Placement::overlap`): once at most for each placement, a single request's or a pair's.
  A placement that states none observes nothing.

- The gateway does so where the placement's worker is the one its pick's first target names.

- Under a remote controller, the controller observes `Pick::overlap` once for each pick it answers that states a share, and exports `smg_cache_aware_match_ratio` on its `/metrics`.
  The gateway observes only the placements it makes itself.

- The controller observes at the decider's answer, so a pick the gateway gives up still counts there: late, past its dispatch deadline, dropped (`stream_gone` or `queue_full`), or `no-target-held`.
  Such a request, counted in `smg_policy_placed_without_controller_total`, can observe on both pages.

- A pair's pick states what its prefill holds and nothing of its decode.
  So a pair's placement observes once at most, where a classic pair can observe each `cache_aware` side.

- An encode request's pick states what a pair's does, with an item or with none.
  Its placement observes once at most, as a pair's does.

- Under a hash index a single request decided inside the placement map the gateway lends states no share.
  So the gateway observes nothing for it, as a classic hash decision observes none.

- Under `spill.uncached_credit`, or an admission's load limit of `sent.uncached_tokens`, such a request's pick of a holder states the head the map names, for the tally of sends (`OverlapSource::Map`).
  The gateway observes nothing from that source.

- A pair under a hash index is lent no map.
  Where its prefill's profile reads cached blocks, its pick states its share by what the prefill's column holds.
  That is the engine's record of sent prefixes or the model's index of cache events.
  A classic hash pair observes none.

- Such a pick states none where the sessions rule placed its prefill and states `rule_placed: untold`: that request is kept from the profile.

- Where a lent tree's match names the chosen worker to the decision, the pick states the tree's own two numbers, so the gateway divides what a classic tree decision divides.

These still differ there, among others:

- The count is the chosen worker's, a miss where it is no holder of the match.
  Classic observes the match whoever it chose.

- Under `best` with a sample, where each filter and scorer returns true from `row_wise`, a decision is named that many of the match's holders at most, drawn among them.
  A pick of a holder left out states a miss.

- A scorer that weighs every holder is named each one, so its pick is never a holder left out.

- Past 65,535 tokens or bytes both counts are halved together, as often as it takes the request's to fit 16 bits.
  A count past 4,294,967,295 is cut to that number first.

### Selection decisions

Under the engine single named-holder cache-aware picks emit `smg_cache_aware_policy_branch_total{selection,branch}`, `smg_selection_decisions_total{selection,outcome}`, and on gRPC streams `smg_selection_time_to_first_token_seconds{model,selection,outcome}`.

- All three series carry `selection="engine"`, keeping cardinality bounded across presets and custom profile names.

- In process the gateway records branch, outcome, and streamed time to first token from the placement's class (`InProcess::with_selection`).

- Under a remote controller the controller exports `smg_cache_aware_policy_branch_total` and `smg_selection_decisions_total` on its `/metrics`.
  The gateway records only the requests it places itself.

- The controller counts at the decider's answer, so a pick the gateway gives up still counts there: late, past its dispatch deadline, dropped, or `no-target-held`.
  Such a request, counted in `smg_policy_placed_without_controller_total`, can count on both pages.

- Profiles that read no prefix affinity, such as `power_of_two` and `round_robin`, emit none of the three series.

- Pair and encode prefill picks, warm-up branches, and remote-mode first-token attribution are not classified yet.

### The tree sizes

`smg_cache_tree_tokens`, `smg_cache_tree_chars` and `smg_cache_tree_tenants` are kept for the trees the gateway lends the engine.

- Their size pass writes a token tree's tokens, a string tree's size and each tree's workers.

- Under an `index` entry of the longest cadence no pass runs, and none of the three is written for its trees.

### The session table's size

Under the engine `smg_manual_policy_cache_entries` shows the session table's own count of the keys it holds.
It is read from the engine at each scrape.

- The table records a key where a sessions rule reads it to decide a request, placed or not, while the table has room.

- The table keeps a key under its model and its side.
  So one routing key can count once for each model, and once for each side of a pair that the rule covers.

- The rule can be of any kind.
  The name's word `manual` is history under the engine.

- The series stands from the first scrape.
  It reads 0 while the table has recorded no key.

- One table holds every model's keys and is full at 4,194,304 keys.
  Each classic manual policy's cache has that bound of its own.
  [Sessions](policy-spec.md#sessions) has what a full table does and when a key leaves.

- Keys that an earlier spec's rule recorded stay to their end under a spec with no rule, and the gauge shows them.

- The gauge moves at a scrape, to the count that scrape read.
  Of two scrapes at once the later write stands.

- It shows the table of one gateway process.

- A classic gateway's manual policy writes the gauge as before.

`smg_policy_session_table_full_total` is an unlabelled counter of keyed decisions a full session table turned away at lookup.
Both an embedded gateway and a standalone controller write it at each scrape.

- Each live keyed decision counts once at lookup when the table is full, whether placed or shed.
  A pair counts each side its rule covers once per decision, and a decode call, which decides the decode side again, counts that side again.

- The series stands at 0 from the first scrape and keeps its count across policy specs for the process's life.

- Restored pins from gateway `HelloPage` frames, late-dispatch writes and compare decisions are not counted.

- A classic gateway publishes no such family.

### Compare decisions

`smg_policy_compare_decisions_total{binding,side,kind}` counts compare decisions beside live ones.
Through v1.18 it was `smg_policy_shadow_decisions_total`.
It is read from the engine at each scrape.

- `binding` is the binding's position in the policy spec from 0.
  `15` stands for every binding from the sixteenth on.

- `side` is `single`, `prefill`, `decode` or `decode-again`.

- `kind` is `agreed`, `other-target`, `other-outcome` or `skipped`.

- A compare profile that panicked is in the engine's fault count and not here.

- A classic gateway publishes no such family.

- The standalone controller publishes it on its own metrics page, as [its table of series](#the-services-metrics) says.

### Copies of a shadow

Three series compare both sides of a binding's [`shadow`](policy-spec.md#a-shadow), by `model`, `binding` and `side` (`live` or `shadow`).
Both sides are recorded only for requests whose copy was sent and compared; over gRPC, live-side times are not recorded yet (#15080).
`binding` is the binding's position in the policy spec from 0, and `15` stands for every binding from the sixteenth on.
A copy to a named set of shadow workers has the label `set` too, on both sides and in `smg_mirror_dropped_total`.
A gateway keeps the first 1,024 names apart, and a later one, or one over 256 bytes, counts as `other`.

| Series | What it holds |
|---|---|
| `smg_mirror_answers_total{model,binding,side,outcome}` | Answers for compared copies, where `outcome` is `ok`, `error` or `cut`. |
| `smg_mirror_first_token_seconds{model,binding,side}` | Time to first token of clean streamed answers, on the fine first-token buckets. |
| `smg_mirror_duration_seconds{model,binding,side}` | Whole generation time of clean compared answers, streamed or collected, from each side's send. |

When the live client leaves before its first send ends, the copy is cut too, and both sides count `cut` with no time.
That holds even where the copy finished first.
A copy cut by a worker change counts `cut` on `shadow` and `worker_changed` in `smg_mirror_dropped_total`.

A collected (non-streamed) HTTP copy pre-charges 64 KiB from the set's 64 MiB bound for error inspection.
If either side's collected 2xx body exceeds 64 KiB, neither side is recorded above and `answer_too_large` counts once below, unless the copy has another drop reason.
If the live client left, both sides count `cut` instead.

`smg_mirror_dropped_total{binding,reason}` counts copies the gateway did not send, ended early from a worker error or replacement, or skipped as oversized.
Client disconnects are not counted here: one after a copy was sent counts `cut` above, and one before send is not counted.
A copy that was sent counts in `smg_worker_requests_total` of the worker that got it.

| `reason` | What happened |
|---|---|
| `too_many` | 1,024 copies to the set were in flight. |
| `too_many_bytes` | The bodies, prompts, headers, request ids and collected inspection charges that the copies to the set hold would pass 64 MiB. |
| `too_many_sets` | The gateway has copied to 64 sets since it started, and this is another one. |
| `answer_too_large` | A collected 2xx answer on either side exceeded 64 KiB, so the pair was not compared. |
| `no_worker` | No worker of the `shadow` can take a request. |
| `other_engine` | Over gRPC, no worker of the `shadow` runs the same engine type and transport. |
| `refused` | The profile refused the copy, or the request names a live worker. |
| `stale_tls` | The worker's client was built under an `InferencePool`'s `BackendTLSPolicy` that has since been rotated or removed. |
| `send_failed` | The worker did not answer, or its answer broke off or passed the time limit. |
| `worker_changed` | The worker left while the copy ran, was registered again, or a live edit changed the `shadow`. |
| `unjudged` | The request holds more than [what is copied](policy-spec.md#a-shadow), stays `unknown` before placement, or its route has no copies. |
| `inference_pool` | The request belongs to an `InferencePool`. |
| `worker_edit` | The gateway edits the body for one worker's rank. |

A copy past a bound is counted by that bound, before its request is judged.
Under a `shadow`, `smg_router_request_body_path_total` counts a body as it does under retries: `retryable` where it is read whole, and `retry_forfeited` where it is too large to be.

### Faults of the engine

`smg_policy_faults_total{kind}` counts panics the engine held and counted.
It is read from the engine at each scrape.

- `kind` is `decision`, `event` or `upkeep`.
  Each kind has its series from the first scrape.

- `decision` is a decision that panicked, a compare profile's beside a live decision among them (`DecisionEngine::faults`).

- `event` is a stage that panicked at a lease event or a change of membership (`InProcess::unheard`).

- `upkeep` is a step of the engine's upkeep that panicked, or a worker read isolated during an admission restate across upkeep, decisions, request ends, and send events (`InProcess::upkeep_faults`).

- A classic gateway publishes no such family.

- The standalone controller publishes it on its own metrics page, as [its table of series](#the-services-metrics) says.

### The spec's generation

Two series show the spec a gateway's own engine runs, under the names the standalone controller writes for its own spec.
The engine writes them as text at each scrape, with the admissions' families (`InProcess::render_series`).

- `smg_policy_spec_generation` is the number of the spec in force.
  A gateway alone runs the spec file it starts with under the number the file states, and a spec built from a worker's `policy` label under the next number.

- At the start, a spec file that states no `generation`, or states 0, runs under 1, so the gauge reads 1.
  Each accepted edit of the spec file takes the next number, whatever `generation` line the file writes.

- `smg_policy_hosts` is the count of hosts that the host last stated to its engine, and 0 while it has stated none.
  An admission's `share: auto` divides by it.

- An SMG gateway's gauge reads the Ready pods under its router selector (`--router-selector`), else its mesh's members.
  Under a controller's address, where a mesh is refused, it reads its controller's last count.
  Anywhere else it reads 0.
  A controller's own gauge reads the count that its frames stated last.

- `smg_policy_hosts_wait_seconds` is how long the spec in force waited for a first count of hosts, or has waited so far.
  The engine's upkeep measures it, and it reads 0 under a spec that never waited.

- While that wait lasts, an admission's `share: auto` is a part of nothing.
  The host may pass one request across all its auto load limits if the required workers have capacity.

- `smg_policy_spec_apply_total{result}` counts the specs the engine was handed.
  `applied` counts each spec it put in force, the spec of its start among them.
  `rejected` counts each refusal of a spec, where the spec before stays in force.

- A gateway under a controller numbers each pushed spec itself.
  The spec runs under the gateway's next number, whatever number the controller pushed it under.
  So a gateway's gauge is not its controller's number, and the two are not compared.

- Whether a gateway took a pushed spec reads from its counter: `applied` rises where it took one, and `rejected` where it refused one.
  A push of the spec the gateway runs already counts as neither.

- A refused spec counts again at each push of it: a controller pushes its spec at each reconnect, so `rejected` can rise with no new spec.

- The standalone controller's page shows the two names for the spec its source keeps, as [its table of series](#the-services-metrics) says.

- A classic gateway publishes neither family.

### Admissions

The families below show what a spec's admissions count.
The engine writes them as text at each scrape, and its host appends that text to its page.
An SMG gateway does (`InProcess::render_series`), and so does the standalone controller on its own metrics page.
`smg_policy_admission_preempt_tries_total` stands on the controller's page alone.

- `smg_policy_admission_requests_total{admission,band,result}` counts the requests of a held band by their first answer.
  Under a scheduler that holds requests, `result` is `passed`, `held`, `full`, `band-full` or `closed`.

- `band-full` is a request shed at its queue's `size` while the scheduler's cap had room.
  `full` counts the scheduler's cap, a request that found both caps reached, and one of a host that holds no request.

- A scheduler of one queue that states its range, its `size` and its `timeout_ms` alone writes no `band-full` row.

- `smg_policy_admission_load_limit_use_ratio{admission,model,role,load_limit}` is the summed load of a load limit's counted workers over their summed ceilings, in one model's pool.
  A load limit that counts no worker reads 1.
  An encoders' load limit whose pool has no list that holds a worker reads 0: it closes nothing.

- Each worker is judged by itself, so a value under 1 does not say that every worker has capacity.
  No request is judged by the ratio: it can read under 1 while requests wait, and over 1 while they pass.

- A gateway under a controller writes no row of either gauge for a load limit that reads a load report.
  It hears none, so that load limit counts nothing there: read it on the controller's page.

- That gateway's own engine counts no answer of a request that it decides under an admission with such a load limit.
  The request takes no ticket there, so `held` does not grow by it.

- The ratio can read over 1.
  Without a `scheduler` every request is placed, and under one the bands that no queue takes are counted and not judged.
  A report's figure also counts work that ended since.

- A worker that states no running window, under a limit of `load.max_running`, is in neither sum of the ratio.
  Such a worker always has capacity under that load limit.
  Where every counted worker states none, the ratio reads 0.

- `smg_policy_admission_load_limit_workers_without_window{admission,model,role,load_limit}` is the counted workers that state no running window.
  It reads 0 under a load limit whose `limit` is not `load.max_running`.

- `smg_policy_admission_load_limit_workers{admission,model,role,load_limit}` is the workers the load limit counts.
  Zero means no worker qualified: none is ready, a needed report field or fresh signal is missing, or a `limit` signal reads 0 or less.
  An `encode` limit also reads 0 with no encode worker.

- A `single`, `prefill` or `decode` load limit has no row between two worker lists.
  A worker that joins or leaves ends the pool's list, and no alert on the rows' values fires in between.

- For a regular single, pair or encoder pool, a gateway deciding itself takes the next list within about a second.
  That holds in single-router and multi-router modes for canonical models without provider workers on one wire per phase (and without HTTP prefills for regular singles).

- For mixed models on conflicting wires (both regular wires, regular beside HTTP prefill, or both HTTP and gRPC pairs) and controllers, rows go until the next request.

- A prefill or decode role whose last worker left has no such request.
  The gateway refuses each request for that pair ahead of the engine, so neither role has a row until a worker joins the empty one and a request follows.

- `smg_policy_admission_tickets_total{admission,band,end}` counts the tickets that ended, each once.
  `end` is `turn`, `waited`, `closed`, `client` or `abandoned`, and `aged` under a queue that ages.

- `turn` is a turn that the request's next ask took up, and `abandoned` one that no ask took up within the turn's bound.
  `waited` is a ticket past its longest wait, `closed` one that was on file at the host's shutdown, and `client` one its host gave up.

- A controller counts `client` too for each ticket of a gateway that it lets go, and of one whose `Hello` says that it holds nothing.

- Under a controller a ticket's longest wait runs on its gateway's clock.
  Where that wait runs out, the gateway gives the ticket up as expired, and the controller counts `waited`.

- A wait that runs out with no session open is said at the gateway's next session.
  Where that session's `Hello` says that the gateway holds nothing, the controller drops the ticket at that word and counts `client`.

- A release that a session took and then lost with its connection is not sent again.
  The controller then ends that ticket by its own rules, and counts `client` where the gateway's next `Hello` says that it holds nothing.

- The controller counts `client` for a ticket that its gateway gives up for any other cause, and at that gateway's shutdown too.
  A gateway of an earlier release names no wait that ran out, so its controller counts `client` there too.

- An admission whose queues state a `starvation_threshold_ms` writes a sixth end, `aged`.
  It is a taken-up turn that came to its ticket starved, whether or not another ticket waited ahead of it.
  It counts in the place of `turn`.

- An admission that states no threshold writes that row only where its name counted one under an earlier spec.

- `smg_policy_admission_preempted_total{admission,band,by_band}` counts the placed requests that an arrival put out, ahead of their first byte or behind it.
  `band` is the band of the request put out, and `by_band` the band of the arrival.

- A request that an arrival put out counts once, whether it is put back in its queue or ends.
  No label tells the two apart, so a counted request may never have been refused.

- An admission writes it under a queue that says `can_preempt`, at zero too, for each pair of the four named bands that the queue allows.
  A pair with a band outside the four is written where it counted a request.

- An arrival that looked and put nobody out counts nothing.
  The two counters above do not move for a request put out: its first answer was `passed` or `held`.

- The ticket of a request that is put back counts its end in `smg_policy_admission_tickets_total`, as any ticket.
  One that its host never took counts no end.

- Under a controller the request's own gateway puts it out, so the count is written at the end of the lease that the controller named.
  That end is a release as abandoned, or an end as cancelled that states no time to a first token.

- The contract states no word of its own for a request put out.
  So a named lease that its own client cancels ahead of a first token counts here too.

- A named lease that ends any other way counts as a lost try, and that series counts nothing.
  Mostly a byte went first, and nobody was put out.
  A lease whose worker failed by itself ends so too.

- `smg_policy_admission_preempt_tries_total{result}` counts a controller's tries, under a spec with an admission, at zero too.
  `sent` counts the frames that named a lease, and `put-out` the named requests put out.

- `lost` counts the named tries that did not end as `put-out`.
  It does not say that the request has ended, or that a worker has room.

- `untold` counts the names that no gateway's list took: the gateway had no list, or a full one.
  Such a name counts again when its lease ends, mostly as `lost`, so `lost` can pass `sent`.

- A frame names a lease alone, so that series has no `admission` label.

- A gateway may refuse a request just as its worker's answer ends.
  That request was put out, and its lease counts as a lost try.

- A controller may name a request that its gateway never puts out: the hold's guide lists [the kinds](hold-low-priority-requests.md#which-requests-it-holds).
  The gateway does nothing then: the arrival waits on, and the lease counts as a lost try.

- A turn that no ask took up before the shutdown counts as `closed` there, by the wait to its turn.
  The ask that takes it up counts none.

- A ticket that a later spec holds no more gets its turn at once, and counts as `turn` there, under its admission's name.

- `smg_policy_admission_held{admission}` is the tickets that wait now: the count that the scheduler's cap bounds, or two such counts in a gateway under a controller, as below.
  A ticket whose turn came is not in it, taken up or not.

- The ticket of a request that is put back counts in `smg_policy_admission_held`, over the scheduler's cap too.

- The histogram `smg_policy_admission_wait_seconds{admission}` holds one wait a ticket, from its issue to the instant its waiting ended.
  Its count equals the sum of the admission's ticket rows.

- Its buckets end at 0.01, 0.05, 0.1, 0.5, 1, 5, 10, 30, 60, 300, 900 and 3600 seconds, and at `+Inf`.

- Without a `scheduler` no ticket is issued, so the three families count nothing there.
  They read zero where the admission never held a request.

- A gateway under a controller counts a request that it holds on a ticket of its own: one whose first ask got no answer.
  The request counts as `held` when the ticket is issued, and as `full`, `band-full` or `closed` where it is shed there.

- That ticket makes no load limit: the gateway shows a model's two load limit gauges only once its own engine decides a request of the model.
  The load limits that hold the fleet's requests stand on the controller's page.

- Such a ticket has one end, by its wait: from its issue, or from its request's first frame where the ticket keeps that ask.
  The end is `turn` where its controller's answer takes its place: a pick, a shed, or a ticket of the controller's.

- It is `turn` too where the gateway's own engine decides the request, because no later ask would reach the controller.
  Else it is `waited`, `closed` or `client` as above, and never `abandoned` or `aged`.

- Under a `scheduler` the gateway's own engine counts no second answer of that request: where it decides it there, and behind a controller's answer that the gateway gives up.
  A ticket that the engine then issues counts as a ticket alone: its end, its wait and the gauge.

- A request with no such ticket counts nothing either behind a pick that the gateway gives up: its controller judged it.

- A spec that removes `scheduler` while such a ticket waits stops holding the band, so the gateway's own engine places the request with no admission request count.

- A controller's ticket that takes the own ticket's place keeps the request counted.
  The gateway's own engine counts nothing more among the requests where it later decides that request, behind that ticket or one that follows it.

- A controller's ticket that takes the place of a ticket that the gateway's own engine issued keeps nothing.
  The engine counts that request again where it later decides it.

- `smg_policy_admission_held` counts such a ticket while it waits, with the tickets that the gateway's own engine issued.
  The scheduler's cap bounds each of the two counts, so the gauge can read up to twice that.

- The controller counts that request once a frame: the ticket keeps an ask still out, and a new frame leaves where none left or that ask ends with nothing decided.
  So one request may show on two pages: `held` on its gateway's, and by its controller's answer on the controller's.

- `smg_policy_admission_rate_limit_requests_total{admission,rate_limit,result,amount}` counts the requests at their first decision by a limit's answer.
  `result` is `passed`, `refused`, `would-refuse`, `no-tenant` or `past-bound`.
  A limit in `enforce` counts `refused` for a request that it keeps out, and a limit in `count-only` counts `would-refuse`.
  An end that trues a request up counts no answer.

- A limit with room counts no result for a request that another limit refuses.
  A `no-tenant` or `past-bound` count marks a request that passed on its shared fallback budget.
  Requests that exceed either fallback budget count under `refused` or `would-refuse` with their `amount`.

- `amount` names the first amount that had no room, under `refused` and `would-refuse`.
  It is `requests`, `tokens`, `output_tokens`, `uncached_tokens`, `cached_tokens` or `input_tokens`.

- Each of those two results has a row for each amount that the limit states or has counted, and their sum is the result's count.
  Any other result's row bears no label.
  A query that reads `refused` or `would-refuse` with no sum sees a row for each amount.

- Behind a pushed spec a limit keeps the row of an amount that it states no more, where it took over a count under that amount.
  A limit starts at zero if it changes scope, gains its first token kind or loses its last.

- `smg_policy_admission_rate_limit_counters{admission,rate_limit}` is the tracked counters the limit holds now.
  A limit with `shared: true` holds one counter.
  A per-tenant limit holds one counter per tracked tenant (up to 65,536, excluding its two fixed fallback buckets).
  Upkeep drops counters whose budgets have refilled.

- An end can leave a debt, and so can a request over its gateway's part, for up to one over `share` minutes.

- `smg_policy_admission_rate_limit_tokens_total{admission,rate_limit,kind}` counts a charged request's tokens at an end that states them, good or not.
  `kind` is `uncached`, `cached` or `output`.
  A limit that states a kind of token has the three rows, and any other limit has none.

- `admission` is the admission's name.
  `band` labels the priority after the [tenant's cap](policy-spec.md#tenants) as `200`, `100`, `0`, `-100` or `other`.
  `rate_limit` is the rate limit's place in its list, from 0.
  No label names a tenant.

- `role` is the role the load limit stands under: `single`, `prefill`, `decode` or `encode`.
  `load_limit` is its index in that role's list, from 0.
  A load limit added under one role moves no series of another.

- A band has its rows while a queue of the admission takes it.
  Its ticket rows stay behind that where one of its tickets ended.

- Each admission that a binding names has its series from the first scrape.
  A load limit has its two from the first request of its model, and a rate limit has its own from the first scrape.

- An admission keeps its counts by name, and a rate limit also needs the same position and scope.
  A name that leaves the spec leaves the page, and one that comes back starts at zero.

- A limit that gains its first kind of token, or loses its last, starts at zero too.

- A classic gateway publishes no such family.
  Neither does an engine under a spec whose bindings name no admission.

- On a controller the counts are a replica's own.
  A standby judges no request, so the fleet's count is the sum over the replicas' pages.
  A gateway's page adds what that gateway decided alone or held on a ticket of its own, so one request can show on both pages.

The engine also writes a log line where a load limit turns, and none at a request: each names the admission, the model, the load limit and `room`.
It warns where a load limit counts no worker, and says where it counts one again.
No worker of its pool has capacity from the warning until that line.
No line says that a worker turns overloaded or has capacity again.
A gateway under a controller writes none of these lines for a load limit that reads a load report.

Between two worker lists the engine warns of no `single`, `prefill` or `decode` load limit: the workers that stay can all be ready.
So a model, or a prefill or decode role, whose last worker leaves at once gets no warning, and `smg_worker_pool_size` reads 0 for it.
That gauge counts a worker under its primary model alone.
For a model that is served as a secondary one only, ask `GET /v1/models/{id}`: it answers 404 once no worker serves it.

It warns once for each worker that states no running window under a limit of `load.max_running`, by the worker's name.

It warns once a spec for each fallback cause on a limit by tenant.
One covers requests with no tenant, and the other covers new tenants past 65,536 tracked tenants.
The program whose engine judged the request writes it: a controller for what it decides, and a gateway for what it decides by itself.

An encoders' load limit with no list that holds a worker gets a warning of its own: it closes nothing.

A restate says each turn once: at a load report, at a change of a pool's lists and at the periodic check.
Each line carries `room`, a number that changes whenever a model's load limit is retired and created again.
Where a warned load limit retires with no list naming its model, an INFO line (`is retired`) closes the warning.

A new spec's engine starts each load limit anew, and a load limit is also made anew when a retired model comes back.
It says again a load limit that it finds with no counted worker, unless a non-encoder pool is between two lists, or lists none and never counted one.

A host's `InProcess::close_admission` writes the step's close to the log once, with the requests the close refuses.
It writes the line under a spec whose bindings name an admission, and wherever the close ended a ticket.

A controller's engine writes one line of the leases it named to be put out: `requests named to be put out`.
The line states four counts since the engine's start: frames sent, requests put out, named tries that did not end so, and names that no gateway's list took.
No list takes a name where the gateway's session has none, or where its list holds 1,024 names.
It comes where a count moved, a minute behind the last line at the soonest, and at the step's close.
`smg_policy_admission_preempt_tries_total` shows the same four counts.

### A tenant's highest band

A spec states a [priority](policy-spec.md#tenants) when an entry of `tenants` writes `priority` or `max_priority`, or when `view.priority` differs from its defaults.
A binding reads priority when it uses `match.priority` or names an admission that states a load limit.

- Every spec that states or reads priority shows `smg_policy_tenant_priority_cut_total`, an unlabelled count of requests the engine lowered to their tenant's cap at their first decision.

- In a host's own process a request is counted once, at its first decision.
  A retry counts nothing, and neither does a request that states a ticket, an ask made again or a pair's decode decided again.

- The count shows from the first scrape, even at zero.
  It is the engine's own for the life of its process, so it goes on across the specs put in force.
  The family is absent only while the spec neither states nor reads priority.

- A controller counts a frame that states no retry, hands back no ticket and asks no later decode.
  So a request that its gateway asks again can count twice on its controller.
  A frame that it decides over no worker counts with a ticket too: no step reads one there.

- A gateway under a controller counts the requests that it decides alone, or holds on a ticket of its own.
  So one request may show on two pages, as an admission's request does.
  A request behind a pick that it gives up counts nothing there: its controller judged it.

- On a controller the count is a replica's own.

### Refusals by reason and name

One counter shows why Grand Central refused requests.
The engine writes it with the admissions' families, under any spec.

- `smg_policy_sheds_total{reason,name}` counts each refusal that Grand Central answers a request with.
  `name` is the stage or the check that stopped the decision: [Refusal names](reference-tables.md#refusal-names) lists Grand Central's own.
  No label names a model, a binding or a tenant.

- `reason` has five values:

  | `reason` | When |
  |---|---|
  | `saturated` | Every worker that could serve the request is over its overload thresholds, and the spec sheds such a request. |
  | `flow-limit` | A hold is full, a band is at its entry's cap, or a rate limit has no room for the request. |
  | `no-endpoints` | The filters and the checks left no worker for the request. |
  | `policy-declined` | Grand Central declined the request by name, or the profile's picker took none of the workers left. |
  | `deadline` | The request's time budget ran out before a decision. |

- A row shows from its first refusal, so no row reads zero.
  A gateway that has refused no request shows no such family.

- The engine keeps 64 names for the life of its process, in the order of their first refusal.
  A refusal under a later name counts under `name="other"`.

- The count is the engine's own for the life of its process, so it goes on across the specs put in force.

- In a host's own process a request counts once, where the gateway's call gets its answer.
  Grand Central may decide more than once within one call: a refusal that the call does not answer counts nothing.
  A refusal that the call answers under another name counts under that name.

- A pair that the gateway asks once more, behind a refusal for want of a worker, counts as one request.
  The first refusal's count is taken back ahead of the second ask, so the family counts the answer of the gateway's call, once.

- A scrape reads no count lower than it read before.
  One that lands between the two asks of such a pair reads the first refusal, and the row holds that number until the refusals that follow reach it.

- A request that waits in a hold counts nothing while it waits.
  One that finds its hold full, or its band at its entry's cap, counts under `admission`, and one over a rate limit counts under `admission-limit`.
  A new request behind a hold's close counts under `admission-closed`, as `policy-declined`.

- A held request that its host ends counts nothing here either: its wait ran out, or its hold closed while it waited.
  Grand Central answers no refusal there.
  `smg_policy_admission_tickets_total` counts the ticket's end, as `waited` or as `closed`.
  A controller counts a gateway's close as `client`.

- A compare profile's decision counts nothing: no request is refused by it.

- A pair's decode decided again counts nothing, in a gateway's own process and on a controller.
  Where it finds no decode, the pair keeps the decode first decided, and the gateway sends to that one.

- A controller counts each refusal that it answers.
  A request that it answers `Busy` counts nothing here: `smg_grand_central_decide_busy_total` counts it.

- A gateway under a controller counts the requests that its own engine refuses.
  That is a request that it decides alone, and one whose ticket of its own it refuses.
  A refusal that its controller decided counts on the controller's page alone.

- One request can count on both pages.
  A gateway that gives up its controller's answer decides the request itself, and each engine counts its own refusal.

- On a controller the count is a replica's own.

- The gateway's own error series keep their names and labels, with a spec or without.
  A classic gateway publishes no such family.

### Requests a gateway placed by itself

A gateway under a controller counts each request that its own engine placed in the controller's stead.

- `smg_policy_placed_without_controller_total{reason}` counts each attempt of such a request once, when the attempt's first leg goes out to a worker.
  An attempt none of whose legs goes out counts nothing, so a refused, queued or dropped selection adds nothing.

- A leg is the request itself, or for a pair its encoders, its prefill or its decode.
  A leg goes out when the gateway hands it to the transport, so a send that then fails to connect still counts.

- A fan-out that sends no prefill counts at its decode.
  A batch counts at its first sub-request that is sent past its own refusals.

- The reason is why the controller's answer did not place the request.
  A later selection of the same request, such as the one at the head of the prefill queue, carries the first one's reason.
  Behind a pick that lost its prefill slot, that reason is `no-target-held`.

- `reason` has nine values:

  | `reason` | When |
  |---|---|
  | `not-asked` | The gateway asks no controller about such a request, by the rule of its placing call. |
  | `no-session`, `late`, `no-credit`, `unsent` | The link failed the ask: no session, no answer in time, no credit, or a send that failed. |
  | `busy` | The controller answered `Busy` and left the request to the gateway. |
  | `in-flight` | An ask under the same request id was still out. |
  | `past-deadline` | The answer came past its dispatch deadline. |
  | `no-target-held` | The gateway could send to none of the answer's workers. |

- `no-target-held` rises with a healthy controller too.
  A pair whose picked prefill has no free slot at the gateway gives the pick up, and the gateway places the pair itself.
  So it rises with prefill queueing.

- A pair whose prefills are all full counts when it is sent from the head of the prefill queue.
  A pair that the queue refuses, or that times out in it, counts nothing.

- A request that the controller placed, or that was refused, counts nothing.
  A pair's decode asked again counts nothing: with no answer the decode that the controller first picked is sent.

- Routes that never ask count nothing, such as the pair router's health probe and its token count.

- A row shows from its first count, and the family from the first row.
  A gateway that asks no controller, and a classic gateway, never write it.

- A retried request asks its controller again at each attempt, on HTTP and gRPC routes alike.
  So each attempt that the gateway places by itself and sends counts again.
