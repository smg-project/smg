# Rules checked after every cell

A cell checks what it expects. The rules below hold for every cell, whatever it expects.
The harness reads them once the script has ended and its open requests with it.
The script ends a request still open by cutting it, and the gateway ends it a moment later.
So the harness reads the page until no rule on it breaks, for 5 s at most, the reads included.
What still breaks a rule then is the finding.
Each finding names its rule and its numbers: "nothing held at rest" gives one for each row that breaks it.
A rule that cannot be read, such as a metric missing from the page, is a finding too.

The rules read the mock workers' own counts and the gateway's metrics page.
They keep no copy of worker state, and none waits for a load report.

## Nothing held at rest

Once every request has ended, the gateway and controller hold no booking, ticket or clearable dispatch credit.

| Gauge | What it counts | Must be shown |
| --- | --- | --- |
| `smg_worker_requests_active{worker}` | The requests the gateway placed on a worker that have not ended. | A row for each listed worker that has counted a request of the gateway under its current registration, read just before the page. Removal (`leave` or `replace`) retires the earlier registration's series. None is asked for a worker with `provider`: a provider's router books nothing on it. |
| `smg_policy_admission_held{admission}` | The tickets an admission holds now. | A row for each admission that a binding in the cell's last applied spec names and that writes a `scheduler`, on the gateway and on the controller where one runs. An admission no binding names is off and shows none. |
| `smg_admission_inflight`, `smg_admission_queue_depth` | Legacy gateway concurrency permits and waiters. | Every row shown must read 0. |
| `smg_scheduler_inflight`, `smg_scheduler_queue_depth` | Priority-scheduler slots and waiters, sampled every 5 s. | When `--priority-scheduler-enabled` is set, a row for each class (`bulk`, `default`, `interactive`, `system`) must be shown and every row must read 0 after waiting 6 s past live drain (one sampler tick plus margin), with a 5 s settle margin. |
| `smg_pd_prefill_admission_inflight`, `smg_pd_prefill_admission_queued` | Disaggregated prefill admission slots and waiters. | Every row shown must read 0. |
| `smg_policy_admission_load_limit_use_ratio` | Dispatch-credit load limits whose metrics are all `sent.*` or `candidate.in_flight`. | Every row shown whose matching `smg_policy_admission_load_limit_workers` reads above 0 must read 0, on the gateway and controller. Limits whose first binding's primary profile for that role sets `sent_report_delay_ms` or `sent_ttl_ms` are skipped unless every metric is `candidate.in_flight`. |

A worker counts a request only after a gateway booked it, so its row is on that gateway's page read next.
With more than one gateway, each listed worker that counted a request of the gateways appears on at least one gateway's page, and every gateway's bookings and holds read 0.
When a gateway stops (`kill`, `restart` or `replace`), receipts actually delivered to the worker by that stopped process (since the worker's last `replace`) are credited only when its pre-kill page showed `smg_worker_requests_active` for that worker, so surviving gateways keep their booking requirements; receipts from before the worker's last `replace` are never credited, and unmatched receipts with ambiguous keys are credited when every candidate send (excluding direct sends to other workers, closed sends from before that `replace`, and open sends recorded in `open_ended` at or before the replacement process spawned) belongs to a stopped process whose pre-kill page showed the booking.
Under a controller, the leader's holds read 0 as well.
A send that names a worker raises its count too, by as many of the send's requests as it counted.
Its row is due once its count passes those, so a request it refused hides no row.
Every row of the gauges above reads 0.
The unit tests `a_hold_gauge_of_one_at_rest_is_one_finding`, `a_worker_is_booked_once_it_counts_a_request_of_the_gateway`, `gateway_admission_scheduler_and_prefill_bookings_nonzero_at_rest_are_findings`, `pure_sent_credit_nonzero_at_rest_is_a_finding_unless_delayed_or_stale`, `controller_holds_and_credits_nonzero_at_rest_are_findings`, `killing_one_gateway_keeps_surviving_gateways_worker_booking_required`, `failed_stopped_gateway_dispatch_does_not_mask_surviving_gateway_booking`, `stopped_gateway_grpc_receipts_with_repeated_request_id_are_credited`, `ambiguous_grpc_receipt_owned_solely_by_one_stopped_gateway_is_credited`, `http_echoed_id_for_unacceptable_raw_id_blocks_stopped_credit`, `ambiguous_grpc_receipts_across_distinct_stopped_processes_are_credited`, `open_untrimmed_http_request_id_blocks_cross_process_stopped_credit`, `trimmed_forwarded_http_header_blocks_stopped_credit_when_custom_header_rebound`, `open_untrimmed_grpc_request_id_blocks_stopped_credit`, `pre_replace_rebound_send_does_not_block_post_replace_stopped_credit`, `terminated_open_send_before_worker_replace_does_not_block_credit`, `in_flight_pre_replace_open_send_still_blocks_stopped_credit`, `retained_pre_replace_open_send_on_same_stopped_gateway_gets_booking_credit` and `direct_open_send_to_other_worker_does_not_block_stopped_credit` trip it.

## Rate limits

Admitted requests never exceed an enforced request-rate limit over any window.
The harness reads both the counter over the script's monotonic span and every sliding window `[sent_at, ended_at]` over routed non-open answers.
Because each request was charged between its own `sent_at` and `ended_at`, the observed span `ended_at - sent_at` is at least the true span between charges.

| Limit | Where observed | Window bound (`dt` seconds) |
| --- | --- | --- |
| Bound `admissions.<name>.rate_limits[i]` with `mode: enforce` and `requests_per_minute: R` | `smg_policy_admission_rate_limit_requests_total{admission,rate_limit,result=...}` (`passed`, `no-tenant`, and `past-bound` are required on both controller and gateways; controller at share 1, gateways at their share, where auto share requires a finite nonnegative integer `smg_policy_hosts`) and routed answers when every binding names the admission (on the controller when every gateway explicitly reports zero passed and uncounted requests, or on each gateway when the controller reports zero passed and uncounted requests). | `floor(max(bucket, 1) + rate * dt)` where `rate = R * share / 60` and `bucket = rate * burst_s` (60 s unwritten). Per-tenant counters are bounded by this cap times the distinct possible tenants across all gateway sends (including gateway-restated or generated request IDs when the trusted tenant header is `x-smg-request-id` or an inbound request-ID header); per-tenant windows group routed answers by the resolved tenant key when `no-tenant` and `past-bound` are zero. |
| Gateway `--max-concurrent-requests C` with `--rate-limit-tokens-per-second R` (both positive) | `smg_http_rate_limit_total{result="allowed"}` (required on each gateway with routed answers or non-held open sends under legacy admission) and routed answers. | `floor(C + R * dt)`. |

Where a script kills, freezes or restarts its controller, the script's order says who decided an answer.
A gateway decided by itself each answer sent while the controller stood killed or frozen: those answers are held on that gateway, whatever the controller's page reads.
Each process of the controller has a budget of its own, and the controller's page is its last process's alone, so its per-tenant counter is bounded by the tenants of the sends after its last `restart`.
Where every gateway reports zero, the answers sent under each process are held on that process.
Those of an earlier process are not held by tenant: no page is left to say that it counted every request.
Where a gateway process reports zero passed and uncounted requests, answers sent through it under a controller are held on the controller process they were sent under; only answers sent under a controller through a gateway process that passed requests of its own are held on neither.
Where a script kills, restarts or replaces a gateway, both gateway token-bucket checks and gateway-local policy fallback checks partition routed windows, counter requirements and monotonic refill durations by gateway process lifetime, reading earlier lifetimes from each process's pre-kill page (timestamped immediately after scraping, before pre-kill explain lookups) and the last lifetime from the final page; implicit `Host` tenants stay distinct across `replace` (new port) and unchanged across `restart` (same port).
Token-only limits are not checked by a universal window cap: output tokens settle at response end, and HTTP input estimates true up at response end, so concurrent requests can legitimately overshoot and leave debt.
A tenant that the limit's `tenants` gives a `requests_per_minute` of its own is held to that number in its window, and the counter's cap takes the largest such number for each tenant.
A caller that states no trusted tenant is grouped under the gateway's key for its address, `ip:127.0.0.1`, so an entry under that key holds it.
The unit tests `a_named_tenant_is_held_to_its_own_requests_a_minute` and `a_caller_with_no_trusted_tenant_is_held_by_the_gateways_key_for_its_address` trip that.
Across accepted live `spec` edits, the harness captures gateway metrics before and after each edit (taking a fresh post-apply scrape at the same generation so admission counters match the new spec) and checks policy counter deltas and routed windows per interval against the spec in force for that interval. Retained limits (same admission, index, scope and plain/by-kind slot) must not decrease counters across an edit, and unchanged retained limits also keep cumulative counter and sliding-window checks across contiguous edits, while standalone request-ID restatement follows the startup spec and `--rate-limit-tokens-per-second` stays checked over the full run.
The unit tests `policy_rate_limit_metric_over_window_and_missing_series_are_findings`, `policy_rate_limit_burst_inside_long_run_trips_sliding_window`, `per_tenant_rate_limit_sliding_window_isolates_tenants_and_respects_uncounted`, `gateway_token_rate_limit_metric_and_sliding_window_catch_excess`, `live_spec_edit_checks_rate_limits_per_interval`, `unchanged_retained_rate_limit_across_spec_edit_preserves_cumulative_checks`, `a_restarted_controllers_page_does_not_put_earlier_admissions_on_a_gateway`, `a_controllers_answers_are_held_on_the_process_that_ran_when_they_were_sent`, `a_gateways_answers_under_a_frozen_controller_are_held_on_the_gateway`, `a_restarted_gateway_partitions_gateway_rate_limit_windows_and_counters`, `stopped_gateway_rate_limit_uses_its_own_lifetime_duration`, `stopped_gateway_rate_limit_uses_scrape_timestamp_without_post_scrape_refill`, `gateway_kill_timestamps_metrics_before_pre_kill_explain_lookups`, `a_restarted_gateway_partitions_policy_rate_limit_fallback_windows`, `controller_burst_is_checked_for_gateway_lifetimes_with_zero_local_admissions`, `restarted_gateway_and_stopped_policy_lifetimes_use_own_windows`, `implicit_host_tenant_splits_across_replace_and_keeps_same_across_restart` and `restarted_controller_tenant_count_excludes_pre_restart_host_generations` trip it.

## Metrics add up

The gateway answers each request the script sent it once.
`smg_http_responses_total{path,status_code}` counts each request once: by its status once the answer has gone out in full, or as 499 when the client cut it first.
Its `path` is the route the request matched, such as `/v1/responses/{response_id}`, or `other`.
So the rule sums the rows of every route and status, apart from the routes the harness reads itself.
Those are `/workers`, `/workers/{worker_id}` and `/readiness`, and a send on one of them is not counted either.
A send that names a worker goes past the gateway and is not counted.
The rows of each gateway sum to the requests the script sent that gateway since its last start (`restart` or `replace`).
A placed request, one held then placed, one refused and one shed each count once.
The unit tests `answers_that_sum_to_one_less_than_the_sends_are_one_finding`, `an_answer_where_the_script_sent_nothing_is_a_finding` and `a_send_is_counted_under_whatever_label_its_route_takes` trip it.

The `smg_policy_admission_requests_total` family counts only the requests of a held band.
So it cannot sum to every request, and this rule does not read it.

## Decisions under a controller

A cell that declares `controller` expects its controller, not a gateway's own engine, to decide every request, apart from the counts the cell states.
A cell states a count with a `metric` entry of `expect` that reads the series on that gateway: the first gateway when `of` is omitted, every gateway under `of: each`, or the named gateway.
The entry states the rows that carry its labels, and an entry of no label states every row of the series.
The entry holds the value of the rows it states, and the rule holds every other row, so a gateway that decides alone for a reason the cell did not name still fails the cell.
An entry that names `until` states what its rows reached by that mark, or only what they gained from `since` when it expects `rose` alone.
An entry with `since` and `rose` alone, and no `until`, states what its rows gained from `since` on.
The rule holds whatever the rows gained outside those spans.
After the gateways come to rest, the harness checks three signals on every gateway of the bed (plus each stopped gateway's pre-kill metrics page and sampled explain records captured before `SIGKILL`, which must carry `smg_policy_spec_generation` and are exempted only by expectations whose `until` mark falls within that stopped process's lifetime, never by final-only expectations):

- `smg_policy_placed_without_controller_total` must be zero under every `reason` that the cell states no count of.
- `smg_policy_sheds_total` on each gateway's own page must be zero in every row that the cell states no count of (refusals decided by the controller count on the controller's page alone).
- When `spec.yaml` sets `explain.sample`, `GET /policy/explain/{id}` on each gateway must not hold a local decision for any request sent to that gateway, unless that request's send falls inside a positive `smg_policy_placed_without_controller_total` expectation there (positive `is`, `min`, or `rose` exact/`min`).
  The records are read either way, and an error reading them still fails the cell.
  A hit on an ID that several requests to that gateway share always fails, since one record cannot be pinned to one request.
  `DECISION_NOT_KEPT` leaves a request unclassified, and any other refusal, such as `EXPLAIN_SAMPLE_OFF`, fails the cell.

The summary is written into `trace` in `seen.json`: `explained_locally` names the requests with a local decision, and `explained_ambiguous` names the shared IDs (prefixed with `<gateway>:` when the bed has more than one gateway).
The unit tests `a_restarted_gateway_preserves_prior_local_decision_evidence`, `a_restarted_gateway_preserves_prior_explain_records`, `final_process_metric_expectation_does_not_hide_pre_restart_local_decisions` and `marked_pre_restart_expectation_exempts_only_its_stopped_process` cover stopped gateway processes.

## No rule reads a worker's peak

A load limit under a scheduler holds a request only while no worker has room.
It caps no single worker.
An arrival passes while the admission is open, before its pick books a worker, so a burst can pass together.
The profile may also pick a worker over its limit while another has room.
So a worker may run past its limit under a gateway that works as designed, and no rule bounds its peak.

The gateway's `--max-concurrent-requests` counts the gateway's permits, not a worker's requests.
A client that cuts its request frees the permit at once, while the worker may still run the request.
A bound that only one cell keeps belongs in that cell's own `peak` expectation, which the harness does not run yet.
