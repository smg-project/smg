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

Once every request has ended, the gateway books no request on a worker and holds no ticket.

| Gauge | What it counts | Must be shown |
| --- | --- | --- |
| `smg_worker_requests_active{worker}` | The requests the gateway placed on a worker that have not ended. | A row for each listed worker that has counted a request of the gateway, read just before the page. A removed worker's series is retired on removal. |
| `smg_policy_admission_held{admission}` | The tickets an admission holds now. | A row for each admission that a binding in the cell's last applied spec names and whose scheduler is `enforce`. An admission no binding names is off and shows none. |

A worker counts a request only after a gateway booked it, so its row is on that gateway's page read next.
With more than one gateway, each listed worker that counted a request of the gateways appears on at least one gateway's page, and every gateway's bookings and holds read 0.
Under a controller, the leader's holds read 0 as well.
A send that names a worker raises its count too, by as many of the send's requests as it counted.
Its row is due once its count passes those, so a request it refused hides no row.
Every row of both gauges reads 0.
The unit tests `a_hold_gauge_of_one_at_rest_is_one_finding` and `a_worker_is_booked_once_it_counts_a_request_of_the_gateway` trip it.

## Metrics add up

The gateway answers each request the script sent it once.
`smg_http_responses_total{path,status_code}` counts each request once: by its status once the answer has gone out in full, or as 499 when the client cut it first.
Its `path` is the route the request matched, such as `/v1/responses/{response_id}`, or `other`.
So the rule sums the rows of every route and status, apart from the routes the harness reads itself.
Those are `/workers`, `/workers/{worker_id}` and `/readiness`, and a send on one of them is not counted either.
A send that names a worker goes past the gateway and is not counted.
The rows of each gateway sum to the requests the script sent that gateway.
A placed request, one held then placed, one refused and one shed each count once.
The unit tests `answers_that_sum_to_one_less_than_the_sends_are_one_finding`, `an_answer_where_the_script_sent_nothing_is_a_finding` and `a_send_is_counted_under_whatever_label_its_route_takes` trip it.

The `smg_policy_admission_requests_total` family counts only the requests of a held band.
So it cannot sum to every request, and this rule does not read it.

## Decisions under a controller

A cell that declares `controller` expects its controller, not a gateway's own engine, to decide every request unless the cell explicitly expects a positive `smg_policy_placed_without_controller_total` on that gateway (the first gateway when `of` is omitted, every gateway under `of: each`, or the named gateway).
An exempt gateway is held to none of the three signals below, though its explain records are still read and an error reading them still fails the cell.
After the gateways come to rest, the harness checks the three signals on every other gateway of the bed:

- `smg_policy_placed_without_controller_total` must be zero across every `reason`.
- `smg_policy_sheds_total` on each gateway's own page must be zero (refusals decided by the controller count on the controller's page alone).
- When `spec.yaml` sets `explain.sample`, `GET /policy/explain/{id}` on each gateway must not hold a local decision for any request sent to that gateway.
  A hit on an ID that several requests to that gateway share fails too, since one record cannot be pinned to one request.
  `DECISION_NOT_KEPT` leaves a request unclassified, and any other refusal, such as `EXPLAIN_SAMPLE_OFF`, fails the cell.

The summary is written into `trace` in `seen.json`: `explained_locally` names the requests with a local decision, and `explained_ambiguous` names the shared IDs (prefixed with `<gateway>:` when the bed has more than one gateway).

## No rule reads a worker's peak

A load limit under an `enforce` scheduler holds a request only while no worker has room.
It caps no single worker.
An arrival passes while the admission is open, before its pick books a worker, so a burst can pass together.
The profile may also pick a worker over its limit while another has room.
So a worker may run past its limit under a gateway that works as designed, and no rule bounds its peak.

The gateway's `--max-concurrent-requests` counts the gateway's permits, not a worker's requests.
A client that cuts its request frees the permit at once, while the worker may still run the request.
A bound that only one cell keeps belongs in that cell's own `peak` expectation, which the harness does not run yet.
