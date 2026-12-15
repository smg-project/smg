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
| `smg_worker_requests_active{worker}` | The requests the gateway placed on a worker that have not ended. | A row for each worker that counted a request of the gateway. |
| `smg_policy_admission_held{admission}` | The tickets an admission holds now. | A row for each admission that a binding names and whose scheduler is `enforce`. An admission no binding names is off and shows none. |

Every row of both gauges reads 0.
The unit test `a_hold_gauge_of_one_at_rest_is_one_finding` trips it.

## Metrics add up

The gateway answers each request the script sent it once.
`smg_http_responses_total{path,status_code}` counts each answer once it has gone out in full.
Its `path` is the route the request matched, such as `/v1/responses/{response_id}`, or `other`.
So the rule sums the rows of every route and status, apart from the routes the harness reads itself.
Those are `/workers` and `/readiness`, and a send on one of them is not counted either.
A send that names a worker goes past the gateway and is not counted.
The rows sum to the requests the script sent the gateway.
A placed request, one held then placed, one refused and one shed each count once.
The unit tests `answers_that_sum_to_one_less_than_the_sends_are_one_finding` and `a_send_is_counted_under_whatever_label_its_route_takes` trip it.

The `smg_policy_admission_requests_total` family counts only the requests of a held band.
So it cannot sum to every request, and this rule does not read it.

## Peak under the limit

A worker runs at most as many requests at once as the cap every request to it passes.
A cap is a `single` load limit whose one metric is `sent.in_flight`, the gateway's own requests in flight on the worker.
Each request weighs the metric's `multiplier`, so the cap is the limit over it.
A worker takes a request while it is under the limit, so the cap is rounded up.

The cap holds every request only under an `enforce` scheduler with a top queue, one with no `priority`.
A request of a band that no queue takes is placed at once, even at a full limit.
A queue with `can_preempt` puts a placed request out, whose place is let go before its worker sees the cut, so it gives no cap.
A request that no binding takes passes no admission, so one binding's `match` must set nothing but a `model` of `*`.
Each binding must name an admission with a cap, and the rule takes the largest of their smallest caps.

The mock worker counts its peak in flight, `peak_in_flight` on `GET /admin/ops/all`.
The rule reads it on each HTTP worker; a gRPC listener counts no peak.
A worker that a send reaches past the gateway is left out.

A cell that leaves requests open is not read, as the script cuts them at its end.
The gateway lets a cut request's place go before the worker sees the cut.
It may then place a held request beside the cut one, and the worker's peak would pass a cap the gateway kept.

The unit tests `a_peak_of_three_under_a_limit_of_two_is_one_finding` and `only_a_cap_that_holds_every_request_bounds_a_worker` trip it.
`a_cell_that_leaves_requests_open_is_not_read_for_a_peak` tests the cells it leaves out.
No cell caps a worker yet, so no cell reads this rule yet.
