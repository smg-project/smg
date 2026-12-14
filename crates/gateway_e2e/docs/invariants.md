# Rules checked after every cell

A cell checks what it expects. The rules below hold for every cell, whatever it expects.
The harness reads them once the script has ended and its open requests with it.
The script ends a request still open by cutting it, and the gateway ends it a moment later.
So the harness reads the page until no rule on it breaks, for 5 s at most.
What still breaks a rule then is the finding.
Each broken rule is one finding of the cell, and names the rule and its numbers.
A rule that cannot be read, such as a metric missing from the page, is a finding too.

The rules read the mock workers' own counts and the gateway's metrics page.
They keep no copy of worker state, and none waits for a load report.

## Nothing held at rest

Once every request has ended, the gateway books no request on a worker and holds no ticket.

| Gauge | What it counts | Must be shown |
| --- | --- | --- |
| `smg_worker_requests_active{worker}` | The requests the gateway placed on a worker that have not ended. | When a worker counted a request of the gateway. |
| `smg_policy_admission_held{admission}` | The tickets an admission holds now. | When an admission's scheduler is `enforce`. |

Every row of both gauges reads 0.
The unit test `a_hold_gauge_of_one_at_rest_is_one_finding` trips it.

## Metrics add up

The gateway answers each request the script sent it once.
`smg_http_responses_total{path,status_code}` counts each answer once it has gone out in full.
Its rows on the routes the script sent requests on sum to those requests, over every status.
A placed request, one held then placed, one refused and one shed each count once.
A send that names a worker goes past the gateway and is not counted.
The unit test `answers_that_sum_to_one_less_than_the_sends_are_one_finding` trips it.

The `smg_policy_admission_requests_total` family counts only the requests of a held band.
So it cannot sum to every request, and this rule does not read it.

## Peak under the limit

A worker runs at most as many requests at once as its load limit.
The limit is the smallest `single` load limit of the admission every binding names.
The admission's scheduler must be `enforce`.
A spec with a `count-only` scheduler, or a binding with no such admission, bounds no worker.
The mock worker counts its peak in flight, `peak_in_flight` on `GET /admin/ops/{worker}`.
The unit test `a_peak_of_three_under_a_limit_of_two_is_one_finding` trips it.

The suite does not read this rule yet.
The bed keeps each mock worker's admin address to itself.
A gRPC listener of the mock worker counts no peak.
