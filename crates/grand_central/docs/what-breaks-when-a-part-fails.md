# What breaks when a part fails

This page is for an operator planning for outages.
For each part that can fail, it says what happens to requests, and what to do.
Read [Run the service](service.md) first for the controller's parts.

## At a glance

| What fails | What happens to requests | What to do |
|---|---|---|
| The controller does not answer in 5 ms | Each gateway decides by itself, under the spec the controller last sent it. | Nothing at once; on each gateway watch the share of `smg_worker_selection_total` under `policy="controller"`, and alarm on the controller's `/readiness`. |
| The controller does not answer a low-priority request that waits for busy workers | The request keeps waiting at its gateway, which asks the controller again while the wait lasts; for workers reached over gRPC, unanswered asks end the request after `--queue-timeout-secs` in all. | For those workers, keep `queue_timeout_ms`, and each band's own under `bands`, under `--queue-timeout-secs`, 60 seconds by default: [A held request](#a-held-request) has the rules. |
| The controller restarts | Gateways decide most requests by themselves until its worker list is proven: while it is down, then up to 120 seconds; the first to reach it can get 503. | Register again each worker that a call registered; discovered workers return by themselves. With a standby that copies the worker list, a restart becomes a change of leader. |
| The leader changes | A standby controller takes over, and restores the requests in flight and sticky sessions that each gateway tells it. | Run a second controller as a standby on the same lease (`--lease-file` or `--lease-name`). Have it copy the leader's worker list: [The leader changes](#the-leader-changes) has the rules. |
| A gateway's stream of decisions ends | The gateway decides each unanswered request by itself; a held request asks again. | Nothing: a pick that the gateway never read leaves its worker after 5 seconds. |
| A gateway stops | After 5 seconds the controller frees workers chosen for unsent requests; a crashed gateway's requests in flight stay counted 10 to 20 seconds, or until it restarts under its name. | Shut gateways down gracefully, so that requests in flight finish first. |
| A worker fails | The controller's circuit breaker for that worker opens, and the `healthy` filter keeps it out. | Fix the worker; the controller tries it again after 30 seconds. |
| Every worker is filtered out | A `single` binding tries again, and lets in workers that are over their load thresholds. | Set the binding's `overload.shed_when_all_vetoed` to refuse instead. |
| The load reports stop | With `view.max_report_age_ms` set, each load stage treats a worker whose report is older as unreported ([Old reports](route-by-load.md#old-reports)); without it, the last report counts at any age. | Set `view.max_report_age_ms`. |
| The load reports stop, under an admission | An admission in `enforce` makes its low-priority requests wait once no worker has a fresh report. | Alarm when `smg_policy_admission_load_limit_workers` reads 0 while `smg_policy_admission_load_limit_use_ratio` reads 1: the controller's series, where there is one. |
| A plugin fails | Its stage keeps its workers, or refuses the request, as the plugin's `failure` setting says. | Choose `open` or `closed` for each plugin. |
| A new spec is refused | The old spec keeps running; a gateway that is starting does not start. | Read the refusal's field path, and fix it. |

The sections below give each row's rules.

## The controller does not answer

- A gateway waits 5 ms for an answer.
- With no answer in time, its own copy of Grand Central decides, over the worker list it follows.
- The same happens with no link to the controller, and where an answer gives no worker the gateway can send to.
- It decides under the spec the controller last sent it.
- Before the first one arrives, it runs the spec that its own flags imply.
- A request it decides by itself still tells the controller how it ended, while the link is open.
- Each gateway then counts rate limits by itself, and may spend only its `share` of each budget.
- `share` is 1 by default: each gateway then hands out a whole budget, so set it to one over the number of gateways.
- An answer `Busy` means the same: decide this one yourself.
- `smg_grand_central_decide_busy_total` counts the controller's `Busy` answers, and `smg_grand_central_decide_budget_outlasted_total` the decisions it dropped because too little time was left.
- A controller that is down writes neither: its `/readiness` no longer answers 200.
- On a gateway, `smg_worker_selection_total` counts a request that the controller placed under `policy="controller"`, and a request the gateway decided by itself under another name.
- A low-priority request that waits for busy workers, or would wait, is not decided this way, even on `Busy`: [A held request](#a-held-request) has its rules.

## The controller restarts

- A restarted controller remembers none of the workers it had before the restart.
- A controller built with discovery finds its workers by itself, and registers each of them again.
- It registers a worker once it has dialed it, so one that is still starting returns later: [What a pass writes](service.md#what-a-pass-writes) has the waits.
- A worker that a `RegisterWorker` call registered is gone until a caller registers it again: [Give the controller its workers](run-as-a-service.md#2-give-the-controller-its-workers) has the call.
- Each gateway keeps the worker list it had, and decides its requests by itself while it has no link to the controller.
- When it connects again, it asks the controller for the changes to that list.
- From the first such ask, the controller answers every request `Busy` until its new list is proven, so each gateway still decides by itself.
- A [held request](#a-held-request) is not decided that way: it keeps waiting, and its gateway asks the controller again.
- With no lease flag, the restarted controller reads that ask as a new arrival: the request keeps no place from before the restart.
- A controller on a lease file or a named `Lease` leads again as a new leader does.
- It first waits out its earlier run's lease, `--lease-duration-ms`, unless that run gave the lease up at its shutdown.
- It keeps the number of a ticket that its earlier run issued, so that request keeps its place among the held requests that have asked.
- A request that reaches the controller before the first ask for the list's changes is decided over the workers registered again by then.
- With no worker registered yet for its model, the controller refuses that request, and the gateway answers 503 with the code `no_available_workers` and a `Retry-After` header.
- A standby that copies the worker list avoids these refusals: [The leader changes](#the-leader-changes) has its rules.
- Without such a standby no setting avoids them: a client retries after the `Retry-After` header.
- The list is proven once it has a worker, and no worker still waits for its health probes.
- It must also have gone 5 seconds with no change to a worker or a status.
- It also counts as proven 120 seconds after the controller becomes the leader.
- Once the list is proven, the controller decides again, and tells each gateway to read the new list from its start.
- The controller's log says so in one line, and no series does: `the list of workers is proven: a held watch is told to start again`.
- `smg_grand_central_state` reads `leader` before that, and `smg_grand_central_decide_busy_total` rises under `reason="unspecified"` while the controller decides nothing.
- A `Busy` of that reason for another cause counts in `smg_grand_central_decide_no_decision_total` too, and one for an unproven list does not.
- Each gateway asks for that list at once.
- Until it has read that list, the controller's pick for a request names a worker that the gateway does not know.
- The gateway drops such a pick, and decides that request by itself.
- Its `smg_worker_selection_total` then counts that request under another name than `policy="controller"`.
- A [held request](#a-held-request) whose turn comes in that time loses its place: the pick ends its ticket, and the gateway decides it by itself.
- Where the gateway's own engine would still hold it, it waits on a ticket of the gateway's own, and asks again as a new arrival.
- After the restart, the controller restores the requests in flight that a controller had placed, on the workers registered again by then.
- A request whose worker is not registered again by then is not restored.
- No count of requests in flight reads it, and its end reaches no circuit breaker.
- The requests that a gateway decided by itself are not restored: the controller keeps no count of them, before or after.
- Under a spec with a sessions rule, it restores session pins too: the worker on which a controller last placed each sticky session's key.
- The controller's log line `a gateway is welcomed` counts what each gateway listed and what was restored: [The leader changes](#the-leader-changes) has its fields.
- A restarted controller's rate-limit counters start full, its circuit breakers closed and its failed-probe counts at nothing; its kept decision records are gone.
- So a tenant can spend three budgets in that minute: the old run's, the gateways' own by `share`, and the new run's.

## The leader changes

- Controllers that run together share one lease: a file, or a named Kubernetes `Lease`.
- The controller that holds the lease leads; the others are standbys, and one of them takes over when the leader fails.
- When the leader fails, a standby takes the lease once it has seen it stand unrenewed for `--lease-duration-ms`, 3 seconds by default.
- A leader that shuts down gives the lease up, and a standby takes it at its next look, every `--lease-renew-period-ms`, 1 second by default.
- A standby copies its leader's worker list only where `--identity-as-told` lists `replication` and the controllers start without `--tls-cert`.
- So under TLS no standby copies it: each replica writes `this replica follows no leader` in its log at its start, with the reason.
- `smg_grand_central_replication_synced` reads 1 on a standby that holds its leader's list; where standbys copy it, alarm on a standby that reads 0, as [What to alert on](watch-it.md#what-to-alert-on) says.
- [Run more than one controller](run-as-a-service.md#6-run-more-than-one-controller) has the setup.
- Such a standby keeps the worker list and each worker's status: its list counts as proven at once, and a worker that a `RegisterWorker` call registered stays.
- A standby that copied nothing takes over with no worker, as a restarted controller does.
- Once a standby leads, it applies its own spec file: give every replica the same file, or the spec changes with the leader.
- The leader keeps its requests in flight in memory, and no standby keeps a copy of them.
- So each gateway tells the new leader the requests in flight that a controller placed, and its session pins.
- It sends them in a series of messages, right after it connects.
- Each message must come within 5 seconds of the one before, and all of them within 30 seconds.
- A gateway that misses either bound has its session ended, and its next session sends the lists again.
- The new leader restores the listed requests and session pins whose workers it knows; it restores a pin only under a spec with a sessions rule.
- A listed request whose worker it does not know is not restored, as [after a restart](#the-controller-restarts).
- For each gateway, the new leader writes one log line, `a gateway is welcomed`: its fields `leases_restored` and `pins_restored` count what it restored.
- Its fields `leases` and `pins` count what the gateway listed, and no series counts either.
- Each gateway also asks the new leader once for each [held request](#a-held-request), with its ticket.
- The new leader keeps the number of a ticket that an older leader issued, so that request keeps its place among the held requests that have asked.
- Under a new leader that copied no worker list, a held request can still lose its place, as [after a restart](#the-controller-restarts).

What a new leader does not keep:

| What | What happens |
|---|---|
| Rate-limit counters | Each starts full, or as this controller last left it. A tenant can spend three budgets in that minute: the old leader's, the gateways' own by `share`, the new leader's. |
| Circuit breakers | Each starts closed; a worker the old leader held back is tried again. |
| Failed-probe counts | They start from nothing. |
| Kept decision records | They can no longer be read. |
| The place of a [held request](#a-held-request) whose gateway has not asked yet | Until its gateway asks, another request can go ahead of it when the workers are no longer too busy: a new arrival, or a held request that asked first. |
| A held request's ticket at a full hold | New arrivals can fill the hold before its gateway asks: the request, if it would still wait, then gets 429 with the code `policy_hold_full`. |
| A pair's [second pick](prefill-decode-and-encode.md#pick-the-decode-after-the-prefill), for a pair in flight | Not made: the new leader does not know the prefill worker's registration as the first pick read it, so the route uses the decode from the first answer. |

A pin that a gateway no longer keeps is not restored: that session is placed anew at its next request.

## A gateway's stream ends

- A pick is the controller's choice of a worker for one request.
- When a gateway's stream of decisions ends, the controller drops every pick it had not yet sent on that stream.
- The gateway decides each unanswered request by itself.
- A [held request](#a-held-request) asks the controller again instead, and that ask is marked `again`.
- The controller ends the earlier pick of a request asked again, if the request was not sent yet, and decides it anew.
- A pick that the gateway never read, and never asked about again, is dropped after 5 seconds.
- `smg_grand_central_decide_asked_again_total` counts the asks marked `again`, and `smg_grand_central_decide_answers_dropped_total` counts answers no stream took.

A request sent twice without the mark counts as two requests.

## A gateway stops

- A gateway reports to its controller each request that it sends to a worker, on its `Session` call: one stream of reports, separate from its streams of decisions.
- The controller drops a pick when no such report comes within 5 seconds.
- At shutdown, a gateway stays connected to its controller until its requests in flight have reported their ends.
- At its shutdown, each [held request](#a-held-request) that waits at the gateway gets 503 with the code `server_shutting_down`.
- A gateway that crashes reports no ends, so the controller still counts its requests in flight on their workers.
- It stops counting them 10 seconds after that stream of reports ended, unless the gateway connects again within that time.
- A gateway process that starts again under its name within that time holds no request: at its first connection the controller stops counting them at once.
- That time can run to 20 seconds where the controller has not yet closed an earlier stream of reports from that gateway, and starts anew when the leader changes.
- It then also drops that gateway's held requests, and forgets which workers the gateway's own breakers shut out.

## A held request

An [admission](policy-spec.md#admissions) is a named part of a spec that can make requests wait.
In `enforce` mode it puts low-priority requests in a queue, called a hold, while the workers are too busy.

Each request has a priority band, a number for its priority class: 200, 100, 0 or -100.
The `x-smg-priority` header names the class, up to the highest class that the gateway's settings allow the tenant (`max_class`).
A request with no such header is in band 0, and by default a hold covers the bands below 0.
A held request has a ticket, its place in the hold, and waits until its turn comes or its wait runs out: `queue_timeout_ms`, or its band's own under `bands`.

A gateway holds requests only while its priority scheduler is off.
That scheduler is the gateway's own queue by priority, turned on with `--priority-scheduler-enabled`; with it on, the gateway refuses a spec in `enforce`.
Under a controller, the controller keeps the hold, and each held request waits at its gateway.
The controller tells the gateway when a request's turn has come, and the gateway then asks again.

| What happens | What the gateway does |
|---|---|
| The controller does not answer in time, or is not connected, for a request that has a ticket | The request keeps its ticket, and the gateway asks again while the ticket's wait lasts. |
| The controller does not answer in time, or is not connected, for a new request in a band that the gateway's own spec covers by a hold | The request waits on the gateway's own ticket, which keeps an ask that is out. The gateway asks again where none left, or that ask ends with nothing decided. |
| The controller answers `Busy` | The gateway keeps a held request waiting, and asks again. |
| Asking again would not help: for example, the controller's version cannot read a part of the request, or the gateway cannot read the controller's answer | It drops the ticket, and decides the request by itself. |
| The ticket's wait runs out | The request gets 429 with the code `policy_hold_timeout`, and a `Retry-After` header. |
| The hold is full, or holds as many requests of a band as its entry of `bands` allows | The next request that would wait, or that band's next, gets 429 with the code `policy_hold_full`. |

- For a request that has a ticket, the gateway waits for the controller's answer as long as the ticket's wait has left, not 5 ms.
- Where the gateway reaches its workers over gRPC, `--queue-timeout-secs` also bounds the request's whole wait for a worker: 60 seconds by default, counted from the request queue's permit.
- All of the request's asks share that bound: past it with no worker, the request gets 503 with the code `selection_queue_timeout`.
  The time on a ticket between two asks does not count toward it.
- A `queue_timeout_ms` under that bound avoids it, where each band's own wait is under it too: an ask waits no longer than its ticket has left.
- A pick that comes more than 5 seconds after its ask is not used, and the gateway's own engine decides that request.
- The admission's `queue_size` is the most requests that its hold keeps.
- Under a controller, that number counts the held requests of all its gateways together.
- Each gateway also counts the requests that wait on tickets of its own, separately and up to the same number: its `smg_policy_admission_held` can read up to twice `queue_size`.
- Each of those gateways also holds at most one request fewer than its own `--max-concurrent-requests`, and refuses the next as at a full hold.

## A worker fails

The controller keeps a circuit breaker for each worker:

| Event | What happens |
|---|---|
| Five failures in a row, each within 60 seconds of the one before | The breaker opens for 30 seconds. |
| After the 30 seconds | The breaker is on trial: every request passes. |
| Two successes in a row while it is on trial | The breaker closes. |
| One failure while it is on trial | It opens again. |

- A failure is a status that the worker's retry settings name: 408, 500, 502, 503 or 504 by default.
- A 429, a failed connect and a cancel record nothing.
- On one connection to the controller, the failed ends of requests that a gateway decided by itself cannot alone open a breaker.
- At least one of the five must come from a request the controller placed, from another gateway, or from an earlier connection of that gateway.
- A gateway's own failures are counted for each connection: one that connects again counts from nothing, and so can open a breaker by itself.
- An open breaker keeps a worker out only under a filter that reads it, such as `healthy`.
- Each gateway keeps a separate breaker of its own for each worker, set by its `--cb-failure-threshold` and `--cb-timeout-duration-secs` flags.
- With neither flag set, 10 failures in a row open that breaker for 60 seconds.
- A gateway whose own breaker shuts a worker out tells the controller, if it has another worker to use.
- The controller then stops naming that worker to that gateway while its breaker is open, and answers other gateways as before.

## Every worker is filtered out

The overload check keeps out a worker that is over its load thresholds.
When a `single` binding's filters leave no worker, the decision tries again:

1. With the overload check lifted.
2. Then also with liveness doubts lifted: workers that seem unreachable or stuck are tried too.

- A pair goes through both steps, on its prefill side and on its decode side, whether the controller or a gateway decides it.
- Encode workers, which turn an image or other media item into input for a prefill, get the first step only.

Workers that are draining (being taken out of service), not ready, or behind an open breaker stay out.
With `overload.shed_when_all_vetoed: true` on the binding, the overload check stays, and only liveness doubts are lifted.
A refusal says which stage or check removed the last worker.

## The load reports stop

- A report older than `view.max_report_age_ms` no longer counts.
- These stages then do what they do with no report, such as counting requests in flight.
- They are `least-load`, `resident-work`, `least-cost`, `has-room` where the spec gives it a rule, and the load gates of `prefix-affinity` and `warmup-slice`.
- An admission watches load limits: each sums the load of one pool of workers against a ceiling.
- A load limit leaves out each worker with no fresh report.
- Where no worker is left, the admission's low-priority requests wait, up to their longest wait.
- `smg_policy_admission_load_limit_workers` then reads 0 for that load limit.
- The age limit does not reach the overload check: its verdicts can still rest on older reports.

Without `view.max_report_age_ms`, a report counts at any age.
The validator refuses a spec whose load limit reads a load report with no such limit.

## A plugin fails

This section is for a program that embeds Grand Central: neither the gateway nor the controller loads a plugin yet.
A [plugin](policy-spec.md#plugins)'s `failure` setting says what its stage does when the plugin cannot answer:

| Stage | `open` (the default) | `closed` |
|---|---|---|
| Filter | Keeps its workers. | Keeps no worker, and the request is refused under the plugin's name. |
| Scorer | Scores flat. | Refused by the validator. |
| Picker | The combined scores rank the workers. | Names none, and the request is refused. |

A shadow profile decides each request too, but only the live profile's decision serves it.
A plugin named in a live profile and in a shadow profile has one breaker, so the shadow's failures count on it too.

## A new spec is refused

| Where | What happens |
|---|---|
| The gateway's start | The gateway does not start, and says which field is wrong. |
| The controller's spec file (`--spec-file`), read again | The running spec stays; the refusal is logged and counted. |
| A spec applied by a call (`ApplyPolicySpec`) | The running spec stays; the answer names the first issue, with its field path where it has one. |
| A spec the controller sends to a gateway | That gateway keeps its old spec, while the controller decides under the new one. |
