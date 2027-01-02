# What breaks when a part fails

This page is for an operator planning for outages.
For each part that can fail, it says what happens to requests, and what to do.

Grand Central is the part of the SMG gateway that chooses a worker for each request.
A *worker* is one model server that can answer requests, and a *spec* is the document that sets Grand Central's rules.
A *controller* is Grand Central run as a standalone service: the `smg-grand-central` program, which gateways ask for decisions.
[Run the service](service.md) describes the controller's parts, and [the glossary](glossary.md) lists the words that these pages use.

Most rows of this page are about gateways under a controller.
A gateway can also run Grand Central by itself, with no controller: [With no controller](#with-no-controller) says which rows apply to it.

## At a glance

| What fails | What happens to requests | What to do |
|---|---|---|
| The controller does not answer in time | The gateway places an unqueued request itself under its current spec. A later decode keeps the first pick. | Watch `smg_policy_placed_without_controller_total{reason="late"}` on each gateway and alert on the controller's `/readiness`. |
| The controller does not answer a [held request](#a-held-request): a low-priority request that waits in a queue, a *hold*, while the workers are busy | The request keeps waiting at its gateway, which asks again while the wait lasts. For workers reached over gRPC, the request ends once its asks have taken `--queue-timeout-secs` together. | For those workers, keep the hold's longest waits (each queue's `timeout_ms`) under `--queue-timeout-secs`, 60 seconds by default: [A held request](#a-held-request) has the rules. |
| The controller restarts | Gateways decide most requests themselves while it is down, then until its new worker list is [proven](#the-controller-restarts): at most 120 seconds. A held request waits instead, within its own wait. | Repeat each `RegisterWorker` call. Discovered workers return on their own. A second controller that copies the worker list makes a restart a change of leader. |
| The leader changes | A *standby*, a second controller, takes over. It restores what each gateway tells it: requests in flight, and the worker of each sticky session (requests kept on one worker). | Run a second controller on the same *lease*, the lock a leader holds (`--lease-file` or `--lease-name`). Have it [copy the leader's worker list](#the-leader-changes). |
| A gateway's stream of decisions ends | On such a stream the gateway asks, and the controller answers. The gateway decides each unanswered request by itself; a held request asks again. | Nothing: a worker that the controller chose in an answer the gateway never read is freed after 5 seconds. |
| A gateway stops | After 5 seconds the controller frees workers chosen for unsent requests; a crashed gateway's requests in flight stay counted 10 to 20 seconds, or until it restarts under its name. | Shut gateways down gracefully, so that requests in flight finish first. |
| A gateway's host goes silent: it loses power or its network, and closes nothing | Within 10 seconds the controller's ping goes unanswered, and it ends the gateway's session. From there the gateway counts as [stopped](#a-gateway-stops). | Nothing. |
| A worker fails | After ten failures in a row, the controller's *circuit breaker* for that worker opens. The spec's `healthy` filter, a *stage* of a decision that removes workers, then keeps it out. | Fix the worker; the controller tries it again after 60 seconds. |
| Every worker is filtered out | The decision tries again: first it also lets in overloaded workers, then also workers that seem unreachable or stuck. | To keep overloaded workers out, set `overload.shed_when_all_vetoed` on the *binding*, the spec's rule for those requests: a request with no other worker is then refused. |
| The load reports stop | Each stage that reads a worker's load reads the latest report the worker holds, at any age ([Old reports](route-by-load.md#old-reports)). | Watch `smg_grand_central_load_poll_failures_total` and `smg_grand_central_load_scrape_failures_total` on the controller. |
| The load reports stop, under an admission | A load limit keeps reading the worker's last record at any age. Only limits that also count sends can hold requests for queue capacity. | Watch `smg_policy_admission_load_limit_workers` alongside `smg_policy_admission_load_limit_use_ratio` on the controller, or on the gateway when it runs alone. |
| A plugin fails | Only a program that embeds Grand Central loads a plugin: no gateway or controller does yet. The plugin's stage keeps its workers or refuses the request, by its `failure` setting. | Choose `open` or `closed` for each plugin. |
| A new spec is refused | The old spec keeps running; a gateway that is starting does not start. | Read the refusal's field path, and fix it. |

The sections below give each row's rules.

## With no controller

A gateway that runs Grand Central by itself decides every request, and has no controller.
[Run Grand Central inside the gateway](run-in-the-gateway.md) has that setup.
This table says what each section of this page means for such a gateway:

| Section | With no controller |
|---|---|
| [The controller does not answer](#the-controller-does-not-answer), [The controller restarts](#the-controller-restarts), [The leader changes](#the-leader-changes), [A gateway's stream ends](#a-gateways-stream-ends) | No row applies. |
| [A gateway stops](#a-gateway-stops) | One row applies: at its shutdown, the gateway refuses each request that still waits in its hold. |
| [A held request](#a-held-request) | The gateway keeps the hold itself, so its rows about a controller do not apply. The two 429 answers do: [Hold low-priority requests under pressure](hold-low-priority-requests.md) has the rest. |
| [A worker fails](#a-worker-fails) | The gateway's own circuit breaker applies, and `healthy` reads it. The controller's breaker does not. |
| [Every worker is filtered out](#every-worker-is-filtered-out) | The section applies. |
| [The load reports stop](#the-load-reports-stop) | The section applies. |
| [A plugin fails](#a-plugin-fails) | The section applies to a program that embeds Grand Central, and to no gateway. |
| [A new spec is refused](#a-new-spec-is-refused) | Two rows apply: the gateway's start, and the gateway's spec file, read again. |

## The controller does not answer

- A gateway waits up to 5 ms for an answer by default.
  Set `--grand-central-answer-wait-ms` to choose a wait from 1 to 50 ms.
- With no answer in time, the gateway's own copy of Grand Central, its *own engine*, decides, over the worker list it follows.
- The same happens while the gateway has no link to the controller.
- It also happens where an answer gives only workers that the gateway cannot send to: ones its own [circuit breaker](#a-worker-fails) shuts out, or ones it does not know yet.
- It decides under the spec the controller last sent it.
- Before the first one arrives, it runs the spec that its own flags imply.
- A gateway is not ready until its first worker list arrives from the controller, so a gateway started during an outage adds no capacity.
- A gateway under a controller polls no worker's load, so its own engine decides with no load report.
- The stages that read a worker's load then do what they do with no report: [The load reports stop](#the-load-reports-stop) names them.
- Such a gateway polls no load and runs no health check.
- A worker's status there is the one that the controller's list last told.
- While the link stands (timeout, `Busy`, no credit or an unheld target), local fallback also uses the controller's published overload verdicts, subject to the pushed spec's role-scoped overload switch.
- When the link ends, the gateway clears those copied overload flags so workers are not left shed through a controller outage.
  It restores them once the next session's watch sends an event, a snapshot, or a caught-up resume (`x-smg-watch-caught-up`; older controllers omit that header).
- So while the gateway has no link to the controller, only its own [circuit breaker](#a-worker-fails) can shut out a worker that starts to fail.
- A request it decides by itself still tells the controller how it ended, while the link is open.
- A spec can set rate limits: each allows a *budget* of requests or tokens, for each *tenant* (the caller that a request belongs to) or for all together.
- A budget refills evenly, the whole amount in a minute.
- For the requests it decides by itself, each gateway counts those limits by itself, and may hand out only its `share` of each budget.
- `share` is a field of the spec's admission, `admissions.NAME.share`, and `auto` by default: under a controller each gateway divides each budget by the controller's count of gateways.
- Until a gateway's first count is in force, `auto` in a spec the controller sent reads as a share of 0.
  The gateway then reads not ready, and a rate limit has room for no request: where it refuses one, the retry hint is one second.
- While the controller is unreachable, the gateway keeps the last count.
- A controller whose build states no count leaves the gateway the whole of each budget, as one gateway alone.
  So does one that left ahead of its first count, once the gateway has had no link to a controller for 10 seconds.
- Set `share` to a number to fix the part: [Several gateways](rate-limit-tenants.md#several-gateways) has the rule.
- An answer `Busy` means the same: decide this one yourself.
- `smg_grand_central_decide_busy_total` counts the controller's `Busy` answers, and `smg_grand_central_decide_budget_outlasted_total` the decisions it dropped because too little time was left.
- A controller that is down raises neither counter: its `/readiness` no longer answers 200.
- On a gateway, `smg_worker_selection_total` counts a request that the controller placed under `policy="controller"`, and a request the gateway decided by itself under another name.
- `smg_policy_placed_without_controller_total{reason}` counts each request the gateway placed by itself, by why.
- Its `reason` is `no-session`, `late`, `busy`, `no-credit`, `in-flight` or `unsent` for an ask with no answer.
- It is `past-deadline` or `no-target-held` for an answer the gateway gave up.
- It is `not-asked` where the placing call asks no controller by its own rule; a route that never asks counts nothing.
- No fixed fraction under `controller` is normal: a gateway never asks about a few kinds of request.
- [A gateway that calls the service](service.md#a-gateway-that-calls-the-service) lists those kinds of request, route by route.
- The choice of an encode worker, which turns an image or other media item into a model's input, never counts under `controller` either.
- So leave out `worker_type="encode"`, and alarm on a fall from your fleet's usual fraction: [What to alert on](watch-it.md#what-to-alert-on) has the alert.
- One kind of request is not decided this way: a low-priority request that waits in a hold, or that the gateway's own spec would make wait.
- With no answer, or on `Busy`, such a request waits at its gateway, and the gateway asks again.
- The gateway decides it by itself only where asking again cannot help: [A held request](#a-held-request) has the rules.

## The controller restarts

- A restarted controller remembers none of the workers it had before the restart.
- A controller built with *discovery* looks for its workers by itself, for example through Kubernetes or a file, and registers each of them again.
- It registers a worker once it has dialed it, so one that is still starting returns later: [What a pass writes](service.md#what-a-pass-writes) has the waits.
- A worker whose engine gives nothing of itself while a describing call fails or hangs returns once one answers, and never where none does.
- A worker can also be registered by a call to the controller, `RegisterWorker`.
- A worker registered by that call is gone until a caller registers it again: [Give the controller its workers](run-as-a-service.md#2-give-the-controller-its-workers) has the call.
- Each gateway keeps the worker list it had, and decides its requests by itself while it has no link to the controller.
- When it connects again, it asks the controller for the changes to that list: this standing ask is the gateway's *watch* of the list.
- A restarted controller cannot report those changes, so it keeps the watch open and silent, as a *held watch*, until its new list is proven.
- From the first watch that it keeps open in this way, until that list is proven, the controller answers every request `Busy`, so each gateway still decides by itself.
- A [held request](#a-held-request) is not decided that way: it keeps waiting, and its gateway asks the controller again.
- With no lease flag, the restarted controller treats a held request that asks again as a new arrival: the request keeps no place from before the restart.
- A controller on a lease file or a named `Lease` takes the lead again in the way a new leader does: [The leader changes](#the-leader-changes) has the rules.
- It first waits out its earlier run's lease, `--lease-duration-ms`, unless that run gave the lease up at its shutdown.
- Where it copies a leader's list, it holds no frame of a leader at its start, and waits two renew periods more in both cases.
- It keeps the number of a *ticket*, a held request's place in the hold, that its earlier run issued: that request keeps its place among the held requests that asked.
- A request that reaches the controller before the first watch does is decided over the workers registered again by then.
- With no worker registered yet for its model, the controller answers that request `Busy` too, until the list is proven.
- Its gateway then decides it by itself, and a [held request](#a-held-request) keeps waiting, as above.
- With a worker registered for its model and none ready yet, the controller still refuses that request, as under a proven list.
- A request for a model that still has no worker once the list is proven is refused then, at most 120 seconds after the controller becomes the leader.
- Where a gateway held workers for that model, a request held across the restart or arriving before reading the new list answers 503 with `no_available_workers` and `Retry-After`.
- Under an `InferencePool` scope, it answers 503 `inference_pool_unavailable` with no `Retry-After` instead.
- Where a gateway holds no worker for that model (never served, or after reading the new list), a request answers 404 `model_not_found` on most routes.
- A request refused in this way was sent to no worker: a client that retries it does not run it twice.
- A standby that copies the worker list avoids that wait: [The leader changes](#the-leader-changes) has its rules.
- Without such a standby no setting shortens it.
- The list is *proven* once it has a worker, and no worker still waits for its health probes.
- It must also have gone 5 seconds with no change to a worker or a status.
- It also counts as proven 120 seconds after the controller becomes the leader.
- Once the list is proven, the controller decides again, and tells each held watch to start again: its gateway must then read the whole new list.
- The controller's log says so in one line, `the list of workers is proven: a held watch is told to start again`, and `smg_grand_central_worker_list_unproven` falls from 1 to 0.
- `smg_grand_central_state` reads `leader` before that, and `smg_grand_central_decide_busy_total` rises under `reason="unspecified"` while the controller decides nothing.
- Other causes raise that reason too, and a second counter splits them by `cause`: `smg_grand_central_decide_no_decision_total`.
- An unproven list is not among that counter's causes.
- So an unproven list shows as `reason="unspecified"` rising while the second counter does not move.
- Each gateway asks for that list at once.
- Until it has read that list, the controller's *pick* for a request, its choice of a worker, can be a worker that the gateway does not know.
- The gateway drops such a pick, and decides that request by itself.
- Its `smg_worker_selection_total` then counts that request under another name than `policy="controller"`.
- A [held request](#a-held-request) whose turn comes in that time loses its place: the pick ends its ticket, and the gateway decides it by itself.
- The gateway's own engine makes neither of these two requests wait again: the controller had already let both through its hold.
- After the restart, the controller restores the requests in flight that a controller had placed, on the workers registered again by then.
- A request whose worker is not registered again by then is not restored.
- Such a request still runs, but the controller no longer counts it among its worker's requests in flight.
- Its end, good or bad, is not counted by the controller's circuit breaker for that worker.
- The requests that a gateway decided by itself are not restored: the controller keeps no count of them, before or after.
- A spec's sessions rule keeps the requests that share a key on one worker, a *sticky session*, and records that worker as the key's *session pin*.
- Under a spec whose bindings name a sessions rule, the controller restores session pins too: for each key, the worker on which a controller last placed it.
- The controller's log line `a gateway is welcomed` counts what each gateway listed and what was restored: [The leader changes](#the-leader-changes) has its fields.
- A restarted controller's rate-limit counters start full, its circuit breakers closed and its failed-probe counts at nothing.
- Its *decision records* are gone too: what it had kept of single decisions, for an operator to read later.
- So in the minute that a budget takes to refill, a tenant can spend five budgets, with no [`burst_s`](rate-limit.md#the-bucket) written.
- A full counter and that minute's refill are then two budgets at the controller, and two at the gateways by `share`; the new run's full counter is the fifth.
- Requests that ask more than one gateway's `share` of a budget can raise that sum, by one budget for each further gateway: [Several gateways](rate-limit-tenants.md#several-gateways) says how.

## The leader changes

- Controllers that run together are called replicas, and share one lease: a file, or a named Kubernetes `Lease`.
- The controller that holds the lease leads; the others are standbys, and one of them takes over when the leader fails.
- A leader renews the lease every `--lease-renew-period-ms`, 1 second by default, and each standby looks at the lease as often.
- A standby waits for the lease to stand unchanged for `--lease-duration-ms`, 3 seconds by default.
  A clean shutdown normally releases it at once.
- An unsynced standby waits two renew periods more in either case.
- With checks on time, [failover](guarantees.md#replication) takes up to 4 s from the leader's death for a synced standby and 6 s for an unsynced one by default.
- A standby copies its leader's worker list over the leader's replication listener, `--replication-listen`.
- For mutual TLS, [configure the replication CA and replica certificates](run-as-a-service.md#6-run-more-than-one-controller).
  For plaintext, list `replication` in `--identity-as-told`.
- With neither setting, each replica logs `this replica follows no leader` at startup with the reason.
- `smg_grand_central_replication_synced` drops to 0 on a restore request, a rejected event or a change of leader, and once the last frame is older than the sync bound.
- It returns to 1 when a frame leaves the standby at its leader's head; after a restore request, once the snapshot is restored and caught up.
  [What to alert on](watch-it.md#what-to-alert-on) covers a standby that stays at 0.
- [Run more than one controller](run-as-a-service.md#6-run-more-than-one-controller) has the setup.
- Such a standby keeps the worker list and each worker's status: its list counts as proven at once, and a worker that a `RegisterWorker` call registered stays.
- A standby that was not synced at its take starts with an unproven list, as an empty one does.
- When both replicas support rate-limit copies, the standby keeps the spending it last received for each limit.
  A charge or refund after that sample can be lost.
- A standby that copied nothing takes over with no worker, as a restarted controller does.
- Once a standby leads, it applies its own spec file: give every replica the same file, or the spec changes with the leader.
- The leader keeps its requests in flight in memory, and no standby keeps a copy of them.
- So each gateway tells the new leader the requests in flight that a controller placed, and its session pins.
- It sends them in a series of messages, right after it connects.
- Each message must come within 5 seconds of the one before, and all of them within 30 seconds.
- A gateway that misses either bound has its connection ended, and sends the lists again on its next connection.
- The new leader restores the listed requests and session pins whose workers it knows; it restores a pin only under a spec whose bindings name a sessions rule.
- A listed request whose worker it does not know is not restored, as [after a restart](#the-controller-restarts).
- For each gateway, the new leader writes one log line, `a gateway is welcomed`: its fields `leases_restored` and `pins_restored` count what it restored.
- Its fields `leases` and `pins` count what the gateway listed, and `smg_grand_central_hello_leases_total` and `smg_grand_central_hello_pins_total` count both by `result`.
- Each gateway also asks the new leader once for each [held request](#a-held-request), with its ticket.
- The new leader keeps the number of a ticket that an older leader issued, so that request keeps its place among the held requests that have asked.
- Under a new leader that copied no worker list, a held request can still lose its place, as [after a restart](#the-controller-restarts).

What a new leader does not keep:

| What | What happens |
|---|---|
| Rate-limit spending without a matching copy | The limit starts full or keeps its earlier spending on that replica, with the usual refill. |
| Circuit breakers | Each starts closed on a replica that has not led before. A replica that led before keeps its own breakers. |
| Failed-probe counts | They start from nothing. |
| Kept decision records | They can no longer be read. |
| The place of a [held request](#a-held-request) whose gateway has not asked yet | Until its gateway asks, another request can go ahead of it when the workers are no longer too busy: a new arrival, or a held request that asked first. |
| A held request's ticket at a full hold | New arrivals can fill the hold before its gateway asks: the request, if it would still wait, then gets 429 with the code `policy_hold_full`. |

In the minute that a budget takes to refill, a tenant can spend five budgets with no `burst_s` written, as [after a restart](#the-controller-restarts).
Requests that ask more than one gateway's `share` of a budget can raise that sum, as the same list says.

A *pair* is a request that two workers serve together: one reads the prompt (prefill), and another writes the answer (decode).
Under `plans.pd-pair.decode: after-prefill`, a pair's decode worker is picked a second time once its prefill has answered: [Pick the decode after the prefill](prefill-decode-and-encode.md#pick-the-decode-after-the-prefill) has the rules.
A new leader makes no second pick for a pair that an older leader placed.
It cannot tell whether the prefill worker registered again, with other facts, since the first pick.
The gateway then keeps the decode worker of the first answer.

A pin that a gateway no longer keeps is not restored: that session is placed anew at its next request.

## A gateway's stream ends

- A gateway asks its controller for decisions on streams: standing calls on which it asks, and the controller answers.
- A pick is the controller's choice of a worker for one request.
- When a gateway's stream of decisions ends, the controller drops every pick it had not yet sent on that stream.
- The gateway decides each unanswered request by itself.
- A [held request](#a-held-request) asks the controller again instead, and that ask is marked `again`.
- The controller may have sent a pick for that request before the stream ended, in an answer that the gateway never read.
- For an ask marked `again`, it ends that earlier pick, if the request was not sent yet, and decides the request anew.
- A pick that the gateway never read, and never asked about again, is dropped after 5 seconds.
- `smg_grand_central_decide_asked_again_total` counts the asks marked `again`, and `smg_grand_central_decide_answers_dropped_total` counts answers no stream took.

The gateway sets the mark itself, on an ask that it repeats.
A client's retry carries no mark, and counts as a second request.

## A gateway stops

- A gateway keeps one `Session` call open to its controller: a stream on which it reports each request that it sends to a worker, and each end.
- That stream of reports is separate from its streams of decisions.
- The controller drops a pick when no report of its send comes within 5 seconds.
- At shutdown, a gateway stays connected to its controller until its requests in flight have reported their ends.
- At its shutdown, each [held request](#a-held-request) that waits at the gateway gets 503 with the code `server_shutting_down`.
- A gateway that crashes reports no ends, so the controller still counts its requests in flight on their workers.
- The controller notices a gateway whose host goes silent, closing no socket, within 10 seconds.
- The controller pings a gateway after 5 seconds with no frame from it, and ends its session when no answer comes within 5 more.
- A gateway gives its controller a name: under mutual TLS, its client certificate subject; otherwise the value of the environment variable `HOSTNAME`, a dash and the gateway's own port (`--port`).
- The controller stops counting those requests 10 seconds after that stream of reports ended, unless a gateway connects again under that name within that time.
- A gateway process that starts again under that name within that time has none of the old process's requests: at its first connection the controller stops counting those at once.
- That time can run to 20 seconds where the controller has not yet closed an earlier stream of reports from that gateway.
- A change of leader starts that time anew.
- Without mutual TLS, with no `HOSTNAME`, a gateway gets a new random name at each start, so the controller keeps counting the crashed process's requests for all of that time.
  [Watch it](watch-it.md#under-a-controller) lists the other cases of a random name, and the log line that shows a gateway's name.
- When the controller stops counting a gateway's requests, it also drops that gateway's held requests, and forgets which workers the gateway's own breakers shut out.

## A held request

An [admission](policy-spec.md#admissions) is a named part of a spec that can make requests wait.
With a written `scheduler` it puts low-priority requests in its queues, called a hold, while the workers are too busy.

The hold uses the request's [priority after its tenant's cap](policy-spec.md#tenants).
A queue holds the request only if its range includes that number.
An unmarked request can wait too, including one that gets its priority from its tenant.
A held request has a ticket, its place in the hold, and waits until its turn comes or its wait runs out: its queue's `timeout_ms`.
Each queue caps how many tickets it keeps.

A gateway can make requests wait in a hold only while its priority scheduler is off.
That scheduler is the gateway's own queue by priority, turned on with `--priority-scheduler-enabled`; with it on, the gateway refuses a spec with a written `scheduler`.
Under a controller, the controller keeps the hold, and each held request waits at its gateway.
The controller tells the gateway when a request's turn has come, and the gateway then asks again.

| What happens | What the gateway does |
|---|---|
| The controller does not answer in time, or is not connected, for a request that has a ticket | The request keeps its ticket, and the gateway asks again while the ticket's wait lasts. |
| The controller does not answer in time, or is not connected, for a new request in a band that the gateway's own spec covers by a hold | The gateway keeps it waiting on its own ticket. Where its first ask is still out, the gateway waits for that answer. Where none is out, it asks again. |
| The controller answers `Busy` | The gateway keeps a held request waiting, and asks again. |
| Asking again would not help: for example, the controller's version cannot read a part of the request, or the gateway cannot read the controller's answer | It drops the ticket, and decides the request by itself. |
| The ticket's wait runs out | The request gets 429 with the code `policy_hold_timeout`, and a `Retry-After` header. |
| The hold is full, or a queue has as many requests as its `size` allows | The next new request that would wait, or that queue's next, gets 429 with the code `policy_hold_full`. Put-backs and returning sized turns still wait. |

- A controller ticket extends the wait for an answer if the ticket has more time left.
- Where the gateway reaches its workers over gRPC, `--queue-timeout-secs` also bounds the request's whole wait for a worker: 60 seconds by default, counted from the request queue's permit.
- All of the request's asks share that bound: past it with no worker, the request gets 503 with the code `selection_queue_timeout`.
  The time on a ticket between two asks does not count toward it.
- To avoid that 503, keep each queue's `timeout_ms` and the gateway's answer wait under the bound.
- A pick that comes more than 5 seconds after its ask is not used, and the gateway's own engine decides that request.
- Those 5 seconds are the time for which the controller keeps a pick that is not reported as sent: [A gateway stops](#a-gateway-stops) has that rule.
- Those 5 seconds are separate from the gateway's `--grand-central-answer-wait-ms`.
- The hold's cap is the most new requests that it keeps: the admission's `scheduler.size`, or the sum of its queues' sizes where the spec writes none.
  Put-backs and returning `first-fit` or `best-fit` turns that are not aged bypasses can wait past that cap and count in `smg_policy_admission_held`.
- Under a controller, that number counts the held requests of all its gateways together.
- Each gateway also counts the requests that wait on tickets of its own, separately and up to the same number: its `smg_policy_admission_held` can read up to twice that cap.
- When an explicit positive `--max-concurrent-requests` is set, each held request uses one of those places; default `-1` disables that outer bound while an active `scheduler` holds requests.
- With an explicit positive bound, every gateway, standalone or under a controller, keeps at most one request fewer than that limit waiting or returning.
  The next one gets 429 `policy_hold_full`, with `Retry-After: 1`.

## A worker fails

The controller keeps a *circuit breaker* for each worker, a switch that repeated failures open:

| Event | What happens |
|---|---|
| Ten failures in a row, each within 120 seconds of the one before | The breaker opens for 60 seconds. |
| After the 60 seconds | The breaker is on trial: every request passes. |
| Three successes in a row while it is on trial | The breaker closes. |
| One failure while it is on trial | It opens again. |

- A failure is a status that the worker's retry settings list: 408, 500, 502, 503 or 504 by default.
- A 429, a failed connect and a cancel record nothing.
- The breaker counts the failed ends of the requests that the controller placed, and of those that a gateway decided by itself.
- Of a gateway's own decisions it counts nine failures in a row at most for one worker, on one connection of that gateway.
- That is one fewer than opens the breaker.
- So at least one of the ten must come from elsewhere: a request the controller placed, another gateway, or an earlier connection of that gateway.
- A gateway's own failures are counted for each connection: one that connects again counts from nothing, and so can open a breaker by itself.
- An open breaker keeps a worker out only under a filter that reads it, such as `healthy`.
- Each gateway keeps a separate breaker of its own for each worker, set by its `--cb-failure-threshold` and `--cb-timeout-duration-secs` flags.
- With neither flag set, 10 failures in a row open that breaker for 60 seconds.
- A gateway whose own breaker shuts a worker out tells the controller, if it has another worker to use.
- The controller then stops giving that worker to that gateway while its breaker is open, and answers other gateways as before.

## Every worker is filtered out

A decision runs its *stages* in order: filters remove workers, scorers rate them, and one picker chooses.
The overload check keeps out a worker over its load thresholds: 8 queued requests or 0.8 KV-cache use on pairs, or stated thresholds on plain workers.
A *veto* is what keeps a worker out of a decision: the overload check's is one, and a liveness doubt is another.
When the filters of a binding leave no worker, the decision tries again:

1. With the overload check lifted.
2. Then also with liveness doubts lifted: workers that seem unreachable or stuck are tried too.

- A request that one worker answers alone, under a `single` binding, goes through both steps.
- So does a pair, on its prefill side and on its decode side, whether the controller or a gateway decides it.
- Encode workers, which turn an image or other media item into input for a prefill, get the first step only.

Workers that are draining (being taken out of service), not ready, or kept out by an open breaker stay out.
With `overload.shed_when_all_vetoed: true` on the binding, the overload check stays, and only liveness doubts are lifted.
A refusal says which stage or check removed the last worker.

## The load reports stop

- A worker's *load report* gives the numbers of its load, such as its running and queued requests.
- A stage and a load limit read the latest report a worker holds, at any age.
- Where a worker holds none, the stages that read a worker's load do what they do with no report, such as counting requests in flight.
- They are `least-load`, `resident-work`, `least-cost`, `has-room` where the spec gives it a rule, and the load gates of `prefix-affinity` and `warmup-slice`.
- An admission watches *load limits*: each compares the load of every worker of one *pool* with that worker's *ceiling*.
- A pool is the workers that serve one model, or one side of them: the prefill, the decode or the encode workers.
- A worker at its ceiling is *overloaded*.
- A failed HTTP poll leaves the record and its sample time intact.
  A withdrawn record adds no measured capacity, treats absent report metrics as zero, and still enforces local sends against known ceilings.
- A load limit that reads `sent.` terms alone counts every worker, with or without a report.
- With a written `scheduler`, only limits that count sends can make low-priority requests wait for capacity, up to the queue timeout.
- A pool can still serve requests when `smg_policy_admission_load_limit_workers` reads 0 and `smg_policy_admission_load_limit_use_ratio` reads 1.
- A gateway under a controller hears no load report at all: such a load limit of its own engine makes no request wait there, and shows no gauge.

## A plugin fails

This section is for a program that embeds Grand Central: neither the gateway nor the controller loads a plugin yet.
A [plugin](policy-spec.md#plugins)'s `failure` setting says what its stage does when the plugin cannot answer:

| Stage | `open` (the default) | `closed` |
|---|---|---|
| Filter | Keeps its workers. | Keeps no worker, and the request is refused under the plugin's name. |
| Scorer | Scores flat. | Refused by the validator. |
| Picker | The combined scores rank the workers. | Picks none, and the request is refused. |

A *profile* is one named way to choose a worker, and the profile that serves a binding's requests is its live one.
A *compare* profile is a second one that decides each request too: its decision is only counted.
A plugin named in a live profile and in a compare profile has one breaker, so the compare profile's failures count on it too.

## A new spec is refused

| Where | What happens |
|---|---|
| The gateway's start | The gateway does not start, and says which field is wrong. |
| The gateway's spec file (`--policy-spec`), read again | The running spec stays. The gateway logs a warning that begins `an edit of the policy spec file is refused`, with the error, and adds 1 to `smg_policy_spec_apply_total{result="rejected"}`. |
| The controller's spec file (`--spec-file`), read again | The running spec stays. The controller logs a warning, `policy spec rejected: the running generation stays`, with the error, and adds 1 to `smg_policy_spec_apply_total{result="rejected"}`. |
| The controller's spec file on a standby, read again | Nothing is applied or counted. The standby logs one warning for each state of the file, and `smg_grand_central_spec_file_fault` reads 1 until a reading passes. |
| A spec applied by a call (`ApplyPolicySpec`) | The running spec stays; the answer gives the first issue, with its field path where it has one. |
| A spec the controller sends to a gateway | That gateway keeps its old spec, while the controller decides under the new one. The list below says how to see it. |

- A gateway that refuses a spec from its controller logs a warning: `a pushed policy spec is refused: the spec in force stays`, with the reason and the spec's *generation*, its number.
- The controller logs a warning too: `a gateway refused a pushed policy spec: its own engine keeps the spec it ran before`, with the gateway's name, the generation and the reason.
- The controller's `GetPolicySpec` call lists the last answer of each connected gateway, and that gateway's own `smg_policy_spec_apply_total{result="rejected"}` counts each push it refuses.
- What to do: read the reason, then change the spec, or that gateway's flags or build, until the gateway accepts it.
