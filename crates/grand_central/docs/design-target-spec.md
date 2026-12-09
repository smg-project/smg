# Grand Central: the target design of the policy spec

**This page states the target design of the policy spec, which is not built yet; [What changes against main](#what-changes-against-main) lists each difference.**

Section 17 of [the design](design.md), on a page of its own.
[The full spec in one file](full-spec.md) shows every key of the target spec at once.
The spec that main reads today stands on [The policy spec](policy-spec.md), and its admission step on [The admission step](admission.md).

Every section below states the target in the present tense.
The word *today* marks what main does.
A few points are still open, and [Open questions](#open-questions) lists them.

## Words used here

| Word | Meaning |
|---|---|
| gateway | The program that reads the spec and decides. In remote mode one controller decides for several gateways, and the word covers it too. |
| worker | One model server that a request can be sent to. |
| role | What a worker does for a request: `single`, `prefill`, `decode` or `encode`. |
| tenant | The caller that a request belongs to, as the gateway knows it. |
| priority | A request's number. A bigger number is more urgent. |
| load limit | A limit for one worker, and the metrics that are measured against it. |
| load | What a worker carries under one load limit: each metric times its multiplier, added up. |
| overloaded | A worker is overloaded when its load has reached a load limit. |
| wait | A request that waits is held in a queue of the scheduler. Its client gets nothing until the wait ends. |
| evict | To stop a request that a worker already serves, so that a more urgent one can go. |

## What the spec is for

A policy spec is one file that tells a gateway what to do with each request.
It answers three questions in order: who may send how much, when a request must wait, and which worker serves it.
Rate limits answer the first, the scheduler with its load limits the second, and a profile the third.
The aim is to keep the workers full and no fuller.
Work that they cannot take now waits at the gateway, by priority, and not inside a worker's own queue.

## One request, step by step

A request passes four steps, and each step can end it:

```text
 request
    |
 1. binding ......... no binding takes it ............ refused, 501
    |
 2. rate limits ..... over a budget ................... refused, 429
    |
 3. scheduler ....... every worker is overloaded ...... waits in a queue
    |                 the queue is full, or the wait
    |                 ran out ......................... refused, 503
 4. profile
      filter ........ every worker is overloaded ...... refused, 503, or sent anyway
      score
      pick
    |
 worker
```

The spec below has one of each part.
It shows only the keys that the walk needs.

```text
apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy, has-capacity]
    score: [least-load]
    pick: best
admissions:
  chat:
    rate_limits:
      - requests_per_minute: 60
    load_limits:
      single:
        - limit: 4                    # the most for one worker
          metrics:
            - name: load.queued       # the requests that wait inside the worker
            - name: sent.requests     # the requests sent to it that no report shows yet
    scheduler:
      retry_after_s: { min: 5, max: 15 }
      queues:
        - priority: 0
          size: 100
          timeout_ms: 30000
tenants:
  "*":
    max_priority: 100                 # every caller may raise its priority as far as 100
bindings:
  - match: { model: "*" }
    profile: default
    admission: chat
```

Two workers serve the model, A and B.
A request arrives from the tenant `team-a` with no priority header, so its priority is 0.

1. **The binding.**
   The gateway reads the bindings in order, and the first that matches decides.
   The one binding takes every model: it names the profile `default` and the admission `chat`.

2. **The rate limits.**
   They are checked once, ahead of the scheduler.
   The tenant may send 60 requests a minute and has sent 12, so the request passes.

3. **The scheduler.**
   Priority 0 has a queue, so this request may wait.
   A reports 3 queued requests, and the gateway has sent it 1 more since: A's load is 4.
   B reports 5.
   Every worker is overloaded under the limit of 4, so the request waits.

4. **The wait ends.**
   A finishes two requests, and its next report says 2.
   A worker that reached its limit has capacity again once its load is under the limit.
   A is under 4, so A is overloaded no more, and the request's turn comes.

5. **The filter.**
   `has-capacity` asks the same question of each worker.
   A's load is 2, so A stays.
   B's load is 5, so B is overloaded and the filter passes over it.

6. **The score and the pick.**
   `least-load` rates the workers that are left, and `best` picks the highest score.
   Only A is left, so the request goes to A.

7. **The send.**
   The gateway counts its own send under `sent.requests`.
   A's load is 3 until A's next report.

The same request can end in other ways:

| The case | What happens | The client gets |
|---|---|---|
| No binding takes the request. | The gateway refuses the request. | 501, as on main. |
| The tenant has already sent 60 requests this minute. | The rate limit refuses the request. | 429, with `Retry-After`. |
| The queue already holds 100 requests. | The scheduler refuses the request. | 503, with `Retry-After`. |
| The request has waited 30 seconds. | The scheduler gives the request up. | 503, with `Retry-After`. |
| The request's header states priority 100, and both workers are overloaded. | No queue takes priority 100, so the request never waits. The filter steps aside, and the request is sent anyway. | The worker's answer. |
| The same, under `refuse_when_all_overloaded: true`. | The filter refuses the request. | 503, with `Retry-After`. |

## Rate limits

An example first:

```text
rate_limits:
  - requests_per_minute: 60
    tokens_per_minute: 200000
    tenants:
      team-a:
        requests_per_minute: 300
```

Each tenant may send 60 requests and 200,000 tokens a minute.
The tenant `team-a` may send 300 requests a minute, and its tokens keep the limit's 200,000.

The rules:

- **Every limit is each tenant's own budget.**
  The requests of no tenant share one budget, of the limit's own amounts.
  A gateway that states no tenant counts every request under that one budget.

- **A named tenant may have amounts of its own**, inside the limit, under `tenants`.
  It goes amount by amount: the entry's amount where it states one, and the limit's own where it states none.

- **An entry states one amount at least.**
  Its id is listed under the top-level `tenants`, and `*` is no entry here.

- **A limit that is written is enforced.**
  No key switches it to counting alone.

- **The limits come ahead of the scheduler.**
  They are checked once for a request, and they read no worker's load.

- **A request over a budget is refused with 429**, and `Retry-After` says when to come back.
  The header is left out where no retry can help, as on main.

No limit caps what all tenants send together: [Open questions](#open-questions) has that point.

A rate limit has these keys:

| Key | Meaning | Default |
|---|---|---|
| `requests_per_minute` | The requests that one tenant may send in a minute. | Unset: no budget |
| `tokens_per_minute` | The tokens of every kind together. | Unset: no budget |
| `output_tokens_per_minute` | The tokens of the answers. | Unset: no budget |
| `burst_s` | The seconds of each amount that a counter holds: 1 to 60. | `60` |
| `tenants` | Amounts of their own for named tenants, by tenant id. | None |
| `refusal` | The status and the headers of the refusal: [The refusal](#the-refusal). | Status 429 |

## Load limits

An example first.
A prefill worker may hold 200,000 prompt tokens, waiting or on their way to it.
A decode worker may fill 800 thousandths of its KV cache.

```text
load_limits:
  prefill:
    - limit: 200000
      metrics:
        - name: load.waiting_uncached_tokens
        - name: sent.tokens
  decode:
    - limit: 800
      metrics:
        - name: load.kv_usage_permille
        - name: sent.requests
          multiplier: 10
```

A prefill worker reports 150,000 waiting tokens, and the gateway has sent it prompts of 60,000 tokens since that report.
Its load is 210,000, so it is overloaded.

A decode worker reports a KV usage of 770, and the gateway has sent it 4 requests that no report shows yet.
Each of them counts 10, so its load is 770 + 4 × 10 = 810, and it is overloaded.

The rules:

- **A limit and a list of metrics.**
  A load limit states one `limit` and the `metrics` that are measured against it.

- **A metric is a name and a multiplier.**
  The multiplier is 1 where the spec writes none.
  A worker's load is each metric times its multiplier, added up.

- **The gateway's own sends are metrics too.**
  A report is seconds old, so a spec lists a `sent.` metric beside a `load.` metric.
  An admission's load limits name at least one metric that moves at a send, with no report: a `sent.` metric, or `candidate.in_flight`.

- **Written by role.**
  `load_limits` is a map from a role to its limits.
  An admission writes at most 4 limits over all its roles.

- **The limit is for one worker.**
  It is a number above 0, or `signal.<name>` for a value that each worker reports.

- **The limit may be the worker's own running window.**
  `limit: load.max_running` reads the most requests that the worker runs at once, as its own report states.
  A worker that states no such number is not bound by that limit.

- **One test: each worker by itself.**
  A worker is overloaded when its load reaches a limit.
  It stays overloaded until its load has fallen to `reopen_at_percent` of the limit and stands under the limit.

- **Two readers of that one test.**
  The filter `has-capacity` passes over an overloaded worker.
  The scheduler holds a request only while every worker of its role is overloaded.

- **A pair has two roles, and it needs a worker of each.**
  It is held while every worker of one of its roles is overloaded.
  So a pair with a free prefill worker and no free decode worker waits.

- **No scheduler is needed.**
  Load limits may stand in an admission with no scheduler, and then `has-capacity` alone reads them.

**A second limit starts to count.**
Take four decode workers under two limits.
The first is 4 requests, counted as `load.queued` plus `sent.requests`, and the second is a KV usage of 800.

The gateway has sent nothing since the last report.
Two workers hold 4 requests each in their queues, at a KV usage of 500.
The other two hold 1 request each, at a KV usage of 900.

Main adds each limit up over the role.
That makes 10 queued requests against 16, and a KV usage of 2,800 against 3,200.
Neither sum is reached, so main holds no request.

In the target design each of the four is overloaded: two by their queues, and two by their caches.
A request whose priority has a queue now waits, where main would send it at once.
So a spec with a second limit can hold requests that it never held: read that limit again before the spec moves to this test.

A load limit has these keys:

| Key | Meaning | Bounds | Default |
|---|---|---|---|
| `limit` | The most for one worker. | A number above 0, `signal.<name>` or `load.max_running`. | Required |
| `metrics` | What is measured against the limit. | At least one metric. | Required |
| `metrics[].name` | One value of a worker, or of the request. | One name of the table below. | Required |
| `metrics[].multiplier` | What one unit of that value counts. | A number that is not 0, and above 0 on a metric that moves at a send: a `sent.` metric or `candidate.in_flight`. | `1` |
| `reopen_at_percent` | A worker that reached the limit is overloaded until its load has fallen to this percent of it and stands under the limit. | Above 0, at most 100. | `100` |
| `headroom_percent` | The percent of the limit that is kept free. | 0 to under 100. | `0` |

Small examples for the two percents:

- `reopen_at_percent: 100`, the default, with a limit of 200,000.
  There is one mark: a worker is overloaded exactly while its load is at or over the limit.
  A worker that reached the limit has capacity again at 199,999.

- `reopen_at_percent: 90`, with the same limit.
  The worker rests until its load has fallen to 180,000.
  Write it where a worker should drain before it takes more.

- `headroom_percent: 10`, with a limit of 200,000.
  A worker is overloaded from 180,000 on.
  The key earns its place where the limit is a value that a worker reports.

- Both together, at 90 and 10.
  The percent to reopen is taken of what the headroom leaves: 90 percent of 180,000 is 162,000.

A metric's `name` is one of these:

| Name | What it reads | It counts |
|---|---|---|
| `load.queued` | The requests that wait in the worker's own queue. | Requests |
| `load.running` | The requests that the worker runs now. | Requests |
| `load.waiting_uncached_tokens` | The prompt tokens that wait to be computed. | Tokens |
| `load.resident_tokens` | The context tokens of every request that the worker serves. | Tokens |
| `load.kv_usage_permille` | The worker's KV-cache use, in thousandths. | A share |
| `load.active_kv_permille` | The part of that use that the running requests hold. | A share |
| `sent.requests` | The requests that the gateway sent the worker and that no report shows yet. | Requests |
| `sent.tokens` | The prompt tokens of those requests. | Tokens |
| `sent.uncached_tokens` | The prompt tokens of those requests that the worker must still compute. | Tokens |
| `candidate.in_flight` | The gateway's own requests in flight on the worker. | Requests |
| `request.prompt_tokens` | The prompt's size of the request that is being decided. | Tokens |
| `request.max_output_tokens` | The most tokens that this request's answer may hold. | Tokens |
| `signal.<name>` | A named value of the worker's report. | The signal's own unit |

A limit that names a `request.` metric asks whether a worker has room for this very request.

**Several gateways: `share`.**
Where several gateways each decide by themselves, each uses a part of an admission's limits and budgets.
Under `share: auto`, the default, a gateway takes one part in as many as there are gateways: a quarter where 4 run.
A number, above 0 and at most 1, states the part outright.
Gateways that must decide as one run in remote mode, where one controller decides for all of them.

**Where the count comes from.**
`share: auto` is one rule, written or left out.
A gateway counts its peers by its own watch of them, and it states that count to the engine.
A gateway that states no count is one gateway alone: it takes the whole, and it says so in one line when it starts.

Under a controller, the controller tells each gateway the count.
What a gateway does while the count changes is in [Open questions](#open-questions).

## The filter `has-capacity`

An example first.
A profile for prefill workers lets the gateway keep 2 requests in flight on one worker:

```text
profiles:
  prefill:
    filter:
      - healthy
      - has-capacity:
          limits:
            - limit: 2
              metrics:
                - name: candidate.in_flight
          refuse_when_all_overloaded: true
    score: [least-load]
    pick: best
```

The gateway has 2 requests in flight on worker A and 1 on worker B.
A is overloaded, so the filter passes over A, and B takes the next request.
With 2 on B as well, every worker is overloaded, and this profile refuses the request with 503.

**What the filter does.**
It is the one filter that asks whether a worker is overloaded.
It passes over an overloaded worker, and it judges each worker by itself.
It answers at once and holds no request: a request that must wait is held by the scheduler, ahead of the profile.

**Where it finds its limits.**
The filter's own `limits` come first: where it writes some, it reads those alone.

Else it reads the load limits of its binding's admission, for the role that the profile serves.
An admission's limits are of two kinds:

- **A cap on requests in flight**: a limit whose every metric is `candidate.in_flight`.
  The filter always reads it.

- **A limit on a load**: any other limit, even one that adds `candidate.in_flight` to another metric.
  It takes the place of the two limits built in.

The two limits built in are today's defaults: `load.queued` at 8, and KV usage at 800 thousandths.
The filter reads them where the admission writes no limit on a load for the role.

| The filter in the profile | The binding's admission, for the profile's role | The limits that the filter reads |
|---|---|---|
| `has-capacity` with `limits` of its own | Any limits, or none. | Its own. |
| `has-capacity` alone | A limit on a load. | The admission's limits for that role, of both kinds. |
| `has-capacity` alone | Caps on requests in flight alone. | Those caps, and the two built in. |
| `has-capacity` alone | No limit for that role, or no admission. | The two built in. |

An example of the third row.
Two prefill workers stand under a cap of 4 requests in flight, with 1 in flight on each.
Each reports a KV usage of 850.
Both are overloaded by the built-in limit of 800, though each has 3 places free under the cap.

Under caps alone the scheduler lets a request go for a free place, and the filter may still pass over that worker, as on main.
A spec that wants the cap alone to decide writes it as the filter's own `limits`.

The built-in limit on KV usage reads the active part where a worker's report splits it, as today.
The scheduler never reads a filter's limits: it always reads the load limits of its own admission.

A limit of the filter's own keeps no memory of a worker.
So it takes `headroom_percent` and no `reopen_at_percent`: a worker is overloaded only while its load is at or over the limit.

So a spec with no admission can still bound its workers: its filter writes limits of its own.
A spec can also write two numbers on purpose.
An admission may make requests wait at 4 queued requests a worker, while a profile avoids a worker from 3 on.

**A session's request.**
An example first.
An admission lets a worker carry 4 queued requests, and the profile writes `has-capacity` alone.
Worker A has 5 queued requests, and a session lives on it.

A request of no session passes over A.
The session's request still goes to A.
At 8 queued requests, the limit built in, it is placed afresh, and the session moves.

So a request that follows a session's pin is tested on the pinned worker by a lookup of its own:

1. The filter's own `limits`, where it writes some: those alone.

2. Else the two limits built in, and the admission's caps on requests in flight.

An admission's limit on a load moves no session.
The scheduler reads no pin.
Under such a limit a session's request waits as every request does, and it goes when any worker has capacity.
No request waits for its own worker.

A spec that wants its sessions to move sooner or later writes the filter's own `limits`.
A key that a hash ring keeps on its worker takes the same lookup as a session's pin.

**Where every worker is overloaded.**
The filter's `refuse_when_all_overloaded` says what happens then:

| Value | What the gateway does |
|---|---|
| `false`, the default | It sends the request anyway. The filter steps aside, and the scorers and the picker choose among the workers that the other filters left. |
| `true` | It refuses the request with 503, and `Retry-After` says when to come back. |

The word is each profile's own.
Under a pair, the profile of each role refuses by its own word.

The filter has three keys:

| Key | Meaning | Default |
|---|---|---|
| `limits` | The filter's own limits, each written as a load limit is, with no `reopen_at_percent`. | None |
| `refuse_when_all_overloaded` | Whether the filter refuses where every worker is overloaded. | `false` |
| `refusal` | The status and the headers of that refusal: [The refusal](#the-refusal). | Status 503 |

**What it replaces.**
Today four places ask whether a worker is too busy: three filters, and a binding's `overload` block.

| Today | In the target design |
|---|---|
| The filter `not-overloaded`: two numbers that the gateway's flags or a worker's registration set. | The two numbers are the limits built into `has-capacity`, where a spec writes no limit on a load. |
| The filter `has-room` with a rule of its own. | `has-capacity` with `limits` of its own. |
| The filters `has-capacity` and `has-room` alone: two signs that the gateway sets from its own prefill and decode admission. | Load limits, which `has-capacity` reads. |
| A binding's `overload.shed_when_all_vetoed`. | `refuse_when_all_overloaded`, on the filter. |
| A binding's `overload.enabled: false`. | A profile that leaves the filter out. |

The names `not-overloaded` and `has-room` go.

## A request's priority

An example first.
A spec reads the priority from a header of its own:

```text
view:
  priority:
    header: x-importance
    values: { high: 100, normal: 0, low: -100 }
    default: 0
tenants:
  team-a:
    max_priority: 100
  team-b:
    priority: 50
  "*":
    max_priority: 50
```

| The request | Its priority |
|---|---|
| Of `team-a`, with `x-importance: high`. | 100: its own entry lets it reach 100. |
| Of `team-b`, with `x-importance: high`. | 50: its entry writes no `max_priority`, so that of `"*"` cuts it. |
| Of `team-b`, with no such header. | 50: its tenant's own `priority`. |
| Of any other tenant, with `x-importance: high`. | 50: the `max_priority` of `"*"` cuts it. |
| Of any other tenant, with `x-importance: low`. | -100: a request may always lower its priority. |
| Of any other tenant, with no such header. | 0: the table's `default`. |

A request gets its priority in this order:

1. The header's value, looked up in the table.

2. Otherwise its tenant's `priority`.

3. Otherwise the table's `default`.

4. Then the cap: the number is cut to its tenant's `max_priority`.

The cap only cuts.
A request may lower its priority freely, and it is raised only as far as its tenant's `max_priority`.

A tenant's `priority` and its `max_priority` are each the first written of three.
The three are the tenant's own entry, the entry `"*"`, and the table's `default`.
So listing a tenant changes nothing by itself.

With no entry `"*"`, a tenant that writes no `max_priority` is held at the table's `default`: its header can only lower its priority.
So a spec that trusts its callers writes one row: `"*"` with a `max_priority`.
The spec check says so where no caller can claim a value of the table.

A gateway that is started from flags keeps its word.
The spec that it builds writes `"*"` with `max_priority` at the class of `--priority-scheduler-default-max-class`, and one entry for each tenant of its scheduler file.
A preset writes no tenant, so under a preset a header can only lower a priority.

A spec that writes no `view.priority` reads the header `x-smg-priority`.
Its values are `system` 200, `interactive` 100, `default` 0 and `bulk` -100.

The table stands once, under `view`, and it is read ahead of the bindings.
A binding sets no priority: it may match on one, by `match.priority`.

## The scheduler and its queues

An example first.
This scheduler has two queues:

```text
scheduler:
  retry_after_s: { min: 5, max: 15 }
  queues:
    - priority: 100
      size: 50
      timeout_ms: 10000
      can_preempt: true
    - priority: 0
      size: 200
      timeout_ms: 60000
      limit_percent: 60
      starvation_threshold_ms: 30000
      preemptible: before_first_byte
```

A queue holds its own priority and every number under it, down to the next queue.
A number over the highest queue is never held.

| The request's priority | Its queue |
|---|---|
| 200 | None: 200 is over the highest queue, so the request never waits. |
| 100 | The queue of priority 100. |
| 50 | The queue of priority 100: the next queue above its number. |
| 0 | The queue of priority 0. |
| -100 | The queue of priority 0. |

**When a request waits.**
A request whose priority has no queue never waits.
One whose priority has a queue waits while every worker of its role is overloaded.
A pair waits while every worker of one of its roles is overloaded.
That is the question that `has-capacity` asks: one test, each worker by itself.

A scheduler that is written holds requests: no key switches it to counting alone.

**How many go at once.**
When a worker has capacity again, one waiting request goes for each worker that has capacity.
The next goes when that one has been placed.
So the waiting requests do not all go at the moment one worker has capacity.

**Who goes first.**
The queue of the higher priority goes first.
Inside a queue the priority number plays no part: the queue's `order` decides.

The scheduler's own keys:

| Key | Meaning | Default |
|---|---|---|
| `retry_after_s` | The range of a refusal's retry hint, in seconds: `min` and `max`. | Required |
| `size` | The most requests held over all queues. | The sum of the queues' sizes |
| `queues` | The queues: 1 to 8, where main takes 1 to 4. | Required |
| `refusal` | The status and the headers of a queue's refusal: [The refusal](#the-refusal). | Status 503 |

The keys of one queue:

| Key | Meaning | Default |
|---|---|---|
| `priority` | The queue's one priority value. No two queues share one. | Unset: every priority, and the queue is then the only one |
| `size` | The most requests that wait in the queue at one time. | Required |
| `timeout_ms` | The longest that a request waits in the queue. | Required |
| `limit_percent` | The queue's own ceiling: the percent of each load limit under which its requests pass. | `100` |
| `starvation_threshold_ms` | The age at which the queue's first request goes ahead of higher priorities. | Unset: it never does |
| `order` | Which waiting request of the queue goes next. | `fifo` |
| `can_preempt` | Whether a request of the queue that would wait may evict a request of a lower queue. | `false` |
| `preemptible` | How far an eviction reaches into the queue's own requests. | `never` |

**`limit_percent`, with numbers.**
The lower queue writes `limit_percent: 60`, and a load limit is 10.
A request of the lower queue passes while a worker's load is under 6.
A request of the upper queue passes while a worker's load is under 10.
So the last 4 of every worker stay free for the upper queue.

A queue's percent is never above that of the queue over it.
The filter `has-capacity` judges a worker by the same percent for a request of that queue.
It judges by the whole limit for a request whose priority has no queue.

**`starvation_threshold_ms`, with numbers.**
The lower queue writes 30000.
Once its first request has waited 30 seconds, that request goes ahead of the upper queue's requests.
It is then judged against the whole limit, and not against its queue's percent.
The key is optional on every queue, and it has this one job.

**`order`.**

| Value | The request that goes next |
|---|---|
| `fifo` | The one that arrived first. No request passes it. |
| `first-fit` | The earliest one that fits. |
| `best-fit` | The one that fits most tightly. |
| `smallest-first` | The smallest one that fits. |
| `tenant-fair` | The tenants by turns. |

A request fits where a worker of its role is not overloaded for it.
Under any order but `fifo` a later request may pass an earlier one.
A request that has waited half of its queue's `timeout_ms` is passed no more, and no key sets that.

**Eviction.**
A queue that writes `can_preempt: true` may evict: its request that would wait takes the place of a request of a lower queue.
The lower queue says how far that reaches, by `preemptible`:

| Value | A request of the queue can be evicted |
|---|---|
| `never` | Never. |
| `before_first_byte` | While its client has received nothing. |
| `always` | At any time. |

In the example, a request of the upper queue that would wait may evict a request of the lower queue whose client has received nothing.
A queue that writes no `preemptible` says `never`, so `can_preempt` alone evicts nobody.
A spec that writes `can_preempt: true` with no queue under it that can be evicted is refused.
A request whose priority has no queue is never evicted: it has no queue to go back to.

What becomes of an evicted request:

- A request whose client has received nothing is stopped at its worker and put back at the front of its own queue.
  Its client waits on.

- A request that was put back waits in its queue again.
  It can still get its queue's refusal, where its wait runs out.

- Under `always`, a stream that has already sent text ends with an error.

- A request that was put back is not evicted again.

- No request is paused and resumed.

Two rules bound the put-back:

- A stream that some queue can evict gets its response head with its first chunk.
  Until that chunk its client has received nothing.

- A request that runs tools is put back only until its first tool runs.

**The smallest scheduler.**
One queue with no `priority` takes every priority, and its order is first come, first served:

```text
scheduler:
  retry_after_s: { min: 1, max: 5 }
  queues:
    - size: 100
      timeout_ms: 60000
```

A scheduler is written only where requests are to wait.

## The refusal

An example first.
A spec answers a full queue with 429 and a header of its own:

```text
scheduler:
  refusal:
    status: 429
    headers:
      x-busy: queue
```

Three places refuse a request, and each may write this block:

| Place | It refuses when | Default status |
|---|---|---|
| A rate limit | The request is over a budget. | 429 |
| The scheduler | A queue is full, or a request waited its queue's `timeout_ms`. | 503, where main answers 429 |
| The filter `has-capacity` | Every worker is overloaded, under `refuse_when_all_overloaded: true`. | 503 |

A rate limit's refusal says that the caller sent too much.
The other two say that the workers cannot take the request now.

The block has two keys: `status`, and `headers`, which are added to the answer.
A header's value is written text: none is computed from a budget.
`Retry-After` stays computed as on main, and it is left out where no retry can help.
The code in the answer's body stays as it is.

Two rate limits of one admission that can refuse with the same amount write the same `refusal`.
The amounts that a limit's named tenants state count too.

## Bindings: who and what

An example first:

```text
bindings:
  - match:                   # who: which requests
      model: "chat-*"
      tenant: team-a
    plan: pd-pair            # what: things defined elsewhere, by their names
    profile:
      prefill: prefill-live
      decode: decode-live
    admission: batch
    sessions: sticky
    labels: [tier=batch]
```

This binding takes the requests of the tenant `team-a` for the models named `chat-*`.
It gives them a prefill worker and a decode worker, each picked by its own profile.
It puts them under the admission `batch` and the sticky rule `sticky`, on workers that carry the label `tier=batch`.

A binding holds no settings of its own.
It says who, and it names what.

**Who: `match`.**

| Field | The requests it takes |
|---|---|
| `model` | By the model's id: an exact id, `prefix*`, `*suffix` or `*`. |
| `tenant` | Of one tenant, by its id. The spec lists that id under `tenants`. |
| `priority` | By the request's priority: a range from `min` to `max`. |
| `header` | By one request header: its `name`, and any value or one of `values`. |
| `prompt_tokens` | By the prompt's size: a range from `min` to `max`. |
| `uncached_tokens` | By the request's estimated uncached tokens: a range. [Open questions](#open-questions) has this field. |

`match.priority` reads the request's priority.
It gives the binding no rank: bindings are read in order.

**What: the names.**

| Key | What it names |
|---|---|
| `plan` | The roles that one decision fills: `single`, `pd-pair` or `epd`. |
| `profile` | The profile that picks: one name, or a map of role to profile name. |
| `admission` | One admission, by its name. |
| `sessions` | One rule of the block `sessions`, by its name. |
| `labels` | The labels that a worker must carry to serve the binding's requests. |
| `override` | Whether a request may name the profile that decides it: `locked` or `allowed`. |
| `shadow` | A second profile that decides beside the live one. Its choice is only counted, and no request is sent twice. |
| `canary` | A second profile that decides a share of the requests. [Open questions](#open-questions) has this key. |

The rules:

- Bindings are read in order, and the first that matches decides.

- A single request, one that asks for the role `single`, passes over a binding whose plan is `pd-pair` or `epd`.
  It falls to the next binding that matches.

- A spec writes its bindings of the plans `pd-pair` and `epd` first.
  Nothing refuses the other order: the spec check says in one sentence where such a binding stands behind one of `single`.

- A pair's request passes over no binding.
  Where the first binding that matches it is of the plan `single`, it is refused with 501, as on main, and the refusal's text says the cure.

- One request falls under one binding, and so under one admission.

- Under `override: allowed` a request names its profile in the header `x-smg-policy-profile`.

- A tenant that a binding, a canary or a rate limit names is listed under `tenants`.

## Sessions: a named block

An example first:

```text
sessions:
  sticky:
    sticky_header: x-session-id
    ttl_s: 14400
bindings:
  - match: { model: "*" }
    profile: default
    sessions: sticky
```

A sticky rule keeps the requests of one session on one worker.
Here a request's `x-session-id` header is its session, and an idle session is forgotten after 14,400 seconds.

A rule is written once, under a name, in the top-level block `sessions`.
A binding names the rule that its requests follow.
When a session moves off its worker is the filter's word: [The filter `has-capacity`](#the-filter-has-capacity) has the rule.
The keys of a rule are main's: [the full spec](full-spec.md#the-spec) lists them.

## The routing key, under `view`

An example first:

```text
view:
  routing_key:
    sources:
      - header: x-smg-routing-key
        max_bytes: 128
      - rid: true
    strip_lineage: false
```

A routing key is a value read from a request that keeps related requests on one worker.
The sources are read in order, and the first that has a value gives the key.
Here that is the header `x-smg-routing-key`, and the request's own id where the header is missing.

The spec states the routing key once, for every binding.
Its keys are main's, moved from a binding to `view`.

## What a gateway refuses beside a spec

Under a spec the gateway's own prefill admission and decode admission do not apply.
A cap is a load limit, and a wait is the scheduler's queue.

An example first.
Today a gateway started with `--prefill-max-inflight-requests-per-worker 2` keeps 2 prefill requests in flight on one worker.
A third request waits in a line of the gateway's own.
The gateway bounds a decode worker too: a pair waits there for a free place.
In the target design the two caps are load limits:

```text
load_limits:
  prefill:
    - limit: 2
      metrics:
        - name: candidate.in_flight
  decode:
    - limit: load.max_running         # the most requests that each decode worker runs at once
      metrics:
        - name: candidate.in_flight
```

The two waits are one queue of the admission's scheduler, so a request waits once.
A queue with no `priority` takes every request, as the gateway's own lines do today.
An admission of these two limits alone stands: `candidate.in_flight` moves at each send, with no report.

Both limits are caps on requests in flight.
So the filter `has-capacity` reads them and the two limits built in, as today's gates and today's filter do together.
The spec that a gateway builds from its flags writes the two caps and no other load limit.

The decode limit reads each worker's own number, as today's gate does.
A worker that states none is not bound, as today.
The spec that a gateway builds from its flags writes the decode cap so, and a spec file may write a number.

The decode limit gives up one thing against today's gate.
A request of several sub-requests counts once, where today it takes one place for each.

A gateway refuses five flags beside a spec, as it already refuses the routing flags:

| Flag | What it does today | What a spec writes |
|---|---|---|
| `--prefill-max-inflight-requests-per-worker` | It caps the gateway's prefill requests in flight on one worker. | A load limit of the role `prefill` on `candidate.in_flight`. |
| `--prefill-queue-size` | It bounds the requests that wait for a prefill worker under that cap. | A queue's `size`. |
| `--prefill-queue-timeout-secs` | It bounds how long such a request waits. | A queue's `timeout_ms`. |
| `--pd-admission-wait-secs` | It bounds how long a pair waits for a free place on its decode worker. | A load limit of the role `decode` on `candidate.in_flight`, and a queue's `timeout_ms`. |
| `--disable-pd-admission` | It switches the gateway's own decode admission off. | Nothing: that admission does not apply under a spec. |

The flags go in four steps, in this order:

1. The spec can say what the flag says.

2. A gateway refuses the flag beside a spec.

3. A gateway that runs no spec warns that the flag is deprecated.

4. The flag is removed.

A gateway that runs no spec keeps all five flags until the last step.

## Three answers to overload

A gateway has three answers when every worker is overloaded, and a spec writes each in one place:

| Answer | For which request | Where the spec writes it |
|---|---|---|
| Wait | One whose priority has a queue. | The admission's `scheduler`: a queue with its `size` and its `timeout_ms`. |
| Refuse | One whose priority has no queue, under a profile that refuses. | `refuse_when_all_overloaded: true`, on the filter `has-capacity`. |
| Send anyway | One whose priority has no queue, under any other profile. | Nowhere: it is the default. |

A wait has two bounds, and each ends in a refusal.
A queue that holds `size` requests refuses the next one.
A request that has waited `timeout_ms` is refused.

## What changes against main

Main reads the spec that [The policy spec](policy-spec.md) states.
[The full spec in one file](full-spec.md#what-changed-against-the-spec-on-main) has the same changes key by key.

The target spec breaks the format that main reads.
No release has shipped that format, so nothing reads the old layout: a spec is rewritten.
The presets, and the spec that a gateway builds from its flags, are written in the new layout.
A public name of the crate that serves only a word that goes, goes with that word.
The interfaces that a gateway or a plugin builds on stay.

| Part | On main today | In the target design |
|---|---|---|
| Who asks whether a worker is overloaded | Three filters, `not-overloaded`, `has-capacity` and `has-room`, and a binding's `overload` block. | One filter, `has-capacity`. |
| Where the numbers stand | The gateway's flags or a worker's registration, a rule of `has-room`, and a load limit. | Load limits. Today's two defaults stay built in where a spec writes no limit on a load. |
| A load limit's form | A map `used` of value name to multiplier, against `capacity_per_worker`, for a `pool`. | A `limit` and a list `metrics`, each a `name` and a `multiplier`, written by role. |
| A load limit's test | The scheduler adds a pool's workers up, and a filter judges one worker. | One test: each worker by itself. The scheduler holds a request while every worker is overloaded. |
| A role with two load limits | A limit holds requests once the role's workers reach it together. A limit that few workers reach holds nothing. | Each worker is judged under each of its limits, and one that reaches either is overloaded. A spec can hold requests that it never held. |
| Load limits and a scheduler | Each needs the other. | Load limits may stand with no scheduler. |
| Shares of a load limit | Numbers from 0 to 1: `reopen`, 0.9 by default, and `headroom`. | Percents: `reopen_at_percent`, 100 by default, and `headroom_percent`. A written 90 keeps main's rest. |
| The switch `mode` | A scheduler and a rate limit only count until `mode: enforce` is written. | The key goes: what is written is enforced. |
| A queue's priority | A range of priorities, and no gap between two queues. | One value. The queue holds every number under it, down to the next queue. |
| The most queues | 4. | 8. |
| Inside a queue | The higher priority first, then the queue's order. | The priority number plays no part: the queue's order decides. |
| Room for a higher queue | `reserved_share`, written on the queue that gains. | `limit_percent`, written on the queue that is limited. |
| `starvation_threshold_ms` | Two jobs: it lets a queue's first request go ahead, and every order but `fifo` needs it. | One job, the first. Half of `timeout_ms` bounds the passing inside a queue. |
| Eviction | A request can be evicted until its answer's first data frame. It is refused with 503, or its stream ends where the head has already left. | It is put back in its queue. `preemptible` says how far an eviction reaches. |
| The default of `preemptible` | Main reaches every request of a lower queue, until its answer's first data frame. | `never`. A spec that evicts today writes `before_first_byte` on the queue that may be evicted. |
| A request's priority | The gateway's four classes, by the header `x-smg-priority`. | A table under `view`, with a header and values of the spec's own, and a tenant's `priority`. |
| A tenant that writes no `max_priority` | Its requests have no cap. | Its cap is that of the entry `"*"`, and the table's `default` where `"*"` writes none. |
| A rate limit | `by` names whose budget it is, and a limit states up to five amounts. | Each tenant's own budget, with up to three amounts. A named tenant may have amounts of its own. |
| A request of no tenant, at a rate limit | It passes a limit by tenant uncounted. | It counts under one budget that such requests share. |
| A refusal's status | Fixed: 429 for a rate limit and for a queue, 503 for overload. | A block `refusal` at each place. A queue's default is 503. |
| Several gateways with no controller | `share` is `auto` by default, and a gateway states no count of gateways: under `auto` each takes the whole. | Under `share: auto` a gateway takes one part in as many as there are gateways. |
| Refusing where every worker is overloaded | A binding's `overload.shed_when_all_vetoed`. | `refuse_when_all_overloaded`, on the filter. |
| A request that is sent anyway, where every worker is overloaded | The engine picks the worker with the fewest requests in flight, by a rule of its own. | The filter steps aside, and the profile's scorers and picker choose. |
| A pair's wait for a prefill or decode worker | A line of the gateway's own, set by five flags. A request can wait twice. | The scheduler's queue: one wait. The gateway refuses the five flags beside a spec. |
| A decode worker's free places | Each decode worker states its own number, and a request takes one place for each sub-request. | A load limit on `candidate.in_flight`, against the worker's own number by `load.max_running`. A request counts once. |
| The metric that an admission's load limits must name | A `sent.` name. | A `sent.` name, or `candidate.in_flight`. |
| A binding | It holds settings: `overload`, `routing_key`, `sessions`, `match.phase` and `match.labels`. It names its profile by two keys. | Who and what: `match`, and the names of things defined elsewhere. One key names the profile. |
| A single request, where the first binding that matches is of `pd-pair` or `epd` | It is refused with 501. | It passes over that binding, and the next that matches decides. A spec writes those bindings first, and the spec check says so where it does not. |
| The routing key | Each binding states its own. | The spec states one, under `view`. |
| A sticky rule | A block inside a binding. | A named rule of the top-level block `sessions`. |
| A tenant that a binding or a canary names | It needs no entry. | It is listed under `tenants`, as a tenant that a rate limit names is. |

## Open questions

This page decides none of these.

1. **`canary`.**
   One request falls under one binding and one admission, so how a canary splits traffic is not settled.

2. **`match.uncached_tokens`.**
   Whether a binding still matches by the estimate is not settled.

3. **A sticky rule's own key headers.**
   `sticky_header` and `headers` stand beside `view.routing_key`, and one way to name the key is wanted.

4. **The gateway's two threshold flags and a worker's registered thresholds.**
   Today `--worker-overload-waiting-requests`, `--worker-overload-token-usage` and a worker's registration set the two numbers that are built in here.
   What becomes of them under a spec is not settled.

5. **A whole admission's budget.**
   Every rate limit is a tenant's own, so no limit caps what all tenants send together.
   Main's `by: admission` did that.
   It also bounded a caller that arrives under many tenant ids, and the tenants past the 65,536 that one limit counts.

6. **The send rule, for each role.**
   An admission's load limits name one metric that moves at a send.
   Whether the load limits of each role must name one is not settled.

7. **`share: auto` while the count changes.**
   Gateways join and leave, and for a moment each counts differently.
   What that costs, and how a gateway bounds it, is not settled.
