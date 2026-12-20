# Grand Central: the target design of the policy spec

**Main reads this target spec but for the keys and names below; [What changes against main](#what-changes-against-main) lists the changes, and main has made some already.**
**Unread on main: `has-capacity.limits`, `has-capacity.refusal`, `queues[].limit_percent`, and the load-limit names `candidate.in_flight`, `request.prompt_tokens` and `request.max_output_tokens`.**

Section 17 of [the design](design.md), on a page of its own.
[The full spec in one file](full-spec.md) shows every key of the target spec at once.
The spec that main reads today is on [The policy spec](policy-spec.md), and its admission step on [The admission step](admission.md).

Every section below states the target in the present tense.
The word *today* marks what main does.

## Words used here

| Word | Meaning |
|---|---|
| gateway | The program that reads the spec and decides. In remote mode one controller decides for several gateways, and the word covers it too. |
| worker | One model server that a request can be sent to. |
| role | What a worker does for a request: `single`, `prefill`, `decode` or `encode`. Which roles a request needs depends on how the gateway serves its model. |
| tenant | The caller that a request belongs to. The gateway makes its id from the caller's API key, a trusted header or its address. The examples here shorten it. |
| priority | A request's number. A bigger number is more urgent. |
| load limit | A limit for one worker, and the metrics that are measured against it. |
| load | What a worker carries under one load limit: each metric times its multiplier, added up. |
| cap | A load limit on the gateway's requests in flight alone: its every metric is `candidate.in_flight`. |
| overloaded | A worker is overloaded while its load is at or over a load limit that is not an admission's cap. A written `reopen_at_percent` keeps it overloaded longer. |
| full | A worker is full while it is at an admission's cap on requests in flight and is not overloaded. |
| capacity | A worker has capacity while it is neither overloaded nor full under the limits read for it. The scheduler reads the admission's limits, and the filter `has-capacity` its own lookup. |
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
 2. rate limits ..... over an enforced budget ......... refused, 429
    |
 3. scheduler ....... every worker is at a limit ...... waits, if its priority has a queue
    |                 the queue is full, or the wait
    |                 ran out ......................... refused, 429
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
        mode: enforce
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
| The queue already holds 100 requests. | The scheduler refuses the request. | 429, with `Retry-After`. |
| The request has waited 30 seconds. | The scheduler gives the request up. | 429, with `Retry-After`. |
| The request's header states priority 100, and both workers are overloaded. | No queue takes priority 100, so the request never waits. The filter removes no worker, and the request is sent anyway. | The worker's answer. |
| The same, under `refuse_when_all_overloaded: true`. | The filter refuses the request. | 503, with `Retry-After`. |

## Rate limits

An example first:

```text
rate_limits:
  - requests_per_minute: 60
    tokens_per_minute: 200000
    mode: enforce
    tenants:
      team-a:
        requests_per_minute: 300
```

Each tenant may send 60 requests and 200,000 tokens a minute.
The tenant `team-a` may send 300 requests a minute, and its tokens keep the limit's 200,000.

A request with a prompt of 1,000 tokens takes 1,000 of its tenant's 200,000 when it is decided.
Its answer of 300 tokens takes 300 more when the request ends.

The rules:

- **By default each tenant has its own budget.**
  The host must support tenant identities.
  Requests that name no tenant share a separate budget with the limit's own amounts.

- **A limit that writes `shared: true` is one budget for all tenants.**
  Every request of the admission draws from it, whatever its tenant.
  Such a limit writes no `tenants`.

- **A named tenant may have amounts of its own**, inside the limit, under `tenants`.
  It goes amount by amount: the entry's amount where it states one, and the limit's own where it states none.

- **An entry states one amount at least.**
  Its id is listed under the top-level `tenants`, and `*` is no entry here.

- **A limit counts by default.**
  Set `mode: enforce` to refuse requests over budget.

- **The limits come ahead of the scheduler.**
  They are checked once for a request, and they read no worker's load.

- **An enforced limit refuses a request over budget with 429 by default.**
  `Retry-After` says when to come back.
  The header is left out where no retry can help, as on main.

**`shared: true`, with numbers.**
A spec enforces 60 requests a minute per tenant and 100 a minute across the admission with `shared: true`.
Tenant `a` sends 60 requests at once, and tenant `b` sends 60 right behind them.
All 60 of `a` pass.
The first 40 of `b` pass, and its other 20 are refused with 429: the shared budget is spent.

A limit with `shared: true` also bounds a caller that arrives under many tenant ids, and the tenants past the 65,536 that one limit counts.
A caller that sends 1 request under each of 1,000 ids at once gets 100 through.

**`burst_s`, with numbers.**
A limit of 60 requests a minute refills by 1 request a second.
At `burst_s: 60` a tenant that was idle may send 60 requests at once.
At `burst_s: 10` it may send 10 at once, and then 1 a second.

A rate limit has these keys:

| Key | Meaning | Default |
|---|---|---|
| `requests_per_minute` | The request budget per minute for each tenant or for the whole admission. | Unset: no budget |
| `tokens_per_minute` | The tokens of every kind together. A request is charged its prompt when it is decided, and its answer when it ends. | Unset: no budget |
| `input_tokens_per_minute` | The whole prompt, including cached tokens. | Unset |
| `output_tokens_per_minute` | The tokens of the answers. | Unset: no budget |
| `cached_tokens_per_minute` | The cached part of the prompt. The worker's count corrects the estimate at completion. | Unset |
| `uncached_tokens_per_minute` | The rest of the prompt, after subtracting the cached part. | Unset |
| `mode` | `count-only` records what the limit would refuse. `enforce` also refuses. | `count-only` |
| `burst_s` | How many seconds of each amount a budget can hold, from 1 to 60. | `60` |
| `shared` | Whether the limit is one budget for all tenants. | `false` |
| `tenants` | Amounts of their own for named tenants, by tenant id. | None |
| `refusal` | The status and the headers of the refusal: [The refusal](#the-refusal). | Status 429 |

## Load limits

An example first.
A prefill worker may carry 200,000 prompt tokens, waiting or on their way to it.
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

- **Each role that writes limits names a metric that moves at a send.**
  Such a metric needs no report: a `sent.` metric, or `candidate.in_flight`.
  The spec check refuses a role whose limits name none, at that role's path.

- **Written by role.**
  `load_limits` is a map from a role to its limits.
  An admission writes at most 4 limits over all its roles.

- **The limit is for one worker.**
  It is a number above 0, or `signal.<name>` for a value that each worker reports.

- **The limit may be the worker's own running window.**
  `limit: load.max_running` reads the most requests that the worker runs at once, as its own report states.
  With no report, its registration's label states it.
  A worker that states no such number is not bound by that limit.

- **One test: each worker by itself.**
  A worker is overloaded when its load reaches a limit.
  It stays overloaded until its load has fallen to `reopen_at_percent` of the limit and is under the limit.

- **One exception: an admission's cap on requests in flight.**
  A cap is a limit whose every metric is `candidate.in_flight`.
  A worker at such a cap is *full*, and not overloaded: [The filter `has-capacity`](#the-filter-has-capacity) has the rule.

- **Two readers of that one test.**
  The filter `has-capacity` passes over an overloaded worker.
  The scheduler holds a request while every worker of its role is at a limit that the admission writes for that role.

- **A pair has two roles, and it needs a worker of each.**
  It is held while every worker of one of its roles is at such a limit.
  So a pair waits while a prefill worker has capacity and no decode worker has.

- **Under caps alone the scheduler also reads the two limits built into the filter.**
  [The filter `has-capacity`](#the-filter-has-capacity) names them.
  A request then waits until a worker that is not overloaded is under its cap.

- **The scheduler reads those two for a request only where that request's filter reads them.**
  One rule answers both readers: [The filter `has-capacity`](#the-filter-has-capacity) says where the filter does not read them.

- **Those two hold no queue by themselves.**
  Where every worker is overloaded, a request waits only for a free place, and the filter's `refuse_when_all_overloaded` then answers.

- **No scheduler is needed.**
  Load limits may be written in an admission with no scheduler, and then `has-capacity` alone reads them.

**Why each role names a metric that moves at a send, with numbers.**
The prefill role names `sent.tokens`, and the decode role writes one limit of 8 on `load.queued` alone: today's rule takes that admission.
A decode worker reports once a second: it reports 7, and 30 requests wait.
Its load reads 7 until the next report, so all 30 go to it, one behind the other.
With `sent.requests` in that limit the first one makes it 8, and 29 wait.

**A worker under two limits.**
An example first.
Four decode workers have two limits:

```text
load_limits:
  decode:
    - limit: 4
      metrics:
        - name: load.queued
        - name: sent.requests
    - limit: 800
      metrics:
        - name: load.kv_usage_permille
```

The gateway has sent nothing since the last report.
Two workers have 4 queued requests each, at a KV usage of 500.
The other two have 1 queued request each, at a KV usage of 900.

Each of the four is overloaded: two by their queues, and two by their caches.
A request whose priority has a queue waits.

Added up over the role, neither limit is reached: 10 queued requests against 16, and a KV usage of 2,800 against 3,200.
No such sum judges a request.
So a limit that the role never reaches as a whole can still hold requests: read a second limit with one worker in mind.

A load limit has these keys:

| Key | Meaning | Bounds | Default |
|---|---|---|---|
| `limit` | The most for one worker. | A number above 0, `signal.<name>` or `load.max_running`. | Required |
| `metrics` | What is measured against the limit. | At least one metric. | Required |
| `metrics[].name` | One value of a worker, or of the request. | One name of the table below. | Required |
| `metrics[].multiplier` | What one unit of that value counts. | A number above 0, at most 1e15. | `1` |
| `reopen_at_percent` | A worker that reached the limit is overloaded until its load has fallen to this percent of it and is under the limit. | A whole number from 1 to 100. | `100` |
| `headroom_percent` | The percent of the limit that is kept free. | A whole number from 0 to 99. | `0` |

Small examples for the two percents:

- `reopen_at_percent: 100`, the default, with a limit of 200,000.
  There is one mark: a worker is overloaded exactly while its load is at or over the limit.
  A worker that reached the limit has capacity again as soon as its load is under 200,000.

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
| `load.active_kv_permille` | The part of that use that the running requests take. | A share |
| `sent.requests` | The requests that the gateway sent the worker and that no report shows yet. | Requests |
| `sent.tokens` | The prompt tokens of those requests. | Tokens |
| `sent.uncached_tokens` | The prompt tokens of those requests that the worker must still compute. | Tokens |
| `candidate.in_flight` | The gateway's own requests in flight on the worker. | Requests |
| `request.prompt_tokens` | The prompt's size of the request that is being decided. | Tokens |
| `request.max_output_tokens` | The most tokens that this request's answer may have. | Tokens |
| `signal.<name>` | A named value of the worker's report. | The signal's own unit |

A limit that names a `request.` metric asks whether a worker has room for this very request.
A worker's *room* under a limit is the limit less its load.

**Several gateways: `share`.**
An example first.
Four gateways run with no controller, and a limit gives each tenant 60 requests a minute.
Under `share: auto`, the default, each gateway lets a tenant send 15.

Where several gateways each decide by themselves, each uses a part of an admission's limits and budgets.
Under `auto` a gateway takes one part in as many as there are gateways.
A number, above 0 and at most 1, states the part outright.
Gateways that must decide as one run in remote mode, where one controller decides for all of them.

**Where the count comes from.**
`share: auto` is one rule, written or left out.
A gateway counts the Ready gateway pods, not terminating, that its `--router-selector` finds on Kubernetes, its own where its pod matches.
Without a selector it counts its mesh's live members once per address, itself among them.

A gateway with neither a router selector nor a mesh states no count.
It is then one gateway alone: it takes the whole, and it says so in one line when it starts.
Its operator writes a number where several such gateways run.

Under a controller, the controller tells each gateway the count.

**While the count changes, with numbers.**
Three gateways share a limit of 120, so each takes 40.
A fourth joins and takes 30 while the three still take 40: 150 for that moment, then 4 times 30.
One leaves: 3 times 30 is 90 until the three hear, then 3 times 40.

Each gateway divides by the count that it last heard.
A join can pass one new part too much until the others have heard, and a leave passes less.
Before its first count, a gateway that watches for peers can pass one request under its auto load limits.
Its auto rate limits stay shut.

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

**Where the two built-in numbers come from, with numbers.**
With no flag, a worker is overloaded at 8 queued requests.
Under `--worker-overload-waiting-requests 32` it is overloaded at 32.
A worker that registers a threshold of 4 is overloaded at 4, flag or no flag.
A profile whose `has-capacity` writes a limit of 3 on `load.queued` makes that 3, and none of the other three numbers is read.

For each worker the two limits built in read its registration first, then the gateway's two flags, then 8 queued requests and a KV usage of 800 thousandths.
The two flags are `--worker-overload-waiting-requests` and `--worker-overload-token-usage`, and a gateway refuses either beside a spec **[built]**.
Without a spec the gateway writes them as load limits of each role, and builds its workers with no threshold **[built]**.
A limit on a load that a spec writes takes their place for its requests.

| The filter in the profile | The binding's admission, for the profile's role | The limits that the filter reads |
|---|---|---|
| `has-capacity` with `limits` of its own | Any limits, or none. | Its own. |
| `has-capacity` alone | A limit on a load. | The admission's limits for that role, of both kinds. |
| `has-capacity` alone | Caps on requests in flight alone. | Those caps, and the two built in. |
| `has-capacity` alone | No limit for that role, or no admission. | The two built in. |

An example of the third row.
Two prefill workers have a cap of 4 requests in flight, with 1 in flight on each.
Each reports a KV usage of 850.
Both are overloaded by the built-in limit of 800, though each is under its cap.

Under caps alone the scheduler reads the two built in too, while some worker is not overloaded.
Here both are overloaded, so it lets a request go, and the filter's `refuse_when_all_overloaded` answers.
A spec that wants the cap alone to decide writes it as the filter's own `limits`.

The built-in limit on KV usage reads the active part where a worker's report splits it, as today.
The scheduler never reads a filter's limits: it reads the load limits of its own admission, and the two built in under caps alone.
For a request whose filter writes limits of its own it reads neither built-in limit: that request waits for a free place and nothing else.

A limit of the filter's own keeps no memory of a worker.
So it takes `headroom_percent` and no `reopen_at_percent`: a worker is overloaded only while its load is at or over the limit.

So a spec with no admission can still bound its workers: its filter writes limits of its own.
A spec can also write two numbers on purpose.
An admission may make requests wait at 4 queued requests a worker, while a profile avoids a worker from 3 on.

**A session's request.**
An example first.
An admission writes a load limit of 4 on `load.queued` and `sent.requests`, and the profile writes `has-capacity` alone.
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
A key that a hash ring keeps on its worker takes the pin's lookup, with one difference.
Under `refuse_when_all_overloaded: false` the two limits built in do not move it, as on main.

**A full worker is not an overloaded one.**
An example first.
A gateway that is started from flags caps each of its two prefill workers at 4 requests in flight.
It makes a request wait in its own line, as today.
The spec that it builds writes that cap and no limit on a load, so the filter reads the cap and the two limits built in.

| The two workers | The next request |
|---|---|
| Both have 4 in flight, at a KV usage of 500. | Both are full, and neither is overloaded. The filter refuses nothing: the request waits until one is under its cap. |
| Both have 4 in flight, at a KV usage of 850. | Both are overloaded. Under `refuse_when_all_overloaded: true` the request is refused. |
| One has 4 in flight at a KV usage of 500, and the other has 2 at 850. | Under `refuse_when_all_overloaded: true` the second is overloaded and is not taken. The request waits until the first is under its cap. |

Two rows name `true` because the default policy, `cache_aware`, builds a prefill profile that reads the two limits built in only then: the exception to step 2, below.
Under `false` that profile sends the third row's request to the second worker at once, as today.

A worker is *full* while it is at an admission's cap on requests in flight and is not overloaded.
It is *overloaded* while its load is at or over a limit on a load: the admission's for its role, or the two built in.
`refuse_when_all_overloaded` judges load alone.
A full worker is a matter of waiting, and never of the filter's refusal.

The rule, for a filter that reads its admission's limits:

1. A worker that is under its cap and is not overloaded takes the request.

2. Else, while some worker is not overloaded, the request waits until such a worker is under its cap.
   An overloaded worker is not taken, under its cap or not.

3. Where every worker is overloaded, `refuse_when_all_overloaded` answers:

| Value | What the gateway does |
|---|---|
| `false`, the default | It sends the request anyway. Workers under their cap come first, and the scorers and the picker choose among them. |
| `true` | It refuses the request with 503, and `Retry-After` says when to come back. |

Step 2 has one exception, for the two limits built in: a pair's prefill profile that scores with `prefix-affinity` or `warmup-slice`.
Such a scorer follows a request's prefix, and its own bounds on load keep the request off a worker that is loaded too far.
So that profile reads the two limits built in only under `refuse_when_all_overloaded: true`, as on main.
The gateway's default policy, `cache_aware`, builds such a profile.
Under `false` the scheduler does not read them for its requests either, so a request goes at once to an overloaded worker that is under its cap.

**What makes the request wait in step 2.**
In the example it is the gateway's own line: a gateway that runs no spec file keeps that line while it keeps its flags.
Under a spec file it is the scheduler, where a queue takes the request's priority.
Where nothing makes it wait, as under a spec with no scheduler, it goes to a worker that is not overloaded, over that worker's cap.

Under caps alone the scheduler reads the two limits built in too, for a request whose filter reads them.
It then holds that request beside an overloaded worker that is under its cap.

A cap that must refuse is written as the filter's own `limits`, as in the example at the top of this section.
Under a limit of its own a worker is overloaded, and never full.

The setting is each profile's own.
Under a pair, the profile of each role refuses by its own setting.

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
| The filter `not-overloaded`: two numbers that the gateway's flags or a worker's registration set. | The two numbers are the limits built into `has-capacity`, where a spec writes no limit on a load. A worker's registration sets them first, then the gateway's two flags. |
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

With no entry `"*"`, a tenant that writes no `max_priority` is capped at the table's `default`: its header can only lower its priority.
So a spec that trusts its callers writes one row: `"*"` with a `max_priority`.
The spec check says so where no caller can claim a value of the table.

A gateway that is started from flags keeps the cap that its flags state.
The spec that it builds writes `"*"` with `max_priority` at the class of `--priority-scheduler-default-max-class`, and one entry for each tenant of its scheduler file.
It writes no `"*"` where that class is `default`: the table's `default` is the same number.
A preset writes no tenant, so under a preset a header can only lower a priority.

A spec that writes no `view.priority` reads the header `x-smg-priority`.
Its values are `system` 200, `interactive` 100, `default` 0 and `bulk` -100.

The table is written once, under `view`, and it is read ahead of the bindings.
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

A queue takes its own priority and every number under it, down to the next queue.
A request whose number is over the highest queue never waits.
A top queue that leaves `priority` out holds every number above the others, so every request may wait.

| The request's priority | Its queue |
|---|---|
| 200 | None: 200 is over the highest queue, so the request never waits. |
| 100 | The queue of priority 100. |
| 50 | The queue of priority 100: the next queue above its number. |
| 0 | The queue of priority 0. |
| -100 | The queue of priority 0. |

**When a request waits.**
A request whose priority has no queue never waits.
One whose priority has a queue waits while every worker of its role is at a limit that the admission writes for that role.
A pair waits while that is so in one of its roles.
Where the admission writes a limit on a load, that is the question that `has-capacity` asks: one test, each worker by itself.

Where the admission writes caps alone, the scheduler also reads the two limits built in, for a request whose filter reads them.

A scheduler that is written holds requests: no key switches it to counting alone.

**How many go at once.**
An example first.
Three workers have capacity and ten requests wait: three go.
The fourth goes once one of the three has been sent, if three workers still have capacity then.
Two requests have left the queue and are not sent yet, so the fourth needs a third worker with capacity.

The rule: one waiting request goes for each worker that has capacity.
The next goes when one of those has been sent, while more workers have capacity than requests have left the queue and are not sent yet.
So the waiting requests do not all go at the moment one worker has capacity.

A pair's request needs a worker of each role, so each role counts by itself.
Take 2 prefill workers and 1 decode worker with capacity, and three pairs that wait.
The first pair goes, and the second waits: the decode role has one worker with capacity, so it lets one pair go.
The second goes once the first has been sent, if a decode worker still has capacity then.
A prefill worker with capacity lets no pair go by itself.

**Who goes first.**
The queue of the higher priority goes first.
Inside a queue the priority number plays no part: the queue's `order` decides.

The scheduler's own keys:

| Key | Meaning | Default |
|---|---|---|
| `retry_after_s` | The range of a refusal's retry hint, in seconds: `min` and `max`. | Required |
| `size` | The most requests held over all queues. | The sum of the queues' sizes |
| `queues` | The queues: 1 to 8. | Required |
| `refusal` | The status and the headers of a queue's refusal: [The refusal](#the-refusal). | Status 429 |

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
An example first.
A load limit of 100 names `request.prompt_tokens`, so a request's own prompt counts against it.
Requests of 60, 30 and 50 tokens wait, in that order.
The worker with the most room has a room of 55: its load is 45.

- `first-fit` sends the request of 30: the request of 60 does not fit, and the 30 is the earliest that does.

- `best-fit` sends the request of 50: it fits, and it leaves a room of 5, the least.

- `smallest-first` sends the request of 30.

| Value | The request that goes next |
|---|---|
| `fifo` | The one that arrived first. No request passes it. |
| `first-fit` | The earliest one that fits. |
| `best-fit` | The one that fits and leaves the least room. |
| `smallest-first` | The smallest one that fits. |
| `tenant-fair` | The tenants by turns. |

A request fits where a worker's load, with the request's own size, is under the limit.
The request's size counts where the limit names a `request.` metric.
`best-fit` measures the room on the worker with the most room, under the tightest limit that names a `request.` metric.
`smallest-first` measures a request by that metric, and by its prompt's tokens where no limit names one.

Under limits that name no `request.` metric every waiting request fits alike.
So `first-fit` and `best-fit` then go as `fifo` goes.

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
| A rate limit in `enforce` mode | The request is over a budget. | 429 |
| The scheduler | A queue is full, or a request waited its queue's `timeout_ms`. | 429 |
| The filter `has-capacity` | Every worker is overloaded, under `refuse_when_all_overloaded: true`. | 503 |

A rate limit's refusal and the scheduler's say that the request met a limit: the caller sent too much, or marked the request as one that may wait.
The filter's says that the workers cannot take the request now.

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
The example is a fragment: the spec also lists the tenant under `tenants` and the label under `view.labels`.

A binding says who, and it names what.
Almost everything that it names is defined elsewhere in the spec.

**Who: `match`.**

| Field | The requests it takes |
|---|---|
| `model` | By the model's id: an exact id, `prefix*`, `*suffix` or `*`. |
| `tenant` | Of one tenant, by its id as the gateway makes it: `auth:<id>`, `header:<value>`, `ip:<address>` or `anonymous`. The spec lists that id under `tenants`. |
| `priority` | By the request's priority: a range from `min` to `max`. |
| `header` | By one request header: its `name`, and any value or one of `values`. |
| `prompt_tokens` | By the prompt's size: a range from `min` to `max`. |
| `uncached_tokens` | By the request's estimated uncached tokens: a range from `min` to `max`. |

`match.priority` reads the request's priority.
It gives the binding no rank: bindings are read in order.

**`uncached_tokens`, with numbers.**
The first binding writes `match: { uncached_tokens: { min: 4000 } }`, for cold prompts.
A prompt of 6,000 tokens whose first 5,000 a worker holds has 1,000 uncached, and the next binding takes it.
The same prompt, held by no worker, has 6,000 uncached, and the first binding takes it.

The estimate is the prompt's size less the deepest prefix that a worker of the request's list holds.
It is taken once a call, ahead of the binding.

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
| `canary` | A second profile that decides a share of the requests. Exactly one of `percent`, `tenants` and `header` chooses the share. |

The rules:

- Bindings are read in order, and the first that matches decides.

- A single request, one that asks for the role `single`, passes over a binding whose plan is `pd-pair` or `epd`.
  It falls to the next binding that matches.
  Which a request is depends on how the gateway serves its model: by single workers, by pairs, or by pairs with encoders.

- A spec writes its bindings of the plans `pd-pair` and `epd` first.
  Nothing refuses the other order: the spec check says in one sentence where such a binding comes behind one of `single`.

- A pair's request passes over no binding.
  Where the first binding that matches it is of the plan `single`, it is refused with 501, as on main, and the refusal's text says the cure.

- One request falls under one binding, and so under one admission.

- Under `override: allowed` a request names its profile in the header `x-smg-policy-profile`.

- A tenant that a binding, a canary or a rate limit names is listed under `tenants`.

**`canary`, with numbers.**
A binding for the model `m` names the profile `live`, and a canary of `{ profile: next, percent: 10 }`.
Of 100 routing keys, `next` decides about 10, and `live` decides the rest.
Their requests all wait in one queue and count under one set of limits.

A canary is a second profile inside its binding.
Its requests keep the binding's admission, sticky rule and labels.
A spec that wants another admission for a share writes a second binding ahead of the first.

## Sessions: a named block

An example first:

```text
view:
  routing_key:
    sources:
      - header: x-session-id
sessions:
  sticky:
    ttl_s: 14400
bindings:
  - match: { model: "*" }
    profile: default
    sessions: sticky
```

A sticky rule keeps the requests of one session on one worker.
Here a request's `x-session-id` header is its session, and an idle session is forgotten after 14,400 seconds.
A request without that header has no key, and is placed afresh.

A rule is written once, under a name, in the top-level block `sessions`.
A binding names the rule that its requests follow.
The filter `has-capacity` decides when a session moves off its worker: [its section](#the-filter-has-capacity) has the rule.

A rule names no key: the spec's `view.routing_key` is the one way to name it.
An issued session id comes back under the first header of `view.routing_key` that accepts its 32 bytes.
The other keys of a rule are main's: [the full spec](full-spec.md#the-spec) lists them.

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
Main reads this block today, with the same keys.

## What a gateway refuses when it runs a spec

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
An admission of these two limits alone is valid: `candidate.in_flight` moves at each send, with no report.

Both limits are caps on requests in flight.
So the filter `has-capacity` reads them and the two limits built in, as today's gates and today's filter do together.
The spec that a gateway builds from its flags writes the two caps and no other load limit.

The decode limit reads each worker's own number, as today's gate does.
A worker that states none is not bound, as today.
The spec that a gateway builds from its flags writes the decode cap so, and a spec file may write a number.

The decode limit gives up one thing against today's gate.
A request of several sub-requests counts once, where today it takes one place for each.

A gateway that runs a spec refuses five flags, as it already refuses the routing flags.
Beside `--policy-spec` a gateway refuses the first three **[built]**:

| Flag | What it does today | What a spec writes |
|---|---|---|
| `--prefill-max-inflight-requests-per-worker` | It caps the gateway's prefill requests in flight on one worker. | A load limit of the role `prefill` on `candidate.in_flight`. |
| `--prefill-queue-size` | It bounds the requests that wait for a prefill worker under that cap. | A queue's `size`. |
| `--prefill-queue-timeout-secs` | It bounds how long such a request waits. | A queue's `timeout_ms`. |
| `--pd-admission-wait-secs` | It bounds how long a pair waits for a free place on its decode worker. | A load limit of the role `decode` on `candidate.in_flight`, and a queue's `timeout_ms`. |
| `--disable-pd-admission` | It switches the gateway's own decode admission off. | Nothing: that admission does not apply under a spec. |

The flags go in four steps, in this order:

1. The spec can say what the flag says.

2. A gateway that runs a spec refuses the flag.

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

These are answers to overload.
Where workers are full and not overloaded, the filter refuses nothing: [The filter `has-capacity`](#the-filter-has-capacity) has the rule.
A request waits only for a limit that its admission writes: the two limits built in make nobody wait by themselves.

A wait has two bounds, and each ends in a refusal.
A queue that holds `size` requests refuses the next one.
A request that has waited `timeout_ms` is refused.

## What changes against main

Main reads the spec that [The policy spec](policy-spec.md) states.
[The full spec in one file](full-spec.md#what-changed-against-the-spec-on-main) has the same changes key by key.

The target spec breaks the format that main reads.
No release has shipped that format, so nothing reads the old layout: a spec is rewritten.
The presets, and the spec that a gateway builds from its flags, are written in the new layout.
A public name of the crate that serves only a key that goes, goes with that key.
The interfaces that a gateway or a plugin builds on stay.

| Part | On main today | In the target design |
|---|---|---|
| Who asks whether a worker is overloaded | Three filters, `not-overloaded`, `has-capacity` and `has-room`, and a binding's `overload` block. | One filter, `has-capacity`. |
| Where the numbers stand | The gateway's flags or a worker's registration, a rule of `has-room`, and a load limit. | Load limits. Today's two defaults stay built in where a spec writes no limit on a load. |
| A load limit's test | Each worker by itself, for the scheduler alone: a filter judges a worker by a rule of its own. | One test for both: the filter `has-capacity` reads the load limits too. |
| Load limits and a scheduler | Load limits may stand with no scheduler. A scheduler needs load limits with a `sent.` metric for each listed non-`encode` role. | Load limits may stand with no scheduler. |
| Where a load limit reopens by default | At `reopen_at_percent: 90`. | At `reopen_at_percent: 100`. A written 90 keeps main's rest. |
| `scheduler.mode` | A scheduler only counts until `mode: enforce` is written. | A scheduler that is written holds requests. |
| Room for a higher queue | `reserved_share`, written on the queue that gains. | `limit_percent`, written on the queue that is limited. |
| `starvation_threshold_ms` | Two jobs: it lets a queue's first request go ahead, and every order but `fifo` needs it. | One job, the first. Half of `timeout_ms` bounds the passing inside a queue. |
| Eviction | A request can be evicted until its answer's first data frame. It is refused with 503, or its stream ends where the head has already left. | It is put back in its queue. `preemptible` says how far an eviction reaches. |
| The default of `preemptible` | Main reaches every request of a lower queue, until its answer's first data frame. | `never`. A spec that evicts today writes `before_first_byte` on the queue that may be evicted. |
| A rate limit | A named tenant may override any amount that its limit states under a gateway that runs alone. A controller refuses the key. | A named tenant may override any of the six amounts. The rest come from the limit. |
| A request of no tenant, at a rate limit | It passes a limit by tenant uncounted. | It counts under one budget that such requests share. |
| A refusal's status | Fixed: 429 for a rate limit and for a queue, 503 for overload. | A block `refusal` at each place. |
| Several gateways with no controller | `share` is `auto` by default. A gateway states its count of gateways only with a mesh or `--router-selector`: under `auto` any other takes the whole. | Under `share: auto` a gateway takes one part in as many as there are gateways. |
| Refusing where every worker is overloaded | A binding's `overload.shed_when_all_vetoed`. | `refuse_when_all_overloaded`, on the filter. |
| A request that is sent anyway, where every worker is overloaded | Past the overload veto the profile's scorers and picker choose; fewest requests in flight remains past the liveness veto, for a sessions rule, or under an assignment picker. | Workers under their cap come first, and the profile's scorers and picker choose among them. |
| A pair's wait for a prefill or decode worker | A line of the gateway's own, set by five flags. Beside `--policy-spec` the gateway refuses the prefill line's three. The decode line stands, so a request can wait twice. | The scheduler's queue: one wait. A gateway that runs a spec refuses the five flags. |
| A decode worker's free places | Each decode worker states its own number, and a request takes one place for each sub-request. | A load limit on `candidate.in_flight`, against the worker's own number by `load.max_running`. A request counts once. |
| The metric that load limits must name | Under a scheduler, a `sent.` name for each listed non-`encode` role; without one, any metric. | A `sent.` name or `candidate.in_flight`, once for each role that writes limits. |
| A binding | It has settings: `overload`, `match.phase` and `match.labels`. It names its profile by two keys. | Who and what: `match`, and the names of things defined elsewhere. One key names the profile. |
| A single request, where the first binding that matches is of `pd-pair` or `epd` | It is refused with 501. | It passes over that binding, and the next that matches decides. A spec writes those bindings first, and the spec check says so where it does not. |
| A sticky rule's key | The rule's own `sticky_header` and `headers`, where the spec writes no `view.routing_key`. Beside that block, a rule that names either is refused. | The spec's `view.routing_key` alone: a rule names no key. A rule's header moves to `view.routing_key.sources`. |
| A tenant that a binding or a canary names | It needs no entry. | It is listed under `tenants`, as a tenant that a rate limit names is. |
