# Rate limit tenants

This page is for an operator who wants to keep one caller from taking more than its part.
Without a limit, one caller's flood can fill the workers for everyone.
A *rate limit* gives each *tenant* its own budget for a minute.
A tenant is one caller, as the gateway knows it ([Who counts as a tenant](#who-counts-as-a-tenant)).

In a policy spec, limits are written in an *admission*: a named block that a binding points to.
A *binding* is the spec's rule that says which requests use which *profile*, and a profile is one way to choose a worker.
Read [The policy spec](policy-spec.md) first.
Its [Admissions](policy-spec.md#admissions) section covers the *hold*, which can hold low-priority requests back while the workers are full.

## What a limit does

1. An admission lists up to four limits, and a binding names the admission.
2. A limit sets at least one rate per minute for requests, tokens of every kind together, or output tokens.
3. Each tenant has its own budget.
   Requests that state no tenant share one budget of the limit's own amounts.
4. Each request is charged once, the first time a worker is sought for it.
   The gateway's own retry adds no charge.
   A [late controller answer](#several-gateways) can leave a charge at both the gateway and the controller.
5. A request over a budget is refused at once, with a wait where a retry can help.

## A rate limit and a load limit

A *load limit* is the admission's other tool, and its hold works by it.
It reads how full a *pool* is, the workers that serve one model, and can make low-priority requests wait while that pool is full.
The two differ like this:

| | A load limit | A rate limit |
|---|---|---|
| What it protects | What a pool can take now. | How fast each tenant may send requests or spend tokens. |
| Whose number | The pool's, against what its workers report. | Yours: no report moves it. |
| A request over it | Waits, where its priority is one that may wait. | Is refused, with a wait where a retry can help. |
| What frees it | Work that ends, at its request's end or once a report says so. | Time: the whole budget refills in a minute. When a request succeeds its charge is corrected, which can give tokens back. |
| Counted over | One model's pool. | Every model that the admission's bindings match. |

## A worked example

<!-- a host that states tenants -->
```yaml
apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
admissions:
  shared:
    rate_limits:
      - requests_per_minute: 600
        tokens_per_minute: 2000000
bindings:
  - match: { model: "*" }
    profile: default
    admission: shared
```

Each tenant's budget is 600 requests and two million tokens a minute, and a request that finds no room in either is refused.
Requests that state no tenant share 600 requests and two million tokens a minute.
The example writes no `burst_s`, so each bucket starts with a minute's amount.
The refill can supply another minute's amount ([How a budget is counted](#how-a-budget-is-counted)).

An admission may have rate limits alone, as here, or rate limits together with load limits.
A binding that names the admission switches both on.
The spec writes only the words that it needs: [Admissions](policy-spec.md#admissions) shows the block with every word.

An older spec may write words that left this block: it is refused at the first of them, one word at a time.
[The field reference](spec-field-reference.md#the-seven-words-of-the-old-layout) says where each went.

Four words of a limit are gone too: `by`, `mode`, `uncached_tokens_per_minute` and `cached_tokens_per_minute`.
A spec that writes one is refused as an unknown field.
Every limit now refuses: a limit that only counted, under `count-only`, refuses once its `mode` is taken out.

A limit that wrote `by: admission` is each tenant's own budget once `by` is taken out.
Under a gateway that states tenants, no limit of this build then caps what all of them send together.
[The target design](design-target-spec.md#rate-limits) adds `shared: true` for that.

Start an SMG gateway with the first example using `--grand-central on --policy-spec FILE`.
Under a controller, give the spec to the controller as described in [Several gateways](#several-gateways).
[Run Grand Central inside the gateway](run-in-the-gateway.md) has the flags, and [Try it in five minutes](try-it.md) shows a start over two mock workers.

## One tenant's own budget

List the tenant's id in the document's `tenants`.
Under the limit's `tenants`, write the amounts that caller needs.

<!-- a host that states tenants -->
```yaml
apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
tenants:
  "auth:research": {}
admissions:
  shared:
    rate_limits:
      - requests_per_minute: 600
        tokens_per_minute: 2000000
        tenants:
          "auth:research": { tokens_per_minute: 20000000 }
bindings:
  - match: { model: "*" }
    profile: default
    admission: shared
```

The tenant `auth:research` gets twenty million tokens a minute.
Its entry leaves requests out, so it keeps the limit's 600 requests a minute.
Every other tenant has the amounts of the first example.
The limit's `burst_s` and the admission's `share` apply to every tenant.

A limit with a named tenant's amounts needs a host that states each request's tenant.
A limit without those entries runs on any host with the engine over worker lists.
If the host supplies no tenant, all requests under the limit spend its one shared budget.
The top-level list of ids alone works on any host.
Writing `max_priority` for a listed tenant also needs priority bands and the engine over worker lists.

An SMG gateway knows a caller as `auth:research` where its tenant API key was given as `--tenant-api-key research:KEY`.
[The tenant and the priority band](policy-spec.md#the-tenant-and-the-priority-band) lists the four forms of a tenant id.

## A limit's fields

| Field | What it holds | Default |
|---|---|---|
| `requests_per_minute` | The budget in requests, from 1 to 4294967295. | No budget |
| `tokens_per_minute` | The budget in tokens of every kind together, from 1 to 4294967295. | No budget |
| `output_tokens_per_minute` | The budget in output tokens, from 1 to 4294967295. | No budget of its own |
| `burst_s` | The [full bucket](#how-a-budget-is-counted) holds this many seconds of each amount, from 1 to 60 whole seconds. | `60` |
| `tenants` | Amounts for individual tenants, by id. Each entry states at least one amount. | Every tenant gets the limit's amounts |

A limit sets at least one of the three amounts, each a whole number.
A request needs room in each amount that applies to its tenant.
The reader refuses any other field in a limit.

The admission's `scheduler` holds the settings of its hold, and switches no limit.
The admission's `share` is the part of each budget that one gateway may hand out ([Several gateways](#several-gateways)).

## How a budget is counted

- Each budget is a bucket: it starts full, a charge takes from it, and it refills evenly, the whole amount in a minute.
- A full bucket holds `burst_s` seconds of the amount: a minute's where the limit does not write the word.
- For example, `requests_per_minute: 600` with `burst_s: 10` passes 100 requests at once from a full bucket, and then 10 a second.
- With several gateways and a `share`, each gateway's bucket is `burst_s` seconds of its own part of the amount.
- So one minute can take the amount and one full bucket more: twice the amount where the limit writes no `burst_s`.
- A request that asks more than a full bucket, and no more than a minute's amount, passes where the bucket is full.
  It is charged whole and keeps that charge where it fails, and the next requests are refused until the refill has paid.
- A request takes one request from the budget and the tokens of its body as the gateway counts them.
  The gateway estimates the size on HTTP and counts token ids on gRPC.
- An `x-smg-routing-tokens` header sets no charge: a limit of tokens reads the body's own size, never that header's ids.
- A request with no token count is charged one request, and no token the first time a worker is sought for it.
- The gateway's own retry, a ticket's turn and a later ask of the same request charge nothing more.
  Neither does a [prefill-decode pair](policy-spec.md#prefill-and-decode)'s decode or a [shadow profile](policy-spec.md#a-shadow-profile)'s decision.
- The admission's limits answer together.
  A request that one refuses charges no limit and takes no ticket or worker.
- A request that is refused later, by the hold or a profile, keeps its charge.
- A request with no tenant spends from the shared budget.
  The gateway counts a body's tokens only beside a tenant.
  So such a request is charged one request and no token the first time a worker is sought for it, and its tokens when it succeeds.

A limit counts 65,536 tenants at most.
Past that, a new tenant passes the limit uncounted, until another tenant's budget has refilled and its counter is dropped.
The first such pass under each document triggers one warning for that limit.

A budget of tokens charges a request's prompt the first time a worker is sought for it.
A gateway that decides by itself corrects the charge when the request succeeds.
It adds the answer's tokens and uses the prompt's true count, where the end states them.
A [controller](#several-gateways) corrects the charge of each request that it decides the same way, when the gateway reports the request's end.
A prefill-decode pair is corrected at its decode's end, and so is an encode request.

A budget of output tokens charges the answer only at its good end.
A long answer can take the output budget into debt.
The limit refuses further requests on that budget until the refill has paid the debt.

Some requests are never given tokens back by that correction, and still pay what they used beyond their stated size.
A request that the gateway retried is one, and a request that waited in the hold across a change of the spec is another.
[The counter](rate-limit.md#the-counter) names each.

## The order of one decision

1. The first binding that matches the request picks the admission.
2. The limits check the request, the first time a worker is sought for it.
3. The hold checks it, where the admission has load limits.
4. The binding's profile chooses the worker.

So a refused request never waits in the hold.
A limit counts requests of every priority: a queue's `priority` lists only the [priority bands](hold-low-priority-requests.md#which-requests-it-holds) that may wait.

## What the client sees

A request refused by a limit gets 429, under the code `policy_rate_limit_exceeded`, with `Retry-After` where a retry can help.

```text
HTTP/1.1 429 Too Many Requests
content-type: application/json
x-smg-error-code: policy_rate_limit_exceeded
retry-after: 1
[...]

{"error":{"type":"rate_limit_error","code":"policy_rate_limit_exceeded","message":"A rate limit of the policy spec in force refused this request: no room in its requests","param":null}}
```

The message ends with the amount that had no room, one of `requests`, `tokens` or `output_tokens`.
Where a controller refused the request, the message names the amount too.
A controller built before its answer could carry the amount sends none, and the message then names no amount.

`Retry-After` gives the longest wait among the limits that refused, rounded up to a whole second and capped at 65535 seconds.
Where the request asks more than the amount for its tenant, no retry helps and the gateway sends no `Retry-After`.
The gateway does not retry this 429.

Under a limit that counts tokens, the gateway asks the worker of every HTTP chat or completions stream for the usage frame at its end.
A client that did not ask for usage reads every event of its stream but that frame.
Behind a worker that then writes a `null` `usage` member on each chunk, that client reads the member.
Where that client states `continuous_usage_stats`, the option stops at the gateway.

## With the gateway's own limiter

The gateway's tenant rate limiter, `--tenant-rate-limit-enabled`, runs with Grand Central on or off.
A request that meets both goes through them in this order.

1. The gateway's own queue for requests over `--max-concurrent-requests`, or its priority scheduler where `--priority-scheduler-enabled` is set.
2. The gateway's own limiter, which charges the request.
3. Grand Central: the spec's limits, then the hold, then the profile.

| | The gateway's limiter | A limit in a spec |
|---|---|---|
| Where it counts | In each gateway's memory, so N gateways give a tenant about N times its limit. | In Grand Central: in each gateway, or once in the service that several gateways ask, for each request that it is asked. |
| A request's tokens | HTTP counts token ids or estimates 1.3 tokens a word. gRPC counts ids. Reported usage settles the charge, except on streamed HTTP answers. | The body's own size, by the same estimate where a gateway states it. The answer's tokens are added at an end that states them. |
| Its keys | A tenant, and at most one rule for the request's model in that tenant's policy. | Each tenant has its own budget under each limit. Requests that state no tenant share one. |
| Its numbers | A file of its own, `--tenant-rate-limit-config`. | The policy spec. |
| Its answer | 429, `tenant_rate_limit_exceeded`. | 429, `policy_rate_limit_exceeded`. |

Only the spec can give the answer's tokens a budget of their own.

A request that passes both is charged in both, against two budgets.
A request that the spec refuses keeps its charge in the gateway's limiter.
A request that the gateway's limiter refuses never reaches Grand Central.

## Who counts as a tenant

The gateway states the tenant that the request's route hands it.
[The tenant and the priority band](policy-spec.md#the-tenant-and-the-priority-band) lists the four forms of a tenant id.

The gateway trusts a tenant header only where it runs with `--trust-tenant-header`.
`--tenant-header-name` names that header, and its default is `x-smg-tenant-id`.
A caller that shows no API key or trusted tenant header is known by its address, where the gateway has one.
Callers known by the same proxy address share that tenant's budget.

No rate limit series or warning names a tenant.
The gateway's access log names the tenant it resolves where `--access-log-fields` lists `tenant`.

## Several gateways

Several gateways can ask one standalone Grand Central service, the *controller*: [Run the service](service.md) covers it.
With no controller, each gateway counts alone.
`share` is the part of each budget that one gateway may hand out: a number, or `auto`, the default.
In this build a gateway states no count of gateways, so `auto` reads the whole.
Set the admission's `share` to one over the number of gateways, or together they hand out that many budgets.

A request can ask more than one gateway's part of a budget.
Where it asks no more than its tenant's whole amount, it passes on a full counter.
That gateway then refuses requests on the same budget until the refill has paid.
A request of the whole amount takes up to one over `share` minutes to pay: four at a `share` of 0.25.
One that asks more than its tenant's whole amount is refused, and no retry helps.

The controller uses the whole amount and counts requests from every gateway against the same tenant budgets.
A gateway there still decides some requests by itself when the controller gives no answer within 5 ms or answers `Busy`.
It counts those requests itself, by `share`, so set `share` there too.
A request of a band that an admission holds waits at its gateway for the controller's answer, or asks again.
The last table of this page says what a change of the controller's leader does.

For requests that fit their buckets, a tenant can spend the controller's full bucket and its refill in one minute.
The gateways together can hand out as much again when their shares sum to one.
With no `burst_s` that is four budgets, and a change to a leader with full buckets can add a fifth.

Where a request asks more than one gateway's part, each gateway can pass one of up to the tenant's whole amount.
With full-minute buckets that minute can reach three budgets and one more for each gateway, or seven with four gateways.
Each such gateway then refuses requests on that budget until the refill has paid.

Under a controller the spec is the controller's: its `--spec-file`, or under `--spec-store` an `ApplyPolicySpec` call.
Each gateway runs what the controller sends, and its own spec until the first one arrives.
Give every gateway the same API keys, `--trust-tenant-header` and `--tenant-header-name`: the controller counts a caller by the tenant id that its gateway states.
A request can be charged twice there: by the controller, and by its gateway where the controller's answer comes behind the gateway's 5 ms wait.

The controller checks every amount times a `share` written as a number in an admission that is on, though it counts the whole amount.
It refuses an amount where that product is under 1.

## Watch a limit

| Series | What it shows |
|---|---|
| `smg_policy_admission_rate_limit_requests_total{admission,rate_limit,result,amount}` | Requests by the limit's answer. The results are `passed`, `refused` and `past-bound`. Only `refused` has the extra label `amount`. |
| `smg_policy_admission_rate_limit_counters{admission,rate_limit}` | The number of tenant counters the limit holds now, up to 65,536. The shared budget takes no place in this gauge. |
| `smg_policy_admission_rate_limit_tokens_total{admission,rate_limit,kind}` | Output tokens reported at charged requests' good ends, under the `kind` `output`. A limit with an output budget for any tenant has one row. |

`rate_limit` is the limit's place in its list, from 0.
On a refusal, `amount` names the first budget with no room, in the order `requests`, `tokens`, `output_tokens`.
The `past-bound` row counts requests from new tenants that pass the limit when its table is full.

A gateway that runs alone watches its spec file, so each change takes force about a second after the file is written.
Under a controller, the controller pushes a changed spec, and no gateway restarts.
A push keeps the spending and counts at the same place under the same admission name.
The new amounts apply at once, including a tenant's own amounts.

When the limit gains its first output budget or loses its last, every budget of the limit starts full.
The limit's rows start from zero there, as a new limit's do, and a scrape reads that as a counter reset.
A new admission name or a list place with no earlier limit starts full.

Under a controller these series stand on the controller's metrics page, and a gateway's page counts only what that gateway decided by itself.
No row names a tenant.
To get rows for one tenant alone, give its binding a separate admission that no other binding names.

## What the spec refuses

| Path | What is refused |
|---|---|
| `admissions.NAME.rate_limits` | A fifth limit. |
| `admissions.NAME.rate_limits[N]` | A limit that sets no amount. |
| `admissions.NAME.rate_limits[N].burst_s` | A value outside 1 to 60 whole seconds. |
| `admissions.NAME.rate_limits[N].tenants` | An id absent from the document's `tenants`, or `*`. In an admission that is on, named amounts under a host that states no tenant. |
| `admissions.NAME.rate_limits[N].tenants.ID` | A tenant's entry that sets no amount. |
| The amount's own path, in the limit or its tenant's entry | Zero, or an amount that the admission's `share`, written as a number, brings under 1 where a binding names the admission. |
| `admissions.NAME` | An admission that a binding names, with no load limit and no rate limit. |
| `admissions.NAME.scheduler` | A scheduler in an admission with no load limit: it holds requests for one. |

For the `share` check, the validator names the first amount under 1 after scaling, checking each limit's own amounts before its tenants' amounts.

## What can go wrong

| What | What happens |
|---|---|
| A tenant retries at once against a refusal. | A refusal charges nothing, and a retry is refused until the budget has room; `Retry-After` rounds that wait up to a whole second. |
| A tenant spends a minute's budget in one burst. | That is allowed where the limit writes no `burst_s`. Write one to bound it; a load limit of the same admission still protects the pool. |
| One caller arrives from many addresses. | Where the gateway identifies the caller by address, each address gets its own budget. |
| A client leaves its stream before the end. | The end states no count, so the answer's tokens are not charged. The request's other amounts still bound its caller. |
| A controller gives no answer. | Each gateway limits alone, by `share`; at the default, as at a `share` of 1, each hands out a whole budget. |
| The controller changes leader. | A tenant can spend one bucket more in that minute: the new leader's buckets start full. With no `burst_s` written, that is one budget more. |
