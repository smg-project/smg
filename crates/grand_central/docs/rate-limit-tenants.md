# Rate limit tenants

This page is for an operator who wants to keep one caller from taking more than its part.
Without a limit, one caller's flood can fill the workers for everyone.
A *rate limit* gives each *tenant*, or a whole group of requests, a budget for a minute.
A tenant is one caller, as the gateway knows it: [Who counts as a tenant](#who-counts-as-a-tenant) says how.

In a policy spec, limits are written in an *admission*: a named block that a binding points to.
A *binding* is the spec's rule that says which requests use which *profile*, and a profile is one way to choose a worker.
Read [The policy spec](policy-spec.md) first.
Its [Admissions](policy-spec.md#admissions) section covers the other half of an admission, its *hold*: it can hold low-priority requests back while the workers are full.

## What a limit does

1. An admission lists up to four limits, and a binding names the admission.
2. Each limit is a budget for a minute: a count of requests, a count of tokens, or both.
3. A limit counts for each tenant, or for the admission as a whole.
4. Each request is charged once, the first time a worker is sought for it; the gateway's own retry is not charged again, and [a controller's late answer](#several-gateways) is an exception.
5. A request over an enforced budget is refused at once, with the time after which a retry can pass.
6. Under `count-only`, the default of a limit's own `mode`, the limit counts what it would refuse, and refuses nothing.

## A rate limit and a load limit

A *load limit* is the admission's other tool, and its hold works by it.
It reads how full each worker of a *pool* is, the workers that serve one model, and can make low-priority requests wait while every one is full.
The two differ like this:

| | A load limit | A rate limit |
|---|---|---|
| What it protects | What a pool can take now. | What a tenant, or an admission, may send in a minute. |
| Whose number | Each worker's, against what that worker reports. | Yours: no report moves it. |
| A request over it | Waits, where its priority is one that may wait. | Is refused, with the time to try again. |
| What frees it | Work that ends, at its request's end or once a report says so. | Time: the whole budget refills in a minute. When a request succeeds its charge is corrected, which can give tokens back. |
| Counted over | Each worker of one model's pool. | Every model that the admission's bindings match. |

## A worked example

In the admission named `shared`, only the second limit pools requests across tenants.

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
      - shared: false
        requests_per_minute: 600
        tokens_per_minute: 2000000
        mode: enforce
      - shared: true
        tokens_per_minute: 30000000
bindings:
  - match: { model: "*" }
    profile: default
    admission: shared
```

Each tenant's budget is 600 requests and two million tokens a minute, and a request that finds no room in either is refused.
The example writes no `burst_s`, so a budget starts with a minute's amount, and one minute can take up to twice that: [How a budget is counted](#how-a-budget-is-counted).
The second limit counts how often all tenants together would exceed thirty million tokens a minute.
It leaves `mode` at its default, `count-only`, so it refuses no requests.

An admission may have rate limits alone, as here, or rate limits together with load limits.
A binding that names the admission switches both on.
The spec writes only the words that it needs: [Admissions](policy-spec.md#admissions) shows the block with every word.

An older spec may write words that left this block: it is refused at the first of them, one word at a time.
[The field reference](spec-field-reference.md#the-six-words-of-the-old-layout) says where each went.

An SMG gateway runs this spec: start it with `--grand-central on --policy-spec FILE`.
Under a controller the spec goes to the controller instead: [Several gateways](#several-gateways) says how.
[Run Grand Central inside the gateway](run-in-the-gateway.md) has the flags, and [Try it in five minutes](try-it.md) shows a start over two mock workers.

## One tenant's own amounts

To give one tenant other amounts than the rest, name it under the limit's `tenants`.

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
        mode: enforce
        tenants:
          "auth:research":
            tokens_per_minute: 20000000
tenants:
  "auth:research": {}
bindings:
  - match: { model: "*" }
    profile: default
    admission: shared
```

The tenant `auth:research` may send twenty million tokens a minute, and its requests keep the limit's 600.
Every other tenant has the limit's two amounts.

- Each amount goes by itself: the entry's where it states one, and the limit's own where it states none.
- An entry states one amount at least, and only amounts that the limit itself states.
- The tenant's bucket and its refill follow its own amounts, under the limit's `burst_s`.
- The spec lists each such tenant under its top-level `tenants`, and `"*"` is no entry under a limit.
- A limit names 65,536 tenants at the most, and a limit with `shared: true` names none.
- A changed amount applies at once, and the tenant keeps what it spent.
  A tenant whose entry is lowered or taken out then waits for the smaller refill: at 2 requests a minute, 900 spent take about 7.5 hours to pay.
- The limit's series count a named tenant with the others: no row names it.

The next section gives one tenant a budget apart from the others, with series of its own.

## One tenant's own budget

To give one tenant a budget of its own, write a binding with `match.tenant` that names another admission.
Put it ahead of the binding with `model: "*"`: the first binding that matches a request decides it.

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
        mode: enforce
      - shared: true
        tokens_per_minute: 30000000
  research:
    rate_limits:
      - tokens_per_minute: 20000000
        mode: enforce
tenants:
  "auth:research": {}
bindings:
  - match: { model: "*", tenant: "auth:research" }
    profile: default
    admission: research
  - match: { model: "*" }
    profile: default
    admission: shared
```

The tenant `auth:research` may send twenty million tokens a minute, with no budget of requests.
Every other tenant keeps the two limits of the first example.
A request of `auth:research` matches the first binding, so the limits of `research` alone count it.
The limits in the admission named `shared` apply only to requests that match the second binding.
A binding may also name no admission: its requests then meet no limit of the spec.

Only requests of `auth:research` reach `research`, so either value of `shared` gives that admission one budget.

An SMG gateway knows a caller as `auth:research` where its tenant API key was given as `--tenant-api-key research:KEY`.
[The tenant and the priority band](policy-spec.md#the-tenant-and-the-priority-band) lists the four forms of a tenant id.

## A limit's fields

| Field | What it holds | Default |
|---|---|---|
| `shared` | `false` gives each tenant its own budget. With `true`, every request of the admission draws from one budget. See [migration from `by`](rate-limit.md#the-spec). | `false` |
| `requests_per_minute` | The budget in requests, from 1 to 4294967295. | No budget |
| `tokens_per_minute` | The budget in tokens of every kind together, from 1 to 4294967295. | No budget |
| `uncached_tokens_per_minute` | The budget in uncached input tokens, from 1 to 4294967295. | No budget of its own |
| `cached_tokens_per_minute` | The budget in cached input tokens, from 1 to 4294967295. | No budget of its own |
| `output_tokens_per_minute` | The budget in output tokens, from 1 to 4294967295. | No budget of its own |
| `input_tokens_per_minute` | The budget in input tokens, cached or not, from 1 to 4294967295. | No budget of its own |
| `burst_s` | The seconds of each amount that a full bucket holds, from 1 to 60: [How a budget is counted](#how-a-budget-is-counted). | `60` |
| `mode` | `count-only` checks and counts; `enforce` also refuses. | `count-only` |
| `tenants` | Amounts of their own for named tenants, by tenant id: [One tenant's own amounts](#one-tenants-own-amounts). | None |

A limit sets one amount at least, of the six, and a request needs room in each.
[A budget for one kind of token](#a-budget-for-one-kind-of-token) covers the last four.

The admission's `scheduler` holds the settings of its hold, and switches no limit.
Its `share` counts for a limit too: it is the part of each budget that one gateway may hand out, and [Several gateways](#several-gateways) covers it.
[One tenant's own budget](#one-tenants-own-budget) shows a binding with `match.tenant` that names another admission.

## How a budget is counted

- Each budget is a bucket: it starts full, a charge takes from it, and it refills evenly, the whole amount in a minute.
- A full bucket holds `burst_s` seconds of the amount: a minute's where the limit does not write the word.
- For example, `requests_per_minute: 600` with `burst_s: 10` passes 100 requests at once from a full bucket, and then 10 a second.
- With several gateways and a `share`, each gateway's bucket is `burst_s` seconds of its own part of the amount.
- So one minute can take the amount and one full bucket more: twice the amount where the limit writes no `burst_s`.
- A request that asks more than a full bucket, and no more than a minute's amount, passes where the bucket is full.
  It is charged whole and keeps that charge where it fails, and the next requests are refused until the refill has paid.
- A request takes one request from the budget, and the tokens of its body as the gateway counts them: an estimate on HTTP, the exact count on gRPC.
- An `x-smg-routing-tokens` header sets no charge: a limit of tokens reads the body's own size, never that header's ids.
- A request with no token count is charged one request, and no token the first time a worker is sought for it.
- These charge nothing more: the gateway's own retry, the turn of a request that waited, the decode side of a [prefill-decode pair](policy-spec.md#prefill-and-decode), and a [compare profile](policy-spec.md#a-compare-profile)'s decision.
- A request that an enforced limit refuses charges no limit.
- A request that is refused later, by the hold or a profile, keeps its charge.
- Requests with no tenant share one fallback budget of the limit's default amounts; named tenant overrides never apply to it.

A limit tracks 65,536 tenants at most.
Past that, new tenants share one overflow fallback budget of the limit's default amounts until another tracked tenant's budget has refilled and its counter is dropped.
A limit with `shared: true` still bounds them all.

A budget of tokens charges a request's prompt the first time a worker is sought for it.
A gateway that decides by itself corrects the charge when the request succeeds: it adds the answer's tokens and uses the prompt's true count, where the end states them.
A [controller](#several-gateways) corrects the charge of each request that it decides the same way, when the gateway reports the request's end.
A prefill-decode pair is corrected at its decode's end, and so is an encode request.
[The rate limit's design](rate-limit.md#build-order) lists what is built and what is not.

Some requests are never given tokens back by that correction, and still pay what they used beyond their stated size.
A request that the gateway retried is one.
A request that waited in the hold across a change of the spec is another, on a limit that the change added or replaced.
So is such a request where a part of its prompt was charged as cached, or where it was put out and queued again.
[The design's counter](rate-limit.md#the-counter) names each.

## A budget for one kind of token

A limit can also keep a budget for one kind of token, beside its requests and its tokens of every kind.
The kinds cost a fleet differently, so each can have a number of its own:

| Kind | What it is | Field |
|---|---|---|
| Uncached input | The part of a prompt that the worker computes. | `uncached_tokens_per_minute` |
| Cached input | The part of a prompt that the worker takes from its cache. | `cached_tokens_per_minute` |
| Output | The tokens of the answer. | `output_tokens_per_minute` |
| Input | The whole prompt: the cached and the uncached parts together. | `input_tokens_per_minute` |

The input's budget is one of its own, beside the budgets of its two parts.
A request needs room in each budget that the limit sets, so a prompt that both parts pass can still be refused by the input's.

- The first time a worker is sought for a request, the gateway estimates how much of its prompt a worker already holds.
- That part is charged to the cached budget, and the rest of the prompt to the uncached budget.
- The estimate is taken where the request's profile reads which workers hold a prompt, as the `cache_aware` preset does.
- With no estimate the whole prompt is charged to the uncached budget: under any other profile, and for a request sent to a prefill worker and a decode worker.
- The input budget is charged the whole prompt every time, with an estimate or none: it reads no part.
- A budget that is charged nothing then refuses the request only while it is below zero: the output budget always, and the cached budget with no estimate.
- When the request succeeds, the counts of the worker's answer correct each budget, where the route reports them: the cached part, the rest, the answer and the whole prompt.
- When the request fails or is given up after a pick, any cached estimate moves to uncached and input is never refunded.
  On gRPC, gathered output and any prompt overrun still charge, even without a prompt count.
- A request that is shed or given up while it waits for a worker keeps its charge as it was.
- A long answer can take the output budget into debt, and the next requests are refused until the refill has paid it.

Size the uncached budget for whole prompts: a prompt that no worker holds is charged whole, and so is every prompt with no estimate.
A charge over `uncached_tokens_per_minute` times the admission's `share` is refused each time, with no time to retry.
Size the cached budget for the part of a whole prompt that a worker can hold: a held part over `cached_tokens_per_minute` times the `share` is refused each time too.
A controller reads no `share`: there each bound is the whole amount.
Until their ends correct it, the requests in flight hold what they were charged on each budget.

Not every route of the gateway reads a cached part.
A gRPC generation states it, and so does an HTTP answer with usage, where the worker writes it.
An HTTP `/generate` answer and an HTTP pair's answer state none: their whole input counts as uncached.

A controller keeps these budgets for each request that it decides: it charges a whole prompt as uncached, and corrects each budget when the gateway reports the request's end.
[What works where](what-works-where.md) lists where each feature runs.

## The order of one decision

1. The first binding that matches the request picks the admission.
2. The limits check the request, the first time a worker is sought for it.
3. The hold checks it, where the admission has load limits.
4. The binding's profile chooses the worker.

So a refused request never waits in the hold.
A limit counts requests of every priority: a queue's `priority` lists only the [priority bands](hold-low-priority-requests.md#which-requests-it-holds) that may wait.

## What the client sees

A request refused by a limit gets 429, under the code `policy_rate_limit_exceeded`, with `Retry-After`.

```text
HTTP/1.1 429 Too Many Requests
content-type: application/json
x-smg-error-code: policy_rate_limit_exceeded
retry-after: 1
[...]

{"error":{"type":"rate_limit_error","code":"policy_rate_limit_exceeded","message":"A rate limit of the policy spec in force refused this request: no room in its requests","param":null}}
```

The message ends with the amount that had no room: `requests`, `tokens`, `output_tokens`, `uncached_tokens`, `cached_tokens` or `input_tokens`.
If several lack room, the message names the first in that order.
When the gateway estimates the cached part, that split determines the amount and retry hint even if the input budget already lacks room.

Where a controller refused the request, the message names the amount too.
A controller built before its answer could carry the amount sends none, and the message then names no amount.
So does a gateway built before an amount, for that amount: its 429 and `Retry-After` stand.

Under `count-only` such a gateway drops a would-refuse of that amount silently: it reads the amount as none.
A gateway that reads the spec itself and is built before a key refuses the spec at that key.
So upgrade every gateway before a spec writes `input_tokens_per_minute`.

`Retry-After` is the wait until every limit that refused has room for the request, rounded up to a whole second.
Where no retry can help, because the request asks more than the limit's amount, the gateway sends no `Retry-After`.
The gateway does not retry this 429.

Under a limit that counts tokens, the gateway asks the worker of every HTTP chat or completions stream for the usage frame at its end.
A client that did not ask for usage reads every event of its stream but that frame.
Behind a worker that then writes a `null` `usage` member on each chunk, that client reads the member.
Where that client states `continuous_usage_stats`, the option stops at the gateway.

## With the gateway's own limiter

The gateway's tenant rate limiter, `--tenant-rate-limit-enabled`, stays as it is, with Grand Central on or off.
A request meets the two in this order:

1. The gateway's own queue for requests over `--max-concurrent-requests`, or its priority scheduler where `--priority-scheduler-enabled` is set.
2. The gateway's own limiter, which charges the request.
3. Grand Central: the spec's limits, then the hold, then the profile.

| | The gateway's limiter | A limit in a spec |
|---|---|---|
| Where it counts | In each gateway's memory, so N gateways give a tenant about N times its limit. | In Grand Central: in each gateway, or once in the service that several gateways ask, for each request that it is asked. |
| A request's tokens | On HTTP a pre-tokenized input's ids, else 1.3 tokens a word; on gRPC the exact count. Corrected to input and output at the end, never for a streamed HTTP answer. | The body's own size, by the same estimate where a gateway states it. The answer's tokens are added at an end that states them. |
| Its keys | A tenant, and at most one rule for the request's model in that tenant's policy. | A tenant, or an admission. |
| Its numbers | A file of its own, `--tenant-rate-limit-config`. | The policy spec. |
| Its answer | 429, `tenant_rate_limit_exceeded`. | 429, `policy_rate_limit_exceeded`. |

The gateway's limiter keeps no budget for one kind of token: [that budget](#a-budget-for-one-kind-of-token) is the spec's alone.
Its input count means what `input_tokens_per_minute` means: the whole prompt, the cached part included.

A request that passes both is charged in both, against two budgets.
A request that the spec refuses keeps its charge in the gateway's limiter.
A request that the gateway's limiter refuses never reaches Grand Central.

## Who counts as a tenant

The gateway works out each request's tenant when it checks who the caller is.
[The tenant and the priority band](policy-spec.md#the-tenant-and-the-priority-band) lists the four forms of a tenant id.

The gateway trusts a tenant header only where it runs with `--trust-tenant-header`.
`--tenant-header-name` names that header, and its default is `x-smg-tenant-id`.
A caller that shows no API key, and no tenant header that the gateway is set to trust, is known by its address.
So such callers behind one proxy share one budget under a per-tenant limit.

No series names a tenant, and no log entry of Grand Central does.
The gateway's access log names each request's tenant where `--access-log-fields` lists `tenant`.

## Several gateways

Several gateways can ask one standalone Grand Central service, the *controller*: [Run the service](service.md) covers it.
With no controller, each gateway counts alone.
`share` is the part of each budget that one gateway may hand out: a number, or `auto`, the default.

Under `auto` a gateway under a controller divides by the controller's count; a gateway alone divides by its mesh's or `--router-selector`'s count, else uses the share it finds.
A gateway that finds its share hands out the whole until its workers report 16 running and waiting.
To hold the budget from the start, set its admission's `share` to one over the number of gateways, or together they hand out that many budgets.

A request can ask more than one gateway's part of a budget.
Where it asks no more than the limit's amount, it passes on a full counter.
That gateway then refuses its tenant, or under `shared: true` every request of the admission, until the refill has paid.
A request of the whole amount takes up to one over `share` minutes to pay: four at a `share` of 0.25.
One that asks more than the limit's amount is refused, and no retry helps.

Under a controller, the controller counts once for every gateway, and reads no `share`.
A gateway still decides some requests itself, for example when the controller answers too late or replies `Busy` without deciding.
It counts those requests itself, by `share`: under `auto` it divides by the controller's count of gateways.
A request of a band that an admission holds waits at its gateway instead: the gateway waits for the controller's answer still due, or asks it again.
The last table of this page says what a change of the controller's leader does.

The controller is not asked about a request for [a model that an external provider serves](rate-limit.md#a-model-that-an-external-provider-serves).
Each gateway counts those itself, by `share`, beside what the controller counts.

At the worst a tenant spends, in one minute, the controller's full bucket and its refill, and as much again at the gateways together.
Without `burst_s` that is four budgets, or five if a new leader missed a burst.
Requests that ask more than one gateway's part raise that minute: each gateway can pass one of up to the limit's amount.
It can then reach three budgets and one more for each gateway: seven with four gateways.
The rate does not rise: each such gateway then refuses until the refill has paid.

Under a controller the spec is the controller's `--spec-file`.
Each gateway runs what the controller sends, and its own spec until the first one arrives.
Give every gateway the same API keys, `--trust-tenant-header` and `--tenant-header-name`: the controller counts a caller by the tenant id that its gateway states.
If the answer arrives after `--grand-central-answer-wait-ms`, both the controller and the gateway can charge the request.
A controller's validator refuses `enforce` where an amount times `share` is under 1 too, though it counts the whole amount.

## Try a limit first in `count-only`

Leave a limit's `mode` out, and that limit only counts:

| Series | What it shows |
|---|---|
| `smg_policy_admission_rate_limit_requests_total{admission,rate_limit,result,amount}` | Requests by answer: `passed`, `refused`, `would-refuse`, `no-tenant`, or `past-bound` (the last two passed on shared fallbacks). Under `refused` and `would-refuse`, `amount` names the short budget. |
| `smg_policy_admission_rate_limit_counters{admission,rate_limit}` | With `shared: true` the limit holds one counter. Otherwise it holds one per tracked tenant (excluding the two fixed fallback buckets) until upkeep drops refilled counters. |
| `smg_policy_admission_rate_limit_tokens_total{admission,rate_limit,kind}` | The tokens of charged requests at any end that states them, by `kind`: `uncached`, `cached` or `output`. Only a limit that sets a kind of token has it. |

`rate_limit` is the limit's place in its list, from 0.
A request that a `count-only` limit would refuse still charges every other limit that has room, so a limit under trial loosens no enforced one.
When `would-refuse` counts the requests you mean to refuse, write `mode: enforce`.
A gateway that runs alone watches its spec file, so each change takes force about a second after the file is written.
Under a controller, the controller pushes a changed spec, and no gateway restarts.

Under a controller these series stand on the controller's metrics page, and a gateway's page counts only what that gateway decided by itself.
No row names a tenant.
To watch one tenant, give it an admission of its own, as [One tenant's own budget](#one-tenants-own-budget) does: that admission's rows are then that tenant's.

## What the spec refuses

| Path | What is refused |
|---|---|
| `admissions.NAME.rate_limits` | A fifth limit. |
| `admissions.NAME.rate_limits[N]` | A limit that sets no amount. |
| `admissions.NAME.rate_limits[N].shared` | A per-tenant limit in an active admission on a host that cannot state tenants. An SMG gateway can state tenants. |
| `admissions.NAME.rate_limits[N].tenants` | An entry under `shared: true`, an entry `"*"`, a 65,537th entry, or an id that the top-level `tenants` does not list. |
| `admissions.NAME.rate_limits[N].tenants.ID` | An entry that sets no amount. An amount of 0, or an amount that the limit leaves out, is refused at its own field. |
| `admissions.NAME.rate_limits[N].mode` | `enforce` in an admission that a binding names, where an amount of the limit or of an entry, times a `share` written as a number, is under 1. |
| `admissions.NAME` | An admission that a binding names, with no load limit and no rate limit. |
| `admissions.NAME.scheduler` | A scheduler in an admission with no load limit: it holds requests for one. |

## What can go wrong

| What | What happens |
|---|---|
| A tenant retries at once against a refusal. | A refusal charges nothing, and a retry is refused until the budget has room; `Retry-After` rounds that wait up to a whole second. |
| A tenant spends a minute's budget in one burst. | That is allowed where the limit writes no `burst_s`. Write one to bound it; a load limit of the same admission still protects the pool. |
| One caller arrives from many addresses. | Each address is a tenant where the caller shows no key. A limit with `shared: true` bounds them together. |
| A client leaves its stream before the end. | On gRPC the gateway charges gathered output and any prompt overrun while keeping the prompt charge and undoing any cached estimate. On HTTP no count is stated. |
| A controller gives no answer. | Each gateway limits alone, by `share`; under `auto`, the default, it divides by the controller's last count of gateways. |
| The controller changes leader. | A standby keeps the [last spending it copied](guarantees.md#replication). It can miss newer charges. With no copy, a tenant can spend another full bucket. |
