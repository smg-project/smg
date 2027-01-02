# A rate limit in a policy spec: a design

[The target design](design-target-spec.md#rate-limits) proposes tenant overrides and a separate budget for requests without a tenant.
Requests with no tenant share one fallback budget of the limit's default amounts, and tenants past 65,536 share another.

**Status: pieces 1 to 11, 13, 17 and 18 of the [build order](#build-order) are built, pieces 12, 14 and 16 in part, and piece 15 is not.
Built: a limit counts, refuses and trues up, in a host's own process and under a controller.
A host's own process and a controller each keep a budget for each kind of token.
A host's own process charges a single request's cached part by estimate, and the wire carries a refusal's amount.
Proposed and not built: a pair's, an encode request's or a controller's estimate.**

A named admission of [the admission step](admission.md) states its `rate_limits`, and this page proposes what a limit there does.
The SMG gateway's own tenant rate limiter stays as it is, and [Beside the gateway's own limiter](#beside-the-gateways-own-limiter) says how the two run together.
[Decisions for the maintainer](#decisions-for-the-maintainer) lists every open choice.
[Rate limit tenants](rate-limit-tenants.md) is the operator's page: how to write a limit, try it and watch it.

Four kinds of tokens, each with a budget of its own, are built in a host's own process and under a controller: [Kinds of tokens](#kinds-of-tokens) defines them.

The problem is one caller that takes more than its part.
A load limit guards a pool and cannot tell callers apart.
So one tenant's flood fills the pool, or the hold that guards it, and every other tenant waits or is refused.
A tenant is the caller that a request belongs to, under the gateway's own key for it: [the spec's page](policy-spec.md#the-tenant-and-the-priority-band) lists that key's four forms.

This design changes two things that the crate's pages state.
Section 11 of [the design](design.md) says that a rate limiter is no part of it: here a spec can write one, beside the gateway's own.
The admission page required a load limit of every admission, and its hold's words with it.
Now an admission may state limits alone, and [The spec](#the-spec) names each row that turned.

## What a limit does

1. An admission lists up to four limits.
   Each is a budget for a minute: a count of requests, a count of tokens, or both.
   It may count the tokens of each kind too, which are uncached input, cached input, output and the whole input.

2. A limit counts for each tenant, or for the admission as a whole.

3. The engine charges a request once, at its first decision: one request, and the tokens of its body as its host states them.

4. A request that its budgets cover goes on to the hold, where its admission has one, and then to its profile.

5. A request over a budget is refused at once, with the time after which a retry can pass.

6. Under `count-only` the engine counts what it would refuse, and refuses nothing.

7. At a request's good end a limit of tokens settles: the answer's tokens and the prompt's true count, less the charge.
   The engine corrects each kind's budget by the counts of the worker's answer.
   An early or failed end carrying gathered counts still charges those output tokens and any prompt overrun without refunding input or confirming a cached estimate.

## What is new

Rows 1 to 9 are built, and [Kinds of tokens](#kinds-of-tokens) says how far rows 23 to 29 are.
No flag is new.

| # | What is new | Recommended |
|---|---|---|
| 1 | A limit sets its scope with `shared`, its amounts per minute and its `mode`. | As [The spec](#the-spec) lists them. |
| 2 | The defaults are `shared: false` and `mode: count-only`. | A limit can be tried beside a hold that already enforces. |
| 3 | Three bounds: four limits an admission, an amount from 1 to 4294967295, and 65,536 tenants a limit. [Cost](#cost) has a host's sum. | These. Past the last, new tenants share one fallback budget of the limit's default amounts. |
| 4 | A use for the kept name `admission-limit`: the engine's refusal under the reason `FlowLimit`. | Yes. Main keeps the name since the admission step's first piece, so no kept name is new. No spec that validates today is refused. |
| 5 | A meaning for a retry hint of zero, under that name alone: no retry helps. | Yes. The gateway then sends no `Retry-After`. |
| 6 | The HTTP response defaults to 429 with `Retry-After` and the code `policy_rate_limit_exceeded`. | Yes. |
| 7 | Two series, with no tenant label. The first counts by `result`: `passed`, `refused`, `would-refuse`, `no-tenant`, `past-bound`. | As [listed](#count-only-and-what-an-operator-sees). |
| 8 | A value and a field on the wire: the client's door keeps `admission-limit`, and an ask states its body's size. No frame or protocol number is new. | Yes. |
| 9 | What a gateway states under a limit: each request's tenant, where main states one only under a spec that reads it, and each prompt's own size. | Yes. [What a gateway states](#what-a-gateway-states) says why. |
| 23 | Three words in a limit: `uncached_tokens_per_minute`, `cached_tokens_per_minute` and `output_tokens_per_minute`. | As [The spec](#the-spec) lists them. `tokens_per_minute` keeps its name and counts the three together. |
| 24 | A third count on a request's end, the cached part of its input: a field `tokens_cached` of the crate's `Outcome`, and the calls `RequestEnd::add_cached_tokens` and `SharedEnd::add_cached_tokens`. | Yes. No name of main moves. An end that states none counts its input as uncached. A batch's readers state their parts through the second call. |
| 25 | A field on the wire for that count, in the contract's `Completed` message. No frame or protocol number is new. | Yes. A plugin's record of a completed lease does not carry it yet: decision 37. |
| 26 | The engine's estimate of a request's cached part at its first decision, where its profile names the workers that hold its prefix: the one fact of [the admission step](admission.md#one-fact-three-readers). | Yes. A limit charges two budgets by it: decision 30. |
| 27 | A changed request to a worker: where an admission that a binding names limits tokens, the gateway asks every chat or completions stream over HTTP for its usage frame. | Yes. The gateway keeps the frame from a client that did not ask for it: decision 35. |
| 28 | The refusal names the amount with no room: a read of the crate beside its typed refusal, a field of the wire's shed, and a word of the gateway's message. | Yes. |
| 29 | One series of tokens by kind, and one label on the first series: the amount that refused. | As [listed](#count-only-and-what-an-operator-sees). |
| 38 | A count-only limit that had no room names its amount to the request's host: a cell lent on the request, and a field of the wire's decision. | Yes. |
| 39 | One word in a limit: `burst_s`, the seconds of each amount that its counter holds. | Yes: 1 to 60, and 60 where left out. Seconds serve every amount and follow `share`; a burst stated as a count would suit one amount alone. |
| 40 | A request that asks more than its counter's bucket and no more than the amount that the limit states: room on a full counter, and a debt for the rest. | Yes. One that asks more than the stated amount is still refused, with the hint zero. |
| 41 | `share: auto`, the default: a host's budget follows the count it states, else the share it finds, or the whole without either. | Yes. Until a first count a limit has room for no request: where it refuses one, the hint is one second. |
| 42 | One word in a limit: `input_tokens_per_minute`, the whole input, cached or not. Its amount on the wire, `LIMIT_AMOUNT_INPUT_TOKENS`, and the label `input_tokens`. | Yes. A budget of its own, beside the two parts' budgets: no part's estimate moves it. |

## Room and budget

**A load limit guards the workers' capacity, and a rate limit guards a budget.**

| | A load limit | A rate limit |
|---|---|---|
| What it guards | What a pool can take now. | What a tenant, or an admission, may send in a minute. |
| Whose number | Each worker's: its capacity, against what it reports. | The operator's. No report moves it. |
| A request over it | Waits for its turn, where its band may wait. | Is refused, with the time to try again. |
| What frees it | Work that ends, at its request's end or once a report says so. | Time: the whole budget refills in a minute. A good end that states its counts can give a limit of tokens some back. |
| Counted over | Each worker of one model's pool. | Every model that the admission's bindings take. |

**One count of requests serves both.**
The engine counts each send once: one request, and its prompt's tokens.
Those are `sent.requests` and `sent.tokens`, the part that a pick puts on its worker under a load limit.
A limit takes one request from its budget as well, and of tokens the body's own size, which a gateway states beside the prompt's.
Both are counted where the engine decides, so one `share` gives each host its part of both, and a controller owns both counts.

## Kinds of tokens

**A limit may give each of four kinds of token a budget of its own.**
The kinds cost a fleet differently, so one number for all of them fits none.

Rows 23 to 25, 27 to 29 and 42 of [What is new](#what-is-new) are built, and row 26 in part.
In its own process a host can estimate the cached part of a single request.
A controller applies all four budgets without an estimate.

The controller's tests check the whole input against the prompt count in a `Completed` frame.
The gateway tests uncached, cached and output budgets under a controller.
A gRPC generation and an HTTP chat each use a `single` binding by tenant in `enforce`.
The gRPC tests also cover uncached input by admission and under `count-only`.

| Kind | What it is |
|---|---|
| Uncached input tokens | The part of a request's prompt that its worker must compute. |
| Cached input tokens | The part of the prompt that its worker takes from a cache: the prefix it holds. |
| Input tokens | The whole prompt: the uncached and the cached input together. |
| Output tokens | The tokens of the answer. |

The uncached and the cached input are the two parts of the input, so a budget of input sits beside the budgets of its parts.
It is charged the body's size, so it needs no estimate, and an end corrects it by the prompt count.

**Each number has two forms**: an estimate ahead of the answer, and a count at the request's end.

| Kind | Ahead of the answer | At the request's end |
|---|---|---|
| Input, whole | The body's own size, as the host states it. | The prompt count of the worker's answer. |
| Cached input | The engine's estimate, where the request's profile names the workers that hold its prefix. | The cached count of the worker's answer, where it states one. |
| Uncached input | The whole less the cached estimate. | The whole less the cached count. |
| Output | Unknown. | The completion count of the worker's answer. |

- **A cached count is a part of the input**, never a number beside it.
  So no sum takes a prompt twice.

- **Where nobody states a cached count, the input is uncached.**
  A limit then charges the dearer kind, and no budget reads low.

- **Tokens that an answer says it wrote to a cache are uncached input**: the worker computed them.

- **A pair's cached count is its prefill's.**
  A decode worker's own cached count is the transfer of the whole prompt, and is not the request's.

- **An HTTP pair states no cached count.**
  Its answer is its decode's, and the gRPC routes alone read the prefill's count.
  So an HTTP pair's input counts as uncached, the dearer kind.

## The spec

A limit is one entry of an admission's `rate_limits` list.
Two tenants can each spend the full amount unless the limit sets `shared: true`.

For one release, a limit still accepts `by: tenant` for `shared: false` and `by: admission` for `shared: true`.
Setting both keys is an error, even when they agree.

Upgrade readers first because older readers reject `shared`.
Grand Central writes `shared: true` even when it reads `by: admission`, and omits the key for per-tenant limits.
Both spellings give the same digest in this build, though older builds may hash an admission-wide limit differently.
To preserve counters on reload, change the spelling without renaming the admission or moving the limit.

| Field | Meaning | Bounds | Default |
|---|---|---|---|
| `shared` | `false` keeps one budget per tenant. With `true`, all requests across the bindings that name this admission draw from one budget. | Boolean | `false` |
| `requests_per_minute` | The budget in requests. | 1 to 4294967295. | Unset: requests have no budget |
| `tokens_per_minute` | The budget in tokens. | 1 to 4294967295. | Unset: tokens have no budget |
| `uncached_tokens_per_minute` | The budget in uncached input tokens. | 1 to 4294967295. | Unset: that kind has no budget of its own |
| `cached_tokens_per_minute` | The budget in cached input tokens. | 1 to 4294967295. | Unset: that kind has no budget of its own |
| `output_tokens_per_minute` | The budget in output tokens. | 1 to 4294967295. | Unset: that kind has no budget of its own |
| `input_tokens_per_minute` | The budget in input tokens, cached or not. | 1 to 4294967295. | Unset: that kind has no budget of its own |
| `burst_s` | The seconds of each amount that a counter holds, which bounds a burst. | 1 to 60. | 60: a minute's amount |
| `mode` | `count-only` judges and counts. `enforce` also refuses. | The two words. | `count-only` |
| `tenants` | Amounts of their own for named tenants, by tenant id. | At most 65536 entries, each overriding one amount of the limit at least. | None |

- A limit may state requests, tokens or both, in the gateway limiter's own two words.
  The admission's `share` serves a budget as it serves each worker's ceiling.

- **A limit may state a kind's budget too**, alone or beside the two.
  `tokens_per_minute` counts every token of a request, whatever its kind.
  A request needs room in each amount that its limit states.

- **`burst_s` bounds a burst.**
  A counter holds that many seconds of each amount that its limit states, so one word serves every amount.
  It counts seconds and not tokens: a changed amount moves the burst with it.
  Left out, the word is 60, and such a limit counts as before.

- **A build from before the word refuses a spec that writes it**, as it refuses every unknown field.
  Its spec in force stays.
  So write the word once every controller and gateway that reads the spec knows it.

- **An admission states `load_limits`, `rate_limits` or both**, and a binding that names it switches both on.
  Its `scheduler` holds its hold's words: they switch no rate limit, and the table below refuses a scheduler with no load limit.

- **With no load limit, a hold's rules fall away.**
  The admission needs neither a `scheduler` nor a `sent.` term.

- **No public field is re-typed.**
  `load_limits` defaults to empty, and a `scheduler` is written only beside a load limit.

- **A tenant's own amounts are written under the limit's `tenants`.**
  It goes amount by amount: the entry's where it states one, and the limit's own where it states none.
  An entry may state only amounts that its limit states: to override an amount for a tenant, state that amount on the limit itself.
  The spec lists each such tenant under its top-level `tenants`, as it lists one that a binding names.

- **A tenant's budget apart is written with bindings.**
  A binding with [`match.tenant`](policy-spec.md#the-tenant-and-the-priority-band) names another admission, and two admissions are two budgets.

- **An admission with no load limit keeps no order.**
  A binding that names it does not count for the hold's rule of one admission, and its bindings may differ in `labels` and in their tallies of sends.
  Two may stand over one model, and one budget may span different workers.

The validator refuses these, each by its path:

| Path | What is refused |
|---|---|
| `admissions.NAME.rate_limits` | A fifth limit. |
| `admissions.NAME.rate_limits[N]` | A limit that states no amount. |
| `admissions.NAME.rate_limits[N].shared` | A per-tenant limit in an active admission on a host that cannot state tenants. |
| `admissions.NAME.rate_limits[N].mode` | `enforce` in an admission that a binding names, where an amount of the limit or of an entry, times a `share` written as a number, is under 1. |
| `admissions.NAME.rate_limits[N].burst_s` | 0, or a number over 60. A fraction is refused at the same path, where the document is read. |
| `admissions.NAME.rate_limits[N].tenants` | An entry under `shared: true`, an entry `"*"`, a 65,537th entry, or an id that the top-level `tenants` does not list. |
| `admissions.NAME.rate_limits[N].tenants.ID` | An entry that states no amount. An amount of 0, or an amount that the limit leaves out, is refused at its own field. |
| `admissions.NAME` | An admission that a binding names, with no load limit and no rate limit. |
| `admissions.NAME.scheduler` | A scheduler with no load limit: it holds requests for one. |

An SMG gateway, a host that links the library and the standalone service run the part of a spec below.
Every number in it is an example.

```yaml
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

Here each tenant may send 600 requests and two million tokens a minute.
The second limit counts requests that would put the admission over thirty million tokens a minute.
It refuses none because its mode defaults to `count-only`.

A host's own process runs the limit below, and so does a controller for each request that it decides.
It gives each tenant four budgets of tokens in place of one:

```yaml
      - requests_per_minute: 600
        uncached_tokens_per_minute: 3000000
        cached_tokens_per_minute: 30000000
        input_tokens_per_minute: 20000000
        output_tokens_per_minute: 400000
        mode: enforce
```

A tenant's prompts may then hold three million uncached tokens a minute and thirty million cached ones, and twenty million in all.
Its answers may hold 400,000 tokens.

## The counter

### The bucket

- **One counter for each limit and key.**
  The key is a tenant's fingerprint, or the admission itself.
  Requests that state no tenant share one fallback counter of the limit's default amounts, and new tenants past 65,536 share another; named tenant overrides never apply to either.
  A counter tracks requests and tokens.
  A limit that states any kind tracks all six amounts.

- **It is a bucket.**
  A counter starts full, at `burst_s` seconds of each of the limit's amounts.
  A charge takes from it.
  It refills evenly, the whole amount in a minute, and never holds more than its bucket.

- **At the default the bucket is a minute's amount.**
  The gateway's limiter counts the same way, so one number means one thing in both.
  Under a shorter burst the two keep one rate, and the spec's limit passes less at once.

- **A request has room where its counter holds what it asks.**
  One that asks more than the bucket, and no more than the limit states, has room where its counter is full.
  It takes its whole charge and owes the rest, and nothing passes until the refill has paid it.

- **Such a request needs `burst_s` under 60 or `share` under 1.**
  At 60 and the whole `share` the bucket is the amount that the limit states.
  A request over that amount stays refused for good, whatever the burst and the share.

- **A request that asks much can wait long.**
  While a key's smaller requests spend the refill as it comes, they pass and it does not.
  Its hint is then the least wait: a limit keeps no turn for a request.

- **One minute can take the amount and one bucket more.**
  A full counter holds its bucket, and that minute's refill brings the amount.
  At the default that is twice the amount.
  With a request over the bucket, the minute can take the amount and that request's whole charge.

- **Under a `share`, one request can take more than its gateway's part.**
  Each gateway passes one request of up to the limit's amount on a full counter: together, as many amounts at once as there are gateways.

- **The rate across those minutes stays the limit's.**
  Each such gateway then refuses that key until the refill has paid what crossed its bucket.
  A request of the whole amount takes up to one over `share` minutes to pay.

- **An end can add to it**: [the true-up](#the-true-up-at-a-requests-end) can leave a debt, which the refill pays.
  Under a short burst the same debt stands against a smaller bucket, so an amount charged at the end closes its limit sooner.

### The charge at the decision

- **One charge a request.**
  It falls at the request's first decision, or ahead of the one pick or the draw that decides its place.
  Retries, recognized tickets, pair decodes and compare profiles charge nothing.
  A canary's request is charged once, under its binding's admission.

- **An ask made again inside one attempt.**
  A host that asks a request again inside one attempt says so (`PlaceRequest::asked_again`), and one that does not is charged again.

- **A retry is known by its attempt.**
  The engine takes a request's first decision from the attempt that its host states.
  A retry that a host states as a first attempt is judged again, and charged again.

- **The limits that enforce answer as one; the rest judge alone.**
  A request that an enforced limit refuses charges no limit.
  Any other request goes on, and it charges each limit that has room for its part.

- **A count-only limit with no room.**
  A count-only limit with no room takes nothing and counts `would-refuse`, whatever the other limits answer.
  Where the request goes on, the limit tells its host the amount: [Count-only, and what an operator sees](#count-only-and-what-an-operator-sees) has the cell.

- **A charge is kept.**
  A request that is shed later, or whose ticket ends, keeps its charge.
  The gateway's limiter keeps its own in the same way.

- **Tokens at the decision.**
  A limit charges the body's own size, as its host states it.
  A request that states none is charged one request and no token.

- **The kinds at the decision.**
  Where a request's profile names the workers that hold its prefix, the engine estimates the cached part: the deepest prefix that one of them holds.
  A limit charges that estimate to its cached budget, and the rest of the body to its uncached one.

- **The estimate is taken ahead of the pick**, among the workers that the request can go to.
  Where the pick is another worker, the charge stays the deepest holder's part, and the end corrects each budget by the counts it states.

- **A host's own process takes it for a single request**, at the first ask of a new arrival.
  A pair and an encode request are charged with none, and a controller takes none.

- **With no estimate, the whole body is uncached.**
  That is so under a profile that names no holders, and for a request that states no size.
  The uncached budget then carries each request's cached part until its end.

- **If no worker meets a hard demand**, placement can stop before the cache lookup.
  If the rate limits pass the request, they charge the whole body as uncached.

- **Why the estimate.**
  Take prompts of 100,000 tokens with 95,000 cached, under three million uncached tokens a minute.
  By their true counts that is 600 requests a minute.
  Charged whole, with answers of twenty seconds, the caller is refused past about 90.

- **Output at the decision.**
  Nobody knows an answer's length, so a decision charges no output.
  It tests one thing: that the output budget is not in debt.
  With no estimate the cached budget takes the same test.

- **An early refusal can skip the cache lookup** only if all required host counts are known and each cached and uncached budget can fit the whole body.
  This includes `count-only` budgets.
  Otherwise the engine needs the split even if another budget has run out.

- **If a new tenant finds a full table**, the early check leaves the decision until after the estimate.
  A sweep can free a slot and another request can spend the tenant's budget before the other limits answer.

### The true-up at a request's end

- **Tokens that the routes report.**
  On main the gRPC routes report a lease's tokens, and under a limit of tokens so do the HTTP routes that piece 4 names.
  A route that reports none leaves a gateway's budget of tokens a budget of prompt tokens.

- **Tokens at the end.**
  At a good end that states its counts, a limit settles: the output's tokens and the prompt's true count, less its charge.
  It trues up only a request that it charged.
  It can give back, or leave a debt that the refill pays.

- **What an end gives back is exact while that much of the budget stays spent** from the request's charge on.
  Where less stayed spent and the budget was charged again, it gives back what the refill had already paid.

- **The limit then passes that much more than its budget**, for each request that ends so.
  That is at most what the decision charged that request too much.

- **Who tells the end.**
  Under a spec that states a limit of tokens, a placement that holds a lease asks its host for the request's end: `Placement::owes_events` answers `true`.
  The host states the request's counts on that end, and the true-up hears them there.

- **Under a controller the end is a frame.**
  A `Completed` frame states the request's counts, and the controller trues its limits up by them.
  It finds the request's charge under the lease that it filed for it.
  Two requests of one seed keep a charge each there.

- **A kind's budgets under a controller** are corrected by the frame's cached part too.
  An end that states no cached part leaves the whole input uncached.

- **A placing call's later decision** settles by the size it states, and gives back and takes, where that call asked the request first.
  So does a ticket's turn, at its first decision and under the spec that issued its ticket.

- **An estimate stands in a request's first charge alone.**
  A retry and a call's later decision are handed no word of it, and settle as with no estimate.
  The end ahead of either stated no count, and moved the estimated part to the uncached budget.

- **A ticket keeps the part charged as cached.**
  When the request ends, that estimate affects the correction to the cached and uncached budgets alone.
  Where a host's own ticket expires inside its turn's decision, the ticket filed in its place keeps the same charge.

- **A retry is given nothing back**, in any counter: its end only takes what the request used beyond the size it states.
  So it is for a later decision of a turn's call.

- **So it is for an ask made again inside one attempt.**
  In an SMG gateway the one such request that is trued up is a pair that waited for a prefill slot, under the prefill admission.
  A single request is asked once.

- **The engine cannot tell that the limits in force charged such a request.**
  A spec may have brought a limit of tokens behind its first decision, and that limit never charged it.
  So the engine errs toward refusing: no limit gives back what it may never have taken.

- **A retry that states no size** is trued up by its output alone.
  Its prompt was charged at its first decision, or never where no attempt stated one.

- **Each of these ends settles every limit of tokens that can read its request.**
  It cannot tell which of them charged that request.
  So where it gives back, a count-only limit that had no room is corrected as if it had charged the request.

- **Which ends settle.**
  A pair settles at its decode's end.
  An end that states its output and no prompt takes the output, and the prompt's charge stands.
  A request with an item to encode settles at its pair's decode's end too.

- **A controller settles the same ends.**
  A pair that it decides settles at its decode's `Completed` frame, and so does a request with an item to encode.

- **Which ends keep the charge.**
  An end with no counts keeps it, and so does a request given up.
  An unclean end carrying gathered counts keeps the prompt's charge (adding any prompt overrun) and charges the gathered output tokens.
  A pair whose decode never went is given up at its prefill's last word.

- **Such an end undoes an estimate.**
  A retry settles against a wholly uncached body, so an unclean end confirms no cached part, even one its counts state.
  Each limit moves the part that the decision charged as cached to its uncached budget, whether or not the end carried counts or a prompt count.
  The charge then stands as with no estimate.
  A request that is given nothing back keeps the cached charge as well.

- **A request with no pick keeps its split.**
  One that is shed behind its charge has none, nor has one whose ticket ends with no turn.
  Nothing then moves the part charged as cached.

- **Two more ends true nothing up at a controller.**
  One comes under a lease that its deadline released ahead of its dispatch, and one under an id that its gateway minted itself.

- **What stands until the end.**
  The engine keeps the word of a charge under its request's key: 16 bytes, beside a held request's part and under the same lock.
  Each request's last word ends its record, and a request that is refused, shed or handed a ticket leaves none.

- **What stands at a controller.**
  Until its filing the word waits with the deciding thread: under no seed, and no lock.
  The filing keeps it under the lease's number.
  A pick that is filed no lease keeps none, and a frame that faults leaves none.

- **The locks of that word.**
  The engine takes one where the word is kept.
  It takes one more at each word that can end it: a single's end, a pair's prefill's last word and its decode's end.
  A controller takes that one at its filing, for a charged request alone.

- **A pair that sends its decode later** takes two more locks: where its word is set apart, and where its decode goes.

- **The table of those words** holds the requests that are out under a limit of tokens, so a host's bound on its requests in flight bounds it.
  A record whose lease tells no end stands until the next spec is applied.

- **A spec pushed under a request.**
  A request sent under an earlier spec is not trued up: it pays the size it stated, as its decision split it, whatever its end.
  Its retry is given nothing back.

- **A held request that takes its turn behind a push** gets its unused tokens back on each limit that charged it and whose counter the push carried over.
  A new token budget on a limit counts as added, whatever the limit's other budgets do.

- **Such a turn gets nothing back** on a limit that the push added or replaced, for another tenant or size, or under a controller's later term.
  So it is on every limit if an ask of it was charged with a cached part, or if it was put out and queued again.

- **The ticket keeps the charge**, for one more take of the ticket file's lock where the request is held.

### The kinds at the end

- **The third count is the cached part of the prompt.**
  The cached budget takes that count, the uncached budget takes the rest and the input budget takes the whole prompt, each less its original charge.
  The output budget takes the output.

- **A correction runs both ways**, but for the requests that are given nothing back.
  It gives back where the decision charged too much, and takes where it charged too little.

- **A limit by tenant keeps 16 tables.**
  One that routed a new tenant to the overflow fallback bucket gives nothing back to a ticket's turn or a call's later decision.

- **That table may never have counted such a request.**
  It gives nothing back until the host starts again, or a pushed spec drops that limit's counters.
  It still takes what such a request used beyond its stated size.

- **A budget in debt has no room.**
  A request that draws on it is refused until the refill has paid, and every request draws on the output budget.
  So a long answer is paid for by its caller's next requests, never by the answer itself.

- **An end that states no count keeps the charge.**
  The charge stands for an HTTP disconnect, a zero-token failure, or an answer without usage.
  An unclean end with gathered counts, as on gRPC, charges those output tokens and any prompt overrun without refunding the prompt or confirming a cached split; any cached estimate still moves to uncached, with or without a prompt count.

- **An end may state its output and no input.**
  A limit then takes the output alone, and all input budgets keep the decision's charge.
  A `/generate` stream whose frames name an `index` ends so.

### A counter's life

- **A forgotten counter is a full one.**
  A counter that has refilled is dropped.
  A limit counts 65,536 tracked tenants at most.
  Past that, new tenants share one fallback budget of the limit's default amounts until a tracked counter is dropped.

- **A pushed spec.**
  A counter carries over by admission name and list position if the limit keeps its scope and counter size.
  A changed amount applies at once.
  A limit that is inserted or reordered takes the spending of its new place.

- **A changed `burst_s` applies at once**, as a changed amount does.
  A counter that spent more than a shorter bucket holds is then in debt, until the refill has paid.

- **A named tenant's changed amount applies at once too**, and so does an entry that comes or goes.
  The tenant's counter carries over: it holds what the tenant spent, under whichever amounts.
  The spec in force pays a counter the time ahead of the push by the amounts that its tenant had then.

- **A name that leaves.**
  A counter whose admission's name or limit's place a pushed spec lacks is dropped.
  A name that comes back starts with full counters.

- **A limit that gains its first kind, or loses its last.**
  It starts with full counters, and its series count from zero.
  A limit that states a kind keeps another slot, and no counter crosses between the two.

## One decision's order

1. The match picks the binding, and so the admission.

2. **The limits**, at a request's first decision.
   A request over an enforced budget is refused.
   Any other goes on, charged in each limit that has room.

3. **The hold**, where the admission has load limits.
   A request of a held band passes and books its part, takes a ticket, or meets the cap.

4. The profile places the request.

- **The budget comes first.**
  A request that a limit refuses takes no ticket and no room.
  A request that waits was charged when it took its ticket, so a tenant's enforced budget bounds its tickets.

- **A limit counts every band.**
  A queue's `priority` names the bands that may wait, and it is the hold's word.

## The answer

**The engine sheds the request**: with the reason `FlowLimit`, under the name `admission-limit`, and with a retry hint.

- The reason is the one a full queue has: its doc names a queue at its limit and a rate limit's budget.
  The name stands beside the hold's `admission`.
  A host answers by the name: the hold's cap sheds under the same reason.

- The hint is the seconds until every limit that refused has room for the request, from 1 up, and it stops at 65535.
  For a request that asks more than the bucket, that is a full counter.

- Under this name alone, zero says that no retry helps: the request asks more than the amount that the limit states, whatever `share` the host reads.

**The SMG gateway defaults to 429** with `Retry-After` and the code `policy_rate_limit_exceeded`.
A zero hint sends no `Retry-After`.
The gateway's own limiter answers 429 under `tenant_rate_limit_exceeded`, so a client can tell the two apart.

That answer is built, and so is the shed that it answers: an engine sheds under the name since build piece 7.
A route reads a limit's refusal and its hint through one typed read of the crate, `Unplaced::refusal`, where a zero hint reads as no retry.
The gateway never retries a rate limit's refusal, even when the status would normally trigger a retry.
Every other shed is answered as before.

**A limit may state how its refusal is answered**, in a block `refusal`: a `status` from 400 to 599, and `headers` added as written.
The engine hands the request's host the block of the limit whose amount had no room, beside the refusal.
The host lends a cell on its request, `PlaceRequest::refusal_block_kept`, and reads the block there: `PlaceRequest::refusal_block`.
A limit without a block returns 429 with no extra headers.
A refusal names an amount and no limit, so the limits in `enforce` of one admission that state one amount answer alike.

The SMG gateway declares `answering_refusal_blocks` and uses the limit's status and headers.
The standalone controller also declares `answering_refusal_blocks` and sends the limit's block on `Decision.refusal` when a rate limit refuses a request; older controllers omit it and the gateway falls back to 429 with no extra headers.

**The refusal names the amount that had no room.**
It is requests, tokens, output tokens, uncached tokens, cached tokens or input tokens, and the first in that order where several had none.
The gateway's message carries the word, under the same code.
A budget in debt has room again once the refill has paid it, and the hint counts to then.
The amount named and the hint can differ: with no request left and more tokens than the limit states, the refusal names `requests` and its hint is zero.

That is built in a host's own process and under a controller, for each amount that a limit states.
The engine's shed carries the amount, as `Shed::amount`.
A decision record kept by a spec's `explain` sample writes it in JSON as the shed's `amount`, in the contract's word: `LIMIT_AMOUNT_TOKENS` for tokens.
Where a host lends a cell on its request, `PlaceRequest::refusal_amount_kept`, a placing call writes the amount there, and the host reads it beside the typed refusal: `PlaceRequest::refusal_amount`.
The message ends in `: no room in its requests` or names `tokens`, `output_tokens`, `uncached_tokens`, `cached_tokens` or `input_tokens` instead.

A refusal that a controller makes names its amount at the gateway too: the wire's shed carries it, as `Shed.amount`.
A controller older than that field sends none, and its gateway's message then names no amount.

When the engine estimates the cached part, it uses that split for the amount, the retry hint and each limit's counts, including `count-only`.
With 40 input tokens left at 100 per minute, a fully cached 60-token prompt needs 12 seconds of refill.
It asks nothing of the uncached budget, even if that budget is only 50 per minute.
If either part exceeds its enforced minute budget, no refill can admit that split and the gateway omits `Retry-After`.

## Beside the gateway's own limiter

[Rate limit tenants](rate-limit-tenants.md#with-the-gateways-own-limiter) says in what order a request meets the two limiters and what each refusal keeps: the rows below are the design's own.

- **The gateway's limiter counts no kind.**
  It keeps its two amounts, its estimate and its settlement as they are.

| | The gateway's limiter | A limit in a spec |
|---|---|---|
| Where it counts | In each gateway's memory. N gateways give a tenant about N times its limit. | In the host's engine. Under a controller, once for every gateway, for each request that it is asked. |
| What passes at once | A minute's amount. | `burst_s` seconds of each amount: a minute's at the default. |
| A request's tokens | On HTTP a pre-tokenized input's ids, else 1.3 tokens a word; on gRPC the exact count. Trued up to input and output, but never for a streamed HTTP answer. | The body's own size, by that same estimate where a gateway states it. The output's tokens come with the lease's end. |

## In a host's own process, and under a controller

**In a host's own process** the engine keeps the counters.
Gateways with no controller each count alone.
Where they state no count, set `share` to one over their number, or together they hand out that many budgets.
Set so, each can still pass one request of up to the limit's amount on a full counter.

**Under `share: auto`**, the default, a host's budget is one part of the amount, of as many as the hosts it states.
A changed count sets each budget anew at the engine's upkeep, and a counter keeps what it spent.
A larger part gives room at once; under a smaller one a counter over its bucket has no room until the refill has paid.
Until a first count, a limit has room for no request under its first amount: where it refuses one, the hint is one second.
A request that asks more than the limit states keeps the hint zero.

A host that says neither `stating_hosts` nor `finding_share` is one host alone, and its budget is the whole amount.
An SMG gateway states its count under `--router-selector` or a mesh, else finds its share from workers' load once averaging 16 in flight.
One under a controller's address is one host alone under its own spec.

**Under a controller, the controller keeps one counter for every gateway.**
It charges a request at the ask that it decides, and a limit in `enforce` refuses the request there.
Each budget is the limit's whole amount: the controller's count reads no `share`.
Its validator still refuses `enforce` where an amount times a `share` written as a number is under 1, a limit that it could count whole.
Each gateway under it would refuse that spec, and keep the one before it.

**A `Completed` frame with counts trues the controller's count up**, on clean and early ends alike (with unclean ends keeping input reservations and undoing cached estimates).
That end is a single request's, or the decode's of a pair or of a request with an item to encode.
[The counter](#the-counter) names the ends that settle there and those that keep the charge.

**A gateway's own engine** counts what the gateway decides alone, by `share`: a request with no answer in time, and every road that is not asked yet.
Under `share: auto` in a spec that the controller pushes, a gateway's part is one of as many gateways as the controller counts.
Where the spec writes a number, set it to one over the number of gateways.
Each side's counter holds `burst_s` seconds of its own budget: the controller's of the whole amount, a gateway's of its `share`.

A tenant's rate is then two budgets a minute at most: the controller's, and the gateways' together.
In one minute the two can hand out two budgets and two buckets, by [the bucket's rule](#the-bucket): a full counter and its refill at each.
At the default that is four budgets.
A leader change can add another bucket if the new leader missed a burst.
A debt that an end leaves comes on top: it is bounded by the requests in flight, as [What can go wrong](#what-can-go-wrong) says.

That sum holds while no request asks more than a gateway's part.
One that does passes on a gateway's full counter, up to the limit's amount, beside that gateway's refill.
So with N gateways the minute can reach N + 3 budgets: two of refill, the controller's full counter, and one at each gateway.
The rate stays two budgets a minute: each such gateway then refuses that key until the refill has paid.

- One value and one field are new on the wire.
  The value is the shed's name: the client's door keeps `admission-limit` among the names it reads, as it keeps `binding`.
  A door without it reads `controller`, and its gateway answers 503, as today.

- The field states the body's own size on an ask, beside the prompt's (`DecideRequest.body_tokens`).
  A limit of tokens reads it where the controller counts, and nothing else does.
  A gateway older than the field states none: its requests are charged no token.

- The wire has a field for a request's tenant, size, attempt and phase, and for a lease's token counts.
  A gateway fills the size, attempt and phase.
  It fills a tenant under a spec that reads one (piece 6), and the token counts on the routes that piece 4 names.

- The contract's `Completed` message carries a lease's cached part, and a controller's stages hear it.
  A gateway states that part where its worker's answer does, as [What a gateway states](#what-a-gateway-states) lists the roads.
  A controller that reads no cached part takes the whole input as uncached.

- The wire's shed names the amount with no room, as `Shed.amount`: a reader takes a value that it does not know as none.

- The wire's decision names the amount that a count-only limit lacked, as `Decision.would_refuse`.
  A sender older than the field states none, and a reader takes a value that it does not know as none.

- Proposed: an ask carries no estimate, and the controller takes one from the block hashes that the ask states.

- A leader samples spending when a standby joins, when the policy changes and once a second while the stream runs.
  A standby applies each changed limit before reporting sync.
  It carries over spending and debt, with the usual refill, for each tenant or for the whole admission.

- A change of leader can lose charges or refunds after the last sample the standby applied.
  Without a matching copy, a limit starts full or keeps its own earlier spending after refill.
  Both replicas must support copies.
  Fallback spending travels only to standbys that advertise `x-smg-rate-limit-fallbacks: 1`; older copy-capable standbys omit that header and receive tracked tenant rows alone during rolling upgrades.

- What a gateway decides alone reaches no controller's count.
  A request whose answer came behind its ask's wait may be charged twice: at the controller and at its gateway.

- A held band's request waits for its controller: a gateway keeps the request's first ask on its own ticket, and sends no second frame while that ask is out.

- A lost answer can cost a second charge if the session ends after the decision and the gateway asks again.
  A client that leaves keeps its charge.

- A standby copies spending without the queue tickets.
  When a gateway resubmits a queued request after promotion, the new leader can charge it again.
  If the first charge exhausted the budget, the new leader can refuse that same request.

- A pick that is given up is asked no second time: the gateway's own engine decides that request.
  That is a pick behind its lease's dispatch deadline, or one with no target to send to.
  Its gateway's limits charge that request no second time: the controller's charge stands.

### A model that an external provider serves

A request for such a model goes to the provider's router, which picks the worker without the engine.
The gateway charges it first, in the rate limits of the admission that its binding names.
Over a limit in `enforce` it is refused as any request is, and the provider is not called.

- **It is charged once, ahead of the call.**
  A limit of tokens charges the gateway's estimate of its input.
  The provider router's retries are inside that charge, and the charge stands after an error.

- **On `/v1/responses` the answer corrects that charge**, whole or streamed, with a tool loop or without.
  The usage that the provider states takes the place of the estimate, stored history that it read included.
  A tool loop calls the provider several times: each further call is added, as soon as the gateway has read its end.

- **A request that a worker's router handed back** after it paid there is only corrected upward.

- **On every other route the estimate stands.**
  The output is not counted there, whatever usage the answer states.
  So `tokens_per_minute` bounds less than the provider bills.

- **What each budget of tokens takes.**
  Ahead of the call, `tokens_per_minute`, `input_tokens_per_minute` and `uncached_tokens_per_minute` take the estimate.
  `cached_tokens_per_minute` and `output_tokens_per_minute` take nothing until an answer corrects the charge.
  They refuse such a request only while they are in debt.

- **A call that states no usage changes nothing.**
  That is an error, an answer that failed, whole or streamed, a stream that is cut ahead of its last event, or an answer whose caller leaves ahead of its end.
  A first call without a usage leaves the estimate, and the later calls of its tool loop are added to that.
  A later call without one is not counted.
  With `store` on and no tool loop, a stream goes on without its caller, and counts.

- **At the tool call limit**, that of `max_tool_calls` or the gateway's own, the client gets its answer at once.
  The gateway reads the provider's stream on for up to 30 seconds, for the usage of that call alone.
  A call that takes longer states none.

- **An event that does not end within 8 MiB** in a provider's stream leaves that call without a usage.
  The client still gets the whole event.

- **Behind a spec pushed under the request** a call that ends later is not counted, as for a worker's request.

- **A request that the provider's router declines with 501 is charged as well.**
  That is one on `/v1/chat/completions`, `/v1/responses`, `/v1/messages` or `/v1/interactions` which that router does not serve.
  On any other route the gateway answers 501 itself, and charges nothing.

- **Without a controller it spends the budget that local models spend**, where one admission takes both.
  To keep the two apart, bind the provider's models to an admission of their own.

- **Under a controller there are two budgets.**
  A local model's request spends the controller's count.
  A provider's request spends its own gateway's part, by the limit's `share`, and the controller is not asked.
  Together they can pass more than one budget a minute.

- **Only the rate limits apply.**
  The admission's hold and load limits are not asked, so such a request never waits.

- **A realtime session that a provider serves is not limited.**

## What a gateway states

**The tenant.**
A limit by tenant needs each request's tenant.
On main a gateway states one only under a spec that reads a tenant.
It states the fingerprint of its canonical tenant key, the key that its own limiter counts by.
A limit by tenant asks it for every request, on every route.

An unauthenticated caller with no [trusted tenant header](policy-spec.md#the-tenant-and-the-priority-band) is keyed by its connection's address, so such callers behind one proxy share one budget under a limit by tenant.

Why the fingerprint: the engine needs who a caller is, and never the caller's text.
A fingerprint is eight bytes and no copy.
It keeps an address or a key's hash out of the engine's records and a controller's memory, and it is the form that main's gateway states.
The cost: no series and no log line can name a tenant.

**The size.**
A gateway that can send a request on unread states a prompt's size where a stage of the spec asks, as a `sent.tokens` term does.
That size is the count of the token ids that a request states, else its text's bytes over four.
A limit of tokens asks for a second size and leaves the first: the body's own, as the gateway's limiter counts it, an estimate on HTTP and exact on gRPC.
Where a stage asks, the gateway states this of a prompt on main:

| Road | What it states of a prompt |
|---|---|
| HTTP, a typed route | A pre-tokenized body's token ids on `/generate`, and on a pair's `/v1/completions`. Else the text: for ids to one worker's `/v1/completions`, their decimal text. |
| HTTP, a batch | The first prompt alone on `/generate` and on a pair's `/v1/completions`. To one worker's `/v1/completions`, every prompt: texts joined, ids as decimal text. |
| gRPC | The prompt's token ids, exact. |
| HTTP, with an `x-smg-routing-tokens` header | That header's ids in place of the prompt's, 512 at most. To one worker, such a request can pass with its body unread. |
| The realtime selection | Nothing. |

A batch on `/generate` and on a pair's `/v1/completions`, ids as decimal text, the header's road and the realtime selection state no true size.
On the header's road a caller's own number would set its charge.
So under a limit of tokens the gateway states the body's own size beside the prompt's, where its own limiter charges the route, and the limit alone reads it.
It is a batch's whole size, ids by their count, and the body's where a header states ids.
The realtime selection has no prompt to state: its tokens come at its lease's end.

**Three counts at a request's end.**
A gateway states the counts of its worker's answer: the input, its cached part and the output.
On gRPC it states them wherever its spec takes an end, and on HTTP only under a spec that states a limit of tokens.
A limit of tokens takes that end, as a stage that hears it does.

| Road | What a worker's answer states |
|---|---|
| gRPC, a generation | The three counts, on every frame, including early disconnects and errors. The cached part is the latest per choice, greatest across choices, or a pair's prefill hit. |
| gRPC, embeddings and classify | The input alone. |
| HTTP, an answer with usage | The input and the output, and the cached part where the worker writes it. A pair's answer is its decode's, whose cached part is the transfer: none is read. |
| HTTP, a whole `/generate` answer | The input and the output. Its cached part is not read yet. |
| HTTP, a `/generate` stream | The output, and the input too where one sample alone ends and its last frame names no `index`. Its cached part is not read yet. |

A cached part that an answer does not state is zero, and the input that it states then counts as uncached.
A cached part greater than its input is held to the input, so an answer that states no input states no cached part.

**The usage frame.**
A chat or completions stream over HTTP states its counts by its usage frame alone.
Where an admission that a binding names limits tokens, the gateway asks the worker for that frame, and keeps it from a client that did not ask.
A kind's budget asks it as `tokens_per_minute` does.
Both are built, since build piece 13: to one worker, and to the decode side of a pair.

The ask is as wide as the spec: every chat or completions stream over HTTP is asked, whichever its binding.
A stream is asked where no binding names that admission too.

The gateway asks for the frame alone, and passes every other chunk on as its worker wrote it.
Behind a worker that then writes a `null` `usage` member on each chunk, a client that did not ask reads that member.
It still reads no usage frame at the end.
Where such a client states `continuous_usage_stats`, the gateway does not send that member on: beside the frame it would put usage on every chunk (`the_ask_keeps_a_clients_other_stream_options`).

No other road needs the ask: gRPC states the counts on every frame, and the responses, messages and `/generate` streams state theirs unasked.
An HTTP stream whose client leaves states nothing, so an output budget charges nothing for it.
A gRPC stream that disconnects or errors mid-stream reports the counts gathered so far.

## Count-only, and what an operator sees

[The metrics page](metrics.md#admissions) says what each series and label counts, and [Rate limit tenants](rate-limit-tenants.md#try-a-limit-first-in-count-only) says how an operator tries a limit.
The table stays for the decisions that cite it, and the rows under it are the design's own.

| Series | What it shows |
|---|---|
| `smg_policy_admission_rate_limit_requests_total{admission,rate_limit,result,amount}` | Requests at their first decision, by a limit's answer: `passed`, `refused`, `would-refuse` under count-only, `no-tenant` when passed on the shared no-tenant fallback budget, or `past-bound` when passed on the shared overflow fallback budget past 65,536 tenants. |
| `smg_policy_admission_rate_limit_counters{admission,rate_limit}` | The tracked counters that a limit holds now (excluding the two fixed fallback buckets). |
| `smg_policy_admission_rate_limit_tokens_total{admission,rate_limit,kind}` | The tokens of a limit's charged requests at their ends, by kind, for a limit that states a kind. |

- `rate_limit` is the limit's place in its list, from 0.
  No label names a tenant: tenants have no bound.
  A limit with room counts no result for a request that another limit refuses.
  A `no-tenant` or `past-bound` count marks a request that passed on its shared fallback budget; one that exceeds that fallback budget counts under `refused` or `would-refuse` with its `amount`.

- **The label `amount`** names the first amount with no room, in the refusal's order, under `refused` and `would-refuse`.
  Each of those two results has a row for each amount that the limit states: `requests`, `tokens`, `output_tokens`, `uncached_tokens`, `cached_tokens` and `input_tokens`.

- **Behind a pushed spec a limit keeps the row of an amount that it states no more**, where it took over a count under that amount.
  A limit starts at zero if it changes scope, gains its first token kind or loses its last.

- **The label is empty under every other result**: those rows are written without it.
  A query that reads `refused` or `would-refuse` with no sum sees a row for each amount.

- No log line comes at a request.
  One WARN comes for each of the two causes when a limit first routes a request to its shared no-tenant or overflow fallback budget, and `would-refuse` shows what `enforce` would do.

- **A host reads the amount that a count-only limit lacked**, where it lends a cell on its request: `PlaceRequest::would_refuse_kept`.
  A placing call writes the amount there where no rate limit refuses the request, and clears no cell.
  Several such limits leave the first amount in the refusal's order.

- **Under a controller the answer states the amount**, as `Decision.would_refuse`, on a pick, a queue and a shed that no rate limit made.
  The gateway's asking call writes it in the same cell.
  A controller or a gateway older than the field states none and reads none.

- **Nothing else carries the word.**
  A request that a rate limit refuses writes no such cell: its refusal names its amount.
  A load limit under `count-only` writes none, and neither a decision record nor a plugin's lifecycle decision states the amount.

- **An SMG gateway lends no such cell yet.**
  Its own logs still name no request that a count-only limit had no room for.

## What can go wrong

| What | How this design answers it |
|---|---|
| A tenant retries at once against a refusal. | A refusal charges nothing, and a retry is refused until the budget has room; the hint rounds up to a whole second. The gateway's own limiter still charges each retry. |
| One tenant fills an admission's hold. | A request is charged when it takes its ticket. An enforced budget bounds a tenant's tickets. |
| A tenant spends a minute's budget in one burst. | At the default, as in the gateway's limiter. `burst_s` bounds it to that many seconds of each amount. A load limit of the same admission still guards the pool. |
| A large request waits while smaller ones pass, on one busy key. | By design: it needs a counter that holds its ask, or a full one past the bucket's size. A limit by tenant keeps one tenant's stream from another tenant's prompt. |
| One request asks more than its gateway's part of an amount. | It has room on a full counter where it asks no more than the limit states. Its key then waits at that gateway until the refill has paid. |
| Gateways with no controller get uneven parts of a key's requests. | Each saves `burst_s` seconds of its `share` at the most. One can refuse while another's counter stands full. A controller keeps one count. |
| One caller arrives from many addresses. | Each address is a tenant where the caller shows no key. A limit with `shared: true` bounds them together. |
| More tenants than a limit counts. | Past 65,536 tracked tenants the limit logs a warning and shares one fallback budget of the limit's default amounts among overflow tenants. A limit with `shared: true` still bounds them all. |
| Many limits fill a host's memory. | Each limit's bound is its own. Under one bound for all, a road that decision 3 names, one admission's flood would take another's counters. [Cost](#cost) states the worst sum. |
| A prompt's size is an estimate. | A limit charges what the host states. A gateway states its own limiter's count: an estimate on HTTP, exact on gRPC. A good end that states its counts corrects it. |
| A pushed spec brings a limit of tokens under a request. | That limit never charged it. Its retry and its turn behind the push are given nothing back, and pay what they use beyond their size. |
| A host states no body size. | Its requests are charged no token at their decision: their ends' counts alone bound them. A host states the size on its placing call, and on no other call. |
| A stream ends with no usage frame. | A chat or completions stream states its counts by its usage frame alone. Where it ends with none, the limit counts that request's prompt alone. |
| A host states one seed for two requests at once, in its own process. | The two share one record of a charge. The second is never trued up, and the first's late word may settle a third's. A placing call draws each seed itself. |
| A worker states no cached count. | The whole input counts as uncached. The dearer budget is charged, and no budget reads low. |
| The estimate of the cached part is wrong. | The decision uses the estimate. A successful end that reports the prompt corrects all input budgets to the worker's counts. |
| A cached prefix runs deeper than the engine reads. | The estimate reads `view.max_block_hashes` blocks deep, or to a lent tree's own bound. What lies deeper is charged as uncached until the end corrects it. |
| A spec reads the estimate at a shallow depth. | Proposed on [the admission page](admission.md#decisions-for-the-maintainer): its WARN at a read depth of 256 hashes or fewer fires for a limit that states a part of the input too. |
| No estimate is to be had. | The whole body is charged as uncached, so that budget carries the cached part of each request in flight. The end gives it back. |
| An answer runs long on a spent output budget. | The end takes that budget under zero. The refill pays the debt first, and the caller's next requests are refused until it has. |
| Many answers end on one output budget at once. | Output is charged at the end alone, so the debt is bounded by the requests in flight, not by the budget. Decision 31 counts an example. |
| A worker sends no usage frame when asked. | If a binding names an admission that limits tokens, the gateway requests usage on every HTTP chat or completions stream. Without usage, the original charge stands. |
| A client leaves its stream before the end. | On gRPC the gateway reports tokens gathered so far, charging output and any prompt overrun while keeping the prompt's charge and moving any cached estimate to uncached. On HTTP no count is stated, so output is uncharged while other limits still apply. |
| A limit of tokens ends the unread road. | A gateway then reads, parses and holds each body that main passes unread, up to the payload limit. One it cannot parse gets the gateway's 400. |
| The leader fails before a standby copies a burst. | The new leader can admit that burst again. [Replication](guarantees.md#replication) copies spending periodically and can miss the last requests. |
| A controller gives no answer. | Each gateway limits alone, by `share`. With `share` at 1, each hands out a whole budget until an answer comes. |
| A gateway under a controller runs an older spec. | It states no tenant and possibly no size. A per-tenant limit charges those requests against its shared no-tenant fallback budget, and a request limit with `shared: true` still bounds them. |
| A build from before `burst_s` reads a spec that writes it. | It refuses the spec, and the one in force stays. Under a newer controller such a gateway counts what it decides alone by its older spec. |

## Cost

- **With no limit written**, no instruction more at a request's first decision: that is the bar.
  A model under a limit takes the engine's whole decision for every request, as under a hold, but for two kinds of place.

- **With a limit written**, the bar is time: with one caller, a rate limit adds under 1 microsecond to a decision.
  At 96 callers, at least 500,000 decisions a second go through one tenant's limit.
  The `in_process` bench times both by the clock: [Many callers in wall-clock time](benchmarks.md#many-callers-in-wall-clock-time).

- Where one pick decides a place but for a rate limit with no load limit, a plain request of that place is charged and then picked.
  That holds beside places of other kinds too, where the spec keeps no sample.

- Where a stage or a count of the spec takes a lease's events, such a pick tells them what a pick under no limit tells them.

- Where the placing call picks another place of the spec ahead of the request's maker, a charged place's request is built, and its decision charges it.

- A place whose binding lists labels is charged and picked so too, among the workers that carry them, under `round-robin`, `passthrough` or `random`.
  That labelled pick stands where nothing of the spec takes a lease's events and no sample is kept.

- Where a draw of two workers decides every single place of the spec but for the limit, a plain request is charged and then drawn.
  A host that asks for one pick of a picker gets none for that model.

- **A request under a limit** pays at its first decision: one lookup of its counter for each limit, then the refill, two compares and two subtractions.
  A built counter takes a slot of 32 bytes: an 8-byte fingerprint, two 8-byte numbers and an 8-byte time on the engine's clock.

- **A request under a limit of tokens** pays at its end too.
  Its pick takes a lease, and its charge's word a record: one lock where it is kept and one where it is taken.

- So no place whose admission states a limit of tokens is charged and then picked or drawn: its request takes its whole decision.

- Where a draw decides every single place of the spec but for the limit, and that limit charges only some, a charged request is asked the draw's question first.
  Where it charges them all, no draw is asked: each request takes its decision first.

- **Its good end** then pays one lookup of its counter for each limit that charged it, the refill and one addition.
  The engine reads its clock for such an end alone.

- **The test of an end that is given nothing back** costs an end that states a count two instructions.
  An end that states none pays nothing more.

- **A request that no limit of tokens charges** is placed and leased as under a spec that states none.
  Its binding names no admission, or one whose limits count no token.

- It keeps the pick, the draw or the follow of a pin ahead of its maker, the charge ahead of them under a limit of requests, and the labelled pick.
  Its whole decision takes no lease where its placement states its send itself.

- **Under a spec that states a limit of tokens no lease's word is told in line**, for all its requests.
  Each placement that holds a lease there asks its host for the request's end.

- A request that no limit of tokens charges pays for that where it holds a lease, and nothing where it holds none.
  The second table under this list counts it.

- **A spec with no limit of tokens** takes no lease, no record and no lock for it, and runs the functions that it ran.
  An engine with an admission on holds an empty table for the words: 1,536 bytes, once.

- **Such a spec moves under an admission**, between 16 instructions fewer a request and 9 more.
  The first table under this list counts them.

- **Leasing the charged requests alone** moves a spec with no limit of tokens between 11 instructions fewer a request and 4 more, at 8 workers.
  A pair with no admission pays the 4 at the placing call, and a whole decision by `least_load` with none pays 1.

- **A charged request that is asked the draw's question** reads 132.8 instructions more by it under `power_of_two`, at 8 workers: 2.20 percent of 6,027.4.
  The question takes 124 of them: 126 and 7 in its two functions and 19 in a compare, less 28 in the placing call.

- **A request that no limit charges, beside places that a limit of tokens charges**, reads 895.4 instructions fewer by it under `power_of_two`, and 855.8 fewer under `least_load`.
  The first keeps its draw ahead, and the second takes no lease.

- **A host's counters.**
  A limit holds 65,536 at most, an admission four limits and a spec 16 admissions: 4,194,304 counters.
  A limit by admission keeps one.

- **A limit by tenant** keeps a counter while its tenant's budget is not full again: it spent within the last minute, or it is in debt.
  An end can leave a debt, and so can a request over its gateway's part, for up to one over `share` minutes.

- **Their bytes.**
  A full limit takes 4,325,632 bytes with its tables where its tenants fall evenly on its 16 tables: 66 bytes a tenant.
  So 64 full limits take about 277 MB.
  That sum is arithmetic over the table's layout: no run has measured it.

- **A limit that states a kind** takes a slot of 64 bytes, four numbers more, and a limit that states none keeps the slot of 32.
  A full limit of that kind takes 8,519,936 bytes, 130 bytes a tenant, and 64 of them about 545 MB.

- **A limit that names tenants** keeps their amounts apart from its counters: 32 to 64 bytes a named tenant, and 192 bytes for each set of amounts that its entries state.
  A counter keeps its size, and a request of a named tenant pays one lookup more by its fingerprint, with no allocation.

- **Its request** pays the refill, a compare and an addition for each of its counter's six numbers, whatever the limit states.
  Its end pays one lookup of its counter for each limit that charged it, the refill and an addition for each of the five numbers of tokens.

- **By count**, under `round_robin`, a count-only limit by admission that states a kind reads 146.9 to 147.1 instructions a request more than the same limit with no kind.
  Under `enforce` it reads 213.0 to 213.1 more.

- **A limit by tenant that states a kind** reads 150.9 to 151.1 more than one that states none, and 217.8 to 218.2 under `enforce`.
  Those are the counts at 8 and at 64 workers, for either limit.

- **A limit that states no kind** pays a test for the other's slot, at its decision and at its end.

- **The estimate** is the naming that a profile's stages already read, taken ahead of the charge.
  None is taken under a profile that names no holders, nor for a request that states no size.

- **Where the estimate is taken**, a request pays 547.5 to 569.1 instructions more under a count-only limit that states a part of the input, and 716.4 to 728.1 under `enforce`.
  That is 1.87 to 3.41 percent of its decision under `cache_aware`, at 8 and at 64 workers.

- **A request that a sessions rule placed alone pays more**, under `rule_placed: untold`: the rule spared it the naming, and the estimate reads it.
  It pays 1,198.9 to 1,200.8 instructions more under a count-only limit that states a part of the input, and 1,360.6 to 1,361.3 under `enforce`.

- **Of the 1,360.8 at 8 workers, 469 are the naming**; the rest is the charge in two steps and the decision's longer path.
  The whole is 19.7 to 22.2 percent of such a decision.

- **Under `rule_placed: told`** the profile names such a request already, and it pays 837.0 to 838.0 under `enforce`.
  The cells are `cache_aware_sessions` and `cache_aware_sessions_told` by `--entry place_keyed --key-body 1`, at 8 and at 64 workers.
  Their host lends no tree.

- **On a host that lends a token tree** the naming is that tree's match of the prompt, and such a request's estimate reads it.
  By the bench's tree that is 2,347.5 to 2,379.0 instructions more than on a host that lends none, at 8 and at 64 workers.

- **The same reading is 3.7 allocations a request at 8 workers.**
  Both figures are of the cell `cache_aware_sessions_lent` by `--entry place_keyed --key-body 1`.
  Each is its count under `--limit admission --limit-kinds 1` less its count under `--limit admission`, less the same of `cache_aware_sessions`.

- **Where none is taken**, a request with no size stated reads 146.8 to 167.8 instructions more than under the same limit with no kind.
  That is under `cache_aware` and a count-only limit by admission that states a kind.

- **Under `round_robin`** that limit reads the 146.9 to 147.1 above; the wider band is the spread of `cache_aware`'s own takes.

- **A limit of tokens that states no part of the input pays for no estimate.**
  A request that it charges moves between 28.1 instructions fewer and 16.9 more, and one that it refuses pays 2.9 to 3.1 more.

- **A load limit of the term `sent.uncached_tokens` pays too, with no rate limit written**: 8.9 to 63.1 instructions more a held band's request, 0.03 to 0.27 percent.
  It reads the naming that a limit's estimate reads: [the admission step](admission.md#one-fact-three-readers) has the row.

- **A spec with no admission** moves between 9.2 instructions fewer a request and 10.0 more.
  A request under a limit of requests alone reads level.

- **A refusal after the cache lookup** pays for the estimate and skips the pick.
  A refusal by request count can skip the lookup [when the limits can answer early](#the-charge-at-the-decision).

- **Inside a tree that the host lends**, the estimate is one read-only descent more.
  No run has counted it.

- **The usage frame** costs a gateway one write into a body that it already reads under such a limit.
  For a client that did not ask, the gateway also takes that frame out of the stream.

- **What a limit makes a gateway state.**
  By tenant, each request's tenant: one fingerprint of a key that the gateway already holds.
  Of tokens, each body's size: the gateway reads a body that a routing header lets main pass unread, as its own limiter does.

- **The cells to count**, head against parent: the `in_process` cells with no limit, and `asked_answered` under a controller with a limit.
  New cells show a charge by admission, one by tenant, and one pick against the whole decision.

- **Under a controller**, on the asking host's thread at 64 workers, an ask with no limit pays no instruction more: 12.06 fewer of 9,862.14.
  An ask that a limit counts pays no more there than one with no limit, and a refused one reads 6,574.62.

- **The controller's own charge is not counted yet**: its deciding thread stands outside that cell.

- **A controller's true-up costs a spec with no limit of tokens** 5 instructions at a single request's filing and 7 at a word of its lease.
  The bench's cell tells one word, a release, and reads 12 at 64 members; a gateway tells two words.

- **Each place tests the spec**: once with no admission on, and twice with one.
  A pair pays nothing for it: its words read level, and its decode's call reads 1 instruction fewer.

- **Under a controller a charged single request pays 630 instructions for its true-up**: 272 at its ask, 52 at the filing and 306 at its good end.
  Those are sums by function at 64 members, and the good end reads the clock once beside.

- **A pair's true-up costs a single request nothing**, charged or not: it reads 5 fewer at its ask and 2 more at each word of its lease.
  A charged one's good end reads level, by the same sums.

- **A pair pays nothing for it either**, with no limit of tokens: its word reads 4 fewer or level, and its deciding path 2 fewer or level.
  A decode call's cell, which tells three words, reads 11 fewer.

- **Under a controller a charged pair pays 702 instructions for its true-up**, by `decide_stream`'s `pair-limited` cell under one limit of tokens in `enforce`.
  That is the count of the crate's own functions together at 64 members, read against the `pair` cell's own move.

- **Under a limit of tokens** the new cells show a charge with its end, at one thread and at many.

The cells with no limit of tokens, by the placing call, in instructions a request, head against parent:

| The cell's admission | A single request | A pair |
|---|---|---|
| None. | Level. | 1 more. |
| Load limits that hold its band, under `count-only`. | 4 fewer. | 3 more. |
| The same, at a request's later decision. | Level. | 6 more. |
| Load limits that hold its band, under `enforce`. | 2 fewer, and 4 fewer by `decide_at`. | 7 more, and 7 by `decide_at`. |
| A limit of requests. | 16 fewer where a pick or a draw decides, 9 fewer at a whole decision. | 13 fewer. |
| Load limits under `enforce` and a rate limit of requests. | 7 fewer. | 9 fewer. |
| Load limits, and a rate limit of requests at another binding. | 9 more. | 5 more. |

Under a spec that states a limit of tokens, at 8 workers, beside the same spec with its limits of requests alone:

| The request | A single request | A pair |
|---|---|---|
| A limit of tokens charges it. | 1,437 to 4,071 more: its whole decision, its lease, its end, and the draw's question where one is asked. | 1,379 more. |
| No limit charges it, and its binding names no admission. | Level where it holds no lease: at a pick, a draw or a whole decision. 309 more under `bucket`, whose pick holds one. | 646 to 647 more. |
| No rate limit charges it, under an admission that states load limits alone. | 429 more. | 663 to 664 more. |

## Decisions for the maintainer

Decisions 1 to 9, 23 to 29 and 38 are the rows of [What is new](#what-is-new).
The others:

10. Where a limit is written.
    Recommended: in a named admission's `rate_limits`, and an admission states load limits, rate limits or both.
    That turns rows of the admission page, which [The spec](#the-spec) names.
    They turn with build piece 5, not before.

11. A limit's keys.
    Recommended: `tenant` and `admission`.
    The second needs no tenant stated.

12. The counter's rule.
    Recommended: the gateway limiter's bucket, full at first and refilled evenly.
    The other choice is a window of sixty one-second sums: exact, at sixty numbers a counter.

13. One charge a request, at its first decision, kept whatever follows.
    Recommended: yes.
    The cost: a tenant pays for a request that no worker served.

14. The order in a decision: the limits, the hold, the profile.
    Recommended: yes.
    A request that waits is charged when it takes its ticket.

15. The gateway's own limiter stays and reads first, and a request is charged in both.
    Recommended: yes, with no give-back between them.

16. What a token is.
    Recommended: at the decision the prompt's tokens, in the size that decision 17 names.
    The output's tokens come at a lease's end, where its route reports them.

17. A request's size under a limit of tokens.
    Recommended: the body's own, whole, the scope that the gateway's own limiter reads.
    A header's token ids, a batch's first prompt and ids read as text do not stand for it: a caller's header must not set its own charge.

18. `share` for a budget.
    Recommended: the admission's one word, for load limits and rate limits alike.
    Under a controller a limit reads it at each gateway, where the hold reads it nowhere.

19. Under a controller.
    The controller counts its decisions and sends spending samples to standbys.
    A gateway counts what it decides alone, by `share`: refusing in a controller's silence is an outage.
    Requests with no tenant share one fallback budget of the limit's default amounts, replicated to standbys with the table.

20. What keys a counter across a pushed spec.
    Keep the admission's name, the limit's position and its scope.
    The cost: an inserted or reordered limit takes a place's spending and its series label.
    The other choice is a name for each limit.

21. A tenant's own amount.
    Recommended: by a binding that names another admission, and no list of tenants in a limit.
    The cost: a tenant with its own amount takes no part in the others' hold or their limit by admission.
    [The target design](design-target-spec.md) took the other road, a limit's `tenants`: piece 18 of the [build order](#build-order) built it in a host's own process and under a controller.

22. Two admissions that only limit over one model.
    Recommended: allowed.

The decisions of [Kinds of tokens](#kinds-of-tokens):

30. What a request is charged at its first decision, under a kind's budget.
    Recommended: the engine's estimate where the request's profile names holders, the cached part to the cached budget and the rest to the uncached one.
    Elsewhere the whole body is uncached.

    The other road charges the whole body always and takes no estimate.
    The uncached budget then carries every cached part in flight, as [The counter](#the-counter) counts it.

31. Output at the decision.
    Recommended: none is charged, and a budget in debt refuses.
    The other road reserves the output that a request allows itself, and holds back budget that most answers never use.

    The cost of the recommendation: a debt is bounded by the requests in flight, not by the budget.
    Take a burst of 600 requests, each with an answer of 8,000 tokens, under 400,000 output tokens a minute.
    It ends 4.4 million tokens in debt, and that caller is refused for about eleven minutes.

32. The charge at a request's end.
    Recommended: each budget is corrected to the counts of the worker's answer, and the refill pays a debt.
    Built for `tokens_per_minute`: a request that is given nothing back only pays what it used beyond its stated size, and [The counter](#the-counter) names each.

33. An input with no cached count.
    Recommended: uncached, whole, and so is input that an answer wrote to a cache.

34. A pair's cached count.
    Recommended: its prefill's, where a route reads the prefill's answer, as the gRPC routes do.
    An HTTP pair's answer is its decode's: no cached part is read there, and its input counts as uncached.
    The other road: a piece that reads the prefill's answer on HTTP.

35. A client that did not ask for the usage frame.
    Recommended: the gateway keeps the frame from it, so the client reads no frame that it did not ask for.

    Behind a worker that writes a `null` `usage` member on each chunk once it is asked, that client reads the member too: the gateway takes none out.
    The other roads: pass the frame on to every client, or ask for none and count no output on such a stream.

36. A counter's size.
    Recommended: by what its limit states: main's slot of 32 bytes, or 64 under a kind.
    The other road: one slot of six numbers for every limit, 130 bytes a tenant for each.

37. The third count on a plugin's record of a completed lease.
    Recommended: not yet.
    A field there is a new minor of that contract, which refuses the modules built against today's.

## Build order

Each piece lands alone, and an item that is built says so.
The first four are what main lacked when this page landed, and they can start at once, beside each other.
Pieces 6 and 7 land behind pieces 1 to 3: a counter counts only what a gateway states, and a refusal has its answer.

1. **The gateway states the tenant under a limit.**
   Built: main states it where a spec reads one, for a realtime session's set-up and a token count as well.
   A limit by tenant asks it too, since piece 6.

2. **The gateway states each prompt's own size** under a limit of tokens.
   Built: on HTTP a batch's whole size, ids by their count, and the body's where a header states ids, and on gRPC the exact count.
   Nothing reads it before piece 6.

3. **The gateway answers a limit's refusal.**
   The routes read the refusal and retry hint together and use the limit's status, which defaults to 429.
   That read is one with the admission step's: it names a full hold and a closed step too.

4. **The routes report use.**
   A lease's end states its tokens in and out.
   Built over gRPC: a generation, one its reader stopped, embeddings and classify.
   Built over HTTP under a limit of tokens: an answer with usage on chat completions, completions, responses and messages.

   A whole `/generate` answer states them too, each prompt counted once however many samples it gets.
   A `/generate` stream states its output's tokens, and its prompt's too where one sample alone ends and its last frame names no `index`.
   A stream whose frames name an `index`, as a list's or several samples' frames do, keeps its prompt's charge: a count that nobody stated corrects nothing.
   A sample that is cut before its last frame states nothing, and neither does one whose last frame is over a megabyte.
   No other HTTP route states any.

5. **The list's shape.**
   Built: the fields, their checks and the schema, with the admission page's rows turned.

6. **The counter, count-only**, in a host's own process.
   Built: both keys and the series, in an SMG gateway and a host that links the library.
   A limit by tenant asks a host for each request's tenant.

7. **Enforce in a host's own process.**
   Built: the shed and its hint, the one charge a request, and the reason's docs and the contract's comment widened to a budget.
   The validator keeps one refusal: `enforce` where an amount times `share` is under 1.

8. **Under a controller.**
   Built: the door's name, the body's size on an ask, the controller's count, and a gateway alone.
   A controller takes an admission whose scheduler's `mode` is `enforce`, limits and all.

9. **The true-up.**
   An end that states its counts settles each limit of tokens that charged its request.
   Built: in a host's own process and under a controller.
   The gateway's routes state those counts with piece 4.
   Under a controller the gateway's cases true only a single request up.

10. **The end's third count.**
    Built: the crate's field and its two calls, and the wire's field, which a controller's stages hear.
    Built too: a gateway's routes state the count, as [What a gateway states](#what-a-gateway-states) lists them.
    A plugin's record of a completed lease does not carry the count yet.

11. **Four token budgets in a host's own process**, on pieces 9 and 10.
    The engine charges and corrects each budget and names the amount in refusals.
    The series report refusals by `amount` and token use by kind.

    Piece 14 gives a single request's decision its estimate: any other charges the whole body as uncached.

12. **Four token budgets under a controller**, on piece 8.
    The wire carries the amount that the controller refused and the gateway names in its 429.

    The controller charges the whole body as uncached input for single requests, pairs and encode requests.
    A successful completion corrects the budgets from the single request's counts or the decode's counts.
    The controller tests cover all three plans.

    The gateway tests uncached, cached and output budgets under a served controller on a `single` binding by tenant in `enforce`.
    The controller takes no cache estimate.

13. **The usage frame**, asked of a worker under a limit that counts tokens.
    Built: the ask in the body of a chat or completions stream over HTTP, and the frame kept from a client that did not ask.

    Built as wide as the spec: every such stream is asked where an admission that a binding names limits tokens, whichever its binding.

14. **The estimate at the decision**, on piece 12 of [the admission step's build order](admission.md#build-order).
    That piece has a held band's request take its step inside its binding's naming.
    This one takes that naming ahead of the charge, where a limit states a part of the input.

    Built: in a host's own process, for a single request under a profile that names holders, at its first ask.
    Not built: the estimate for a pair or an encode request.

15. **A cluster proof.**
    One tenant's flood beside other tenants, with the limit and without.
    Then several gateways, with a controller and without.

16. **A count-only limit's amount, told to the request's host.**
    Built: the cell on a request in a host's own process, and the wire's field under a controller.
    Not built: an SMG gateway's own read of that cell.

17. **A burst of its own.**
    Built: the word `burst_s`, the counter's rule for it and its hint, in a host's own process and under a controller.

18. **A named tenant's own amounts.**
    Built: the word `tenants`, the tenant's own budget for its counter, the amounts across a pushed spec, and standby spending copies, in a host's own process and under a controller.

## Out of scope

- Any change to the gateway's own limiter: its file, its flags, its counting and its answer.

- A request that waits for budget.
  A rate limit refuses, and only a load limit makes a request wait.

- A price for a token.
  A limit counts tokens of four kinds, and what each costs a caller is outside the engine.

- Separate budgets for tokens written to a cache and for reasoning tokens.
  The first count as uncached input, and the second as output.

- Weights, fair shares between tenants, a bound on requests in flight, and synchronous replication of each charge.

- `Engine::decide`, as on the admission page.
