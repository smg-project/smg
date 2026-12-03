# A rate limit in a policy spec: a design

**Status: proposed.
[Build order](#build-order) says which pieces are built: a limit counts and refuses in a host's own process and under a controller.**
A named admission of [the admission step](admission.md) states its `limits`, and this page proposes what a limit there does.
The SMG gateway's own tenant rate limiter stays as it is, and [Beside the gateway's own limiter](#beside-the-gateways-own-limiter) says how the two run together.
[Decisions for the maintainer](#decisions-for-the-maintainer) lists every open choice.

The problem is one caller that takes more than its part.
A pressure line guards a pool and cannot tell callers apart.
So one tenant's flood fills the pool, or the hold that guards it, and every other tenant waits or is refused.

This design changes two things that the crate's pages state.
Section 11 of [the design](design.md) says that a rate limiter is no part of it: here a spec can write one, beside the gateway's own.
The admission page required four of an admission's words: `lines`, `queue_timeout_ms`, `queue_size` and `retry_after_s`.
Now an admission may state limits alone, and [The spec](#the-spec) names each row that turned.

## What a limit does

1. An admission lists up to four limits.
   Each is a budget for a minute: a count of requests, a count of tokens, or both.

2. A limit counts for each tenant, or for the admission as a whole.

3. The engine charges a request once, at its first decision: one request, and the tokens of its body as its host states them.

4. A request that its budgets cover goes on to the hold, where its admission has one, and then to its profile.

5. A request over a budget is refused at once, with the time after which a retry can pass.

6. Under `log-only` the engine counts what it would refuse, and refuses nothing.

## What is new

Each row is the maintainer's to grant.
No flag is new.

| # | What is new | Recommended |
|---|---|---|
| 1 | Four words in an admission's `limits`: `by`, `requests_per_minute`, `tokens_per_minute` and `mode`. | As [The spec](#the-spec) lists them. |
| 2 | Two defaults: `by: tenant` and `mode: log-only`. | These. A limit can be tried beside a hold that already enforces. |
| 3 | Three bounds: four limits an admission, an amount from 1 to 4294967295, and 65,536 tenants a limit. [Cost](#cost) has a host's sum. | These. Past the last, a new tenant passes that limit uncounted. The other roads: one shared counter, dropping the idlest, or one bound for a host's limits together. |
| 4 | A use for the kept name `admission-limit`: the engine's refusal under the reason `FlowLimit`. | Yes. Main keeps the name since the admission step's first piece, so no kept name is new. No spec that validates today is refused. |
| 5 | A meaning for a retry hint of zero, under that name alone: no retry helps. | Yes. The gateway then sends no `Retry-After`. |
| 6 | An HTTP answer: 429 with `Retry-After`, under the code `policy_rate_limit_exceeded`. | Yes. |
| 7 | Two series, with no tenant label. The first counts by `result`: `passed`, `refused`, `would-refuse`, `no-tenant`, `past-bound`. | As [listed](#log-only-and-what-an-operator-sees). |
| 8 | A value and a field on the wire: the client's door keeps `admission-limit`, and an ask states its body's size. No frame or protocol number is new. | Yes. |
| 9 | What a gateway states under a limit: each request's tenant, where main states one only under a spec that reads it, and each prompt's own size. | Yes. [What a gateway states](#what-a-gateway-states) says why. |

## Room and budget

**A line guards room, and a limit guards a budget.**

| | A pressure line | A limit |
|---|---|---|
| What it guards | What a pool can take now. | What a tenant, or an admission, may send in a minute. |
| Whose number | The pool's: one worker's capacity times its workers, against what they report. | The operator's. No report moves it. |
| A request over it | Waits for its turn, where its band may wait. | Is refused, with the time to try again. |
| What frees it | Work that ends, once a report says so. | Time alone: the whole budget in a minute. |
| Counted over | One model's pool. | Every model that the admission's bindings take. |

**One count of requests serves both.**
The engine counts each send once: one request, and its prompt's tokens.
Those are `sent.requests` and `sent.tokens`, the part that a held request books on a line.
A limit takes one request from its budget as well, and of tokens the body's own size, which a gateway states beside the prompt's.
Both are counted where the engine decides, so hosts split one `share`, and a controller owns both counts.

## The spec

A limit is one entry of an admission's `limits` list.

| Field | Meaning | Bounds | Default |
|---|---|---|---|
| `by` | Whose budget it is. `tenant` keeps a counter for each tenant. `admission` keeps one for every request of the bindings that name the admission. | The two words. | `tenant` |
| `requests_per_minute` | The budget in requests. | 1 to 4294967295. | Unset: requests have no budget |
| `tokens_per_minute` | The budget in tokens. | 1 to 4294967295. | Unset: tokens have no budget |
| `mode` | `log-only` judges and counts. `enforce` also refuses. | The two words. | `log-only` |

- A limit states one amount or both, in the gateway limiter's own two words.
  The admission's `share` serves a budget as it serves a line's room.

- **An admission states `lines`, `limits` or both**, and `enabled` switches both.
  Its `mode`, `priority`, `queue_timeout_ms`, `queue_size` and `retry_after_s` are its hold's words: they switch no limit, and the table below refuses each with no line.

- **With no line, a hold's rules fall away.**
  The hold's words stay unset or at their defaults, and two refusals do not stand: a host that states no band, and no line of a `sent.` term.

- **No public field is re-typed.**
  On main `lines` defaults to empty, and `queue_timeout_ms`, `queue_size` and `retry_after_s` are optional.

- **A tenant's own amount is written with bindings.**
  A binding with `match.tenant` names another admission, and two admissions are two budgets.

- **An admission with no line keeps no order.**
  A binding that names it counts as naming none for the hold's rule of one admission, and its bindings need not state one `match.labels` or one tally of sends.
  Two may stand over one model, and one budget may span different workers.

The validator refuses these, each by its path:

| Path | What is refused |
|---|---|
| `admissions.NAME.limits` | A fifth limit. |
| `admissions.NAME.limits[N]` | A limit that states no amount. |
| `admissions.NAME.limits[N].by` | `tenant` in an admission that is on, under a host that states no tenant, as `match.tenant` is refused there today. |
| `admissions.NAME.limits[N].mode` | `enforce` in an admission that is on, where an amount times `share` is under 1: the limit would refuse every request. |
| `admissions.NAME` | An admission that is on with no line and no limit. |
| `admissions.NAME`'s `queue_timeout_ms`, `queue_size`, `retry_after_s`, `mode`, `priority` | A hold's word with no line: the first three where written, the last two where not at their default. |

An SMG gateway, a host that links the library and the standalone service run the part of a spec below.
Every number in it is an example.

```yaml
admissions:
  shared:
    enabled: true
    limits:
      - by: tenant
        requests_per_minute: 600
        tokens_per_minute: 2000000
        mode: enforce
      - by: admission
        tokens_per_minute: 30000000
bindings:
  - match: { model: "*" }
    profile: default
    admission: shared
```

Here each tenant may send 600 requests and two million tokens a minute.
All tenants together may send thirty million tokens a minute: that limit is only counted, since `log-only` is its default.

## The counter

- **One counter for each limit and key.**
  The key is a tenant's fingerprint, or the admission itself.
  A request that states no tenant passes a limit by tenant uncounted.
  A counter holds two numbers: requests and tokens.

- **It is a bucket.**
  A counter starts full, at the limit's amounts.
  A charge takes from it.
  It refills evenly, the whole amount in a minute, and never holds more than the amount.
  The gateway's limiter counts the same way, so one number means one thing in both.

- **One charge a request.**
  It falls at the request's first decision, or ahead of the one pick or the draw that decides its place.
  A retry, a ticket's turn and a pair's decode charge nothing, and a shadow charges nothing.
  A canary's request is charged once, under its binding's admission.

- **An ask made again inside one attempt.**
  A host that asks a request again inside one attempt says so (`PlaceRequest::asked_again`), and one that does not is charged again.

- **A retry is known by its attempt.**
  The engine takes a request's first decision from the attempt that its host states.
  A retry that a host states as a first attempt is judged again, and charged again.

- **The limits that enforce answer as one; the rest judge alone.**
  A request that an enforced limit refuses charges no limit.
  Any other request goes on, and it charges each limit that has room for its part.

- **A log-only limit with no room.**
  A log-only limit with no room takes nothing and counts `would-refuse`, whatever the other limits answer.

- **A charge is kept.**
  A request that is shed later, or whose ticket ends, keeps its charge.
  The gateway's limiter keeps its own in the same way.

- **Tokens at the decision.**
  A limit charges the body's own size, as its host states it.
  A request that states none is charged one request and no token.

- **Tokens that the routes report.**
  On main the gRPC routes report a lease's tokens, and under a limit of tokens so do the HTTP routes that piece 4 names.
  Until a limit trues up by them, a budget of tokens is a budget of prompt tokens.

- **Tokens at the end.**
  From then on a limit takes, at a lease's end, what the end reports beyond its charge: the output's tokens, and the prompt's true count.
  It trues up only a request that it charged.
  That can leave a debt, and the refill pays it.

- **A forgotten counter is a full one.**
  A counter that has refilled is dropped.
  A limit counts 65,536 tenants at most.
  Past that a new tenant passes that limit uncounted, until a counter is dropped.

- **A pushed spec.**
  A counter crosses it by its admission's name and its limit's place in the list, where that place keeps its `by`.
  A changed amount applies at once.
  A limit that is inserted or reordered takes the spending of its new place.

- **A name that leaves.**
  A counter whose admission's name or limit's place a pushed spec lacks is dropped.
  A name that comes back starts with full counters.

## One decision's order

1. The match picks the binding, and so the admission.

2. **The limits**, at a request's first decision.
   A request over an enforced budget is refused.
   Any other goes on, charged in each limit that has room.

3. **The hold**, where the admission has lines.
   A request of a held band passes and books its part, takes a ticket, or meets the cap.

4. The profile places the request.

- **The budget comes first.**
  A request that a limit refuses takes no ticket and no room.
  A request that waits was charged when it took its ticket, so a tenant's enforced budget bounds its tickets.

- **A limit counts every band.**
  `priority` names the bands that may wait, and it is the hold's word.

## The answer

**The engine sheds the request**: with the reason `FlowLimit`, under the name `admission-limit`, and with a retry hint.

- The reason is the one a full queue has: its doc names a queue at its limit and a rate limit's budget.
  The name stands beside the hold's `admission`.
  A host answers by the name: the hold's cap sheds under the same reason.

- The hint is the seconds until every limit that refused has room for the request, from 1 up, and it stops at 65535.

- Under this name alone, zero says that no retry helps: the request asks more than a whole budget, the amount times `share` where the host reads one.

**The SMG gateway answers 429** with `Retry-After`, under a code of its own: `policy_rate_limit_exceeded`.
A zero hint sends no `Retry-After`.
The gateway's own limiter answers 429 under `tenant_rate_limit_exceeded`, so a client can tell the two apart.

That answer is built, and so is the shed that it answers: an engine sheds under the name since build piece 7.
A route reads a limit's refusal and its hint through one typed read of the crate, `Unplaced::refusal`, where a zero hint reads as no retry.
The gateway's own retries leave the answer alone: they try a worker's 429 again, and this one is the spec's word.
Every other shed is answered as before.

## Beside the gateway's own limiter

**The gateway's tenant rate limiter stays, unchanged, with `--grand-central` off and on.**
A request meets the two in this order:

1. The gateway's request queue, or its priority scheduler.

2. The gateway's own limiter, in the request's route.
   It charges the request there.

3. The engine's decision: the spec's limits, then the hold, then the profile.

- **A request that passes both is charged in both**, each against its own budget.
  They are two budgets, by design.

- **A request that the spec refuses keeps its charge in the gateway's limiter**, as a request that the hold refuses does.

- **A request that the gateway's limiter refuses never reaches the engine.**

| | The gateway's limiter | A limit in a spec |
|---|---|---|
| Where it counts | In each gateway's memory. N gateways give a tenant about N times its limit. | In the host's engine. Under a controller, once for every gateway, for each request that it is asked. |
| Its keys | A tenant, and one model rule of that tenant. | A tenant or an admission, over the bindings that name it. |
| A request's tokens | On HTTP a pre-tokenized input's ids, else 1.3 tokens a word; on gRPC the exact count. Trued up to input and output, but never for a streamed HTTP answer. | The body's own size, by that same estimate where a gateway states it. The output's tokens come with the lease's end. |
| Its numbers | A file of its own: a default, and a limit for each tenant it names. | The policy spec. |
| Its answer | 429, `tenant_rate_limit_exceeded`. | 429, `policy_rate_limit_exceeded`. |

## In a host's own process, and under a controller

**In a host's own process** the engine keeps the counters.
Gateways with no controller each count alone.
Set `share` to one over their number, or together they hand out that many budgets.

**Under a controller, the controller keeps one counter for every gateway.**
It charges a request at the ask that it decides, and a limit in `enforce` refuses the request there.
Each budget is the limit's whole amount: the controller's count reads no `share`.
Its validator still refuses `enforce` where an amount times `share` is under 1, a limit that it could count whole.
Each gateway under it would refuse that spec, and keep the one before it.

**A gateway's own engine** counts what the gateway decides alone, by `share`: a request with no answer in time, and every road that is not asked yet.
So set `share` to one over the number of gateways there too.
A tenant then gets two budgets at most: the controller's, and the gateways' together.

- One value and one field are new on the wire.
  The value is the shed's name: the client's door keeps `admission-limit` among the names it reads, as it keeps `binding`.
  A door without it reads `controller`, and its gateway answers 503, as today.

- The field states the body's own size on an ask, beside the prompt's (`DecideRequest.body_tokens`).
  A limit of tokens reads it where the controller counts, and nothing else does.
  A gateway older than the field states none: its requests are charged no token.

- The wire has a field for a request's tenant, size, attempt and phase, and for a lease's token counts.
  A gateway fills the size, attempt and phase.
  It fills a tenant under a spec that reads one (piece 6), and the token counts on the routes that piece 4 names.

- A new leader starts each counter full, or as its own earlier lead left it, refilled.
  No counter is replicated.
  What a gateway decides alone reaches no controller's count.
  A request whose answer came late or went unused may be charged twice: at the controller and at its gateway.

## What a gateway states

**The tenant.**
A limit by tenant needs each request's tenant.
On main a gateway states one only under a spec that reads a tenant.
It states the fingerprint of its canonical tenant key, the key that its own limiter counts by.
A limit by tenant asks it for every request, on every route.

An unauthenticated caller with no trusted tenant header is keyed by its connection's address, so such callers behind one proxy share one budget under a limit by tenant.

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
| HTTP to one worker, with an `x-smg-routing-tokens` header | That header's ids in place of the prompt's, 512 at most. Such a request can pass with its body unread. |
| The realtime selection | Nothing. |

A batch on `/generate` and on a pair's `/v1/completions`, ids as decimal text, the header's road and the realtime selection state no true size.
On the header's road a caller's own number would set its charge.
So under a limit of tokens the gateway states the body's own size beside the prompt's, where its own limiter charges the route, and the limit alone reads it.
It is a batch's whole size, ids by their count, and the body's where a header states ids.
The realtime selection has no prompt to state: its tokens come at its lease's end.

## Log-only, and what an operator sees

`mode: log-only` is a limit's default.
The engine judges each request as under `enforce` and counts what it would refuse.
That limit does not stop such a request, and takes nothing for it, as a refusal takes nothing.
The request still charges every other limit that has room, so a limit under trial loosens no enforced one.

| Series | What it shows |
|---|---|
| `smg_policy_admission_limit_requests_total{admission,limit,result}` | Requests at their first decision, by a limit's answer: `passed`, `refused`, `would-refuse` under log-only, `no-tenant` where none is stated, or `past-bound` past the bound of tenants. |
| `smg_policy_admission_limit_counters{admission,limit}` | The counters that a limit holds now. |

- `limit` is the limit's place in its list, from 0.
  No label names a tenant: tenants have no bound.
  A limit with room counts no result for a request that another limit refuses.
  A `no-tenant` or `past-bound` request passed that limit, as a `passed` one did.

- No log line comes at a request.
  One WARN comes for each of the two causes, where a limit first passes a request uncounted by it, and `would-refuse` shows what `enforce` would do.
  A controller shows the two series on its own metrics page.

## What can go wrong

| What | How this design answers it |
|---|---|
| A tenant retries at once against a refusal. | A refusal charges nothing, and a retry ahead of the hint is refused again. The gateway's own limiter still charges each retry. |
| One tenant fills an admission's hold. | A request is charged when it takes its ticket. An enforced budget bounds a tenant's tickets. |
| A tenant spends a minute's budget in one burst. | By design, as in the gateway's limiter. A line of the same admission still guards the pool. |
| One caller arrives from many addresses. | Each address is a tenant where the caller shows no key. A limit `by: admission` bounds them together. |
| More tenants than a limit counts. | Past 65,536 tenants a new one passes that limit uncounted, so no tenant pays for strangers. A limit `by: admission` still bounds them all. The bound's WARN says so. |
| Many limits fill a host's memory. | Each limit's bound is its own. Under one bound for all, a road that decision 3 names, one admission's flood would take another's counters. [Cost](#cost) states the worst sum. |
| A prompt's size is an estimate. | A limit charges what the host states. A gateway states its own limiter's count: an estimate on HTTP, exact on gRPC. The lease's end corrects it. |
| A host states no body size. | Its requests are charged no token, so a limit of tokens bounds nothing for them. A host states the size on its placing call, and on no other call. |
| A stream ends with no usage frame. | A chat or completions stream states its counts by its usage frame alone. Where it ends with none, the limit counts that request's prompt alone. |
| A limit of tokens ends the unread road. | A gateway then reads, parses and holds each body that main passes unread, up to the payload limit. One it cannot parse gets the gateway's 400. |
| A new leader has none of the old one's counters. | A tenant can spend two budgets in the minute of a change. Not answered: no counter is replicated. |
| A controller gives no answer. | Each gateway limits alone, by `share`. With `share` at 1, each hands out a whole budget until an answer comes. |
| A gateway under a controller runs an older spec. | It states no tenant, and maybe no size. Its requests pass a limit by tenant uncounted, with no tokens counted. A limit `by: admission` of requests still bounds them. |

## Cost

- **With no limit written**, no instruction more: that is the bar.
  A model under a limit takes the engine's whole decision for every request, as under a hold, but for two kinds of place.
  Where one pick decides a place but for a limit with no line, a plain request of that place is charged and then picked.
  That holds beside places of other kinds too, where nothing of the spec takes a lease's events and no sample is kept.
  A place whose binding lists labels is charged and picked so too, among the workers that carry them, under `round_robin`, `passthrough` or `random`.
  Where a draw of two workers decides every single place of the spec but for the limit, a plain request is charged and then drawn.
  A host that asks for one pick of a picker gets none for that model.

- **A request under a limit** pays at its first decision alone: one lookup of its counter for each limit, then the refill, two compares and two subtractions.
  A built counter takes a slot of 32 bytes: an 8-byte fingerprint, two 8-byte numbers and an 8-byte time on the engine's clock.

- **A host's counters.**
  A limit holds 65,536 at most, an admission four limits and a spec 16 admissions: 4,194,304 counters.
  A limit by tenant keeps a counter while its tenant's budget is not full again, a minute behind its last charge at the most.
  A limit by admission keeps one.

- **Their bytes.**
  A full limit takes 4,325,632 bytes with its tables where its tenants fall evenly on its 16 tables: 66 bytes a tenant.
  So 64 full limits take about 277 MB.
  That sum is arithmetic over the table's layout: no run has measured it.

- **What a limit makes a gateway state.**
  By tenant, each request's tenant: one fingerprint of a key that the gateway already holds.
  Of tokens, each body's size: the gateway reads a body that a routing header lets main pass unread, as its own limiter does.

- **The cells to count**, head against parent: the `in_process` cells with no limit, and `asked_answered` under a controller with a limit.
  New cells show a charge by admission, one by tenant, and one pick against the whole decision.

- **Under a controller**, on the asking host's thread at 64 workers, an ask with no limit pays no instruction more: 12.06 fewer of 9,862.14.
  An ask that a limit counts pays no more there than one with no limit, and a refused one reads 6,574.62.

- **The controller's own charge is not counted yet**: its deciding thread stands outside that cell.

## Decisions for the maintainer

Decisions 1 to 9 are the rows of [What is new](#what-is-new).
The others:

10. Where a limit is written.
    Recommended: in a named admission's `limits`, and an admission states lines, limits or both.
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
    The output's tokens come when the routes report a lease's tokens.

17. A request's size under a limit of tokens.
    Recommended: the body's own, whole, the scope that the gateway's own limiter reads.
    A header's token ids, a batch's first prompt and ids read as text do not stand for it: a caller's header must not set its own charge.

18. `share` for a budget.
    Recommended: the admission's one word, for lines and limits alike.
    Under a controller a limit reads it at each gateway, where the hold reads it nowhere.

19. Under a controller.
    Recommended: one count for each asked request, and no counter replicated.
    A gateway counts what it decides alone, by `share`: refusing in a controller's silence is an outage.
    A request with no tenant stated passes a limit by tenant uncounted.
    The other road: one shared counter.

20. What keys a counter across a pushed spec.
    Recommended: its admission's name and its limit's place, under the same `by`.
    The cost: an inserted or reordered limit takes a place's spending and its series label.
    The other choice is a name for each limit.

21. A tenant's own amount.
    Recommended: by a binding that names another admission, and no list of tenants in a limit.
    The cost: a tenant with its own amount takes no part in the others' hold or their limit by admission.

22. Two admissions that only limit over one model.
    Recommended: allowed.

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
   Built: its routes read the refusal and its retry hint through one typed read of the crate, and send the 429.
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

6. **The counter, log-only**, in a host's own process.
   Built: both keys and the series, in an SMG gateway and a host that links the library.
   A limit by tenant asks a host for each request's tenant.

7. **Enforce in a host's own process.**
   Built: the shed and its hint, the one charge a request, and the reason's docs and the contract's comment widened to a budget.
   The validator keeps one refusal: `enforce` where an amount times `share` is under 1.

8. **Under a controller.**
   Built: the door's name, the body's size on an ask, the controller's count, and a gateway alone.
   An admission whose `mode` is `enforce` is still refused there, limits and all.

9. **The true-up**, on piece 4.

10. **A cluster proof.**
    One tenant's flood beside other tenants, with the limit and without.
    Then several gateways, with a controller and without.

## Out of scope

- Any change to the gateway's own limiter: its file, its flags, its counting and its answer.

- A request that waits for budget.
  A limit refuses, and only a line makes a request wait.

- A list of tenants in a limit, weights, fair shares between tenants, a bound on requests in flight, and counters replicated between controllers.

- `Engine::decide`, as on the admission page.
