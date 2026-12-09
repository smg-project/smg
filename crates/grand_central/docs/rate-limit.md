# A rate limit in a policy spec: a design

A named admission of [the admission step](admission.md) states its `rate_limits`.
A binding that names the admission enforces every limit in its list.
[Beside the gateway's own limiter](#beside-the-gateways-own-limiter) says how the two run together.
[Rate limit tenants](rate-limit-tenants.md) is the operator's guide to writing and watching a limit.

**Target design, not built.**
A limit that writes `shared: true` caps all tenants together: [the target design of the policy spec](design-target-spec.md#rate-limits) has it.
On this page every limit is each tenant's own budget.

The problem is one caller that takes more than its part.
A load limit guards a pool and cannot tell callers apart.
So one tenant's flood fills the pool, or the hold that guards it, and every other tenant waits or is refused.
A tenant is the caller that a request belongs to.
[The tenant and the priority band](policy-spec.md#the-tenant-and-the-priority-band) lists the gateway's four forms of a tenant id.

## What a limit does

1. An admission lists up to four limits.
   Each sets a rate per minute for requests, tokens of every kind together, output tokens, or any combination of the three.

2. A limit gives each tenant its own budget.
   Requests that state no tenant share one budget of the limit's own amounts.

3. The engine charges a request once, at its first decision.
   It charges one request and the tokens of its body as its host states them.

4. A request that its budgets cover goes on to the hold, where its admission has one, and then to its profile.

5. A request over a budget is refused at once, with a wait where a retry can help.
   A request that one limit refuses spends none of the admission's budgets.

6. At a request's good end the total token budget takes the true prompt and output counts, less the charge at the decision.
   An output budget takes the answer's tokens at that end.

## Room and budget

**A load limit guards room, and a rate limit guards a budget.**

| | A load limit | A rate limit |
|---|---|---|
| What it guards | What a pool can take now. | How fast each tenant may send requests or spend tokens. |
| Whose number | The pool's: one worker's capacity times its workers, against what they report. | The operator's. No report moves it. |
| A request over it | Waits for its turn, where its band may wait. | Is refused, with a wait where a retry can help. |
| What frees it | Work that ends, at its request's end or once a report says so. | Time refills the budget. A good end that states its counts can give a limit of tokens some back. |
| Counted over | One model's pool. | Every model that the admission's bindings take. |

**Both limits can count requests and tokens.**
The engine counts each send once: one request, and its prompt's tokens.
Those are `sent.requests` and `sent.tokens`, the part that a held request books on a load limit.
A rate limit takes one request from its budget and charges the body's own size where its host states it.
Both limits count where the engine decides, so one `share` gives each host its part, and a controller owns both counts.

## The spec

A limit is one entry of an admission's `rate_limits` list.

| Field | Meaning | Bounds | Default |
|---|---|---|---|
| `requests_per_minute` | The budget in requests. | 1 to 4294967295. | No request budget |
| `tokens_per_minute` | The budget in tokens of every kind together. | 1 to 4294967295. | No total token budget |
| `output_tokens_per_minute` | The budget in the tokens of answers. | 1 to 4294967295. | No separate output budget |
| `burst_s` | The seconds of each amount that a full bucket holds. | 1 to 60 whole seconds. | 60 seconds |
| `tenants` | Amounts for individual tenants, by id. | At least one amount per entry. | Every tenant gets the limit's amounts |

- A limit states at least one amount, and each amount is a whole number.
  A request needs room in each amount that applies to its tenant.
  The reader refuses any field outside this table.

- **`burst_s` bounds a burst.**
  A counter holds that many seconds of each amount.
  The admission's `share` serves a budget as it serves a load limit's room.

- **A build from before a word refuses a spec that writes it**, as it refuses every unknown field: a limit's `tenants`, or its `burst_s`.
  Its spec in force stays.
  So write a word once every controller and gateway that reads the spec knows it.

- **An admission that a binding names states `load_limits`, `rate_limits` or both.**
  The binding switches both lists on.
  Its `scheduler` holds its hold's words: they switch no rate limit, and the table below refuses a scheduler with no load limit.

- **With no load limit, a hold's rules fall away.**
  The admission writes no `scheduler`, and its limits need neither a priority band nor a load limit of a `sent.` term.

- **An admission with no load limit keeps no order.**
  Its bindings may name different `labels` or tallies of sends.
  Two such admissions may stand over one model, and one budget may span different workers.

The validator names the path of each refusal.

| Path | What is refused |
|---|---|
| `admissions.NAME.rate_limits` | A fifth limit, or a limit that is on in a build without the engine over worker lists. |
| `admissions.NAME.rate_limits[N]` | A limit that states no amount. |
| `admissions.NAME.rate_limits[N].AMOUNT` | Zero in any limit. In an admission that is on, an amount that a `share` written as a number brings under 1. |
| `admissions.NAME.rate_limits[N].burst_s` | A value outside 1 to 60 whole seconds. |
| `admissions.NAME` | An admission that a binding names, with no load limit and no rate limit. |
| `admissions.NAME.scheduler` | A scheduler with no load limit: it holds requests for one. |

The gateway, the standalone service and a host that links the library can run this document with the engine over worker lists.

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
      - output_tokens_per_minute: 400000
bindings:
  - match: { model: "*" }
    profile: default
    admission: shared
```

Here each tenant has a rate of 600 requests and two million tokens a minute.
The second limit budgets 400,000 output tokens a minute for that same tenant.
If the host states no tenant, all its requests spend from the shared budget of each limit.

### A tenant's own amounts

List the tenant's id in the document's `tenants`, then name it in the limit's `tenants`.
An entry can set any of the three amounts, including one the limit leaves out.
This host states the id `batch` for its batch requests.

```yaml
apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
tenants:
  batch: {}
admissions:
  chat:
    rate_limits:
      - requests_per_minute: 120
        tokens_per_minute: 60000
        burst_s: 10
        tenants:
          batch: { requests_per_minute: 600 }
bindings:
  - match: { model: "*" }
    profile: default
    admission: chat
```

An amount the entry states is the tenant's own, so `batch` gets 600 requests a minute.
An amount it leaves out is the limit's, so `batch` keeps the 60,000 tokens a minute.
Every other tenant gets 120 requests and 60,000 tokens a minute.
Every tenant uses the limit's `burst_s` and the admission's `share`.

| Path under `admissions.NAME.rate_limits[N]` | The validator's reason |
|---|---|
| `tenants` | For an unlisted id or `*`, the tenant “is not in tenants”, as for a binding's. |
| `tenants.ID` | For an empty entry, “one amount at least: `requests_per_minute`, `tokens_per_minute` or `output_tokens_per_minute`”. |
| `tenants.ID.AMOUNT` | For zero, “a whole number from 1 to 4294967295”. |
| `AMOUNT` or `tenants.ID.AMOUNT` | In an admission that is on, the validator refuses “a rate limit's amount that times `share` is under 1”. |
| `tenants` | In an admission that is on, it refuses “a rate limit's amounts for a tenant, under a host that states no tenant”. |

The `share` check names the first such amount, checking each limit's own amounts before its tenants' amounts.
Any host can take a top-level `tenants` list of ids alone.
A limit that assigns amounts to an id needs a host that states each request's tenant.
A top-level entry with `max_priority` needs the engine over worker lists and a host that states tenants and priority bands.

## The counter

### The bucket

- **One counter for each tenant under each limit.**
  The key is the tenant's fingerprint.
  Requests that state no tenant are charged against one more counter, with the limit's own amounts.
  A counter holds two numbers, requests and tokens, and a third where the limit or a tenant's entry budgets output.

- **It is a bucket.**
  A counter starts full, at `burst_s` seconds of each rate for its tenant.
  A charge takes from it.
  It refills evenly, the whole amount in a minute, and never holds more than its bucket.

- **At the default the bucket holds a minute of its rate.**
  The gateway's limiter counts the same way, so one number means one thing in both.
  At the same rate, a shorter `burst_s` gives the spec's limit a smaller bucket.

- **A request has room where its counter holds what it asks.**
  One that asks more than the bucket, and no more than its tenant's whole amount, has room where its counter is full.
  It takes its whole charge and owes the rest.
  Further requests on that budget are refused until the refill covers them.

- **Such a request needs `burst_s` under 60 or `share` under 1.**
  At 60 and the whole `share` the bucket holds the tenant's whole amount.
  A request over that amount stays refused for good, whatever the burst and the share.

- **A request that asks much can wait long.**
  While a key's smaller requests spend the refill as it comes, they pass and it does not.
  Its hint is then the least wait: a limit keeps no turn for a request.

- **One minute can take the amount and one bucket more.**
  A full counter holds its bucket, and that minute's refill brings the amount.
  At the default that is twice the amount.
  With a request over the bucket, the minute can take the amount and that request's whole charge.

- **Under a `share`, one request can take more than its gateway's part.**
  Each gateway can pass one request of up to the tenant's whole amount on a full counter.

- **The combined refill stays at the tenant's rate** where the gateways' shares sum to one.
  Each such gateway then refuses that key until the refill has paid what crossed its bucket.
  A request of the whole amount takes up to one over `share` minutes to pay.

- **An end can add to the charge.**
  [The true-up](#the-true-up-at-a-requests-end) can leave a debt, which the refill pays.
  Under a short burst the same debt stands against a smaller bucket, so an amount charged at the end closes its limit sooner.

### The charge at the decision

- **One charge a request.**
  It falls at the request's first decision, or ahead of the one pick or the draw that decides its place.
  A retry, a ticket's turn and a pair's decode charge nothing, and a shadow charges nothing.
  A canary's request is charged once, under its binding's admission.

- **An ask made again inside one attempt.**
  A host that asks a request again inside one attempt says so (`PlaceRequest::asked_again`), and one that does not is charged again.

- **A retry is known by its attempt.**
  The engine takes a request's first decision from the attempt that its host states.
  A retry that a host states as a first attempt is judged again, and charged again.

- **The limits of one admission answer together.**
  A request that one refuses charges no limit.
  One that goes on is charged in each, except where a new tenant passes a full table uncounted.

- **A charge is kept.**
  A request that is shed later, or whose ticket ends, keeps its charge.
  The gateway's limiter keeps its own in the same way.

- **Tokens at the decision.**
  A limit charges the body's own size, as its host states it.
  A request that states none is charged one request and no token.

- **Output at the decision.**
  Nobody knows an answer's length, so a decision charges no output.
  It checks that the tenant's output budget has paid any debt.

### The true-up at a request's end

- **Tokens that the routes report.**
  The gRPC routes report a lease's tokens, as do HTTP routes with usage under a spec that limits tokens.
  A route that reports none leaves the decision's charge standing.

- **Tokens at the end.**
  At a good end a limit of tokens adds the answer and the prompt's true count, less the body's size charged at the decision.
  The correction can give tokens back, or leave a debt that the refill pays.
  An output budget takes the answer's tokens.

- **What an end gives back is exact while that much of the budget stays spent** from the request's charge on.
  Where less stayed spent and the budget was charged again, it gives back what the refill had already paid.

- **The limit then passes that much more than its budget**, for each request that ends so.
  That is at most what the decision charged that request too much.

- **Who tells the end.**
  Under a spec with an active limit of tokens, a placement that holds a lease asks its host for the request's end.
  `Placement::owes_events` answers `true`.
  The host states the request's counts on that end, and the true-up hears them there.

- **Under a controller the end is a frame.**
  A `Completed` frame states the request's counts, and the controller trues its limits up by them.
  It finds the request's charge under the lease that it filed for it.
  Two requests of one seed keep a charge each there.

- **A placing call's later decision** settles by the size it states, and gives back and takes, where that call asked the request first.
  So does a ticket's turn, at its first decision and under the spec that issued its ticket.

- **A retry is given nothing back.**
  At its good end the total token budget takes only what the request used beyond the size it states.
  So it is for a ticket's turn behind a pushed spec, and for a later decision of a turn's call.

- **An ask marked as made again inside one attempt** also gets no refund.

- **The engine cannot tell that the limits in force charged such a request.**
  A spec may have brought a limit of tokens behind its first decision, and that limit never charged it.
  So the engine errs toward refusing: no limit gives back what it may never have taken.

- **A retry that states no size** is trued up by its output alone.
  Its prompt was charged at its first decision, or never where no attempt stated one.

- **Where the table is full**, a new tenant's first decision can pass uncounted.
  A later decision or ticket's turn can still add to its debt.
  It gets no refund in a part of the table that has passed a tenant uncounted.

- **Which ends settle.**
  A pair settles at its decode's end.
  A good end that states its output and no prompt takes the output, and the prompt's charge stands.
  A request with an item to encode settles at its pair's decode's end too.

- **A controller settles the same ends.**
  A pair that it decides settles at its decode's `Completed` frame, and so does a request with an item to encode.

- **Which ends keep the charge.**
  A failed request keeps its charge, and so does one that is given up.
  A pair whose decode is never sent is given up at its prefill's last word.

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

- **The table of those words** holds the requests out under a limit of tokens.
  A host's bound on requests in flight bounds the live records.
  A record whose lease tells no end stands until the next spec is applied.

- **A spec pushed under a request.**
  A request whose lease was issued under the earlier spec keeps its decision's charge, even if its end reports tokens after the push.
  Its retry is given nothing back, and neither is a held request that takes its turn behind the push.

- **A budget in debt has no room.**
  A long answer can take the output budget into debt.
  The limit refuses the tenant's next requests until the refill pays it.

### A counter's life

- **A forgotten counter is a full one.**
  A counter that has refilled is dropped.
  A limit counts 65,536 tenants at most.
  Past that a new tenant passes that limit uncounted, until a counter is dropped.

- **A pushed spec.**
  The limit at the same place under the same admission name keeps its counters and its counts.
  Changed amounts apply at once, including amounts a tenant's entry adds or leaves out.
  Requests that state no tenant keep the spending in their shared budget too.
  A limit inserted at an occupied place takes that place's spending.

- **A changed `burst_s` applies at once**, as a changed amount does.
  A counter that spent more than a shorter bucket holds is then in debt, until the refill has paid.

- **A name that leaves.**
  A counter whose admission's name or limit's place a pushed spec lacks is dropped.
  A limit at a new list place or under a new admission name starts full.
  A name that comes back starts full too.

- **A limit that gains its first output budget, or loses its last.**
  It starts with full counters, and its series count from zero.
  That holds for the limit's own `output_tokens_per_minute` and for a named tenant's.
  A limit that states an output budget keeps one number more for each counter, and no counter crosses between the two.

## One decision's order

1. The match picks the binding, and so the admission.

2. **The limits**, at a request's first decision.
   A request over any of its budgets is refused.
   A request that passes goes on to the hold or profile.

3. **The hold**, where the admission has load limits.
   A request of a held band passes and books its part, takes a ticket, or meets the cap.

4. The profile places the request.

- **The budget comes first.**
  A request that a limit refuses takes no ticket and no worker.
  A request that waits was charged when it took its ticket.

- **A limit counts every band.**
  A queue's `priority` names the bands that may wait, and it is the hold's word.

## The answer

**The engine sheds the request** with the reason `FlowLimit`, under the name `admission-limit`, and with a retry hint.

- The reason is the one a full queue has: its doc names a queue at its limit and a rate limit's budget.
  The name stands beside the hold's `admission`.
  A host answers by the name: the hold's cap sheds under the same reason.

- The hint is the longest wait among the amounts that refused the request, rounded up to a whole second, from 1 to 65535.
  For a request that asks more than the bucket, that is a full counter.

- Under this name, zero says that no retry helps.
  The request asks more than the whole amount for its tenant, whatever `share` the host reads.

**The SMG gateway answers 429** under the code `policy_rate_limit_exceeded`, with the wait in `Retry-After`.
A zero hint sends no `Retry-After`.
The gateway's own limiter answers 429 under `tenant_rate_limit_exceeded`, so a client can tell the two apart.

A route reads a limit's refusal and its hint through `Unplaced::refusal`, where a zero hint reads as no retry.
The same call names a full hold and a closed admission step.
The gateway does not retry the spec's 429.

**A limit may state how its refusal is answered**, in a block `refusal`: a `status` from 400 to 599, and `headers` added as written.
The engine hands the request's host the block of the limit whose amount had no room, beside the refusal.
The host lends a cell on its request, `PlaceRequest::refusal_block_kept`, and reads the block there: `PlaceRequest::refusal_block`.
A limit that writes none hands 429 and no header.

A refusal names an amount and no limit, so the limits of one admission that state one amount answer alike.
An amount that a tenant's entry writes is its limit's too.

That is built in the crate, for a host that says `answering_refusal_blocks` on its catalog.
The SMG gateway does not say it: its start refuses a spec whose admission that is on writes a block.
A controller does not say it either, and a call that asks a controller hands no block of that controller's refusal.

**The refusal names the amount that had no room.**
The first amount with no room wins, in the order `requests`, `tokens`, `output_tokens`.
The gateway's message carries the word, under the same code.
A budget in debt has room again once the refill has paid it, and the hint counts to then.
Where requests have run out and the body exceeds the whole token amount, the refusal names `requests` and the hint is zero.

The engine's shed carries the amount, as `Shed::amount`.
A decision record kept by an `explain` sample writes the shed's `amount` in the contract's words, such as `LIMIT_AMOUNT_TOKENS`.

Where a host lends a cell on its request with `PlaceRequest::refusal_amount_kept`, a placing call writes the amount there.
The host reads it with `PlaceRequest::refusal_amount`.
The gateway's message ends with that amount, for example `: no room in its requests`.
A controller's refusal names the amount at the gateway too, through the wire's `Shed.amount`.

## Beside the gateway's own limiter

[Rate limit tenants](rate-limit-tenants.md#with-the-gateways-own-limiter) says in what order a request meets the two limiters and what each refusal keeps.

- **The gateway's limiter counts requests and tokens.**
  Only the spec can give the answer's tokens a budget of their own.

| | The gateway's limiter | A limit in a spec |
|---|---|---|
| Where it counts | In each gateway's memory. N gateways give a tenant about N times its limit. | In the host's engine. Under a controller, once for every gateway, for each request that it is asked. |
| What a full bucket holds | A minute's amount. | `burst_s` seconds of each amount, a minute's at the default. |
| A request's tokens | HTTP counts token ids or estimates 1.3 tokens a word. gRPC counts ids. Reported usage settles the charge, except on streamed HTTP answers. | The body's own size, by that same count where the gateway states it. A good end that reports usage corrects the charge. |

## In a host's own process, and under a controller

**In a host's own process** the engine keeps the counters.
Gateways with no controller each count alone.
Set `share` to one over their number so their parts add up to one budget.
Set so, each can still pass one request of up to the limit's amount on a full counter.

**Under `share: auto`**, the default, a host's budget is one part of each amount, of as many as the hosts it states.
That holds for the limit's own amounts and for a named tenant's.
A changed count sets each budget anew at the engine's upkeep, and a counter keeps what it spent.
A larger part gives room at once; under a smaller one a counter over its bucket has no room until the refill has paid.
Until a first count, a limit has room for no request under its first amount: where it refuses one, the hint is one second.
A request that asks more than the limit states keeps the hint zero.

A host that states no count is one host alone, and its budget is the whole amount.
An SMG gateway is such a host in this build, under its own spec.

**Under a controller, the gateways share the controller's counters.**
It charges a request at the ask that it decides and refuses it there if a limit has no room.
Each budget is the tenant's whole amount.
The controller's count reads no `share`.

Its validator checks that each amount times a `share` written as a number is at least 1 in an admission that is on.
Each gateway under it would refuse a spec that fails the check, and keep the one before it.
A controller takes an admission whose scheduler's `mode` is `enforce`, limits and all.

**A good end trues the controller's count up**, by the counts that its `Completed` frame states.
That end is a single request's, or the decode's of a pair or of a request with an item to encode.
[The counter](#the-counter) names the ends that settle there and those that keep the charge.

**A gateway's own engine** counts what the gateway decides alone, by `share`, including a request with no controller answer in time.
So set `share` to one over the number of gateways there too.
Under `share: auto` in a spec that the controller pushes, a gateway's part is one of as many gateways as the controller counts.
Each side's counter holds `burst_s` seconds of its own budget: the controller's of the whole amount, a gateway's of its `share`.

A tenant's combined refill is then two budgets a minute, one at the controller and one across the gateways.
For requests that fit their buckets, each side can spend a full bucket and its refill in one minute under [the bucket's rule](#the-bucket).
At the default that is four budgets.
A change to a leader with full counters adds one bucket more in that minute.
A debt that an end leaves comes on top and depends on the requests in flight.

The sum can rise where a request asks more than a gateway's bucket.
One that does passes on a gateway's full counter, up to its tenant's whole amount, beside that gateway's refill.
With N gateways and full-minute buckets, the minute can reach N + 3 budgets.
That sum allows two budgets of refill, the controller's full bucket and one request of the whole amount at each gateway.
Each such gateway then refuses requests on that budget until the refill covers them.

- The wire names a limit's refusal `admission-limit`.
  It states the body's own size on an ask beside the prompt's, in `DecideRequest.body_tokens`.
  A limit of tokens reads that size where the controller counts.

- The wire has a field for a request's tenant, size, attempt and phase, and for a lease's token counts.
  The gateway states the tenant its route hands it and the size where the route supplies one.

- The wire's shed names the amount with no room, as `Shed.amount`.
  A reader takes a value that it does not know as none.

- A new leader starts each counter full, or as its own earlier lead left it, refilled.
  No counter is replicated.
  What a gateway decides alone reaches no controller's count.
  A request whose answer came behind its ask's wait may be charged twice: at the controller and at its gateway.

- A held band's request waits for its controller.
  The gateway keeps the first ask on its own ticket and sends no second frame while that ask is out.

- The controller can charge such a request twice if the session loses the first answer and the gateway asks again.
  A client that leaves keeps its charge.

- A pick that is given up is asked no second time: the gateway's own engine decides that request.
  That is a pick behind its lease's dispatch deadline, or one with no target to send to.
  Its gateway's limits charge that request no second time: the controller's charge stands.

## What a gateway states

**The tenant.**
A spec with a rate limit that is on asks the host for each request's tenant.
The gateway states the caller that the route hands it, by the fingerprint of its canonical tenant key.
Its own limiter counts by that same key.

An unauthenticated caller with no [trusted tenant header](policy-spec.md#the-tenant-and-the-priority-band) is keyed by its connection's address, where one is available.
Callers known by the same proxy address share that tenant's budget.
A route that supplies no tenant draws on the shared budget.

A request states its tenant in an eight-byte fingerprint.
The rate limit's series and its warning name no tenant.

**The size.**
A gateway that can send a request on unread states a prompt's size where a stage of the spec asks, as a `sent.tokens` term does.
That size is the count of the token ids that a request states, else its text's bytes over four.
A limit of tokens asks for a second size, the body's own, as the gateway's limiter counts it.
The gateway estimates this size on HTTP and counts token ids on gRPC.

It states that size only beside a tenant.
Under `tokens_per_minute`, a request with no tenant is charged one request and no token at its first decision.
Its good end charges the true token counts it reports.

Where a stage asks for the prompt, the gateway gives it the following.

| Road | What it states of a prompt |
|---|---|
| HTTP, a typed route | A pre-tokenized body's token ids on `/generate`, and on a pair's `/v1/completions`. Else the text: for ids to one worker's `/v1/completions`, their decimal text. |
| HTTP, a batch | The first prompt alone on `/generate` and on a pair's `/v1/completions`. To one worker's `/v1/completions`, every prompt: texts joined, ids as decimal text. |
| gRPC | The prompt's token ids, exact. |
| HTTP to one worker, with an `x-smg-routing-tokens` header | That header's ids in place of the prompt's, 512 at most. |
| The realtime selection | Nothing. |

Under a limit of tokens the gateway reads the body on the header's road too.
The charge uses a batch's whole size and counts ids by their number, even where a header states ids.
The realtime selection has no prompt to state.

**Counts at a request's end.**
A gateway reports the input and output counts that the worker's answer states.
On gRPC it states them wherever its spec takes an end, and on HTTP only under a spec that states a limit of tokens.
A limit of tokens takes that end, as a stage that hears it does.

| Road | What a worker's answer states |
|---|---|
| gRPC, a generation | Input and output. The prompt counts once across choices. |
| gRPC, embeddings and classify | The input alone. |
| HTTP chat, completions, responses or messages with usage | Input and output. |
| HTTP, a whole `/generate` answer | Input and output, each prompt counted once across samples. |
| HTTP, a `/generate` stream | Output, and input where one sample alone ends and its last frame names no `index`. |

**The usage frame.**
A chat or completions stream over HTTP states its counts by its usage frame alone.
Under an active limit of tokens or output tokens, the gateway asks the worker for that frame.
It keeps the frame from a client that did not ask for it.
The ask applies to every HTTP chat or completions stream, whichever binding it uses.

The gateway asks for the frame alone, and passes every other chunk on as its worker wrote it.
Behind a worker that then writes a `null` `usage` member on each chunk, a client that did not ask reads that member.
It still reads no usage frame at the end.
Where such a client states `continuous_usage_stats`, the gateway leaves it out of the worker's request.

The gRPC routes and the responses, messages and `/generate` streams report their counts without this ask.
An HTTP stream whose client leaves states nothing, so an output budget charges nothing for it.

## What an operator sees

[Watch a limit](rate-limit-tenants.md#watch-a-limit) shows where to find the series when several gateways use a controller.

| Series | What it shows |
|---|---|
| `smg_policy_admission_rate_limit_requests_total{admission,rate_limit,result,amount}` | Requests at their first decision. The results are `passed`, `refused` and `past-bound`. The `refused` rows alone carry `amount`. |
| `smg_policy_admission_rate_limit_counters{admission,rate_limit}` | A gauge of the tenants' counters the limit holds now, up to 65,536. It excludes the shared counter for requests that state no tenant. |
| `smg_policy_admission_rate_limit_tokens_total{admission,rate_limit,kind}` | Output tokens reported at the good ends of charged requests, under the `kind` `output`. A limit with an output budget of its own or a named tenant's has this one row. |

- `rate_limit` is the limit's place in its list, from 0.
  No label names a tenant.
  A limit with room counts no result for a request that another limit refuses.
  A request that states no tenant counts as `passed` or `refused` on the shared budget.

- **The label `amount`** names the first amount with no room, in the order `requests`, `tokens`, `output_tokens`.
  There is a refusal row for each amount any budget of the limit states, even at zero.
  Their sum is the number of requests the limit refused.

- A push keeps the refusal row of a request or token amount with a count, even if the limit leaves that amount out.
  Where a push adds the limit's first output budget or drops its last, every row of the limit starts from zero, as a new limit's does.
  A scrape reads that as a counter reset.

- **Past the bound**, a new tenant passes that limit uncounted, and its request counts as `past-bound` if the other limits pass it.
  The log names the admission and the limit's place once per limit per document when that happens.

## What can go wrong

| What | What happens |
|---|---|
| A tenant retries at once against a refusal. | A refusal charges nothing. The retry needs room in each budget, and the hint rounds up to a whole second. |
| One tenant fills an admission's hold. | A request is charged when it takes its ticket. A request budget bounds how fast a tenant can take tickets. |
| A tenant spends a minute's budget in one burst. | At the default, as in the gateway's limiter. `burst_s` bounds it to that many seconds of each amount. A load limit of the same admission still guards the pool. |
| A large request waits while smaller ones pass, on one busy key. | It needs a counter that holds its ask, or a full one if it asks more than the bucket holds. Each tenant spends from its own counter. |
| One request asks more than its gateway's part of an amount. | It has room on a full counter where it asks no more than its tenant's amount. Its key then waits at that gateway until the refill has paid. |
| Gateways with no controller get uneven parts of a key's requests. | Each saves `burst_s` seconds of its `share` at the most. One can refuse while another's counter stands full. A controller keeps one count. |
| One caller arrives from many addresses. | Each address gets its own budget where the gateway identifies the caller by address. |
| More tenants than a limit counts. | Past 65,536 tenants a new one passes that limit uncounted. The bound's warning says so. The shared counter for requests with no tenant still counts. |
| Many limits fill a host's memory. | Each limit's bound is its own. [Cost](#cost) gives the number of counters a host can hold. |
| A prompt's size is an estimate. | A limit charges what the host states. A gateway states its own limiter's count: an estimate on HTTP, exact on gRPC. A good end that states its counts corrects it. |
| A pushed spec brings a limit of tokens under a request. | That limit never charged it. Its retry and its turn behind the push are given nothing back, and pay what they use beyond their size. |
| A host states no body size. | Its requests are charged no token at their first decision. A good end that reports usage charges the tokens then. |
| A stream ends with no usage frame. | A chat or completions stream states its counts by its usage frame alone. Where it ends with none, the limit counts that request's prompt alone. |
| A host states one seed for two requests at once, in its own process. | The two share one record of a charge. The second is never trued up, and the first's late word may settle a third's. A placing call draws each seed itself. |
| An answer runs long on a spent output budget. | The end takes that budget under zero. The refill pays the debt first, and the caller's next requests are refused until it has. |
| Many answers end on one output budget at once. | Even a full budget of 400,000 output tokens owes 4.4 million if 600 answers of 8,000 tokens finish together. Refill takes about eleven minutes at the whole share. |
| A worker sends no usage frame when asked. | The gateway asks for usage on each HTTP chat or completions stream under a spec that limits tokens. Without usage, the decision's charge stands. |
| A client leaves its stream before the end. | The end states no count, so an output budget charges nothing for that answer. The request's other amounts still bound its caller. |
| A limit of tokens ends the unread road. | The gateway reads and parses the body even when a routing header supplies token ids. A body it cannot parse gets the gateway's 400. |
| A new leader has none of the old one's counters. | Its counters start full. A tenant can spend one bucket more beside [the sum for that minute](#in-a-hosts-own-process-and-under-a-controller). |
| A controller gives no answer. | Each gateway limits alone, by `share`. With `share` at 1, each hands out a whole budget until an answer comes. |
| A gateway states no tenant to its controller. | These requests spend from one shared budget. The gateway states no body size for them, and their good ends can still charge tokens. |

## Cost

- An admission with no rate limits keeps no rate limit counters.

- Where one pick decides a place with a limit of requests alone, a plain request is charged and then picked.
  That holds beside places of other kinds too, where the spec keeps no sample.

- Where a stage or a count of the spec takes a lease's events, such a pick tells them the same events as any other pick.

- Where a placing call picks another place ahead of the request's maker, the charged place's request is built and its decision charges it.

- A place whose binding lists labels is charged and picked so too, among the workers that carry them, under `round-robin`, `passthrough` or `random`.
  That labelled pick stands where nothing of the spec takes a lease's events and no sample is kept.

- Where a draw of two workers decides every single place of the spec but for the limit, a plain request is charged and then drawn.
  A host that asks for one pick of a picker gets none for that model.

- **A request under a limit** checks its counter, refills the bucket and tests each amount.
  A limit with named amounts looks up the tenant's budget by its fingerprint.
  One with no entries uses its own amounts directly.

- **A request under a limit of tokens** pays at its end too.
  Its pick takes a lease and the engine records its charge under a lock.
  The end takes that record under the same lock.

- So no place whose admission states a limit of tokens is charged and then picked or drawn: its request takes its whole decision.

- Where a draw would decide every single place, a request under a limit of tokens takes its whole decision.
  If the limit charges only some places, the placing call asks the draw's question first.

- **A good end** refills the counter and corrects the token charge.
  An end that states no counts reads no clock for the limit.

- **A request whose binding names no limit of tokens** is placed and leased as under a spec that states none.
  Its binding names no admission, or one whose limits count no token.

- A request outside a limit of tokens keeps its pick, draw or follow of a pin ahead of its maker.
  Its whole decision takes no lease where its placement states its send itself.

- **Under a spec that states a limit of tokens no lease's word is told in line**, for all its requests.
  Each placement that holds a lease there asks its host for the request's end.

- A request outside a limit of tokens pays for that where it holds a lease, and nothing where it holds none.

- **A host's counters.**
  Four limits per admission and 16 admissions give at most 4,194,304 tenant counters, plus one shared counter per limit.
  A limit keeps a tenant's counter until it refills and the upkeep drops it.
  An end can leave a debt, and so can a request over its gateway's part.

- **Their bytes.**
  A tenant's table slot takes 32 bytes for the key, time and two amounts.
  It takes 40 bytes where any tenant has an output budget.
  The tenant counters are spread across 16 tables per limit.

- A load limit of the term `sent.uncached_tokens` reads the estimate of the prompt left to prefill.
  [The admission step](admission.md#one-fact-two-readers) describes that term.

- **The usage frame** costs a gateway one write into a body that it already reads under such a limit.
  For a client that did not ask, the gateway also takes that frame out of the stream.

- **What a limit makes a gateway state.**
  A limit asks for the fingerprint of the tenant key the route hands it.
  Under a limit of tokens the gateway also reads the body on a route that can otherwise pass it unread.

The request's binding picks the admission whose rate limits do the work.

| The binding's admission | Work for a rate limit |
|---|---|
| None. | None. |
| Load limits that hold its band, under `count-only`. | None. |
| The same, at a request's later decision. | None. |
| Load limits that hold its band, under `enforce`. | None. |
| A limit of requests. | Check the counter and charge once if the request passes. |
| Load limits under `enforce` and a rate limit of requests. | Check the counter before the hold. A ticket's turn adds no charge. |
| Load limits, and a rate limit of requests at another binding. | Only the binding that names the rate limit's admission charges the request. |

## Out of scope

- Any change to the gateway's own limiter: its file, its flags, its counting and its answer.

- A request that waits for budget.
  A rate limit refuses, and only a load limit makes a request wait.

- A price for a token.
  The price of the tokens a limit counts is outside the engine.

- Weights, fair shares between tenants, a bound on requests in flight, and counters replicated between controllers.

- `Engine::decide`, as on the admission page.
