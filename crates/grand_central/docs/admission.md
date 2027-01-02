# The admission step: a design

**Target design, built in part: what it still replaces on this page.**
[The target design of the policy spec](design-target-spec.md) changes how a spec writes this step, and [its table](design-target-spec.md#what-changes-against-main) lists each difference to main.
A part that is built leaves the table below, and this page states it as main has it.
What the table still lists is not built.
[The full spec in one file](full-spec.md) shows the target spec whole.

| Part of this page | What the target design does with it |
|---|---|
| [What a load limit is not](#what-a-load-limit-is-not) | When role limits take precedence over a worker's overload flag. |
| [A scheduler by band](#a-scheduler-by-band), on preemption | The engine puts an evicted victim back in its queue; on a `single` binding, over gRPC (without a client `rid`), a standalone gateway re-queues, while other paths answer 503. |
| [Under a controller](#under-a-controller) | Under `share: auto`, a gateway that holds alone takes one part in as many as there are gateways. Here it does so under a pushed spec, and under its own spec with `--router-selector`, a mesh, or the share it finds. |
| [The SMG gateway](#the-smg-gateway) | Under any spec the gateway's own prefill admission and decode admission do not apply. Main refuses the prefill admission beside `--policy-spec` alone. |
| [The road for the gateway's flags](#the-road-for-the-gateways-flags) | Rows 42 and 43 are replaced: a load limit bounds one worker, the scheduler's queue is the one wait, and a gateway refuses the five flags beside a spec. Main refuses the three of row 42 beside `--policy-spec`. |
| The same section, row 44 | The block `overload` leaves a binding, and `refuse_when_all_overloaded` stands on the filter `has-capacity`. |
| [What can go wrong](#what-can-go-wrong) | The second wait, for a prefill slot, goes with those flags. Main keeps it only under a controller with no `--policy-spec`. |
| [Decisions for the maintainer](#decisions-for-the-maintainer) | The rows above turn decisions of that list, among them 2, 12, 13, 14, 26, 34, 42, 43, 44 and 57. |

[The spec's words](admission-spec.md) names the turned fields of an admission.

**Status: the admission step is built, and so are five of the six parts proposed beyond it, whole or in part: [Build order](#build-order) says how far.**
Built on main: an admission judges, counts and holds the requests of its bands, in a host's own process, in an SMG gateway and under a controller.

Ahead of this design main reserved two things: an `admission` block on a spec's binding, and a decision's third answer, the queue ticket.
This page says what the two do, and the block now stands in a section of its own.
[What exists today](#what-exists-today) lists what main has, [Build order](#build-order) each piece, and [Decisions for the maintainer](#decisions-for-the-maintainer) every open choice.

The problem is batch work that floods a pool.
Low-priority requests fill a prefill pool, and interactive requests wait behind them.
Before this design the engine placed such a request or refused it.
It could not make it wait.

This design changes four things that the crate stated.
All four are on main.
A section at the top holds each admission by name, where a spec reserved the block on a binding.
Section 11 of [the design](design.md) reserved that block for a rate limit: it now names the list `rate_limits` in it, and [a limit comes beside the gateway's own](#where-a-rate-limit-fits).
A plugin sees the same priority band as the queue that takes the request.

[Decision 6](design-decisions.md#decision-6-a-gateway-under-a-controller-that-gets-no-answer-in-time) of that design lets a gateway decide by itself when its controller is late: here that gateway places no request of a held band.

**Six parts of this page are proposed, and one is a note.**
[A scheduler by band](#a-scheduler-by-band) gives an admission the words of the gateway's own priority scheduler: that it gets them is settled, and each word has its decision.
[The order inside a band](#the-order-inside-a-band) adds one word more, a queue's `order`, and one criterion of fit for every order.
[The road for the gateway's flags](#the-road-for-the-gateways-flags) proposes how a spec takes over the gateway's own admission.

[A request's size](#a-requests-size) proposes a metric on which a request's part is the tokens that its worker must compute.
[One fact, three readers](#one-fact-three-readers) makes that estimate a fact of the request, which a match can read.
[Two labelled pools](#two-labelled-pools) notes what a spec states of two pools today, and [A word for lines](#a-word-for-lines) says why a spec writes `load_limits` and `rate_limits`.

Built: both words, the fact, its match, a `single` load limit's metric, a band's own queue, ceiling and ageing, and a tenant's highest band, as far as [Build order](#build-order) says.
Built too: that metric on a `pd-pair` binding's two load limits, in a host's own process.
Built too: a queue's word `order`, with its orders `fifo`, `first-fit`, `best-fit`, `smallest-first` and `tenant-fair`.
Built too: the block `scheduler`, which states the hold's words beside `rate_limits` and `load_limits`.
No build has the rest, and this page removes, renames and changes no flag.

## What the step does

1. A spec lists its admissions by name, and a binding names one: [The spec](#the-spec).
   An admission that a binding names is on: its queues' priorities say which bands it may hold, beside its pools' load limits.
   A load limit says at what load a worker of a pool is overloaded.

2. A request outside those bands skips the queue.
   Its profile still checks the worker's load if it lists `has-capacity` or `not-overloaded`.

3. A request in a held band passes when each required pool has room and no ticket waits ahead.
   The queue needs a worker with room under every limit that counts sends.
   [A turn](#a-requests-part-a-turn-and-a-pick) explains how many requests can leave the queue at once.

4. Otherwise the decision answers a queue ticket.
   The host keeps the request and sends its client nothing.

5. The queue with the higher priority goes first.
   Inside a queue the earlier arrival goes first under `fifo`, the default.

6. When a worker has capacity again, the first ticket gets its turn, or a starved one goes ahead: [A scheduler by band](#a-scheduler-by-band).
   Its host asks the engine again, and the request is placed like any other.

7. A ticket that waits past its longest wait is refused.
   So is a new request that would take a ticket once the hold is full.

8. A shutdown ends every wait at once: the host refuses each request it still holds.

```mermaid
flowchart TD
    A[A request reaches its binding] --> B{Is its admission on, and the band held?}
    B -- no --> P[The profile applies its filters and picks a worker]
    B -- yes --> C{Room under limits that count sends, with no ticket ahead?}
    C -- yes --> P
    C -- no --> D{Is the scheduler at its cap of tickets?}
    D -- yes --> F[Refused: the hold is full]
    D -- no --> T[A queue ticket: the host keeps the request]
    T --> U{Does its turn come before its queue's timeout_ms?}
    U -- yes --> P
    U -- no --> W[Refused: it waited too long]
```

## What exists today

| Part | On main | Missing |
|---|---|---|
| The third answer | `Decision::Queue` carries a ticket and its longest wait. The engine over worker lists issues one, keeps the order and gives each its turn. An SMG gateway holds the request meanwhile. | Nothing more. |
| The wire | A decision carries a queue ticket, an ask its request's ticket, and `Released` gives one up. A controller tells each turn. The library's call holds on that ticket. | Nothing more. |
| The spec's block | The `admissions` section lists each admission with its load limits, and a binding names one. Unscheduled `load_limits` run in every host; a `scheduler` needs a host that holds requests. | Nothing more. |
| The class | `match.priority` reads the band the engine cuts to the tenant's cap. | Nothing more. |
| Pressure | A worker's load report, named signals and the worker's overload state. `has-room` judges one worker. A controller's regime frame sums a model's workers for autoscalers. | The reports' feed in a host that does not spawn the engine's task. |
| The count of sends | A profile's tally of sends: what the host sent a worker since that worker's last report. A load limit's `sent.requests` and `sent.tokens` read it, each send at its whole prompt. | Nothing more. |
| A send at the prompt left to prefill | A load limit reads `sent.uncached_tokens` in a host's own process and at a controller, in the `single`, `prefill` and `decode` roles: [A request's size](#a-requests-size). | A gateway's case of it in the `prefill` and `decode` roles under a controller. |
| Unscheduled limits | A `compare` profile decides beside the live one and is only counted. Omitting `scheduler` steers placement with `load_limits` alone and holds nothing. | Nothing more. |
| The gateway's own holds | The priority scheduler, the prefill admission and the request queue. Each gateway runs its own. [The SMG gateway](#the-smg-gateway) keeps the rule for which one holds under the engine. | Nothing more. |

## The class

**The admission names the bands it holds.**
A request's band is its [priority after its tenant's cap](policy-spec.md#tenants).
The spec can name the priority header and its values, and a tenant can have a priority of its own.

- A request that states no priority takes its tenant's `priority`, else the table's `default` of 0.
  The stock table names four bands: 200, 100, 0 and -100.

- A queue's `priority` is a signed 32-bit integer that no other queue of the scheduler states.
  The queue holds its priority and every lower number above the next queue's priority.
  The lowest queue holds every number below its own.
  A scheduler that holds only the bands below 0, which the contract calls sheddable, writes `priority: -1` on its queue.

- A caller can mark its request down into a held band.
  An unmarked request can also enter that band through its tenant's priority.

- A queue that takes priority 0 holds unmarked requests at the default too, as a top queue with no `priority` does.
  A caller can leave the hold by stating a priority above the highest queue priority, unless a tenant's cap lowers it.
  With no written cap, every value in `view.priority.values` reaches its own band.

Two places for the class were weighed:

| Place | What it needs | Verdict |
|---|---|---|
| (a) The match: a binding of its own for the class, by `match.priority`. | A pair's match takes a band in a host's own process and through the standalone service. A binding that names an admission would hold every request it takes. | Not the class's place. |
| (b) The admission names its bands, each queue by its own priority. | Nothing new in the match. A lone queue that writes `priority: -1` holds no request at the default of 0. | Recommended. |

**What `match.priority` is for beside them.**
A match chooses a request's binding, and so its profile and its admission.
The admission may hold the request if one of its queues takes the request's priority.
A binding that takes one class by a header can name an admission that its neighbour does not.
[The policy spec](policy-spec.md#tenants) says how the engine sets the band.

## A request's size

**One new metric, by which a load limit sizes a request at the tokens that its worker must compute.**
Built: the metric on a load limit of the `single`, `prefill` and `decode` roles, for a single, a pair and an encode request, in a host's own process and at a controller, as far as [Build order](#build-order) says.
A prompt has two parts, and an answer is a third number.

| Kind | What it is | Ahead of the answer, an estimate | At the request's end, a count |
|---|---|---|---|
| Uncached input tokens | The part of the prompt that its worker must compute. | The whole prompt less the cached estimate. | The whole prompt less the cached count. |
| Cached input tokens | The part that its worker takes from a cache: the prefix it holds. | The prefix that the host's own record says a worker holds. | The cached count of the worker's answer, and zero where it states none. |
| Output tokens | The tokens of the answer. | Unknown. | The completion count of the worker's answer. |

- "Estimated" marks a number taken ahead of the answer.
  A count is never called an estimate.

- A cached number is a part of the input, never a number beside it.

- Where nobody states a cached number, the whole input is uncached.
  So a size reads high there, and never low.

**A load limit of `sent.requests` or `sent.tokens` is whole at both ends.**
The step sizes a request's part at one request and its whole prompt.
Those two metrics count each send at its whole prompt too, under any profile.
So a turn of 95,000 cached tokens and 5,000 new ones weighs 100,000 on such a load limit, held or sent.

A profile whose `prefix-affinity` says `spill.uncached_credit: true` keeps a second count of the same sends.
There a send to a holder counts the prompt left to prefill, and that profile's stages read it.

**A metric of a load limit, `sent.uncached_tokens`.**
A load limit of the `single` role reads it, in a host's own process and at a controller: [Build order](#build-order), pieces 12 and 13.
A load limit of the `prefill` or `decode` role reads it in a host's own process and at a controller, where bindings of the plans `pd-pair` and `epd` alone name its admission.
An admission that a `single` binding names too keeps the rule of the `single` role.
Every other load limit refuses the name, a load limit of the encoders among them.

- A load limit that reads it counts a send at its tokens less what the picked worker holds.
  That is the credit's own rule, with its two bounds: never under the floor, never over the whole prompt.

- The floor is the mean prefill of `least-load` in the profile that the side's first binding names, or that parameter's default.

- On such a load limit a request's part is one request and its estimated uncached tokens.
  The estimate is its prompt's tokens, less the deepest holding that its binding names among the workers it can go to.
  It keeps the same two bounds.

- A request of text alone states no token count, so both ends size it by its text's bytes over four.
  Its send counts that size less what the picked worker holds of it.
  A profile's own credit counts such a send whole: [`prefix-affinity`](stages.md#prefix-affinity).

- A part's rule, that a request adds to a load limit what its send adds, holds whole on `sent.tokens`.
  On the new metric it holds where the pick is the deepest holder.
  Where the pick holds less, the send counts more than the booking: [A send against its booking](#the-load-limits).

- A load limit that reads `sent.tokens` stays whole at both ends.
  No spec that main takes changes.

- The metric is a load limit's alone: a stage's rule that writes it is refused, by the name as written.
  A profile reads the prompt left to prefill under `sent.tokens` where it writes the credit.
  So it is the one name of a load limit that `has-room` does not take.

- The engine keeps the metric's count apart, under the count's three settings, the floor among them.
  A profile that credits keeps a count of its own: the two differ on a request of text, so no load limit reads a profile's.

- A profile that names no holders states no holding.
  Its sends count whole on either metric, and its requests are sized whole.

**Within the read depth, the estimate is a lower bound of the work at the pick.**
The deepest holder need not be the pick: a load scorer, the spill rule or the KV gate can choose another worker.
The send then counts by what the picked worker holds.
Past the read depth the estimate reads high instead: what lies deeper counts as uncached.
The request's end is counted by its worker's own numbers, which [a limit](rate-limit.md) reads.

**Where the estimate is taken, and how deep it reads.**
Built, for a match: the model's index of cache events alone, in a host's own process and at a controller, on `single`, `pd-pair` and `epd` bindings.
Built, for a load limit of the `single` role in a host's own process: each road of a host's own process, below.
Built, for a pair's load limit in a host's own process: the three roads that hand a pair its prefills' column, below.
Built, for a load limit of the `single`, `prefill` or `decode` role at a controller: the controller's own index of cache events, as far as [Build order](#build-order) says.

No match takes an estimate from a tree or from the record of sent prefixes.

| Road | Who takes it, and from what | Its unit, turned into tokens | How deep it reads |
|---|---|---|---|
| A gateway on gRPC, in its own process | The gateway's engine: the model's index of cache events where it holds a block, else the token tree that the gateway lends. | Whole blocks times the block size, or the tree's tokens. | The index: the request's block hashes. A tree: its host's own bound. |
| A gateway on HTTP, in its own process | The gateway's engine: the string tree that the gateway lends, or the engine's record of sent prefixes. | UTF-8 bytes, at four a token: an estimate twice. | The record: the request's hashes. A tree: its host's own bound. |
| A gateway under a controller | The controller, from the ask's frame: the prompt's tokens and its block hashes, against its own index and record. | Whole blocks. | The hashes that a frame carries. |
| A host that links the library | Its own engine, from what the host lends, else the engine's record of sent prefixes. | As the source gives it. | As the source reads. |

- **The read depth.**
  A request carries `view.max_block_hashes` block hashes: 4,096 by default, and 8,190 at most.
  No hashed source matches deeper, so what lies past that depth counts as uncached.

- At a block of 16 tokens the default reads 65,536 tokens deep.
  The turn above then reads as 65,536 tokens held of 100,000, and is sized at 34,464.

- Past the depth the estimate overstates the uncached part.
  That is the safe side for a load limit, which holds the request longer than it must.
  It is the wrong side for a match: [One fact, three readers](#one-fact-three-readers).

- A spec that sizes long warm prompts raises the depth.
  At the bound a block of 16 tokens reads 131,040 tokens deep, and a larger block reads deeper.

- A spec that reads the estimate at a depth of 256 hashes or fewer gets one WARN at its start.
  Nothing else says that its long warm prompts read as nearly whole.

- The WARN says the depth in blocks: a block's size in tokens may be learned only at run time.

**The roads of a host's own process.**
A held request is sized by the rows that its decision is named, on whichever road names them.

| Road | What the estimate reads |
|---|---|
| An index of cache events | The index's rows: the whole blocks that the deepest holder holds. |
| A tree that the host lends | The tree's match, where it names a worker the request can go to. |
| A placement map that the host lends, under a hash index | The deepest head that names such a worker. |
| The engine's record of sent prefixes | The record's rows: the deepest prefix that such a worker was sent. |
| A profile that is handed its column whole | The column's deepest entry. |
| A pinned key | Its road's rows, as above: the step stands ahead of the read that follows a pin. |

- A send that a sessions rule keeps from the profile counts whole.
  Such a request may book less than its send counts.

- A pair is sized by its prefills' column, where its own profile reads holders at the prefill phase.
  The estimate reads the column's deepest entry among the prefills that the pair can go to.

- An encode request of a held band is sized as its pair is, with an item or with none.
  One of a band that its admission does not hold takes no step.

- Every encode request states what its prefill holds, where its own profile reads holders at the prefill phase.
  So its prefill's send counts what that worker leaves, as a pair's send does: in every band, and under no admission too.

- Three roads fill that column: the index's rows, the record's rows, and the match of a tree that the host lends for the prefill phase.

**Where no estimate is to be had, the size is the whole prompt.**

- A request that the record names no worker for, among those its binding can send it to.

- A request sent on with its body unread, and a call that states no prompt.

- A profile that reads no holders: nothing is named for its requests.
  A pair whose prefill profile reads none is such a request: it takes its step ahead of its decision.

- A request that its decision declines ahead of its rows: a wire it does not state, or a demand that no worker meets.

- A ticket that a load limit of another metric issued, where a later spec's load limit reads this metric at its turn.

**When it is taken.**
A decision charges its limits first.
On a load limit of `sent.requests` or `sent.tokens` it judges its load limits next, and names the request's holders behind them.

- On a load limit that reads the new metric, a held band's request takes its step inside that naming.
  The step stands where the decision is handed its named rows, ahead of every stage.

- The binding is known there, so the naming is its profile's own: by that profile's words, among the workers of the binding.

- A pair takes its step inside its first decision, where that decision is handed its prefills' column.
  A pair that the step answers has no stage asked and no compare profile counted, and it renews no pin.

- `PairLists::decide` takes no hold step and keeps no booking: it issues no lease.

- A request that passes is decided over the same rows: no road takes a second walk.

- A request that takes a ticket there has no stage asked, and nothing is kept of where its prompt would go.
  It leaves its ticket and its count.
  Inside a tree its match still marks the path it walked as used, as every match does.

- No key's rows answer ahead of the step.
  A pinned key's request follows its pin behind the step, so a ticketed request renews no pin.

- A ticketed request is named again at its turn.
  Its ticket keeps the part it was issued for, whoever holds its prompt by then.

- A request that its decision declines ahead of its rows takes the step behind that decision.

- A retry and a decision that a placing call makes again take no step, as on any load limit.

- A request that is not held takes no estimate and pays nothing new.

**The output's side.**

- On a decode pool's load limit a request's part is one request and its whole prompt: the context that a decode worker holds.
  A decode's send counts whole under the credit's rule.

- A send counts no output tokens: nobody knows an answer's length at a decision.
  A load limit may still name `request.max_output_tokens` to test whether a worker has room for the request's own bound.

- Output is counted at a request's end, where a limit reads it.

- **A pair.**
  The estimate is its prefill side's, from the naming of the prefills alone.
  Its decode counts whole, in the first call and in a later one.

- So a pair's pick puts its estimate on its prefill worker and its whole prompt on its decode worker.
  A load limit of the `decode` role that names the metric reads whole tokens, as under `sent.tokens`.

**Two roads to the size were weighed.**

| Road | What it needs | Verdict |
|---|---|---|
| (a) A new metric of a load limit, `sent.uncached_tokens`, beside `sent.tokens`. | One new word. No spec that main takes changes. | Recommended. |
| (b) A load limit's `sent.tokens` follows its profile's credit. | No new word. A marked break for specs that main takes, and a load limit's meaning hangs on a word of a profile. | Not recommended. |

**What is new**, each row the maintainer's to grant:

| # | What is new | Recommended |
|---|---|---|
| 1 | A metric of a load limit, `sent.uncached_tokens`: a send counts at the prompt left to prefill. A stage's rule refuses the metric. | Yes: decision 46. |
| 2 | A request's part on such a load limit: one request and its estimated uncached tokens. | Yes: decision 47. |
| 3 | The place of a binding's naming of holders: ahead of the load limits, for a held band's request on such a load limit. | Yes: decision 48. |
| 4 | A fact of the request that the engine takes itself: its estimated uncached tokens. No rule of a profile reads it. | Yes: decision 50. |
| 5 | A field of a match, `match.uncached_tokens`: a range from `min` to `max`. | Yes, and built first: decision 51. |
| 6 | One criterion of fit for every order, and a meaning for `best-fit`. | Yes: decisions 52 and 53. The criterion is built with `first-fit`, and `best-fit` is built on it. |
| 7 | Two words of a spec in the place of two: [A word for lines](#a-word-for-lines). | Yes, in one piece: decisions 54 and 55. |
| 8 | One WARN at a spec's start, where it reads the estimate at a depth of 256 hashes or fewer. | Yes: decision 56. |
| 9 | No flag, no series, no field of the wire and no protocol number. The size and the match change no spec that main takes. | |

## The load limits

**A load limit is read on each worker of one pool by itself.**
An admission lists up to six load limits across its roles, or none when it states a rate limit.
Each limit gives the measurements (`metrics`) and the bound (`limit`) for one worker.
The filter `has-capacity` uses all of that worker's limits.
The scheduler counts a worker as free by the limits that count sends.
Under `first-fit` and `best-fit`, a ticket also passes over a worker that a separate limit with a `request.` metric refuses ([request values](#the-values-and-the-pool)).

### The values and the pool

- **Which values.**
  The names are `has-room`'s: the `load.` fields of a report, `sent.requests`, `sent.tokens`, `candidate.in_flight` (on `single` and `prefill`), a declared `signal.<name>`, `request.prompt_tokens` and `request.max_output_tokens` (paired with at least one worker metric or signal limit).
  There is no second vocabulary.

- **Request values.**
  `request.prompt_tokens` and `request.max_output_tokens` are judged per request against each worker's published remaining room without latching its standing overload mark, never count as persistent sends, are omitted from the load-limit gauges, and enter `first-fit` and `best-fit` queue fit and ranking.
  A limit with a `request.` metric that counts no sends also refuses a worker by itself: from its ceiling until the worker's load is at or below `reopen_at_percent` (90 by default), and while its `signal.<name>` capacity is zero or less, or older than its `max_age_ms`.
  A `first-fit` or `best-fit` ticket then takes no turn for that worker and puts no request out there, whatever `refuse_when_all_overloaded` says.
  So where the only worker with room for the prompt was full and now stands between 90 and 100 %, the ticket waits until that worker reopens, another worker has room, or the ticket starves.
  `fifo`, `smallest-first` and `tenant-fair` do not read this refusal, and it never covers a worker with no report.
  A request with no `max_tokens` counts zero output tokens.

- **Which pool.**
  A pool is the workers of one side of a plan, for one model.
  The plan is the one that the admission's bindings state.
  A pair has two.
  Write a load limit for the prefill pool's queue or work, and one for the decode pool's KV usage.

### Encode requests and the encoders' pool

- **Under `epd`.**
  A load limit listed under `prefill` or `decode` reads that role's workers, as a pair's does.
  A load limit listed under `encode` reads the encoders' pool.
  An admission holds requests there as under a pair's plan, in a host's own process and in the standalone service.

- **An encode request.**
  It is judged as its pair is: once, at its call's first decision, with an item or with none.
  Its part is its prefill's send.
  No tally takes an encoder's send, so an item adds nothing.

- **An encode request with an item, under a `single` or `pd-pair` binding.**
  The engine declines it under `binding`.
  Its binding's admission is asked first: rate limits charge it, and no hold takes it.
  A limit under `enforce` with no room sheds it under `admission-limit` instead.

- **An encode request under a hold.**
  A held request has no decision: no encoder works ahead of its turn.
  One that passes keeps a booking as its pair does.
  The booking stands while its encoders work: no clock ends it, only its prefill's send or its host's release.

- **Given up at an encoder.**
  The request's booking ends, and the ask that its call makes again keeps none.
  So its part stands on no worker until its prefill's send.

- **Encoder limits steer requests with media.**
  The gateway and standalone service supply encoder lists for requests with items.
  An encoder reports load but has no tally of sends, so its limits never hold a ticket.
  A request with no item needs no encoder.

### Each worker's load, and the workers that count

- **An example.**
  A pool has two workers, and a load limit of `limit: 4` reads `load.queued` and `sent.requests`.
  Worker A carries 4 and worker B carries 1: A is overloaded, and B has capacity.
  So a request of a held band passes, and with 4 on B too it waits.

- **A worker's load and its ceiling.**
  A worker's *load* under a load limit is each metric's value times its multiplier, summed over the metrics and read on that worker.
  Its *ceiling* is `(1 - headroom_percent / 100) * limit`.
  No sum over a pool judges a request.

- **Overloaded, and capacity again.**
  A worker is *overloaded* when any limit for its role closes at the request's priority.
  A limit closes at its ceiling and reopens at or below the `reopen_at_percent` mark, strictly below the ceiling.

- **When a request waits.**
  Each required pool needs one worker with room under all limits that count sends.
  A mixed limit such as `load.queued` plus `sent.requests` counts sends.
  A separate limit on KV usage never holds the queue.
  A separate limit with a `request.` metric holds `first-fit` and `best-fit` tickets alone ([request values](#the-values-and-the-pool)).

- **A signal in a load limit.**
  A `signal.<name>` metric reads each worker's value, which lands with its report.
  It is fresh by its signal's own `max_age_ms`.
  When `limit` names a signal, each worker's own value takes the number's place.
  At zero or less, that worker is left out.

- **The running window as a limit.**
  `limit: load.max_running` reserves headroom against each worker's maximum concurrent requests.
  A complete report's positive window applies at any age.
  Otherwise the worker's `max_num_seqs` or `max_running_requests` registration label applies.

- **A worker that states no window is counted and not bound.**
  Its infinite ceiling keeps it under this limit while other workers keep their own windows.
  It can take a turn if the other limits that count sends have room.
- The engine names each such worker in one warning and counts it in `smg_policy_admission_load_limit_workers_without_window`.
  The use ratio omits them from both sums.
  A limit using a load metric still needs a valid measurement to count the worker toward queue capacity.

- **A window that a controller is given as a field alone binds late.**
  A load limit asks the worker for its label, in a gateway and in a controller.
  A worker that is registered at a controller with `max_running` and no such label states no window until its first complete report, and again while it holds none.
  Write the window as a label to bind the worker from its registration on.

- **A label states one number for the whole worker.**
  A report states the sum of its ranks' windows, and a label is read as written.
  So a worker of several ranks is bound alike with no report only where its label states that sum.

- **A label is a number from 1 to 65,535.**
  A label above 65,535 reads as 65,535.
  A label of zero, or one that is no number, states no window.

- **A partial report keeps the last complete window.**
  A partial, excluded-rank, or mixed-window report still states those ranks' running requests.
  Its window stays the last complete window, else the registration label.
  A complete all-zero report or restart clears it.
  A report that lists a worker's old and new rank IDs together, while its ranks are renumbered, states a window for itself alone: later partial reports keep the window from before.

- **Which workers.**
  A load limit counts the workers a decision takes before its overload veto: ready, with no open breaker and no liveness veto.
  Of these it counts the ones with a value of every `load.` name and a fresh value of every signal it reads.

- **Under labels.**
  Where the admission's bindings list `labels`, a pool is the workers of its side that carry every label.
  No report and no send of another worker moves a load limit.
  A worker whose labels change joins or leaves the pool as one that registers or leaves does.

### How a send counts and leaves

- **The engine's own sends.**
  A `sent.` metric reads that side's tally of sends: what this host sent a worker that no report states yet.
  The tally takes every send a profile hears of, whichever profile decided it, but one.
  So a load limit counts a request from its send on.

- **The exception: a send that nothing could read.**
  Under a spec whose stages read no tally, the load limits alone read one.
  The place that one pick decides then states its send and end only where its list names a worker of a load limit's pool.
  [Cost](#cost) counts the saving.

- **A worker that a pool takes later comes without those sends.**
  A pool takes a worker at the next request of its admission that this engine decides.
  Where the host hands its lists, it takes one at the next check at the latest.
  That follows a host's start, a push that turns a load limit on or widens a pool, a relabel, or a registration.

- **The load limit reads that worker low by each such send.**
  With a written `scheduler` the worker can then take as many requests past its ceiling, and a held band's request can pass by them.

- **It reads low until the request ends**, or until a report sampled at or after the send states it.

- **Against a load limit that counted the send**, it lasts as long where the host tells the request's end and no `sent_ttl_ms` is set.
  Where an end takes nothing, it lasts until `sent_ttl_ms`, that report or [the worker's own change](policy-spec.md#the-tally-of-sends).

- **A stage that a later spec brings reads its tally without them too.**
  It moves picks until each such worker's next report, and takes no worker past a load limit.

- **Under a controller the gateway's own load limit judges only what its own engine decides.**
  It counts no send that its controller placed, and no report reaches it.

- **A missed send reads low there until its request ends.**
  Against a load limit that counted it, it lasts as long where that end is told.
  Where an end takes nothing, it lasts until the worker's own change, or until the tally's far bound lets the send go.

- **A send leaves a load limit at its request's end**, where its host tells that end.
  Every limit check reads the tally less the ended sends, and an end on an overloaded worker rejudges that worker at once.
  `has-room` and a profile's other stages read the tally whole, and keep their answers.

- **Where an end takes nothing**, a send counts until a report states the work, or to its time limit.
  That holds for a host that tells no end, and under `sent_ttl_ms`.

- **An end takes a send only from a tally that counted it.**
  Under a controller a request can end with no dispatch told, and a tally that counts a send at its dispatch holds none of that request.

- **A place that holds no lease states its send and its end.**
  [Cost](#cost) says which place holds none.
  Its placement tells that end where its host says it, or where the host lets the placement go.
  So its send leaves a load limit at its request's end.

- **Such a placement tells its end while the spec in force at its send stands.**
  A send made under a spec with no load limit tells no end, and neither does one whose spec a push has replaced since.
  That send counts as one whose end takes nothing.

- **An SMG gateway tells each request's end where its load guard goes**, under a lease or with none.

- **A gateway under a controller reads no worker's load.**
  There a send whose end takes nothing stays on its load limit until `sent_ttl_ms`, where the profile sets one, or its worker's next membership change.
  So its own load limit reads high by each such send it counted.

- **A send that a report crosses can count on past its end**, and the load limit reads high until its worker's next report.
  One is decided ahead of the report's sample and sent behind it.
  The other is sent behind it and ends ahead of the report's first read.

### Sends across a push

Moved to [`admission-spec.md`](admission-spec.md#sends-across-a-push).

### Picks kept from a profile

- **A pick kept from its profile.**
  A sessions rule that says `rule_placed: untold` keeps its picks from every profile's tally.
  Where an admission with a load limit is on, the admissions count such a pick's send in a tally of their own.
  A load limit reads the two as one.

- **A kept pick's send leaves its load limit at its request's end**, as any send does.
  Its end is told to the admissions' own tally alone.

- **That tally goes on across a push under the same `sent_ttl_ms` and `sent_report_delay_ms`.**
  Under any other push it starts anew: with no send where it has no time limit, and with its sends as they stand under `sent_ttl_ms`, ended or not.

- **So under no time limit a changed delay costs it the kept picks in flight**, where a profile's tally goes on in place.
  The load limit reads low by each of them, until that pick ends or its worker reports.

- **A kept pick can miss a push.**
  Told across the push's end, it lands in the old tally alone where the push changes a profile's `sent_ttl_ms` or `sent_report_delay_ms`.
  Where the push states the pool's first load limit, it lands in no tally.

- **The load limit reads low by such a pick** until it ends or its worker reports.
  Its end takes no other send out.

### A request's part, a turn and a pick

- **A request's part.**
  A request adds to a load limit what its send adds to the load limit's `sent.` metrics or `candidate.in_flight`: one request, and its prompt's tokens.
  [A request's size](#a-requests-size) proposes a metric on which both are the prompt left to prefill.

- **Without a `request.` metric, an arrival checks capacity without testing the request's size.**
  A held request keeps its size.
  Until the ticket starves, `first-fit` and `best-fit` check it against one worker's remaining capacity in each pool ([the order inside a band](#the-order-inside-a-band)).

- **A turn, with numbers.**
  Ten requests wait on tickets, and three workers have capacity again: three tickets take their turns, and seven wait on.
  The fourth goes once one of the three has been placed or given up, if three workers still have capacity then.

- **The rule of a turn.**
  Each pool that counts sends reserves one place for the ticket until placement.
  Limits that count sends decide how many workers have room for a turn.
  For a `first-fit` or `best-fit` ticket that has not starved, a worker that a separate limit with a `request.` metric refuses does not count either.
  On return, a `first-fit` or `best-fit` turn rechecks its size against the pool's maintained fit summary when the pool's only load limit is a fixed finite `sent.` limit with no `request.` or `candidate.in_flight` metric.
  An aged bypass skips that recheck, while a starved turn booked under its band's mark takes it too.
  An oversized part under `share` below 1 skips that recheck; a refused return waits again or is refused if the queue is full.

- A turn puts nothing on a worker and names no worker.

- **An arrival takes no turn.**
  It needs more workers with capacity than turns out in each required pool and no ticket waiting ahead.
  Concurrent arrivals can pick the same worker and exceed its ceiling.
  Before the first gateway count, `share: auto` allows the gateway one pass.

- **The pick.**
  The turn ends where the placing call picks its workers, and the request's part goes on each picked worker there.
  The part stays there until its send enters the tally, or until the request is given up.
  A pair's decode worker keeps it until the decode's send.

- **The profile picks the worker.**
  The filters `has-capacity` and `not-overloaded` read the worker's verdict.
  A profile without either filter can pick an overloaded worker even when another has capacity.

- **Under a `share`.**
  With `share` under 1 a gateway keeps to its part on each worker.
  The worker's load then reads what its report holds of others, and the gateway's own sends and picks divided by the share.

- An example: under a share of a quarter, a worker that can hold 12 takes three of the gateway's requests, and no fourth.
  Where the bound is no whole number of requests, the request that reaches it still goes: at 2.25, three go.
  A gateway with nothing of its own on a worker reads that worker's whole load against its ceiling: its first request there goes whatever the share.

- **Several load limits.**
  A worker has capacity for placement while every limit for its role is open.
  The queue tests only limits that count sends.

- **A booking** is a ticket's turn and, from a request's pick on, that request's part on the picked workers.
  A request of a held band that is placed keeps one.
  It ends when the request's send enters the tally, or when the request is given up.

- **A send against its booking**, as built on a `single` load limit.
  On a load limit that reads the new metric a send counts at its tokens less what its worker holds.
  So it can count more than the part that was booked, and never more than the whole prompt.

- **A decode call that sends to nobody.**
  A pair may ask for its decode in a later call.
  Where that call can send to none of its picks, a host's own engine puts the pair's part on its decode worker again.
  No capacity is tested: the request passed once.

- **Under a controller that return is not built yet.**
  A decode call that sends to nobody puts no part on a worker again there.

- **Limits without sends.**
  If every limit reads only reports or signals, omit `scheduler`.
  These limits steer placement even on a host that supplies no priority bands.

### How the gate closes and opens

**No guess with a time to live.**
A hold that books each release for a fixed time guesses.
Too short a time lets a burst through an open gate, and too long a time wastes capacity.
The tally counts a send until a report sampled at or after it states the work.
`sent_ttl_ms` stays a far bound.

**A load limit of `sent.` metrics alone bounds what is sent between two reports, not the work in flight.**
A report ends the count of the sends before it, and such a load limit reads nothing of what the report states.
So a request that runs on past its worker's report is counted no more.
To bound the work in flight, a load limit reads a `load.` metric beside its `sent.` metric.
On `single` or `prefill`, `candidate.in_flight` counts that work, and no report clears it.

Right after a push, a load limit on `candidate.in_flight` does not count a request picked under the spec before until it takes its load guard or ends.
Until then the limit can admit one extra request for each such request.

**A missing report field or fresh signal closes the limits that need it.**
A failed poll leaves the last sample and its original time intact.
A load record counts at any age, and a signal's value through its own `max_age_ms`.
A limit on sends alone needs neither.
A worker with no load record, joining or withdrawn, treats absent report metrics as zero and is vetoed and held by local sends wherever a ceiling is known.

**A worker starts idle until its first report.**
At join or startup, the monitor publishes any queued report of the `Ready` worker with its original sample time.
If the worker has no report or withdrawal, the monitor starts it with an idle record for admission alone.
A `load.` limit counts it as idle until the engine answers.
A limit that reads a signal waits for the first report that states it.
The starting record states no signals and acknowledges no sends.

Only the latest successful poll can withdraw a pinned rank by omitting it.
A failed fetch for another model leaves that answer in force, even if the failure reaches the monitor first.
A push received since that poll began keeps the rank's record.
A registry rebuild preserves the last publication for each registration without refreshing its sample.
A full stop clears those records, so the next start can count the same workers anew.

**A lower mark gives a worker its capacity again.**
A worker is *overloaded* from the moment its load reaches its ceiling.
It has capacity again when its load is at or under `reopen_at_percent` percent of the ceiling, and under the ceiling.
So at `reopen_at_percent: 100` it stays overloaded at its ceiling, and has capacity again under it.
A load within one part in two to the 40th of a ceiling or a mark is at it: sums of decimals round, and a bound that a spec's decimals name is met at that decimal.
So a worker bounded at 2.97 stands at its bound with three requests weighted 0.99, whose sum reads a step under 2.97.
No part of a load is under zero: every multiplier is above zero, and a signal's value under zero counts as zero.
So no two sizes cancel in a load.
A gateway's part under `share` is such a bound too.
A pool that counted no worker opens with its first counted worker that stands under its ceiling.
After an eviction, a ticket still needs a worker with capacity in each required pool to book a turn.

A lower mark needs no clock.
A window of seconds would read one sample under a ten-second poll and a hundred under a stream.
One spec would then act differently by host.

### Who computes a load limit

**Who computes it, and when.**
The engine keeps one word for each worker and two counts for each pool, for an admission and a model.
It restates a worker at four events: a load report lands, a send is counted, a worker joins or leaves, and a signal's value ages out.
A report restates its own worker alone.
The engine writes a worker's word in one step, then updates its pool's counts.

Each decision checks the next expiry against its clock.
After that instant the engine checks the affected workers before judging the request.
The periodic check also runs once a second, and every 100 ms while a request waits.
So a held request gets its turn at most about 100 ms after a worker recovers, whatever the cause.
A worker that is lost while a request waits is counted out within 100 ms too.
The early check reads the workers of the lists that stand.
Where the host hands its lists (`ModelLists::pools_of`), it first joins the host's next ones, so behind a pushed spec or a dropped list it reads their workers.
Where the host hands none, behind a pushed spec or a dropped list it knows no worker, and adds no turn until a request has asked the next list.
`InProcess::run` and `Gateways::run` make this early check.
A host that calls `DecisionEngine::sweep` on its own timer gets none: its timer's period is its bound.

A request's end adds the request's part to its worker's ended sends in the tally, behind one lookup of the worker's row.
If any worker stands overloaded, the end rejudges its own worker at once, reading the tally less the ended sends.
Every overload check and restate reads the tally less them, and the first read of its next report starts them anew.

An arrival checks a flag for its model and band.
With the gateway count known, an open flag lets it pass without a lock or a write.
Each pool counts the ticket turns out against the workers with capacity.
For `first-fit` and `best-fit`, a pool whose only load limit is a fixed finite `sent.` limit with no `request.` or `candidate.in_flight` metric reads its maintained fit summary without locking when clean and locks only to drain dirty slots.
Oversized parts under `share` below 1 and other pools whose limits count sends lock the list of workers, one pool at a time.

### What a load limit is not

**A load limit is no second count of the regime frame.**
A controller already sums each model's workers for autoscalers: by zone, over every role, once a tick.
A load limit reads one side's pool, by the names its spec picks, at each event and in any host.
It starts from the workers that frame counts.

**The worker's own overload flag.**
When the admission lists limits for a role, they supply the verdict for that role in place of the worker's flag.
Other roles keep the flag.
The host still checks its prefill slots.

## The spec

Moved to [`admission-spec.md`](admission-spec.md#the-spec).

## A ticket's life

This section is a host's own process.
[Under a controller](#under-a-controller) says what changes there.

- **Issue.**
  A request in a held band takes a ticket if a required pool has no room under limits that count sends.
  It also waits behind earlier tickets.
  The ticket states the longest wait left.

- **Wait.**
  The host keeps the request and its connection, and sends no byte.
  Nothing is kept for a waiting ticket: no worker, no lease and no turn.

- **Order.**
  Among a model's tickets the queue with the higher priority goes first, then the earlier arrival.
  No ticket passes the one ahead of it, but for a starved ticket and under an order other than `fifo`.
  [A scheduler by band](#a-scheduler-by-band) has the ageing, and [The order inside a band](#the-order-inside-a-band) the orders.

- **Capacity.**
  A worker has capacity while it is overloaded under no load limit of its pool.
  The first ticket takes its turn while each pool on its road has more workers with capacity than turns out.

- **A ticket's part.**
  A ticket keeps the part of its filing: one request, and its tokens.
  No estimate is taken again while it waits.
  Its pick puts that part on the picked worker, its decision names holders anew, and its send counts by the pick.

- **Pacing.**
  A turn counts its ticket, the pick puts the part on a worker, and the tally counts the send.
  So two tickets woken together never take one worker's capacity, and no booking waits on a timer.
  Between two reports, an end on an overloaded worker rejudges it and wakes waiting tickets in the same call.

- **An end on an overloaded worker wakes waiting tickets at once.**
  Under a controller, the wake runs when the gateway's completion reaches the controller; the next periodic check remains the fallback.

- **A dispatch that shrinks a booking or moves it to another worker** can wake a waiting ticket in the same call.
  So can a prefill's end when it releases a booking for an unsent decode.

- **A report's own figures give a worker its capacity back in one piece.**
  A `load.` figure stands until its worker's next report, and counts work that ended since.
  That capacity comes back together, at that report.

- **Turn.**
  A turn is a decision, never a send.
  The host asks the engine again with the ticket, and the profile places the request or sheds it.

- **A turn nobody takes up.**
  A turn has the bound a lease has for its dispatch, five seconds on main.
  Past it the ticket ends as abandoned, and its booking with it.
  A host that drops its wait gives the ticket up at once.

- **Longest wait.**
  A ticket past its band's longest wait ends: its queue's `timeout_ms`.
  Its host refuses the request, with a retry hint drawn from the scheduler's `retry_after_s` by the request's seed.

- **Cap.**
  At the cap a new request that would take a ticket is shed at once, a high band's too: `FlowLimit`, under the name `admission`.
  So is a request of a band at its queue's `size`.
  No held ticket is put out for it, and no shed reason is new.

- **Workers that leave.**
  Tickets belong to an admission and a model, not to a set of workers.
  Replaced workers only change which workers have capacity.
  A pool left with no worker gives every ticket its turn at once, and holds no new request: each is shed with no endpoint.

- **Between two worker lists.**
  A host may drop a pool's list before a request asks the next.
  A host that hands its lists (`ModelLists::pools_of`) has the engine take the next one itself: once a second, and while a request waits every 100 ms and at a join or a leave.
  It takes those of each phase that a binding of the model places, but no list that counts no worker, and no pair with such a side.
  An SMG gateway deciding for itself hands a canonical model's unambiguous regular single list (one regular wire, no provider worker, no HTTP prefill worker or held HTTP prefill token count) and its unambiguous pair list (HTTP or gRPC, plus gRPC encoders when the EPD router is mounted and encoders stand, with no provider worker or held other-wire pair).
  Mixed models on conflicting wires within a phase (both regular wires, regular beside HTTP prefill, or both HTTP and gRPC pairs) and controllers hand none yet.

- **Between two lists of a host that hands none**, the pool counts no worker.
  One ticket's turn comes with no worker counted, each time that the engine looks and finds no list there.
  Only the check once a second looks for that: neither the early check nor another model's new list adds such a turn.
  Such a turn books no capacity, so its request can go over the load limit.
  Its request has the next list asked, and the others wait.

- **The encoders' pool is the exception**, where a load limit reads it.
  With no list, or a list with no worker, the load limit closes nothing, and no ticket takes its turn by it.
  A request with no item needs no encoder: its pair's load limits judge it.

- **A request with an item** is shed there with no endpoint, as at any pool with no worker.
  One that waits on a ticket is shed so at its turn: its pair's load limits give that turn, or its longest wait ends it.

- **A load limit of the `single`, `prefill` or `decode` role says nothing between two worker lists.**
  It writes no warning and shows no row of its gauges until the next list comes: from the host, or with a request.

- **Across a pushed spec.**
  A ticket that keeps its place stands on the later spec's load limits.
  Where the host hands its lists, the next check takes them, and every ticket waits on.
  Else those count no worker until a request asks a list of the model.
  One ticket's turn at a time comes so: its request has the list asked, and the others wait.
  The check once a second gives it, even where no worker is ready.
  That request is not held again, so it is refused if no worker is ready when it asks.

- **Shutdown.**
  A host closes the step as the first act of its shutdown.
  Every ticket ends at once, and the host refuses each request with the retry hint.
  Behind the close a request that would take a ticket is shed `PolicyDeclined` under the name `admission-closed`, with the retry hint.

- **A request that had its turn** is not held again.
  A decision with `attempt` above zero passes the step, and so does a pair's decode decided again.
  So does an ask that its host states as made again inside one attempt, with no ticket.

**A pushed spec.**
A ticket lives under the spec in force.
It stays with the admission of its name, as a profile keeps its stages by its name.

| What the later spec does | What a waiting ticket does |
|---|---|
| It keeps the name, which still holds the ticket's band under a `scheduler`. Its load limits may change. | It keeps its place. The later load limits decide its turn. |
| It changes a queue's `timeout_ms` or `size`, the scheduler's `size` or `retry_after_s`, or the list `queues`. | It keeps its wait, and no cap puts a ticket out. A refusal draws from the later range. It stands in its band's later queue, by its arrival. Under `tenant-fair` its tenant keeps its place among the turns, and a tenant of two queues that join keeps the earlier of its two places. A push may shift a tenant's turn by one round. |
| It holds the band no more: by its changed queues or by removing `scheduler`. | Its turn comes at once. So a push that ends a hold releases what it held. |
| The name leaves, or no binding names it for the ticket's model. | Its turn comes at once. The later spec decides the request and does not hold it again. |

While a later spec is put in force, a request of an admission that holds a waiting ticket waits for that step, and passes no ticket that waits.

The calls a host makes, as a sketch:

```rust
// The host says that it holds requests.
impl StageRegistry { pub fn holding_requests(self) -> Self; }

pub struct Ticket { pub id: u64, pub max_wait_micros: u32 }
pub enum Turn { Now, Waited { retry_after_secs: u16 }, Closed { retry_after_secs: u16 } }

impl InProcess {
    // As today. A held request answers a new case, `Unplaced::Held(Ticket)`.
    pub fn place<'a>(&'static self, request: &PlaceRequest<'a>) -> Result<Placement<'a>, Unplaced>;
    // Ends at the ticket's turn, at its longest wait or at the close.
    // Dropped before it ends, it gives the ticket up.
    pub async fn turn(&'static self, ticket: Ticket) -> Turn;
    // Gives a ticket up: its client left.
    pub fn give_up(&self, ticket: Ticket, reason: ReleaseReason);
    // Ends every ticket and holds no new one: the first step of a shutdown.
    // Behind it `place` sheds a request that would take a ticket, under `admission-closed`.
    pub fn close_admission(&self);
}

// One request's ticket in its host, between two asks.
impl RequestHold {
    // The ticket the next ask states, with the wait left to the first ticket.
    pub fn stated(&self) -> Option<Ticket>;
    // Keeps the ticket of an answer in the hold lent, or gives it up.
    pub fn keep(lent: Option<&Self>, engine: &'static InProcess, unplaced: &Unplaced);
    pub fn waits(&self) -> bool;
    // The wait: the hold of the next ask, or how the wait ended with no turn.
    pub fn turn(self) -> Option<impl Future<Output = Result<Self, Turn>> + Send>;
}
```

At its turn the request is placed again by the same call, with a new field `PlaceRequest::ticket` set.
A host states that ticket with the wait left to it, as `RequestHold` does: one handed back as it was issued would wait the whole wait again.
No public name goes: `Unplaced::Queued` stays the answer to a queue that reaches a host which holds no request.
Neither `Unplaced::Held` nor the new field stops a host's build: both types bear `#[non_exhaustive]` on main.

Three shed names become public constants among the names the engine keeps, as `binding` is: `admission`, `admission-closed`, and `admission-limit`, which a limit in `enforce` sheds under.
So a spec that names a host's own stage so is refused from then on.
That is this design's fourth break, beside the oldest protocol number, the frame's new case and `DecideRequest`'s new fields.
Main's doc of `refuses_under` already says that a later release may keep more names.
A shed reason of the hold's own would need no kept name, but `ShedReason` is closed, and every host that answers each reason would break.

## A scheduler by band

**An admission's `scheduler` keeps the words of the gateway's priority scheduler, by band.**
Built: the block `scheduler` and its list `queues`, a queue's `priority`, `size`, `timeout_ms`, `limit_percent` and `starvation_threshold_ms`, and the section `tenants`, as far as [Build order](#build-order) says.
Built too: preemption, a queue's `can_preempt`, in a host's own process, for a host that takes the wait.
Built too: an SMG gateway's own side: a handler's watch takes the wait, for a request that its own engine or its controller's answer places.
Built too: a controller's side: it names the request's lease to the gateway that holds it.

The priority scheduler has four classes, each with a reserve, a queue's size and timeout, a starvation threshold and a right to preempt, and a tenant has a highest class.
An admission states the same in the list `scheduler.queues`, of one to eight queues, but for the reserve: a queue states a ceiling of its own.
A scheduler is optional with load limits; when written, each non-`encode` role under `load_limits` needs a `sent.` metric, or `candidate.in_flight` on `single` or `prefill`.
A tenant is the caller that a request belongs to, under the gateway's own key for it: [the spec's page](policy-spec.md#the-tenant-and-the-priority-band) lists that key's four forms.
Decisions 29 to 34 are this section's.

An admission is three blocks beside each other: `rate_limits`, `load_limits` and `scheduler`.
The scheduler states `mode`, `retry_after_s`, the list `queues` and, where it wants one, `size`: the cap over all its queues.
Left out, the cap is the sum of the queues' sizes.
An admission is on where a binding names it: no word of the block switches it.
Decision 57 gave the block these three parts.

| In the gateway's priority scheduler | The word, in a queue of `scheduler.queues` | Bounds | Default |
|---|---|---|---|
| A class, by `X-SMG-Priority`. | `priority` is the highest band the queue holds after the tenant's cap. The spec's `view.priority` names the header. | A signed 32-bit integer that no other queue of the scheduler states. | Unset: the top queue, holding every priority above the others (one queue at most) |
| `queue_size` | `size`: the most tickets of the queue's bands in one host, but for a request that is put back. | 1 to 65535, and at most the scheduler's `size` where one is written. | Required |
| `queue_timeout_secs` | `timeout_ms`: the longest a ticket of those bands waits. | 1 to 3599999. | Required |
| `reserved_floor`, `reserved_per_slot` | `limit_percent`: the percent of each worker's ceiling under which a request of the queue's bands passes, but for a starved ticket. | A whole number from 1 to 100. At most the percent of the queue above it. | 100 |
| `starvation_threshold_secs` | `starvation_threshold_ms`: the age at which the queue's first ticket is tried first. | 1 to under the queue's `timeout_ms`. | Unset: no ageing |
| `can_preempt` | `can_preempt`: an arrival of the queue's bands that would wait may put one placed request of a lower band out. | Yes or no. Yes only where a queue under it writes `preemptible: before_first_byte` or `always`. | No |
| No counterpart. | `preemptible`: how far a put-out reaches into the queue's own placed requests. | `never`, `before_first_byte` or `always`. | `never` |
| `tenant_policies`, and the default class bound | `tenants.ID.max_priority` caps the request's band. | A signed band, with up to 65,536 named ids plus `"*"`. | The cap under `"*"`, else no cap |

| Word | What the engine keeps | What a request pays | What a controller does for a fleet |
|---|---|---|---|
| `priority` | A table from a band to its queue, built where the spec is applied. | One lookup of its queue. | It reads the band on each ask. |
| `size`, `timeout_ms` | A count of tickets by queue. A ticket states its wait already. | One compare where a ticket is issued. | It keeps one count for the fleet, and the wait runs on the gateway's clock. With no controller each gateway counts alone. |
| `limit_percent` | One percent for each level, nine at the most, fixed where the spec is applied: no entry of the hold. A worker's word keeps one bit for each level. | One read of its band's level, in the latch and in each pool's count. Without the word, a passing request is tested for nothing. | A band's mark on a worker is one number for the fleet. With no controller each gateway takes it inside its `share`. |
| `starvation_threshold_ms` | A ticket keeps its arrival, and each waiting order keeps the last aged bypass's time per ageing queue. | For each queue that ages: one cooldown check, one read of the order and a compare of its first ticket's age. | It ages a ticket by its own clock from the filing, and paces one aged bypass per queue per interval. With no controller each gateway paces alone. |
| `max_priority` | A cap by tenant. | One lookup to cut the requested band before matching. | It cuts the number its gateway sends. |
| `can_preempt` | A list, by band, of the placed requests that may be put out, for the bands under a queue with the right. | One listing and one un-listing for a request that may be put out. An arrival that would wait reads the counts, and looks at 32 requests at the most. | It chooses among its leases, and tells the gateway that holds the one it names. |
| `preemptible` | One word for each queue: how far a put-out reaches into its requests. | Nothing more. Under `before_first_byte` a request leaves the list at its first byte, and under `always` it stays listed. | It keeps `never`, and reads `always` as `before_first_byte`. |

- **A band with no queue** is never held: its request passes the step.
  A queue that states its `size` and `timeout_ms` alone reads each worker's ceiling whole and does not age.
  The scheduler's cap still bounds the tickets of all its queues together, but for the ticket of a request that is put back.

- **What the engine keeps of a queue.**
  One queue is the hold itself: the one that states no threshold, is `fifo` and has the cap as its `size`, with the longest wait among such queues.
  Such a queue states no `can_preempt`, and no put-out reaches its requests.
  Its `preemptible` is `never`, or no queue over it states `can_preempt`.
  Every other queue is an entry of the hold, with its own words.
  A queue's `limit_percent` asks no entry: it is a level of the queue's bands.

- **A scheduler of one queue** with its priority, its `size` and its `timeout_ms` alone, under no larger cap, keeps no entry.

- **A queue's own ceiling, with numbers.**
  A worker's ceiling is 10, and the lower queue writes `limit_percent: 80`.
  For that queue's bands the worker is overloaded from a load of 8 on, and the last 2 stay free for the bands above.

- **A band's mark** on a worker is its queue's `limit_percent` of the worker's ceiling.
  A worker is overloaded for a band at that mark, and has capacity again at `reopen_at_percent` percent of it.
  No queue states more than the queue above it, so what a queue leaves over its ceiling stays free for the bands above.
  `headroom_percent` sets the percent of the limit every held band leaves free.

- **A band's level** is the count of queues at or above it that state a lower percent than every queue above them.
  A queue that states the percent of the queue above it makes no level, and a band above every such queue reads the worker's own ceiling.

- **Overload is kept by level.**
  A worker that is overloaded for a band is overloaded for every band under it.

- **An idle worker has capacity for every band.**
  A request can pass on arrival even if it exceeds its band's mark.
  Under `first-fit` and `best-fit`, a ticket checks that mark on one worker until it starves ([the order inside a band](#the-order-inside-a-band)).

- **A queue's ceiling counts every band's use.**
  The priority scheduler holds back only a reserve's unused part: it counts each class's slots and can preempt.
  A pool's reports state no band, and only `can_preempt` puts a request out.
  So a queue's bands stop at their ceiling whoever fills the load limit, but for an eligible starved ticket.

- **Ageing.**
  A queue's first ticket in the order is starved once it has waited the queue's threshold.
  Each ageing queue gets at most one aged bypass per `starvation_threshold_ms`, lowest band first.
  Without higher-band competition, a starved ticket tries its band's mark and size test first; an aged bypass uses each worker's whole ceiling and skips the size test.

- **Once per queue per `starvation_threshold_ms`, a starved ticket** that finds capacity goes ahead of higher bands and arrivals.
  Where none does, or during cooldown, the order goes on without bypassing.
  Where a starved turn at an arrival leaves waiters in the order, `InProcess::run` or `Gateways::run` wakes that order off the request path.
  Under `first-fit` and `best-fit` without a clean fit summary, an arrival leaves the starved ticket to that wake unless a full queue can hold it.
  A full queue refreshes a dirty exact summary off the file lock to try normal fit first, and bypasses only when needed and allowed.
  Its turn counts as `aged` where an ask takes it up, in the place of `turn`.

- **No timer ages a ticket.**
  One that turns starved between two events is tried at the next periodic check, at most about 100 ms later.
  Only a queue's first ticket is asked its age.

- **A tenant's priority and cap.**
  A named entry can state either field and inherit the other from `"*"`.

- **An id is found as `match.tenant` finds one**: by its fingerprint, and byte for byte where the request states its text.
  An empty id is refused.
  An SMG gateway holds each to its two rules for an id, as a canary's `tenants`.

- **Who is bound.**
  The [tenant's cap](policy-spec.md#tenants) applies to every request, including one of no tenant.
  A priority or a cap under a named id needs a host that states tenants, while `"*"` alone needs no word from the host.

- **Who reads the cut band.**
  A binding's match, the admission's queues, its counts, a plugin and a gateway's own ticket under a controller all read it.
  An ask states the asked band uncut, and the controller cuts it by its own spec and counts the cut.

- **Preemption** is a queue's `can_preempt`.
  An arrival of the queue's bands that would take a ticket may put one placed request of a lower band out.
  The lower queue says how far that reaches, by its `preemptible`.
  The priority scheduler cancels a lower class's request that has sent no byte.

- **A victim** is a placed request of the same admission and model in a lower queue whose `preemptible` permits eviction.
  A request with no queue or with `preemptible: never` stays.

- In each pool where no worker has capacity for the arrival's band, ending the victim must reopen its own worker for that band.

- **With `share` under 1** the test is the same, on the worker's load as that gateway reads it.
  That load counts the gateway's own sends and picks divided by the share, and the victim is one of them.

- A request whose ticket took its turn starved is never put out.
  It has waited its queue's threshold, and ageing gave it that turn.

- **A starved ticket** that stands first in its order may put a request out too.
  When its queue's aged interval is open, it reads each worker's whole ceiling and skips the size test.
  So where a worker has capacity under its whole ceiling, it puts nobody out.
  Where a load limit reads `request.` metrics, `first-fit` and `best-fit` keep the size test for that look.
  While another eligible starved ticket waits behind it, the first ticket puts nobody out: that one would take the room.

- **The choice** is a request that has sent nothing, then the lowest queue's, then the one placed last, among 32 looked at.
  Inside a queue the number of a request's band plays no part.

- An arrival looks once: right behind its ticket's filing when it stands first in its order, or when a victim's handed room takes the ticket ahead of it and puts it first.

- The 32 are read from the lowest queue up and from the newest, and a request that left meanwhile counts among them.
  An arrival tries one request: where its first byte or its end comes first, nobody is put out.

- **The room is not kept for the arrival.**
  It files its ticket as any held request does, and the victim's worker has capacity again without it.
  The order's first ticket then takes its turn, by [the rule of a turn](#a-requests-part-a-turn-and-a-pick).

- The room goes on once, whatever the victim's host does with the wait.
  One ticket takes a turn by it.

- **Under load limits of `sent.` metrics or `candidate.in_flight` alone** the room waits for no report.
  It goes on in the call that ends the victim's placement, or sooner where a report let the victim's send go.
  That end restates the victim's own workers first, so their loads read the victim no more.

- **A limit that reads only reports never causes preemption.**
  A limit that sums `load.` and `sent.` metrics can count the victim in the last report until the next one arrives.
  Ending a request sent after the last report can free room immediately.

- **So that room can come late**: one report interval and a second at the most.
  A ticket of a shorter `timeout_ms` gives up first, though it put a request out.

- **What a spec can do**: its queue states a `timeout_ms` over the report interval and a second.
  Its ticket then still waits when the room comes.
  A host that reports more often shortens the wait.

- **A report that crosses the victim holds the room too**, under any load limit.
  It is sampled ahead of the victim's send and told behind its end: the send counts on until the worker's next report.
  A worker that reports no more holds it for as long as the load limit counts it.

- **Where a load limit counts sends under a profile's `sent_ttl_ms`**, an arrival that lacks room on it puts nobody out.
  No send's end frees room there.
  A listed request not yet sent is passed over too, though its booking would end.

- A pair that was put out has both its workers restated at each end of a side.
  A room that the other side still holds is offered again at the pair's next word, and is owed to the next periodic check behind that.

- A room that no ticket takes in that call is owed to the order: its first ticket's part did not fit.
  Each periodic check offers it again, every 100 ms while a ticket waits, and a room that no ticket waits for is forgiven.

- **One ticket puts out one request, and one wait can put out more.**
  A ticket looks once, at its filing or when a handed room puts it first.
  Where it gives up before the room went on, the next arrival that stands first looks too, and can put a second request out.

- **A request can be put out for nothing.**
  Under load limits of `sent.` metrics alone, a request whose send a report already let go frees no room at its end.
  The arrival that put it out waits on.
  A waiter left first by a head that gave up while its victim was still ending can also put out a further request when a higher-band arrival ahead of it takes a handed room, whether the earlier head's victim's or its own.

- A request put out whose worker the load limit counts no more frees no room.
  Such a worker is not ready, or it holds no report, or it left the list.

- **Under `sent.uncached_tokens` the look reads what the victim holds of the sum.**
  That is its booked estimate before its send, and what its send counts after it.

- **A send can count more or less than its estimate.**
  The estimate reads the deepest holder at booking, or no holder on some roads; the send reads its own worker at the pick.
  It counts more where that worker holds less, and less where the estimate read no holder or the worker cached more.

- **A dispatch that names no target of its pick** is counted nowhere, and its booking ends.
  Its request then holds nothing of that side's sums, and the look credits it nothing there.
  A later dispatch that names a target is counted, and the look credits it again.

- **What a send holds is read off the lease, never the frame's side.**
  A single's send stands on its one pool whatever side its word names.
  A pair's decode issued with its prefill was counted at the issue, and keeps that count.

- **The listing moves just behind the counts.**
  A look between a send's count and its listing's move reads the estimate beside the send.
  Each move sets the listing anew, so no error outlives it.

- **A host consents.**
  Only a request whose host waits for the word can be put out, and that host says the first byte of the answer.
  One mark settles the two: under `before_first_byte` a request that sent a byte first is never put out.
  Under `always` it stays listed behind that byte, for as long as its host keeps the wait.

- A host that waits and never says the first byte can have an answer cut.

- **The victim's host** ends its call to the worker and ends the placement, as it ends any request that it gives up.
  What its wait ended with says how it goes on.

- **A request put out ahead of its first byte is put back.**
  Its host's wait ends with a ticket, which stands first among the waiting requests of its queue.
  No ticket of its queue passes it.
  The host takes the ticket's turn and places the request again, and the client hears nothing of it.

- The ticket of a put-back is filed over the queue's `size` and the scheduler's cap.
  Its longest wait is the queue's `timeout_ms` under the spec in force, less what the request waited on a ticket before.

- Where that wait runs out the request gets its queue's refusal, answered by the scheduler's own status.
  A put-back reads no `refusal` block yet, so a block that the scheduler writes does not answer it.

- A request that was put back is not put out again.
  Its host takes the turn while it still keeps the wait: a wait let go ahead of that gives the ticket up.

- A request that is put back is trued up once by its rate limits.
  Where the ticket was filed first, the second run's end trues the charge up.

- Where the ticket was filed first, the first run's end moves an estimate's cached part to the uncached budget.
  So does a release or a failed end told ahead of the filing.

- The second run is trued up as any ticket's turn is.
  Its word names every limit of tokens of the admission, also one in `count-only` that had no room and took nothing.
  A second run that used less than its size gives such a limit the difference back.

- A request that states no size is charged the answer of one run alone.
  That is its second run's, or its first run's where that run's good end stated a count ahead of the filing.

- A single request's good end told ahead of that filing trues the charge up where it states a count.
  The second run then charges nothing more.
  A good end that states no count moves nothing, as under any request, and leaves the charge to the second run.

- One second run is the exception: a call that decides again behind a pick it gave up.
  Its end takes what the run used beyond the request's size, also where the first run's end trued the charge up.

- A put-back that files no ticket leaves the charge to the end of the run that was put out.

- A pair's charge ends untrued at the first end of a side.
  A second run trues it up, and a kept answer stays charged the size it stated.

- **A request put out behind its first byte ends**, which a queue's `always` alone allows.
  Its host's wait ends with the refusal `preempted`, with a hint of one second, and the host ends the stream with an error.
  The wait ends so too where the engine can file no ticket for a put-back.

- **An SMG gateway** re-queues a victim evicted before its first byte on a `single` binding, over gRPC, unless it names its own `rid` (for remaining `timeout_ms`).
  HTTP, `pd-pair`, `epd`, client-`rid`, refused put-back, and controller paths answer 503, `Retry-After: 1` and `X-SMG-Preempted: true`, under `policy_preempted`.
  It consents for a request's first placing call that places, under its handler's watch.
  A tool loop behind its first model call, and a request that it places again, are never put out.

- The refusal is shed under a name of its own, `admission-preempted`, which joins the engine's kept names.
  A spec that names a host's own stage so is refused from then on.

- **A pair is put out whole**: the word is of the request, and each side's send leaves at its end.
  A pair stands listed until the first end of either side: from there it runs on, and nobody puts it out.

- **Under a controller** the controller names one of its leases to the gateway that holds it, by the wire's `Preempt`.
  It knows no lease's first byte, so it names the lowest queue's request that was sent last.
  Where that one has sent a byte, nobody is put out.
  A queue's `never` holds there, and its `always` reads as `before_first_byte`.
  A request that a controller's answer placed is not put back: its wait ends with `preempted`.

- **Without a scheduler** nobody is put out, and nothing counts for the word.

- **What preemption keeps and costs.**
  The engine lists the placed requests that may be put out, by band, apart from the queue's lock.
  Under a spec without the word a request that is not held pays nothing.

- Under a spec without the word, a host's call through the entry is the plain call behind one load, and pays 54.0 instructions more than it.
  A request that finds no capacity under a queue's own ceiling pays one test more on its way to a ticket.

- Under the word a request is judged by its band's mark, as under a queue's own ceiling.
  One that fits is offered to the list: one read where its host takes no wait, two where nobody may put it out, and one listing for any other.

- One counter, by the request's own band and by the arrival's, counts the requests put out.

The queues below give three bands numbers of the priority scheduler's defaults, in a scheduler that holds every band up to 100.
The queue at 99 holds priorities 1 through 99, since the next queue states 0.
The priority scheduler's reserves, a quarter for the class at 100 and a tenth for the class at 0, stand as the percent of the queues under each: 75, 75 and 65.
The fragment leaves out the scheduler's `mode`, `retry_after_s` and `size`, and each queue the words whose default it takes.
A request reaches the first queue when its tenant has no cap below 100, or under a cap such as `tenants: { "*": { max_priority: 100 } }`.

```yaml
    scheduler:
      queues:
      - { priority: 100, size: 256, timeout_ms: 30000 }
      - { priority: 99, size: 512, timeout_ms: 60000, limit_percent: 75 }
      - { priority: 0, size: 512, timeout_ms: 60000, limit_percent: 75, starvation_threshold_ms: 30000 }
      - { priority: -1, size: 1024, timeout_ms: 300000, limit_percent: 65, starvation_threshold_ms: 120000 }
```

## The order inside a band

**A queue's `order` says which of its tickets goes next, whatever priorities their requests state.**
Built: the word in a queue of `scheduler.queues`, with `fifo`, `first-fit`, `best-fit`, `smallest-first` and `tenant-fair`, as far as [Build order](#build-order) says.

The queue with the higher priority goes first, but for a starved ticket.
The word stands in a queue of `scheduler.queues`, optional under any threshold or none, and its default is `fifo`.
Decisions 35, 36, 52, 53, 58 and 59 are this section's.

| `order` | The ticket that goes next | What it reads | Its bound and its cost | Its risk | Recommended |
|---|---|---|---|---|---|
| `fifo` | The earliest. No ticket passes it. | The order of arrival. | One look a turn. | None by size: a turn tests no size, so a large first ticket holds nobody back. | Built: it is the hold's order, and the default. |
| `first-fit` | The earliest candidate: the earliest ticket whose part fits one worker's remaining capacity. | Each ticket's part, which a ticket keeps, and one worker's remaining capacity in each pool. | The queue's first 32 tickets. It looks at the first, then at each part that can fit on the measure. It reads the measure again behind each turn. | Small tickets pass a large one until it has waited half of `timeout_ms`. | Built. |
| `best-fit` | The candidate that leaves the least remaining capacity on the measure. Behind its pass, the queue's earliest ticket where it fits. | The same parts, and the same worker's remaining capacity. | The same 32 tickets: one read of the measure a turn, then 32 looks at the most. | Large tickets go first: the wait at the head that `first-fit` ends. | Built. |
| `smallest-first` | The smallest candidate. Behind its pass, the queue's earliest ticket where it fits. | Each ticket's part: its tokens left to prefill where a load limit reads them, and else its prompt's tokens. | The queue's 32 smallest tickets, one look each, from a second order by size. A filing adds two searches, one insert and one lookup. | Large prompts wait until `starvation_threshold_ms` or half of `timeout_ms`, and then advance at least one turn in four. A prompt's size is not its work: nobody knows the output's. | Built. |
| `tenant-fair` | Tenants by turns: the next tenant whose earliest ticket is a candidate. Behind the pass, the queue's earliest ticket where it fits. | Each ticket's tenant, which its host must state, and that ticket's part. | A ring of the tenants that wait: one look at a tenant's earliest ticket, a pass's turns and 32 more at the most. | One tenant can still fill the queue, so it needs a size by tenant too. | Built. |

**One criterion of fit serves every order.**
A ticket *fits* when each pool with a limit on sends has a worker free for its band beyond the turns already out.
`fifo`, `smallest-first` and `tenant-fair` ask no more: under them a ticket that fits is a *candidate*.
`first-fit` and `best-fit` add the request's size: a candidate's part must also fit one worker's remaining capacity, in each pool of its road.
The same worker must have room under all limits that count sends.
A look checks current worker loads, including the parts booked by picks awaiting dispatch.
A part over a worker's whole ceiling fits where that worker stands at or under its `reopen_at_percent` mark.

An order's reach is 32 tickets of one queue; past half of `timeout_ms`, no ticket passes under `first-fit`, `best-fit` or `tenant-fair`, while `smallest-first` interleaves up to 3 smaller turns after each aged or half-timeout head turn.
`fifo` asks the criterion of the first ticket alone, and `first-fit` takes the earliest candidate.
`first-fit` and `best-fit` reach the queue's first 32 tickets, `smallest-first` its 32 smallest, and `tenant-fair` the earliest ticket of each of 32 tenants.

Under `best-fit`, `smallest-first` and `tenant-fair` the order's pass goes first at every turn.
Behind the pass, the queue's earliest tickets take their turns by arrival, each while it fits.
The first one that does not fit ends the turn.
The lower queues wait, and the ticket is tried again at the next turn.

An order of one ticket has nothing to choose among: where it is woken, `first-fit`, `best-fit`, `smallest-first` and `tenant-fair` run no pass over it.
Its ticket is tried by arrival, and takes the turn that a pass would give it.

**`first-fit`, as built.**

- **A look** asks whether a turn would stand for a ticket now, by the turn's own rule, and whether its part fits one worker's remaining capacity.
  It writes no count.
  The turn judges again: where another request took the worker meanwhile, it does not stand, and the pass goes on.

- **A pass** reads the first 32 tickets of one queue, in their order, and gives each one that fits its turn.
  It ends at the first ticket that waited half of `timeout_ms`, rounded up to a whole millisecond, and where the measure has no capacity left.

- **Behind its first look a pass reads the measure**, as `best-fit` does.
  The measure is the remaining room on the tightest load limit for the band.
  A part that asks more than the measure holds gets no look, and a measure with nothing left ends the pass.
  The look stays the judge of every ticket that goes, and the measure is read again behind each one.

- Where a turn of the pass took the last worker with capacity, the next ticket still takes one look.
  Where that look refuses, the pass ends.

- **Queues stay strict.**
  The order's first tickets take their turns first, each while it fits.
  The pass then reads only the queue of the first ticket that does not fit.

- **Where a pass runs**: where an order of two tickets or more is woken and its first ticket does not fit, and behind a filing whose part would fit and whose queue holds the order's first ticket.
  The filing takes one look at its own part first and stays inside its own queue.
  Where that pass empties its queue while a lower queue waits, or where a starved promotion at an arrival leaves waiters, `InProcess::run` or `Gateways::run` wakes that order off the request path.

- **A ticket that passes ends as `turn`.**
  No series and no field of the wire tells a pass.

**`best-fit`, as built.**

- It takes the candidate whose part leaves the least remaining capacity on the *measure*, at every turn of its queue.
  A tie goes to the earliest.

- Behind a pass the queue's earliest ticket takes its turn if it fits, as under every order.

- For each load limit that sizes a request, find the worker with the most room for the band.
  The measure is the remaining room on the tightest limit, the one leaving the smallest fraction of that worker's mark.

- A tie goes to the first limit by role (`single`, `prefill`, `decode`, `encode`), then by place in that role's list.
  With no such limit, the earliest ticket that fits goes.

- On the measure it computes the remaining capacity less the ticket's part.
  The smallest result wins, and the fit test keeps it at zero or more.
  A part larger than the smallest whole ceiling gets a full look and scores zero room left.

- A pass chooses again at each turn, among the queue's first 32 tickets as they then stand.
  A ticket whose turn did not stand is passed for the rest of the pass.
  The pass ends at the first choice with no candidate, or once 32 turns did not stand.

- The reach ends at the first ticket that waited half of `timeout_ms`, rounded up, as the walk of `first-fit` does.
  So no ticket passes one that waited half its wait, behind a leader change too.

- Its cost, where room opens: one read of the measure, then each of the 32 tickets' parts set against it.
  Only a ticket that can fit on the measure and would leave less than the choice so far gets a look: 32 looks a turn at the most.

- Two other measures were weighed.
  The first load limit listed packs by a load limit that may not be the tight one.
  A word on the entry that names the load limit is a new word for a rare need.

- On a prefill pool it sends the largest work first, which is the wait at the head that `first-fit` ends.
  It follows `first-fit`'s walk with another choice at every turn of its queue, counting the first ticket among the candidates.

**`smallest-first`, as built.**

- It takes the smallest candidate in its queue, at every turn.
  A tie goes to the earliest.
  Behind a pass the queue's earliest ticket takes its turn if it fits, as under every order.

- A ticket's size is its part on the admission's load limits: the tokens left to prefill where a load limit reads them, and else the prompt's tokens.
  The ticket keeps that part from its filing, so the order reads no new fact of a request.

- The queue keeps a second order, by size and then by arrival, beside its order of arrival.
  A ticket that leaves is taken out of both.

- A ticket is filed by size where no ticket behind it in its queue has waited longer.
  An arrival is filed by size where no ticket in its queue stands behind it.
  A later spec that turns the word on files the queue's waiting tickets by that rule.

- For the pass's half-`timeout_ms` bound, a new arrival's ordering instant is no earlier than the ordering instant of the ticket just ahead of it in its queue.
  So at its filing no arrival looks older to the pass than the ticket ahead of it.
  Starvation, a ticket's longest wait and the wait a ticket's end reports all still count from the ticket's own filing.

- An older leader's ticket or one whose number wrapped can join ahead of a waiting ticket in its queue.
  Neither is then filed by size.
  Each takes its turn by arrival, as under `fifo`.

- A number wraps only under a controller, behind a file's first 2^31 tickets at the soonest.

- A pass reads the queue's tickets from the smallest up, 32 at the most, and gives each one that fits its turn.
  Where a ticket took its turn the pass runs again, over the 32 smallest that then wait.

- A starved ticket is found in the order of arrival, as under every order.
  While the queue's earliest ticket is not filed by size, no pass by size runs, and it goes by arrival.
  Behind a first ticket filed by size, no ticket has waited longer.

- After each starved or half-timeout turn at a `smallest-first` queue's head, up to 3 strictly smaller tickets may go before the next arrival-order turn.
  Where no smaller ticket fits or the budget hits zero, the head goes next.
  Where a higher band waits or arrives, only smaller tickets that are also starved may interleave ahead of it.
  When the queue's earliest ticket is below both bounds, the interleave budget resets to zero.

- Behind the turn by arrival of a ticket that held the pass back, the pass by size runs again in the same turn.

- At a filing the order of arrival is searched twice: for a ticket behind the new one, and for the one just ahead, whose record is looked up.
  One insert into the second order follows where none stands behind.
  A raised ordering instant costs one lookup and one write more.

- A leave is one removal from the second order, and a pass takes 32 looks at the most.

- A pass takes no look at a ticket that states the part of the one it last found too large, on the same pools.
  The same part gets the same answer, since a pass's turns only take room.

- Large prompts wait: one goes once it reaches `starvation_threshold_ms` or half of `timeout_ms` (and subsequent aged ones advance at least one turn in four), or once nothing smaller waits.
  A prompt's size is not its work: nobody knows the output's.

**`tenant-fair`, as built.**

- It gives turns to tenants in a ring, at every turn of its queue.
  The next tenant whose earliest ticket is a candidate takes one turn and goes to the ring's back.

- Behind a pass the queue's earliest ticket takes its turn if it fits, as under every order.

- A ticket's tenant is its request's, as `match.tenant` reads one, kept by its fingerprint.
  Requests of no tenant stand in one line, which takes turns as one tenant: a caller gains no turn by leaving the fact out.

- Inside one tenant's line the order is arrival, and only its earliest ticket is looked at.
  A tenant whose earliest ticket does not fit keeps its place in the ring.

- Only a turn by the ring sends its tenant to the ring's back.
  A tenant whose line emptied leaves the ring, and joins its back with its next ticket.

- A turn by arrival removes its ticket from its tenant's line right away, like any other leave.
  A tenant holds a place in a ring only while it has a waiting ticket in that band.

- A pass goes down the ring once, and gives each tenant whose earliest ticket fits its turn.
  A tenant that took its turn stands at the ring's back, and the pass comes to it again.
  It ends at the ring's end, or once 32 tenants gave no turn.

- A starved ticket is found in the queue's order of arrival, as under every order.
  While the queue's earliest ticket waited half of `timeout_ms` or stands in no line, the ring gives no turn and that ticket goes by arrival.

- The queue keeps the ring, each waiting tenant's line and an index of lined ticket ids by band, beside its order of arrival.
  A ticket's record keeps no tenant, though every ticket keeps an `ordered` instant alongside its issue instant for the pass's half-`timeout_ms` bound.

- A filing looks up the tenant's line, searches the lined-id index for the nearest lined ticket ahead and inserts its id there.
  It also reads its queue's arrivals once to see whether a ticket stands behind the new one, and a raised ordering instant costs one lookup and one write more.
  Every leave (by key or by arrival) in an order that keeps rings looks up the tenant's line and removes the ticket's id from the lined-id index.

- A pass first looks up whether the queue's earliest ticket stands in a line.
  A pass's looks are its turns and 32 more at the most: a ticket that does not fit is looked at once.

- Under a controller the ring is the fleet's: an ask states its tenant already.
  With no controller each gateway keeps a ring of its own.
  A host that states no tenant refuses the order in an admission that is on, as it refuses a limit by tenant.

- A ticket filed while its entry said another order stands in no line.
  Nor does an older leader's ticket filed ahead of a ticket in its queue.
  Such a ticket goes by its arrival, as under `fifo`.
  Behind a first ticket in a line, no ticket has waited longer.

- For the pass's half-`timeout_ms` bound, a newly lined ticket's ordering instant is raised to at least that of the nearest lined ticket ahead of it in its queue.
  Starvation, a ticket's longest wait and the wait a ticket's end reports all still count from the ticket's own filing.

- Behind the turn by arrival of a ticket that held the ring back, the ring chooses again in the same turn.

- **No order needs `starvation_threshold_ms`.**
  The threshold promotes the queue's first ticket ahead of higher bands, and under `smallest-first` also starts the 1:3 interleaving inside the queue.
  Inside a queue, half of `timeout_ms`, rounded up to a whole millisecond, ends passing under `first-fit`, `best-fit` and `tenant-fair` and starts the 1:3 interleaving under `smallest-first`.

- **An order changes who goes, and never how much room is handed out.**
  A ticket that passes takes its turn as any ticket does.
  A request that arrives takes a ticket behind the waiting tickets in its queue, and the order may then choose it.

- **Listed alone** means that the word refuses the name until a build has it.
  The counts by band and the wait's series say which order a queue needs.
  The gateway's scheduler builds first come, first served alone, in a form that a fair order by tenant can later replace.

## One fact, three readers

**The estimate is one fact of the request, and a load limit, a match and a rate limit read it by one rule.**
Built: the fact, the match that reads it and a `single`, `prefill` or `decode` load limit's reading, in a host's own process and at a controller, as far as [Build order](#build-order) says.

A rate limit's reading is built for a single request in a host's own process: [the rate limit](rate-limit.md#build-order) says how far.
Proposed and not built: a rate limit's reading for a pair, an encode request and a controller's ask.

The fact is the request's estimated uncached tokens: its prompt's tokens, less the deepest prefix that the host's record says a worker holds.
Each reader takes it over the workers that it can send to.
No rule of a profile reads it, so the fact takes no name of its own in a spec.

| Reader | The workers it reads over | What it does with the fact |
|---|---|---|
| A load limit | Its binding's: the naming that the binding's profile makes. | It sizes a held request's part, on the metric `sent.uncached_tokens`. |
| A match, by `match.uncached_tokens` | The model's, and for a pair or an encode request its prefills alone: a match stands ahead of its binding. | It chooses the binding: a range from `min` to `max`, as `match.prompt_tokens` is. |
| A limit | Its binding's, as a load limit's. | Where a limit counts tokens by kind, it charges its cached and its uncached budget by the fact, at the first decision. |

- The fact is an estimate wherever it is read.
  A count comes at the request's end alone.

- A match cannot borrow a binding's naming: that is made for one list, by one profile's words.
  So a match takes a lookup of its own over the model's workers, of the depth alone.

- That depth is the model's best holder: an upper bound of what a labelled pool holds.
  It presumes pools that share a cache.
  Where they share none, a turn that changes its pool is computed once more.

- A spec that matches by the estimate reads as deep as its longest warm prompt.
  Past the read depth a warm turn reads as nearly whole, and the match sends it to the pool for cold work.

**What a request pays**, by what its spec writes:

| The spec writes | A request pays |
|---|---|
| Neither the match nor a load limit that reads the new metric | In the crate's bench a single request 4 instructions at the most, a pair 10, an encode request 15, or 23 under a lent ring. [Cost](#cost) names the causes. |
| Neither, under a profile that credits | 10.0 instructions more a decision, at 8 workers and at 64, on top of the row above: each send tests for a request of text. |
| Neither, for a pair under an admission beside a limit that states tokens | 16 instructions more a decision at 8 workers and 17 at 64. Every other pair under an admission reads 16 to 54 fewer. |
| Neither, for an encode request under no admission | 2 instructions more a decision, on top of the first row, by the placing call and by the engine's own entry. |
| Neither, for an encode request that no admission holds, beside a binding that names one | 12 instructions more a decision by the placing call, and 7 by the engine's own entry. [Cost](#cost) has the classes. |
| The match, on the index's road, under a profile that reads holders | One lookup more: about 3,180 instructions at 8 workers and about 5,420 at 64, for prompts of 1,024 to 2,048 tokens. |
| The match, under a profile that reads no holders | The hashes too: about 12,430 instructions at 8 workers and about 14,680 at 64. |
| The match on a pair, under profiles that read no holders | The hashes and a lookup where no index names a holder: 5,482 instructions for a prompt of 1,024 tokens, at 8 workers and at 64. |
| The match, under the record of sent prefixes or a tree that the host lends | Proposed. One probe or one read-only descent more. A tree's walk is not counted yet: between 4,000 and 10,000. |
| The load limit's new metric alone | A held band's request: its binding's naming, earlier, and 365 to 1,111 instructions more than on a load limit of `sent.tokens`. A request that is not held takes no estimate. |
| The load limit's new metric, at each send | On top of the row above: 18.0 instructions a decision, and 372.9 to 389.5 under a profile that credits, where a send is written to two counts. |
| The load limit's new metric, since a limit reads the same naming | 8.9 to 63.1 instructions more a held band's request, on top of the metric's rows above, with no rate limit written too. |
| The load limit's new metric, for a pinned key's request of a held band | Its pin by its one worker's record, behind its naming and its step: 1,091 instructions more at 8 workers and 1,093 at 64. |
| The load limit's new metric on a pair's two load limits | A held pair: 927 to 1,913 instructions more than on load limits of `sent.tokens`. [Cost](#cost) has the cells. |
| The load limit's new metric on an encode request's two load limits | A held encode request: 875 to 2,352 instructions more than on load limits of `sent.tokens`. [Cost](#cost) has the cells. |

The two rows of a match on the index's road are counted: cells of the crate's bench, by the placing call with one caller.
By function, the lookup reads 2,757 instructions at 8 workers and 5,026 at 64, and the prompt's hashes 7,349.
The load limit's rows are counted too, on that bench, under `enforce`: a held request at 8 and at 64 workers.
The crediting profile's row is counted with no admission; the rest are parts of one run on main.
A prompt's block hashes cost about five instructions a token, so a naming grows with the read depth.

**Two orders of building were weighed.**

| Order | What comes first | Its price |
|---|---|---|
| The load limit first | A load limit's part and its send read one number, and only a held request pays. | The match between two labelled pools waits for a second piece. |
| The match first | The fact, the match and its lookup of the depth as one piece, in a host's own process. It touches no admission. | Every request of a spec that writes the match pays that lookup. |

Recommended: the match first.
It needs the labelled pools that main has, and nothing of an admission.
The load limit's metric follows with its part by the same estimate, and `first-fit` where the build order has it.
Both then come under a controller, whose frame already carries the prompt's tokens and its block hashes.

## Two labelled pools

Moved to [`admission-spec.md`](admission-spec.md#two-labelled-pools).

## A word for lines

Moved to [`admission-spec.md`](admission-spec.md#a-word-for-lines).

## Under a controller

**The controller keeps one order for every gateway, and one count of each worker's load.**
Its load limits read its own load monitor and its own tally, which holds the sends it decided.
A request that a gateway places by itself tells the controller no send.
It reaches a load limit at the workers' next report.
`share` is not read there.

A send leaves the controller's load limits where its lease ends, as at its gateway's `Completed` frame or at a release that finds the lease dispatched.

| Word | On the wire today | For this step |
|---|---|---|
| `Decision.queue`, with `ticket` and `max_wait_micros` | Carried. A controller issues one. It gives up a ticket whose answer does not leave. | Used as it is. |
| `Released.ticket`, with a reason | A gateway can send it. The controller gives that ticket up in its engine's file. | Used as it is: the client left, the gateway gave up, or an answer that is no queue ended the ticket. A wait that ran out is said as expired, and the controller counts that ticket as `waited`. |
| `RequestFacts.priority` | The number the request asks for, before the gateway's cap. | The controller applies its tenant's cap to that number. |
| A turn | A `Session` frame from a controller lists the tickets whose turn has come. A session that starts is told each turn that stands. The library's link reads it. | Used as it is. |
| The ticket on an ask | `DecideRequest.ticket` carries it. The library's call under a controller states it, and a controller reads it. | Used as it is. The ask is that ticket's request, decided again. |
| A host's word that it holds requests | `DecideRequest.holds_requests` carries it. A host that holds requests says so at each ask. | Used as it is. A controller issues a ticket to an ask that says so, and to no other. |
| A protocol number | 3 and 4. A controller speaks its own and the one before it. | Used as it is. Over both versions each ask says whether its host holds. |

- The cap's shed crosses the wire by its name.
  The client's door keeps `admission` among the names it reads, as it keeps `binding`.

- A controller issues a ticket to an ask that says its host holds requests, and to no other.
  It sheds any other request where it would hold it, as at the cap, and files nothing.

- An older controller does not read that word, and may answer a host that holds none a ticket.
  That host gives the ticket up with `Released` and reads `Unplaced::Queued`.

- A controller issues no ticket over an older session.
  It sheds the request where it would hold it, as at the cap.
  An older gateway's door reads that shed under `controller`, and the gateway answers by the pool's state, as today: 503 `no_available_workers`, or the overload shed's 503.

- The controller drops a gateway's tickets when it lets the gateway go, one grace period after its session ends.
  It drops them sooner at a `Hello` that sends no page and says it states all its gateway holds.
  A gateway says so only where it holds no ticket.

- The controller releases a gateway's leases there too, and a dispatched lease that the pages of the gateway's `Hello` do not list.
  No `Completed` frame follows such a release, so a lease that it finds dispatched ends its send there.
  The load limit reads that end as any other.

- The release at a `Hello` that sends no page and says it states all its gateway holds ends a send in the same way.
  The gateway's tickets go ahead of that release, so the capacity that a send's end frees goes to a request that waits.

- A gateway behind its own close gives up a ticket that its controller still answers, and refuses that request as it refuses the held ones.

- A gateway holds fewer requests than its own bound on requests in flight.
  At that count it gives up the next ticket its controller answers, and refuses that request as at a full hold.

- That ticket counts at the controller as held and given up, not as `full`.
  The refusal hints one second, not the scheduler's `retry_after_s`.

- `admission-closed` crosses no wire: a controller closes no step.
  At its shutdown it stops leading first, as on main, and answers each ask `Busy`.

- Tickets are not replicated.
  A ticket's number holds the term that minted it, as a lease's id does.

- A turn that no ask follows within a lease's dispatch deadline ends as abandoned.
  The controller frees its booking, and a later ask with that ticket is a new arrival.

- A gateway gives up at once a ticket that an answer brings and none of its requests waits on.
  Such an answer bears no lease, so the ticket would else keep its place, and its turn would stand until it ends as abandoned.

- Each new word adds to a generated public type.
  A host that matches the controller's frame whole, or writes a `DecideRequest` as a literal, no longer builds as it is.

**Late, gone, or a new leader.**
Only the controller places a request of a held band, but where the list below says that a gateway's own engine decides.
For those bands that changes the design's decision 6, which lets a gateway decide by itself.

- With no answer in time, a gateway places no request of a band that its own spec holds.
  It reads no load limit there: under a controller it gets no load report, and its counts are one gateway's.
  So such a request gets its own ticket, and never a turn.

- The gateway holds that request, and its own ticket keeps the first ask where that ask is out still.
  That frame states its band's longest wait, so its answer is taken for as long as the ticket waits.

- The request's next ask then comes at once and sends no frame: it waits for the first frame's answer.
  A second frame would be charged again by the controller's limits.

- A pick is placed.
  A ticket takes the place of the gateway's own, and waits no longer than that one had left.

- Where the first ask ended with nothing decided, the ticket keeps none, and the gateway asks its controller again.
  So it is where the controller said it was busy, or where the link had no credit or no session.

- A gateway knows a held band by its own spec: the scheduled admission that every binding of the request's model names.
  Where only some of them name it, the gateway's own engine decides the request, as it decides an ask that cannot leave.

- The gateway's own ticket waits its band's longest wait at most.
  The scheduler's cap bounds such tickets by a count of their own, beside the tickets that the gateway's engine issues.
  A request over it is shed under `admission`, and one behind the gateway's close reads the close's shed.

- A queue's `size` bounds the gateway's own tickets of its bands as well, by a count of their own.
  A request over it is shed under `admission` too.

- A request that waits on the gateway's own ticket is one of the requests the gateway holds, under its bound on requests in flight.
  The one too many is refused as at a full hold, with the hint of one second, and its own ticket ends there.

- Where no answer comes, a request that has a ticket keeps it, and the gateway asks again.
  It asks when its next session stands, and behind a `Busy` answer's retry time.

- Where a session stands and no time is named, it asks once a second, or sooner by the rule below.
  That is the pace under the library's controller, whose `Busy` names no time yet.

- A request that waits on the gateway's own ticket asks sooner where its ask could not be sent: the link had no credit.
  It asks again as soon as the link has room, and a second on at the latest.

- At each grant of credit the link tells one such request for each credit it then holds, the lowest ticket number first.
  A request past that room waits for the next grant.
  A ticket that a controller issued keeps the second: its controller tells its turn.

- An ask that cannot leave, now or later, ends its ticket: the gateway gives it up, and its own engine decides.
  A first ask that cannot leave takes no ticket, and that engine decides it too.

- **A gateway under a controller receives no load reports.**
  When deciding alone it can still hold a request on an independent limit of sends.
  It skips limits that require a local report.
  The same rule applies when the gateway makes no ask, as for a token count.

- The ask names the ticket it has, and waits as long as that ticket has left.
  An answer behind its ask's wait is not taken, so a shorter wait would lose a turn's pick.
  A pick more than a lease's dispatch deadline behind its ask is not placed.

- A pick that the gateway gives up, as late or with no target to send to, is asked no second time, and its own engine places that request.
  That engine neither holds nor charges it: its controller judged and charged it already.

- A gateway's gRPC routes hold that wait to `--queue-timeout-secs` too: one bound for all of a request's asks.
  A request that gets no worker inside it ends with 503 [`selection_queue_timeout`](#the-road-for-the-gateways-flags), and its ticket is given up.
  A ticket's wait for its turn is no part of that bound.

- When a session stands, a gateway asks once for each ticket it holds, in its own order.
  So a held request waits out a change of leader, and not its whole time.
  Each held request sends its own ask, and no rule orders them.

- A new leader files an older leader's tickets by queue priority, then by number, ahead of its own in the same queue.
  A ticket a gateway minted counts as a new arrival.

- After a lone controller restarts under a higher term, a request that queues again keeps its older ticket number if the new controller has it free.

- The longest wait runs on the gateway's clock, from the request's first decision.
  Requests outside the held bands are placed by the gateway's own engine, as today.

- **A hold under `epd` at the standalone service.**
  An encode request's frame takes a ticket there as a pair's does, with an item or with none, and no encoder until its turn.

**With no controller, each gateway holds alone.**
A fleet of several gateways that each run the spec pays four things:

- The order holds inside one gateway.
  A low band can take its turn at one gateway while a higher band waits at another.

- No gateway sees another's sends before the workers' next reports.
  Where each states its count, a `share` of `auto` divides each worker's ceiling among them.
  Anywhere else, set `share` to one over the number of gateways, or together they can take a worker to that many times its ceiling.

- Gateways whose shares sum to 1 can still take a worker past its ceiling: at each gateway, the request that reaches its part still goes.
  [A request's part, a turn and a pick](#a-requests-part-a-turn-and-a-pick) has the numbers.

- Under `share`, a gateway with nothing held leaves its part unused.
  And the scheduler's cap bounds each gateway, not the fleet.

**A share of `auto`**, the default, is one part of as many as there are hosts that decide alone under the spec.
A number keeps its meaning.

- **The count is the host's to state**, through `InProcess::set_hosts`: ahead of its first request, and again as it moves.
  Its catalog says `stating_hosts`.

- **The engine follows at its next upkeep.**
  It states the amounts of the document that it runs anew, in place: nothing is applied twice, and the generation stands.
  Each load limit's part turns in that pass, and nothing placed is taken back.

- A count that moves and moves back while one pass settles its limits can stand stale until the next upkeep: a second at the most.

- **Before the first count**, the gateway can pass one request across its auto load limits, provided each required role has capacity.
  A queued turn reserves that pass until the caller uses it or gives it up.
  Reloading the spec grants no extra pass.

- The gauge `smg_policy_hosts_wait_seconds` records how long the spec in force has waited for the first count.
  A host can check `InProcess::awaits_hosts` before declaring readiness.

- **A count that is late errs by one part.**
  Until every host has heard of a new one the parts sum to the whole and one new part, and behind one that left to one part less.

- **A host that states no count is one host alone.**
  Its catalog says neither `stating_hosts` nor `finding_share`: `auto` reads the whole there, and the host says so in one line at a document's start.
  Several such hosts each take the whole, so their operator writes a number.
  Two gateway cases measure a rate limit across two standalone gateways below 16 in flight and with a numbered half: [`rates/two-gateways-share-auto`](../../gateway_e2e/cells/rates/two-gateways-share-auto) and [`rates/two-gateways-share-half`](../../gateway_e2e/cells/rates/two-gateways-share-half).

- **A controller takes `auto` as it takes a number**: it judges at the whole, as ever, and says no such line.

- **An SMG gateway states its count under a router selector or a mesh.**
  Its Kubernetes discovery names a selector by `--router-selector`, and its watch then counts the Ready pods under it that are not terminating, never under 1.
  A selector whose pods are none of them Ready counts 1, with no warning.
  Without a selector, `--enable-mesh` counts the mesh's live members once per address, itself among them; beside a selector the mesh is not read.
  [Run several gateways](run-in-the-gateway.md#run-several-gateways) says how fast each notices a gateway that died.
  Where an admission that a binding names follows the count, the gateway's `/readiness` answers 503 until a first count is in force.
  A gateway with neither finds its share from own in-flight over reported running and waiting once a 5 s window averages 16 or more.
  One under a controller's address is one host alone under its own spec.

- **Scale-out under a found share stays skewed under full saturation.**
  A gateway joining saturated peers starts with a low ratio, and that lower share lasts until a busier peer has slack.
  Use a controller, `--router-selector`, or mesh for frequent scale-out under overload.

- **Fan-out and unbuffered streamed HTTP requests skip share lowering.**
  While `n > 1`, `best_of > 1`, batched, or unread streamed requests run, the share can rise but never drops.
  Multi-gateway fleets serving them should write a numeric `share` or state a count.

- **Beneath a controller the count is the controller's**, for a spec that the controller pushes.
  Each frame of a session states how many gateways are present at the leader, the reader among them.
  The reader of the controller's pushes states that count to the gateway's engine, and says the catalog word for its host.

- **A gateway counts from its `Welcome`** until its grace period ends with no new `Hello`.

- **A moved count is told at the sweep's next pass**, by a frame with no member where no other frame is due.
  Told at the move, a wave of gateways would wake every session at each `Hello`.
  That frame goes to a session whose `Hello` says that its gateway reads its counts, as the reader of the controller's pushes says.

- **A frame that states 0 states no count**, and the count before stands.
  A standby states 0, and so does a leader for one grace period behind its take.
  Its list fills one `Hello` at a time, and an early count would hand each early gateway the whole.

- **The first count** comes at the controller's next sweep after the new leader's grace period.
  From the take that is 12 seconds: the grace period of 10 seconds, a tenth more for one pass of the sweep, and one upkeep of the engine.

- **What such a gateway decides alone meanwhile**: a rate limit has room for no request, and where it refuses one, the retry hint is one second.
  The gateway may pass one request under its auto load limits if the required workers have capacity.

- **Such a gateway reads not ready meanwhile**, where an admission that a binding names follows the count: its `/readiness` answers 503 until the first count is in force.
  So a balancer that asks `/readiness` sends a fresh gateway no request for want of a count for those 12 seconds, while its session holds.
  The answer's reason says that no count of gateways is in force yet.

- **A controller that states no count leaves its gateway one host alone** from its `Welcome`: a build before the field writes none on any frame, and one that states its count writes a 0 too.
  The gateway then takes the whole, as it did before the field, whatever count it held, and its log says so in one line.
  A count that comes later takes its place, so a gateway and its controller upgrade in either order.

- **A gateway whose controller left ahead of its first count is one host alone one grace period later**, where no controller welcomed it since.
  So an outage of the controller keeps no request out for good, and the gateway's readiness waits for the count no longer.

- **A gateway that started under its controller's own spec applies it once more** at its first push, where its start read `auto` as one host alone.
  The spec then follows the count, and the gateway shows one more applied generation.
  A spec with no `auto`, and each later push of the spec in force, is no change.

- **One gateway case measures the part beneath a controller**: [`controller/two-gateways-alone-share-auto`](../../gateway_e2e/cells/controller/two-gateways-alone-share-auto), for a rate limit's budget.
  Each of two gateways whose controller is killed passes five of its eight requests under a budget of ten a minute.
  The case must fail under a `share` of 1, where each gateway has the whole budget.
  It waits until each gateway answers ready, and holds neither a 503 ahead of the first count nor the 12 seconds to it.
  No gateway case holds a load limit's part beneath a controller yet.
  Another case holds the readiness of a fresh gateway under a new leader, the gateway's `a_fresh_gateway_under_a_new_leader_is_not_ready_until_its_first_count`: [What works where](what-works-where.md) has the row.

## The SMG gateway

**What the gateway does with a ticket.**

- It holds the request with no byte sent, a streamed one too.
  So the gateway can still answer any status when it refuses.

- It waits for the ticket's turn, then places the request again.
  It gives the ticket up when the client leaves.

- At the longest wait it refuses the request.
  At shutdown it closes the step ahead of its drain, and refuses each held request.

**One mechanism holds.**
The gateway has its own holds, and a request must wait for its class in one of them alone.
Its tenant rate limiter is no hold: it stands behind the request queue and the priority scheduler, and ahead of the hold.
Under `--grand-central on`, a spec that holds meets them so:

| The gateway's mechanism | Under a spec that holds |
|---|---|
| The priority scheduler (`--priority-scheduler-enabled`): queues by class for a free slot, in each gateway. | The start refuses the two together. Grand Central is then the one hold of the low bands. |
| The prefill admission: a slot on a prefill worker, for every request. | Beside `--policy-spec` the start refuses its three flags: a load limit of the `prefill` role on `candidate.in_flight` and the hold take its place (decision 42). Under a controller with no `--policy-spec` it stays. The hold comes first there, and a request that had its turn takes its slot like any pair. |
| The request queue (`--queue-size`, `--queue-timeout-secs`). | Under default `--max-concurrent-requests -1`, standing concurrency is bypassed process-wide while any bound `scheduler` holds requests (an explicit `--rate-limit-tokens-per-second` still applies). With an explicit positive `--max-concurrent-requests`, it stays and each held request keeps its permit; ticket wait time does not count toward the queue timeout. |
| The tenant rate limiter (`--tenant-rate-limit-config`): a tenant's requests and tokens a minute, in each gateway. | It stays, ahead of the hold. A request is charged in its route, then held. A refusal by the hold keeps that charge, as every later refusal does today. |

- A tenant's charge falls in its request's route, ahead of its ticket.
  So the limiter bounds what a tenant sends, and the load limits guard the pool.

- Under a controller with no `--policy-spec`, write a load limit that closes before the prefill slots are full.
  A request that waits for a slot stands in that gate's one queue, with every other band.

- A run of the prefill admission behind its first asks the engine again and says so.
  The request is judged and charged once, and takes no turn at the later run.
  The gateway's one ask more for a pair whose side came free is such an ask too.

- The start refuses a spec whose schedulers' caps do not sum under an explicit positive `--max-concurrent-requests` (default `-1` disables the outer bound while an active `scheduler` holds requests).

- Under a controller a scheduler's cap is the fleet's, so the gateway refuses no spec by it.
  With an explicit positive `--max-concurrent-requests`, it keeps fewer held requests than that bound instead: the next one that would wait is refused as at a full hold, and its ticket is given up.

- The gateway states the tenant and passes the request's headers to the engine.
  Its engine reads the priority header named by the spec.
  [The class](#the-class) says which band the admission holds.

- An encode request states its caller as every request does.
  So an `epd` binding's admission judges it by its band, and a limit charges its tenant.
  The gateway keeps a held one on a ticket as it keeps a pair, with an item or with none.

- A request for a model that an external provider serves is not held, and no load limit judges it.
  The gateway sends it to the provider's router, which picks the worker without the engine.
  The admission's [rate limits](rate-limit.md#a-model-that-an-external-provider-serves) do apply to it.

**The default HTTP answer.**
A full hold and a wait that ran out answer 429 with `Retry-After`, each under a code of its own.
The admission holds that request's band, so the refusal is a limit.
The gateway's own queues answer 503 at a timeout, so this is a decision.

**The scheduler's block.**
A scheduler's `refusal` block can set a `status` from 400 to 599 and add `headers`.
The engine supplies the block when a queue is full and when it issues a ticket.
The SMG gateway saves the block with the ticket in case the wait times out.

The gateway uses the scheduler's status and headers and keeps `Retry-After`.
A full queue returns `policy_hold_full` and a timeout returns `policy_hold_timeout`.
Preemption and shutdown ignore the block.

**At a shutdown.**
Main already answers a request that still waits for its handler when the drain gives up: 503, under the code `server_shutting_down`.
A held request gets that answer too, at the close and with `Retry-After`.
So does a request that the step sheds behind the close, which the gateway knows by the engine's typed word for that shed.
One event then has one answer, and that is a decision as well.

**What stays the gateway's, outside this design:** a whole-request deadline by class, and the first-token and inter-token timers of a held request.

## The road for the gateway's flags

**Proposed, and this page removes, renames and changes no flag.**
A spec can take over the gateway's own admission, one gate at a time, and each row below is a decision for the maintainer.
The road is for a gateway under `--grand-central on`.
With the engine off these gates are a gateway's only admission, and no step takes one from it.
A flag passes three steps, each in a release of its own:

1. **Refused together.**
   The start refuses the flag beside a spec that states its word, so one gate holds and never two.

2. **Warned of.**
   Once the word does all that the flag does, and a cluster run shows it at the gate's cost, the start warns where the flag is set.

3. **Removed.**
   The flag and its gate leave the gateway as a marked break.
   That is no sooner than one release behind the warning, and not while a gateway with the engine off needs the gate.

| Decision | The gate and its flags | The spec's word | What the word cannot do yet | Recommended |
|---|---|---|---|---|
| 37 | The priority scheduler: `--priority-scheduler-enabled` and its three other flags. | An admission whose `scheduler` holds every band by its `queues`, and the section `tenants`. | A floor. Preemption of [some kinds of request](hold-low-priority-requests.md#which-requests-it-holds); no case yet on `epd` or under a controller. A request parked with its body unread. More than 65,536 tenant ids. | Step 1 with piece 5, by decision 18. Step 2 once pieces 5 and 8 have run in a cluster. Step 3 once no engine-off gateway needs it. |
| 38 | The request queue: `--queue-size`, and the first job of `--queue-timeout-secs`. | None. The queue waits for a permit of one process. | | It stays, beside `--max-concurrent-requests`. |
| 39 | The bound ahead of selection: the second job of `--queue-timeout-secs`, in the gRPC router alone. | None. A queue's `timeout_ms` bounds a ticket's wait, which is another clock. | See a gateway's own lag: no load limit reads tokenization, or a wait for a controller's answer. | It stays the gateway's own, under a flag name of its own whose default is the old flag's value. |
| 40 | A process's rate: `--rate-limit-tokens-per-second`. | A [rate limit](rate-limit.md) with `shared: true` gives the admission one budget per minute. Its `burst_s` bounds what passes at once. | A second's rate whose burst is a bound on requests in flight, for one process. | It stays. |
| 41 | The tenant rate limiter: `--tenant-rate-limit-enabled` and `--tenant-rate-limit-config`. | An admission's `rate_limits`. | Amounts of their own for any number of tenants. A model's rule on a tenant's budget. | It stays. The row is put again once the spec's limit has run beside it. |
| 42 | The prefill admission: `--prefill-max-inflight-requests-per-worker`, `--prefill-queue-size` and `--prefill-queue-timeout-secs`. | A load limit of the `prefill` role on `candidate.in_flight`, and a queue of its admission's scheduler. | Hold requests that arrive at the same instant to the cap: each is checked before any of them is placed. Count the requests in flight under a controller's address: `candidate.in_flight` is refused there. | Step 1 is taken beside `--policy-spec`, under a controller too: the start refuses the three flags there. Under a controller with no `--policy-spec` they stay. |
| 43 | A decode worker's rooms: `--pd-admission-wait-secs`, and `--disable-pd-admission`, which leaves admission to the decode engine. | The filter `has-room` reads them. | Claim a room, and wait for one. | They stay until a load limit of the `decode` role counts the requests in flight. |
| 44 | Worker overload protection, both thresholds and `--worker-overload-shed`. | Each role's load limits and the binding's `overload.shed_when_all_vetoed`. | The gateway names each supplied binding's ignored `overload.enabled` switch in one warning. | The gateway refuses the flags beside `--policy-spec`. Otherwise it prints both thresholds on pairs (and non-IGW HTTP PD token counts), and on plain workers only thresholds stated via overload flags (or both with `--worker-overload-protection`). |
| 45 | One process's guards: `--max-concurrent-requests`, `--max-connections`, `--max-payload-size`, `--multimodal-max-inflight-bytes` and `--max-background-responses`. | None. A spec is a fleet's word, and each of these guards one process. | | They stay flags. |

- **Three clocks, one behind the other.**
  A request waits for a permit, then inside the gRPC router ahead of worker selection, then on a ticket.
  No clock counts another's time: decision 20 takes a ticket's time out of the second.

- **The first two read one flag.**
  `--queue-timeout-secs` bounds the wait for a permit, and again the time from that permit to worker selection: tokenization, the tenant's charge, a wait for a controller's answer.
  A pair's wait for a prefill slot is held to what is left.

- **Each clock has its answer.**
  Past the first: 503 `admission_queue_timeout`.
  Past the second: 503 `selection_queue_timeout`, which the gateway does not retry.
  A wait past the queue's `timeout_ms` returns `policy_hold_timeout` with status 429 by default.
  Each carries `Retry-After`.

- **A take-over changes answers.**
  On timeout the priority scheduler returns 503 and the hold defaults to 429 under decision 14.
  The release that takes a row's first step says so.

## Unscheduled load limits

[Hold low-priority requests](hold-low-priority-requests.md#tune-limits-before-adding-a-scheduler) explains how to tune limits before adding a scheduler: the rows below are the design's own.

- A written `scheduler` always enforces and holds requests.
  A host that cannot hold requests refuses a written `scheduler` at `admissions.<name>.scheduler`.

- To tune `load_limits` without holding requests, omit `scheduler`.
  No ticket is issued, no request waits, and a host that holds no request accepts unscheduled `load_limits`.

- Unscheduled `load_limits` keep no booking at any `share`: sends count at the request's send, not at its pick.
  `has-capacity` and `not-overloaded` steer placement away from overloaded workers while the load limit gauges report pool load.

- Under a written `scheduler`, each passing request keeps its booking until its send or release.
  A controller judges at the whole `share`, whatever the spec states.

- At a pool with no worker a written `scheduler` counts `passed`: every request there is shed with no endpoint.

- An encoders' pool with no worker is the exception: a request with no item is judged by its pair's load limits, and is not shed.

## Where a rate limit fits

A rate limit in a spec has [a page of its own](rate-limit.md).
[Room and budget](rate-limit.md#room-and-budget) sets it beside a load limit, and [The spec](rate-limit.md#the-spec) says how one admission states both kinds of limit and when two admissions may limit one model.
The gateway's own rate limiter stays: [The SMG gateway](#the-smg-gateway) says how it meets the hold today.

## What an operator sees

Every series below is on main, and [the metrics page](metrics.md#admissions) documents the admission series and their labels.
The engine keeps the counts and a scrape reads them, as it reads the compare counts.
`admission` is the admission's name.
A spec lists at most 16, so no label is folded.

| Series | What it shows |
|---|---|
| `smg_policy_admission_requests_total{admission,band,result}` | Requests of a held band by their first answer: `passed`, `held`, `full`, `band-full` at an entry's own cap, and `closed` behind the close. |
| `smg_policy_admission_tickets_total{admission,band,end}` | Tickets by their end: `turn`, `waited`, `closed`, `client` or `abandoned`, and `aged` under an entry that ages. |
| `smg_policy_admission_held{admission}` | The tickets held now. |
| `smg_policy_admission_wait_seconds{admission}` | How long a ticket waited, as a histogram. |
| `smg_policy_admission_load_limit_use_ratio{admission,model,role,load_limit}` | Summed load over summed ceilings, excluding infinite ceilings and their load. An inactive encoder limit and a pool with only infinite ceilings read 0. |
| `smg_policy_admission_load_limit_workers{admission,model,role,load_limit}` | Workers contributing measured capacity. When this count is zero, the ratio can read 1 while the pool still serves requests. Neither gauge decides placement. |
| `smg_policy_admission_load_limit_workers_without_window{admission,model,role,load_limit}` | The counted workers that state no running window, under a load limit of `limit: load.max_running`. Such a worker always has capacity under that load limit. |
| `smg_policy_admission_preempted_total{admission,band,by_band}` | Placed requests that an arrival put out, whether they were put back or ended: `band` is the request's own, `by_band` the arrival's. |
| `smg_policy_tenant_priority_cut_total` | Every spec that states or reads priority shows this [unlabelled count](metrics.md#a-tenants-highest-band) of requests the engine lowered to their tenant's cap at their first decision. |

- `band` labels the cut number as `200`, `100`, `0`, `-100` or `other`.
  A controller shows the same families on its own metrics page.

- `band-full` is a request shed at its queue's `size` while the hold had room.
  `full` counts the admission's cap, a request that found both caps reached, and one of a host that holds none.
  The row is written for a written `scheduler`, where a queue is an entry of the hold.

- `aged` is a starved ticket's turn that an ask took up, in the place of `turn`.
  One that no ask takes up ends `abandoned`, and the close counts one that stands as `closed`.
  The row is written for an admission whose queues age, or whose name counted one.

- A request that an arrival put out counts once among the put-out requests, whether it is put back in its queue or ends.
  No label tells the two apart, so a counted request may never have been refused.

- The counter of cut requests counts each once, at its first decision.
  In a host's own process a retry, a stated ticket, an ask made again and a pair's decode decided again count nothing.

- A controller counts a frame that states no retry, hands back no ticket and asks no later decode, so a request asked again there can count twice.
  A gateway under it counts what it decides alone or holds on its own ticket: one request can show on two pages.

- `model` names one pool where an admission holds many models.
  The two load limit gauges are the first series on the crate's metrics page with a model label, by decision 17.

- The ratio is a sum over a pool, and a request is judged on each worker by itself.
  So it can read under 1 while requests wait, and over 1 while they pass.

- An example of the first: two workers of ceiling 4 carry 3 each, and two tickets' turns are out.
  The ratio reads 0.75, and the next request waits.

- An example of the second: the profile picked one worker past its ceiling, and the two carry 7 and 1.
  The ratio reads 1, and requests pass: the second worker has capacity.

- Under a queue's `limit_percent` the ratio stays the workers' loads over their whole ceilings.
  For that queue's bands a worker is overloaded at their mark, so under its ceiling.

- The ratio can stand over 1: without a `scheduler` no request is held, and under one a request outside the held bands is counted and not judged.
  A report's figure also counts work that ended since, until the worker's next report.

- A gateway under a controller hears no load report, so a load limit of its own engine that reads one counts nothing there.
  Its page shows neither gauge of that load limit, and its log says no warning: read the load limits on the controller's page.

- A gateway under a controller counts a request that waits on a ticket of its own, as its engine counts its own tickets.
  The request reads `held` where that ticket is issued, and `full`, `band-full` or `closed` where it is shed there.

- Such a ticket has one end, with its wait from its issue, or from its request's first frame where the ticket keeps that ask.
  It is `turn` where its controller's answer takes its place: a pick, a ticket or a shed.

- It is `turn` too where an ask cannot leave, now or later, and the gateway's own engine decides.
  Under a `scheduler` that answer counts nothing more among the requests.
  A ticket that the engine then issues counts as a ticket alone: its end, its wait and the gauge.

- Else it ends as `waited`, `closed` or `client`, and never as `abandoned` or `aged`: no turn of the engine's own is its.
  The gauge counts it while it waits, beside the engine's own tickets.
  The cap bounds both counts, so the gauge can read up to twice that.

- Its controller counts the request once a frame.
  The ticket keeps an ask that is still out, and a new frame leaves where none left or that ask ended with nothing decided.
  So one request can show on two metrics pages.

- A spec that removes `scheduler` while such a ticket waits stops holding the band, so the gateway's own engine places the request with no admission request count.

- A controller's ticket that takes the own ticket's place keeps the request counted.
  The gateway's own engine counts nothing more among the requests where it later decides that request, behind that ticket or one that follows it.

- A controller's ticket that takes the place of a ticket that the gateway's own engine issued keeps nothing.
  The engine counts that request again where it later decides it.

Log lines come at an edge, and none at a request:

- No line is written where a worker turns overloaded or has capacity again: the two gauges show a pool.

- WARN once for each worker that states no running window under a load limit of `limit: load.max_running`, by the worker's name.

- WARN where a load limit's pool counts no worker, and INFO where it counts one again.
  An encoders' load limit with no list that holds a worker gets a WARN of its own: it closes nothing.

- No WARN is written for a non-encoder pool between two worker lists, nor for one that never counted a worker and lists none.
  Where a warned load limit retires with no list naming its model, an INFO line (`is retired`) closes the warning.

- INFO at the close, with the count of requests refused.

## What can go wrong

| What | How this design answers it |
|---|---|
| A burst meets an open gate. | Arrivals read the latch alone, so requests that arrive together all pass, and can pick one worker. Tickets go one for each worker with capacity. |
| Several gateways release at once. | Under a controller one engine judges. Without one, `share` bounds each gateway to its part on each worker. A skew of one round of reports remains. |
| A gateway shuts down while it holds requests. | It closes the step first and refuses each request at once. The client retries elsewhere. |
| The load feed stops. | The last sample stands at any age, and the limits keep reading it. Only limits that also count sends can keep a request waiting. |
| Requests end sooner than reports come. | A load limit lets a send go at its request's end, and its worker has capacity again between two reports. With no end told, it holds until the next report. |
| A worker's load figures lag behind its work. | A report sampled behind a send ends its count and may not state it: the load limit reads low until one does. [`sent_report_delay_ms`](policy-spec.md#the-tally-of-sends) just above the lag keeps it counted. |
| `sent_report_delay_ms` is longer than a worker's lag. | A send counts on beside the report that states it. The load limit reads high by each until a report sampled past the delay, and holds requests that could go. |
| A gateway leaves a controller with requests in flight. | No end is told for them. The controller releases its leases one grace period after its session ends, and each one found dispatched ends its send. |
| A gateway starts again under its name within the grace period. | Its `Hello` says that it holds nothing. The controller drops the tickets of the process before, then releases each of its dispatched leases, and each ends its send. |
| Workers are replaced under held requests. | Tickets belong to the admission and the model. An empty pool sheds them at once. One engine writes the series, by admission. |
| A worker enters a load limit's pool with sends that nothing counted. | The load limit reads it low by them until their requests end or a report states them. Under a `scheduler` the worker can take as many requests past its ceiling. |
| Requests for a higher queue keep arriving, and the lowest band never gets its turn. | Not answered by the order. A queue's `timeout_ms` bounds the wait, and the counts by band show it. A `starvation_threshold_ms` in the band's queue lets its first ticket go ahead. |
| A queue's `limit_percent` is set too low, and a pool idles while its bands wait. | Tune `load_limits` without a scheduler first. `load_limit_use_ratio` then shows pool load before a queue's `held` counts start. |
| Refused requests retry together. | Each refusal draws its retry hint from a range, by its request's seed. A client that ignores the hint is not held back by it. |
| A held stream distorts first-token figures. | The wait has its own series. The gateway's first-token clock for a held request is a decision. |
| Held requests fill a gateway. | Each takes a connection, memory and a permit. A gateway keeps them under its concurrency bound: its start checks the caps' sum, and under a controller it counts them. |
| A queue states no `priority`. | It is the top queue, and one queue at most leaves it out. It takes every priority above the others; alone, every priority. A lone queue with `priority: -1` holds only the sheddable bands. |
| Work that nobody marked floods the pool. | An unmarked request takes its tenant's `priority`, else the table's `default` of 0. The hold takes it if the highest queue priority is at least that band or the top queue states none. |
| A load limit is set too low or too high. | Tune without a scheduler first. `load_limit_use_ratio` shows where a pool's workers stand together: one worker can be overloaded while it reads low. |
| One request is larger than a worker's whole ceiling, or than its queue's mark under `limit_percent`. | It can pass on arrival. Under `first-fit` and `best-fit` a ticket must [fit](#the-order-inside-a-band) until it starves. |
| Under a controller with no `--policy-spec` a request waits twice: for its turn, then for a prefill slot. | Each wait has its own bound. A load limit that closes before the slots fill keeps the second wait short. Beside `--policy-spec` the start refuses the slots' flags. |
| A long request that was just placed still runs when pressure rises. | By its queue's `preemptible`. Under `before_first_byte` it runs on once it has sent a byte. Under `always` a queue's `can_preempt` may still put it out, where its host keeps the wait. |
| The controller is late, gone or replaced. | With no answer the gateway holds a held band's request, keeps an ask that is out, and asks again where none is. Other bands are placed as today. |
| A turn is never taken up. | Its bound is a lease's dispatch deadline. Then the ticket ends and its booking is freed. |
| A spec is pushed while tickets wait. | [A ticket's life](#a-tickets-life) says each case. A push that ends a hold releases what it held, at once. |
| A push states a load limit behind a spec with none, or lifts `sent_ttl_ms`. | The load limit can start with no send. With a `scheduler` each worker can then take requests up to its ceiling beside those sends, until they end or the worker reports. |
| A push states a load limit anew, under settings that no tally of the spec before has. | It can start with no send too, where the push leaves no tally with no time limit behind. Until those sends end, a scheduled load limit admits beside them. |
| A push changes a load limit's delay beside a tally that keeps the old one and that no load limit reads. | The load limit's tally goes on with its sends. Each profile that reads the other tally is built anew, though nothing of it changed: its stages lose what they hold. |
| A push raises a load limit's `sent_report_delay_ms`. | No tally keeps the sends the old delay let go, in place or as a copy. The load limit reads low by them until they end or a later report. |
| A push changes the floor or the delay under a load limit of `sent.uncached_tokens`, with no time limit. | The metric starts with no send. Until those sends end, a scheduled load limit admits beside them. |
| A proxy ahead of the gateway ends an idle request. | It ends a held one too: no byte moves while a ticket waits. Keep each queue's `timeout_ms` under that proxy's idle time. |
| The estimate reads low: the pick holds less than the deepest holder. | The send counts by what the picked worker holds. A burst can pass by the difference, the whole prompts at most. |
| A warm long turn lies past the read depth. | It reads as nearly whole. A load limit holds it longer than it must, and a match sends it to the pool for cold work. Raise `view.max_block_hashes`. |
| The record says a prefix is held, and its worker dropped it. | The record of sent prefixes ages by its profile's own time. The count of the worker's answer at the end is the truth. |
| A match reads the model's best holder, and the request's pool holds less. | The match's depth is an upper bound of a labelled pool's. It is right where the pools share a cache. |

## Cost

- **With the engine off**, nothing: no engine is built.

- **With no admission on**, the bar is no instruction more.
  The engine settles which models have a binding that names one when the spec is applied.

- **Main is over that bar.**
  Of the six `in_process` cells, `least_load` pays 3.0 instructions more a decision and `bucket` 6.0, by the placing call.
  The table under this list names every cell that pays, and a later change takes them back.

- **With an admission on**, the bar is time, with one caller.
  With a written `scheduler` a held band's request with room pays under 1 microsecond for the admission.
  One that takes a ticket pays under 5 microseconds for its ticket and its turn together.

- **At 96 callers**, the bar is a rate: at least 1,000,000 decisions a second for requests with room, and at least 30,000 turns a second for tickets.
  The `in_process` bench times each by the clock: [Many callers in wall-clock time](benchmarks.md#many-callers-in-wall-clock-time).

- **The floor for tickets** is read as `turned_per_s` where every request takes a ticket (`--admission enforced-queue`).
  It is judged at 96 callers, with one room and with room for half of them (`--room 48`), by the middle of five repeats.

- **Under a controller**, a decision it serves pays more with no admission on.
  Its frame's ticket is checked, its answer keeps the ticket it minted, and its lease keeps the word of a booked part.

- **That price**, by `decide_stream`: 196 instructions more for a single and 134 for a pair, summed over the crate's functions and the copies.

- **Under a binding whose admission is on**, every request takes the engine's whole decision, as under a canary.
  An admission of rate limits and no load limit may leave a plain request its one pick or its draw ([Cost](rate-limit.md#cost)).
  A host that asks for one pick of a picker gets none for that model.

- **A request outside the held bands** then pays one compare of its band.
  Its send adds its part to each pool its worker stands in: four adds a pool, behind one lookup of the worker.
  Where the spec keeps a booking, its send reads one word more of its pick.

- **Under a spec that keeps a booking**, a word that a host tells of a lease takes the road of every other spec, and a booking ends on it.
  Such a spec turns on an admission with a written `scheduler`.

- **What that word costs a request that booked nothing**, counted before `scheduler.mode` was removed.
  The word says whether its request booked a part.
  At a `share` under 1, a single request outside the held bands paid 7.7 to 8.1 instructions more than an unbooked run.
  A pair paid 30.6 to 31.1.

- **A model with no admission** in such a spec pays the same where its request holds a lease: the word is its pick's.

- **Beside a load limit that counts sends**, a single request of a model with no admission holds no lease where one pick decides its place and the placing call asked.
  Its placement states its send and its end, and each count of sends and the load limits take both.

- **The call picks that place ahead of the request's maker** where the request of every other single place of the spec is built.
  `round_robin` then read 1757.1 to 1764.9 instructions a decision, where a lease read 2472.0 to 2473.1.

- **Telling its end costs such a request 261.4 to 269.0 instructions**, under `round_robin`, `random`, `passthrough` and `power_of_two`.
  The pick inside a decision read 1684.9 to 1687.3 under `round_robin`, and told no end.

- **Where the load limits alone read the tallies**, that placement states no send and no end over a list that names no worker of a load limit's pool.
  `round_robin` then reads 528.9 to 529.2, against 508.0 to 508.2 with no admission.

- **Over a list that names one** it states both: `round_robin` then reads 1809.1 to 1816.6.
  The test of the list's word costs a request that states a route's rule 6.5 to 8.7 instructions there.

- **A decision made with no request built** holds no lease there either: `power_of_two` reads 4114.0 to 4149.7, where a lease read 4398.5 to 4430.4.
  A request the call builds keeps its lease, as do a pair, an encode request and a request of a host that asks `decide_at`.

- **A request of the admission's own model** reads 20.4 to 30.0 fewer beside such a place.
  Its list keeps the word that no pick decides its place, and the call asks its decision behind that word: the decision asks no pick again.

- **A request of a held band** reads its model's latched flag.
  An arrival reads no more than that flag, and a ticket's turn adds a count on each pool of its road.
  Under a written `scheduler` it keeps its booking until its send or release.

- **What a held band's request pays**, counted before `scheduler.mode` was removed.
  Judging alone cost 110.7 to 111.8 instructions more than an unheld band, and a pair 158.1 to 173.0.
  Keeping its booking added 528.9 to 529.2 more, and a pair 842.5 to 845.9.

- **At a `share` under 1 a booking reads the host's own sends in what the workers hold**: about seven instructions a booking.
  Measured before `scheduler.mode` was removed: 6.2 to 7.2 more for a single request, and 8.4 to 15.1 for a pair, which books twice.
  At the whole `share` it reads none.

- **Such a booking tests its request twice**, against its host's part and against the room: about four instructions more a load limit.
  Measured before `scheduler.mode` was removed: 3.7 to 4.6 more for a single request, and 8.5 to 9.9 for a pair, which books twice.

- One pair cell, `pair_bucket` at 64 workers, reads 7.4 to 11.2: its runs stand 2.2 apart.
  At the whole `share` a booking pays none of it.

- **The latch** lives beside the engine's value for the pool's worker lists.
  A load report restates one worker's part, on the task that follows the load channel.
  A decision checks for aged signal values before using the limits, even between upkeep passes.

- **The tally.**
  A load limit with a `sent.` metric makes its side's profiles keep the tally.
  Under `least-load` it exists already.
  Elsewhere every send of such a profile writes one entry more.

- **A request's end under a load limit.**
  Where an admission states a load limit, a single request's completion is told to the engine, with or without a `scheduler`.
  A spec of draws of two under report-only load limits is the exception: it tells no end, and takes no lease in the gateway's own process ([admission-spec.md](admission-spec.md) names its terms).
  A pair's was told before.
  Each end adds its part to its worker's ended sends, under one lock of the worker's row.

- **Under a load limit a single request pays** 291.1 to 296.3 instructions more, and a pair 652.7 to 655.7.
  That is its end and the test below, 1.7 to 8.4 percent of a cell.
  A request outside the held bands pays the same.

- **Under `enforce`** a single request with room pays 320.2 to 325.3 more, by the placing call.
  No pair was counted there.

- **Those three counts are of main**, across two changes: the one that tells this end, and one more.
  The other turns one of the same files, so a cell that moved is of the two together.

- **In a host that keeps each side to its end**, as a gateway does, a single pays 485.6 to 525.9 instructions and a pair 1,122.9 to 1,263.9, in either mode.
  That count frees each side on another thread.

- **That count is older than that lock**, and than the test below.
  The lock adds two atomic steps to an end for each count of sends.

- **A send and an end under a load limit test each tally of sends**: whether a push took a copy of it that they must tell too.
  They read one mark of the tally, and the mark of the worker's row only where such a copy was taken.

- **That test costs** a single request 27.8 to 36.0 instructions under a held load limit, and a pair 39.6 to 63.7.
  A spec with no load limit runs none of it: all 24 cells read level.
  No cell counts a send or an end handed on to a copy.

- **While a push takes such a copy**, a send or an end on a worker's row that the copy has read waits until the copy is whole.
  So does a send whose worker has no row in the tally yet, from the copy's start.

- **That wait grows** with the workers and the sends that the tally holds, and no cell counts it.

- **A kept pick under a held load limit pays 200.0 to 205.1 instructions more as a single request**, and 412.6 to 420.9 as a pair.
  Most of that is its end, which the admissions' own tally takes.

- **A pair that keeps no pick reads 3.0 to 6.7 instructions more under a held load limit**: one register more is saved where its sends end.
  Three of its twelve cells, at 64 workers, read level, and eight 4.0 or less.
  A single request reads 0.6 to 2.0 fewer there.

- **With no admission on, none of this costs**: 27 of the 28 cells read level by their ranges, and the other stands within 0.1 of main.

- **A band's own queue, as built.**
  A request under an entry pays 76.4 instructions more at its ticket's issue than one under none, and 155.9 across its turn.
  It walks its entry's waiting tickets, `size` of them at most, once the admission holds that many.
  No cell counts that walk.

- **A queue's own ceiling, as built.**
  Under a spec whose queue states `limit_percent` under 100, a held band's request pays 52.0 to 69.6 instructions more where it passes.
  It pays 99.9 to 104.0 more at a ticket's issue, and 308.0 across its turn by `round_robin` at 64 workers.

- **A band over every such queue pays it too**: the price is the judge out of line and the band's level.
  The multiply of a band under such a ceiling adds 1.8 to 2.6 where it passes, 4.0 to 4.1 at a ticket's issue and 5.0 to 7.4 across its turn.

- **A spec without the word**: main's six cells and a passing request under a scheduler read level.
  A ticket's issue reads 10.2 to 11.0 fewer, and its turn 20.1 to 22.0 fewer.

- **A spec that keeps no entry pays the entries' test at a ticket's issue**: 11 instructions more by the crate's own functions at 64 workers, and 18 across a turn.
  Those cells read 3.1 more and 13.8 fewer: the C library's compare counts by its operands' addresses.

- **Ageing, as built.**
  Under an entry that ages a ticket's turn pays 648.9 instructions more, with no ticket starved: 35,108.1 against 34,459.2.
  Its issue reads level, at 4,109.8, and no cell counts a starved turn.

- **A spec whose entries do not age pays on a held request's road alone**: 35.0 instructions more across a turn with no entry, and 36.2 with one.
  An open gate and main's six cells read level.

- **Under such a spec a ticket's issue reads 21.0 more**, and 22.6 with one entry: the arrival's own road takes 12.0 of them, and 26.0 across a turn.

- **`first-fit`, as built.**
  A look reads 113 instructions.
  Under the word, a ticket's issue pays 163 to 165 instructions more than under an entry that ages, and its turn 412 to 418.
  An order that stops at a full load limit pays 610 to 614 more.

- **The counted turn and the counted stop hold one ticket, and run no pass**: [The order inside a band](#the-order-inside-a-band) says where a woken order of one ticket runs none.

- **An order woken at a full load limit over 32 tickets reads 10,642 to 10,644 instructions**, where it read 13,682 to 13,687.
  Behind its first look the pass reads the measure and ends, where it took a look at each ticket.

- **A spec without the word reads level**: between 2.3 instructions fewer and 2.0 more.
  A turn under an entry that ages pays 3 in the pass of the starved tickets, and a filing reads 1 fewer.
  Main's six cells read level.

- **`best-fit`, as built.**
  A pass reads the measure once a turn, 135 instructions, and a look reads 123.
  Under the word a ticket's issue reads level with first-fit's, and its turn pays 10 instructions more than first-fit's.

- **Under `best-fit` an order that stops at a full load limit pays 187 to 188 fewer than first-fit's.**
  First-fit's wake tries the booking that fails twice, and best-fit's once.

- **The worst pass under `best-fit` loses 32 bookings**: 32 reads of the measure and 528 looks, about 70,000 instructions by those figures.
  No cell counts it.

- **A spec without `best-fit` reads level**: main's six cells move by 4 instructions at the most, and the cells of `fifo` and of `first-fit` read 5 to 32 fewer.

- **A request that takes no ticket pays nothing for the entries**: an open gate reads fewer by both readings, and main's six cells read level.

- **Preemption, as built.**
  Under the word a request with room pays 436.0 instructions more than under a spec without it, by the plain call.
  A request that is listed pays 1,229.3 more: one listing where it is placed, and one un-listing at its end.

- **A ticket under the word** pays 604.9 more at its issue and 1,658.9 across its turn, and an order that stops at a full load limit 1,499.0.
  It reads the list's counts, and finds nobody listed in those cells.

- **A turn that puts one request out reads 16,730.8 instructions**: the listed request's placing, the arrival that puts it out and takes a ticket, and that ticket's turn.

- **A spec without the word reads fewer in the queue's cells**: 27.0 to 90.9 instructions fewer.
  A host's call through the entry pays 54.0 more than the plain call there: 5,307.1 against 5,253.1.

- **Main's six cells** move by 2.2 instructions at the most by the engine's own entry, and read up to 21.9 fewer by the placing call.

- **A request's band, as built.**
  Under a spec that states a priority or reads one no maker's word that a request is plain is taken: each is built.
  The placing call reads the priority header once and looks its tenant up once.
  No cell counts such a spec.

- **A spec that neither states a priority nor reads one pays one test at each such place**: 6.7 instructions more a decision at the most in main's six cells, and 8.1 by the placing call.
  Served, no function of the crate reads 3 or more for a stream, and a pair's entry reads 3 more.

- **A request's size, as built on a `single` load limit.**
  A held band's request takes its binding's naming of holders ahead of the load limits, where one reads the new metric.
  [One fact, three readers](#one-fact-three-readers) counts that cost.

- **A send counted at the prompt left to prefill tests for a request of text.**
  Under a load limit of the metric, the `cache_aware` preset over an index that names holders pays 18.0 instructions more a decision, at 8 workers and at 64.

- **A spec with no such load limit pays nothing for the metric by count, except under a profile that credits.**
  There that preset pays 10.0 instructions more, at 8 workers and at 64, by the same test.
  With neither it reads level, and so do main's six cells.

- **The metric's count stands apart from a profile's credit**, so under both a send is written to two counts: 372.9 instructions more at 8 workers and 389.5 at 64.
  `spill.uncached_credit` is off by default.
  No cell sends a text to a holder.

- **A pair's two load limits, as built.**
  Under `enforce` a held pair pays 927 to 1,913 instructions more a decision on load limits of the metric than on load limits of `sent.tokens`, by the placing call.

- **That price by the pair's profile.**
  `pair_round_robin` reads no holders and books its whole prompt: 927 to 940.
  `pair_cache_aware` and `pair_cache_aware_trees` are handed their prefills' column: 1,231 to 1,913.

- **A pair of a spec without the metric pays nothing for it by count**: under an admission it reads 16 to 54 fewer.
  With no admission a pair moves by 18 at the most, a single request under an admission by 6, and main's six cells by 3.

- **The exception is a pair beside a limit that states tokens**: 16 instructions more at 8 workers and 17 at 64.

- **Those counts are one reading a side, on one lock file, and older than ageing**, which turned the tickets and bookings that their cells run.

- **An encode request's two load limits, as built.**
  Under `enforce` a held encode request pays 875 to 2,352 instructions more a decision on load limits of the metric than on load limits of `sent.tokens`, by the placing call.

- **That price by the encode request's profile.**
  `encode_round_robin` and `encode_least_load` read 875 to 923, and `encode_cache_aware` 1,743 at 8 workers and 2,352 at 64.

- **An encode request under no admission pays 2 instructions more a decision for the metric on its two sides**, in every cell.
  The placing call pays them in its own function, and the engine's own entry in its caller.

- **An encode request that no admission holds pays more beside a binding that names one**: 12 instructions a decision by the placing call, 7 by the engine's own entry.
  That is 0.02 to 0.08 percent of its cell.

- **The placing call pays those 12 in two places**: 3 in its ask, and 9 moves in its own function.
  Beside an `epd` binding whose admission reads the metric and whose prefill profile reads holders, the ask pays 15 more.

- **Under its own binding's admission, in a spec without the metric, an encode request pays more too**: 4 instructions by the placing call, 9 by the engine's own entry.

- **A match by the estimate, as built.**
  A spec that states the field builds every request whole, hashes its prompt and looks its deepest holder up, once a call.
  [One fact, three readers](#one-fact-three-readers) counts what that costs.

- **A pair's match** takes that lookup over its prefills alone, once a call.
  No cell counts it over an index that names holders, and none counts a pair's decode decided again.

- **The pair's road costs a single request's match 8 instructions**, at 8 workers: 7 where the estimate is taken and 1 in its ask.

- **A spec without the field** pays for each copy of a request's facts, which moves the field.
  Each request's maker also sets a field for the count that a pair's decode decided again states, and a pair's ask tests the spec's byte.

- **In the crate's bench at 8 workers** a single request pays 4 instructions at the most, a pair 9, an encode request 15, or 23 under a lent ring.
  A pair beside a decode ring pays 10: the lookup of its binding costs it 1 more.

- **An encode request pays 5 of its 15 in its ask**, where its call is handed to the lookup of its decode's label.

- **Under a lent ring an encode request copies its facts once for each item** whose key it places there.
  The bench's request holds four items, and one that holds more pays more.

- **Under a spec without the field a lookup of a request's binding reads nothing of the estimate**, whatever its bindings match on.
  In the crate's bench the lookup costs what it costs without the field, but for 1 instruction of a pair beside a decode ring.

- **A controller's decision of a single request pays two tests under a spec without the field**: 5.8 to 6.2 instructions more at 8 members, summed over the crate's functions.
  They are 4 where the decision tests the spec's byte, and 2 where the request's maker tests the estimate's count.

- **No cell runs the match under a controller**: its lookup of the deepest holder there is not counted.
  A pair's decisions there read level: no function of the crate moves by 0.3.

- **The price of depth.**
  A prompt's block hashes cost about five instructions a token, by the parts of one run of the crate's bench.
  Under a controller a frame bounds the hashes it carries: 8,190 of eight bytes each, in 64 KiB.

| Cell, with no admission in its spec | Instructions more a decision |
|---|---|
| `least_load` | 3.0 by the placing call. |
| `bucket` | 6.0 by the placing call. |
| `pair_passthrough`, `pair_random` | 15.0 each. |
| `pair_power_of_two` | 21.5 at 8 workers, 23.2 at 64. |
| `pair_power_of_two_sessions` | 18.9 at 8 workers, 15.3 at 64. |
| `pair_round_robin`, `pair_sessions` | 19.0 each. |
| `pair_bucket` | 19.0 at 8 workers, 18.9 at 64. |
| `pair_consistent_hashing_no_key` | 18.9 at 8 workers, 19.0 at 64. |
| `pair_least_load` | 23.0. |
| `pair_cache_aware` | 30.9 at 8 workers, 24.0 at 64. |
| `least_load` under a labelled binding | 14.0 by the placing call, 10.0 by `decide_at`. |
| `signal_cost` | 11.0 by the placing call, 6.0 by `decide_at`. |
| `sent_cost` | 3.0 by the placing call. |
| `cache_aware_held_credited` | At 8 workers, 8.0 by the placing call and 4.0 by `decide_at`. At 64, 13.6 by `decide_at`. |
| `least_load` under a compare profile or a canary | 3.0 by the placing call. |
| A single a controller serves, by `decide_stream` | 196 at 64 members, summed by function. |
| A pair a controller serves, by `decide_stream` | 134 at 64 members, summed by function. |

A pair cell is counted by the placing call.
Each row was counted with Callgrind, the `in_process` cells at 8 and 64 workers, for the change that landed the load limits.
The two rows by `decide_stream` add two counts up: the change that landed that price, and a later one that takes 121 instructions from a single.
That count is older than one test on the send of a placement that holds no lease.
`cache_aware_held_credited` runs that test, so its row reads low by it.

The piece that counts a kept pick's send moved cells too, with no admission on.
It was counted against its parent, and its rows add to the table's:

| Cell | Instructions more a decision | The cause |
|---|---|---|
| `round_robin_sessions`, `cache_aware_sessions` | 5.0 by either entry: 0.12 to 0.22 percent. | A pick kept from its profile tests at its dispatch whether an admission is on. |
| `pair_bucket`, `pair_cache_aware`, `pair_least_load`, `pair_power_of_two` | 4.2 to 7.5 where a pair's words are heard, and 4.0 more where `pair_cache_aware` decides its sides: 0.08 percent at most by the placing call. | The word that says who placed a pick has a new layout, and the compiler lays its readers anew. |
| `cache_aware_sessions_told`, `signal_cost`, `bucket` | 1.0: 0.07 percent at most. | That layout. |
| `pair_sessions_later` | 5.0 by `decide_at`: 0.03 percent at most. | That layout: 3.0 where its dispatch is heard, 2.0 in its decode call. |
| `pair_power_of_two_sessions` | 6.1 to 10.1 by the placing call: 0.06 to 0.11 percent. | That test and that layout, where its dispatch is heard. |

The piece that leases no place beside another model's admission moved two cells with no admission on, by the placing call.
`bucket` reads 3.4 to 5.0 more, 0.22 percent at most: its pick keeps its lease, behind one test more of the spec's word.
`least_load` reads 0.8 to 2.0 more, 0.04 percent at most: the compiler lays the pass anew around that test.

The piece that picks such a place ahead of its maker moved one cell with no admission on, by the placing call.
`power_of_two` reads 0.7 to 5.2 more, 0.18 percent at most: the call tells a draw from the new word by one comparison more.

A pair that asks its decode in a later call keeps its booking's record across that call's issue, where the spec keeps a booking.
`pair_round_robin_later` and `pair_sessions_later` then pay 46.0 to 47.1 instructions more a decision by `decide_at`, 0.34 percent at most, and 5.9 to 6.0 by the placing call.
`pair_round_robin_later_by_size` reads 1.0 less, and with no admission the three cells pay no instruction more.
The three rows are counted against the engine as it stood before that record was kept, on the same main: three runs under an enforced admission.

The piece that lets a send leave a load limit at its request's end moved cells too, with no admission on.
It was counted on main across two landings, its own and the one before it.
A cell that moved is of the two together:

| Cell | Instructions a decision | The cause |
|---|---|---|
| `power_of_two`, `least_load` | 7.9 to 8.0 fewer by `decide_at`, 4.8 to 6.2 fewer by the placing call. | Not split by function. |
| `bucket` | 1.0 fewer by both. | Not split by function. |
| `pair_power_of_two`, `pair_least_load`, `pair_host_scorer_hinted`, `pair_power_of_two_by_size` | 7.0 more by `decide_at`. | A pair pays 19.0 more where the engine tells its lease's words, and 12.0 fewer in its ranks' records. |
| `pair_cache_aware` | 7.3 and 7.5 more by `decide_at`. | Not split by function. |
| `pair_bucket` | 21.0 more at 8 workers. | The telling alone: the cell records no rank. |
| `pair_sessions`, `pair_random_sessions`, `pair_power_of_two_sessions` | 23.0 more by `decide_at`. | The telling alone. |
| The three encode cells | 4.0 to 7.0 more by both. | Not split by function. |

`round_robin`, `random` and `passthrough` read level.
So do five pairs by `decide_at`: `pair_passthrough`, `pair_random`, `pair_round_robin`, `pair_power_of_two_requests` and `pair_consistent_hashing_no_key`.
By the placing call the drawn pairs read 3.4 to 12.2 more.

The piece that has a placement with no lease tell its end moved two cells with no admission on, by the placing call.
`least_load` and `power_of_two` read 7.0 more, 0.25 percent at most.
A placement that owes a send there pays 4 at its release, 2 at its end's word and 1 at its send.
`round_robin`, `random`, `passthrough` and `bucket` read level.

The piece that tells a lease's words in line beside a kept booking moved four pair cells with no admission on, by `decide_at`.
`pair_power_of_two`, `pair_least_load`, `pair_bucket` and `pair_sessions_later` read 8.6 to 9.1 more, 0.13 percent at most.
A pair pays two instructions a told word there: the compiler lays two words of the word's value on the stack ahead of the split by kind.
The six single cells read level, and so do `pair_round_robin`, `pair_random`, `pair_passthrough` and `pair_round_robin_later`.

The piece that ends a pair's completion where no count and no stage takes one moved four pair cells with no admission on, by `decide_at`.
`pair_power_of_two`, `pair_least_load`, `pair_bucket` and `pair_sessions_later` read 45.0 to 48.4 fewer, 0.69 percent at most.
Each side's completion built a word that nobody took, and the decode's built its lent lease first.

`power_of_two` and `least_load` read 1.0 to 1.2 fewer.
The other single cells read level by both entries.
`pair_round_robin`, `pair_random`, `pair_passthrough` and `pair_round_robin_later` read level by `decide_at`, the one entry that counted them.

The cells to count, head against parent:

- The `in_process` cells `round_robin`, `random`, `passthrough`, `power_of_two`, `least_load` and `bucket`, at 8 and 64 workers.
  A spec with no admission must cost no instruction more.
  Today the cells of the table under Cost pay more.

- The cells of that table, with no admission: the pair twins, `least_load` under a labelled binding, a compare profile or a canary, `signal_cost`, `sent_cost` and `cache_aware_held_credited`.

- `pair_least_load` with an admission on: a band that is not held, and a held band with the gate open.

- A ticket's issue and its turn: the `in_process` cells under `--admission enforced-issue` and `enforced-turn`, at `--entry place`.
  `--bands 1` gives the requests' band a queue that is an entry there.
  `asked_answered` for a held band under a controller is still to come.

- A band's ageing and its order: `--bands 2` lists an entry that ages for the requests' band, and `--bands 3` one that says `first-fit` too.
  `--admission enforced-stopped` times an order that is woken at a full load limit and stops at its first ticket.

- Any other order: `--order W` lists an entry that says the order `W` and ages, so `--order first-fit` is `--bands 3`.

- A queue's own ceiling: `--own-ceiling 1` has the queue of the requests' band state one, and `--own-ceiling 2` the queues under that band alone, under an `--admission` that holds that band.

- A scheduler's other queues: `--queues N` lists `N` queues, eight at the most, with the queue of the run's requests as the lowest.
  Under `--admission enforced-queue` the callers' requests state their priorities among all of them.

- Piece 5 of the build order changes the gateway's routes.
  It shows the gateway's decision bench with the option off, for every policy, as the design's fifth rule asks.

## Decisions for the maintainer

**The first seven decisions shape the rest.**
They cover the class, a load limit's number in a spec, missing reports, a gateway without its controller and the wire.

1. Where the class is written.
   Recommended: bands inside the admission, place (b).
   A match chooses the binding, and so the admission.

2. Whether a spec may write a load limit's number.
   Recommended: yes, in the rule of `has-room`.
   The overload block keeps "no threshold".

3. What missing reports do.
   Recommended: they close the gate, for the held bands alone.

4. What a gateway does with a held band when its controller gives no answer.
   Recommended: it holds the request and places none by itself.
   This changes the design's decision 6 for those bands.
   The cost: a controller that blinks stalls them, up to their longest wait.

5. A new wire word, the turn.
   Recommended: yes.
   Without it a gateway asks again on a timer for every held request, and a turn comes one period late.

6. A new wire field, the ticket on an ask.
   Recommended: yes.
   Without it the controller reads a turn's ask as a new arrival.
   It queues it last, or counts it twice.

7. A word on the wire that says a gateway holds tickets.
   Recommended first: the next protocol number.
   As built, each ask says it by one field, since 3 carries other words that every host speaks.
   Without it a controller hands tickets to gateways that refuse them.

8. Which header states the band in an SMG gateway.
   The policy spec names the header and its values under [`view.priority`](policy-spec.md#tenants).

9. How a load limit avoids flapping.
   Recommended: the `reopen_at_percent` mark, and no window.

10. The order of release.
    Recommended: strict among bands, bounded by the longest wait.
    Decision 32 proposes ageing, and decisions 35 and 36 the order inside a band.

11. A full hold.
    Recommended: it refuses each new request that would take a ticket, and puts no ticket out.

12. An admission's fields: `load_limits` and `share`, and the hold's words `priority`, `timeout_ms`, `size` and `retry_after_s`, which decision 57 placed under `scheduler` and its queues.
    Recommended: as [The spec](#the-spec) lists them.

13. Each default: `headroom_percent: 0`, `reopen_at_percent: 90` and `share: auto`.
    Recommended: these.
    The longest wait, a queue's size and the retry range have none: they are an operator's promises.
    Since decision 57 a queue's range has none either: a queue that states no `priority` takes every band.
    Since #11269 a written `scheduler` has no `mode`: it always enforces.

14. The HTTP answer of a full hold and of a wait that ran out.
    Recommended: 429 with `Retry-After`, under two codes: `policy_hold_full` and `policy_hold_timeout`.
    The gateway's own queues answer 503 at a timeout.

15. The answer to a held request at a shutdown, and to one refused behind the close.
    Main answers a request that waits at its drain's end 503, `server_shutting_down`.
    Recommended: that answer, sent at the close with `Retry-After`.
    A code of the hold's own gives one event two answers.

16. The eight series and the log lines of [What an operator sees](#what-an-operator-sees), seven of the series labelled by the admission's name.
    Recommended: all of them, the series read at a scrape.
    The shed's names `admission` and `admission-closed` are new too, wherever a shed's stage is counted: decision 24 has their cost.

17. A `model` label on the two load limit gauges.
    Recommended: yes.
    Without it an admission of many models shows no one pool.
    The cost: the crate's first model label, and a series for each model.

18. The start refuses a holding spec beside `--priority-scheduler-enabled`.
    Recommended: yes.

19. The start refuses a spec whose schedulers' caps do not sum under an explicit positive `--max-concurrent-requests` (default `-1` disables the outer bound beside an active `scheduler`).
    Recommended: yes.

20. The time on a ticket leaves the gRPC routes' read of `--queue-timeout-secs`.
    Recommended: yes.

21. The first-token clock of a held request.
    Recommended: it starts at the turn, and the wait has its own series.

22. A new flag.
    Recommended: none.
    The spec switches the step.

23. The crate's new public names: the sketch's, and the section's schema types.
    Recommended: settle each at its piece's review.

24. Three shed names join the engine's kept names, as `binding` is: the hold's two, and `admission-limit` for a rate limit.
    Recommended: yes: the gateway answers by the name alone.
    The cost: a spec that names a host's own stage so is refused.
    The other road is a new shed reason.

25. Where an admission is written.
    Recommended: in a section at the top, by name, at most 16 of them, and a binding names one.
    One name is one hold, and its bindings agree as [The spec](#the-spec) says.
    Under a binding, two bindings of one model would keep two orders.

26. What a binding's `admission` reads.
    A binding names an entry of `admissions` or leaves the field out.
    The cost: the field's type changes, this design's fifth break.

27. A request that the hold refuses keeps its tenant's charge in the gateway's rate limiter.
    Recommended: yes.
    The limiter stays ahead of the hold, and the charge bounds a client that retries against a full hold.
    The cost: a tenant pays for a request that no worker served.

28. The word `rate_limits`, reserved beside `load_limits` for [a rate limit](#where-a-rate-limit-fits).
    Recommended: reserve it now and refuse it when written.
    Bindings that share one budget name one admission.
    The limit's design is a page of its own, and the gateway's own limiter stays.
    [That page](rate-limit.md) since gave the word a shape.

29. A scheduler's list `queues`: at most four queues, each for a range of bands.
    Recommended: yes.
    It is where an admission keeps the priority scheduler's words by class, and a plan's bindings still name one admission.
    [The target design](design-target-spec.md) since turned it: at most eight queues, each of one priority.

30. A queue's own `size` and `timeout_ms`.
    Recommended: yes.
    Each queue states the two, and the scheduler's cap bounds all queues together.

31. A queue's own ceiling, `limit_percent`.
    Recommended: a percent of each worker's ceiling under which the queue's requests pass, but for a starved ticket, and no floor: a worker's ceiling is no count of slots.
    The priority scheduler holds back only a reserve's unused part: it needs requests in flight counted by band, and preemption.

32. Ageing, `starvation_threshold_ms`.
    Recommended: yes, as the priority scheduler's threshold does it, with a ticket's end `aged` on the tickets' counter.
    A band that states none does not age.

33. A tenant's priority and cap.
    The `tenants` section names up to 65,536 ids, and `"*"` can supply either field for any id that leaves it out.
    The engine applies the cap before any match and counts cut requests.

34. Preemption before the first byte.
    Recommended: a queue's `can_preempt`, as the priority scheduler's: an arrival that would wait puts one placed request of a lower band out.
    It takes the wire's reserved `Preempt`, a host's word of the first byte, and a refusal of its own.
    The target design turns it: a lower queue's `preemptible` says how far it reaches, and a request that sent no byte is put back.

35. The word `order`, in a queue of `scheduler.queues`.
    Recommended: yes, with `fifo` as its default.

36. The orders that are built.
    Recommended: all five, `fifo` and `first-fit` first, and every order but `fifo` with a reach of 32: tickets, or under `tenant-fair` tenants.
    Each of the five orders is built.
    No order requires a threshold; half of `timeout_ms` ends passing under `first-fit`, `best-fit` and `tenant-fair` and starts 1:3 interleaving under `smallest-first`.

Decisions 37 to 45 are the rows of [The road for the gateway's flags](#the-road-for-the-gateways-flags).
Each row's last cell is its recommendation.

Decisions 46 to 56 are the size's, the fit's and the word's.

46. A new metric of a load limit, `sent.uncached_tokens`: a send counts at the prompt left to prefill, by the credit's rule and its two bounds.
    Recommended: yes.
    `sent.tokens` stays whole, and no spec that main takes changes.
    The other road, a `sent.tokens` that follows its profile's credit, is a marked break.

    A stage's rule refuses the metric: it is a load limit's alone, the one name of a load limit that `has-room` does not take.
    A profile reads the prompt left to prefill under `sent.tokens` where it writes the credit, so the metric there would be a second name for one count.
    The other road takes the metric in a stage's rule too, as that second name.

47. A request's part on a load limit that reads the metric: one request and its estimated uncached tokens.
    Recommended: yes.
    A request then adds to a load limit what its send adds, where the pick is the deepest holder.
    A send to a worker that holds less counts more than its booking.

48. The place of a binding's naming of holders: ahead of the load limits, for a held band's request on such a load limit.
    Recommended: yes, with its rows lent to the profile's stages as they are.
    A request that is not held pays nothing new.

49. A decode pool's load limit sizes a request at its whole prompt, and without a `request.` metric, no load limit reads output tokens.
    Recommended: yes.
    Output is counted at a request's end, by a limit.

50. One fact of the request, its estimated uncached tokens, read by a load limit, a match and a rate limit under one rule.
    Recommended: yes, and with no name in a profile's rule.
    `has-room` judges one worker, and the fact is the deepest holder's.

51. A field of a match, `match.uncached_tokens`, with a lookup of the depth over the model's workers.
    Recommended: yes, and built first, with the fact, in a host's own process.
    The cost: every request of a spec that writes it pays that lookup.

52. Every queue order checks that a ticket fits each limit that counts sends.
    Recommended: yes.
    As built, a ticket fits where a turn would stand for it now, and `first-fit` and `best-fit` also set its part against one worker's remaining capacity.

53. The meaning of `best-fit`: the candidate that leaves the least room on the tightest load limit that sizes a request.
    Recommended: define it so, and build it.
    The value is built on one worker: the candidate that leaves the least remaining capacity on the measure goes.

54. The word in the place of `lines`.
    Recommended: the first candidate of [A word for lines](#a-word-for-lines).
    The rename is piece 14 of [Build order](#build-order).

55. A word in the place of `limits`, beside it.
    Recommended: yes, in the same piece, as that section says.
    The kept shed name `admission-limit` stays.

56. A WARN where a spec reads the estimate at a read depth of 256 hashes or fewer.
    Recommended: yes, once at the spec's start, with the depth said in blocks.

    At 256 blocks a long warm prompt reads as nearly whole, and nothing else says so.
    The cost: a spec whose blocks are large reads the WARN too, where 256 of them read deep enough.

57. The admission in three blocks: `rate_limits`, `load_limits` and `scheduler` with its `queues`.
    Recommended: yes, as one marked break of the spec's format.
    The cost: a queue has no default range, and four queues are the most.
    [The target design](design-target-spec.md) since turned both: a queue states one priority, and eight queues are the most.
    The rule of `has-room` writes `capacity_per_worker` too.
    [A scheduler by band](#a-scheduler-by-band) states the block.

58. The meaning of `tenant-fair`: tenants by turns in a ring, each by its earliest ticket, and requests of no tenant as one tenant.
    Recommended: define it so, with a reach of 32 tenants.
    One tenant can still fill its queue, so it needs a size by tenant too.

59. The meaning of `smallest-first`: the smallest candidate of its band, by the size that its admission's load limits read.
    Recommended: define it so, with a second order by size and a reach of 32 tickets.
    It reads no new fact of a request.

## Build order

Each piece lands alone.
The crate comes first, count-only before enforce, and the wire late.
Pieces 8 to 13 are proposed with their sections, pieces 8, 9, 11, 12 and 13 are built in part, and pieces 14 and 15 are built.

1. **The section's shape.**
   On main: pull request #9834.
   The section, a binding's name for it, the fields, their checks and the schema.
   It still refused an admission that is on.
   The block's doc comment and the docs' sentences that placed the block on a binding changed there.

2. **The load limits, count-only.**
   A host that links the library keeps them and counts what an admission would hold.
   An SMG gateway refuses one that is on until piece 3, the standalone service until piece 6.
   Piece 4 brings `enforce`.
   The bench shows what a spec with no admission pays.

3. **The gateway reads.**
   It passes the request's headers to the engine and shows the series, and the engine logs a load limit's turns.
   A holding spec's two refusals come with piece 5.
   An operator can set load limits on live traffic.

4. **Enforce in a host's own process.**
   Tickets, the order, turns, the longest wait, the cap and the close, with the calls above.

5. **The gateway holds.**
   Its routes keep a request on a ticket, answer a refusal and close the step at shutdown.
   The crate's [typed read of a refusal](rate-limit.md#the-answer) names a full hold and a closed step.
   The crate gains `RequestHold`, one request's ticket between two asks.

6. **Under a controller.**
   The three wire words and the protocol number, the controller's order, and the gateway's ask again.

   Built so far: the order, the load limits' feed from a controller's load monitor, and the library's hold on a controller's ticket.
   So are the library's ask again with that ticket, and its own ticket for a first ask with no answer.
   So are the gateway's hold and its ask again.
   The standalone service takes `enforce`, on an `epd` binding too.

7. **A cluster proof.**
   A batch flood beside interactive traffic on a prefill-decode fleet, with the hold and without.
   Then several gateways, with a controller and without.

8. **The scheduler's words.**
   In the crate, behind enforce: the list of queues with a band's queue, its ceiling and its ageing, then the section `tenants`.
   Each lands with its checks, the schema and its bench cells.

   Built so far: `queues`, with a queue's `size` and `timeout_ms`, and the section `tenants`, in the engine that a host runs in its own process and that a controller runs.
   With no controller the gateway's cases hold a band's wait and cap, and under a controller its wait and the cap of the gateway's own tickets.

   The gateway's cases hold a tenant's highest band for a `single` request: alone, where no controller answers, and under a controller that holds.
   One holds it for a pair too, with no controller.
   None reads it for a pair under a controller or for an encode request.

   Built too: a queue's own ceiling, `limit_percent`, in that engine.
   The gateway's cases hold it under `enforce`: one with no controller, and one under a controller.

   Built too: ageing, `starvation_threshold_ms`, in that engine.
   The gateway's cases read a threshold for a `single` request: with no controller, and under a controller over gRPC.
   One reads it for a pair too, with no controller.
   None reads one for a pair under a controller or for an encode request.

   Built too: preemption's rule in that engine, for a host that takes the wait.
   Built too: the gateway's answer, and the controller's frame.
   The gateway's cases hold the 503 of a request and of a pair, and the end of a stream behind its head, each with no controller.
   None runs it under a controller yet.

9. **`first-fit`**, behind the ageing of piece 8.

   Built, in the same engine: a queue's word `order`, with `fifo`, `first-fit`, `best-fit`, `smallest-first` and `tenant-fair`.
   The gateway's cases read the word for a `single` request: `fifo`, `first-fit`, `best-fit` and `tenant-fair` with no controller, and `first-fit`, `best-fit` and `tenant-fair` under a controller over gRPC.
   Three read it for a pair too, with no controller: `first-fit`, `best-fit` and `tenant-fair`.
   None reads it for a pair under a controller or for an encode request.

10. **The flags' road**, row by row as each is decided.
    A row's first step lands in the gateway with the piece that reads its word.

11. **The estimate and its match.**
    The fact, the field `match.uncached_tokens` and its lookup of the depth, in a host's own process.

    Built so far: the fact, the field and its lookup of the depth in the model's index of cache events, for a binding of any plan.
    So is the WARN of a read depth of 256 hashes or fewer.
    A pair's lookup reads its prefill list, and its decode decided again states the count that the pair's first call took.
    An encode request's lookup reads the prefill list of its three lists, with an item or with none, and its decode decided again states its first call's count too.

    The field stands beside an `enforce` admission that states a load limit: a ticket keeps the depth its request's lookup read, and the call at its turn matches by it.
    It stands beside `override: allowed` too: for a request that names its profile, the lookup of its binding takes the call's one estimate, and the placing states that count.
    A controller takes it on `single`, `pd-pair` and `epd` bindings, by piece 13.

12. **A load limit's new metric**, with a request's part by the estimate and its bench cells.
    A held band's request takes its step inside its binding's naming.
    `first-fit` then reads that size, where piece 9 has it.

    Built so far, in a host's own process: the metric on a load limit of the `single` role, and of both roles of a pair or an encode request.
    The WARN of a read depth of 256 hashes or fewer is said for such a load limit too, the decodes' apart: it reads no estimate.
    The two sides' cases are the crate's own, but for four gateway cases on a pair's prefill side.
    Built too: an encode request's statement in a band that its admission does not hold, and under no admission: its prefill's send counts what that worker leaves.

13. **Both under a controller**, whose frame already carries the prompt's tokens and its block hashes.

    Built so far: the metric on a load limit of the `single`, `prefill` and `decode` roles, with a request's part at its estimate by the controller's own index of cache events.
    The cases are the controller's own, over frames that hash tokens, and one of the gateway's: a generation over gRPC, under `count-only`.

    Built too: the match on `single`, `pd-pair` and `epd` bindings, beside `override: allowed` too, by the same index over the controller's own list (and over the prefill list for pairs and encode requests, whose later decode reuses the first call's count).
    No frame carries an estimate: the controller takes it where it decides a request's frame.
    A held request's ticket keeps that count, and the ask at its turn matches by it.
    Gateway cases run the match under a controller over gRPC on a `single` binding, beside `override: allowed` too.

    A frame is made where no estimate is taken: its key and its ring places are read off the binding that its whole prompt finds.
    If two such bindings read different key sources through their sessions rules, the controller refuses the later binding at `bindings[N].sessions`.
    It also refuses profiles that read the ring by different rules or where only one reads a ring.

    A prompt over a binding's `max` can find no binding where its frame is made, unless a later binding takes every request left.
    Such a frame states no key and no ring place.
    The controller refuses `view.routing_key` there, or `bindings[N].sessions` if the rule supplies the key.
    It also refuses a profile that reads a ring on that binding.

    A frame that hashes text matches no block of that index.
    With `view.block_size` unset, a gateway hashes by the size its controller told last, or 16 tokens where it told none; an explicit `view.block_size` wins.
    Where a model's workers publish another size, no block of a frame matches the controller's index.
    Under an explicit `view.block_size`, the leader warns once per model whose recorded size differs, with both sizes.
    A request that its gateway decides by itself is matched by its whole prompt, and can take another binding there than at its controller.
    So is a frame that names its worker, and one that is decided over no list.

14. **The two new words**: one piece, a marked break of main, and no word of the wire.

    Built: the keys `load_limits` and `rate_limits`, with the series, their labels and the public names.

15. **The three blocks**: one piece, a marked break of the spec's format, and no word of the wire.

    Built: the block `scheduler` with `mode`, `retry_after_s`, the cap `size` and the list `queues`, the `limit` for one worker, and an admission that is on where a binding names it.
    A spec that writes one of the six old words is refused for one release, in a text that names its new place.
    No series, no label and no name of the engine turned.

    Built behind it, by a piece of its own: the rule of `has-room` writes `capacity_per_worker`, and refuses `capacity` for one release in a text that names the new word.

## Out of scope

- Pausing a request at its worker and resuming it.
  Eviction is a queue's `can_preempt` and `preemptible`; the spec has no `admission.eviction` field.

- A rate limit in a spec.
  [A note](#where-a-rate-limit-fits) says where it fits.
  Its design is a page of its own, and the gateway's own limiter stays.

- An order among queues other than strict with ageing.

- A second pool for a request that its first has no capacity for, and a share of an idle pool lent to another kind of request.
  [Two labelled pools](#two-labelled-pools) says what a later page must lift.

- A whole-request deadline by class, and the timers of a held stream.
  They are the gateway's.

- `Engine::decide`, the call of a host that writes its own rows: it issues no ticket.
