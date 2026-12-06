# The admission step: a design

**Status: the admission step is built, and so are four of the six parts proposed beyond it, whole or in part: [Build order](#build-order) says how far.**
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
The plugin contract said a band is 0 without the gateway's priority scheduler: a gateway states one without it, and the contract now says 0 where the host states none.

[Decision 6](design-decisions.md#decision-6-a-gateway-under-a-controller-that-gets-no-answer-in-time) of that design lets a gateway decide by itself when its controller is late: here that gateway places no request of a held band.

**Six parts of this page are proposed, and one is a note.**
[A scheduler by band](#a-scheduler-by-band) gives an admission the words of the gateway's own priority scheduler: that it gets them is settled, and each word is a decision.
[The order inside a band](#the-order-inside-a-band) proposes one word more, and one criterion of fit for every order.
[The road for the gateway's flags](#the-road-for-the-gateways-flags) proposes how a spec takes over the gateway's own admission.

[A request's size](#a-requests-size) proposes a term by which a load limit sizes a request at the tokens its worker must compute.
[One fact, three readers](#one-fact-three-readers) makes that estimate a fact of the request, which a match can read.
[Two labelled pools](#two-labelled-pools) notes what a spec states of two pools today, and [A word for lines](#a-word-for-lines) says why a spec writes `load_limits` and `rate_limits`.

Built: both words, the fact, its match, a `single` load limit's term, a band's own queue and reserve, and a tenant's highest band, as far as [Build order](#build-order) says.
No build has the rest, and this page removes, renames and changes no flag.

## What the step does

1. A spec lists its admissions by name, and a binding names one: [The spec](#the-spec).
   An admission that is on names the priority bands it may hold and the load limits of its pools.
   A load limit compares how busy one pool of workers is with that pool's ceiling.

2. A request outside those bands never meets the step.
   It is placed or shed as today.

3. A request in a held band is placed at once while it fits under every load limit and no ticket waits ahead of it.
   It fits a load limit that is under its ceiling and stays at or under it with the request added: [Fitting](#a-requests-part-fitting-and-a-booking) gives one exception.

4. Otherwise the decision answers a queue ticket.
   The host keeps the request and sends its client nothing.

5. The engine keeps the tickets in order: the higher band first, then the earlier arrival, which is first in, first out inside a band.

6. When the pools have room again, the first ticket gets its turn.
   Its host asks the engine again, and the request is placed like any other.

7. A ticket that waits past its longest wait is refused.
   So is a new request that would take a ticket once the hold is full.

8. A shutdown ends every wait at once: the host refuses each request it still holds.

```mermaid
flowchart TD
    A[A request reaches its binding] --> B{Is its admission on, and the band held?}
    B -- no --> P[The profile places it, as today]
    B -- yes --> C{Does it fit, with no load limit crossed and no ticket ahead?}
    C -- yes --> P
    C -- no --> D{Do queue_size tickets wait?}
    D -- yes --> F[Refused: the hold is full]
    D -- no --> T[A queue ticket: the host keeps the request]
    T --> U{Does its turn come before queue_timeout_ms?}
    U -- yes --> P
    U -- no --> W[Refused: it waited too long]
```

## What exists today

| Part | On main | Missing |
|---|---|---|
| The third answer | `Decision::Queue` carries a ticket and its longest wait. The engine over worker lists issues one, keeps the order and gives each its turn. An SMG gateway holds the request meanwhile. | Nothing more. |
| The wire | A decision carries a queue ticket, an ask its request's ticket, and `Released` gives one up. A controller tells each turn. The library's call holds on that ticket. | Nothing more. |
| The spec's block | The `admissions` section lists each admission with its load limits, and a binding names one. `count-only` runs in every kind of host. `enforce` runs in a host that holds requests. | Nothing more. |
| The class | A request states a priority band, and `match.priority` reads it. The standalone service states bands. The SMG gateway states one, with its priority scheduler on or off. | Nothing more. |
| Pressure | A worker's load report, named signals, a report's longest age and the worker's overload state. `has-room` judges one worker. A controller's regime frame sums a model's workers for autoscalers. | The reports' feed in a host that does not spawn the engine's task. |
| The count of sends | A profile's tally of sends: what the host sent a worker since that worker's last report. A load limit's `sent.requests` and `sent.tokens` read it, each send at its whole prompt. | Nothing more. |
| A send at the prompt left to prefill | A load limit of the `single` side reads `sent.uncached_tokens` in a host's own process: [A request's size](#a-requests-size). | That term on a pair's sides, and under a controller. |
| Count-only | A `shadow` profile decides beside the live one and is only counted. `count-only` judges and counts a request and holds none. A gateway and the standalone service show the counts. | Nothing more. |
| The gateway's own holds | The priority scheduler, the prefill admission and the request queue. Each gateway runs its own. [The SMG gateway](#the-smg-gateway) keeps the rule for which one holds under the engine. | Nothing more. |

## The class

**The host states the band, and the admission names the bands it holds.**
A request's class is its priority band: a signed number its host states with the request.
The engine reads no header for it.

- A request that states no band is in band 0.
  The contract names four bands: 200, 100, 0 and -100.

- An admission's `priority` is a closed range of bands, read as `match.priority` is.
  By default it is every band below 0, which the contract calls sheddable.

- So the default never holds a request that states no band.
  A caller's mark can put its own request into the hold, and nothing more.

- A range that takes band 0 holds unmarked requests too.
  A caller then leaves the hold by stating a higher band, as far as its host lets it.
  A spec's `tenants` bounds that band by tenant too: [A scheduler by band](#a-scheduler-by-band).

Two places for the class were weighed:

| Place | What it needs | Verdict |
|---|---|---|
| (a) The match: a binding of its own for the class, by `match.priority`. | A pair's match takes a band in a host's own process and through the standalone service. A binding that names an admission would hold every request it takes. | Not the class's place. |
| (b) The admission names its bands. | Nothing new in the match. The default holds no unmarked request, and the range is written once. | Recommended. |

**What `match.priority` is for beside them.**
A match chooses a request's binding, and so its profile and its admission: the admission's range then says which bands of those requests may wait.
So a held request is one whose binding names the admission and whose band is in its range.
A binding that takes one class by a header can name an admission that its neighbour does not.
[The SMG gateway](#the-smg-gateway) says how that gateway states a band.

## A request's size

**One new term, by which a load limit sizes a request at the tokens that its worker must compute.**
Built: the term on a load limit of the `single` side in a host's own process, as far as [Build order](#build-order) says.
Proposed and not built: a pair's sides, an encode request's part and a controller.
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
Those two terms count each send at its whole prompt too, under any profile.
So a turn of 95,000 cached tokens and 5,000 new ones weighs 100,000 on such a load limit, held or sent.

A profile whose `prefix-affinity` says `spill.uncached_credit: true` keeps a second count of the same sends.
There a send to a holder counts the prompt left to prefill, and that profile's stages read it.

**A term of a load limit, `sent.uncached_tokens`.**
A load limit of the `single` side reads it in a host's own process: [Build order](#build-order), piece 12.
A pair's sides and a controller are still to come: every other load limit refuses the name.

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
  On the new term it holds where the pick is the deepest holder.
  Where the pick holds less, the send counts more than the booking: [A send against its booking](#the-load-limits).

- A load limit that reads `sent.tokens` stays whole at both ends.
  No spec that main takes changes.

- The term is a load limit's alone: a stage's rule that writes it is refused, by the name as written.
  A profile reads the prompt left to prefill under `sent.tokens` where it writes the credit.
  So it is the one name of a load limit that `has-room` does not take.

- The engine keeps the term's count apart, under the count's three settings, the floor among them.
  A profile that credits keeps a count of its own: the two differ on a request of text, so no load limit reads a profile's.

- A profile that names no holders states no holding.
  Its sends count whole on either term, and its requests are sized whole.

**Within the read depth, the estimate is a lower bound of the work at the pick.**
The deepest holder need not be the pick: a load scorer, the spill rule or the KV gate can choose another worker.
The send then counts by what the picked worker holds.
Past the read depth the estimate reads high instead: what lies deeper counts as uncached.
The request's end is counted by its worker's own numbers, which [a limit](rate-limit.md) reads.

**Where the estimate is taken, and how deep it reads.**
Built, for a match in a host's own process: the model's index of cache events alone.
Built, for a load limit of the `single` side there: each road of a host's own process, below.
No match takes an estimate from a tree or from the record of sent prefixes, and no build takes one under a controller.

| Road | Who takes it, and from what | Its unit, turned into tokens | How deep it reads |
|---|---|---|---|
| A gateway on gRPC, in its own process | The gateway's engine: the model's index of cache events where it holds a block, else the token tree that the gateway lends. | Whole blocks times the block size, or the tree's tokens. | The index: the request's block hashes. A tree: its host's own bound. |
| A gateway on HTTP, in its own process | The gateway's engine: the string tree that the gateway lends, or the engine's record of sent prefixes. | UTF-8 bytes, at four a token: an estimate twice. | The record: the request's hashes. A tree: its host's own bound. |
| A gateway under a controller | The controller, from the ask's frame: the prompt's tokens and its block hashes, against its own index and record. | Whole blocks. | The hashes that a frame carries. |
| A host that links the library | Its own engine, from what the host lends, else the engine's record of sent prefixes. | As the source gives it. | As the source reads. |

- **The read depth.**
  A request carries `view.max_block_hashes` block hashes: 256 by default, and 8,190 at most.
  No hashed source matches deeper, so what lies past that depth counts as uncached.

- At a block of 16 tokens the default reads 4,096 tokens deep.
  The turn above then reads as 4,096 tokens held of 100,000, and is sized at 95,904.

- Past the depth the estimate overstates the uncached part.
  That is the safe side for a load limit, which holds the request longer than it must.
  It is the wrong side for a match: [One fact, three readers](#one-fact-three-readers).

- A spec that sizes long warm prompts raises the depth.
  At the bound a block of 16 tokens reads 131,040 tokens deep, and a larger block reads deeper.

- A spec that reads the estimate at a depth of 256 hashes or fewer, written or left to the default, gets one WARN at its start.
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

**Where no estimate is to be had, the size is the whole prompt.**

- A request that the record names no worker for, among those its binding can send it to.

- A request sent on with its body unread, and a call that states no prompt.

- A profile that reads no holders: nothing is named for its requests.

- A request that its decision declines ahead of its rows: a wire it does not state, or a demand that no worker meets.

- A ticket that a load limit of another term issued, where a later spec's load limit reads this term at its turn.

**When it is taken.**
A decision charges its limits first.
On a load limit of `sent.requests` or `sent.tokens` it judges its load limits next, and names the request's holders behind them.

- On a load limit that reads the new term, a held band's request takes its step inside that naming.
  The step stands where the decision is handed its named rows, ahead of every stage.

- The binding is known there, so the naming is its profile's own: by that profile's words, among the workers of the binding.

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

- A decode pool's load limit sizes a request at one request and its whole prompt: the context that a decode worker holds.
  A decode's send counts whole under the credit's rule.

- No load limit reads output tokens.
  Nobody knows an answer's length at a decision, and the request's own bound, `request.max_output_tokens`, would hold a pool idle.

- Output is counted at a request's end, where a limit reads it.

- **A pair.**
  The estimate is its prefill side's, from the naming of the prefills alone.
  Its decode sizes whole, in the first call and in a later one.

**Two roads to the size were weighed.**

| Road | What it needs | Verdict |
|---|---|---|
| (a) A new term of a load limit, `sent.uncached_tokens`, beside `sent.tokens`. | One new word. No spec that main takes changes. | Recommended. |
| (b) A load limit's `sent.tokens` follows its profile's credit. | No new word. A marked break for specs that main takes, and a load limit's meaning hangs on a word of a profile. | Not recommended. |

**What is new**, each row the maintainer's to grant:

| # | What is new | Recommended |
|---|---|---|
| 1 | A term of a load limit, `sent.uncached_tokens`: a send counts at the prompt left to prefill. A stage's rule refuses the term. | Yes: decision 46. |
| 2 | A request's part on such a load limit: one request and its estimated uncached tokens. | Yes: decision 47. |
| 3 | The place of a binding's naming of holders: ahead of the load limits, for a held band's request on such a load limit. | Yes: decision 48. |
| 4 | A fact of the request that the engine takes itself: its estimated uncached tokens. No rule of a profile reads it. | Yes: decision 50. |
| 5 | A field of a match, `match.uncached_tokens`: a range from `min` to `max`. | Yes, and built first: decision 51. |
| 6 | One criterion of fit for every order, and a meaning for `best-fit`. | Yes, defined and not built yet: decisions 52 and 53. |
| 7 | Two words of a spec in the place of two: [A word for lines](#a-word-for-lines). | Yes, in one piece: decisions 54 and 55. |
| 8 | One WARN at a spec's start, where it reads the estimate at a depth of 256 hashes or fewer, written or left to the default. | Yes: decision 56. |
| 9 | No flag, no series, no field of the wire and no protocol number. The size and the match change no spec that main takes. | |

## The load limits

**A load limit compares a sum over one pool's workers with that pool's ceiling.**
It is the rule of the filter [`has-room`](route-by-load.md#keep-workers-from-overfilling), read over a pool in the place of one worker.
An admission lists one to four load limits.
Each names a pool, a sum of named values (`used`) and one worker's `capacity`.

### The values and the pool

- **Which values.**
  The names are `has-room`'s: the `load.` fields of a report, `sent.requests`, `sent.tokens` and a declared `signal.<name>`.
  `candidate.in_flight` is left out: it moves at each request's end, where no load limit is restated.
  There is no second vocabulary.

- **Which pool.**
  A pool is the workers of one side of a plan, for one model.
  The plan is the one that the admission's bindings state.
  A pair has two.
  Write a load limit for the prefill pool's queue or work, and one for the decode pool's KV usage.

### Encode requests and the encoders' pool

- **Under `epd`.**
  A load limit names `prefill` or `decode` and reads that pool, as a pair's does.
  A load limit may name `encode` too, and reads the encoders' pool.
  An admission holds requests there as under a pair's plan, in a host's own process and in the standalone service.

- **An encode request.**
  It is judged as its pair is: once, at its call's first decision, with an item or with none.
  Its part is its prefill's send.
  No tally takes an encoder's send, so an item adds nothing.

- **An encode request with an item, under a `single` or `pd-pair` binding.**
  The engine declines it under `binding`.
  Its binding's admission is asked first: rate limits charge it, `count-only` load limits count it, and no hold takes it.
  A limit under `enforce` with no room sheds it under `admission-limit` instead.

- **An encode request under a hold.**
  A held request has no decision: no encoder works ahead of its turn.
  One that passes books its part as its pair does.
  The booking stands while its encoders work: no clock ends it, only its prefill's send or its host's release.

- **Given up at an encoder.**
  The request's booking ends, and the ask that its call makes again books no part.
  So its part stands on no load limit until its prefill's send.

- **The encoders' load limit.**
  A load limit of the `encode` side reads what the encoders report, and only gates.
  Its sum names no `sent.` term, and no request books a part on it.
  Every request of the held bands reads it, with an item or with none.

- **Who staffs it.**
  It counts the encoders that a request's host lends with its pair's lists.
  Until a request lends them it counts no worker, and closes nothing.
  An SMG gateway and the standalone service lend them only with a request that states an item.

- **Between two lists of the encoders it closes nothing either**, until the next such request.
  A request with no item passes by its pair's load limits alone through those stretches: the load limit guards nothing there.

- **Under a model with no encoder it closes nothing.**
  A request with no item is judged by its pair's load limits: it needs no encoder.
  One with an item passes, and its decision finds it no encoder.

### The sums and the workers that count

- **The sums.**
  A load limit's *use* is `used` summed over the pool's workers.
  Its *ceiling* is `(1 - headroom) * capacity`, summed the same way.

- **A signal in a load limit.**
  A `signal.<name>` term reads each worker's value, which lands with its report.
  It is fresh by its signal's own `max_age_ms`, not by the view's.
  As a `capacity`, a worker's own value takes the number's place.
  At zero or less, that worker is left out.

- **Which workers.**
  A load limit counts the workers a decision takes before its overload veto: ready, with no open breaker and no liveness veto.
  Of these it counts the ones with a fresh value of every name it reads.
  `view.max_report_age_ms` says what fresh is.

- **Under labels.**
  Where the admission's bindings list `match.labels`, a pool is the workers of its side that carry every label.
  No report and no send of another worker moves a load limit.
  A worker whose labels change joins or leaves the pool as one that registers or leaves does.

### How a send counts and leaves

- **The engine's own sends.**
  A `sent.` term reads that side's tally of sends: what this host sent a worker that no report states yet.
  The tally takes every send a profile hears of, whichever profile decided it.
  So a load limit counts a request from its send on.

- **A send leaves a load limit at its request's end**, where its host tells that end.
  The load limit reads the tally less the ended sends, from its worker's next restate on: a second at most.
  `has-room` and a profile's other stages read the tally whole, and keep their answers.

- **Where an end takes nothing**, a send counts until a report states the work, or to its time limit.
  That holds for a host that tells no end, and under `sent_ttl_ms`.

- **An end takes a send only from a tally that counted it.**
  Under a controller a request can end with no dispatch told, and a tally that counts a send at its dispatch holds none of that request.

- **A place that holds no lease states its send, and no end.**
  [Cost](#cost) says which place holds none.
  Its send counts until a report states the work.
  An SMG gateway tells the end of each request that holds a lease, where its load guard goes.

- **A gateway under a controller reads no worker's load.**
  There a send whose end takes nothing stays on its load limit until `sent_ttl_ms`, where the profile sets one, or its worker's next membership change.
  So its own load limit reads high by each such send it counted.

- **A send that a report crosses can count on past its end**, and the load limit reads high until its worker's next report.
  One is decided ahead of the report's sample and sent behind it.
  The other is sent behind it and ends ahead of the report's first read.

### Sends across a push

- **A push that changes a tally's `sent_report_delay_ms` keeps a load limit's earlier sends.**
  Where both specs state a load limit and neither tally has a time limit, the tally goes on in place.
  The load limit reads each earlier send there by the next delay, until that send ends.

- **So does a push that changes the delay beside a second load limit's tally.**
  Another load limit keeps the old settings on that tally, or two load limits take two new delays and the push leaves one tally behind.

- **One load limit then keeps the tally, and the other takes a copy of it** where no other tally is left: each send that stands, and each that ended.

- **The copy is told each later send and each end.**
  The old tally hands on those that a request still decided under the spec before tells it, so the load limit reads on across the push.

- **A raised delay finds sends already let go.**
  Each read ahead of the push let sends go by the old delay, and a decision still running under the spec before still does.
  The tally that goes on keeps none of them, and neither does a copy.

- **The load limit reads low by those sends**, and under `enforce` it can pass its ceiling by as many.
  They were made between a report's sample less the new delay and that sample less the old one.

- **The low read lasts until they end**, or to a report sampled at least the difference in delays later.
  A lowered delay opens nothing.

- **A push can leave two tallies with no time limit behind.**
  The load limit's tally then goes on with the one that the load limit read.

- **A load limit that cannot keep the tally it read goes on with the first one left**, in the order of the spec before.
  That may be another profile's, and the old delay is then that tally's.

- **Where another tally keeps the old settings and no load limit reads it**, the load limit's tally still goes on in place.
  The push then builds every profile that reads the other tally anew, though nothing of it changed.

- **Those profiles' stages lose what they hold**, and read a copy of the earlier sends whole.
  A load limit that a later push states on that copy reads low by each of those sends, until it ends or to its worker's next report.

- **Five stock stages hold something of their own.**
  `bucket` loses its split of sizes and its bookings, `round-robin` its turns among the workers that pass, and `warmup-slice` its counts.
  `resident-work` loses its own count of sends, and `consistent-hash` forgets which workers left a moment ago.

- **Each learns again as requests come.**
  `bucket` learns its sizes again within one `adjust_interval_s`, and `resident-work` reads a worker low until that worker's next report.
  Who holds a prompt, the record of sent prompts and the session pins are the engine's, and stand.

- **A push can still start a load limit with no send.**
  The spec before stated no load limit: a first load limit, or a load limit stated again behind a spec with none.
  Or the push lifts the tally's `sent_ttl_ms`.

- **A load limit that a push states anew beside load limits that stood** reads a tally that stood, with its sends.
  It is new under another admission's name, on another pool, or with its first `sent.` term.

- **Such a load limit can start with no send too.**
  It does where no tally of the spec before stands under its `sent_ttl_ms` and `sent_report_delay_ms`, and the push leaves none with no time limit behind.
  A profile's second count, under `spill.uncached_credit`, is no such tally.

- **Such a load limit reads low by each send made ahead of the push**, until that send ends or to its worker's next report.
  That report is sampled at least `sent_report_delay_ms` behind the oldest of them.
  Until then an `enforce` load limit can admit up to its ceiling beside them.

- **Nobody knows which of those sends ended**: no end is told under no load limit or a time limit, and none reaches the load limit's copy.
  Kept, a send whose end was missed would count until a report, or for good with none.
  The low read ends with each send.

- **From that report on**, each earlier send that it does not state counts again, past its own end, until a later report states it.

- **A send decided ahead of such a push and sent behind it** reads as ended from its send on, where it holds a lease.
  With no lease it counts from its send until a report states the work.

- **The count that `sent.uncached_tokens` reads goes on across a push under its own settings alone**: its floor, its delay and its time limit.
  It credits a send's remainder, so no tally of whole sends goes on in its place.

- **At any other push that term starts with no send**, under no time limit.
  The items above on a load limit that starts so hold for it.

- **Under `sent_ttl_ms` a push leaves a load limit's sends as they stand.**
  Such a tally takes no end, and reads none of its sends as ended at a push.
  A send told across the end of a push that changes its settings misses it.

- **Under `sent_ttl_ms` the term reads a copy at a push that leaves no count under its settings.**
  Each send stands there at the size that the fullest tally gave it, to the time limit.
  That is its whole prompt where that tally counts whole: the term then reads high.

- **Two rarer sends count on too.**
  One is decided ahead of a membership change that names its worker and sent behind it: a leave and return, or a resize.
  The other is told across the end of a push that states the first load limit and keeps the tally's settings.

- **Each of those two stands** until its worker's next report, or its next membership change.
  A send is told across a push's end where its request is still decided under the spec before, from the push's last step on.

### Picks kept from a profile

- **A pick kept from its profile.**
  A sessions rule that says `rule_placed: untold` keeps its picks from every profile's tally.
  Where an admission with a load limit is on, the admissions count such a pick's send in a tally of their own.
  A load limit reads the two as one sum.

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

### A request's part, fitting and a booking

- **A request's part.**
  A request adds to a load limit what its send adds to the load limit's `sent.` terms: one request, and its prompt's tokens.
  [A request's size](#a-requests-size) proposes a term on which both are the prompt left to prefill.

- **Fitting.**
  A request *fits* a load limit that stands under its ceiling and stays at or under it with that part.
  A part over the whole ceiling fits a load limit at or under its `reopen` mark, and under its ceiling.

- **Several load limits.**
  A request fits where it fits every load limit of its admission, each by its own size.
  No load limit's room pays for another's: a request that one load limit cannot take waits.
  A load limit that only gates takes no part: it is open or crossed.

- **A booking.**
  A request of a held band that passes, or takes its turn, books its part on every load limit at once.
  It ends when its send enters the tally, or when the request is given up.
  On a pair's decode load limit it ends at the decode's send.

- **A send against its booking**, as built on a `single` load limit.
  On a load limit that reads the new term a send counts at its tokens less what its worker holds.
  So it can count more than the part that was booked, and never more than the whole prompt.

- **A decode call that sends to nobody.**
  A pair may ask for its decode in a later call.
  Where that call can send to none of its picks, a host's own engine books the pair's part on the decode load limit again.
  No room is tested: the request passed once.

- **Under a controller that return is not built yet.**
  A decode call that sends to nobody books no part again there.

- **A load limit that only gates.**
  A load limit with no `sent.` term, as one on KV usage, opens and closes and sizes nothing.
  An admission needs at least one load limit with a `sent.` term.

### How the gate closes and opens

**No guess with a time to live.**
A hold that books each release for a fixed time guesses.
Too short a time lets a burst through an open gate, and too long a time wastes room.
The tally counts a send until a report sampled at or after it states the work.
`sent_ttl_ms` stays a far bound.

**Stale or missing reports close the gate, for the held bands alone.**
A worker with no fresh value leaves both sums.
A pool with no such worker has no room, so the held bands wait, up to their longest wait.
The filter `has-room` is soft there and lets every worker stand: a load limit is not.
No other request reads a load limit.

**A lower mark opens the gate again.**
A load limit is *crossed* from the moment its use reaches its ceiling.
It clears when its use is at or under its `reopen` mark: `reopen` times the ceiling.
An empty pool's crossing ends with its first counted worker instead: the load limit is then read against its ceiling.
No ticket gets a turn under a crossed load limit.

A lower mark needs no clock.
A window of seconds would read one sample under a ten-second poll and a hundred under a stream.
One spec would then act differently by host.

### Who computes a load limit

**Who computes it, and when.**
The engine keeps each load limit's use and ceiling for an admission and a model.
It restates them at four events: a load report lands, a send is counted, a worker joins or leaves, and a report grows stale.
A report restates its own worker's part alone.
A request judged while a restate writes reads the use and the ceiling that stood ahead of it, never one of each.

Time has no event, so the engine's upkeep finds the stale reports.
It runs once a second, and a gate can close that much late.
A turn can come that much late too: an end restates nothing, and the pass finds the room it freed.
Of the four events, only a send's count is on a request's road, for a request of any band.
For each pool its worker stands in, it adds the request and its tokens to the worker's sums and to the pool's, behind one lookup of the worker.

A request's end is none of the four: it restates nothing.
It adds the request's part to its worker's ended sends in the tally, behind one lookup of the worker's row.
Each restate of that worker reads the tally less them, and the first read of its next report starts them anew.

A request of a held band reads its model's latched flag first: whether some load limit is crossed or a ticket waits.
Only with the gate open does it read each load limit's room: one number a load limit, four at most.
A request that finds a load limit at its ceiling there does not fit it, and it sets the flag for the next.
No request walks a pool, and a request outside the held bands reads nothing.

### What a load limit is not

**A load limit is no second count of the regime frame.**
A controller already sums each model's workers for autoscalers: by zone, over every role, once a tick.
A load limit reads one side's pool, by the names its spec picks, at each event and in any host.
It starts from the workers that frame counts.

**"No threshold in a spec" stands.**
That rule is the overload block's.
A worker's registration states its overload thresholds, and one monitor judges each worker once for every binding.
A load limit is a spec's word about a pool, as the rule of `has-room` already is in a profile.
The step reads no overload verdict and changes none.

## The spec

A spec lists its admissions at the top, by name, as it lists its profiles.
A binding names one: `admission: NAME`.
A name is written as a signal's name is, and a spec lists at most 16.
An admission's fields:

| Field | Meaning | Bounds | Default |
|---|---|---|---|
| `enabled` | The switch that main reserves. | | `false` |
| `mode` | `count-only` judges and counts. `enforce` also holds. | The two words. | `count-only` |
| `priority` | The bands the admission may hold: `min` and `max`, both inclusive. | `min` at or under `max`. | `{ max: -1 }` |
| `load_limits` | The load limits. With none, the admission holds no request. | At most 4. | None |
| `load_limits[].pool` | The side whose pool the load limit reads. | A side of the plan of each binding that names the admission. | The one side of `single` |
| `load_limits[].used` | Named values and their coefficients, as in `has-room`, and one name of a load limit's own: `sent.uncached_tokens`. | No `request.` or `candidate.` name. No zero coefficient, and none under zero on a `sent.` term. | Required |
| `load_limits[].capacity` | One worker's capacity: a number, or `signal.<name>`. | Above zero. | Required |
| `load_limits[].headroom` | The share of the capacity kept free. | 0 to under 1. | 0 |
| `load_limits[].reopen` | The share of the ceiling at which a crossed load limit clears. | Above 0, at most 1. | 0.9 |
| `queue_timeout_ms` | The longest a ticket waits, from its issue, where its band's entry states no other. | 1 to 3599999. | Required with a load limit |
| `queue_size` | The most tickets the admission holds in one host. | 1 to 65535. | Required with a load limit |
| `retry_after_s` | The range a refusal's retry hint is drawn from: `min` and `max`. | 1 to 65535 seconds, `min` at or under `max`. | Required with a load limit |
| `bands` | Entries, each a range of bands with a cap and a longest wait of its own. [A scheduler by band](#a-scheduler-by-band) lists an entry's words. | At most 4. | None |
| `share` | The part of a load limit's room one host may use, where several hosts decide alone. Under `count-only` a value below 1 keeps a pass booked until its send. | Above 0, at most 1. | 1 |
| `rate_limits` | The limits, each a budget for a minute. [The rate limit](rate-limit.md#the-spec) lists a limit's words. | At most 4. | None |

**An admission states `load_limits`, `rate_limits` or both.**
With no load limit it holds no request, and the hold's words stay out: `mode` and `priority` at their defaults, `queue_timeout_ms`, `queue_size` and `retry_after_s` unwritten, and `bands` with no entry.
A limit of an admission that is on counts under `count-only` and refuses under `enforce`, and [the rate limit](rate-limit.md) says where.

**A binding's `admission` takes a name of that section.**
The form main reserves is still read.
`admission: { enabled: false }` names no admission, and so does the key with nothing under it.
`admission: { enabled: true }` stays refused, and the refusal names the new form.
So no spec that validates today is refused.

The validator refuses a field out of its bounds by the field's path.
It also refuses these:

| Path | What is refused |
|---|---|
| `admissions.NAME.mode` | `enforce` under a host whose catalog does not say that it holds requests. |
| `admissions.NAME.enabled` | `true` with a load limit, under a host that states no band: every request there is in band 0. |
| `admissions.NAME.load_limits` | Load limits of which none names a `sent.` term. |
| `admissions.NAME`'s `queue_timeout_ms`, `queue_size`, `retry_after_s`, `bands`, `mode`, `priority` | A hold's word with no load limit: the first three where written, `bands` where it lists an entry, the last two where not at their default. |
| `admissions.NAME` | An admission that is on with no load limit and no rate limit. |
| `admissions.NAME.rate_limits` | A fifth limit, and a limit of an admission that is on in a build that counts none: one without the `in-process` feature. |
| `admissions.NAME.rate_limits[N]` | A limit that states no amount. |
| `admissions.NAME.rate_limits[N].by` | `tenant` in an admission that is on, under a host that states no tenant. |
| `admissions.NAME.rate_limits[N].mode` | `enforce` in an admission that is on, where an amount times `share` is under 1: the limit would refuse every request. |
| `view.max_report_age_ms`, `signals.NAME.max_age_ms` | Left unset while a load limit reads a `load.` name, or that signal. |
| `bindings[N].admission` | A name that the spec does not list. |
| `bindings[N].admission` | A load limit's side that the binding's plan does not have, and a pair's load limit that names none. |
| `admissions.NAME.load_limits[N].used` | A `sent.` term in a load limit of the `encode` side, in an admission that is on: no tally takes an encoder's send. |
| `bindings[N].admission`, the later binding's | A word of the three below that two bindings state apart. |

**One name is one hold, and its bindings agree.**
An admission keeps one cap in a host, and one order and its load limits' sums for each model.
A load limit's pool is checked for each binding that names the admission.
Main holds the bindings that can take one pair's request to one plan, and under `pd-pair` to one `overload` block.
An admission adds three words of that kind, over the bindings that can take one model's requests:

- Those of one plan name one admission among them: each names it, or names none.
  Two names would keep two orders over one pool.

- The bindings of one admission that take one model's requests state the same `match.labels`: they read the same workers.

- The rule of one admission stands beside labels.
  Two label sets of one model may share a worker, and the engine keeps one admission for a model's list.

- Their profiles of one side keep one tally of sends: the same `sent_ttl_ms` and `sent_report_delay_ms`.

More notes:

- An admission with `enabled: false` is checked for shape and does nothing.
  So is one that no binding names.

- An admission with no load limit keeps no order: a binding that names it counts as naming none in the three words above.

- A load limit with a `sent.` term makes the profiles of its side keep their tally of sends, as a `least-cost` with such a term does.

- The hold is the admission's.
  It stands for a canary's requests and for a request that names its profile.
  No request names an admission.

A host that links the library runs the two specs below, and so do an SMG gateway and the standalone service.
Every number in them is an example.
Each needs a host that states bands and says that it holds requests.

**One pool.**

```yaml
apiVersion: smg.policy/v1
view:
  max_report_age_ms: 15000
profiles:
  default:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
admissions:
  batch:
    enabled: true
    mode: enforce
    load_limits:
      - used: { load.queued: 1, sent.requests: 1 }
        capacity: 4
    queue_timeout_ms: 60000
    queue_size: 500
    retry_after_s: { min: 10, max: 30 }
bindings:
  - match: { model: "*" }
    profile: default
    admission: batch
```

Here a request in a band below 0 waits while the pool holds four queued requests a worker, the engine's own sends counted.
Every other request is placed as before.

**A prefill-decode pair that holds its low band.**

```yaml
apiVersion: smg.policy/v1
view:
  max_report_age_ms: 15000
profiles:
  prefill:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
  decode:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
admissions:
  low_band:
    enabled: true
    mode: enforce
    priority: { max: -1 }
    load_limits:
      - pool: prefill
        used: { load.waiting_uncached_tokens: 1, sent.tokens: 1 }
        capacity: 200000
      - pool: decode
        used: { load.active_kv_permille: 1 }
        capacity: 750
        reopen: 0.95
    queue_timeout_ms: 120000
    queue_size: 1000
    retry_after_s: { min: 20, max: 60 }
bindings:
  - match: { model: "*" }
    plan: pd-pair
    profiles: { prefill: prefill, decode: decode }
    admission: low_band
```

Here the admission holds the bands below 0.
The first load limit holds them while the prefill pool has 200,000 prompt tokens a worker, waiting or on their way.
The second holds them while the decode pool's active KV usage averages 750 in a thousand.
A request in band 0 or above is placed as before.

## A ticket's life

This section is a host's own process.
[Under a controller](#under-a-controller) says what changes there.

- **Issue.**
  A request of a held band takes a ticket under a crossed load limit, where it does not fit, or where a ticket waits ahead of it.
  The ticket states the longest wait left.

- **Wait.**
  The host keeps the request and its connection, and sends no byte.
  Nothing is booked for a waiting ticket: no worker, no lease and no room.

- **Order.**
  Among a model's tickets the higher band goes first, then the earlier arrival.
  No ticket passes the one ahead of it: only the first can take a turn.
  [A scheduler by band](#a-scheduler-by-band) proposes ageing, and [The order inside a band](#the-order-inside-a-band) other orders.

- **Room.**
  The room of a load limit is its ceiling less its use.
  The first ticket takes its turn when it fits and every load limit is clear.

- **A ticket's part.**
  A ticket keeps the part of its filing: one request, and the tokens it was sized at.
  No estimate is taken again while it waits.
  Its turn books that part, its decision names holders anew, and its send counts by the pick.

- **Pacing.**
  A turn books its request's part at once, and the tally counts the send behind it.
  So a report's room is never handed out twice, and a booking waits on no timer.
  Between two reports, the upkeep's pass finds the room that ended requests free.

- **The pass paces the turns between two reports.**
  A turn comes up to a second behind the end that freed its room.
  Every turn of one pass is given at one instant: under a controller, to the tickets of every gateway.

- **A report's own figures give their room back in one piece.**
  A `load.` figure stands until its worker's next report, and counts work that ended since.
  That room comes back together, at that report.

- **Turn.**
  A turn is a decision, never a send.
  The host asks the engine again with the ticket, and the profile places the request or sheds it.

- **A turn nobody takes up.**
  A turn has the bound a lease has for its dispatch, five seconds on main.
  Past it the ticket ends as abandoned, and its booking with it.
  A host that drops its wait gives the ticket up at once.

- **Longest wait.**
  A ticket past its band's longest wait ends: its entry's `queue_timeout_ms`, or the admission's where no entry states one.
  Its host refuses the request, with a retry hint drawn from `retry_after_s` by the request's seed.

- **Cap.**
  At `queue_size` tickets a new request that would take a ticket is shed at once, a high band's too: `FlowLimit`, under the name `admission`.
  So is a request of a band at its entry's `queue_size`.
  No held ticket is put out for it, and no shed reason is new.

- **Workers that leave.**
  Tickets belong to an admission and a model, not to a set of workers.
  Replaced workers only move the sums.
  A pool left with no worker gives every ticket its turn at once, and holds no new request: each is shed with no endpoint.

- **Between two worker lists.**
  A host may drop a pool's list before a request asks the next.
  The pool then counts no worker.
  One ticket's turn comes with nothing booked, each time the engine finds no list there.
  Its request has the next list asked, and the others wait.

- **The encoders' pool is the exception**, where a load limit reads it.
  With no list, or a list with no worker, the load limit closes nothing, and no ticket takes its turn by it.
  A request with no item needs no encoder: its pair's load limits judge it.

- **A request with an item** is shed there with no endpoint, as at any pool with no worker.
  One that waits on a ticket is shed so at its turn: its pair's load limits give that turn, or its longest wait ends it.

- **Across a pushed spec.**
  A ticket that keeps its place stands on the later spec's load limits.
  Those count no worker until a request asks a list of the model.
  One ticket's turn at a time comes with nothing booked: its request has the list asked, and the others wait.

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
| It keeps the name, which still holds the ticket's band under `enforce`. Its load limits may change. | It keeps its place. The later load limits decide its turn. |
| It changes `queue_timeout_ms`, `queue_size`, `retry_after_s` or `bands`. | It keeps the wait it was told, and no cap puts a ticket out. A refusal draws from the later range. The later entries count it by its band. |
| It holds the band no more: by a changed range, `count-only` or `enabled: false`. | Its turn comes at once. So a push that ends a hold releases what it held. |
| The name leaves, or no binding names it for the ticket's model. | Its turn comes at once. The later spec decides the request and does not hold it again. |

The calls a host makes, as a sketch:

```rust
// The host says that it holds requests, as it says that it states bands.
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

**An admission keeps the words of the gateway's priority scheduler, by band.**
Built: the list `bands`, an entry's `priority`, `queue_size`, `queue_timeout_ms` and `reserved_share`, and the section `tenants`, as far as [Build order](#build-order) says.
Proposed and not built: `starvation_threshold_ms`.

That scheduler has four classes, each with a reserve, a queue's size and timeout, a starvation threshold and a right to preempt, and a tenant has a highest class.
An admission states the same in a list `bands`, of at most four entries.
An entry's words are a hold's words, so each needs a load limit.
A tenant is the caller that a request belongs to, under the gateway's own key for it: [the spec's page](policy-spec.md#the-tenant-and-the-priority-band) lists that key's four forms.
Decisions 29 to 34 are this section's.

| The gateway's scheduler | The word, in an entry of `bands` | Bounds | Default |
|---|---|---|---|
| A class, by `X-SMG-Priority`. | `priority`: the entry's bands, `min` and `max`, as `match.priority` reads them. The header stays the host's. | Inside the admission's `priority`. No band stands in two entries. | Required |
| `queue_size` | `queue_size`: the most tickets of the entry's bands in one host. | 1 to the admission's `queue_size`. | The admission's |
| `queue_timeout_secs` | `queue_timeout_ms`: the longest a ticket of those bands waits. | 1 to 3599999. | The admission's |
| `reserved_floor`, `reserved_per_slot` | `reserved_share`: the share of every load limit's ceiling that lower bands leave free, but for a starved ticket. | 0 to under 1. An admission's shares sum under 1. Above 0 only where a held band lies under the entry. | 0 |
| `starvation_threshold_secs` | `starvation_threshold_ms`: the age at which the entry's first ticket is tried first. | 1 to under the entry's `queue_timeout_ms`. | Unset: no ageing |
| `can_preempt` | None: decision 34. | | |
| `tenant_policies`, and the default class bound | `tenants.ID.max_priority`, in a section at the spec's top: that tenant's highest band. A key is a tenant id, as `match.tenant` reads one. | A band. At most 1,024 ids. `"*"` is every other request. | Unset: no bound |

| Word | What the engine keeps | What a request pays | What a controller does for a fleet |
|---|---|---|---|
| `priority` | A table from a band to its entry, built where the spec is applied. | One lookup of its entry. | It reads the band on each ask. |
| `queue_size`, `queue_timeout_ms` | A count of tickets by entry. A ticket states its wait already. | One compare where a ticket is issued. | It keeps one count for the fleet, and the wait runs on the gateway's clock. With no controller each gateway counts alone. |
| `reserved_share` | One factor for each level of reserve, five at the most, fixed where the spec is applied. A load limit's crossing is kept by level. | One multiply at each load limit, for a band under a reserve; a band above every reserve multiplies nothing. Without the word, a passing request is tested for nothing. | A band's ceiling is one number for the fleet. With no controller each gateway takes it inside its `share`. |
| `starvation_threshold_ms` | Nothing more: a ticket keeps its arrival. | One compare an entry, where a turn is chosen. | It ages a ticket by its own clock, from the ticket's filing. |
| `max_priority` | A map from a tenant's id to its band. | One lookup by tenant where its band is cut, and one more at each walk of bindings that match by a fact. | It cuts the band of each ask, by one table for the fleet. |

- **A band with no entry** reads the admission's own `queue_size` and `queue_timeout_ms`.
  It reserves nothing and does not age.
  The admission's `queue_size` still bounds all its tickets together.

- **Reserved room.**
  A band's ceiling on a load limit is the load limit's ceiling, less the `reserved_share` of every entry above it.
  A request fits under its band's ceiling, and a load limit is crossed and clears for a band by it.
  `headroom` stays what every held band leaves free.

- **A band's level** is the count of entries that reserve a share and lie above it.
  An entry that reserves nothing makes no level, and a band above every reserve reads the load limit's own ceiling.

- **A crossing is kept by level.**
  A load limit that is crossed for a band is crossed for every band under it, and each level clears at `reopen` of its own ceiling.
  Under `count-only` a request at its band's ceiling is placed and counted `would-hold`.

- **A part between two ceilings takes no reserved room.**
  Over its band's ceiling and at or under the load limit's, it fits no load limit by its band's ceiling.
  A part over the whole ceiling still fits a quiet load limit, at or under its band's `reopen` mark.

- **A reserve is kept whole.**
  The scheduler holds back only a reserve's unused part: it counts each class's slots, and it can preempt.
  A pool's reports state no band, and the engine puts no request out.
  So a share stays free whoever fills the rest, but for a starved ticket.

- **Ageing.**
  A band's first ticket past its threshold is starved.
  Where room opens, starved tickets are tried first, the lowest band's before the others, each against the load limit's whole ceiling.
  One that fits goes ahead of every higher band.
  Where none fits, the order goes on without them.

- **A tenant's highest band.**
  The engine cuts the band that a request states to its tenant's `max_priority`, ahead of every match.

- **An id is found as `match.tenant` finds one**: by its fingerprint, and byte for byte where the request states its text.
  An empty id is refused.
  An SMG gateway holds each to its two rules for an id, as a canary's `tenants`.

- **Who is bound.**
  `"*"` bounds every request that no id names, one of no tenant too: a caller lifts no bound by leaving a fact out.
  Only a host that states tenants and bands takes the section.
  The gateway's own bound stays, so the lower of the two holds.

- **Who reads the cut band.**
  A binding's match, an admission's range and its counts, a plugin and a gateway's own ticket under a controller all read it.
  An ask states the band as its host stated it, and the controller cuts it by its own spec.

- **Preemption.**
  The scheduler cancels a lower class's request that has sent no byte.
  Here that needs the wire's reserved `Preempt`, a host's word that no byte was sent, a worker's cancel and a refusal of its own.
  Decision 34 recommends later.

A build refuses the entries below: two of them state `starvation_threshold_ms`.
They give three bands numbers of the scheduler's defaults, in an admission that holds every band up to 100.

```yaml
    priority: { max: 100 }
    bands:
    - { priority: { min: 100, max: 100 }, reserved_share: 0.25, queue_size: 256, queue_timeout_ms: 30000 }
    - { priority: { min: 0, max: 0 }, reserved_share: 0.1, queue_size: 512, starvation_threshold_ms: 30000 }
    - { priority: { max: -1 }, queue_size: 1024, queue_timeout_ms: 300000, starvation_threshold_ms: 120000 }
```

## The order inside a band

**Proposed: one word, `queue_order`, says which ticket of a band goes next.**
Bands stay strict among themselves, but for a starved ticket.
The word stands in an entry of `bands`, beside the threshold that it needs, and its default is `fifo`.
Decisions 35, 36, 52 and 53 are this section's.

| `queue_order` | The ticket that goes next | What it reads | Its bound and its cost | Its risk | Recommended |
|---|---|---|---|---|---|
| `fifo` | The earliest. No ticket passes it. | The order of arrival. | One look a turn. | A large first ticket holds back small ones that would fit. | Build first: it is the hold's order. |
| `first-fit` | The earliest candidate. | Each ticket's part, which a ticket keeps. | The band's first 32 tickets, four compares each, where room opens. | Small tickets pass a large one for as long as they come. | Build next. |
| `best-fit` | The candidate that leaves the least room on the measure load limit. | The same parts, and each load limit's room. | The same 32 tickets, each read whole: about 200 steps a turn at the worst. | Large tickets go first: the wait at the head that `first-fit` ends. | Defined below. List alone. |
| `smallest-first` | The one with the fewest prompt tokens. | A ticket's tokens. | An ordered queue: one insert a ticket. | Large prompts starve. A prompt's size is not its work: nobody knows the output's. | List alone. |
| `tenant-fair` | Tenants by turns, each tenant's earliest. | Each ticket's tenant, which its host must state. | A ring of the tenants that wait: one step a turn. | One tenant can still fill the queue, so it needs a size by tenant too. | List alone. |

**One criterion of fit serves every order.**
A ticket is a *candidate* where its part fits every load limit of its admission now, each load limit by its own size, under its band's ceiling.
The reach is the band's first 32 tickets, and no ticket passes a starved one.
`fifo` asks it of the first ticket alone, and `first-fit` takes the earliest candidate.

**`best-fit`, defined.**

- It takes the candidate whose part leaves the least room on the *measure load limit*.
  A tie goes to the earliest.

- The measure load limit is the tightest load limit at that turn: the one whose room is the smallest share of its band's ceiling.
  Only a load limit that sizes a request can be the measure, and a tie goes to the first listed.

- On that load limit it computes the room less the ticket's part.
  The smallest result wins, and the fit test keeps it at zero or more.

- Its cost, where room opens: four compares at most to find the measure, then each of the 32 tickets read whole.
  A ticket takes four compares to fit, one subtraction and one compare: about 200 steps a turn at the worst.

- Two other measures were weighed.
  The first load limit listed packs by a load limit that may not be the tight one.
  A word on the entry that names the load limit is a new word for a rare need.

- On a prefill pool it sends the largest work first, which is the wait at the head that `first-fit` ends.
  Room left unused at a turn while tickets wait would call for it, and its build is the same walk with another choice.

- **Every order but `fifo` needs ageing.**
  The validator refuses one in a band with no `starvation_threshold_ms`.
  No ticket of its band passes a starved one, so past the threshold the band is `fifo` again.

- **An order changes who goes, and never how much room is handed out.**
  A ticket that passes books its part as any turn does.
  A request that arrives passes no waiting ticket of its band: it takes a ticket, and the order may then choose it.

- **Listed alone** means that the word refuses the name until a build has it.
  The counts by band and the wait's series say when one is needed.
  The gateway's scheduler builds first come, first served alone, in a form that a fair order by tenant can later replace.

## One fact, three readers

**The estimate is one fact of the request, and a load limit, a match and a rate limit read it by one rule.**
Built: the fact, the match that reads it and a `single` load limit's reading, as far as [Build order](#build-order) says.
A rate limit's reading is built for a single request in a host's own process: [the rate limit](rate-limit.md#build-order) says how far.
Proposed and not built: every other load limit's reading, and a rate limit's for a pair, an encode request and a controller's ask.

The fact is the request's estimated uncached tokens: its prompt's tokens, less the deepest prefix that the host's record says a worker holds.
Each reader takes it over the workers that it can send to.
No rule of a profile reads it, so the fact takes no name of its own in a spec.

| Reader | The workers it reads over | What it does with the fact |
|---|---|---|
| A load limit | Its binding's: the naming that the binding's profile makes. | It sizes a held request's part, on the term `sent.uncached_tokens`. |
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
| Neither the match nor a load limit that reads the new term | In the crate's bench a single request 4 instructions at the most, a pair 10, an encode request 15, or 23 under a lent ring. [Cost](#cost) names the causes. |
| Neither, under a profile that credits | 10.1 instructions more a decision at 8 workers and 5.4 at 64, on top of the row above: each send tests for a request of text. |
| The match, on the index's road, under a profile that reads holders | One lookup more: about 3,180 instructions at 8 workers and about 5,420 at 64, for prompts of 1,024 to 2,048 tokens. |
| The match, under a profile that reads no holders | The hashes too: about 12,430 instructions at 8 workers and about 14,680 at 64. |
| The match on a pair, under profiles that read no holders | The hashes and a lookup where no index names a holder: 5,482 instructions for a prompt of 1,024 tokens, at 8 workers and at 64. |
| The match, under the record of sent prefixes or a tree that the host lends | Proposed. One probe or one read-only descent more. A tree's walk is not counted yet: between 4,000 and 10,000. |
| The load limit's new term alone | A held band's request: its binding's naming, earlier, and 365 to 1,111 instructions more than on a load limit of `sent.tokens`. A request that is not held takes no estimate. |
| The load limit's new term, at each send | On top of the row above: 15.2 to 16.6 instructions a decision, and 372.9 to 383.2 under a profile that credits, where a send is written to two counts. |
| The load limit's new term, since a limit reads the same naming | 33.8 to 83.9 instructions more a held band's request, on top of the term's rows above, with no rate limit written too. |
| The load limit's new term, for a pinned key's request of a held band | Its pin by its one worker's record, behind its naming and its step: 1,091 instructions more at 8 workers and 1,093 at 64. |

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
The load limit's term follows with its part by the same estimate, and `first-fit` where the build order has it.
Both then come under a controller, whose frame already carries the prompt's tokens and its block hashes.

## Two labelled pools

**A note of fit, not a design: what a spec states of two pools of one model today, and what it cannot.**

What a spec states today:

- Two bindings of one model each hold their requests to labelled workers, by `match.labels`.

- A match between them reads the whole prompt's size, a header, a tenant or a band.
  With this page it reads the estimated uncached tokens too.

- A filter bounds one worker: `has-room` with a rule, which is soft.
  Where no worker has room, every worker stands.

- An admission with a load limit holds on one of the two pools.
  Main refuses a second admission among a model's bindings of one plan, and one admission over two label sets.

What it cannot state:

- A load limit on each of the two pools.
  So a match between them runs with a hold on one pool at most: it is the first thing that a later page must lift.

- A second pool for a request that its first has no room for.
  The first binding that takes a request decides it, and no later one is read.

- A share of an idle pool lent to another kind of request.

- A bound on one kind of request in a pool: a load limit counts every send to its workers.

That is a choice between bindings and not a size, so it is a later page's.
This page gives it its unit: a request's estimated uncached tokens.

## A word for lines

**`lines` became `load_limits` and `limits` became `rate_limits`, in one piece, ahead of any release.**
Built: the two keys, with the series, their labels and the public names, as far as [Build order](#build-order) says.
"Line" named no pool, no load and no number.
No release held either old word, and the wire carries neither.

| Candidate | The entry, in prose | For it | Against it |
|---|---|---|---|
| `load_limits` | A load limit. | It says what it bounds: the load that a pool carries now. `load.` is already the crate's word for what a worker reports. | `limits` needs a new word beside it. |
| `watermarks` | A watermark. | It suits `reopen`, which is a lower mark. | It names a level and not a rule. An entry also names a pool and a sum. |
| `pool_caps` | A pool cap. | It names the pool. | A cap reads as a count of requests. An entry bounds a sum of reported values. |

- **Why not `pressure`.**
  The word names a condition and not a rule, and it has no unit.
  An entry states how much load is too much, in the units of `load.` and `sent.`.

- **The entry's own number.**
  A line had a limit: its capacity less its headroom, summed over its pool.
  A load limit's number is its *ceiling*, so no sentence reads "a load limit's limit".
  The entry's five fields keep their names.

- **`limits` beside it.**
  A bare `limits` beside `load_limits` reads as the general word.
  `rate_limits` says what it is, as its page's title and the gateway's answer code already do.

- **The kept shed name `admission-limit` stays.**
  A client's door reads it as a value, and an older door reads any other name as `controller`.

What each rename touched on main, by a count of every place when this section was written:

| Kind | `lines` | `limits` |
|---|---|---|
| The spec's key, and its schema file | 1 field and 3 rows | 1 field and 5 rows |
| The refusal paths, and the refusal texts that say the word | 4 and 21 | 5 and 15 |
| The series, and their label | 2 series, and the label `line` | 2 series, and the label `limit` |
| The crate's public names | 3 names and 1 field | 3 names |
| The log events | 4 | 3 |
| The names inside the crate | About 225 places of 22 names | None must move: about 390 places of 29 names say `limit`, which the new word keeps |
| The key in a spec's own text, in the cases and on the pages | 49 | 52 |
| The pages | About 220 places of the word: 137 on this page, and 86 on ten others beside a word of the step | 27 places of the key: "a limit" stays |

- The piece is a marked break of main.
  A spec that writes an old key is refused by a text that names the new one.

- A dashboard that reads the four series reads four new names.

- A host that links the library and writes one of those public names does not build until it takes the new one.

- No field of the wire moves, and no protocol number.
  A pushed spec carries its keys as text, so a gateway of the other build refuses a push that writes the other word.

## Under a controller

**The controller keeps one order and one room for every gateway.**
Its load limits read its own load monitor and its own tally, which holds the sends it decided.
A request that a gateway places by itself tells the controller no send.
It reaches a load limit at the workers' next report.
`share` is not read there.

A send leaves the controller's load limits where its lease ends, as at its gateway's `Completed` frame or at a release that finds the lease dispatched.

| Word | On the wire today | For this step |
|---|---|---|
| `Decision.queue`, with `ticket` and `max_wait_micros` | Carried. A controller issues one. It gives up a ticket whose answer does not leave. | Used as it is. |
| `Released.ticket`, with a reason | A gateway can send it. The controller gives that ticket up in its engine's file. | Used as it is: the client left, the gateway gave up, or an answer that is no queue ended the ticket. |
| `RequestFacts.priority` | Carried. | Used as it is. |
| A turn | A `Session` frame from a controller lists the tickets whose turn has come. A session that starts is told each turn that stands. The library's link reads it. | Used as it is. |
| The ticket on an ask | `DecideRequest.ticket` carries it. The library's call under a controller states it, and a controller reads it. | Used as it is. The ask is that ticket's request, decided again. |
| A host's word that it holds requests | `DecideRequest.holds_requests` carries it. A host that holds requests says so at each ask. | Used as it is. A controller issues a ticket to an ask that says so, and to no other. |
| A protocol number | 2 and 3. A controller speaks its own and the one before it. | Used as it is. A controller issues no ticket over a session of 2. Over 3 each ask says whether its host holds. |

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

- The controller releases a gateway's leases there too, and a dispatched lease that the pages of the gateway's `Hello` do not list.
  No `Completed` frame follows such a release, so a lease that it finds dispatched ends its send there.
  The load limit reads that end as any other.

- The release at a `Hello` that sends no page and says it states all its gateway holds ends a send in the same way.

- A gateway behind its own close gives up a ticket that its controller still answers, and refuses that request as it refuses the held ones.

- A gateway holds fewer requests than its own bound on requests in flight.
  At that count it gives up the next ticket its controller answers, and refuses that request as at a full hold.

- That ticket counts at the controller as held and given up, not as `full`.
  The refusal hints one second, not the admission's `retry_after_s`.

- `admission-closed` crosses no wire: a controller closes no step.
  At its shutdown it stops leading first, as on main, and answers each ask `Busy`.

- Tickets are not replicated.
  A ticket's number holds the term that minted it, as a lease's id does.

- A turn that no ask follows within a lease's dispatch deadline ends as abandoned.
  The controller frees its booking, and a later ask with that ticket is a new arrival.

- A gateway gives up at once a ticket that an answer brings and none of its requests waits on.
  Such an answer bears no lease, so the ticket would else keep its place, and its turn would hold room until it ends as abandoned.

- Each new word adds to a generated public type.
  A host that matches the controller's frame whole, or writes a `DecideRequest` as a literal, no longer builds as it is.

**Late, gone, or a new leader.**
Only the controller places a request of a held band.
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

- A gateway knows a held band by its own spec: the admission that every binding of the request's model names, under `enforce`.
  Where only some of them name it, the gateway's own engine decides the request, as it decides a retry.

- The gateway's own ticket waits its band's longest wait at most.
  `queue_size` bounds such tickets by a count of their own, beside the tickets that the gateway's engine issues.
  A request over it is shed under `admission`, and one behind the gateway's close reads the close's shed.

- An entry's `queue_size` bounds the gateway's own tickets of its bands as well, by a count of their own.
  A request over it is shed under `admission` too.

- A request that waits on the gateway's own ticket is one of the requests the gateway holds, under its bound on requests in flight.
  The one too many is refused as at a full hold, with the hint of one second, and its own ticket ends there.

- Where no answer comes, a request that has a ticket keeps it, and the gateway asks again.
  It asks when its next session stands, and behind a `Busy` answer's retry time.

- Where a session stands and no time is named, it asks once a second.
  That is the pace under the library's controller, whose `Busy` names no time yet.

- An ask that cannot leave, now or later, ends its ticket: the gateway gives it up, and its own engine decides.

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

- A new leader files an older leader's tickets by band, then by number, ahead of its own.
  A ticket a gateway minted counts as a new arrival.

- A controller that runs alone leads the same term at each start, and each run starts its count of tickets at a number it draws.
  So a number of the run before names no ticket of the new run, and the request that states it is a new arrival.

- Two draws can still meet: the odds are about the tickets that both runs issue inside one longest wait, in 2^31.
  A held request can then be answered another request's ticket.
  Whichever of the two asks first at its turn is placed, and the other is a new arrival.

- The longest wait runs on the gateway's clock, from the request's first decision.
  Requests outside the held bands are placed by the gateway's own engine, as today.

- **A hold under `epd` at the standalone service.**
  An encode request's frame takes a ticket there as a pair's does, with an item or with none, and no encoder until its turn.

**With no controller, each gateway holds alone.**
A fleet of several gateways that each run the spec pays three things:

- The order holds inside one gateway.
  A low band can take its turn at one gateway while a higher band waits at another.

- No gateway sees another's sends before the workers' next reports.
  Set `share` to one over the number of gateways, or together they can pass that many times the room.

- Under `share`, a gateway with nothing held leaves its part unused.
  And `queue_size` bounds each gateway, not the fleet.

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
| The prefill admission: a slot on a prefill worker, for every request. | It stays the gateway's, as the design says. The hold comes first. A request that had its turn takes its slot like any pair. |
| The request queue (`--queue-size`, `--queue-timeout-secs`). | It stays. A held request keeps its permit, one of the gateway's `--max-concurrent-requests` places. The time on a ticket does not count toward the queue timeout. |
| The tenant rate limiter (`--tenant-rate-limit-config`): a tenant's requests and tokens a minute, in each gateway. | It stays, ahead of the hold. A request is charged in its route, then held. A refusal by the hold keeps that charge, as every later refusal does today. |

- A tenant's charge falls in its request's route, ahead of its ticket.
  So the limiter bounds what a tenant sends, and the load limits guard the pool.

- Write a load limit that closes before the prefill slots are full.
  A request that waits for a slot stands in that gate's one queue, with every other band.

- A run of the prefill admission behind its first asks the engine again and says so.
  The request is judged and charged once, and books no part of a load limit at the later run.

- The start refuses a spec whose admissions' `queue_size` sum is not under `--max-concurrent-requests`, where that bound is on.

- Under a controller `queue_size` is the fleet's, so the gateway refuses no spec by it.
  It keeps fewer held requests than that bound instead: the next one that would wait is refused as at a full hold, and its ticket is given up.

- On main the gateway states a band with its priority scheduler on or off.
  This design refuses a holding spec beside that scheduler, so it reads the band with the scheduler off.

- The band is the class the `X-SMG-Priority` header names, by the scheduler's own classes and its bound for a tenant.
  Each is read with the scheduler off too, and the contract now says 0 where the host states none.

- An encode request states its caller as every request does.
  So an `epd` binding's admission judges it by its band, and a limit charges its tenant.
  The gateway keeps a held one on a ticket as it keeps a pair, with an item or with none.

**The HTTP answer.**
A full hold and a wait that ran out answer 429 with `Retry-After`, each under a code of its own.
The caller marked the request as one that may wait, so the refusal is a limit and no fault.
The gateway's own queues answer 503 at a timeout, so this is a decision.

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
| 37 | The priority scheduler: `--priority-scheduler-enabled` and its three other flags. | An admission that holds every band, with `bands`, and the section `tenants`. | A floor. Preemption. A request parked with its body unread. More than 1,024 tenant ids. | Step 1 with piece 5, by decision 18. Step 2 once pieces 5 and 8 have run in a cluster. Step 3 once no engine-off gateway needs it. |
| 38 | The request queue: `--queue-size`, and the first job of `--queue-timeout-secs`. | None. The queue waits for a permit of one process. | | It stays, beside `--max-concurrent-requests`. |
| 39 | The bound ahead of selection: the second job of `--queue-timeout-secs`, in the gRPC router alone. | None. `queue_timeout_ms` bounds a ticket's wait, which is another clock. | See a gateway's own lag: no load limit reads tokenization, or a wait for a controller's answer. | It stays the gateway's own, under a flag name of its own whose default is the old flag's value. |
| 40 | A process's rate: `--rate-limit-tokens-per-second`. | The nearest is a limit `by: admission`, from [the rate limit's page](rate-limit.md): a minute's budget. | A second's rate with a burst, for one process. | It stays. |
| 41 | The tenant rate limiter: `--tenant-rate-limit-enabled` and `--tenant-rate-limit-config`. | An admission's `rate_limits`. | Amounts of their own for any number of tenants. A model's rule on a tenant's budget. | It stays. The row is put again once the spec's limit has run beside it. |
| 42 | The prefill admission: `--prefill-max-inflight-requests-per-worker`, `--prefill-queue-size` and `--prefill-queue-timeout-secs`. | The filter `has-capacity` reads it, and a load limit bounds the pool. | Bound each worker: a load limit sums a pool. Hold a request for one worker's slot. | It stays until a load limit can bound one worker, which is a design of its own. |
| 43 | A decode worker's rooms: `--pd-admission-wait-secs`, and `--disable-pd-admission`, which leaves admission to the decode engine. | The filter `has-room` reads them. | Claim a room, and wait for one. | They stay, with the row above. |
| 44 | The overload switches: `--worker-overload-protection`, `--disable-worker-overload-protection` and `--worker-overload-shed`. | A binding's `overload.enabled` and `overload.shed_when_all_vetoed`, built. | Nothing. Under a supplied spec its words are in force today. With none, the flags set the two words of the spec that the gateway builds. | Step 1 is on main beside `--policy-spec`. Step 2 once the row is decided. Step 3 once no engine-off gateway needs them. The threshold flags stay: no spec states one. |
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
  Past a ticket's `queue_timeout_ms`: 429 `policy_hold_timeout`.
  Each carries `Retry-After`.

- **A take-over changes answers.**
  A scheduler's wait that ran out answers 503, and the hold's answers 429, by decision 14.
  The release that takes a row's first step says so.

## Count-only

`mode: count-only` is the default of an admission that is on.
The engine judges each request of a held band as under `enforce`, counts what it would have done, and places the request at once.

- No ticket is issued and no request waits.
  So it runs in any host that states bands, one that cannot hold a request among them.

- At the whole `share` no request books its part: a part reaches a load limit at the request's send.
  Requests that arrive together are each judged against the same room, so `would-hold` reads low under a burst.

- At a `share` under 1 a request that passes keeps its part booked until its send, as under `enforce`.
  The count then reads what `enforce` would hold, under a burst and at that share.

- A pair that `PairLists::decide` decides is counted at a `share` under 1, and keeps no booking.
  That call issues no lease, and only a lease's words end a pair's booking.
  So `would-hold` reads low under a burst of such pairs.

- A controller judges at the whole `share`, whatever the spec states.
  So no request books its part there under `count-only`, and `would-hold` reads low under a burst.

- No ticket waits under `count-only`, so a request that fits counts `passed`.
  Under `enforce` it would take a ticket behind one that waits for its model.

- The series of the next section read the same load limits.
  An operator sets the load limits on live traffic, then writes `mode: enforce`.

- The count overstates a hold.
  Work that `enforce` would have held stays in the pool here, and keeps the load limits crossed for longer.
  At a pool with no worker it says `passed`, as `enforce` does: every request there is shed with no endpoint.

- An encoders' pool with no worker is the exception: a request with no item is counted by its pair's load limits, and is not shed.

## Where a rate limit fits

**A note of fit, not a design.**
A rate limit in a spec has [a page of its own](rate-limit.md).
This page says where it stands beside the hold.

- **The list `rate_limits` stands beside `load_limits`.**
  A load limit guards a pool's room, and a rate limit is a budget.
  The validator holds a limit's shape.
  The engine counts one under `count-only`, and under `enforce` it refuses a request over the budget.

- **Bindings that share one budget name one admission.**
  Two admissions are two budgets.
  One name is one hold, and its bindings agree as [The spec](#the-spec) says.

- **One admission among a model's bindings of one plan is the rule of an order.**
  An admission with no load limit keeps no order, so two that only limit may stand over one model.

- **The gateway's own rate limiter stays.**
  A limit in a spec comes beside it.
  [The SMG gateway](#the-smg-gateway) says how that limiter meets the hold today.

## What an operator sees

Each series is new, and the maintainer's to grant.
The engine keeps the counts and a scrape reads them, as it reads the shadow counts.
`admission` is the admission's name.
A spec lists at most 16, so no label is folded.

| Series | What it shows |
|---|---|
| `smg_policy_admission_requests_total{admission,band,result}` | Requests of a held band by their first answer: `passed`, `held`, `full`, `closed` behind the close, and `would-hold` under count-only. |
| `smg_policy_admission_tickets_total{admission,band,end}` | Tickets by their end: `turn`, `waited`, `closed`, `client` or `abandoned`. |
| `smg_policy_admission_held{admission}` | The tickets held now. |
| `smg_policy_admission_wait_seconds{admission}` | How long a ticket waited, as a histogram. |
| `smg_policy_admission_load_limit_use_ratio{admission,model,load_limit}` | A load limit's use over its ceiling, in one model's pool. At 1 the load limit is crossed. An encoders' load limit that closes nothing reads 0. |
| `smg_policy_admission_load_limit_workers{admission,model,load_limit}` | The workers the load limit counts in that pool. Zero says its reports are stale, or that the encoders' pool has no list with a worker. |
| `smg_policy_tenant_priority_cut_total` | Requests whose stated band stood above their tenant's highest, each at its first decision. No label, and no such family under a spec with no `tenants`. |

- `band` is one of the contract's four bands, or `other`.
  A controller shows the same families on its own metrics page.

- The counter of cut requests counts each once, at its first decision.
  In a host's own process a retry, a stated ticket, an ask made again and a pair's decode decided again count nothing.

- A controller counts a frame that states no retry, hands back no ticket and asks no later decode, so a request asked again there can count twice.
  A gateway under it counts what it decides alone or holds on its own ticket: one request can show on two pages.

- `model` names one pool where an admission holds many models.
  The two load limit gauges are the first series on the crate's metrics page with a model label, by decision 17.

- Under an entry's reserve the ratio stays the use over the load limit's whole ceiling.
  For a band under a reserve the load limit is crossed at that band's part of it, so under 1.

- The ratio can stand over 1: under `count-only` no request is held, and under `enforce` a request outside the held bands is counted and not judged.
  A report's figure also counts work that ended since, until the worker's next report.

- A gateway under a controller hears no load report, so a load limit of its own engine that reads one counts no worker.
  Its two load limit gauges then read no worker and a ratio of 1, and its log warns once: read the load limits on the controller's page.

- A gateway under a controller counts a request that waits on a ticket of its own, as its engine counts its own tickets.
  The request reads `held` where that ticket is issued, and `full` or `closed` where it is shed there.

- Such a ticket has one end, with its wait from its issue, or from its request's first frame where the ticket keeps that ask.
  It is `turn` where its controller's answer takes its place: a pick, a ticket or a shed.

- It is `turn` too where an ask cannot leave, now or later, and the gateway's own engine decides.
  Under `enforce` that answer counts nothing more among the requests.
  A ticket that the engine then issues counts as a ticket alone: its end, its wait and the gauge.

- Else it ends as `waited`, `closed` or `client`, and never as `abandoned`: no turn of the engine's own is its.
  The gauge counts it while it waits, beside the engine's own tickets.
  `queue_size` bounds each of the two counts, so the gauge can read up to twice that.

- Its controller counts the request once a frame.
  The ticket keeps an ask that is still out, and a new frame leaves where none left or that ask ended with nothing decided.
  So one request can show on two metrics pages.

- A spec that turns the admission to `count-only` while such a ticket waits counts its request by its own mode, where the gateway's own engine decides it.
  It counts a request on the engine's own ticket so.

- A controller's ticket that takes the own ticket's place keeps the request counted.
  Under `enforce` the gateway's own engine counts nothing more among the requests where it later decides that request, behind that ticket or one that follows it.

- A controller's ticket that takes the place of a ticket that the gateway's own engine issued keeps nothing.
  The engine counts that request again where it later decides it.

Log lines come at an edge, and none at a request:

- INFO where a load limit crosses and where it clears, with the admission, the model, the load limit, its use and its ceiling.
  Under an entry's reserve each level has a line of its own, with that level's ceiling and the least band of the entry above it.

- WARN where a load limit's pool counts no worker, as where it loses its last fresh report, and INFO where it counts one again.
  An encoders' load limit with no list that holds a worker gets a WARN of its own: it closes nothing.

- INFO at the close, with the count of requests refused.

## What can go wrong

| What | How this design answers it |
|---|---|
| A burst meets an open gate. | Arrivals and turns take from one room, and the tally counts each send at once. A burst passes only as far as it fits. |
| Several gateways release at once. | Under a controller there is one room. Without one, `share` bounds each gateway. A skew of one round of reports remains. |
| A gateway shuts down while it holds requests. | It closes the step first and refuses each request at once. The client retries elsewhere. |
| The load feed stops. | No fresh report closes the gate, for the held bands alone. The step adds no feed of its own. `load_limit_workers` at zero is the alarm. |
| Requests end sooner than reports come. | A load limit lets a send go at its request's end, and hands the room out between two reports. With no end told, it holds until the next report. |
| A worker's load figures lag behind its work. | A report sampled behind a send ends its count and may not state it: the load limit reads low until one does. [`sent_report_delay_ms`](policy-spec.md#the-tally-of-sends) just above the lag keeps it counted. |
| `sent_report_delay_ms` is longer than a worker's lag. | A send counts on beside the report that states it. The load limit reads high by each until a report sampled past the delay, and holds requests that fit. |
| A gateway leaves a controller with requests in flight. | No end is told for them. The controller releases its leases one grace period after its session ends, and each one found dispatched ends its send. |
| A gateway starts again under its name within the grace period. | Its `Hello` says that it holds nothing. The controller releases each dispatched lease of the process before, and each ends its send. |
| Workers are replaced under held requests. | Tickets belong to the admission and the model. An empty pool sheds them at once. One engine writes the series, by admission. |
| A higher band keeps arriving, and the lowest never gets its turn. | Not answered by the order. `queue_timeout_ms` bounds the wait, and the counts by band show it. [A scheduler by band](#a-scheduler-by-band) proposes ageing for it. |
| A reserve is set too high, and a pool idles while low bands wait. | Count-only comes first. `load_limit_use_ratio` then stands under one less the reserves, while `would-hold` counts the low bands. |
| Refused requests retry together. | Each refusal draws its retry hint from a range, by its request's seed. A client that ignores the hint is not held back by it. |
| A held stream distorts first-token figures. | The wait has its own series. The gateway's first-token clock for a held request is a decision. |
| Held requests fill a gateway. | Each takes a connection, memory and a permit. A gateway keeps them under its concurrency bound: its start checks the `queue_size` sum, and under a controller it counts them. |
| Work that nobody marked floods the pool. | Not answered. A request with no band is in band 0, and the default does not hold it. |
| A load limit is set too low or too high. | Count-only comes first. `load_limit_use_ratio` shows where the pool stands against the load limit. |
| One request is larger than a load limit's whole ceiling. | It fits under the ceiling, at or under the `reopen` mark. So it waits for a quiet pool at the head of the order, and the tickets behind it wait. |
| One request is larger than its band's ceiling under a reserve, and no larger than the load limit's. | Under `enforce` its ticket stays at the head of its band until its wait ends, and the tickets behind it wait. Under `count-only` it counts as `would-hold`. |
| A request waits twice: for its turn, then for a prefill slot. | Each wait has its own bound. A load limit that closes before the slots fill keeps the second wait short. |
| A long request that was just placed still runs when pressure rises. | By design: the step puts no placed request out. The wire's `Preempt` stays reserved. |
| The controller is late, gone or replaced. | With no answer the gateway holds a held band's request, keeps an ask that is out, and asks again where none is. Other bands are placed as today. |
| A turn is never taken up. | Its bound is a lease's dispatch deadline. Then the ticket ends and its booking is freed. |
| A spec is pushed while tickets wait. | [A ticket's life](#a-tickets-life) says each case. A push that ends a hold releases what it held, at once. |
| A push states a load limit behind a spec with none, or lifts `sent_ttl_ms`. | The load limit can start with no send. Under `enforce` it can then admit up to its ceiling beside those sends, until they end or their worker reports. |
| A push states a load limit anew, under settings that no tally of the spec before has. | It can start with no send too, where the push leaves no tally with no time limit behind. Until those sends end, an `enforce` load limit admits beside them. |
| A push changes a load limit's delay beside a tally that keeps the old one and that no load limit reads. | The load limit's tally goes on with its sends. Each profile that reads the other tally is built anew, though nothing of it changed: its stages lose what they hold. |
| A push raises a load limit's `sent_report_delay_ms`. | No tally keeps the sends the old delay let go, in place or as a copy. The load limit reads low by them until they end or a later report. |
| A push changes the floor or the delay under a load limit of `sent.uncached_tokens`, with no time limit. | The term starts with no send. Until those sends end, an `enforce` load limit admits beside them. |
| A proxy ahead of the gateway ends an idle request. | It ends a held one too: no byte moves while a ticket waits. Keep `queue_timeout_ms` under that proxy's idle time. |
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

- **Under a controller**, a decision it serves pays more with no admission on.
  Its frame's ticket is checked, its answer keeps the ticket it minted, and its lease keeps the word of a booked part.

- **That price**, by `decide_stream`: 196 instructions more for a single and 134 for a pair, summed over the crate's functions and the copies.

- **Under a binding whose admission is on**, every request takes the engine's whole decision, as under a canary.
  An admission of rate limits and no load limit may leave a plain request its one pick or its draw ([Cost](rate-limit.md#cost)).
  A host that asks for one pick of a picker gets none for that model.

- **A request outside the held bands** then pays one compare of its band.
  Its send adds its part to each pool its worker stands in: four adds a pool, behind one lookup of the worker.
  Under a spec that keeps a booking it pays the next point too.

- **Under a spec that keeps a booking**, each word that a host tells of a lease takes a slower road, since a booking may end there.
  Such a spec turns on an admission under `enforce`, or one under `count-only` at a `share` under 1.

- **That road's price.**
  A single request outside the held bands pays 57.7 to 67.0 instructions more than under `count-only` at the whole `share`, and a pair 207.9 to 233.6.

- **A model with no admission** in such a spec pays that too where its request holds a lease: the test is the spec's.
  A later change takes it back for a lease whose request booked nothing.

- **Beside a load limit that counts sends**, a single request of a model with no admission holds no lease where one pick decides its place and the placing call asked.
  Its placement states its send itself, and each count of sends and the load limits take it by its worker.
  The call picks that place ahead of the request's maker where the request of every other single place of the spec is built.
  `round_robin` then reads 1484.8 to 1487.3 instructions a decision, where the pick inside a decision read 1684.9 to 1687.3 and a lease 2472.0 to 2473.1.
  With no admission in the spec it reads 500.0: the send's count stands, and a later change takes it.

- **A decision made with no request built** holds no lease there either: `power_of_two` reads 3916.4 to 3949.3, where a lease read 4398.5 to 4430.4.
  A request the call builds keeps its lease, as do a pair, an encode request and a request of a host that asks `decide_at`.

- **A request of the admission's own model** reads 20.4 to 30.0 fewer beside such a place.
  Its list keeps the word that no pick decides its place, and the call asks its decision behind that word: the decision asks no pick again.

- **A request of a held band** reads its model's latched flag.
  With the gate open it also reads each load limit's room and books its part.
  Under `count-only` at the whole `share` it books nothing: [Count-only](#count-only) says what follows from that.

- **What a held band's request pays**, counted.
  Under `count-only` at the whole `share`: 101.4 to 111.8 instructions more than a request outside the held bands, and a pair 158.5 to 177.8.
  With its booking kept: 549.7 to 563.4 more than that, and a pair 1096.9 to 1153.9.

- **The latch** lives beside the engine's value for the pool's worker lists.
  A load report restates one worker's part, on the task that follows the load channel.
  The upkeep takes stale workers out, once a second.

- **The tally.**
  A load limit with a `sent.` term makes its side's profiles keep the tally.
  Under `least-load` it exists already.
  Elsewhere every send of such a profile writes one entry more.

- **A request's end under a load limit.**
  Where an admission states a load limit, a single request's completion is told to the engine, under `count-only` too.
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

- **The scheduler's words, as proposed.**
  A turn's choice compares one age an entry, and `first-fit` reads 32 tickets at most.
  Each word lands with its bench cells.

- **A band's own queue, as built.**
  A request under an entry pays 76.4 instructions more at its ticket's issue than one under none, and 152.7 across its turn.
  It walks its entry's waiting tickets, `queue_size` of them at most, once the admission holds that many.
  No cell counts that walk.

- **A band's reserve, as built.**
  Under a spec that states `reserved_share`, a held band's request pays 50.0 to 69.0 instructions more where it passes.
  It pays 98.1 to 101.0 more at a ticket's issue, and 266.0 to 271.0 across its turn.

- **A band above every reserve pays it too**: the price is the judge out of line and the band's level.
  The multiply reads within the takes: a band under a reserve reads 2.2 fewer to 5.0 more than one above.

- **A spec without the word**: main's six cells and a passing request under `enforce` read level.
  Under a count-only admission that holds its band a passing request reads 3.9 to 5.4 more.
  A ticket's issue reads 10.2 to 11.0 fewer, and its turn 20.1 to 22.0 fewer.

- **A spec with no `bands` pays the entries' test at a ticket's issue**: 11 instructions more by the crate's own functions at 64 workers, and 18 across a turn.
  Those cells read 3.1 more and 13.8 fewer: the C library's compare counts by its operands' addresses.

- **A request that takes no ticket pays nothing for the entries**: an open gate reads fewer by both readings, and main's six cells read level.

- **A tenant's highest band, as built.**
  Under a spec with `tenants` no maker's word that a request is plain is taken: each is built.
  It looks its tenant up at the cut, and again at each walk of bindings that match by a fact.
  No cell counts such a spec.

- **A spec with no `tenants` pays one test at each such place**: 6.7 instructions more a decision at the most in main's six cells, and 8.1 by the placing call.
  Served, no function of the crate reads 3 or more for a stream, and a pair's entry reads 3 more.

- **A request's size, as built on a `single` load limit.**
  A held band's request takes its binding's naming of holders ahead of the load limits, where one reads the new term.
  [One fact, three readers](#one-fact-three-readers) counts that cost.

- **A send counted at the prompt left to prefill tests for a request of text.**
  Under a load limit of the term, the `cache_aware` preset over an index that names holders pays 16.6 instructions more a decision at 8 workers and 15.2 at 64.

- **A spec with no such load limit pays nothing for the term by count, except under a profile that credits.**
  There that preset pays 10.1 instructions more at 8 workers and 5.4 at 64, by the same test.
  With neither it reads level, and so do main's six cells.

- **The term's count stands apart from a profile's credit**, so under both a send is written to two counts: 372.9 instructions more at 8 workers and 383.2 at 64.
  `spill.uncached_credit` is off by default.
  No cell sends a text to a holder.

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
| `least_load` under a shadow or a canary | 3.0 by the placing call. |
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

Under a `count-only` admission `pair_least_load` reads 7.0 more, 0.06 percent at most.
The single cells `least_load` and `round_robin` read 5.0 less there.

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

The cells to count, head against parent:

- The `in_process` cells `round_robin`, `random`, `passthrough`, `power_of_two`, `least_load` and `bucket`, at 8 and 64 workers.
  A spec with no admission must cost no instruction more.
  Today the cells of the table under Cost pay more.

- The cells of that table, with no admission: the pair twins, `least_load` under a labelled binding, a shadow or a canary, `signal_cost`, `sent_cost` and `cache_aware_held_credited`.

- `pair_least_load` with an admission on: a band that is not held, and a held band with the gate open.

- A ticket's issue and its turn: the `in_process` cells under `--admission enforced-issue` and `enforced-turn`, at `--entry place`.
  `--bands 1` lists an entry of `bands` for the requests' band there.
  `asked_answered` for a held band under a controller is still to come.

- A band's reserve: `--reserve 1` puts the requests' band under an entry's reserve, and `--reserve 2` above every reserve, under an `--admission` that holds that band.

- Piece 5 of the build order changes the gateway's routes.
  It shows the gateway's decision bench with the option off, for every policy, as the design's fifth rule asks.

## Decisions for the maintainer

**The first seven decisions shape the rest.**
They cover the class, a load limit's number in a spec, stale reports, a gateway without its controller and the wire.

1. Where the class is written.
   Recommended: bands inside the admission, place (b).
   A match chooses the binding, and so the admission.

2. Whether a spec may write a load limit's number.
   Recommended: yes, in the rule of `has-room`.
   The overload block keeps "no threshold".

3. What stale or missing reports do.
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
   It queues it last, or books its room twice.

7. A word on the wire that says a gateway holds tickets.
   Recommended first: the next protocol number.
   As built, each ask says it by one field, since 3 carries other words that every host speaks.
   Without it a controller hands tickets to gateways that refuse them.

8. Which header states the band in an SMG gateway.
   Recommended: `X-SMG-Priority`, with the scheduler's own classes and tenant bound, each read with the scheduler off.
   The contract's sentence "0 without a scheduler" then changes: it now says 0 where the host states none.

9. How a load limit avoids flapping.
   Recommended: the `reopen` mark, and no window.

10. The order of release.
    Recommended: strict among bands, bounded by the longest wait.
    Decision 32 proposes ageing, and decisions 35 and 36 the order inside a band.

11. A full hold.
    Recommended: it refuses each new request that would take a ticket, and puts no ticket out.

12. An admission's new fields: `mode`, `priority`, `load_limits`, `queue_timeout_ms`, `queue_size`, `retry_after_s` and `share`.
    Recommended: as [The spec](#the-spec) lists them.

13. Each default: `mode: count-only`, `priority: { max: -1 }`, `headroom: 0`, `reopen: 0.9` and `share: 1`.
    Recommended: these.
    The longest wait, the cap and the retry range have none: they are an operator's promises.

14. The HTTP answer of a full hold and of a wait that ran out.
    Recommended: 429 with `Retry-After`, under two codes: `policy_hold_full` and `policy_hold_timeout`.
    The gateway's own queues answer 503 at a timeout.

15. The answer to a held request at a shutdown, and to one refused behind the close.
    Main answers a request that waits at its drain's end 503, `server_shutting_down`.
    Recommended: that answer, sent at the close with `Retry-After`.
    A code of the hold's own gives one event two answers.

16. The six series and the five log lines of [What an operator sees](#what-an-operator-sees), the series labelled by the admission's name.
    Recommended: all of them, the series read at a scrape.
    The shed's names `admission` and `admission-closed` are new too, wherever a shed's stage is counted: decision 24 has their cost.

17. A `model` label on the two load limit gauges.
    Recommended: yes.
    Without it an admission of many models shows no one pool.
    The cost: the crate's first model label, and a series for each model.

18. The start refuses a holding spec beside `--priority-scheduler-enabled`.
    Recommended: yes.

19. The start refuses a spec whose admissions' `queue_size` sum is not under `--max-concurrent-requests`.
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

26. What a binding's `admission` still reads.
    Recommended: a name, and the form main reserves.
    `{ enabled: false }` names none, and `{ enabled: true }` stays refused.
    So no spec that validates today is refused.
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

29. An admission's list `bands`: at most four entries, each for a range of bands inside `priority`.
    Recommended: yes.
    It is where an admission keeps the scheduler's words by class, and a plan's bindings still name one admission.

30. A band's own `queue_size` and `queue_timeout_ms`.
    Recommended: yes.
    The admission's two are the default of every band, and its `queue_size` bounds them all together.

31. A band's reserve, `reserved_share`.
    Recommended: a share of every load limit's ceiling, kept free but for a starved ticket, and no floor: a load limit's ceiling is no count of slots.
    The scheduler's road holds back only a reserve's unused part: it needs requests in flight counted by band, and preemption.

32. Ageing, `starvation_threshold_ms`.
    Recommended: yes, as the scheduler's threshold does it, with a ticket's end `aged` on the tickets' counter.
    A band that states none does not age.

33. A tenant's highest band.
    Recommended: a section `tenants` at the spec's top, at most 1,024 ids, cut by the engine ahead of every match, with one counter of cut requests.
    `"*"` bounds a request of no tenant too.
    Decision 8 stands beside it until decision 37's last step.

34. Preemption before the first byte.
    Recommended: later, on evidence that reserves and ageing do not serve a high band.
    It needs the wire's reserved `Preempt`, a host's word that no byte was sent, and a refusal of its own.

35. The word `queue_order`, in an entry of `bands`.
    Recommended: yes, with `fifo` as its default.

36. The orders that are built.
    Recommended: `fifo`, then `first-fit` with a reach of 32 tickets.
    `best-fit`, `smallest-first` and `tenant-fair` are listed, and the word refuses each until evidence asks for it.
    Every order but `fifo` requires a threshold.

Decisions 37 to 45 are the rows of [The road for the gateway's flags](#the-road-for-the-gateways-flags).
Each row's last cell is its recommendation.

Decisions 46 to 56 are the size's, the fit's and the word's.

46. A new term of a load limit, `sent.uncached_tokens`: a send counts at the prompt left to prefill, by the credit's rule and its two bounds.
    Recommended: yes.
    `sent.tokens` stays whole, and no spec that main takes changes.
    The other road, a `sent.tokens` that follows its profile's credit, is a marked break.

    A stage's rule refuses the term: it is a load limit's alone, the one name of a load limit that `has-room` does not take.
    A profile reads the prompt left to prefill under `sent.tokens` where it writes the credit, so the term there would be a second name for one count.
    The other road takes the term in a stage's rule too, as that second name.

47. A request's part on a load limit that reads the term: one request and its estimated uncached tokens.
    Recommended: yes.
    A request then adds to a load limit what its send adds, where the pick is the deepest holder.
    A send to a worker that holds less counts more than its booking.

48. The place of a binding's naming of holders: ahead of the load limits, for a held band's request on such a load limit.
    Recommended: yes, with its rows lent to the profile's stages as they are.
    A request that is not held pays nothing new.

49. A decode pool's load limit sizes a request at its whole prompt, and no load limit reads output tokens.
    Recommended: yes.
    Output is counted at a request's end, by a limit.

50. One fact of the request, its estimated uncached tokens, read by a load limit, a match and a rate limit under one rule.
    Recommended: yes, and with no name in a profile's rule.
    `has-room` judges one worker, and the fact is the deepest holder's.

51. A field of a match, `match.uncached_tokens`, with a lookup of the depth over the model's workers.
    Recommended: yes, and built first, with the fact, in a host's own process.
    The cost: every request of a spec that writes it pays that lookup.

52. One criterion of fit for every order: a ticket's part fits every load limit now, each load limit by its own size.
    Recommended: yes.

53. The meaning of `best-fit`: the candidate that leaves the least room on the tightest load limit that sizes a request.
    Recommended: define it so, and do not build it yet.
    The value `best-fit` of `queue_order` stays refused until evidence asks for it, as decision 36 says.

54. The word in the place of `lines`.
    Recommended: the first candidate of [A word for lines](#a-word-for-lines).
    The rename is piece 14 of [Build order](#build-order).

55. A word in the place of `limits`, beside it.
    Recommended: yes, in the same piece, as that section says.
    The kept shed name `admission-limit` stays.

56. A WARN where a spec reads the estimate at a read depth of 256 hashes or fewer, written or left to the default.
    Recommended: yes, once at the spec's start, with the depth said in blocks.

    At 256 blocks a long warm prompt reads as nearly whole, and nothing else says so.
    The cost: a spec whose blocks are large reads the WARN too, where 256 of them read deep enough.

## Build order

Each piece lands alone.
The crate comes first, count-only before enforce, and the wire late.
Pieces 8 to 13 are proposed with their sections, pieces 8, 11 and 12 are built in part, and piece 14 is built.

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
   It states the band and shows the series, and the engine logs a load limit's turns.
   Its start refuses a spec that reads a band it cannot state.
   A holding spec's two refusals come with piece 5.
   An operator can now set load limits on live traffic.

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
   In the crate, behind enforce: `bands` with a band's queue, its reserve and its ageing, then the section `tenants`.
   Each lands with its checks, the schema and its bench cells.

   Built so far: `bands`, with a band's `queue_size` and `queue_timeout_ms`, and the section `tenants`, in the engine that a host runs in its own process and that a controller runs.
   With no controller the gateway's cases hold a band's wait and cap, and under a controller its wait and the cap of the gateway's own tickets.
   No case of the gateway reads a spec's `tenants` yet.

   Built too: a band's reserve, `reserved_share`, in that engine.
   Under a controller one case of the gateway holds it, under `enforce`.
   No case of a gateway alone reads a reserve yet.

9. **`first-fit`**, behind the ageing of piece 8.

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
    A controller refuses a spec that states it, until piece 13.

12. **A load limit's new term**, with a request's part by the estimate and its bench cells.
    A held band's request takes its step inside its binding's naming.
    `first-fit` then reads that size, where piece 9 has it.

    Built so far: the term on a load limit of the `single` side, in a host's own process.
    The WARN of a read depth of 256 hashes or fewer is said for such a load limit too.

13. **Both under a controller**, whose frame already carries the prompt's tokens and its block hashes.

14. **The two new words**: one piece, a marked break of main, and no word of the wire.

    Built: the keys `load_limits` and `rate_limits`, with the series, their labels and the public names.

## Out of scope

- Putting out work that was admitted.
  `Preempt` and `admission.eviction` stay reserved.

- A rate limit in a spec.
  [A note](#where-a-rate-limit-fits) says where it fits.
  Its design is a page of its own, and the gateway's own limiter stays.

- An order among bands other than strict with ageing, and the three orders that [The order inside a band](#the-order-inside-a-band) lists alone.

- A second pool for a request that its first has no room for, and a share of an idle pool lent to another kind of request.
  [Two labelled pools](#two-labelled-pools) says what a later page must lift.

- A whole-request deadline by class, and the timers of a held stream.
  They are the gateway's.

- `Engine::decide`, the call of a host that writes its own rows: it issues no ticket.
