# Grand Central: design

How Grand Central is built: its parts, the data it reads and keeps, and what happens to a request.
It is written for a reader who knows the gateway and has not followed the work.
The README beside this folder is the user's first page (the gateway's three modes, how a decision works).
A policy document's fields stand on a page of their own, `crates/grand_central/docs/policy-spec.md`, and `crates/grand_central/REFERENCE.md` holds the rest of the guide.
This file is the design.

It describes the crate as it stands on main and what is planned.
It was read whole at commit `882be6f4f` (2026-11-22).
Four subjects were read again at commit `ce421ddd3` (2026-11-23): the gateway's option (sections 1 and 9), who sends a worker's data (4.3, 4.5, 10.1 and 10.2), the one engine (5.7) and a gateway under a controller (11).
Every part has one of three marks:

- **[built]**: on main as described.

- **[partly]**: on main in part.
  The text says which part.

- **[planned]**: not on main.

Section 14 collects the marks in one table.
Section 15 lists the decisions that are open, each with its options, their cost and one recommendation.
Section 16 is the order of work.

Paths without a crate name are under `crates/grand_central/src/`.

## Words used here

| Word | Meaning |
|---|---|
| worker | One inference engine endpoint that a request can be sent to. |
| worker list | The workers of one model that serve one role, in a fixed order. The gateway keeps its lists by role and protocol, and the controller by role alone. |
| classic | The gateway's routing policies of today (`--policy round_robin`, `cache_aware` and the others). |
| policy document | A YAML or JSON file that says how workers are chosen. The code calls it a policy spec (`PolicySpec`, `--policy-spec FILE`). Section 3. |
| profile | One way to choose: filters, then scorers, then one picker. |
| stage | A filter, a scorer or a picker. |
| binding | A rule of the document: which requests use which profile. |
| engine | The code that takes a document, a request and a worker list and answers with a decision. |
| host | A program that embeds the engine: the gateway, or the controller. |
| controller | The standalone service built from this crate. Gateways can ask it over gRPC. |
| decision | The engine's answer: a pick (up to four targets, best first) or a refusal with a reason. A target is one worker, or a pair's two. |
| lease | The engine's note that a decision's request is on its way. It ends when the request ends. |
| prefill, decode, encode | The roles of workers that serve one request in stages. |
| single request, pair, encode request | The three shapes of a request. One worker serves a single request. A prefill worker and a decode worker serve a pair. An encode request is a pair that also carries items for encode workers. |
| routing key | A value read from a request, where its binding says. Policies use it to keep the requests of one key on one worker. |

## 1. What it is

Grand Central chooses the worker that serves a request.

It is one crate, `smg-grand-central`.
Its core is the engine.
The same engine is meant to run in two places:

- inside the gateway process, in place of the classic policies;

- inside the controller, a standalone service that gateways ask over gRPC.

| Mode | Who decides | Who finds the workers and holds their data | Mark |
|---|---|---|---|
| Classic (the default) | the gateway's classic policies | the gateway | **[built]** |
| Engine in the gateway | the engine, inside the gateway | the gateway, in the same structures as classic | **[partly]** |
| Engine in a controller | the controller | the controller | **[partly]** |

On main the gateway calls the engine behind an option that is off by default (section 9).
It once called the engine through an earlier integration.
That integration was taken out first (stage 0 of section 16), so that the crate could be finished before the gateway depended on it.
The engine then came back as one change.

### The seven rules

Everything below follows from seven rules.

1. **The engine decides every request.**
   Where the engine is switched on, no request is handed to a classic policy and no classic policy object is built.

2. **One set of worker data in a process.**
   Workers, their health and their loads live in the worker crate's registry and load monitor.
   Cache records live in the kv-index crate's structures.
   The engine reads them in place.
   It keeps no second copy and runs no second discovery, probe or subscription.

3. **One engine.**
   The gateway and the controller run the same decision code over the same kinds of data.

4. **The host side is small.**
   A host builds the engine at start, calls it at one place for each request and tells it what became of the request.
   A host has no policy logic: it never asks which policy is running.

5. **Switched off, it costs a test.**
   With the option off no engine is built and classic's own selection decides.
   A request then pays two things: the test of the option where it is placed, and what the four placement functions and the load guard cost for carrying an answer of either side.
   That cost is counted for each policy in the gateway's decision bench and shown on the page of each change to those functions (section 13.2).

6. **Classic is the reference.**
   Under the document that a set of routing flags means, the engine gives the answer the classic policy gives.
   A difference is a defect, or a decision written in section 15.

7. **The crate first.**
   A behaviour is built and proven inside the crate, against classic's recorded answers and at classic's speed, before any host code is written for it.

## 2. The parts

```text
                     policy document (YAML or JSON, with a generation number)
                                      |
  +-----------------------------------v-----------------------------------+
  |  smg-grand-central                                                    |
  |                                                                       |
  |   document:   bindings  ->  plan  ->  profile                         |
  |                                        filters -> scorers -> picker   |
  |   engine:     one decision, one lease, the lease's events             |
  |   state:      what each policy remembers between decisions            |
  |               (rotation, hash ring, sessions, sent prefixes)          |
  |   controller: the gRPC service, election, replication  (a feature)    |
  +--------^-------------------------^------------------------^-----------+
           | read in place           | read in place          | read in place
  +--------+----------+   +----------+----------+   +---------+----------+
  |  smg-worker       |   |  smg-worker         |   |  kv-index          |
  |  worker registry  |   |  load monitor       |   |  cache records     |
  |  worker objects   |   |  load snapshot      |   |  (events, trees)   |
  +--------^----------+   +----------^----------+   +---------^----------+
           | filled by               | filled by              | filled by
     discovery, registration,   the workers' load       the workers' cache
     health checks              reports                 events
```

There are two hosts:

- **the gateway**: it already owns a worker registry, a load monitor and the cache records, because its classic policies use them.
  It hands the same objects to the engine.

- **the controller**: it owns a registry, a load monitor and cache records of its own, fills them itself and answers gateways over gRPC.

Dependencies point one way.
The crate depends on `smg-worker` and `kv-index`.
It does not depend on the gateway.

### The crate today, by size

A snapshot: the lines of each folder under `src/`, tests included, counted at commit `4ac871fd1`.
Later changes do not update these counts.

| Folder | Lines | Files | What it holds |
|---|---|---|---|
| `document/` | 21,614 | 15 | The policy document: its types, validation, the presets of the ten policy names, the conversion from routing settings, apply and roll back. |
| `engine/` | 80,067 | 67 | The engine, the profile runner (`framework.rs`, 20,369 lines), the request and worker types. |
| `policies/` | 12,568 | 12 | One file for each built-in policy. |
| `stages/` | 10,365 | 8 | The built-in filters, scorers and pickers and their table. |
| `tracking/` | 10,075 | 12 | The lease, its guard, the placement, the dispatch credit, the record of sent prefixes. |
| `store/` | 29,896 | 28 | The controller's in-memory store: worker records, leases. Its cache-event tables, counted here, have moved to the worker host since. Its load rows, counted here, have left since. |
| `service/` | 80,546 | 59 | The controller: the gRPC service, election, replication, discovery. |
| `worker_host/` | 18,895 | 19 | What lets a controller hold worker objects of the worker crate. |
| `load/` | 5,842 | 10 | A worker's load report as a stage reads it. The controller's own load poller, counted here, has left since. |
| `plugins/` | 16,296 | 21 | Runtimes for user stages in WebAssembly and over gRPC. |
| other | 498 | 4 | `lib.rs`, the binary's `main`, two small files. |
| **Total** | **286,662** | **255** | |

The engine (section 5.7) is `engine/in_process.rs` and the folder beside it: 33,581 lines with their tests.
The record writer and its tests are 3,354 more.

## 3. The policy document **[built]**

Moved to [`design-document.md`](design-document.md#3-the-policy-document-built).

## 4. The data the engine reads

Moved to [`design-worker-data.md`](design-worker-data.md#4-the-data-the-engine-reads).

## 5. The engine

Moved to [`design-engine.md`](design-engine.md#5-the-engine).

## 6. The lease and its events **[built]**

A lease is the engine's note that a decision's request is on its way.
For a single request it exists only where the document takes a lease event.
Where a stage takes one, every pick has a lease.
Where a count of sends is all that takes one and the document keeps no sample, a single request the one call decides has none, with no request made (section 5.6) or with the request the call built: its placement owes its send.
`sent` counts that send in every count of sends in force, by the function a lease's dispatch counts it by, with the same worker, rank, instant and size.
A count that credits a send's remainder (`spill.uncached_credit`, or an admission's load limit of `sent.uncached_tokens`) reads one thing more of a dispatch, what the decision says the worker holds.
A send owed under no lease states that share too, so a request the call built holds no lease under such a count either, and a count of a later document that credits a remainder counts what is left of it.
Under an admission whose load limits take the sends, the counts and those load limits may be all that take a lease event, in a document that keeps no sample.
There the place one pick decides for a single request the one call places has none either, and neither has a decision of that call with no request made.
The binding of the place one pick decides names no admission, or one that states limits alone, whose charge the pick is made behind.
No binding that names an admission has a decision with no request made.
The placement owes its send, which the load limits take by its worker.
A request the call built keeps its lease there, as a request whose binding names an admission with a load limit does.
Every other pick of a document whose counts alone take a lease event has a lease: a pair's, a request decided beside a shadow profile, and the pick of a host that takes its own decisions.
Where the session table alone takes one, a pick the table is told nothing of has none, a request with no session key among them.
The short path's pick is one of them (section 5.6).
A request that follows its key's settled pin on the short path has none either: its placement owes its send, which tells the table what a lease's dispatch tells (section 5.6).
A pair's first pick has one where a stage or a count of sends takes a lease event, where the session table takes one and the request states a session key, or where its request states a later decode.
An encode request's pick always has one.
On a controller every pick it answers has one on file: the leases on file are its count of requests in flight (section 4.2).

```rust
// tracking/lease.rs
pub struct Lease {
    pub id: LeaseId,
    pub kind: LeaseKind,
    pub side: Side,                      // Single, Prefill, Decode or Encode
    pub target_index: u8,                // which target of the pick it books
    pub booked: WorkerId,                // the worker it books
    pub generation: u64,                 // the document generation that decided
    pub session: Session,                // the request's session
    pub session_verdict: SessionVerdict, // copied from the pick
    pub issued_micros: u64,              // its decision's instant on the host's clock, 0 for none
    pub tokens: u32,                     // the token count the request stated, 0 for text alone
    pub chars: u32,                      // its text's characters, which `bucket` books by
    pub bytes: u32,                      // its text's bytes; `prompt_size()` as the facts'
}

pub enum Said {
    Dispatched(Dispatch, Instant),         // the request was sent to a target
    Completed(Outcome),                    // one side ended, with its outcome
    Released(Option<Side>, ReleaseReason), // given up before completion
}
```

```text
decide ──> lease issued ──> Dispatched ──> Completed
                │                └───────> Released (client gone, send failed, worker removed)
                └── never dispatched ──> Released when the host drops its guard
                                         (a controller releases one on its file 5 s after issue;
                                          a pair's decode side behind its prefill, at least 5 s
                                          after that prefill's end; no side of a pair while its
                                          host's encode is out)
```

A controller's deadline is the time to name a lease's first dispatch.
A host that sends a pair's prefill first sends the decode side issued with it when that prefill has answered.
So the file holds that side while the prefill is dispatched, as its booking stands in a gateway's own process.

The side has a whole deadline from the file's first pass behind the prefill's end.
A side that still waits is released at the first pass past that deadline.
A sweep passes over a file whose decider works, so neither pass has a latest time.
A side a decode call issued keeps the call's own deadline.

An encode request's host sends its items to their encoders first, and the pair when that encode has ended.
A host can say so: a `Dispatched` that names the encode side of the pair's lease.
The file then keeps the lease while its prefill waits, and no pass ends a side of it.
That holds with the decode issued beside the prefill, and with the decode chosen.
The word dispatches no side, books nothing and reaches no stage.

The hold ends at the prefill's own dispatch, at a release, and with the lease's gateway.
It has no bound of its own, as a dispatched side has none.
The crate's client says the word where it places an encode request by its controller's answer (`Asked::place`), so its host says nothing more.
In a host's own process no deadline runs, and nothing is said.

A host can send a request later than that deadline: it waited for something ahead of its send.
The release stands, and the file remembers a lease that release took off the file: a single's, or a pair's with no side in flight.
It remembers one for 120 seconds from the release, and the last 4,096 such leases at most.
A dispatch said in that time files the lease again (`store/memory/remembered.rs`).
Each side that waited is issued again and books its worker, and the stages hear that issue first, dated at the read of the dispatch's frame.
A pair is filed again by its prefill's dispatch, and the counts of sends take its decode at that issue (Decision 16).
A pair whose prefill had ended is filed again by its decode's dispatch: a decode sent later than its own deadline behind that prefill's end.
From there the lease lives and ends as any lease on file.
Past either bound the dispatch names no lease, and the request runs uncounted.
A release or a completion that names a remembered lease finds none, and ends what the file remembers of it.

A pair with a side in flight stays on file by that side, and the file remembers it too, inside the same two bounds: a decode a call issued while its prefill is held, or a prefill whose decode was sent first.
A dispatch of the side the deadline released takes that side up again on file: it is issued again, books its worker and is dispatched, and the stages hear its issue first.
Where the side in flight ends first, the lease leaves the file and is remembered as it left, so the dispatch files it again.
A release or a completion that names the released side says no send of it will come.
So does an end of the whole lease: a release of both sides, a record filed over it, or the end of its gateway.

One pair is not remembered: a pair with a side its host released as abandoned leaves the file as it did.
A lease filed again is told by that state.

The engine stores nothing about a lease.
The host keeps what it was handed and hands it back with each event (`DecisionEngine::say`).
The crate has a guard for that, `DecisionGuard` (`tracking/decision_guard.rs`): it holds one decision's lease, has `dispatched`, `completed` and `released`, and releases at its drop.
A controller keeps its leases in a file.
It lends a lease back from that file in the guard's form, so one rule tells a lease's events under either host (`lease_events::single`, `lease_events::pair`).
The host says who hears.
Behind a new document the stages that document kept of the ones that stood at the issue hear a lease's events of the kinds they name, and no stage it built new but for the part of one that hears on for a plugin (section 5.1): in a gateway's own process and on a controller alike.
Every count of sends in force takes the dispatch (section 5.1).
A file meets events no guard says.
An end is told once for each side of a pair that is still live.
A release of a decode side behind its dispatch names the worker that side went to.
It states the side's claim only where the side claimed that worker: behind a dispatch on another worker a release takes back no claim.

The session table knows a claim by its worker and by the instant its lease was issued under (`Lease::issued_micros`, the decision's `now_micros`).
An event of a lease takes back the claim that carries the same instant.
A later decision's claim on the same worker is dated later, so a refusal told late leaves it: the session's pins stay as that decision wrote them.
The crate's guard and a controller tell each dispatch and release of a pair under its first decision's lease, so a decode call there dates its claim by that lease.

A dispatch and a move at the cap write nothing into the session table when dated before the oldest date a decision read the key's current life under.
Neither does a decode call's date where the call's own instant is that old.
A pair's decode call reads under its lease's date.

A claim or a dispatch makes a key's entry where the table holds none of the key and has room, as behind a sweep at the key's end.
No read began that entry, so it has no such date: no word is dropped there as an older life's, and each is taken in the order it comes, as a gateway's sticky map takes each write.
An entry a claim makes takes its end and its recovery from its decision's rule, at that decision's instant, so a read before that end finds its pin.
An entry a dispatch makes takes neither: a decision's read finds no pin there, and the first read that writes the key starts it over.
A claim reads the pins as they stand, so a decision that read the key before can follow a pin written there.

A pin a gateway states behind a change of leader makes a key's entry too (section 10.1), where no life a decision began stands and no claim holds the key.
That entry has an end, so a decision's read finds its pin, and no read starts it over while the end stands.
It keeps no reader's date for that whole life: no word is dropped there as an older life's, and the key gives no room back.
A decision's read of it stands as a pin stated at the read's instant: a pin stated for a later request is written over it, and one for an earlier request is not.
A pin stated on a worker the key holds already moves the key's dates alone, as a request sent to a pin the key held does.

The table keeps the low 32 bits of the instant.
Two claims of one key on one worker that are dated alike read as one: at one microsecond, or a whole multiple of 2^32 microseconds apart.

A decode call that panics behind its claim dates nothing.
Its claim keeps the call's instant, and no event of the pair's lease reaches it.
It ends at a dispatch on its worker or with the key's idle time.

A lease that states no instant reaches a claim by its worker alone, and a stage that dates a dispatch by the lease reads it from 0.
A host that builds a lease by hand dates it by the `now_micros` of the decision its verdict comes from.
For the side a decode call issues, that decision is the decode call.

What an event does:

| Event | What the stages do with it |
|---|---|
| Dispatched | the session's pin follows the worker the request went to, unless the dispatch is dated before the oldest date a decision read the key's current life under; every count of sends takes it, whichever profile placed the request, but a pair's decode the counts took at its issue (below); scorers and pickers that asked hear it. A pick a sessions rule keeps from the profile moves the pin alone. A pin at its rule's cap moved already, to the worker under the cap that the request which met the cap was placed on: where that request was decided, or for a pair's prefill side where the pair formed (decision 13). The dispatch finds the pin there, or fronts the later target the request went to. A request placed on another worker at the cap moves no pin, and neither does a request whose key a full table gave no room. A decode call's claim may stand beside the claim its pair's first decision made for the key, with neither confirmed by a dispatch: the two are one lease's, and the lease goes to one of them. A claim a later request of the key made on the first decision's worker is that request's own, and the call's claim stands beside it as beside any pin. The lease's dispatch on the call's worker takes back the first decision's claim, and the key holds the worker the request went to, alone; a request that followed the first decision's claim ahead of that dispatch and is sent there behind it puts the pin back where it stood, while no write moved the pin that stayed. The table knows the lease by the call's worker and the claim's date: another request's dispatch on that worker reads as the lease's own where it states no instant or is dated alike. The lease's dispatch on the first decision's worker by its first pick's own word, behind a call that was taken back, takes back the call's claim. Any other dispatch leaves the two as it leaves any pin and claim, and a move at the cap onto the worker that leads the key's pins, made ahead of the lease's dispatch, ends what ties the two: that dispatch then takes back neither |
| Completed | scorers and pickers that asked hear the outcome (status, time to first token, tokens in and out, the cached part of the tokens in, duration). A plugin's record of it carries no cached part yet |
| Released | scorers and pickers that asked for it hear the reason. Under a sessions rule a commit that refused every target takes back the pin its decision claimed, and so does a release that says a late decision. Each does so on each side of a pair, and takes no pin a later decision claimed on the same worker. A pair's later decode, issued no lease, gives its claim back with its prefill, or with a release that names it alone: a controller's file tells that word, and a request's guard says none for a later decode its host gives up by name. On a controller's file a side a decode call issued stands in that later decode's place, and the release that ends the issued side gives the first decision's claim back as well where the call went to the decode that decision claimed |

A count of sends takes a send at its dispatch.
A pair's decode it takes earlier, where the side's issue is told: with its prefill at the pair's first decision, or at its decode call (Decision 16).
A host can pick a pair's decode and send it one prefill later, and the pairs decided meanwhile read that decode in the count.
A decode that stood chosen is counted at its dispatch, and so is one sent to another target than its pick's first.
A decode that is issued and never sent stays in the count until one of the ends below.

A count of sends holds a send until one of four ends: a load report of the worker sampled at or after the send (later by `sent_report_delay_ms`, where the profile sets it), the age `sent_ttl_ms` where the profile sets it, a membership change the count is told, or the rank's far bound.
The changes that end a worker's sends are its removal, its replacement under another id and, where a controller's store tells it, a change of its data-parallel width.
A list of the ids that stand (section 8.1) ends the sends of each worker it leaves out.

A rank folds what stands past 8,192 entries: its newest sends keep an entry each, and one or two folds hold the older ones.
A fold is dated at its newest send.
A folded send counts on, and a fold's sends end together, when a report or the age reaches that newest send.
Classic's history folds by the same rule (Decision 16), and the two part in these places:

- A rank whose folds hold 49,152 sends folds no more: where it would fold, it lets go the oldest sends outside its folds, down to 8,192 of them.
  Classic counts on.

- Sends that two threads date at one microsecond fold in the order of the threads' lanes, where classic folds them as they were booked.
  A copy keeps each send in its lane, and so folds as the rank it copies.

- A read that releases through the clock's origin reads as one of no report and seals no fold: its report was sampled there, or no later than `sent_report_delay_ms` behind it.

- A read that crosses a rank's first send past 8,192 can count that send and leave the fold's seal to the next read.

- A send can land behind a read made after its date: classic dates and books a send in one step.
  Such sends, where dated before a sealed fold's newest send, join that fold: the oldest first, one for each entry the rank holds past 8,192, while the folds have room.

- A fold that such sends joined can end sooner or later than classic ends the same sends.

These limits stand beside those places.
Each stood before the folds, the last at 57,344 threads:

- An instant is a whole microsecond, so a report reaches a send dated later in its own microsecond.

- A decision that reads a rank while it lets sends go can price the sends of no stated size among them at no tokens, for that read.
  A rank lets sends go at a release, and at its far bound at a settle.

- Two ranks whose waits round to the same 32-bit float tie.

- A send's size is held under 2^31 tokens.

- The word that counts a rank's sends has room while fewer than 7,168 threads record a send into that rank at one instant.

A sessions rule places some requests alone, behind the profile's filters and with no scorer or picker of the profile asked: it follows a pin of the request's key, or its own assignment places the key.
The rule says whether such a request is the profile's own (`rule_placed`).
Under `told`, the default, it is: the stages that name them hear its issue and its dispatch, every count of sends takes it, and its prompt is recorded as behind any pick.
Under `untold` it is kept from the profile: no stage hears its issue or its dispatch, no profile's count of sends takes it, and nothing takes its prompt: not the engine's record of sent prefixes, not a lent tree, not a lent placement map.
Where an admission with a load limit is on, the admissions count its send in a count of their own, which their load limits alone read.
A load limit reads that count as it reads a profile's count of sends: less each send whose request has ended ([the admission step](admission.md)).
The session's pin still follows its dispatch, and its completion and its release are told as any request's, so a stage matches an end by the lease's id.

The routing settings write `untold` for the sticky override's rule alone: a gateway's sticky map keeps a request it places from the gateway's policy.

The engine keeps the word on the pick, and one function reads it (`lease_events::stages_hear`) wherever it is asked, among them a single's lease words, the record's two writes, a pair's two writes behind its pick, the tree's store, and the hand-over of a pin followed by its own row.
Such a pin that is the profile's own goes through the lookup that names a request's holders with its answer made, so its prompt is recorded as a pin's the whole decision follows, unless the record of sent prefixes was told to forget a worker, or told the workers that stand, meanwhile: the pin's worker may be gone, and the prompt is stored for no worker.
A request is named no holder where its own profile reads none beside a profile of its model that reads them, and it has no such lookup.
An answer made ahead for it, a pin or a ring's walk, is returned as it stands, and nothing takes its prompt.
A controller asks the same function where it files a single request's lease, and keeps the answer on the lease's record (`LeaseRecord::untold`).
Where the answer is no, no stage hears that issue, and the dispatch the controller tells off the file moves the session's pin and reaches no stage and no profile's count of sends.
Its decision is the engine's own, so its record of sent prefixes follows the word too.

Each side of a pair is placed by a decision of its own, under its own session, so the rule may place one side alone beside a side its stages placed.
A pair's pick states a word for each side: its own for the prefill side, and its pairs' for the decode side (`Pair::decode_placing`).
The same function reads the side's word at a pair's dispatch, at its two issues and a later decode's, and at each side's write of where the prompt went.
A decode asked again states its own word of the decode side.
Where it names the decode its pair holds, by worker and rank, it keeps that pair's word: the decision that put the request there stands, and the call placed nothing, whether it followed the claim that decision made or its own stages found the decode again.
Its pick keeps the first decision's word of the prefill side for its guard and its host: the stages that hear the decode's issue are handed the pick ahead of that word.
A controller's file keeps a word for each side of a pair: the record's own for the prefill side, and the decode side's with that side.
So a controller tells each side of a pair by its own word, as a host that holds its decisions does.
It takes a document whose rule states `untold` under `pd-pair`.
No wire and no replication entry carries the word yet: a lease that a stock controller restores from a gateway's hello pages reads as one its profile was told of, each side of a pair's too.
The store's restore door files a record as its caller wrote it, and a pair's decode side with it.

Under the `epd` plan a rule runs on the pair's two sides the same way and places no item.
An item is placed by its side's policy, and the encode phase takes none of the rule's needs.
A host that decides in its own process names each side's count of the key's requests for an encode request as for a pair.

A controller takes a rule under `epd`, with a cap or with none, whichever word it states of what it places: an encode request's pair is filed as a pair's is, each side under its own word.
Under a cap its encode request's rows name each side's count by the leases it holds.

An encode request's pick states each side's word as a pair's does, also where the encode pass admits a side in part.
An item that is shed, queued or finds no encoder turns the request away behind its pair.
The encode pass then takes back the claims that pair's decision made for the key, each side's under its own session (`Engine::decide_encode_pair` in `engine/framework/encode.rs`).
The key's next request is placed again.
Decision 13 records how classic differs there.

A rule under `pd-pair` covers both sides, or the one side its `sides` names (`prefill` or `decode`).
Under `epd` the field names the sides of the plan's pair the same way, and the rule covers no encode side.
A side it leaves out is its profile's alone.
The rule reads, claims and writes no pin of that side's session.
A decision that places the side states the stages' word, a decode asked again apart (the next paragraph), and the side's shadow runs as under no rule.
One test holds it, where a side asks whether its rule places it (`Engine::places_side`).

Through the engine over worker lists, a decode asked again may name first the decode its pair holds, by id and rank.
Its list then keeps that pair's word of the decode side, on its alternates too, under whichever document the pair's decision ran (`Targets::decode_placed_as`).

The check refuses four shapes of the field, each by the field's path:

- a list under the single plan;

- an empty list;

- a side named twice;

- a name other than `prefill` and `decode`.

A fifth shape is a list that leaves out a side whose picker leaves the placement to the rule.
It is not in this build, by the path of that side's profile: a binding holds one rule.

The engine over worker lists keeps its session table across documents.
A document that takes a side out of the list leaves that side's pins there.
The rule that left the side out follows and renews none of them.
The sweep forgets each once its idle time has run out, as it forgets any pin.

The routing settings name a side for two pairs.
With the sticky override on, a side under `consistent_hashing` reads the routing key itself.
A gateway's sticky map leaves that role to its policy, so the override's rule names the other side.
And `manual` on one side of a pair has its rule written with that side named: the other side is placed by its own policy, as a gateway's routing places each side by its own.

The settings still refuse three pairs:

- `manual` on one side with the override on the other, which needs two rules on one binding.
  The refusal names three ways out: `manual` on both sides, `consistent_hashing` in its place, or the override off;

- `manual` on both sides under settings that differ as written: the two sides name two values, and the document holds one for every side;

- `manual` or `consistent_hashing` on one side with `prefix_hash` on the other, where the override's header list leaves the routing key header out: the two sides then read two lists of key sources, and a binding names one.

The session table takes no new key once it holds 4,194,304 keys.
A request of such a key is placed with no pin, until keys leave the table.

Upkeep, about once a second (`sweep`): expired session keys are removed, and the record of sent prefixes gets a bounded step of clean-up.
A record leaves the engine's map once no list's table holds it and it holds no worker's place.

Under the follow of a host's registry a record no table holds leaves with its places too, once no worker that stands states its model as its own or lists it by the id of a model card: the follow asks the registry behind its own step of the upkeep, and a record a table took during the ask stays.

## 7. The ten built-in policies **[built]**

Each classic policy name has a preset in the crate.
Every preset starts with the filters `healthy`, `not-overloaded` and `not-tried`.
In a pair, the prefill side adds `has-capacity` and the decode side adds `has-room`.

| Policy | Scorers | Picker | What it remembers between decisions |
|---|---|---|---|
| `random` | none | `random` | nothing: it draws from the decision's seed, and the one pick from the calling thread's own draw sequence |
| `passthrough` | none | `passthrough` | nothing: the first survivor |
| `round_robin` | none | `round-robin` | one counter for each worker list, which the one pick and a first attempt's whole decision both turn, at every list size; in a fixed table, one rotation for each set of surviving workers, which a refused turn, a retry and a request held to places turn (each names a set by its rows, so one set turns one rotation), and one for each pool whose draw is handed no list counter |
| `power_of_two` | `least-load` | `power-of-two` | a count of sends (section 6) |
| `least_load` | `least-load` | `best` | the same |
| `consistent_hashing` | `consistent-hash` | `best` | nothing where the host lends its ring and states the request's place; else one hash ring, of the workers its decisions have read; a request with no routing key and no client's value draws from the decision's seed, and its one pick from the calling thread's own draw sequence, eight draws at most |
| `prefix_hash` | `consistent-hash` by the routing key, else by the prompt's first 256 tokens, with a bounded-load rule; `least-requests` | `best` | the same ring |
| `manual` | none | `manual`, with a sessions rule | routing key to pinned worker, with an expiry; a request with no key draws from the decision's seed, and its one pick from the calling thread's own draw sequence, eight draws at most |
| `cache_aware` | `warmup-slice`, `prefix-affinity`, `kv-pressure`, `least-load` | `best` over a sample of 16 | the record of sent prefixes; the warm-up counters; the dispatch count of `least-load` |
| `bucket` | `bucket` | `best` | for each model, the ranges of prompt sizes each worker takes, and a time window of booked tokens; a single request draws from the decision's seed, and its one pick from the calling thread's own draw sequence |

Whether each preset gives classic's answer is section 13.

## 8. What a host does

Moved to [`design-hosts.md`](design-hosts.md#8-what-a-host-does).

## 9. The gateway as a host **[partly]**

Moved to [`design-gateway.md`](design-gateway.md#9-the-gateway-as-a-host-partly).

## 10. The controller **[partly]**

The controller is the binary `smg-grand-central`.
This section fixes the direction.
The switch is made in steps: 10.1 says what is on main.

### 10.1 On main

It starts from a policy document (a watched file, or a folder it keeps).
It serves gRPC on three listeners (gateways, operators, standbys) and HTTP on an admin listener (probes, version, metrics).
It elects a leader by a leader lease, held in the process, in a file, or in a Kubernetes Lease object.
That lease is not the lease of section 6.

A take of the lease stands above every term its election read or was told.
Three witnesses can show a leader a term its lease's record never did: a gateway's term floor, a standby's hello and the leader's own log.
The leader then leaves the lease, and the next take stands above that term.
A floor or a hello's term is believed within a range, and the terms one process moves this way have a budget.
The log's word is the replica's own: its take is left in its own step.

A term that leaves none to take above it is refused, whichever witness shows it, and the leader keeps its lease.

Its data stands in an in-memory store (`store/memory.rs`), in the worker crate's registry of worker objects and its load monitor, in the worker host's tables and in the engine's own tables:

| Data | Filled by | Note |
|---|---|---|
| worker records | the `RegisterWorker`, `PatchWorker`, `DeregisterWorker` calls, and the leader's own discovery | [below](#the-notes-of-the-data-row-by-row) |
| worker objects | the write of each worker record, in one step with it: a call's or the discovery's on the leader, the applier's on a standby | [below](#the-notes-of-the-data-row-by-row) |
| health | the worker crate's health checker over the worker objects, on the leader | copied into the records |
| loads | the worker crate's load monitor over the worker objects, while the replica leads: a poll every 10 seconds, and the load records on the workers' streams | [below](#the-notes-of-the-data-row-by-row) |
| cache index | a follower of each worker's cache events | [below](#the-notes-of-the-data-row-by-row) |
| leases | decisions | [below](#the-notes-of-the-data-row-by-row) |

#### The notes of the data, row by row

- worker records: discovery is behind a feature the image builds;
  a record it writes asks for the worker's cache events where the document in force at the find reads them for the worker's first model, and behind a document applied later the leader's discovery states that word again for the records it wrote

- worker objects: a second form of the same workers, of the worker crate's type;
  each states its registration's overload thresholds over one default, which its start states (8 queued requests and 0.8 usage by its flags' defaults), an external record's over none, as every record's is while the document in force switches the default off, and the load monitor judges by them while the replica leads;
  an object's status leads its record's, and a single request's decision reads the workers here

- loads: a single request's decision is given the monitor's snapshot where the document reads reports and keeps none;
  the store holds no load table

- cache index: an index in the worker host's KV tables (`worker_host::KvTables`), which the holder of the worker objects is handed;
  a decision reads it through the engine's two index traits (`worker_host/kv_read.rs`): for a single request of token ids of a model whose index holds a block, and on a pair's side beside the engine's own record of sent prompts, which can speak there for a worker the index holds no block for.
  On a pair's side the record can speak for every worker on a request given as text, or under a side's profile that reads the record alone (`source: predictor`).
  Under a tree index a single request reads no record, unless its profile is named no row and is handed its column whole.
  While the index holds no block, a single request of token blocks that is named its rows can be decided in the controller's own tree of sent prefixes (section 4.5)

- leases: not replicated to a standby: a replica that takes the lead learns a gateway's single leases and its pairs' from the pages behind its hello, where they list them;
  a lease that counts for its session key steps that key's count on its worker's object, which a controller's in-flight cap reads (10.2);
  a single request's session pins are the engine's own table, one for the store's life, and a replica that takes the lead restores the ones a gateway's pages list

The gRPC service (`crates/grand_central/contracts/grand_central.proto`):

| Call | For | On main |
|---|---|---|
| `Decide` (stream) | a gateway asks for one placement | [below](#on-main-call-by-call) |
| `Session` (stream) | a gateway reports dispatched, completed, released | [below](#on-main-call-by-call) |
| `WatchWorkers` (stream) | a gateway follows the worker list | [below](#on-main-call-by-call) |
| `RegisterWorker`, `PatchWorker`, `DeregisterWorker` | operators | served |
| `ApplyPolicySpec`, `GetPolicySpec`, `RollbackPolicySpec` | operators | [below](#on-main-call-by-call) |
| `GetSnapshot`, `Explain` | operators | [below](#on-main-call-by-call) |
| `Leader` | anyone | served by every replica |
| `Replicate` (stream) | a standby follows the leader | served |
| `StepDown` | an operator hands the leader's lease over | [below](#on-main-call-by-call) |
| `WatchRegime` (stream) | an autoscaler follows the overload word of each model and zone | served by the leader |

#### On main, call by call

- `Decide` (stream): served;
  the gateway's regular HTTP router asks it for a single request

- `Session` (stream): served in part: hello, dispatched, completed, released and a gateway's veto.
  The policy document is pushed behind every welcome where the controller holds one, and at each generation that enters.
  The gateway's answer is kept.
  A controller restores the single leases and the pairs' sides a gateway lists on the pages behind its hello, on protocol 3, and the session pins they list behind them.
  The reference link lists its single leases there and each side of its pairs', and its sessions' pins behind them, a pair's side's too.
  A hello says whether it and its pages state all its gateway holds (`Hello.resume`), and the reference link says so where its list is whole.
  Behind one that says so on protocol 3 and counts nothing, a controller releases each dispatched side it still holds of that gateway.
  A gateway under a controller's address says its hello on it, puts each pushed document in force and reports the requests its controller placed, and the end of one its own engine decided behind an ask.
  It says the veto of its own circuit breaker there

- `WatchWorkers` (stream): served by the leader, and by a standby while it is synced with its leader's log: the leader's rows and events, at the leader's places.
  A standby that is no longer synced ends its open watches as it refuses a new one

- `ApplyPolicySpec`, `GetPolicySpec`, `RollbackPolicySpec`: served where the controller keeps a folder;
  under a watched file an enforce and a rollback answer read-only, and a controller with standbys must use a file.
  An apply in audit mode is served under both: the spec it hands over runs as shadows beside the standing spec's bindings.
  Under a file it is written nowhere, and the file's next spec ends it.
  No dry run of an audit is served

- `GetSnapshot`, `Explain`: served by the leader;
  `Explain` only for decisions that were sampled.
  A standby that is synced with its leader's log answers three slices of the snapshot under its own name: the leader's worker rows and spec status, as the log told them, and its own cache index's summary.
  It refuses a request that names the health, the loads, the sessions, the leases or the gateways, whole and by the slices' names: they are its leader's own state, which no entry of the log carries

- `StepDown`: served by the leader: a bounded wait for one standby to hold the log's head, then the lease is released, and the answer comes once the replica leads no more.
  A named successor steps first: the wait is for that standby, and its name ends each standby's stream.
  The release states half a renew period, which a candidate that reads no name waits out

A `Decide` request of the single phase is decided on one of a fixed set of threads (the model picks the thread) by `InProcess::decide_without_lease`, over the list of the model's workers that the worker objects' registry publishes.
A pair's request at its prefill is decided there too, over the registry's two lists of its model.
Its answer carries a lease a side, or the prefill side's alone where its frame stated the later decode.

A frame's model is read as the worker crate's registry reads a request's.
A host states the wildcard `unknown` for a request that names no model.
An SMG gateway's regular HTTP router states the one model its workers name instead: for a typed request that names none, and for a body it streams through unread.
Where they name none or more than one, it states the wildcard.
A frame that states the wildcard is decided over the registry's lists of every worker: a single request's, a pair's and a decode call's alike.
Any other name is read as written, an alias with it.
A frame whose name nobody serves is decided over no list, and shed `NoEndpoints`.

A decode call that names a lease goes to the thread that keeps that lease's file.
One that names the pair's lease is decided behind the prefill that lease holds, by `InProcess::decide_decode_without_lease`, and its pick is issued under that lease.

A prefill request, or a decode request that names no lease, stands alone where its plan pairs no side of its phase: it is decided as a single request is, over the registry's list of its own phase's workers, and its lease is a single's.
The token count of a prefill-decode mode (section 3.3) is not decided this way: it is a single request over the prefill workers, the wire cannot say so, and a controller reads the single workers' list for it, which such a fleet does not have.

An encode request states its items on a frame of the encode phase (`DecideRequest.encode`), with a key or with none, and 256 keys at most.
A longer list is refused as out of range, and so is a frame of another phase that carries items: no frame with items is decided without them.
Such a frame is its pair's one request.
It is decided at the prefill phase, for both sides of the pair and for each item's encoder, by `InProcess::decide_encode_without_lease` over the registry's three lists of its model, with the holder's pair classes and its encode columns.
Its pick is issued as a pair's is, with no lease for an encoder, and its answer names each item's encoder beside the decision (`DecideAnswer.encode`).
The answers come in a pair's order, and a request with a key takes its encoders' list as a third list in it.

A decode asked again names its lease and states no items.
A frame of the encode phase that does not state `DecideRequest.encode`, and a decode request that names no lease under a pair plan, are answered `Busy`.
By the contract the gateway decides such a request locally (`crates/grand_central/contracts/grand_central.proto`) **[planned]**: the gateway's two pair routes ask for a pair's later decode, and its gRPC encode stage for an encode request and for that request's later decode.
No gateway asks for an encode request with an item that names its worker, yet.

The crate's own client states the items.
A handle asked over a link takes an encode request at the prefill phase, as the engine's entry takes it in process, with its items (`DecisionGuard::asked_encode`), and its frame states the encode phase.
A session key in its hash form crosses as the session's value under the encode phase.
The controller reads the key back under that phase, so the pair's session is the one the request has in process.
The items' one key crosses where the host states one, with a form or with none: one with no form still places the items as one, with no affinity, as in process.
The handle is a pair's, and it reads each item's encoder from the answer, in the keys' order.
The link refuses a frame whose items are out of range by the controller's own check and sends nothing, so no such frame ends its stream.

A frame states whether the request's own id handed its session key.
Where it says so, a controller's prefix ring places that request by its prompt, as a gateway's own process does (section 8.1).
The frame of a host older than that field says nothing, and under it the id's key places as any other.

A frame may state the number its request names its worker by (`DecideRequest.named_worker`): a single request's frame, one that stands alone at a side's phase, and a pair's.
Its host reads the number under the target source of its binding (section 8.2) and states it.
A text that is no number crosses as the widest number, which reaches no worker.
Under a document whose binding for the frame names that source, the controller counts as the one call does, by the same function.

For a frame decided over one list it counts from 0 and in the order of its own list, over the workers the asking gateway can be sent to.
Those are the places the gateway may take by its reach and its wires, that none of its standing vetoes holds back, and whose worker object is available by its own test.
The frame's one decision is held to the worker the number reaches.
The request goes to that worker or is shed with no endpoint, under `target-worker`: where the number reaches no worker, or that worker cannot take the request after all.
Where the gateway can be sent to no worker of the list, the request is decided as one that names none, and carries neither its session key nor its client's key.
It reads no place its frame states either: under `prefix_hash` the controller's own ring places its prompt.

A frame that states no number is decided as it was, and the frame of a host older than the field states none.
No encode request's frame is read for the number **[planned]**.
The one call of a host's own process holds an encode request to the worker it names (section 8.2), so the two doors differ for such a request.

A pair's frame states one number for its two sides, as one header gives a gateway's own process one (section 8.2).
The controller counts it as the one call counts a pair's, by the same functions, over the two lists as the asking gateway may take them: each side's places by its reach and its wires, the places its standing vetoes hold back as that side's mask, and each worker object's own test.
The frame's one decision is held to the places the count reaches: the prefill's and the decode's where both sides' profiles are the plain hash ring, and the prefill's alone where the decode's is not.
Where the decode's side alone is the ring's, the decision is lent the decodes the gateway can be sent to and counts the number itself, behind the prefill it picks (`Constraints::target_worker`).

A number that reaches no worker on a side sheds the pair with no endpoint, under `target-worker`, and so does a named worker that cannot take the request after all.
Where no prefill is counted, or none opens the pair, the frame is decided as one that names none, and keeps its keys.
Where every decode is over its thresholds and the binding steers such a pool, the decode goes by load and its number is not read.
A pair's frame that states no number pays one test of it.

A frame that states its later decode keeps that word (`DecideRequest.decode_later`).
Its decode side is filed chosen, with the one decode the held decision named: it books nothing and waits under no dispatch deadline.
A decode call behind it (`DecideRequest.decode_of`) is refused as one whose decode never stood chosen where the call's frame names its worker and the decode side of the binding reads the number, and the gateway sends the decode the first decision named.
The call is judged by the policy spec in force at the call, whatever spec decided the first frame.
A call whose frame leaves the number out is decided again as any pair's decode.

Every frame states its request's demands from protocol 2 **[built]** (`DecideRequest.demands`), an encode request's too.
The controller keeps the workers that meet them ahead of every stage, each side by its role's part.
Where an encode request carries an item, its encoders meet its runtime and its media's parts, and its pair every part but the media's.
With no item its pair is held as a pair's own.
The controller's count passes over a worker a demand leaves out, as a gateway's own process does.

The placing call's frame states the size of its request's body in tokens **[built]** (`DecideRequest.body_tokens`), over a session of any protocol.
A limit of tokens charges that size where the controller counts the request, and nothing else reads it: a decision places by the prompt's count, as before the field.
A request that states none is charged one request and no token.
So is one that a handle asks by itself: such an ask states no size.

A frame that demands vision is held to the workers that take images.
A registration states that bit (`WorkerSpec.vision`) **[built]**, the log's row tells it, and the handle sends that part as it sends any other.
A shed keeps its demand's stage through the handle, and six names of the engine's own: `binding`, `target-worker`, `decode-later`, `profile-override`, `admission` and `admission-limit`.
An encode request's later decode is declined under the third, and a request that names a profile its binding cannot take under the fourth.
An admission sheds a request at its cap under the fifth, and a limit of its admission refuses one under the sixth.
Any other stage reads `controller` there.
So do the encode pass's own stages, which name the shed of an encode request whose demand no encoder meets.
`wires` and `vision` also name the controller's own shed of a gateway's reach and of an encode request's media, as they do in process.
What a worker states for the other demands crosses already **[built]**: a registration states it and the log's row tells it, so a standby and a watcher hold it.
A worker that a controller finds states two of those facts by its own word **[built]**: whether it processes media by reference, and whether by the gateway's own pipeline.
The controller reads both of the worker's runtime, its wire and its `mm_processor` label, by the worker crate's rule.
A gateway's own selection reads a worker by the same rule: its file calls the worker crate's two functions.
A worker whose row states none meets no demand for media by reference or for a way to decide a constraint, and it takes a request of any size.
It meets a demand for a runtime by its row's wire number alone (`WorkerRow.wire_number`).

These things differ there from a gateway's own process (section 8.2).
The rule, the order and the named prefill are open under rule 6.
The booking at a dispatch and the refusal of a decode call stand only behind a frame that states its later decode.
The crate's placing call states it (section 11), for a pair that names its worker too, so the booking at a dispatch stands for such a request.
A handle its host asks by itself states its request's own word the same way (`DecisionGuard::asked`), over a session of protocol 2 or later.
That refusal stands with the decode call.
The crate's placing call makes it over a link (section 11), and such a handle makes it by its own call (`DecisionGuard::asked_decode`).

- **The route's rule is not asked.**
  It is the gateway's own code and no frame states it yet, so the number counts a worker that rule refuses.
  It ends when the rule crosses as section 11 plans it, and the count passes over the workers it refuses **[planned]**.

- **The order is the controller's list.**
  The number counts in the order the workers registered with the controller (10.2), and a gateway's own process counts in the order of its own list.
  It ends when a gateway under a controller follows the controller's list and keeps its order (section 11) **[planned]**.

- **A named prefill at its admission limit is not waited for.**
  A gateway's own process can wait for it (section 8.2).
  A controller keeps no gate: its count takes the prefill, and the gateway finds the limit.
  It ends when a controller keeps a pair's admission **[planned]**.

- **A later decode is booked at its dispatch.**
  A gateway's own process books the decode a pair names with its prefill.
  A controller files it chosen, as the contract has a later decode, and books it where a dispatch names it.

- **A decode call is refused whatever the first decision counted.**
  Where the first decision held no decode to the number (no prefill was counted or opened the pair, or every decode stood over its thresholds), a gateway's own process asks the decode again as any pair's.
  A controller refuses the call, and the gateway sends the first decision's decode.
  This is a named limit and no cure is planned: the lease on file keeps no word of what its first decision counted.

A gateway that decides by itself for lack of an answer (decision 6) counts over its own list by its own rule, so it can reach another worker than the controller's count reaches.

### 10.2 As designed **[partly]**

Rule 2 and rule 3 apply to the controller as they do to the gateway: one set of worker data, in the worker crate's structures, and the one engine.

| Data | On main | As designed |
|---|---|---|
| workers | records in the store, and worker objects kept in step with them | worker objects in a worker-crate registry; beside each, the code that keeps the objects holds what a registration stated and the object does not hold as stated (10.3); the membership log that watchers and standbys read stays |
| lists | a single request's decision reads the registry's published list of the model's single workers, a pair's, at its prefill and at its decode call, the lists of its two sides, an encode request's those two and its encoders', and a prefill or a decode request that stands alone the list of its own phase's workers | the registry's published lists by role and protocol, with the engine's value beside each (decision 10) |
| health | the worker crate's health checker over the worker objects, on the leader; each outcome moves the object, the store's record is told the status that stands, and a decision reads the object's | the same checker; a decision reads the object's own status; a gateway's veto on a worker stays in the store |
| loads | the worker crate's load monitor over the worker objects, while the replica leads, fed by its polls and by the load records on the workers' streams: a decision is given its snapshot where the document reads reports and keeps none, and reads the overload verdict on the object; the crate's own poller runs no more, and the store holds no load table | the worker crate's load monitor, publishing `LoadSnapshot` (decision 10). Every worker is judged by the thresholds its object states, so the loads of every worker the controller dials are read: no new cost against classic as it runs by default, whose gateway hands each worker of an engine the same two defaults and an external worker none at its registration, as a controller's objects state them. A gateway started with `--disable-load-monitoring` polls by need, and this monitor polls every group |
| cache events | an index in the worker host's KV tables, which a decision reads through the engine's two index traits | the kv-index crate's index, filled by the worker crate's collector |
| sessions | the engine's session table for a single request, one for the store's life | the engine's session table |
| leases | the store's lease tables, in memory, one for each deciding thread | stay: a controller must remember what it issued to gateways |
| decisions | a single request, a pair at its prefill, its decode call, an encode request that carries its items, and a prefill or a decode request that stands alone: `InProcess` over the registry's lists; a frame of the encode phase that does not state `DecideRequest.encode`, and a decode request that names no lease under a pair plan: none, the request is answered `Busy` | `InProcess::decide_without_lease` over the registry's lists, and `decide_encode_without_lease` over an encode request's three |
| discovery | the discovery crate through its host interface, registering and removing through the worker crate's job queue while the replica leads; behind a feature the image builds; a found worker is called with the worker key of the replica's start, which no row holds: every replica is started with it and hands it to the object of each row a discovery made | the same; a gateway's way to a worker's key is open (section 11) |

**Who sends a worker's data.**
Nothing changes for a worker.
It pushes its load records and its cache events on the stream its host opens (section 4.3), and here the host is the controller.
The controller runs the worker crate's collector and load monitor over its own worker objects, as a gateway does in classic.
A gateway under a controller opens no such stream (section 11).
On main the controller already opens the workers' streams with that collector, on every replica, and runs that load monitor while it leads.
The load records on the streams are handed to that monitor while the replica leads, and a standby drops them.
A gRPC worker that is not indexed streams its load records alone: the leader reads its load from that stream, and polls it only while its records are not fresh.
A worker that refuses that stream has none, and the leader polls it at every interval.
A standby holds that stream too, so a take finds it open.

The contract has no call that would push the same data to a controller.

What leaves the crate with that switch: the store's copies of the worker data that a worker object holds, and the adapters that write worker state into the store.
The crate's own load poller has left.
Some facts of a worker are not carried to its worker object today, and some stand there in a narrower form than a registration states: 10.3 names them and where they are kept.

**The first step, on main.**
A single request's decision reads the model's single workers in the order they registered, where the store's copy was sorted by id.
It reads a worker's status, its breaker and its stalled bit on the worker object, and the count of requests in flight there, which the store steps for each lease on file.
A record made of a worker object states one protocol and no zone.
The asking gateway's reach, its wires and its standing vetoes are stated to the engine as places of the list.
A deciding thread keeps, in a bounded table of its own, which of a gateway's vetoes are on a list's workers, so a frame reads no veto on a worker of another list.
Where the gateway dials a worker of that list, and its frame hints a subset of 0 or states wires that no worker the gateway dials shares, the controller sheds the frame itself, with no endpoint under `subset-hint` or `wires`, and the engine is asked for no decision.
The store keeps one engine object for its life and puts each document it applies in force on it, by `InProcess::apply`, the call of a host that keeps one engine (section 8.1, step 6).
The session pins, the record of sent prompts and the stages of a profile whose name and text did not change stand, with what they hold, under the rules of section 5.1, and the members that stand are told to the stages built new alone.
A decision runs under the document of the world it read: the list's value it asks, its lease, the stages told that issue and its shadow's count are that document's, whatever document is applied meanwhile.
A word of a lease on file is told by the document in force at the word, which on a controller is the one its store's standing world holds.
The teller reads that document off a world and never off the engine object: the store's writer keeps a replaced world its reader still holds, so a telling frees no stage of a replaced document on its own thread, and a hold of the engine's own document has no such keeper.
Between the engine's turn of an apply and the publication of the apply's world the standing world still holds the document before, and a word said there is told by it: no lease of the new document exists before its world is published.
A lease issued under an earlier document is told to the stages kept that name its word and to the session table, which is the one its claim was made in, and a lease of a generation above the document in force to no stage.
A document a later one replaced is let go by a thread that writes the store, the one that applies or one that publishes, and by no deciding thread.
That engine runs no task of its own.
The store tells it each word of its membership, so the record forgets a worker that leaves, is replaced, serves a model no more or takes another role.
The engine's upkeep runs at each pass of the presence sweep, a tenth of the grace period: once a second, the period of the engine's own task in a gateway's process.
A sessions rule's cap reads a key's requests on the worker object too: the store steps that count for the lease of each keyed request on file, a single's on its worker and a pair's on each side's worker, with a sessions rule or with none, under the session's number written as text.
The object's count of keys with a request in flight follows the same leases.
A registration, a drain or a deregistration is on the worker objects when its call answers: a decision behind the acknowledgment reads the fleet the call left.
A controller that starts over standing rows holds their worker objects before it serves.

A standby's applied records are on its worker objects when its applier goes on to the next event.
A replica that takes the lead holds its last leader's last change in them at once.

### 10.3 The controller's worker data **[partly]**

One worker's data stands several times in a controller, whole or in part.
The membership log tells the data once more:

| Copy | Where | Read by |
|---|---|---|
| the worker record | the store's table of records (`store/memory.rs`) | the code that keeps the objects, among its reads: a record's status where a leader's log tells it, and a first copy, for the status the log told of each record; and the store itself, for its published copy and the membership log's event |
| the worker object | the worker-crate registry | the health checker, the follower of cache events, a decision, and a watcher's, a standby's and an operator's first copy |
| the remainder: 20 of the 26 facts and one bit of a twenty-first, with the record's id and revision | beside each worker object (`worker_host/remainder.rs`) | a decision, for the record's id, whether the worker takes images, its wire modes and from where it is reached. A pair's classes read the worker's engine kind, as the worker crate reads a name it knows, and its pairing descriptor too, and for a record that states no descriptor the pairing facts its worker object derives of its labels. They read the prepared-input contract of the worker object alone. What the worker states for a request's hard demands is lent with the list, and a frame that states a demand is held to it. The follower of cache events asks here whether a worker's events are indexed: its signals stand here and its models on the object (`worker_host/kv_feed.rs:182`, through `Objects::row_of`) |
| the published copy: of a record its id alone, in a controller's list of the members and in a gateway's vetoes; with them the generation and the clock | the store | a decision, for its gateway's vetoes and to test its pick against the list of members; every other loader reads the generation; no row of a record stands in it and no request is decided over it. A pick's booking reads no copy: the lease's file asks the code that keeps the objects for the worker's count, and keeps the handle it is answered |
| the membership log's event | `service/replication/log.rs` | a watcher behind its first copy; a standby |

A leader's write of a record is decided over the worker object since step 1 below, and the table follows it.
The object leads a status too since step 3, and the table is told it.
The object leads a first copy's facts since the last part of step 2, and the log its statuses.
After the switch the object leads: a worker's data stands once, as its worker object with its remainder beside it, and the log still tells it.
The remainder is the copy that stays.

Step 4 below takes the table of records apart.
It has ended the second copy of the facts **[built]**.
The records themselves end later, with the published copy, whose list of members is written from them.
The published copy holds no row of a record, and a status change makes no publication.
A gateway's vetoes stand in it once a gateway, by worker id **[built]**: it holds no pool by model and role.
Its membership build is ended **[built]**: a join's write puts its worker's id into the list of members, and a leave's takes it out with the worker's vetoes, each in the world that write publishes.
A join and a leave are in force when the write answers.
No window holds a write back, and no call publishes, wakes or waits.

**What stands beside an object [built].**
`RowRemainder` (`worker_host/remainder.rs`) holds what a registration stated and the worker object does not hold as stated.
The code that keeps the objects writes one with every object it builds.
`Objects::row_of` gives a worker's whole record back from the object and its remainder, with no read of the store's table.
A decision reads the remainder's facts, among them the record's id, whether the worker takes images, its wire modes and from where it is reached.
A pair's classes read the worker's engine kind, as the worker crate reads a name it knows, and its pairing descriptor too.
A record that states no descriptor is read by what its worker object offers a partner: the pairing facts the object derives of the record's labels and engine kind, as a gateway reads them of its own worker.
A host that keeps worker objects reads the prepared-input contract of the worker object alone.
Where the object states none the worker has none, whatever its row's descriptor states.
So a descriptor can neither hide, replace nor outlive the contract its worker states.
A decode decided behind its prefill pairs by the class its prefill's worker has at that call.
So a pairing fact patched between the two can pair the held prefill with a decode that it could not pair with when it was sent.
A controller's lease keeps the revision of its prefill's row, as the pair's first decision read it, and a decode call that finds another takes no worker.
A gateway's page states no revision, so a lease that a new leader restores from one keeps none, and its decode call takes no worker either.
Either call is shed under `prefill-gone` with no stage asked, and the pair keeps its first decode.
A host's placement keeps the worker object that its first pick placed the prefill on.
Its decode call over a list that lends that object no more takes no worker either, and is shed the same way.
A host that asks a decode through a guard of its own hands no object, and that call finds the prefill by its id.
The controller's door lays no descriptor, since its log holds none, so a controller's workers pair by their labels; its reading of a worker's spec lays the pairing protocol and the KV connector the spec holds among those labels.
The controller's registration calls decide a write over a whole record read back (step 1 below).
Of the 26 facts a worker's record holds:

- Six stand on the object whole: the address, the role, the models, the labels, the cache block size and the bootstrap port.
  So does the status.
  The remainder holds one of the six too, the models as the record stated them.
  A gateway's refresh of a worker's cards sets the object's and writes no record, and a write decides by the models the record stated.

- Nine stand twice, in a narrower form on the object and as stated in the remainder; of the engine's address the remainder holds one bit, whether a registration named one.
  The rank and the width share a line:

| Fact | On the object | What the object cannot say |
|---|---|---|
| the engine's address | the address the object dials, where that is not the worker's own | whether a registration named the worker's own address as its engine or named none |
| rank and width | a width above one, and a rank unless the worker is its engine whole | a width of one or of none, and a rank stated beside either |
| the wire modes | the one protocol the object speaks | the other protocols of the set |
| the engine's kind | the runtime the worker crate reads the name as | a name that crate does not know, and a known name as it was written |
| the health policy | the checks in whole seconds, each threshold at least one, off where the controller cannot dial the worker | a part of a second, a threshold of none, and the policy of a worker built with its checks off |
| the overload thresholds | where a program asks for them, as the controller's does, an engine's worker's own over the program's defaults, and its own alone for an external worker or while the document in force switches the defaults off | which of them an engine's worker stated |
| the drain window | the window in force | a window stated equal to the object's default, which reads back as none |
| the HTTP version | the version its host dials it by: HTTP/2 where the record states it and the host's own clients are built for HTTP/2 upstreams | what the worker answered where its host dials another way, and HTTP/1.1 apart from none found |

- Eleven are not carried to the worker object: the incarnation, the zone, the pairing facts, the encode offer, vision, the admission window, the priority, from where the worker is reached, how its signals arrive, the demand facts and the number a controller told of its runtime and transport.
  The remainder holds the eleven, with the record's id and revision, who registered it and when.

Five of the eleven have a place of the object's own that a record does not fill.
The object's priority is unsigned where a record's is signed.
The object derives its pairing facts when it is built, and its admission window too, from a label.
Its cards state context windows of their own, and its `mm_processor` label states how it processes media by reference: both are demand facts.
Its `supports_vision` label states whether it takes images.

Of the five a found worker's row takes the last two.
It takes the widest window its cards state, where it is dialed over gRPC and every card states one above 0.
It takes whether the worker processes media by reference, and whether by the gateway's own pipeline, of the worker's runtime, its wire and its `mm_processor` label.
It takes the image bit of the `supports_vision` label: no images where the label says `false`, images for any other value and for no label.

A fact leaves the remainder when the worker object gets a field that holds it as stated (decision 10).

**Behind the switch [partly].**
Four steps, each small:

1. **[built]** A leader's write of a record (a registration, a patch, a removal) is decided over the worker objects, by the code that keeps them, in one turn of its own behind the door's.
   It reads the record back from the object that stands, decides by the registration rule, builds the object of the record the change leaves, tells the store the decided change, and puts the object in the registry.
   So the object stands when the write returns.
   A removal tells the store first too, and takes the object out behind the store's yes.
   Behind that yes, until the object's end, the lists still lend the worker, and its count reads zero.
   The code that keeps the objects counts the write for that moment.
   A controller's decision that reads the count takes no worker that is no member of the store: under the world the write published it names the leaving worker on no target.
   A decision that reads no count, as a host's own does, can still pick it.
   A controller's decision files no lease for a side it issues on a worker whose slot neither its world nor the store's lookup names.
   Where nothing else ended the decision, the request leaves as `Busy` with no reason, which the contract has its gateway decide.

   The table of records follows on a leader as it does on a standby, by one body.
   The membership log is told the record the write handed that body, ahead of the table's write, and the event of such a write tells no record read from the table.
   The revision an event tells is the keeper's, of the write that made the record.

   The record before a write is handed too: the record a change in place is laid over, a removal's record, and the old life that a key's next life replaces.
   The store keeps no record of a member its keeper writes **[built]**.
   It reads the handed record, and holds it to the member's key and revision: the key stands in the store's index, the revision in the member's entry.
   A record a write takes out is told as the keeper read it back, in the status the log last told of the record.
   A standby's applier hands the record before its applied change the same way, read back from the object.

   The table still gives an event three things:

   - The first is the status the log last told of a record.
     A handed record is told in it, and a status event names it as the status its record left.
     It is the log's own word, which the member's entry holds for the log, beside the revision its record stands at.

   - The second is for a change that a host hands the store itself through `MemoryStore::follow`: the record before it, and the models of a status.
     No product code calls it.
     The store keeps the records that call lays, and those of a snapshot laid through `MemoryStore::restore_from` or `MemoryStore::watch_from`, and reads them back.
     A host that keeps its records hands that record with the change (`MemoryStore::follow_handed`).
     The store keeps none of them, and gives such a write its status alone.

   - The third is the record before a standby's applied change, and the models of a status it applies, where that record has no object: a record the store kept, written around the keeper.

   A member that the keeper or `MemoryStore::follow_handed` wrote takes no change through `MemoryStore::follow`: the store kept no record of it, and the change is not written.
   A status of it by that call is written where the store tells no log, and not where it tells one.
   A snapshot through the two public calls that drops it files nothing of it, and its key's session pins leave at once.
   Where such a snapshot holds its key again under a new id, the key's session pins leave as well: the store kept no record to tell the worker by.

   The instant a record changed in place was admitted at, and the kind of a change in place, are read off the record before: a resize is told where its width differs from the laid record's, whatever kind the writer handed.

   A status event holds no record.
   It names the models its writer handed, or the table's record's where it handed none.
   They are the one fact a reader of a status reads, for a watch that asked for some.
   A leader's keeper hands them off the worker object, under the hold that reads the status, and a standby's applier in its turn **[built]**.
   A watch that a synced standby serves reads those entries, and so does a watch of the leader it becomes.

   The store keeps no record to hold the handed models against.
   In a controller they can differ from a cut's record in one window: a cut is laid in two steps, the store's restore and then its objects, in one turn of the keeper.
   A keeper's own status write takes no turn, so it can fall between the two.
   It then names the standing object's models, where the cut's record is another history's under the same id and revision.

   A second writer is the other way to such a difference: of an object's facts, as said below, or of the table around the keeper.

   Two more reads in that body reach no event: the test whether a key's next life is the same worker, for its session pins, and the models a registration takes its worker off, which the stages are told.
   Both read the record before, by the models that record stated.
   The remainder keeps those beside the object, since a gateway's refresh sets the object's own.

   In a controller the code that keeps the objects alone writes a worker object's own facts, so the record a change in place writes to the table is the object's record read back whole, less its status: the member's entry keeps the log's, and the object's is told behind the write.
   A second writer of an object's facts in a controller would break that, as a gateway's refresh of a worker's models is one in a gateway.

   The locks in their order: the door's turn, the keeper's turn, the store's membership lock, and no lock of the store over a write of the registry.
   The store takes a decided change only where the record it was decided over still stands at the revision the keeper read, tested under the membership lock: a write that landed between the two is never written over, and the keeper reads no record behind the refusal.

   A first copy is cut from the objects in the keeper's turn, the last part of step 2.
   Since step 3 a status is the object's word: a drain and a connect signal write the object and tell the table, a key's next life starts in the status its worker object stood in, and a call's answer waits on no follow.

   A change the store refuses lays nothing new: a refused write reads no record of the store, and a refused removal leaves its object as it stood.
   A record with no object waits for a cut laid whole, and its key's registration through the keeper is refused until then.
   It is one a store took as a decided change around the keeper, or one the store took and the registry did not get.
   A standby and a watcher also lay it at the next event that tells its record and that the store takes.
   The store takes that event where it kept the record: one written around the keeper.
   Of one the registry did not get it kept none.
   A change over it comes with no record and does not fit, and its follower starts again from a cut.

   Where a removal unwinds, in the store's write or behind it, and the store holds the record no more, the code that keeps the objects runs the object's end, a second time where it had begun.
   A fault of that run stops there, and its payload is released.
   Once that release returns, the caught unwinding is resumed.

   A change that moves a fact the object holds builds the object again: the new object takes the standing one's place under its id, with its running state, as the code that keeps the objects does today for a record that changed.
2. A standby applies the leader's events to its own worker objects **[built]**.
   A call reads the record that stands from the worker objects **[built]**.
   A gateway's watcher hands its watch's events to its own worker objects **[built]**.
   A watcher's, a standby's and an operator's first copy is cut from the objects and their remainders, with the status the log last told of each record **[built]**.

3. No health outcome is judged over a record.
   It moves the worker object, whose status leads, and the record is told the status that stands, for the log and a first copy **[built]**.
   A connect signal and a drain are written the same way **[built]**.
   The store's own machine for a health outcome is deleted **[built]**.
   A decision reads the object's status, as a single request's does on main.

4. The table of records is taken apart in removals.
   The second copy of the facts, the two conversions between a record and an object, and the task that follows the table are deleted.
   The removals come in this order.

   First the store's log of its changes **[built]**, then a cut's read back **[built]** and the store's own write entries **[built]**.
   Then its read entries with its own cut **[built]**: the reads by a key, of all records and of one record by its id are deleted with that cut.
   A host reads a record, and cuts a first copy, off the code that keeps the objects.
   A host that keeps none reads no record of the store.
   Last come the store's reads of the record before a write **[built]**: of a member its keeper writes the store keeps a revision and a status, and no record.
   A record that `MemoryStore::follow` or a public snapshot call lays stays in the store, for that call's next change.
   No product code lays one.
   The members' entries stay for the published copy's list of members, and go with that copy.

   The task is deleted **[built]**: the calls a record is written by are public, a host of the worker objects writes through them, and a served controller hands the code that keeps its objects.
   A record a store took as a decided change around the keeper gets its object where a cut is laid whole.
   A standby and a watcher also lay it at the next event that tells it.
   No task lays it.

   No turn that takes the controller's own store starts with a read of its table **[built]**: a write call decides over the object that stands, a call's read and a first copy read the objects, and a standby's applier lays its leader's event.
   A turn of the keeper's own reads no log of the store's changes **[built]**: a refused write reads no record, and a cut laid whole lays the cut's own records, then reads the status the table holds for each.
   No host follows the store **[built]**.

   The second copy of the facts is deleted **[built]**.
   The code that keeps the objects holds a cut's record against the record read back off its object and its remainder.
   Models set on an object since its build read back as set, so a cut whose record states others builds the object again.

**One rule for a registration's write [built].**
What a registration makes of the record under its address is one function beside the other membership rules (`WorkerRow::laid_over`, `store/membership.rs`): from the record that stands and the facts stated, the change and the record it leaves.
The code that keeps the worker objects decides by it, over the record read back from an object (step 1).
The store writes the decided change by the one body a standby's applier writes a leader's change by (`MemoryStore::decided`).
The store's own write, which decided by the rule over the table's record, is deleted.

**A standby's events through the worker objects [built].**
A standby's applier hands each membership event of its leader's log, and each restore, to the code that keeps the worker objects (the first part of step 2).
For an event with a record that code builds the object, hands the store the event at its place in the log, and puts the object in the registry where the store took the event.
A removal's object leaves the registry where the store took the removal.
A record changed in place keeps the instant it was admitted at.
A status the leader tells is written to the table and laid on the object in the same turn.
A restore is the store's restore and the lay of the cut's own records in one turn of that code.
No record of the table is read back to lay an object: each record's told status alone is read, by a read of the store's that copies no record.
A record of a watch's snapshot whose object stands keeps the instant it was admitted at: that code states it before the store takes the snapshot.
A first copy is cut from the objects, by the last part of step 2.

**A call reads the worker objects [built].**
A registration call reads the record that stands before it writes: the record under an address, the record under an id, and an engine's records.
It reads them back from the worker objects (the second part of step 2), in the turn of the code that keeps them.
So a call's test and the write behind it read the record from one copy, and a call that waited behind another writer reads what that writer left.
A record read this way carries the status its worker object states (step 3).
An engine's records are found by the list of ranks kept beside the objects, where the store passed over every record under the membership lock: that read of the table is deleted.

**A first copy from the worker objects [built].**
What a watcher starts from, what a standby is restored from and what an operator reads are cut from the worker objects and their remainders (the last part of step 2), in the turn of the code that keeps them.
Every writer of a record's facts holds that turn from its decision to the log's telling.
The store's own entries for a registration, a patch and a removal are deleted.
A decided change handed to a store around that code takes no such turn: no product code hands one so.

A copy reads the log's place and the store's epoch in one hold, and no record of the table.
So a copy holds each record the log told at the copy's place, and none it did not, beside every writer that holds the turn.
A record the store took and the registry did not get is in no copy until it is laid (step 1).
One a store took as a decided change around that code is laid where a cut is laid whole.
A standby and a watcher also lay it at the next event that tells it.

A copy's statuses are the ones the log last told at its place, and not the objects': an object can stand one tell ahead of the log.
The store keeps what the log last told of each record's status, beside its epoch.
A copy reads the log's place, the epoch and those statuses in one hold of the membership lock, which it holds for one status a record and for no record.
A copy takes no object's lock.

Three writes move the log's place outside the keeper's turn, and a copy stays whole beside each: a status tell changes no fact, and a generation's apply and a term's start change no record.

The told status has seven readers: the next status event, for the status a record moved from, the event of a record changed in place, which carries it, the event of a record a write takes out, which is told in it where its writer handed the record, a first copy, a tell the store refused, whose object takes it back, and a standby's applier or a watcher, which lays it on the object.
The seventh is a status event the store follows: it is written only where its record stands in the status the event left.
No decision reads it.
An operator's read of a few records is read as a first copy is cut, in the keeper's turn and with each record's told status, and the store's own read for it is deleted.
The store's own cut of its table is deleted too.
The cases read the table by a road of their own, which ends with step 4.

**A watcher's events through the worker objects [built].**
A gateway's watcher hands each event of a controller's worker watch, and the watch's first copy at its last page, to the code that keeps the gateway's worker objects (the third part of step 2), as a standby's applier does.
So the object of a record stands when the event that told it returns, and the host of the watcher follows nothing behind the watch.
A first copy keeps the object of a record that stands through it.
The store's two entries for a watcher, a told change and a first copy, have no caller in the product but that code.
A told status goes by a door of its own, which the first entry hands it to and that code calls directly.

**A record another gateway alone reaches [built].**
A watch tells every record, also one that names another gateway as the one that dials it.
A watcher on a link tells that code its gateway's own key first, from the session's welcome.
Such a record then stays in the copy with no worker object in the gateway's registry, so the gateway's own engine places no request there.

**An object's status leads [built].**
On the replica that leads, a status is written on the worker object and the store is told it (the first part of step 3).
A probe's outcome goes to the worker registry's own health machine, which moves the object.
The code that keeps the objects then tells the store the status that stands, under the object's own lock, through one entry that asks the writer's lead under the membership lock.
A move the store takes no word of is taken back in that same turn of the object's lock: the object takes the status its record holds or, where no record stands for it, the status it left.

A registration call's connect signal and its drain go through that entry too, with the word of the call's term.
The store is told first, and the object moves where the store took the status.
The store tells the journal first, with the call's term.
The journal compares that term in the same turn of its lock that stamps the event.
Where the log has left the term, it takes no event, and the store moves nothing.

A call's write of a record goes with the call's term too: a registration's write, a patch and a removal.
The store tells the journal first and moves its tables behind the journal's yes.
Where the log has left the term, nothing moves, and the call answers that the replica does not lead that term.
A removal's object leaves the registry behind the store's yes, so a removal that is refused leaves the object as it stood: the same object, under the same id.

A probe's verdict, a health driver's connect signal and the settle behind an overload switch name no term.
Each writer's lead is asked last under the membership lock.
The journal stamps the status behind that ask, with the term its store leads then or with none.

The log's term is as fresh as the election's last word to it.
A call whose term ended while its write waited writes no status, and its drain answers that the replica does not lead that term.
A connect signal that was not written is sent again by an upsert of the same registration.
Equal facts write no record.
The signal goes with the word of that call's own term, to a worker whose checks are off and which is neither ready nor draining.

The replica's own registration sends that signal too, in the turn of its write and under its term, for each record the write registered and for a URL's next life, checked or not.
Its job dialed the worker and read its models, as a gateway's registration does before it turns its worker ready.
So a found worker is ready at its registration's end, and the probes judge it from there.
A record the write left or changed in place keeps its status, and a worker of the host-local wire waits for its handshake.
A control call's record with its checks on was dialed by nobody: it is pending until a probe passes.

A replica whose first take finds no record in its store leads a list that nobody has proven: its registrations are still to come, and a record may wait for its probes.
The store holds one word for that list, said at the take ahead of the term's rise, and the word goes one way.
The list is unproven from that take.
It is proven once a record stands, none is pending, and no record and no status has been written for 5 seconds: the task that wakes the worker watch's streams looks once a second while the word stands.
It is proven 120 seconds after the take whatever the records read, and each reader holds the word to that bound itself.
A first take over a record leaves the list proven: a standby holds its leader's records and their statuses.
A later take of the replica turns nothing.
A leader that gives its lead up and takes it again, as one does where a gateway states a term floor above its term (section 5.3), proved no record by that: its list stays unproven for the rest of the first take's 120 seconds.
The leader does not know which registrations are still to come, so a worker registered behind the proof is told as an event.
Section 11 says what a gateway sees while the list is unproven.

The locks in their order: the object's own, then the store's membership lock.
No holder of the store's lock takes an object's, and no decision takes one.

From the table to an object there are two ways, each of a told status.
A standby's applier and a gateway's watcher lay each status their leader tells, the status of each record it tells, and each status of a first copy.
A tell the store refuses gives the object the status its record holds.

The code that keeps a controller's objects follows no log of its own store: if it did, two moves in a row could end with the object at the older one.
The store judges no health outcome: its own machine for one is deleted.

A lease keeps naming its worker by the record's id, never by a place in a list: a gateway reports on a lease later and across membership changes.

## 11. A gateway under a controller **[partly]**

Moved to [`design-gateway.md`](design-gateway.md#11-a-gateway-under-a-controller-partly).

## 12. User stages **[partly]**

Moved to [`design-hosts.md`](design-hosts.md#12-user-stages-partly).

## 13. How it is proven

Rule 6 says classic is the reference.
Rule 7 says the proof is inside the crate.

A gateway may run a document that names a builder's own stages: the builder hands its stage table at the start, and the supplied document is checked against that table (section 12).
Such a document has no classic twin to be compared with: rule 6 speaks of the document that a set of routing flags means.
Its proof is a case of its own (rule 7).

### 13.1 Classic's recorded answers

A *sheet* is a file of recorded lines: for one set of workers and one request, the answer the classic code gave.
A *recorder* is an ignored test beside classic's own code that runs it and writes the sheet.
The sheets are in `crates/grand_central/tests/classic/sheets/`.
A crate test replays each line through the crate and compares.

On main: 24 sheets, 642 lines.

| | Sheets | Lines |
|---|---|---|
| replayed and passing | 23 | 637 |
| recorded, replayed by nothing (`constraint_decider`) | 1 | 5 |
| replayed through the engine (`InProcess`) | **10**, and 31 lines of `prefix_hash` | **227** |
| replayed lines held to an answer of the crate's own, not classic's | | 6 |

A replay of all twenty decision sheets through `InProcess` over worker objects is in work and not on main yet.
On main ten sheets and 31 lines of `prefix_hash` replay through it.
The ten are the three hard-demand sheets (`retry_wire`, `media_refs`, `context_window`; 28 lines), `sticky_rank` (8 lines), `encode_pair` (75 lines), `pair_named` (23 lines), `pair_sticky` (25 lines), `sticky_families` (14 lines), `ruled_turns` (8 lines) and `ruled_pair_turns` (15 lines).

The replay in work was run locally on 2026-11-22, on main (`096c0f5ea`), over the 408 lines that recorded a decision then.
They are 397 of the 560 lines that point 1 below counts today, and the 11 of a rank sheet that has left with its rule.
The engine answers 286 as classic recorded and 28 differently, and 94 cannot be asked yet.

Of the 94, 25 are declined because the request states a hard demand, 16 need a word a request cannot state, 52 are encode requests and 1 is refused at validation.
Runs with one input left off the worker objects (the requests in flight, the load reports, the status, the ring) lose lines, so the replay can fail.

Five things follow, and they are the first work of section 16.

1. **Only the three hard-demand sheets, `sticky_rank`, `encode_pair`, `pair_named`, `pair_sticky`, `sticky_families`, `ruled_turns`, `ruled_pair_turns` and 31 lines of `prefix_hash` (227 lines) go through the engine** in main's own tests.
   The other replays of a decision sheet call the decision function over hand-built candidates.

   Twenty sheets (560 lines) record a decision, and each has to replay through `InProcess` over worker objects.
   The other four (82 lines: `overload` 25, `pair_index` 31, `minimum_tokens` 18, `sticky_rank` 8) record an answer of the host.

   The engine reads the overload verdict that the host's load monitor wrote on the worker object.
   It is handed each prefill's partners with a pair's two lists.
   It names the rank a worker registered, never one of the ranks behind a worker that stands for all of them.
   In a host's own process those answers are classic's own code, which stays, so the 82 lines hold there with no replay.
   For the two rank sheets that rests on a rule of the gateway's change (section 9.2).

   On main `pair_index` replays through the pairing rule a controller derives its pair classes by (`PairClasses::derive`), `sticky_rank` replays over rank objects through `InProcess`, and `overload` (25 lines) replays as recorded through the worker crate's load monitor, built as a host builds it, where the worker is one object for all its ranks.
   Eleven of its lines answer differently where each rank is a worker object, by the one rule stage 4's line names (section 16).
   `minimum_tokens` (18 lines) replays as recorded through the rank cache of that load monitor, where the worker is one object for all its ranks or the object of its one rank.
   No test replays it through the engine's pick among rank objects, which stage 4's line counts (section 16).
2. **23 lines were held to the crate's own answer** (`minimum_tokens` 10, `overload` 6, `sticky_rank` 4, `prefix_hash` 2, `manual` 1).
   The 16 of `minimum_tokens` and `overload` were held by the old engine's store.
   The 6 of `overload` replay as classic recorded now, through the host's load monitor (point 1).
   The 10 of `minimum_tokens` replay as classic recorded now too, through that monitor's rank cache (point 1); three of them are rules of the scorer and the picker, which the engine shares where it picks among rank objects.
   The 4 of `sticky_rank` are held the same through `InProcess`, by the ring and the picker.
   The other three were the engine's.
   The 2 of `prefix_hash` differ from classic there too (a key folds whole blocks).
   One of them turns in the crate on a ring its caller lends (decision 3).
   The other measures which tokens are in a prompt's head, which is then the caller's recipe: it is proven at stage 3, by a gateway test of classic's own function.
   The 1 of `manual` replays as classic recorded now: a sessions rule runs on the two sides of a pair, each side by its own session and under its own cap.
   One answer under a cap differs from classic's, by decision 13 (section 15): the engine moves a prefill side's pin where the pair forms, and classic where it selects the prefill.

   Each of the 23 is made equal to classic or named as an accepted difference: two in stage 1, one at stage 3, the 20 in stage 4.
3. **Five policies have no sheet over a healthy pool**: `round_robin`, `random`, `passthrough`, `least_load` and `consistent_hashing`.
   Their only recorded lines are over pools in trouble.
   New recorders are decision 2.

4. **One limit on "as classic recorded".**
   A pair's refusal names its side in the engine's answer (`Shed::side`).
   The four pair sheets that hold a refusal have theirs compared by reason and by role, where classic names the role.

   They hold 54 recorded refusals on 27 lines, and all 54 agree on both: the pair's decision judges one list for its refusal, as classic's selection does (section 8.2).

   The limit: the 12 ring lines of `all_vetoed` name their workers by the key's order on the engine's own ring.
   They prove the walk past a vetoed worker, not that a key lands on classic's worker (decision 3).
   With a ring its caller lends, the 12 answer as recorded over hand-built candidates (`the_classic_ring_rows_replay_on_a_ring_their_caller_lends`).
   That the lent ring is classic's own is proven at stage 3.
5. **Decision 3 (a) parts the `prefix_hash` sheet in two.**
   31 of its 47 lines say where their requests stand on a ring: 30 list their workers in a request's ring order and one has nothing to hash.
   They replay on a ring their caller lends and hold their recorded answers, the held ten-token line among them.
   That replay calls the decision function over hand-built candidates.
   Through `InProcess::place` over worker objects, with the ring lent and no place stated, the 31 hold their recorded answers too: the engine cuts each request into its heads and the line's ring answers for each (`the_classic_prefix_hash_rows_replay_through_the_one_call_with_no_place_stated`).
   The other 16 measure which tokens are in a prompt's key (15 lines) or how 2,000 prompts spread over eight workers (1 line); the second held line is one of the 15.

   With a lent ring a request's place is the host's to state, so these 16 test the host's recipe.
   In the crate they stay on the crate's own ring with its own hashes, which a caller that lends no ring still runs: 15 hold classic's shares, as on main, and one is held apart.

   A gateway runs that ring for some requests, among them a shadow profile whose live profile reads the ring too, by another word: such a shadow is lent no ring (`Engine::unlent`).
   A single binding's shadow beside a live profile that reads no ring is lent it, and stated its own place.
   So is a pair side's shadow where neither live side reads a ring: two that cut a request by two head rules are each stated the places of their own heads.

   Classic's key recipe and its ring lookup are functions that classic and the lender both call (`PrefixHashPolicy::ring_key` and `HashRing::walk_from` in `model_gateway/src/policies/`), and gateway tests place the policy's own requests through classic and through the engine, worker for worker (`model_gateway/tests/unit/routers/common/placement/tests.rs`) **[built]**.
   A gateway test that puts all 47 lines through both is not written **[planned]**.

Hosted CI's first test line of the crate enables the feature `client`.
It takes `controller`, which takes the feature the engine is behind, so that line runs the engine's own tests.
Decision 11 says how this was closed.

### 13.2 Speed

Classic's cost is counted in the gateway's decision bench: instructions for one decision, for each classic policy at 8, 64 and 512 workers.
That count is the mark the engine has to meet.

The crate's bench of the engine over worker objects is `crates/grand_central/benches/in_process.rs` **[built]**: a cell is one document over a host's worker lists, with the request its callers make.
Every change to a policy shows its cell before and after, with classic's count beside it.

### 13.3 On a cluster

The engine has run beside classic on a cluster twice: 72 engines, 1,024 clients, single requests in conversations of several turns.
"Same worker" is the share of a conversation's next turns that went to the worker of the turn before.
A controller has run on a cluster too, with gateways under it and over mock workers: the last part of this section.

**Through the gateway's option, 2026-11-23.**
One gateway ran with `--grand-central` off and with it on (section 9.3), over the same fleet.
With the option on, the engine ran the document that the routing flags mean.
For `cache_aware` on the earlier head the flags themselves made it.
For the other rows it was supplied as a file: the document the earlier head's gateway prints for those flags, with its profile renamed.
Two builds of the change that brought the engine back were run, both before it merged: an earlier head, and the head that merged as `4da61bd83`.
A run measures 480 seconds behind a warm-up of 120, with no bursts.
No request failed.
A cell is the mean of its side's runs.

| Policy | Build | Runs a side | Who decided | Requests a second | First token p50 / p95 / p99 ms | Same worker |
|---|---|---|---|---|---|---|
| `power_of_two` | earlier head | 3 | classic | 302.15 | 397.02 / 661.99 / 803.00 | 0.0157 |
| `power_of_two` | earlier head | 3 | engine | 302.19 | 397.66 / 662.58 / 802.89 | 0.0157 |
| `least_load` | earlier head | 2 | classic | 301.80 | 363.17 / 573.02 / 678.75 | 0.0160 |
| `least_load` | earlier head | 2 | engine | 302.46 | 364.60 / 577.24 / 688.19 | 0.0163 |
| `cache_aware` | earlier head | 2 | classic | 420.03 | 207.15 / 420.97 / 522.69 | 0.9963 |
| `cache_aware` | earlier head | 2 | engine | 419.55 | 207.93 / 424.22 / 528.68 | 0.9964 |
| `cache_aware` | merged head | 2 | classic | 420.28 | 207.18 / 423.07 / 525.23 | 0.9965 |
| `cache_aware` | merged head | 2 | engine | 419.43 | 208.10 / 422.53 / 527.16 | 0.9965 |

A difference is told apart here when it is larger than each side's spread: the largest of a side's runs less its smallest.
The spreads stand in parentheses, classic's first.
With two runs a side, told apart means seen twice, not proven.

- `power_of_two`: not told apart on any measure of the table.

- `cache_aware` on the merged head: not told apart on any measure.
  The engine served 0.85 requests a second fewer, inside classic's own spread (1.44 and 0.42).

- `cache_aware` on the earlier head: the engine served 0.48 requests a second fewer (0.11 %; 0.38 and 0.10), and its p99 was 6.0 ms later (1.15 %; 2.67 and 5.26).
  Its p50 and p95 are not told apart.

- `least_load`: the first token is later with the engine, by 1.4 ms at p50 (0.39 %; 0.84 and 0.24), 4.2 ms at p95 (0.74 %; 1.44 and 0.58) and 9.4 ms at p99 (1.39 %; 5.47 and 1.13).
  The requests a second are not told apart.

One measured run of the earlier head is left out of the table.
Under a supplied `cache_aware` document that head applied no cache event: 397.97 requests a second, same worker 0.8942.
The merged head applies them, as its rows show.

Those runs held no pair, no encode request, no bursts, no other policy and no controller.

**Through the earlier integration, 2026-11-22.**
One run for each line, through the gateway integration that stage 0 took out.
It showed the faults of the engine's own record of sent prefixes (section 4.5), under a document whose prefix stage reads that record alone.
The two-tree lines ran on a build 32 commits later than the others, so their speed is not proven to be the record's alone.

| Load | Who decided | First token p50 / p95 ms | Same worker |
|---|---|---|---|
| steady | classic, by cache events | 207.95 / 423.78 | 0.9960 |
| steady | engine, by its own record | 240.55 / 532.34 | 0.8944 |
| steady | engine, record as two trees (a closed draft) | 206.41 / 420.10 | 0.9979 |
| bursts | classic, by cache events | 480.34 / 848.99 | 0.9982 |
| bursts | engine, by its own record | 834.53 / 1497.56 | 0.5150 |
| bursts | engine, record as two trees (a closed draft) | 482.12 / 853.12 | 0.9988 |
| steady, the record beside cache events (a 90-second look) | engine, by its own record | 359.44 / 578.56 | 0.0647 |
| steady, the record beside cache events | engine, record as two trees (a closed draft) | 208.81 / 424.85 | 0.9970 |

In the steady run with the old record, 12,050 of 12,936 next turns moved where the earlier prompt was 14,000 tokens or more, and 1,881 of 139,710 where the later prompt was under 13,000.
Classic ran with cache events in every line; its own token tree was not run on the cluster.

The two-tree record costs memory: the gateway held 380 to 839 MiB in the steady run with it, against 282 to 476 MiB with the old record, and 283 to 707 MiB against 250 to 425 MiB under bursts.
It is bounded by the tree's size bound and the time between two eviction passes.

**Under a controller.**
One controller ran with one gateway under it, and with three where a line says so, over mock workers: no time below is a model's.
Two builds of main ran: `39b1c1f16` for the limit of 240 requests a minute, `46bd3ac71` for the rest.
Each result is one run, counted over a measured window after a warm-up.

One tenant flooded a limit of 240 requests a minute by tenant, while three other tenants each asked 119 to 136 a minute.

- One gateway, `enforce`: the flooding tenant got 240 answers in each of four whole minutes.
  Each of its 1,511 refusals in those minutes was a 429 under `policy_rate_limit_exceeded` with a `Retry-After` of 1 second, and no other tenant was refused.
  Between the controller's first and last read of those minutes, 239 seconds apart, its counters moved by 2,384 passed and 1,501 refused.
  The clients' rows of the same seconds count the same.
- One gateway, `count-only`: nobody was refused, the flooding tenant got 1,298.2 answers a minute, and the controller counted 4,214 requests under `would-refuse`.
- Three gateways, `enforce`: the tenant got 240 answers across the three in each of three whole minutes: one limit for all three, not one each.
  With a `share` of 0.333 written it got 240, 241 and 240: the controller's count reads no `share`.
- Three gateways, `enforce`, the `share` of 0.333, and the controller's pod deleted under the load: every answer of the run was a 200 or the limit's 429.
  Each gateway decided by its own engine for 18 to 19 seconds, and its own counter passed 143 to 148 requests and refused 13 to 15.
  The tenant got 653 answers in the whole minute of the change, against 240 in the minute before it and 239 and 241 in the two after it.
  Three counters passed its requests in that minute: the old controller's, then the gateways' own, then the new controller's, and a counter starts full.
- A limit of 60 requests a minute, one client: 60 answers in each of two whole minutes.
  Each of its 118 refusals carried a `Retry-After` of 1 second, and each of the 118 requests it sent after that wait was answered.
- A limit of 120,000 tokens a minute, eight clients that each asked 2,000 prompt tokens a request: 45 and 47 answers in two whole minutes, and 952 refusals.
  That is fewer than the 60 a minute that 2,000 tokens a request would give: the run kept no token count, so what a request was charged was not read.

A hold ran over six mock workers that each ran eight requests at a time; the controller read their load every ten seconds.
One admission held the bands below 0 at a capacity of 8 a worker, over the workers' running and queued requests and the controller's own sends.
Its longest wait (`queue_timeout_ms`) was 60 seconds, its `queue_size` 500 requests, and its `Retry-After` 10 to 30 seconds.
A bulk tenant in band -100 sent from 48 clients with no pause between requests.
An interactive tenant in band 0 sent from 16 clients, 15 with three gateways, that paused one to three seconds.

| The hold | Bulk answers a minute | Bulk refusals | Interactive first token p50 / p95 ms |
|---|---|---|---|
| `count-only` | 1,087.0 | 0 | 432.04 / 2,323.77 |
| `enforce` | 286.7 | 0 | 26.83 / 948.34 |
| `enforce`, three gateways | 285.0 | 0 | 27.22 / 886.39 |
| `enforce`, the controller's pod deleted under the load | 258.8 | 4 | 26.87 / 623.53 |

- Under `count-only` the controller refused nobody and counted 2,156 requests under `would-hold`, every one in band -100.
- Under `enforce` the controller held every bulk request of the window on a ticket: 860 held, none passed at once, and nobody refused.
  Each of the 813 tickets that ended in the window ended by its turn.
  A ticket waited 8.09 seconds on average, the waits' sum over the tickets' count, and the bulk tenant's first token came at 8,164.09 ms p50.
- Three gateways shared one hold: each gateway's bulk requests were answered 94 to 96 times in every whole minute.
- A longest wait of 2 seconds, the bulk tenant alone: a wait that ran out was refused at the longest wait and not before.
  The run's 223 refusals were each a 429 under `policy_hold_timeout` after 2,003 to 2,028 ms, with a `Retry-After` of 10 to 30 seconds.
- A `queue_size` of 4, the bulk tenant alone: a full hold refused at once.
  The run's 216 refusals were each a 429 under `policy_hold_full` with a `Retry-After` of 10 to 30 seconds.
  A refusal of the measured window took 2.2 ms at p50, and the controller never held more than 4 tickets.
- The controller's pod deleted under the load: the gateway decided by its own engine from 2.2 to 15.2 seconds after the delete, and under the controller again at 16.2 seconds.
  It placed no bulk request by itself in that gap: its own metrics count 48 requests held on tickets of its own.
  In each of the 14 seconds in which its own engine decided, the requests that began were the interactive tenant's alone.
  All 126 interactive requests of the gap were answered.
  Of the 48 bulk requests in flight or waiting at the delete, 44 were answered and 4 got the 429 under `policy_hold_timeout` at the longest wait of 60 seconds.
  Each of the 4 was answered at its next try.

In each run above but the two that deleted the controller's pod, the controller decided every selection of the measured window.

With no admission, a load tool sent requests for a prefill-decode pair to three gateways under the one controller, at a fixed rate.
At 63,999 requests a second across the three, no request failed.
The three gateways' `smg_router_request_duration_seconds` read 0.65 to 0.76 ms at p50 and 1.09 to 1.26 ms at p99.
That series times a request in a gateway's pair router, from before its placement to its answer, with the ask of the controller and both mock workers' answers in it.
The controller used 1.11 cores.
The gateways' own engines decided 646 of the window's 4,060,620 selections; in a run of the same step before it, 4,480 of 4,223,976.
The controller's `smg_grand_central_decide_busy_total` and `smg_grand_central_decide_budget_outlasted_total` stayed at 0 through both runs, and a gateway keeps no count of why it decided by itself.
The runs give no cause for those selections.

A limit by tenant of 1,000,000 requests a minute, over 1,024 tenants, was compared with no limit.
Each side ran two steps at 31,998 requests a second, and no request failed.
Each cell below holds the two steps.
The CPU and the bytes are a request's, with the controller's idle use taken off; the bytes are what its network interfaces received and sent.

| The controller | CPU a request, ms | Resident memory, MiB | Bytes received a request | Bytes sent a request |
|---|---|---|---|---|
| With no limit | 0.0199, 0.0197 | 49.6, 49.9 | 316.6, 320.93 | 226.33, 226.3 |
| With the limit | 0.0203, 0.0201 | 50.5, 50.2 | 329.77, 333.65 | 228.59, 229.26 |

## 14. Status

| Part | Mark | What is missing |
|---|---|---|
| The policy document: profiles, bindings by model and phase, plans, a binding's shed word and its refusal of an overload number, routing key, sessions | **[built]** | |
| A binding's overload switch (`overload.enabled`) under worker objects | **[built]** | |
| Bindings by a fact of the request: its prompt size, its estimated uncached tokens, tenant, priority or a header (`match.prompt_tokens`, `match.uncached_tokens`, `match.tenant`, `match.priority`, `match.header`) | **[partly]** | [below](#what-is-missing-part-by-part) |
| A binding that holds its workers to labels (`match.labels`) | **[partly]** | [below](#what-is-missing-part-by-part) |
| A session id issued by the engine (`issue_session_id`) | **[built]** | [below](#what-is-missing-part-by-part) |
| `canary` | **[partly]** | [below](#what-is-missing-part-by-part) |
| An `admission` switched on | **[partly]** | [below](#what-is-missing-part-by-part) |
| A request that names its profile (`override: allowed`) | **[partly]** | [below](#what-is-missing-part-by-part) |
| `shadow`, `explain.sample` | **[partly]** | [below](#what-is-missing-part-by-part) |
| The ten presets and the conversion from routing settings | **[built]** | |
| A worker's `policy` label names its model's policy | **[partly]** | [below](#what-is-missing-part-by-part) |
| The stage interfaces and a builder's own stages | **[built]** | |
| The engine over worker lists (`InProcess`) | **[partly]** | [below](#what-is-missing-part-by-part) |
| `round_robin`, `random`, `passthrough`, `least_load`, `power_of_two` on that engine | **[partly]** | [below](#what-is-missing-part-by-part) |
| `cache_aware` on that engine | **[partly]** | [below](#what-is-missing-part-by-part) |
| `consistent_hashing`, `prefix_hash` on that engine | **[partly]** | [below](#what-is-missing-part-by-part) |
| `manual` and sticky sessions on that engine | **[partly]** | [below](#what-is-missing-part-by-part) |
| `bucket` on that engine | **[partly]** | [below](#what-is-missing-part-by-part) |
| Prefill-decode pairs on that engine | **[partly]** | [below](#what-is-missing-part-by-part) |
| Encode-prefill-decode on that engine | **[partly]** | [below](#what-is-missing-part-by-part) |
| The lease and its events; the guard | **[built]** | |
| The host contract of section 8.2 (`place`, `Placement`) | **[partly]** | [below](#what-is-missing-part-by-part) |
| The crate's bench of the kept engine | **[built]** | |
| The gateway as a host | **[partly]** | [below](#what-is-missing-part-by-part) |
| The controller: service, election, replication, document apply and roll back | **[partly]** | [below](#what-is-missing-part-by-part) |
| The controller on the one engine and the worker crate's structures | **[partly]** | [below](#what-is-missing-part-by-part) |
| The controller finding its own workers | **[partly]** | [below](#what-is-missing-part-by-part) |
| A gateway under a controller | **[partly]** | [below](#what-is-missing-part-by-part) |
| User stages in WebAssembly and over gRPC | **[partly]** | [below](#what-is-missing-part-by-part) |

### What is missing, part by part

- Bindings by a fact of the request: its prompt size, its estimated uncached tokens, tenant, priority or a header (`match.prompt_tokens`, `match.uncached_tokens`, `match.tenant`, `match.priority`, `match.header`): built where no second profile that reads a ring stands unnamed by every binding and by every request, no shadow names a profile that reads who holds a prompt, no routing key names a target source, and the profiles that read who holds a prompt for one model's requests are named the same rows, or read rows of their own in a host that asks by the placing calls (`StageRegistry::asking_by_placing_calls`), which keeps a table of holders for each;
  two bindings one model's requests can take may read a hash ring by two rules, a prompt's heads at two depths or its heads beside the routing key, and so may a binding's shadow and a profile a request names, under a host whose requests are stated the places of their own binding's profile: one that lends no ring, one that asks by the placing calls, as an SMG gateway does, and a controller, whose frame states one list by the profile that decides its request;
  what makes such a request asks its places on a lent ring of the request's own binding, a gateway keeps a frame's places by the profile that decides its request, a controller reads them by that profile too, and a shadow of another rule than its live profile is lent no ring;
  a frame states the one list that the deciding profile's word reads, the routing key's own place or the places of the prompt's heads: that profile is the request's own binding's, or the one the request names;
  under a binding whose own profile places a routing key by its own text a named request's frame states that key's place alone, and the controller's own ring places a prompt named to `prefix_hash` there;
  under a host that lends its ring and makes its own requests the profiles one model's requests can be decided or asked by read a hash ring by one rule, and in every host so do the two sides of one `pd-pair` or `epd` binding and a canary beside its binding's own profile;
  a match by the estimate (`match.uncached_tokens`) is built on a binding of any plan, in a host that asks by the placing calls, off the model's index of cache events alone, a pair's and an encode request's over the prefill list, whose decode decided again states the count of the request's first call, beside an admission that holds requests too, whose ticket keeps the depth a request's estimate read to its turn, and beside `override: allowed`, where the lookup of the binding that takes a named request takes its one estimate, and is refused through a served controller, whose frames carry no estimate;
  built under the `pd-pair` plan and the `epd` plan too, by any other of those fields in a host's own process and through a served controller, where the bindings one model's requests can take state one plan and one overload block, no side of the plan reads who holds a prompt, and a side reads a hash ring only where its binding names no canary;
  two bindings of either plan may name a decode profile each, beside a canary too, two `epd` bindings may name an encode profile each, and a binding of either plan may say `override: allowed`, a `pd-pair` binding beside a pair's canary too;
  two bindings of either plan may list labels of their own: each of a pair's decisions holds its sides to the labels of its request's own binding, and an encode request's holds its three lists to them;
  a `pd-pair` binding's `canary` stands there, and the canaries of those bindings may name a decode profile each: a later decode of a canary's pair runs the canary's of the binding its own call's request finds;
  a `pd-pair` binding's shadow and an `epd` binding's stand there by side, in a host's own process and through a served controller, where no side's shadow reads who holds a prompt or a hash ring: each of a pair's decisions, an encode request's too, asks the shadows of its request's own binding;
  not built: a `canary` on an `epd` binding there;
  a document that states such a field beside one of those is refused as not in this build, by the path of what stands beside it;
  a sessions rule stands beside such a field on a binding of one profile, on one of the `pd-pair` plan and on one of the `epd` plan;
  over a catalog that says its host keys a request by the request's own binding (`StageRegistry::keying_by_binding`) the bindings one request can be taken by may name two keys, and a binding of any plan may state a routing key, where the key is read off the binding that takes the request, and a decode decided after its prefill and an encode request's pass find that binding too;
  over any other catalog they name one key, which the read by the model answers (`AppliedSpec::key_sources_for`), two of them that name two keys are refused by the later binding's `sessions` path, with the earlier binding's place, and a routing key by its own path;
  a shadow stands there on a binding of one profile, under every catalog, and decides behind the binding the request's decision finds;
  the gateway says the word in the sum of the placing calls (`StageRegistry::asking_by_placing_calls`), and the stock controller says it by its clients' word: a decision takes the key a client's frame states, and a client that reads a key's sources by the model states none for a model whose bindings name two keys and whose first binding asks such a fact, so no request of that model is pinned;
  `match.tenant` and `match.priority` are taken over a catalog that says its host states the fact: the stock controller says both, over what each client's frame states, and the gateway says the tenant and the band, with its priority scheduler on or off, of a single request, of a pair and of an encode request

- A binding that holds its workers to labels (`match.labels`): built for a binding of every plan, in a host that decides through the engine over worker lists and whose catalog says so (`StageRegistry::holding_labels`): the stock controller says it;
  the labels choose no request, a worker carries every one, and a request none of whose workers does is shed with no endpoint under `binding-labels`;
  under `pd-pair` and `epd` each list of the request is held on its own, and the shed names the side of the first list the labels leave nobody;
  an SMG gateway says it too, and its own engine holds a request it decides as its controller holds one it is asked for;
  a request that names its worker by a number counts the workers the labels leave out

- A session id issued by the engine (`issue_session_id`): a host that links the library says that it issues ids (`StageRegistry::issuing_session_ids`), lends each request an `engine::IssuedSession` and hands the id on;
  an SMG gateway does so over its own id of the request, in its own process and where it asks its controller, and writes the id on its response under the binding's header;
  the stock controller says the word by its clients' word, issues none itself, and pins the id a frame states as its request's key

- `canary`: built: a share (`percent`) of the requests of a binding of one profile, decided by the canary's profile in a host's own process or through a served controller, and drawn by the session key, or by the seed of a request that carries none (decision 7);
  also the requests of the tenants listed (`tenants`) under a catalog that says its host states each request's tenant, and the requests that carry a header (`header`), with no draw;
  a binding may name a shadow too, asked beside the requests the canary does not decide;
  a request that names another profile (`override: allowed`) is not drawn;
  in a document that matches by a fact of the request a canary decides for its own binding, asked where the decision finds the request's binding, and a share is drawn by the key of a request a routing key or a sessions rule keys there, or by the seed of a request that carries none;
  under `pd-pair` and `epd`, in the process of a host whose catalog says that a later decode is handed its pair's first decision (`StageRegistry::following_first_decisions`, which an SMG gateway says in the sum of its placing calls) or through a served controller, which says the word of itself, the canary names its profiles by side of the pair (`canary.profiles`) and takes a pair whole, an encode request's pair among them: it is asked at the pair's first decision, and a decode decided again follows what its pair says, whatever the later call states, on every road that holds the pair (a placement's later decode, `PairLists::decide` with the pair's first target, a served controller's decode call by the word its file of leases keeps), a `pd-pair` binding's also in a document that matches by a fact of the request, in such a host's process and through a served controller;
  under `epd` the canary may name a profile for the encode side too (`canary.profiles.encode`), which decides each item's encoder of a request the canary takes: the encode pass asks the canary ahead of the pair's first decision, by the same facts, and the profile is held to the binding's own encode profile as a side's is to its side's;
  where the canary names none, each item's encoder runs the binding's own encode profile, whichever profile decides the pair;
  such a pair's decode byte says that the canary decided it (`DecodePlacing::under_canary`), and its placement labels each side by the profile that ran it;
  a side's canary profile may hold a plugin stage, asked for the pairs the canary takes, over that side's workers;
  refused by the field's own path: `tenants` over a catalog that does not say so, one `profile` under a pair's plan, an `epd` binding's canary in a document that matches by a fact of the request, a pair's canary over a catalog that does not say the word of a later decode, as the stock table is, and a canary profile that would be named affinity rows of its own;
  the canary profile of a binding of one profile may read a hash ring by a place of its own, where no ring is lent and in a host that asks by the placing calls (`StageRegistry::asking_by_placing_calls`): a request the canary takes is stated that profile's places on the lent ring, in the place of the binding's own;
  such a ring place stays refused by the canary's path on a pair's side, in a document that matches by a fact of the request, under a lender whose requests a maker of its own makes, and under a controller

- An `admission` switched on: `mode: count-only` runs in an SMG gateway, in the standalone service and in a host that links the library: the engine judges and counts, and holds nothing ([the admission step](admission.md));
  the gateway's metrics page and the service's show the counts;
  `enforce` runs in a host that says it holds requests: a host that links the library, and an SMG gateway whose priority scheduler is off, under a controller or under none, whose routes keep a held request until its turn;
  a gateway beside its priority scheduler refuses `enforce` at its `mode`;
  the standalone service says that it holds requests, for the gateways that say they do: an ask that says so takes a ticket there, and any other ask is shed where it would be held;
  on an `epd` binding the service holds an encode request so too: a frame with an item takes a ticket

- A request that names its profile (`override: allowed`): built under every plan, in a document that matches on a fact of the request too, on a binding of either pair plan there, beside a pair's canary too, for a host that links the library: it says that it hands names (`StageRegistry::naming_profiles`) and hands the engine one (`InProcess::place_overriding`);
  one name decides both sides of a pair, the encode side of `epd` stays the binding's, and a decode decided again goes by the name its placement kept;
  an SMG gateway hands the name its client states in the header `x-smg-policy-profile`, in its own process and where it asks its controller (`InProcess::place_asked_overriding`), and the stock controller decides a frame by the name it states (`DecideRequest.named_profile`, protocol 3)

- `shadow`, `explain.sample`: the engine runs a single request's shadow, but not one that reads affinity rows of its own;
  it runs a pair's shadows by side at the pair's first decision and at an encode request's, and the decode side's at a decode decided again, in a host's own process and through a served controller;
  a gateway takes a document that names them, and `explain.sample` is kept by the served controller and, for a single request and a pair's first decision, by the engine in a gateway's process, where the gateway answers a record at `GET /policy/explain/{request_id}` (decision 7)

- A worker's `policy` label names its model's policy: section 3.3: built: the builder of the settings' document takes a label and binds its model, the gateway hands it its labels and the engine's table of the labels puts the document in force, a document put in force keeps the stages of a profile that did not change, the trees the engine is lent are made where a label's document first reads sent prefixes, and each labelled model runs a profile of its own;
  open: the differences from classic that section 3.3 names

- The engine over worker lists (`InProcess`): refuses a subset hint, and a request that states protocols where a worker of its list is dialed over one it does not state;
  of the recorded lines only the three hard-demand sheets, `sticky_rank`, `encode_pair`, `pair_named`, `pair_sticky`, `sticky_families`, `ruled_turns` and `ruled_pair_turns` (196), and 31 lines of `prefix_hash`, replay through it

- `round_robin`, `random`, `passthrough`, `least_load`, `power_of_two` on that engine: no sheet over a healthy pool for three of them: `round_robin`'s turns, of single requests with a route's rule and with none, replay as recorded (`ruled_turns`, 8 lines), and so do a pair's and an encode request's (`ruled_pair_turns`, 15 lines).
  A pair or an encode request whose rule takes no worker of a list, or whose prefills pair with no decode, takes no turn of a list.
  Classic asks no policy for such a request.
  Cases of the crate hold that, and no sheet's line.
  Four corners stay under `round-robin`.
  A ruled pair that names its worker by number is held to no rule's workers where that number is not read.
  Where its rule alone left nobody to count, its first decision takes no turn of a list, and a decision behind it that places the pair takes one, as classic does.
  Where the fleet's state did, its first decision is made over the lists whole: a pair that names its decode where no decode can be sent to takes its prefill by the list's turn, whatever its rule takes.
  A side that its binding's sessions rule or its picker's assignment places reads no word of the first decision: a keyed pair nobody can take, whose key the rule leaves to the rotation, takes that list's turn.
  A side that its binding's canary picks by another picker reads no word of the first decision either, nor does one that another pair binding of its model picks by another picker.
  A pair nobody can take takes that list's turn there, whichever profile decides it.
  A ruled single request of a model whose first binding states a fact of the request (section 3.1) is not held to its rule's workers ahead of its decision either: 600 such requests go 0, 400 and 200 over three workers with the first refused

- `cache_aware` on that engine: a single request whose maker names its entry by token ids (`RequestMaker::token_key`) can be decided in the host's token tree, where the host lends it, the model has no index of cache events and the profile reads sent prefixes and names the holders' rows, as the preset does: the record's first two faults do not reach it.
  A single request of token ids under a model whose index of cache events holds a block reads the index alone, where the table its decision takes read the index as holding one and a prefix stage of its profile reads cache events.
  Under a profile that reads sent prefixes, and no stage of which reads the index's holders, it can be decided in a lent token tree beside that index.
  Under a tree index the engine's own record is read by no single request that is named its rows.
  Such a request, where no tree decides it and the index does not name it, is named no holder.
  A pair's side reads that record, with its three faults, where its host lends it no token tree, and for a request given as text: a side that is lent a token tree is decided inside it for a request of token ids.
  The gateway lends each side of a pair a token tree of its own.
  A single decision that is handed its column whole can still read that record too.
  A request its host holds as text can be decided the same way in a lent string tree (`RequestMaker::text_key`), with or without an index of cache events.
  The gateway lends its string trees, and names the entry by classic's own key.
  The crate's controller lends a token tree of its own, keyed by block hashes (section 4.5).
  This row describes an index of the kind `tree`;
  section 4.5 speaks of the kind `hash`, under which a single request of token ids can be decided inside a placement map its host lends

- `consistent_hashing`, `prefix_hash` on that engine: placed on the ring the host lends (decision 3): through `place` the plain ring at the place the engine reads with the request's keys, and `prefix_hash` at the places the host's ring answers for the request's heads, where it answers for a head;
  that both are classic's is proven at stage 3;
  a host that lends none is placed on the crate's ring, which may be another worker than classic's

- `manual` and sticky sessions on that engine: the sheets of `manual` and of the sticky override's single requests (`sticky_override`) replay through the decision function, not through the engine;
  the override's sheet of pairs (`pair_sticky`) replays through the engine's one call for a host in process, under the document the routing settings give for each line: all 25 lines as recorded, the 2 of a pair with one side under `consistent_hashing` on a ring the replay lends from the line's own answers;
  the override's sheet of one key's single request, token count and pair in a gateway of many routers (`sticky_families`) replays through the same call, under the document the settings give such a gateway: all 14 of its lines as recorded;
  the three lines of a request with items under the override (`encode_pair`) replay through that call too, under the document the settings give for the line's three policies: each pair as recorded, a kept pair past the loads that would move it

- `bucket` on that engine: the same

- Prefill-decode pairs on that engine: the sheet of classic's pair choice (`pair_select`) replays through the pair's decision function, not through the engine;
  all 40 of its lines replay as recorded;
  the 8 lines behind the prefill admission's bound (`pair_bound`) and the 10 lines of a pair on one known runtime (`pair_runtime`) replay through that function as recorded, the 10 also over the classes a controller's pairing rule derives;
  the 23 lines of a pair that names its worker (`pair_named`) replay through the engine's one call for a host in process

- Encode-prefill-decode on that engine: `InProcess::decide_encode_at` decides it over a host's three lists and issues the pair's lease, and `place` places it;
  the entry declines a request held to a wire that a worker of its pair's two lists is not dialed on, places its items on the encoders dialed on a wire it states, declines a request with items where the list holds encoders and none is, and declines one that states the later decode where its decode is held to the workers that take images, or where it carries items and demands vision or a way of processing its references: a decode asked again takes no items

- The host contract of section 8.2 (`place`, `Placement`): `Placement` is built, with its call for a pair's decode decided again, and `place` for a single request, for a pair and for an encode request, with the route's rule and the decision made again, three decisions a call at most, and the later decisions of a single request, of a pair and of an encode request held to the workers the route's rule takes;
  an encode request's header for a target holds its pair, but under a binding whose decode side alone reads it for a request with an item or a decode held to images (section 8.2)

- The gateway as a host: section 9, behind `--grand-central on`, which is off by default: single requests and pairs on the HTTP and gRPC routes, a realtime session's set-up, a pair's decode asked again, a host's table of stages at the start, an encode request that carries an item on the gRPC route (section 9 names its refusals);
  every classic test of the gateway with the engine on (the bar's fourth point) is not met yet

- The controller: service, election, replication, document apply and roll back: a session restores a gateway's single leases and its pairs' sides from the pages behind its hello, and the reference link lists both;
  a session restores the pins those pages list too, and the reference link lists them, for at least the 32,768 keys it sent last and 65,536 at the most;
  a controller started anew numbers its workers anew, and restores both on the workers it has registered again, by the fingerprint of the registration key a page states beside each worker's id;
  a standby serves the snapshot's worker rows, spec status and cache index summary, and refuses its leader's health, loads, sessions, leases and gateways by name, since no entry of the log carries them (section 10.1)

- The controller on the one engine and the worker crate's structures: a single request, a pair at its prefill, its decode call and an encode request that carries its items are decided by `InProcess` over the registry's lists;
  a decision reads no load report under a document that holds a stage that keeps reports, as no stock stage does (section 10.2)

- The controller finding its own workers: a found gRPC worker's channel is clear text, so the start's client identity and its private CAs reach found HTTP workers alone

- A gateway under a controller: behind `--grand-central-address` the gateway follows the controller's worker list, runs the document the controller pushes, refuses one with a shadow outside the `single` phase as its start does, and asks the controller for a single request's worker on the regular HTTP router, a realtime session's set-up among them, and on the gRPC routes, a retry and a request held to one runtime and transport among them, for a pair's two on the HTTP pair router and on the gRPC routes, and for an encode request on the gRPC encode stage unless it carries an item and names its worker, the gRPC pair and the encode request at a first attempt and at a retry, held to one runtime and transport or to none, for a pair's later decode on both pair routes, and for an encode request's later decode on the gRPC encode stage;
  an encode request with an item that names its worker, and a pair or an encode request whose held workers the controller reads by two numbers, are decided by the gateway's own engine (section 11)

- User stages in WebAssembly and over gRPC: a document names a plugin of either kind that its host loaded in code (section 12);
  no stock program takes a list of plugins

**When it is ready.**
Three tests, all of them: requests are decided over the real data (the worker crate's registry, loads and cache records, not a copy);
the speed is classic's, by count;
and it has served traffic on a cluster beside classic.

## 15. Decisions

Moved to [`design-decisions.md`](design-decisions.md#15-decisions).

## 16. The order of work

The crate first (rule 7).
Each stage ends with a test, and the next does not start before it.

| Stage | Work | Ends when |
|---|---|---|
| 0 | The earlier gateway integration is taken out. | The gateway routes by classic alone; every classic test and bench cell is as before. |
| 1 | **The policies, proven in the crate.** Each classic policy decided by `InProcess` over worker objects: its sheet replays through that engine, and its bench cell meets classic's count. | Every line of the sheets that record a decision replays through the kept engine over worker objects. The end in full follows the table. |
| 2 | **The host contract.** `place`, `Placement`, the engine's own upkeep and membership events (section 8.2). | A test host in the crate serves every plan through `place` alone. |
| 3 | **The gateway, one change** (section 9), off by default. | The four points of section 9.2's bar; under decision 3 (a), the 47 `prefix_hash` lines and the 12 ring lines of `all_vetoed` read as recorded, count for count, through the gateway's own entry with the engine on and the recorder's own workers and prompts; a cluster run beside classic. |
| 4 | **The controller on the one engine** (section 10.2); the old engine is deleted. | The controller's own tests pass on `InProcess`; the store-backed engine is gone; each line of the four host sheets (section 13.1) is answered. The end in full follows the table. |
| 5 | **A gateway under a controller** (section 11). | A cluster run: gateways under a controller beside classic, with the controller stopped and started under load. |

**Stage 1's end.**
Every line of the 20 sheets that record a decision (560 of section 13.1's 642) replays through the kept engine over worker objects.
Each difference from classic is fixed or accepted as a named difference.
Under decision 3 (a) the 16 `prefix_hash` lines that measure a key's tokens or a spread of prompts replay there with no ring lent.
Their proof for a gateway is stage 3's.

**Stage 4's end.**
The controller's own tests pass on `InProcess`, and the store-backed engine is gone.
Each of the 82 lines of the four host sheets (section 13.1) is answered by the host's code that the controller takes from the worker crate, or by a rule of the crate's with its differences named.

Differences are named so far on two of the sheets.
The `sticky_rank` lines that the crate decides apart answer by the ring and the picker, where the gateway sets no rank (section 13.1).
11 `overload` lines answer by one rule: where ranks are worker objects, a threshold that judged an engine's summed queue judges each rank's own queue, and a usage threshold each rank's own usage in place of the mean.
For example, two ranks that queue 4 requests each under a threshold of 8 are vetoed as one worker and not as two.

The 18 `minimum_tokens` lines are answered as recorded by the worker crate's load monitor's rank cache, which no code of a controller asks.
They are not answers of the engine: it serves no rank option (`refuse_unsupported` in `document/routing_settings.rs` refuses classic's at the start), and where ranks are worker objects it picks among them by its profile.

That pick was measured once, on 2026-11-23 over `55c35100d`, outside the tests.
Under a resident-work profile with a picker of two it names the recorded ranks on 5 of the 18 lines and other ranks on 13, by four rules:

- On 6 lines classic finds no rank on a worker its cache holds nothing of, and the engine places on a ready object: one that has no report (`with_no_survivor_reporting_resident_tokens_the_in_flight_count_decides`) or, where the answer states no token capacity, one it scores by its resident tokens.

- On 3 a rank that the answer omits or reports with no token capacity is no rank to classic.
  The engine scores an omitted rank from its best reporting peer (`a_worker_without_resident_tokens_scores_from_the_best_reporting_peer`) and a rank with no token capacity by its resident tokens.

- On 3 the engine reads resident tokens and draws among equal ranks, where classic reads used tokens and takes the lowest rank (`equal_resident_work_ties_and_a_token_apart_does_not`).

- On 1 classic keeps a worker's last answer and its bookings behind a failed poll, and the monitor publishes no report of that worker (`publish_polled` in the worker crate's load monitor).
  It keeps none for the engine either: the line's report states no running or waiting request (decision 12).

Three of the lines move with how the caller counts a pick in flight and with the picker, and the count stays at 5 or 6.

### Stage 1, the first changes

Each is one small change inside the crate, with its proof.
Change 2 is a series, each behind the one before.

| # | Change | Proof inside the crate |
|---|---|---|
| 0 | Two doc links that break the docs build with default features | the docs build, before and after |
| 1 | The bench of the engine over worker objects, with `passthrough` decided by one pick | the bench's cells before and after |
| 2 | `cache_aware` reads and writes the host's two trees: the host lends its token tree and hands the entry, and a tokenized request is decided inside that tree's walk; a text request; the choice between the three records; the old record leaves | crate cases that fail before; the bench's cell; classic's `cache_aware` sheet through the engine once change 3's replay over worker objects is on main |
| 3 | A pinned session is followed first, as classic does | two crate cases that fail before; the bench's cell; the 18 recorded sticky lines through the engine over worker objects, which prove the reads from the worker object |
| 4 | A request can be held to some workers of its list | its cases |
| 5 | A decode decided again keeps its first decode | a failing case at the service's entry |
| 6 | A list's records take vision and demands from the host | the context-window sheet through records made from worker objects |
| 7 | One type owns a rank's dispatches (no behaviour changes) | the crate's tests; the bench's cell equal |
| 8 | The encode facts of a host's lists, written by one function | its case |
| 9 | A pair's side wholly over its thresholds follows its binding's rule | classic's pair sheet |
| 10 | A sampling pick steps aside for a request held to some workers | its cases |
| 11 | A row the keyed decision reads by its place honours a request held to some workers | its cases |
| 12 | A sampling pick converts a list's load reports once | the bench's cell before and after |
| 13 | A request with no routing key under a sessions rule whose assignment is `random`, at a place the rule's assignment places, is decided by one pick | cases that hold the request unmade and its pick the short path's, failing before; the bench's cell; a keyed request's pick and the sticky lines unmoved |
| 14 | A pair is decided with the host's load reports, as a single request is | a case that fails before; the bench's pair cell |
| 15 | A request with no routing key and no client's value, at a place whose one scorer is the hash ring keyed by a key's own text, is decided by one pick | cases that hold the request unmade and its pick the short path's, failing before; the bench's cell; a keyed request's pick unmoved |
| 16 | A plain single request at a place whose stages read of a request its seed and the decision's instant alone is decided with no request built | cases that hold each built-in stage that says so to its word, and the decision with its lease to the built request's at one seed; the bench's cell |
| 17 | A plain single request under round robin, `random` or `passthrough`, at a place whose scorers are `least-cost` with no send term and no signal term, is decided by one pick | cases that hold each picker and the scorer to the word that lists it, and the build's answer, failing before; the bench's cell; a host's own scorer unmoved |

One more change ran beside them: the types both engines share moved out of the old engine's file and the store's lease file into the kept engine's modules, with no behaviour change (section 5.7).

Behind them, in the crate: `random` and `round_robin` details of the short path; pairs and encode requests over worker lists; the hash ring a host lends (decision 3).
Waiting for a decision: new recorders (2), the controller's parts (10), shadow and explain on the kept engine (7).
