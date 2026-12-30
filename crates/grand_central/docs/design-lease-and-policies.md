# Grand Central: the design of the lease and the built-in policies

Sections 6 and 7 of [the design](design.md), on a page of their own: sections 6 and 7 and their parts are below, and any other section number names a section that `design.md` holds or points to.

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
Where no stage of the document reads a count, a load limit alone reads that send, over the workers its pools ever took.
There the place one pick decides owes no send over a list that shares no worker with those.
A worker that enters a pool later is read without the sends such places put on it.
The load limit reads it low by each until its request ends, or until a report of the worker sampled behind the send states it.
A request the call built keeps its lease there, as a request whose binding names an admission with a load limit does.
The second has none under a spec of draws of two and report-only load limits ([admission-spec.md](admission-spec.md) names its terms).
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
That `Dispatched` dispatches no side, books nothing and reaches no stage.

The hold ends at the prefill's own dispatch, at a release, and with the lease's gateway.
It ends too where the gateway connects again and its whole list does not name the prefill: its release or its end was lost with the connection.
A word that comes behind the deadline files the pair again, as a dispatch does.
It has no bound of its own, as a dispatched side has none.
The crate's client says the word where it places an encode request by its controller's answer (`Asked::place`), so its host says nothing more.
A host that holds a pair back for another reason, such as a full decode window, says the same word by `Placed::held_back`.
In a host's own process no deadline runs, and nothing is said.

A host can send a request later than that deadline: it waited for something ahead of its send.
The release stands, and the file remembers a lease that release took off the file: a single's, or a pair's with no side in flight.
It remembers one for 120 seconds from the release, and the last 4,096 such leases at most.
A dispatch said in that time files the lease again (`store/memory/remembered.rs`).
Each side that waited is issued again and books its worker, and the stages hear that issue first, dated at the read of the dispatch's frame.
A pair is filed again by its prefill's dispatch, or by its decode's while that side waited or stood chosen: parallel dispatch reports the decode first.
When its decode waited, the counts of sends take that decode at the issue told again (Decision 16); a chosen decode is issued and booked at its dispatch.
A single filed again is counted at that dispatch, whatever its first issue counted.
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
A release that names no side is the exception where both sides are live: it is told once, under the word that names none, and ends both.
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
A controller's single it takes where the single is issued too, under a document whose admission states no load limit (Decision 16); a prefill or decode frame that stands alone under a non-pair plan carries a single's lease and follows the same rule.
The gateway tells that dispatch a round trip behind the answer, and the requests decided meanwhile read the single in the count.
The single's dispatch to its pick's first target then counts nothing: the lease's record says its issue was counted.
A decode that stood chosen is counted at its dispatch, and so is one sent to another target than its pick's first; so is a single sent to another target.
A decode or a single that is issued and never sent stays in the count until one of the ends below.

A count of sends holds a send until one of four ends: a load report of the worker sampled at or after the send (later by `sent_report_delay_ms`, where the profile sets it), the age `sent_ttl_ms` where the profile sets it, a membership change the count is told, or the rank's far bound.
The changes that end a worker's sends are its removal, its replacement under another id and, where a controller's store tells it, a change of its data-parallel width.
A list of the ids that stand (section 8.1) ends the sends of each worker it leaves out.

A rank folds what stands past 8,192 entries: its newest sends keep an entry each, and one or two folds hold the older ones.
A fold is dated at its newest send.
A folded send counts on, and a fold's sends end together, when a report or the age reaches that newest send.
[What a factory can ask](extending.md#what-a-factory-can-ask) states the fold's two limits for a stage's author.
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

The engine keeps that value, `told` or `untold`, on the pick, and one function reads it (`lease_events::stages_hear`) wherever it is asked, among them a single's lease words, the record's two writes, a pair's two writes behind its pick, the tree's store, and the hand-over of a pin followed by its own row.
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
The store's call for that restore (`MemoryStore::remember`) files a record as its caller wrote it, and a pair's decode side with it.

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
It is not in this build, by the path of that side's profile: a binding names one rule.

The engine over worker lists keeps its session table across documents.
A document that takes a side out of the list leaves that side's pins there.
The rule that left the side out follows and renews none of them.
The sweep forgets each once its idle time has run out, as it forgets any pin.

The routing settings name a side for two pairs.
With the sticky override on, a side under `consistent_hashing` reads the routing key itself.
A gateway's sticky map leaves that role to its policy, so the override's rule names the other side.
And `manual` on one side of a pair has its rule written with that side named: the other side is placed by its own policy, as a gateway's routing places each side by its own.

The settings still refuse three pairs:

- `manual` on one side with the override on the other, which needs one binding to name two rules.
  The refusal names three ways out: `manual` on both sides, `consistent_hashing` in its place, or the override off;

- `manual` on both sides under settings that differ as written: the two sides name two values, and the document holds one for every side;

- `manual` or `consistent_hashing` beside `prefix_hash` where the configured list omits the routing key header.
  The two sides read two lists of key sources and a spec names one.
  Across bindings the limit holds too, but `prefix_hash` with no header stands beside `manual`: it reads no key.

The session table takes no new key once it holds 4,194,304 keys ([the session table's size](metrics.md#the-session-tables-size) names the size gauge and full-table counter).
A request of such a key is placed with no pin, until keys leave the table.

Upkeep, about once a second (`sweep`): expired session keys are removed, and the record of sent prefixes gets a bounded step of clean-up.
A record leaves the engine's map once no list's table holds it and it holds no worker's place.

Under the follow of a host's registry a record no table holds leaves with its places too, once no worker that stands states its model as its own or lists it by the id of a model card: the follow asks the registry behind its own step of the upkeep, and a record a table took during the ask stays.

## 7. The ten built-in policies **[built]**

Each classic policy name has a preset in the crate.
Every preset starts with the filters `healthy`, `not-overloaded` and `not-tried`.
The `consistent_hashing` preset sets [`session_key_keeps_overloaded_owner: true`](policy-spec.md#a-ring-that-holds-a-key-across-the-overload-veto).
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
