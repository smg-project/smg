# Guarantees and limits

This page says what a decision books and what the service refuses.
It also covers a gateway whose stream ends, and how a policy spec is updated.

[Run the service](service.md) lists the calls.
[Worker rows and jobs](worker-rows.md) has a row's bounds and the probes.
[Embed the engine](embedding.md) covers a host that decides in its own process.

## Decisions and refusals

### A pick and its lease

- A pick's lease books its first target at issue.
  The caller can dispatch an alternate and report which target it took.

- Report completion or release so the lease can end.
  The service gives up a side that no dispatch names in time: [When a gateway loses its stream](#when-a-gateway-loses-its-stream) has the rule.

- In a host's own process a single pick may come with no lease: [Embed the engine](embedding.md#decide-in-your-own-process) has the rule.
  No pass ends a lease there: it ends at the host's word or at its guard's drop.

- A repeat marked `again` ends an earlier lease still waiting for dispatch.
  A decode call's repeat follows a rule of its own: [When a gateway loses its stream](#when-a-gateway-loses-its-stream) has it.

- The service checks the leadership term and budget as it makes the decision.
  At send it checks the term again, and that the lease's dispatch span is not spent.

- A decision takes its engine and the asking gateway's vetoes from one published world.
  It reads the worker list the worker objects' registry publishes.

- A world holds each gateway's vetoes whole, by worker.
  A veto holds its worker back under every model the worker serves, and under one it takes later.

- So a veto holds on a worker that list names ahead of the world, and for a decision in flight across a write that gives the worker one more model.

- A deciding thread of a controller remembers, in a bounded table, which of a gateway's vetoes are on a list's workers, until those vetoes change or the list does.
  A request whose thread holds that join reads no veto on a worker of another list.

- A new generation builds fresh stages for each profile it does not keep.
  [What a new spec keeps](#what-a-new-spec-keeps) has the rule.

- On a controller and under `InProcess`, a lease's later words go as a rule to the stages the spec in force kept from the lease's own spec.
  [What a stateful stage hears](extending.md#what-a-stateful-stage-hears) says which words a stage is told.

- Under those two hosts a stage built since hears nothing of that lease, and as a rule a stage not kept hears no more.

- A plugin outlives its stage and hears on: its new stage under `score` or `pick`, where that stage forwards, hands it the lease's later words.
  [What a new spec keeps](#what-a-new-spec-keeps) has the rule.

### When no worker is left

- A single profile's empty pass can rerun filters with the overload veto lifted, then with liveness doubts lifted.
  As a rule it favors fewer in-flight requests on fallback.

- `shed_when_all_vetoed: true` keeps overload in force and can still lift liveness alone.

- Draining, not-ready and breaker holds stay refused by the health check.

- In a host's own process a pair's first decision takes both halves of that fallback, over its prefills and its decodes.
  A decode asked again behind its prefill takes both too.

- The encoders of an `epd` decision take the overload half alone.
  Where the overload veto left no encoder open, the encode profile places the items among the encoders over their thresholds.
  Under `shed_when_all_vetoed: true` they shed as saturated there.

- An encoder under a liveness doubt takes no item.
  Any other want of an open encoder is a missing endpoint, under `encoders` or a narrower name.
  That holds where a hard filter listed behind the veto refuses an encoder the veto kept.

**What is a shed.**

- Unmatched bindings, no endpoints, an empty filter pass and a declined picker are sheds.
  So are incompatible pair or encode workers in a host's own process.

- No built-in stage emits a queue ticket.
  The engine over worker lists answers one under an admission in `enforce`, where its host holds requests.

- Hosts decide how to map sheds to request status and retry behavior.

**What a shed's answer names.**

- The answer says the reason and a stage or constraint: as a rule the one that stopped the decision.
  The next four points are a pair's exceptions.

- A pair's shed as saturated names the overload veto, whichever stage ended its pass.

- A pair's shed with no endpoint, behind a pass the overload veto ended, is named by one worker of the list judged.
  That is the first worker with room, ready and under its thresholds, else the first ready one, else the list's first.

- The shed names the first hard filter that refuses that worker, with the overload veto and the admission limit set aside.
  Where no filter refuses it, or the list judged holds no worker, the shed names `partnered`.

- A pair that names its decode worker and sheds for want of it, with no endpoint or as saturated, answers with no endpoint at `target-worker`.

- A host that holds a controller's answer in a handle (`DecisionGuard::asked`) reads some of these names as `controller`: [Holding a decision](service.md#holding-a-decision) has the rule.

### Limits of the service

| Limit | Value |
|---|---|
| An incoming `Decide` frame, unknown fields included | 64 KiB |
| A request ID | 1 to 256 bytes |
| The headers of a request | 256, at positions 0 to 255 |
| The credits of a decide stream | 1,024 |
| The decide streams of a gateway | 256 |
| The wait for `Hello` | 5 seconds |
| The wait for each `HelloPage` behind a `Hello` that counts a lease or a pin | 5 seconds |
| The wait for all the pages of a `Hello` | 30 seconds |
| The leases a `Hello` counts for its pages | 65,536, held until the last page in 6.5 MiB |
| The pins a `Hello` counts for its pages | 65,536, held until the last page in 2 MiB |
| A gateway's grace after a disconnect | 10 seconds |
| The gateways in the table | 4,096 |
| The vetoes of a gateway | 4,096, and 8 kinds a worker |
| The watches of a principal at a replica | 4 |
| A watch page | 128 rows and 2 MiB of row data |
| The model IDs of a watch or a snapshot | 128 |
| The snapshots that wait | 32 |
| The lease rows of a snapshot | 3,000, and 1 MiB |
| The sides a snapshot reads of one file of leases | 4,096 |
| The leases one hold of a file reads for those a `Hello`'s pages omit | 4,096 |
| The leases one file remembers behind their dispatch deadline | 4,096, in under 2 MiB |
| How long a file remembers such a lease | 120 seconds from the deadline's end |
| The gateway rows of a snapshot | 512 KiB |
| The watched events kept for replication | 4,096 |
| The snapshot restores a leader holds at once | 4 |

**What five of the numbers bound.**

- A gateway's decide streams are counted at each replica.

- A gateway's grace runs up to 20 seconds while a session it replaced still runs.
  A new leadership term starts it anew.

- A watch page's first row passes at any size.

- A file remembers a lease that its dispatch deadline took off the file.
  The two bounds hold together: 120 seconds, unless 4,096 newer leases of the file ended first.
  [When a gateway loses its stream](#when-a-gateway-loses-its-stream) says what a late dispatch reads.

- A controller keeps one file of leases for each deciding thread.

### The decide stream

- `Decide` requires a request ID of 1 to 256 bytes.

- A phase left unstated, or stated as 0, reads as single, and a hash kind as token.
  A number the contract does not list is refused.
  A frame that names a decode lease is read as a decode, whichever listed phase it states.

- A nonzero session hash must decode to a nonzero fingerprint for its model and the phase its frame states.
  Zero means no key.

- A frame is also refused for text hashes with no block size, over 256 headers, a header position over 255, or `decode_of: 0`.
  So is one that states `ticket: 0`, or a ticket beside a decode lease.

- Encode items are refused outside the encode phase, beside a decode lease, or over 256 keys.
  A demand is refused for an unknown references number, or for a decoding value over 255.
  No demand is refused for the phase of its frame.

- A frame these checks refuse ends the stream with `INVALID_ARGUMENT`, and a frame over 64 KiB with `RESOURCE_EXHAUSTED`.
  A request answered `Busy` leaves its stream open.

- The client cuts tail hashes to fit.
  It returns an error when cutting them cannot make the message fit.

- `Welcome` states a stream's credits and a gateway's bound of decide streams.
  A request spends one credit, and a credit frame replenishes it.
  At zero credit a request is answered `Busy` and spends none.

- The caller owns any local fallback.

**The reasons of `Busy`.**

- Five are a request's own: `queue_depth`, `no_credit`, `budget_gone_on_arrival`, `not_leader` and `unspecified`.

- The five cover a full shard queue, exhausted stream credit, expired budgets or dispatch span, and a fenced replica.

- They also cover cases such as raw prompt text, an unsupported side, a decider fault or exit, spent lease IDs or a controller that holds no spec.

- `unspecified` also answers every request of a leader that holds a watch for its unproven worker list: see [`WatchWorkers`](service.md#what-each-call-does).
  Ahead of that watch it answers a request for which that list holds no worker.

- `unspecified` also answers a side issued on a worker whose slot neither the decision's world nor the store's own lookup names.
  The side gets no lease.

- That holds where no other reason ends the decision.
  A lost term, a spent budget and a decode call's lease that refuses the call can each end it first.

- Four more answer a decode call its lease refuses: `decode_no_lease`, `decode_not_chosen`, `decode_prefill_not_held` and `decode_stands`.

### A gateway's session

- The session expects `Hello` as its first frame, with a matching principal and protocol 2 or 3 in range.
  A gateway that speaks protocol 1 alone is refused: upgrade it before its controller.

- For the count of gateways that a controller's frames state, either order of an upgrade is safe.
  A gateway older than the field reads past it.
  A controller older than the field writes none on its `Welcome`, and its gateway is one host alone from there, whatever it held.

- A gateway can keep one current session.

- A `Hello` veto count must match the list.
  A `Hello` is refused with over 4,096 vetoes listed, spent ones among them, with a veto of kind 0, or with over 8 live kinds on one worker.

- A later veto frame ends the session where its kind is 0, or where it would stand a ninth kind on a worker or a gateway's 4,097th veto.

- A veto on a worker with no row is dropped.
  One with time left ends the session all the same where the gateway holds 4,096 live vetoes: the ceiling is judged first.

- A lifecycle frame ends the session where a number names nothing: an unset or unknown side, transport class or release reason.
  An unset side of `Released` means every side.

- So does a target index over 255, a status over 65,535, a release that states neither a lease id nor a ticket, and a second `Hello`.

- Old terms and replaced sessions can end calls.

- The reference client applies its term floor to decision and session answers.
  It waits up to five seconds per operation step, with a separately streamed watch.

### Workers registered over gRPC

- A registration states 64 ranks at most.
  One that states no count of ranks stands for one rank.

- A new row must supply its role and its wire, HTTP or gRPC.
  A replace or an upsert over a standing row may leave either out, and keeps the row's.

- The service refuses a host-local wire for a row that every gateway reaches, as a new row is.
  It refuses a nonempty topology, and any nonempty pairing descriptor field but the bootstrap port.

- [A worker's row](worker-rows.md#a-workers-row) has the bounds of a row's facts.

- A scrape needs an interval and uses the registered runtime's parser.

- The stock controller's load monitor reads an HTTP worker by the controller's own load interval, whatever the row's scrape interval.

- Probes default to three failures, two successes, a 60-second interval and a five-second timeout.

- A refused write can answer `ALREADY_EXISTS` (an add, the default mode, over a standing row) or `NOT_FOUND` (a replace of no row, an ID that names none).
  It can answer `PERMISSION_DENIED` (another maker's row) or `FAILED_PRECONDITION` (a stale revision).

- A replace or an upsert that is taken over a draining row is the URL's next incarnation, whatever its facts.
  A drain ends with the registration it named, and only a patch or a second drain keeps it.

- An incarnation packs the leader's 31-bit term above a 33-bit count.
  Each term starts counting from the run's random base below 2^32.
  Only new registrations and replacements spend counts.
  Restoring a membership epoch or changing status or overload leaves the count alone.

- A registration reserves a count for each new or replaced rank before writing any row.
  The reservation and the writes use the same comparison of each rank's facts.
  If the counts would exceed 2^33 minus one, the controller returns `RESOURCE_EXHAUSTED` and leaves every rank unchanged.

### Watches and snapshots

- `WatchWorkers` can require a fresh snapshot when history no longer matches.
  It ends a stalled watch when polling resumes after 30 seconds.

- `GetSnapshot` can cap the worker rows returned, and the health and the loads slices tell of the same workers under the same cap.
  It takes one snapshot at a time.

- Its cap of 0 lifts the count alone.
  The bytes of a worker's row, its health row and its sample stay bound together, but for a first worker, which passes at any size.

- As a rule it tells an address without its userinfo, and so a provider's key that has a scheme.
  Either reads as `<unparsable address>` where an `@` stands in its path, its query or its fragment.

- A provider's key with no scheme that holds an `@` reads as `<unparsable address>` too.

- It refuses a number that names no slice as `INVALID_ARGUMENT`, 0 among them.

- It serves every slice: the workers, their health, their loads, the sessions a call asks, the leases, the spec, the plugins, the cache index's summary and the gateways.

- An empty list asks for every slice.
  The sessions slice is then told by the keys the call states, and no session row where it states none.

- It refuses a model list over 128 IDs, and an ID that is empty, over 256 bytes, or holds a blank or a control character.

- It refuses identifiers in clear as `UNIMPLEMENTED`.

- It refuses the sessions slice named with no session key as `INVALID_ARGUMENT`, and session keys stated beside other slices' names.
  It refuses a list over 128 keys, and a key of 0.

- It refuses the spec slice as `UNIMPLEMENTED` where the controller has no spec source and holds no spec.
  An empty list asks the spec slice, so it is refused there too.
  These checks run in the order of these points, and the first refusal answers.

- The sessions slice of `GetSnapshot` tells where the keys asked are pinned, and never the whole table.
  A key tells two rows at most, its preferred worker first, and none where it holds no pin.

- A call that asks the sessions holds one shard of the session table for one lookup a key.
  A decision of a key in that shard waits for that lookup.
  The read renews no key and makes none.

- The leases slice of `GetSnapshot` keeps bounds of its own: 3,000 rows and 1 MiB, the longest on file first, whatever cap is asked.

- A call that asks the leases reads each deciding thread's file of leases in one pass.
  A decision that meets the pass waits for it: under a millisecond as measured.
  Nothing asks the slice on a timer.

- The pass reads a file as far as 4,096 sides, a pair counted as two.
  A longer file is read that far, and `truncated` is set.

- Each call reads a longer file from the table's start, in the table's order, which is no order of age.
  The rows are then the longest of the part read: a side in the rest is not told, however long it waits.

- The gateways slice of `GetSnapshot` tells each gateway the controller holds, by name, under the cap and 512 KiB.
  It tells every gateway whatever models are asked.

- A gateway row's zone reads empty where the `Hello` stated one over 256 bytes.
  Its `leases` counts the gateway's leases with a side in flight on file at this replica: a pair's lease is one.

- Each deciding thread's file keeps that count as its leases are filed and end.
  A call that asks the gateways reads no lease: it holds each file for one lookup a gateway it tells, 4,096 gateways a hold at most.
  Nothing asks the slice on a timer.

- The count is whole whatever a file holds, and sets no `truncated`.
  A decision that meets a hold waits for it.
  A stream can also wait for the slice at its open, and at its first request under a new term.

- The plugins slice of `GetSnapshot` tells each plugin the replica's catalog was handed, in the order of the hand-over, under the cap and 128 KiB.
  It tells every plugin whatever models are asked.

- A plugin's row holds its name, the digest of the bytes it was loaded from, its instances, traps, budget hits and declines, and whether its breaker is open.

- A plugin row's `state` is empty: a plugin can be asked for no dump yet.
  A gRPC plugin's digest is empty and its traps are 0.
  A stock program loads no plugin, so the stock controller's slice is empty.

- A call that asks the plugins takes no lock, and no decision waits for it.
  Each replica tells its own plugins, a standby too, with the counts of the decisions it made itself.

- The cache index's summary of `GetSnapshot` is five counts, whatever cap is asked, and never sets `truncated`.
  With models named it sums their indexes alone, each row under its first model.
  The counts are read a row at a time: they are not one instant's.

- A call that asks the summary holds the KV tables' lock for one copy of the rows' ids, then for one lookup a row.
  A request under a policy spec that reads a block can wait for that copy: under a millisecond as measured.
  Nothing asks it on a timer.

- `Explain` refuses a decision ID or an incomplete key, and returns `NOT_FOUND` on a miss.

### Replication

- A shared lease keeps a ring of watched events for replication.
  Load reports are not replicated.

- A standby requests rate-limit spending with `ReplicaHello.rate_limit_copies` and changed-only deltas with the request header `x-smg-rate-limit-deltas` set to `1`.
  The leader confirms with `x-smg-rate-limit-copies` and `x-smg-rate-limit-deltas` set to `1`.
  Older peers still follow with whole-table copies (`base_seq` zero) or without copies.

- Live per-tenant deltas set `RateLimitCopy.base_seq` to the standby's installed sequence for that limit.
  Omitted keyed tenants keep spending, zero amounts remove one, and mismatches or gaps send a whole-table copy (`base_seq` zero).
  Deltas repeat both fallback rows in full whenever nonzero; omitting them resets both budgets to zero.

- On reconnect, the optional request header `x-smg-rate-limit-through-bin` gives the generation followed by one position per limit in policy order.
  Each field is a big-endian 64-bit integer.
  Each position covers installed spending in the hello's term.
  Zero means the limit still needs its first copy.

- A standby sending the request header `x-smg-rate-limit-fallbacks` set to `1` also receives fallback spending for each by-tenant limit.
  When fallback spending is nonzero, the final page appends two rows with no fingerprint under the default budget: no-tenant then past-bound.
  A standby without the header receives only the tenant rows.

- A standby sending the request header `x-smg-snapshot-generation` set to `1` receives the leader's standing generation number on snapshot part zero even when no document is held, including generation 0.
  An older standby omitting the header receives a snapshot generation only when the leader holds a document.

- With copies enabled, `StepDown` waits for all initial copies, their replacements or the policy that removes the limits.
  Pointers earn no credit.
  Later samples preserve reported positions under that policy.
  Without a valid report, the leader waits for any copies ahead of the hello.

- When both replicas agree to copy spending, the leader samples on connection, on policy changes and about once a second.
  Only changed limits need another log entry.
  A snapshot sends each page separately, with at most 32,768 tenants and 2 MiB per page.

- With copies enabled, sync requires all limits for the matching policy generation.
  Each copy's digest covers effective amounts, burst sizes and refill rates, not the document, so builds that digest documents differently still agree.
  A standby rejects a copy if it cannot establish the same fixed budget.

- Refill includes the time from sampling to send and from receipt through installation.
  All pages use the longest observed refill interval.
  A batch short of the head keeps sync while each limit holds a copy.
  Debt carries over.
  Charges and refunds after the last applied sample can be lost.

- History gaps require a snapshot.

- Snapshots and split samples share four slots on the leader.
  After 60 seconds without a frame, the leader can release the slot even if the stream stops polling.
  A standby that loses the rest of a sample needs a snapshot.

- At default lease settings, a synced standby leads within 4 s of the leader's death and an unsynced standby within 6 s.
  These bounds assume the lease stops changing, the standby checks on time and the lease store responds without delay.

- The first check can take up to 1 s to see the last renewal.
  The standby waits 3 s from that check, plus two renew periods (2 s) if unsynced.
  It measures the wait between the ends of lease reads.

- A stream that breaks when the leader dies keeps the standby's last frame, so the 4 s bound holds while that frame is within the sync bound.
  Losing sync during the wait keeps the same first check as its starting point.
  Regaining sync restores eligibility for the shorter wait.

- A standby loses sync immediately when its leader requests a restore, an event is rejected, a message cannot be decoded or read, or the lease names another take.
  So does a new stream whose first batch shows the standby behind the head.

- A stream that only ends or times out keeps the last frame until the sync bound lapses.

- After a restore request the standby regains sync once it applies a complete snapshot and catches up to the head the leader reports.
  A new stream after a plain break resumes from the standby's place.

- The last frame at the head must be younger than the load poll interval, with a minimum bound of 2 s.
  Reads and readiness check its age now.
  The election checks the current frame against the first sight of the unchanged lease record.

- Each frame identifies the leader by holder, acquire stamp and term.
  A partial identity or a change on the stream ends it.
  A frame may arrive before the lease read that confirms it.

- An older leader sends none of those fields.
  The standby uses the holder and term it dialed.
  Seeing that holder take the lease again invalidates the old stream too.

- Older leaders can also omit the log head.
  With no reported head outstanding, an applied batch or a completed restore counts as caught up.

- A release records the original holder, term and acquire stamp, even when the leader raises the term on release.
  All three must match the last acquisition the standby saw held for its frame to count.

- An older release omits the original holder and term.
  The standby loses sync on that release but can still honor a matching successor nomination.

- A failed lease read, a holder under a regressed term or an unmatched release invalidates the match.
  A release or missing record cannot establish it again.
  A failed read keeps the stream and its place.

- A missing record or an empty record at term zero leaves the last known holder as the reference.
  A standby can still miss an acquisition if its record disappears between checks.

- A synced standby can take an ordinary release at its first check.
  An unsynced standby waits two extra renew periods, including on a restart with no running leader.
  A release that states a remaining wait adds it to both times.

- A matching `StepDown` nomination lets the named successor take the release immediately, even unsynced.
  Other standbys that read the name check again after one renew period.
  If unsynced, they wait two renew periods from their first sight of the release.

- The name must match the acquisition the standby last saw held and its release.
  An older leader names no acquisition, so the standby checks the dialed holder and term.
  An older standby binds the name by the dialed term.

- A first start with no lease record incurs no extra wait for sync.
  With replication off, the election never adds a wait for sync.

### Statuses

- A call on the wrong scope returns `PERMISSION_DENIED`.

- A scoped call without a principal returns `UNAUTHENTICATED`.

- Leader-only operations can return `FAILED_PRECONDITION` with leader details, or `UNAVAILABLE` during a term transition.

- Unserved calls return `UNIMPLEMENTED` after admission.

## When a gateway loses its stream

A gateway asks the stock controller for decisions on a stream.
A pick carries a **lease** that books its worker.

- As a rule a side that no dispatch names within five seconds is given up.

- A pair's decode side that was issued with its prefill is held while that prefill is dispatched.
  Once the prefill has ended, the side has at least five seconds to be dispatched.

- A pair whose gateway says that the request's encode is out is held while its prefill waits.
  It is held until the prefill's dispatch, a release, or the end of the gateway.
  The crate's client says so for an encode request that its controller placed.

- A lease whose last side is given up so leaves its file, and is remembered for 120 seconds: a single's, or a pair's with no side in flight.
  A dispatch said in that time files it again.

- A pair is filed again by its prefill's dispatch.
  One whose prefill had ended is filed again by its decode's: a decode sent later than its own deadline behind that prefill's end.

- Each side that waited then books its worker again, and the request is counted until its end.

- A pair with a side in flight stays on file and is remembered too: a decode a call issued, or a prefill whose decode was sent first.
  A dispatch of the side given up, said in that time, takes that side up again on file.

- Where the side in flight ends first, the lease leaves its file and is remembered as it left.
  A release or a completion that names the side given up says no send of it will come.

- A pair with a side its gateway released as abandoned is not remembered.

- Past 120 seconds, or behind 4,096 newer leases given up on the same file, a dispatch names no lease.
  The request then runs uncounted: no count of requests in flight reads it, and its end reaches no circuit breaker and no stage.

- A release or a completion that names a remembered lease finds none, and the lease is remembered no more.

A stream can end with requests unanswered.
Two rules keep one lease standing for one request.

- **The stream's end.**
  A decide stream that ends gives up the lease of every decision it had not sent yet.
  No gateway could use them.

- **A request asked again.**
  A gateway whose stream ended sends each unanswered request again and marks it `again` (`DecideRequest.again` in [`contracts`](../contracts)).
  The controller ends the lease of the earlier ask at once, where it still waits for a dispatch, and decides the request anew.

What a gateway must hold to:

- The mark is for a request whose stream has ended, and the gateway reads nothing more from that stream.
  On a stream that is still open the earlier answer can still arrive, and it would carry a lease the mark has ended.

- A request sent twice without the mark is two requests.
  Each pick among them carries a lease of its own.

- A repeat that the stream answers `Busy` before a decider takes it ends nothing.
  The next ask of that request carries the mark again.

- The earlier lease is found by a 64-bit fingerprint of the request's id, among that gateway's own leases.

**A decode call differs in three points.**

- As a rule the pair's lease it names stays.
  An answer that was not sent gives back that call's issue where it still stands.
  A repeat with the mark takes back the issue that stands on the decode side, where a decode call issued it and no dispatch named it.

- While the pair's lease stands, a repeat without the mark is refused `decode_stands` once a call's issue is on the side and not given back.
  A side given back takes the next call by a first call's rules, until its 255 issues are spent.

- No fingerprint is searched.

Two counters tell what happened, on the admin listener's `/metrics`:

| Counter | What it counts |
|---|---|
| `smg_grand_central_decide_asked_again_total` | Requests whose `again` mark was acted on, by `earlier_lease`: `ended` where a waiting lease or a decode call's issue was ended, `none` where none waited. |
| `smg_grand_central_decide_answers_dropped_total` | A decider's answers that no stream took, by `cause`: `stream_gone` and `queue_full`. |

- `stream_gone` counts an answer whose stream had ended before the answer reached its queue, or with the answer still in that queue.

- After a stream's end a repeat can read `none`: the stream gave the lease up, or the first ask was never decided.
  That is no error.

- A marked request counts under neither label where its mark is not read.
  Among the cases: a frame the checks refuse, a replica that does not lead, raw prompt text, and a `Busy` answered before a decider takes it.

## When a gateway meets a new leader

A leader keeps its leases in memory, and no standby follows them.
A replica that takes the lead holds none of them.
A gateway tells it the requests it still holds, on the pages behind its `Hello` (`HelloPage` in [`contracts`](../contracts)).

- A `Hello` on protocol 3 that counts a lease or a pin owes its pages, and its `Welcome` follows the last.
  Any other frame in a page's place ends the stream.

- Each page comes within the `Hello`'s 5 seconds of the frame before it, and all of them within 30 seconds of the `Hello`.
  A stream that still owes a page at either end is closed with `DEADLINE_EXCEEDED`.

- The controller restores each single lease a page lists, and a pair's two sides.
  Each is under an id a controller minted, on a worker the controller lists at the rank the page names.
  `Welcome.leases_restored` counts them, a pair's side as one.

- A page names a worker by its id, and states the fingerprint of that worker's registration key beside it.
  Under an id it does not list, the controller reads the row on the worker it lists under that key.

- So a lease and a pin return to a controller that started anew and numbered its workers anew, and to a worker registered again since.
  A standby that takes the lead keeps its leader's ids, and reads no key for them.

- A row is restored by its id alone where it states no key, or one the controller lists no worker under.
  So is a row whose key's fingerprint two of the controller's workers share.

- The clock counts whole seconds since 2026-01-01 at midnight UTC.
  Each take reaches at least the starting second and exceeds every term the controller has seen, saved or accepted as a floor.
  A controller cannot start past the last 31-bit term.

- A lone controller rechecks its clock after locking any spec store and waits out each term's second before taking it.
  Successive runs get distinct terms while the clock advances.
  An initial wait of up to one second is silent.
  Longer waits and retake waits warn once per term.

- Controllers reject gateway and standby floors more than 65,536 above their term.
  Lone and Kubernetes leaders refuse a floor above their term until its second passes.
  They keep leading and spend no terms.
  Each new high refused by the clock logs one warning with the first retry second.

- A standby can follow a lower term.
  Each shared take reaches at least the current second because a restored lease file or Kubernetes Lease can look unchanged.

- A candidate takes above the current second if the record disappears, is emptied or falls below a term it saw stored.
  It still waits for any holder to expire.

- Only a lone controller waits for its clock.
  A standby whose clock trails the last term still leads within the failover bounds above.

- Two takes in one second, or a successor behind a faster clock, can put a shared term ahead of the clock.
  A Kubernetes Lease lost then can repeat that term, so replace a Lease only as described below.

- An election never publishes a stored term outside the 31-bit range.
  A controller using a lease file checks both files and durably saves its term in `<lease-file>.term` before leading.
  A retry saves the term before refreshing the lease so a standby can take over if the save keeps failing.

- A file elector without a separate term file must confirm the directory sync before leading.
  A retry confirms a visible take before moving its renewal time.

- Keep `<lease-file>.term` when restoring the lease.
  It records the term and the latest renewal time.
  A holder checks the term before renewing and both files before extending its lead.
  If the term is missing or unreadable, the holder stops renewing.

- A restored lease can hide a later renewal, and a gateway floor can raise a release's term.
  A standby checks the expired renewal or the releasing holder's original term against the saved record.
  A mismatch or a pending take costs one renewal deadline before leading.

- A standby that cannot read the saved term, or last saw a lower take held, counts as unsynced.
  The unreadable file also fails its election step.
  A nomination it matched before the failure still waives its wait.

- Before replacing a Kubernetes Lease or restoring both files, stop every replica and save the highest term separately.
  Set `SMG_GRAND_CENTRAL_LAST_SHARED_TERM` on every replacement, or set `ElectionConfig.last_shared_term` in an embedded controller.
  Each new take exceeds the saved term even if the clock lags.

- Upgrade all controllers and gateways together.
  A controller with 24 term bits cannot lead at term 16,777,216 or higher.
  The two builds also split a worker's `incarnation` at different bits.

- To roll back, drain requests and stop all gateways and controllers.
  Remove the lease file or recreate the Kubernetes Lease empty before starting the older controllers.
  Restart every gateway to clear its term floor, even with a lone controller.

- Turning off election in Helm deletes the Lease.
  First scale the Deployment to zero and wait for all replicas to stop.
  Save the final term from the Lease's `smg.policy/term` annotation.
  The `leaseTransitions` field counts acquisitions after the first, regardless of term jumps.

- For a lease file, stop all replicas and save the higher `term` from the lease and its `.term` file.

- When disabling election, set `SMG_GRAND_CENTRAL_LAST_SHARED_TERM` on the lone controller to that saved decimal term.
  In Helm, pass it as a string through `grandCentral.extraEnv`.
  A lone controller refuses to start until its clock passes that term.

- A lone controller without that setting cannot detect the switch.
  Skipping the handoff can reuse an id a gateway still holds.

- A controller started anew counts its lease ids from the first of its new term.

- Where a controller decides on several threads, it counts its lease ids on behind the highest one it restored.

- So one listed id can bring that count to the last quarter of a term's ids, where a leader hands its term over once.

- A replica that does not lead reads no page.
  It answers `NotLeader` where a page is owed.

- A lease the page says was dispatched is filed at once.
  It books its worker, and its end is counted and reaches the circuit breaker.
  No later lease of the pages lets it go ahead of that.

- A lease that still waits for its dispatch is filed by its own `Dispatched` frame.
  Until then its file remembers it, under the two bounds of [a late dispatch](#when-a-gateway-loses-its-stream): 120 seconds, and the file's last 4,096.
  Such leases take places of the file's own.

- A leader that did not issue a waiting lease holds the one worker its page names, as the first target of the lease's pick.
  A `Dispatched` frame at index 0 files the lease, and one at another index files nothing.

- So a gateway lists a waiting lease on the first target of its pick: the one a `Dispatched` frame names by index 0.

- A listed lease the controller holds already stays as it is held, and no stage hears of it.
  A gateway that says `Hello` again to the leader that issued its leases changes none.

- Such a lease counts as restored, whatever worker of those the controller lists at that rank its page names.
  One whose page names a worker it does not list stays as held and is not counted.

- One exception: a lease the controller holds as waiting, where the page says it was dispatched, is dispatched on the target of its pick that the page names.
  It waits a whole new dispatch deadline for that.
  Where its pick holds no such target it stays as held.

- The leader that issued a lease can remember its whole pick behind the lease's dispatch deadline.
  The lease is then filed on the target of that pick that the page names.
  A page that names a worker the remembered pick does not hold restores nothing.

- Of the gateway's single leases that its pages do not list, each that was dispatched is released as expired.
  One that waits for its dispatch is left to its five seconds.

- Where a page lists a side of a pair, each dispatched side of the gateway's pairs that no page lists is released so too, the side alone.

- So it is where the `Hello` says that it states all its gateway holds (`resume`): a gateway that says the word lists each pair it holds.
  Where neither is so, a pair's lease stays.

- On protocol 3, a `Hello` with no page that says it states all its gateway holds (`resume`) releases each dispatched side of that gateway as expired, a pair's sides too.
  One that waits for its dispatch is left to its five seconds.
  Without the word, no side is released.

- At that word the controller first drops each ticket that it holds of that gateway, so the capacity that a release frees goes to a request that waits.

- A session that a newer one replaced drops no ticket and releases nothing more by the word.
  It asks ahead of the drop and of each release, so it ends no ticket and no lease of the newer one.

- That read takes each deciding thread's file in holds of 4,096 leases, and lets the file go between two.
  A file that changes between two holds can keep a lease the pages omit: it stays until its end, or until its gateway leaves.
  The word's release reads so too.

- A session that a newer one replaced releases nothing more that its pages omit: it asks ahead of each release, so it ends no lease of the newer one.

**How a pair's lease returns.**

- Its sides are two entries under one id, joined whatever their pages and their order.
  The lease returns a side at a time, and whole or not at all: a side on a worker the controller does not list restores neither.

- A prefill the page says was dispatched files the pair, and the decode's dispatch follows where its entry states one.
  A pair both sides of which wait is filed by its prefill's own `Dispatched` frame.

- A decode side stated chosen is restored chosen.
  It books nothing until its own `Dispatched` frame.

- A decode side listed with no prefill is of a pair whose prefill ended at its gateway.
  The pair is filed with that side ended, by the decode's dispatch.

- A plugin hears no issue of such a decode side where the controller neither holds nor remembers the pair: that issue's pick names no prefill worker.
  It hears the side's dispatch and its end.
  Each stage of the controller's own hears the issue.

- A prefill listed with no decode is read and not restored.
  Neither is a pair whose decode is stated dispatched beside a prefill that waits.

- A pair the controller holds takes the dispatch its page states for a side that waits and for a decode that stands chosen.
  So does a side the dispatch deadline ended while the pair's other side was in flight, while its file remembers the lease.

- A pair the controller remembers with a prefill that still waits reads that prefill as ended where the pages list its decode alone.
  The decode's dispatch then files the pair under the pick its file remembers.
  Where the controller remembers that decode as ended, the page restores nothing.

- An id listed as a single's lease and as a pair's side ends the stream with `INVALID_ARGUMENT` at the last page.
  So does a pair whose two sides state two kinds.

- A page states no canary, and no revision of a prefill worker's row.
  So a pair that the controller neither holds nor remembers takes no second decode.
  Its decode call is shed `NoEndpoints` under `prefill-gone`, and the gateway sends the decode from the first answer.

**What a restored lease carries.**

- Its id, its worker and rank, its request's id, its session key and the tokens its request stated.

- Each side of a pair carries its own worker and rank, session key and tokens, and the stages hear each side's words.

- Its pick is that one worker.
  The pick's other targets are not on a page.

- It is dated at the restore, whatever age its page states, and stands under the spec in force then.

- It states nothing of what its decision did with a session key.
  It counts for its key's requests in flight, and the session table takes no word of it.

- A page says no more of its request: no tenant, no profile, and nothing a stage kept of its decision.

- No stage of this controller decided it.
  The stages hear its issue and its dispatch at the restore, as they hear any lease's.
  A count of sends keeps the dispatch for its time limit from there, and `bucket` books the stated tokens on its worker.

**What a restored pin carries.**

- Behind the leases, the controller restores the session pins the pages list, each on a worker it lists at the page's rank.
  A pin is a single request's key's, or the key's of one side of a pair.
  `Welcome.pins_restored` counts the pins that stand.

- A pin follows its worker's key as a lease does, whatever that worker's registration states now.
  Its role, its models or its wires may have moved since the session's last request.

- The key then holds that one worker, read last where its page says: `idle_ms` before the controller read the last page.

- The pin ends as a key of the shortest idle time among the sessions rules that the spec's bindings name does.
  That is the rule's next sweep once the time has run out, counted from that read.

- A pin past that end is not restored, and a key of a longer rule can be forgotten early.

- Where no rule states an idle time the pin has no end.
  Under a spec whose bindings name no sessions rule no pin is restored.

- The first decision that reads the key renews it under its own rule.

- A key that a decision of this controller began to follow keeps its pins until the controller forgets the key: no stated pin is written over them.
  That holds for a key it followed in an earlier term of its own, and for a key a decision claims.

- Of two pins stated for one key, the one of the later request stands.
  A decision's read of a restored pin counts as a request at its instant.
  A pin stated on a worker the key holds already moves the key's dates alone: its pins stand in their order.

- A pin that names no key, no worker or a rank past sixteen bits is read and not restored.
  Neither is a pin of a key the session table has no room for.

**What a gateway that follows a controller through this crate lists.**

- Its link keeps each lease a request took, from the answer the request took until the report of the lease's end leaves the link.
  A pair's lease is kept as its two sides, each until the report of its own end leaves.

- Each `Hello` to a replica whose `Leader` answer offers protocol 3 counts those sides, and its pages list them.

- A side whose dispatch the gateway reported is listed as dispatched, on the worker that report named.
  Any other is listed as waiting, on the first target of its pick.

- A pair's decode that its first decision named and no call issued is listed as chosen, on the first decode that decision named.
  It is stated under its prefill's lease and no session key: the link holds no lease of that side.

- A decode call's answer takes the chosen side's place: the side is listed as waiting on that answer's first decode.
  A call asked again with `again` takes that issue back, and the side is listed as chosen until the call's own answer.

- A side listed as chosen behind such a call keeps the lease the earlier call issued, and that lease's session key.

- A side whose end still waits for a session stays listed.
  Its controller holds it when the report comes behind the `Welcome`.

- A link that holds no such lease and no pin sends no page.
  Where no request of its host waits on a ticket either, its `Hello` says that it states all it holds (`resume`).
  No `Hello` to a replica without protocol 3 says so.

- At that word its controller drops each ticket that it holds of that gateway, as `client`, and releases each dispatched side, as expired.

- A link that holds a ticket says no word: said over a held request, the word would cost that request its place.
  It holds a ticket from the read of the answer that names it.

- A link that holds more than 65,536 sides lists none, and no pin.
  Its `Hello` does not say that it states all it holds, so its controller releases nothing.

- A side no dispatch was reported of leaves the list 120 seconds past its dispatch deadline.
  A pair's decode leaves so only once its prefill is listed no more, counted from its prefill's end where one was reported.

- A decode still listed as chosen leaves with its prefill: no report of its own follows.

- A controller that refuses the pages names the page: `UNIMPLEMENTED` or `INVALID_ARGUMENT` in words that begin `HelloPage`.
  One that reads no page says so behind its `Welcome`.
  The next `Hello` then sends no page and does not say that it states all, and the one after it pages again.

- A replica that answers that it does not lead changes nothing here.
  Neither does a refusal behind the pages that names none, nor a dial that reads no `Welcome` in time.
  The next `Hello` pages again, and a lease the first one restored stays on file.

- A session can lose a lease's `Dispatched` frame.
  Its controller then holds the lease as waiting, and the next page turns it: the lease is listed as dispatched.

- A lease listed as waiting can then be sent to another target of its pick.
  A leader that did not issue the lease files nothing for that `Dispatched` frame.

- Its link keeps a pin for each session key: the worker and rank the key's last request was dispatched to, and when.
  The pin stays behind the request's end, and pages of their own list the pins behind the leases.

- A side of a pair pins its own key so.
  A decode that no call issued states no key and pins none.
  One whose call's issue was taken back keeps that call's key, and its dispatch pins it.

- The link keeps at least the 32,768 keys it sent last, and 65,536 at the most.
  It applies no idle time: it lists a key however long the session idled, and the controller restores none past its rules' idle time.

- The link states a worker's key where its keeper's worker list holds the worker, and for one that left the list among the last 4,096 that did.
  It keeps the keys of 8,192 such workers at the most, and a link with no keeper states none.

- A pin idle for over 49.7 days is stated at 49.7 days, the most its page's field can say.
  Where a rule states an idle time the controller restores no pin stated so: its age is not known.
  Where no rule states one it is restored.

- Pages that list a pin and no lease have the controller release every dispatched single of the gateway it has on file: the link holds none.

**What is not restored yet.**

- A lease or a pin on a worker that a controller started anew has not registered again by the time it reads the pages.
  Its key names no worker then, and the row waits for no later registration.

- At such a controller, a row that states no key.
  A gateway of an earlier build states none, and neither does a link with no keeper.

- At a controller started anew that decides on several threads, a lease of the term it leads whose id is in the last quarter of that term's ids.

- A session's pin where its gateway lists none: a key its link no longer keeps.
  Behind a change of leader such a session is placed anew at its next request.

- The worker a gateway's own engine chose.
  Such a request writes no pin: the link lists the pin of the key's last request its controller placed, where there was one.

- The session key of a decode listed as chosen that no call issued.
  Its page states none, so the restored side holds no key until a decode call issues it.

- Where an encode request's items went, and a lease the gateway's own engine minted.
  The link lists neither: an encode request's lease is listed as its pair's two sides.

## Updating a spec

### From a file

- Use a path that leads to a regular file of at most 128 KiB.
  The reader follows symlinks, and a `.json` extension of the path given selects JSON.

- The controller checks the file at startup.

- The watch reads a changed identity after two matching looks, one second apart.

- A controller is woken by the file system's change notices, and looks every 30 seconds besides.
  Under a shared lease it also looks when it starts to lead.
  Where the file's directory cannot be watched, it looks every second.

- A rejected update leaves the running generation in place.
  It is logged and counted once per settled file state for each take of the lead.

- A read that fails on a file that stands, as when no file descriptor is left, is no state of the file.
  A leader counts the same error on one state once per lead; a standby counts none.
  Both read the file again each second until a read works.

- Unchanged specs count as neither apply nor rejection.

- A fast same-size edit can escape detection if the file identity does not move.
  The limit is the identity's, with change notices or without: a notice wakes a look and adds no word of its own.
  An update that stays unstable can be rejected.

### From a spec store

- The standalone controller CLI no longer accepts `--spec-store` and requires `--spec-file`.
  Write RPCs (`APPLY_MODE_ENFORCE`, `APPLY_MODE_AUDIT` and `RollbackPolicySpec`) return `UNIMPLEMENTED`.
  The library's `Controller::spec_store` still uses an existing directory with a lock and support for hard links, with a process-local lease.

- Startup loads the newest file that runs.
  An empty directory is refused at bind time, because write RPCs return `UNIMPLEMENTED` and no first apply can arrive.
  Preload a generation file or use `spec_file`.

- The store is read-only through `Controller`: no RPC persists new files to it, and files already on disk stay as preloaded.

- A competing start waits up to the shutdown grace for the lock.

- As a rule startup runs the newest file under the number in its name.
  It does so also where the host's store already runs that spec under a lower number.

- Where newer files do not run, startup runs the newest one that does: so a spec an older build stored under a looser rule stops no start.
  A file does not run where this build cannot parse it, or its validator refuses it.

- Each refused file counts once in `smg_policy_spec_apply_total{result="rejected"}` and logs one `policy spec rejected` line with its number and reason.

- `smg_grand_central_spec_store_refused` counts the refused files above the running spec, until the host's store runs a generation above them.
  It is the series to alert on: the start counts its refusals before the first scrape, so the counter's rate shows none.

- A file that cannot be read refuses the start, and no older file is tried: a fault of the storage never starts an older spec.
  A link under a file's name is not followed, and only a regular file is read.

- After the start, the running spec is the file it applied: its number, digest and bytes.
  Where the host's store runs a higher number already, the start is refused.

- A refused file stays on file, and the read call answers its bytes as stored.
  Where this build cannot parse them, as for an unknown key, the answer has no digest and no mode.

- The read call refuses a file over the size bound, by that bound.

- A dry run takes a number above any refused file on disk; write modes and `RollbackPolicySpec` return `UNIMPLEMENTED`.

- Where no file runs, the spec store is not bound, and the refusal names the newest file and its reason.

- Where a refused file holds the largest number a `u64` holds, no number is left: a dry run of a changed spec is refused as `no number is left`.
  A dry run of the running spec is answered as no change.

- To go on from there, stop the controller and move that file out of the store before restarting.

### Generation numbers

- A zero or omitted number starts at 1 and increments on change.
  A file can claim a higher number.
  Behind the largest number a `u64` holds, a change that states none is refused as `no number is left`.

- A dry run against a preloaded store takes the next number above the highest generation on file.

- Changed content under the standing number, a stale number, or an out-of-order store number is refused.

- An apply of a spec identical to the standing one, with the standing or automatic number, puts no new generation in force.

- The digest is a `sha256:` digest of the parsed content in its canonical form, with the generation line zeroed.

### The three calls

- `ApplyPolicySpec` serves `APPLY_MODE_DRY_RUN` only, with `yaml` or `json` as the format.
  `APPLY_MODE_ENFORCE` and `APPLY_MODE_AUDIT` return `UNIMPLEMENTED`.
  An omitted or unknown mode returns `INVALID_ARGUMENT`.

- `DRY_RUN` checks the candidate spec against the running generation and changes nothing.
  It can take the current `expected_digest` as a guard.

- A verdict can include before and after needs, or one issue with a field path when one applies.
  Every `DRY_RUN` answer carries `read_only` true.

- `GetPolicySpec` returns this replica's standing spec, or a generation by number if held.
  It returns `NOT_FOUND` when none is held.

- A controller with no spec source and no spec held serves neither `GetPolicySpec` nor `ApplyPolicySpec`: both return `UNIMPLEMENTED`.
  A replica built with no source serves them once it follows a leader's spec: `GetPolicySpec` at once, `ApplyPolicySpec` dry-run where it leads.

- `RollbackPolicySpec` returns `UNIMPLEMENTED` on every controller.
  Edit `--spec-file` to change or roll back the policy spec.

- The dry-run queue has room for up to 32 waiting.

- Dry runs use the same 128 KiB cap as the file, with a separate bound on decoded YAML expansion.

### An audit

- `AUDIT` hands over a spec that serves no request.
  Its profiles run as [shadows](policy-spec.md#a-shadow-profile) beside the standing spec's bindings.

- The controller composes one spec of the two and applies it as the next generation.
  It is the standing spec, with each audited profile copied in under `audit/` and its own name.

- A binding of the audited spec stands at its standing binding's place.
  It states that binding's fields as they stand and differs in its profiles alone.

- A spec that writes no binding is read as one binding of its one profile, as the validator reads it.

- The two specs agree on `view`, `index`, `signals`, `sessions`, `admissions`, [`tenants`](policy-spec.md#tenants), `plans`, `explain` and every `plugins` entry both name.
  A `plugins` entry is added where a copied profile names it.

- A binding takes a shadow where its audited profile states something else than its standing one.
  A pair names its shadows by side, and its encode side takes none.

- A profile the audited spec states unlike the standing one, or adds, is one a binding names for its live decisions.
  One that no binding names so, or that a canary or a shadow names, refuses the audit by its name.

- An audit that would change anything else is refused, by the first path that differs.
  So is one that differs in no profile, and one that is due beside a shadow the standing binding names itself.

- The composed spec passes the validator as every spec does.
  What a shadow cannot do in a build, an audit cannot.

- The controller writes the composed spec out as YAML, under the cap of 128 KiB, which it refuses by the composed spec's own size.

- `GetPolicySpec` answers those bytes with the mode `AUDIT`, under their own digest.
  They hold no comment and no layout of the standing spec's.

- The status says `AUDIT` while the audit stands.
  Under a store an `ENFORCE` ends it.
  A second `AUDIT` replaces it and holds nothing of the first.

- The same audit sent again changes nothing, whether its spec writes no `generation`, the standing one or the next.

- Under a store, a rollback to an audited generation runs it again as an audit, and a start reads the mark off the newest file.

- No spec handed to a host's door writes a profile under `audit/`.
  A file, an apply in every mode and a dry run refuse it by the name, on a controller and in a host's own process.

- A spec store of an older build can hold a spec whose binding names a profile under `audit/` as its shadow.
  This build answers `AUDIT` for it until another spec is enforced, and the next audit replaces that shadow.

- A gateway that follows is pushed the composed spec.
  One that refuses it keeps its spec, and the audit then runs at the controller alone.

- An audit's agreement is read in the shadow counts, by the standing binding's place.

- A request that names its profile under `override: allowed` is decided by the standing spec's profile of that name.
  An audit's shadow runs at the binding that names the profile for its own decisions.

- Not built: a dry run of an audit.
  `DRY_RUN` checks a spec as an enforce's.

- A pair's audit counts each side beside the pair's first decision through a served controller.
  It counts each side beside an encode request's first decision too.
  A decode call counts the decode side beside its decode decided again.

- A pair that a controller answers ahead of the pair's decision counts no side.
  That is a pair with a list that holds no worker, or none that its gateway dials.
  It is also one whose wire modes or subset hint leave it none of those workers.

- A decode call is answered ahead of its decision in the same cases, by its decodes' list alone.
  Such a call counts none.

- An encode request is answered ahead of its pair's decision where a pair is.
  So is one with a key where its gateway dials none of the encoders, or its wire modes or subset hint leave it none.
  Such a request counts no side.

- A request declined for the profile it names is answered ahead of the engine's decision too.
  Such a pair, encode request or decode call counts no side.

- A served pair, encode request or decode call whose workers its gateway vetoes is decided by its profiles.
  Where they shed it, its shadows are counted as `skipped`.

### An audit under a file

- Under a file `AUDIT` is taken as under a store, and nothing is written.
  The composed spec enters as the next generation, in memory.

- The answer is accepted, with the composed spec's number and digest.
  It reads `read_only`: the source takes no write.

- The file then states the audit's base, and not what runs.
  `GetPolicySpec` answers what runs.

- The audit takes the next number, which no line of the file states.
  A file that then states that number is refused as changed under its line.

- A write of the file ends the audit: an `ENFORCE` and a rollback stay `read_only`.
  Write the next spec with no `generation` line, or with a number above the audit's.

- Two moves of the file end an audit through a take-over: a changed spec, and a `generation` line above the audit's number.

- The same bytes written again end it at the look of the replica that leads, where the file states no number.
  A standby holds that file as stood, so a take-over ahead of that look keeps the audit.

- A take-over ends no audit.
  A standby follows the audit's generation and says `AUDIT`, one that starts beside it too.

- A standby holds its own file as stood where the file is the audit's base, under no number or a lower one.
  Its take then reads no file, and it reads no difference from its leader.

- The base is the file with its bindings as written.
  A file of one profile is the base with its one binding written out, and with none.

- A restart of every replica ends an audit: each starts from its file, and the audit is on no file.

- The call is checked as under a store.
  A format nobody names returns `INVALID_ARGUMENT`, and a stale `expected_digest` returns `FAILED_PRECONDITION`.

- A full write queue returns `RESOURCE_EXHAUSTED`, and a leader that holds no spec returns `NOT_FOUND`.

- An audit whose replica stops leading under the call enters nothing, and the call answers `UNAVAILABLE`.

### In a host's process

A host that embeds the store takes the same door with the crate's `operator` feature.

- `document::operator::DocumentManager::new(store, catalog, denied_headers)` makes it.

- `apply` takes the host's spec as bytes, YAML or JSON.
  It checks the spec over the host's catalog and denied headers, and runs it.

- A changed spec that leaves `generation` out runs as the next generation, by the rule of [Generation numbers](#generation-numbers).
  One that states a higher number runs under that number.

- `dry_run` checks a spec and applies nothing.

- A catalog can carry the host's own judge of a spec (`StageRegistry::judged_by`).
  Both calls ask it ahead of the check, and refuse in its words what it refuses.
  [A host's own check of a spec](extending.md#a-hosts-own-check-of-a-spec) has its rules.

- A refused apply counts once in `apply_counts`, and a dry run counts nothing.

- `document::operator::MAX_DOCUMENT_BYTES` is the 128 KiB bound, and `Format::named` reads `yaml` or `json`.

- `standing` reads the generation that runs, and `apply_counts` the applies.
  `status` can read that generation too.

- `document` hands the running spec's bytes where the manager holds them.
  It takes the number 0 or the running one, and answers `NotHeld` for any other.

**Errors a host can print.**

- `EnforceRefused` and `NotHeld` are errors a host can print.
  `NotHeld` holds what was asked, what is held, what stands and what a spec store has on file.

- Printed, `NotHeld` says what was asked, then what the spec store has on file.
  Where no store is bound it says what is held and what stands.

**No spec store is bound in process.**

- `writable` says so.
  There `roll_back` answers with the refusal `not persisted: no spec store is bound`, and so does `enforce` once its `expected_digest` guard has passed.

- The spec store itself builds on Linux and macOS.

- A host that starts from a file names the file's form with `document::operator::Format::of`: a `.json` extension selects JSON.
  It reads the bytes with `Format::read`, the read an apply passes too.

### Under a shared lease

- A standby follows the leader's spec if replication is configured and working.

- It validates its own file at startup, and watches without applying it while following.

- While its standby is synced it runs the leader's generation, and compares its file with it.
  It compares at each file change, entered generation, start of its sync, and end of a restore's loss (below).
  A difference warns once per generation, and again at the first sync after a lead.

- `smg_grand_central_spec_file_differs` reads 1 while that difference lasts, the replica does not lead, its standby is synced and no restore's loss stands.
  A file that cannot be read, or that the pass refuses for another reason than its line, differs in nothing.

- A leader's snapshot always states its standing generation number to a standby sending `x-smg-snapshot-generation` set to `1`, even at generation 0 or with no document held.
  A standby whose generation differs from a document-less snapshot refuses it, drops sync and requests another snapshot on retry.

- A snapshot from an older leader with no generation, or a document-less one at the standby's nonzero generation, keeps the replica's own.
  It compares nothing until a document lands, its bytes are confirmed, or a take starts a higher term.

- On promotion it may apply its file after it settles.
  A file already observed running since the last change is skipped.

- An unnumbered spec the standby never saw run can take effect on promotion even if its file is older.
  An explicit generation keeps a stale number from taking over.

- A standby sees a file change when the file system tells it, and otherwise at its 30-second look.
  A change that the file system does not tell, replaced within that time, is one the standby never saw run.

- A controller that holds no spec decides nothing.
  It answers each request `Busy` with no reason, and the request's gateway decides it, or asks again where the request holds a ticket.
  A first ask of a band the gateway's own spec holds waits on the gateway's own ticket.

- So it is for a controller with no spec source and for a new leader awaiting its first spec.

**A file lease on slow storage.**

- Each renewal syncs and renames the saved term file and the lease file.
  Directory sync is best effort once the term is durable.
  With the default timings, a slow renewal can stop decisions, close sessions or lose the lease.

- While each write of the lease takes longer than `--lease-renew-deadline-ms` and less than `--lease-duration-ms`, the controller that holds the lease keeps it, and no controller leads.
  Each gateway then decides by itself, under the spec it holds.

- Keep the lease file on a quiet local volume.
  On a volume that other work writes, a sync can take over a second.

- For slower storage the lease flags can give more time.

```sh
--lease-duration-ms 15000 --lease-renew-deadline-ms 10000 --lease-renew-period-ms 2000
```

### Sends across specs

A profile's tally of sends holds the host's sends to each row that still count (`StageBuild::dispatch_credit`).
A read applies its own spec's limits.
It lets go the sends made `sent_report_delay_ms` before the row's report sample or longer, and those made `sent_ttl_ms` before the read or longer, where the spec sets it.
A folded send goes when the newest send of its fold does.
A read at a request clock of zero (`RequestFacts::now_micros`) applies no `sent_ttl_ms`.

A row folds what stands past 8,192 entries: its newest sends keep an entry each, and one or two folds hold the older ones.
A folded send counts on.
A row with 49,152 folded sends folds no more: where it would fold, it lets go the oldest sends outside its folds, down to 8,192 of them.

- The tally carries over to the next spec, when both have a stage that reads it.

- A `least-load` in the new spec keeps the dispatches held under the standing one.
  So its estimate does not restart at a new spec.

- The profiles of a spec that set the same `sent_ttl_ms` and `sent_report_delay_ms` read one tally.

- That tally carries over to the tally under the same two settings in the next spec, whichever profiles read it there.
  A profile under a new name keeps the sends where its settings stand.

- Under the same two settings the two generations share the entries that stand at the carry.
  A send that one read releases has left the other too.

**A tally under two settings that no standing tally has.**

- It shares none.
  It takes a copy of the sends the standing tallies hold: for each rank of a worker, those of the tally that holds the most.

- So a changed `sent_ttl_ms` applies from the next read.

- One tally is the exception, where both specs state an admission's load limit: a load limit's tally under another `sent_report_delay_ms`.
  Under no `sent_ttl_ms` it goes on with a standing tally: the one its load limit read, or one that the push leaves behind.

- That standing tally has no time limit and no `spill.uncached_credit`.
  The load limit's tally shares its entries and reads them by its own delay ([the admission step](admission.md)).

- It takes the one its load limit read where the push leaves that tally behind.

- It takes it too where another tally keeps the old settings and no load limit reads that tally.
  That tally then takes a copy, and each profile that reads it is built anew though nothing of its own changed.

- Where a second load limit's tally holds the one its load limit read, the load limit's tally takes a copy of it.
  The standing tally hands that copy each later send and end that a request decided under the spec before tells it, so the load limit reads on.

- The tally that an admission's load limit of `sent.uncached_tokens` reads is no such tally: it credits a send's remainder.
  Under settings that no standing tally has it is built new and takes a copy.

- Under no `sent_ttl_ms` that load limit reads the copy as ended: the term starts with no send.
  Under `sent_ttl_ms` it reads each send of the copy to that limit, at the size the copied tally gave it: whole, where that tally counts whole.

- A send that every standing tally has released is in no copy.
  A tally starts empty where no tally stands.

**Who makes the carry.**

- A refused spec takes nothing.

- `MemoryStore::apply` makes the carry before it publishes, and `InProcess::apply` before its new spec decides.

- A host with a store of its own calls `Engine::succeed` where it swaps engines.

- A dispatch can name a worker that a served controller's worker objects no longer hold at that rank.
  As a rule it opens no entry in the tally: one that races the removal can.

- Where the rank's entry still stands, such a dispatch is counted there, until the removal's word drops the entry.

### A running engine

`InProcess::apply` puts a spec in force on an engine that stays.

- A host must publish each worker list again after `InProcess::apply`, as the gateway and controller do with `WorkerRegistry::publish_again`.
  Without republishing, each apply appends a value to the cell's chain, and old values stay allocated and walked past until the list is published again.

- A dispatch can be said behind a new spec for a decision made under an earlier one.
  Where that decision holds a lease, every tally of sends in force counts it once, whether the tally stands since that spec or was built since.

- A pair's decode is counted where its side is issued, by every tally in force then.
  Its dispatch enters no tally, and a tally built since holds that send only where it carried over.

- A decision that holds no lease tells no dispatch, but for a placement that owes its send.

- A spec that takes no word of a lease gives none.
  A spec whose session table alone takes that word gives none to a single request the table has no word for, nor to a pair with no session key.

- `InProcess::place` can give a single request no lease where tallies of sends alone take that word: its placement owes its send.
  Every tally of sends in force counts that send once, a tally built since too.

- `InProcess::place` can give a single request with a session key no lease where the session table alone takes that word.
  It follows its key's pin, and its placement owes the table its send.
  The table hears it once, as a lease's dispatch, whatever spec is in force then.

- A tally that credits a remainder counts what is left of an owed send, by what the send's decision said the worker holds.

- Where an admission with a load limit is on and no stage of the spec reads a tally, sends are counted for those load limits alone.
  The place one pick decides then owes its send only over a list that shares a worker with a load limit's pool.

- A worker that enters such a pool is read without the sends placed on it earlier.
  The load limit reads it low by each until its request ends or a later load report covers the send.
  A stage that a later spec brings reads its tally without those sends too.

- A pair whose request states a later decode holds its lease under either spec.
  A tally that a later spec brings does not count a decision with no lease and no send owed.
  A later pick that reads the tally is made without that send.

- A dispatch told while an apply is under way can miss a tally that apply builds new.

- No profile's tally counts the dispatch of a pick that a sessions rule keeps from the profile (`rule_placed: untold`).

- Where an admission with a load limit is on, the admissions count that dispatch in a tally of their own, which their load limits alone read.
  Each reads that tally less each pick whose request has ended, where its host tells that end and its profile sets no `sent_ttl_ms`.

- The session table can still hear that dispatch.

- A pair's decode asked again behind a new spec tells its issue only to stages the spec in force kept from the pair's own spec.
  Among them it tells those that hear an issue.
  It tells none where a sessions rule keeps the side from the profile.

- Up to 1,024 custom profile names per process (at most 256 bytes each) are kept for the life of the process.
  Overflow or longer names collapse to `other`, shared with a profile named `other`.
  Built-in presets, `encode`, `prefill` and `decode` take no custom slot.

- Up to 1,024 distinct plugin names per process (at most 256 bytes each) are kept for the life of the process.
  Reloading an already-kept plugin name reuses its entry; loading a new distinct plugin name beyond either limit is refused.

- A profile named `<preset>:<model id>`, the id not empty, that places that model's single requests is labelled by its preset's name.
  Routing-key header names stay owned by their key sources and are released when no spec or caller holds them.

- `Members::standing` and `Members::facts_of` can run under the lock a change of membership is told under: `InProcess::apply` calls them so.
  Neither may call `forget`, `joined` or `apply`.

- `InProcess::spec` counts a reference at each call, and `DecisionEngine::with_spec` borrows the spec for the call.

### What a new spec keeps

`InProcess::apply` keeps what it can of the spec it replaces.

- A profile keeps its stages where its name and its block are the same in both specs, and so are the spec's `signals` and its `view`.

- Changes confined to `view.headers` and `view.routing_key` keep the stages too.
  The host reads both for the request.

- A stage that reads a header by a place its host wrote is kept as it stands: it reads that place of the new list.

- A profile that names a plugin keeps its stages where the plugin's entry under `plugins` is the same in both specs too.
  A changed entry builds anew the profiles that name its plugin, and no other.

- A plugin hears a lease's words through one stage: its first `score` or `pick` place, with the profiles taken in name order.

- Where an apply builds that stage anew, the new stage of the plugin's name hears on: the plugin hears a lease issued before the apply to its end.
  A kept profile that names the plugin elsewhere forwards none.

**A profile built anew.**

- A profile is built anew too where one of its stages, built again, says otherwise of itself than the standing one.

- That is other words of a request's life to hear, or anything else the engine reads of a stage when it builds a profile.

- The words to hear and `Lifecycle::keeps_loads` are compared as the two stages answer at the apply, and as each answered at its own build.

- A factory of the host's own may build such a stage: build the same stage from the same text.

- A stage built again under another name is refused: validation holds every build to the name the stage is registered under.

- A profile is built anew too where a load limit's tally goes on with the tally that the profile read ([Sends across specs](#sends-across-specs)).
  Such a push changes the `sent_report_delay_ms` of a profile under a load limit, and this profile shared that profile's tally.

**A plugin's stage built anew.**

- A plugin outlives the stage that forwards a lease's words to it.
  The stage of the same name in a profile built anew hears on for it, where that stage forwards too.

- The engine tells that stage's plugin the later words of a lease the earlier stage could hear.
  The stage's fallback hears none of them.

- The hearing is handed on whatever the spec keeps.
  Behind a spec that changes `signals` or `view`, every profile is built anew and the plugin still hears on.

- Stages are matched by name, one for one in the profiles' order, over one stage table that took no stage between the two specs.
  Over a table that took one, nothing is carried.

- A spec that names the plugin under no `score` or `pick` ends its hearing of the leases in flight.
  A later spec that names it again does not take them up.

- So a plugin that counts by lease bounds the life of each count.

- A stage of a host's own can hear on the same way: it names the part that hears on (`Lifecycle::lasting_part`).

**The tally of sends.**

- A tally of sends stands where the standing spec holds one under the same settings, whether a profile that reads it is kept or not.
  A profile built new reads that tally, and a send is counted once, whichever of the two specs it is told under.

- A tally under settings that no standing tally has is built new, and takes a copy as [Sends across specs](#sends-across-specs) says.
  That section names one exception: a load limit's tally under another `sent_report_delay_ms` can go on with a standing tally.

- Where a load limit's tally goes on so with the tally that another profile read, that profile's tally is built new too and takes a copy.

- Profiles under the same `sent_ttl_ms` and `sent_report_delay_ms` read one tally.
  A spec that states neither puts them all under one.

**Which stage table.**

- The keep stands between two specs validated over the stock stage table.
  It also stands over one `StageRegistry` of the host's own as it stood at both validations.

- A host that builds its table anew for each spec keeps no stage: its tallies of sends go on.

- A host's judge on a table (`StageRegistry::judged_by`) builds no stage.
  The keep stands over a judged table as over the same table with no judge.

- A stage that a validation built for a kept profile is let go at the call.

### A replaced spec

A spec that `InProcess::apply` replaces lives until three things end.

- Its last decision ends, and its last `SpecHandle` is let go.

- Each thread that read it last at an entry of an engine makes another entry or ends.

**Where a stage is dropped.**

- The stages the new spec did not keep are dropped by their last holder.
  That can be a handle to an older spec that shared the profile, or a host's own clone of a profile (`Engine::profiles`).

- As a rule that is a thread that asks the engine.
  It drops them at its next entry of an engine or at its end.

- An entry is a decision that takes no `SpecHandle`, a lease's word, `DecisionEngine::with_spec`, or a read such as `InProcess::explained`.
  `InProcess::spec` is none: its handle is a counted reference of its own.
  `InProcess::apply` and a word of membership are none either.

- A stage whose drop blocks holds that call meanwhile.

- A drop that panics there unwinds out of that call.

- It aborts the process where the call is made while the thread already unwinds.
  A `DecisionGuard` dropped with a report owed speaks for its lease there.

- It aborts the process at a thread's end too.

### What the validator refuses

The validator refuses these, among others.

- Unknown fields of the spec, a non-null `kind` and a wrong API version.

- In a spec's text, a map key that is a sequence or a map, and a key written twice.

- An empty profile name, a header name that is not lowercase, and a binding's model that is empty, holds two stars, or holds its star in the middle.

- A binding's range with neither `min` nor `max`, or with `min` above `max`.

- A binding that names no profile or an unknown one, or leaves a side unnamed.
  The validator also refuses a map under `single` or one name under a plan with several sides.

- No bindings at all in a spec of more than one profile.
  A spec of one profile and no binding binds it to every request that takes one worker, and to no other.
  Two bindings may match one request: the first then wins.

- Unsafe headers, unknown stages, unsupported active fields and stage factory errors.

The one exception is the parameters of a stage you register to take them: its factory reads them, and an unknown field passes unless the factory refuses it.
[A stage with parameters](extending.md#a-stage-with-parameters) shows a type that denies them.
A refusal can be about the whole spec.
The validator messages in these two examples also appear in startup or apply errors.

<!-- refused -->
```yaml
apiVersion: smg.policy/v1
profiles:
  default:
    filter: [ready]
    pick: random
```

```text
profile "default": unknown filter "ready"
```

<!-- refused -->
```yaml
apiVersion: smg.policy/v1
profiles:
  default:
    pick: random
tenants:
  acme: {}
bindings:
  - match: { model: "*", tenant: acme }
    profile: default
```

```text
bindings[0].match.tenant: the tenant matcher is not in this build
```

The second refusal is the validator's over a catalog whose host does not state a request's tenant.
The standalone service states the tenant and takes this spec.
An SMG gateway states it too, and refuses `acme` as none of its tenant keys: see [the tenant and the priority band](policy-spec.md#the-tenant-and-the-priority-band).
