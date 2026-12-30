# Grand Central: the design of the controller

Section 10 of [the design](design.md), on a page of its own: section 10 and its parts are below, and any other section number names a section that `design.md` holds or points to.

## 10. The controller **[partly]**

The controller is the binary `smg-grand-central`.
[Run as a service](run-as-a-service.md) says how to start one, and [the reference tables](reference-tables.md#the-controllers-flags) list its flags.
This section fixes the direction.
The switch to worker objects is made in steps: 10.1 says what is on main.

### 10.1 On main

It starts from a policy document (a watched file, or a folder it keeps).
It serves gRPC on three listeners (gateways, operators, standbys) and HTTP on an admin listener (probes, version, metrics).
It elects a leader by a leader lease, held in the process, in a file, or in a Kubernetes Lease object.
That lease is not the lease of section 6.

A replica that takes the lease leads under a term, a number above every term its election read or was told.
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
  a record it writes asks for the worker's cache events where the document in force at the find reads them for the worker's first model, and behind a document applied later the leader's discovery states again for the records it wrote whether each asks for them

- worker objects: a second form of the same workers, of the worker crate's type;
  each states its registration's overload thresholds over one default, which its start states (8 queued requests and 0.8 usage by its flags' defaults), an external record's over none, as every record's is while the document in force switches the default off, and the load monitor judges by them while the replica leads;
  an object's status leads its record's, and a single request's decision reads the workers here

- loads: a single request's decision is given the monitor's snapshot where the document reads reports and keeps none;
  the store holds no load table

- cache index: an index in the worker host's KV tables (`worker_host::KvTables`), which the holder of the worker objects is handed;
  a decision reads it through the engine's two index traits (`worker_host/kv_read.rs`): for a single request of token ids of a model whose index holds a block, and on a pair's side beside the engine's own record of sent prompts, which can speak there for a worker the index holds no block for.
  On a pair's side the record can speak for every worker on a request given as text, or under a side's profile that reads the record alone (`source: predictor`).
  Under a tree index a single request reads no record, unless its profile is named no row and is handed its column whole.
  While the index holds no block, a single request of token blocks that is named its rows can be decided in the controller's own tree of sent prefixes (section 4.5).
  A single request whose profile reads sent prefixes and is handed its column whole still reads the record here.
  Every frame carries its block hashes, and such a decision is decided inside a lent tree only for a request that carries no list.
  A single request hashed by its text can be decided in that tree whatever the index holds

- leases: not replicated to a standby: a replica that takes the lead learns a gateway's single leases and its pairs' from the pages behind its hello (the `HelloPage` frames that follow its `Hello`), where they list them;
  a lease that counts for its session key steps that key's count on its worker's object, which a controller's in-flight cap reads (10.2);
  a single request's session pins are the engine's own table, one for the store's life, and a replica that takes the lead restores the ones a gateway's pages list

The gRPC service (`crates/grand_central/contracts/grand_central.proto`):

| Call | For | On main |
|---|---|---|
| `Decide` (stream) | a gateway asks for one placement | [below](#on-main-call-by-call) |
| `Session` (stream) | a gateway reports dispatched, completed, released | [below](#on-main-call-by-call) |
| `WatchWorkers` (stream) | a gateway follows the worker list | [below](#on-main-call-by-call) |
| `RegisterWorker`, `PatchWorker`, `DeregisterWorker` | operators | served |
| `FlushWorkerCache` | gateways and operators | served by the leader; purges sent-prefix trees and predictor records |
| `ApplyPolicySpec`, `GetPolicySpec`, `RollbackPolicySpec` | operators | [below](#on-main-call-by-call) |
| `GetSnapshot`, `Explain` | operators | [below](#on-main-call-by-call) |
| `Leader` | anyone | served by every replica |
| `Replicate` (stream) | a standby follows the leader | served; [the leader changes](what-breaks-when-a-part-fails.md#the-leader-changes) says when a standby copies the worker list |
| `StepDown` | an operator hands the leader's lease over | [below](#on-main-call-by-call) |
| `WatchRegime` (stream) | an autoscaler follows the overload word of each model and zone | served by the leader |

#### On main, call by call

- `Decide` (stream): served;
  the gateway's regular HTTP router asks it for a single request

- `Session` (stream): served in part: hello, dispatched, completed, released and a gateway's veto.
  The policy document is pushed behind every welcome where the controller holds one, and at each generation that enters.
  The gateway's answer is kept.
  A controller restores the single leases and the pairs' sides a gateway lists on the pages behind its hello, on protocol 3 ([what each call does](service.md#what-each-call-does)), and the session pins they list behind them.
  The link of the reference client (`service/client/link.rs`) lists its single leases there and each side of its pairs', and its sessions' pins behind them, a pair's side's too.
  A hello says whether it and its pages state all its gateway holds (`Hello.resume`).
  The reference link says so where its list is whole and no request of its host waits on a ticket.
  Behind one that says so on protocol 3 and counts nothing, a controller drops each ticket and releases each dispatched side it still holds of that gateway.
  A gateway under a controller's address says its hello on it, puts each pushed document in force and reports the requests its controller placed, and the end of one its own engine decided behind an ask.
  It says the veto of its own circuit breaker there

- `WatchWorkers` (stream): served by the leader, and by a standby while it is synced with its leader's log: the leader's rows and events, at the leader's places.
  A standby that is no longer synced ends its open watches as it refuses a new one

- `GetPolicySpec`, `ApplyPolicySpec`, `RollbackPolicySpec`: the controller serves `GetPolicySpec` (on the leader and on a synced standby) and `ApplyPolicySpec` in `APPLY_MODE_DRY_RUN` only (on the leader, always with `read_only: true`).
  `APPLY_MODE_ENFORCE`, `APPLY_MODE_AUDIT` and `RollbackPolicySpec` return `UNIMPLEMENTED`; change or roll back the policy by editing the watched `--spec-file`

- `GetSnapshot`, `Explain`: served by the leader;
  `Explain` only for decisions that were sampled.
  A standby that is synced with its leader's log answers four slices of the snapshot under its own name: the leader's worker rows and spec status, as the log told them, and its own plugins and cache index's summary.
  It refuses a request that asks the health, the loads, the sessions, the leases or the gateways, whole and by the slices' names: they are its leader's own state, which no entry of the log carries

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
A frame that names its worker can leave the three lists (below).
It is shed ahead of any decision, or its pair's entry decides it where the encode pass is not laid for it.
Any other is decided at the prefill phase, for both sides of the pair and for each item's encoder, by `InProcess::decide_encode_without_lease` over the registry's three lists of its model, with the holder's pair classes and its encode columns.
Its pick is issued as a pair's is, with no lease for an encoder, and its answer names each item's encoder beside the decision (`DecideAnswer.encode`).
The answers come in a pair's order, and a request with a key takes its encoders' list as a third list in it.

A decode asked again names its lease and states no items.
A frame of the encode phase that does not state `DecideRequest.encode`, and a decode request that names no lease under a pair plan, are answered `Busy`.
By the contract the gateway decides such a request locally (`crates/grand_central/contracts/grand_central.proto`) **[built]**: the gateway's two pair routes ask for a pair's later decode, and its gRPC encode stage for an encode request and for that request's later decode.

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

A frame may state the number its request names its worker by (`DecideRequest.named_worker`).
Four kinds of frame do: a single request's, one that stands alone at a side's phase, a pair's and an encode request's.
When a binding takes the request, its host reads the number from the spec's target header (section 8.2).
A text that is no number crosses as the widest number, which reaches no worker.
If the controller's spec names a target source and a binding takes the frame, the controller counts by the same function.
A frame of one list is counted only where the profile for its phase is the plain hash ring: under any other profile the controller decides it as one that states no number.

For a frame decided over one list it counts from 0 and in the order of its own list, over the workers the asking gateway can be sent to.
Those are the places the gateway may take by its reach and its wires, that none of its standing vetoes holds back, and whose worker object is available by its own test.
The frame's one decision is held to the worker the number reaches.
The request goes to that worker or is shed with no endpoint, under `target-worker`: where the number reaches no worker, or that worker cannot take the request after all.
Where the gateway can be sent to no worker of the list, the request is decided as one that names none, and carries neither its session key nor its client's key.
It reads no place its frame states either.

A frame that states no number is decided as it was, and the frame of a host older than the field states none.

A pair's frame states one number for its two sides, as one header gives a gateway's own process one (section 8.2).
The controller counts it as the one call counts a pair's, by the same functions, over the two lists as the asking gateway may take them: each side's places by its reach and its wires, the places its standing vetoes hold back as that side's mask, and each worker object's own test.
The frame's one decision is held to the places the count reaches: the prefill's and the decode's where both sides' profiles are the plain hash ring, and the prefill's alone where the decode's is not.
Where the decode's side alone is the ring's, the decision is lent the decodes the gateway can be sent to and counts the number itself, behind the prefill it picks (`Constraints::target_worker`).

A number that reaches no worker on a side sheds the pair with no endpoint, under `target-worker`, and so does a named worker that cannot take the request after all.
Where no prefill is counted, or none opens the pair, the frame is decided as one that names none, and keeps its keys.
Where every decode is over its thresholds and the binding steers such a pool, the decode goes by load and its number is not read.
A pair's frame that states no number pays one test of it.

An encode request's frame states the one number as its pair's frame does **[built]** (`DecisionGuard::asked_encode_naming`).
The controller counts it as it counts a pair's, by the same functions, over the pair's two lists: no encoder takes a number.
That holds where a side of the frame's binding reads the number: under any other binding the frame is decided as one that names no worker.
A frame the encode pass is not laid for is decided as a pair's frame that states the number.
For any other, the frame's one decision is the engine's over its three lists, held to the places the count reaches.

What that decision answers for its encoders stands, and so does a gap it names over the lists whole, as in the one call (section 8.2).
Any other shed of it with no endpoint, or for workers over their thresholds, is the pair's shed under `target-worker`.

**[built]** Where the decode's side alone reads the number, the frame's one decision is lent the decodes the gateway can be sent to.
It counts the number itself, as a pair's frame's does.
It counts among the lent decodes that its encode pass admits, behind the prefill it picks, as in the one call (section 8.2).

A number that reaches none of those decodes sheds the frame under `target-worker`, for the decode's side, and any other answer of that decision stands as it is.
Under a binding that lists labels the number still counts those decodes, whatever their labels, and is placed only on one that carries them (section 8.2).

An encode request's frame that states no number pays one test of it.
A controller older than this read decides the frame as one that names no worker.
Both speak one protocol version, so a session tells its host no difference.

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

A frame can require vision on both workers or just on the prefill.
A registration states that bit (`WorkerSpec.vision`) **[built]**, the log's row tells it, and the handle sends that part as it sends any other.
A shed keeps its demand's stage through the handle, and six names of the engine's own: `binding`, `target-worker`, `decode-later`, `profile-override`, `admission` and `admission-limit`.
An encode request's later decode is declined under the third, and a request that names a profile its binding cannot take under the fourth.
An admission sheds a request at its cap under the fifth, and a limit of its admission refuses one under the sixth.
[Under a controller](admission.md#under-a-controller) says how a controller keeps its held requests and their tickets, and [the rate limit's page](rate-limit.md#in-a-hosts-own-process-and-under-a-controller) how it keeps a limit's counts.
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

- **The count applies the demands in the frame.**
  It skips workers that fail the stated media, window or cache requirements.
  Only the gateway can check its local admission rules.

- **The order is the controller's list.**
  The number counts in the order the workers registered with the controller (10.2), and a gateway's own process counts in the order of its own list.
  It ends when a gateway under a controller follows the controller's list and keeps its order (section 11) **[partly]**.
  Such a gateway follows the list, and nothing holds its own list to the controller's order yet.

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
| loads | the worker crate's load monitor over the worker objects, while the replica leads, fed by its polls and by the load records on the workers' streams: a decision is given its snapshot where the document reads reports and keeps none, or reads the kept snapshot after the load task tells stages that keep reports, and reads the overload verdict on the object; the crate's own poller runs no more, and the store holds no load table | the worker crate's load monitor, publishing `LoadSnapshot` (decision 10). Every worker is judged by the thresholds its object states, so the loads of every worker the controller dials are read: no new cost against classic as it runs by default, whose gateway hands each worker of an engine the same two defaults and an external worker none at its registration, as a controller's objects state them. A gateway started with `--disable-load-monitoring` polls by need, and this monitor polls every group |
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

What leaves the crate with the switch to worker objects: the store's copies of the worker data that a worker object holds, and the adapters that write worker state into the store.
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
While a request waits in the engine's queue, the same loop checks the workers every 100 ms, whatever the grace period.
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
| the remainder: 20 of the 26 facts and one bit of a twenty-first, with the record's id and revision | beside each worker object (`worker_host/remainder.rs`) | a decision, for the record's id, whether the worker takes images, its wire modes and from where it is reached. A pair's classes read the worker's engine kind, as the worker crate reads a name it knows, and its pairing descriptor too, and for a record that states no descriptor the pairing facts its worker object derives of its labels. They read the prepared-input contract of the worker object alone. What the worker states for a request's hard demands is lent with the list, and a frame that states a demand is held to it. The follower of cache events asks here whether a worker's events are indexed: its signals stand here and its models on the object (`stream_of` in `worker_host/kv_feed.rs`, through `Objects::row_of`) |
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
It reads a decode's word on images on one runtime alone, the one whose encoders push their output.
A decode of any other named runtime is lent as one that takes images, as a gateway states of its own worker.
A pair's classes read the worker's engine kind, as the worker crate reads a name it knows, and its pairing descriptor too.
A record that states no descriptor is read by what its worker object offers a partner: the pairing facts the object derives of the record's labels and engine kind, as a gateway reads them of its own worker.
A host that keeps worker objects reads the prepared-input contract of the worker object alone.
Where the object states none the worker has none, whatever its row's descriptor states.
So a descriptor can neither hide, replace nor outlive the contract its worker states.
A decode decided behind its prefill pairs by the class its prefill's worker has at that call.
So a pairing fact patched between the two can pair the held prefill with a decode that it could not pair with when it was sent.
A controller's lease keeps the revision of its prefill's row at its last write of a fact that the pair class reads, as the pair's first decision read it, and a decode call that finds another takes no worker.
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
   Since step 3 a status is the object's word: a drain and a connect signal write the object and tell the table, the same worker's next life starts in the status its worker object stood in, and a call's answer waits on no follow.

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

   A key's next life is laid so too, at a leader's write and at a follower's event.
   Its object takes the old life's place in the registry, with that object's running state, and its record takes a new id.

   The status that the store's rule hands on is the old life's for the same worker, and pending for another worker's next life or behind a drain.
   A next life that starts pending starts anew in the registry's own write of the replacement.
   Under the object's lock its probes are counted anew, and it reads pending unless a drain marks it.
2. A standby applies the leader's events to its own worker objects **[built]**.
   A call reads the record that stands from the worker objects **[built]**.
   A gateway's watcher hands its watch's events to its own worker objects **[built]**.
   A watcher's, a standby's and an operator's first copy is cut from the objects and their remainders, with the status the log last told of each record **[built]**.

3. No health outcome is judged over a record.
   It moves the worker object, whose status leads, and the record is told the status that stands, for the log and a first copy **[built]**.
   A connect signal and a drain are written the same way **[built]**.
   The store's own machine for a health outcome is deleted **[built]**.
   A decision reads the object's status, as a single request's does on main.

4. The table of records is taken apart in removals **[partly]**.
   The second copy of the facts, the two conversions between a record and an object, and the task that follows the table are deleted.
   The road the crate's own tests read and write the table by is not removed yet: the entries of `MemoryStore` in `tests/unit/store/memory/tests.rs`.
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
The tests read the table by a road of their own, which ends with step 4.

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
Where the lease is shared with other replicas, a drain and a write of a record ask there too that the lease is held, and are refused in the same way.
A connect signal and a veto that a call's write states again ask for the term alone: nothing would send them again after a renewal.

A call's write of a record goes with the call's term too: a registration's write, a patch and a removal.
The store tells the journal first and moves its tables behind the journal's yes.
Where the log has left the term or the lease is gone, nothing moves, and the call answers that the replica does not lead that term.
A lease that is renewed right behind such a refusal does not change the answer: the log keeps the refusal for the rest of the call's turn.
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
The store holds one flag for that list, set at the take ahead of the term's rise, and the flag goes one way.
The list is unproven from that take, and its bound counts from where the replica's lead first opens: no record is written ahead of that.
It is proven once a record stands, none is pending, and no record and no status has been written for 5 seconds: the task that wakes the worker watch's streams looks once a second while the flag stands.
It is proven 120 seconds after that opening whatever the records read, and each reader holds the flag to that bound itself.
A first take over a record leaves the list proven: a standby holds its leader's records and their statuses.
A later take of the replica turns nothing, and neither does a later opening.
A leader that gives its lead up and takes it again, as one does where a gateway states a term floor above its term (section 5.3), proved no record by that: its list stays unproven for the rest of those 120 seconds.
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
