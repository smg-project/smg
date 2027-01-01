# Embed the engine

A host can link Grand Central and decide in its own process, with no service to call.
This page covers the calls such a host makes, the signals its decisions read and the Cargo features it builds with.

The [policy spec's page](policy-spec.md) lists a spec's fields, and [Run the service](service.md) covers the standalone service.
[REFERENCE.md](../REFERENCE.md) holds the rest of the detail, and calls the policy spec "the policy document".

## Decide in your own process

A host decides at one of two levels: the engine alone, or the engine with booking.

**The engine alone.**

- Validate a `PolicySpec` to get an `Engine`.

- A host that reads a spec file of its own asks `PolicySpec::writes_no_audit_profile` ahead of the validator, which does not ask it.
  The prefix `audit/` is kept for the profiles an audit adds.
  A spec that a controller pushes is not asked: an audit's own spec writes such profiles.

- A host with a check of its own hands it to its stage catalog (`StageRegistry::judged_by`).
  The validator asks it first, at every door that validates over the catalog.
  [A host's own check of a spec](extending.md#a-hosts-own-check-of-a-spec) has its rules.

- A host that knows what a caller of its requests can be says so on the catalog too, and the validator refuses a spec that names another.
  [What a host says a spec cannot hold](extending.md#what-a-host-says-a-spec-cannot-hold) has the two calls.

- Call `Engine::decide` with request facts, pool facts, rows, constraints and a reusable `Scratch`.

A host that builds its spec from routing settings can ask which kinds of request a spec serves for no model.
The kinds are three, one for each plan: a single request (`single`), a pair (`pd-pair`) and a request with encode items (`epd`).
`RoutingSettings::left_out` answers them by plan name, as `LeftOut` records.
A record of the settings' own spec carries the reason its plan was kept out: a setting that no spec says, or the check's refusal.
A supplied spec's record carries none.

**With booking.**

- A host that needs booking makes an `InProcess` from an `AppliedSpec`.
  That type needs the `in-process` Cargo feature.

- The host asks `InProcess` for each decision, itself or through a `DecisionGuard`.
  It lends its worker lists with each request.
  A maker of the host's own lends them by `engine::LendsLists`, beside `engine::RequestMaker`.

- `InProcess` runs on the caller's thread.

- A pick's lease books the pick's first target.

- A single request's pick may come with no lease.
  The engine issues one where something under the spec in force would hear the lease's words.

- The host takes a target, then reports its dispatch, and its completion or its release.

- A host that tells a request's end through a handle (`RequestEnd`) states the answer's tokens once, ahead of that end: `RequestEnd::add_tokens`, or `SharedEnd::add_tokens` for one of several readers.
  The outcome a stage hears carries the sums.
  A zero says that none was stated.

- Where its answer states the part of the request's tokens that came from a cache, the host states that part too: `RequestEnd::add_cached_tokens`, or `SharedEnd::add_cached_tokens`.
  It is a part of the request's tokens, and a zero says that the whole counts as uncached.

- A host that streams states when it dispatched and when it read the first output token: `RequestEnd::state_ttft`, or `SharedEnd::state_ttft`.
  The dispatch stated is no earlier than the side's send: the outcome's span runs from that send.

- The least stated time to a first token stands, and the request's end falls no earlier than that token's read.
  Under a controller, a cancelled end that states one is not counted as put out.

- Of a pick with no lease the host owes the engine no word.
  It reads the target from the decision (`DecisionGuard::decision`), since `DecisionGuard::take` answers `None` for such a pick.

- A host that hands a single list asks the engine itself, with `Decides::decide_under`.
  A place alone can answer it (`Decided::Alone`): the host sends to that worker and owes the engine no word.

- A whole answer (`Decided::Whole`) is held with `DecisionGuard::holding`.
  A guard has nothing to hold of a place: `DecisionGuard::decide_under` answers one as `DecisionRefused::Faulted`.

**The upkeep.**

- `InProcess::start` builds the engine over the host's worker registry, its load channel and its cache indexes.
  It also answers the engine's own task, which the host spawns once, on a runtime with its timer on.

- That task runs the engine's upkeep once a second.
  It also follows the registry and the load channel, both from its first run.

- On a runtime with no timer the task ends at its first poll with a panic.
  The engine decides on as one whose task was never spawned.

- An engine whose task is never spawned follows neither.
  A decision reads no load snapshot but one its request gives (`RequestMaker::loads`).

- Its stages hear of the registry at an `InProcess::apply` alone.
  That call tells each stage it builds new the workers that stand there, and tells a stage it keeps nothing.

- `DecisionEngine::sweep` is that upkeep alone.
  A host that runs no task calls it on its own timer.
  Such a host builds its engine with `InProcess::new`, hands no registry, and says each join and removal itself (`InProcess::joined`, `InProcess::forget`).

- Those two calls name a worker by its address.
  A host whose workers state ids of their own hands its registry, and spawns the task.

- A host that hands no registry says each standing worker's join again behind each `InProcess::apply`.
  A stage that call builds new has heard none.

**Pairs and refusals.**

- `InProcess` decides a pair when asked at its prefill: that one request decides both sides.

- A decode or an encode request is refused as `DecisionRefused::PairSide` where it is a side of its plan's pair, or hands more than one list.

- A rate limit's refusal names the amount that had no room ([the answer](rate-limit.md#the-answer)), where the host lends the call a cell for it (`PlaceRequest::refusal_amount_kept`).
  `PlaceRequest::refusal_amount` reads that cell beside the call's typed refusal, `Refusal::Limit`.
  The call writes the cell at a limit's refusal alone, and nothing clears it.

- A rate limit under `count-only` with no room for a request names its amount too ([count-only](rate-limit.md#count-only-and-what-an-operator-sees)), in a cell of its own: `PlaceRequest::would_refuse_kept`.
  The request goes on, and the call clears no cell: lend one that holds none.
  Under a controller the answer's amount is written in the same cell.

- A host that asks a request once more inside its own call, behind a shed the placing call answered it, hands that shed to `InProcess::take_back`.
  The shed's count is taken back, so the host's call counts its answer once.
  Any other miss takes nothing back.

- The engine catches a stage's panic in a decision and counts it (`DecisionEngine::faults`).
  A panic in the live decision answers `DecisionRefused::Faulted`, and one in a compare profile costs its request nothing.

- It also catches a stage's panic at a lease's word or at a change of membership, and counts it apart (`InProcess::unheard`).
  The request, the registration or the removal goes on.

- The drop of a retired stage can panic outside that catch: [A replaced spec](guarantees.md#a-replaced-spec) says where it unwinds.

**What a pick says of the prefix.**

- A single pick of `InProcess` states what its first worker holds of the request's prefix (`Pick::overlap`): the leading blocks held, the request's blocks and where the match came from.

- A request's count past 65,535 halves both counts together until it fits.

- `InProcess` reads them from that worker's entry of the rows its decision was given.
  Those are the rows it named from the host's data, a column the host filled, or the rows the host named.

- It asks no stage, so no stage's threshold applies.

- A worker the rows do not name is a miss of the request's blocks.

- A pair's first pick states the same of its prefill, which its first target names, from the prefills' column.
  It states nothing of its decode.

- An encode request's pick states what a pair's does, of its prefill.
  It does so with an item or with none, in every band, at a first ask and at a retry.

- Nothing is stated for a pair's decode decided again.

- Under a load limit that reads `sent.uncached_tokens`, an admission sizes an encode request of a held band by its prefills' column.
  It sizes a pair the same way.

- Nothing is stated for a pick the sessions rule keeps from the profile, nor under a profile that reads no affinity.

- Under a hash index a single request decided inside a placement map its host lends states nothing.
  Under `spill.uncached_credit`, or an admission's load limit of `sent.uncached_tokens`, its pick of a worker the request's head names states the head in tokens (`OverlapSource::Map`).
  A host observes no cache series from that source.

- The word on the prefix margin stays `false`.

- `Engine::decide` states nothing, and the controller's `Decide` answer does not carry it.

**Inside a tree the host lends.**

- A request decided inside a tree its host lends is given the rows the tree's match names, and the match's own two numbers.

- The two are the match's size and the request's, in the tree's unit: tokens or UTF-8 bytes.

- A pick of a worker named among the match's holders states those two numbers, and names the tree as their source (`OverlapSource::Tree`).

- Nothing is rounded to a block.
  A request's size past 65,535 halves both numbers together until it fits.

- Any other worker is a miss of the request's blocks.

- Past the profile's sample the holders named are a draw.
  A draw full of holders that the decision's own pass refuses is read past once.
  Four samples more of the other holders are asked, and those that pass stand, a sample of them at most.

- A side of a pair is decided inside the token tree its host lends for the side's phase (`CacheIndexes::token_tree`).
  Its column holds the match in whole blocks, a tree a side.

- A single request whose profile reads sent prefixes and is handed a whole column is decided inside the token tree lent for its place.
  Its column holds the match in whole blocks, and its pick states its worker's entry of that column (`OverlapSource::Predictor`).

- That road is for a request its host hands with no list of block hashes.
  A request handed with its list is read by that list, in the engine's own record.

- A host hands its list for every request of a place or for none.
  Requests on the two roads do not see each other's sends.

- A pair's pick states what its prefill holds in blocks, as under a host that lends no tree.

- `InProcess::place` hashes no block of a pair's prompt where both of its lists hold a tree and the request names its entry by token ids.

- A host whose policies keep no such tree takes `engine::LentTrees` for them, over six answers of its own (`engine::TreeHost`).
  It hands the engine `engine::EngineCaches`, which lends a single request's two trees and its placement map, and each side of a pair a token tree of the side's own.

- `LentTrees` keeps a side's trees in a map of their own in the model's store, made at the side's first ask.
  `TreeHost::hold_to_size` is called for the store's own map and for each side's map: a host that keeps a tree's size by its model's name reads the map called last.

- `LentTrees` is made over the worker crate's registry (`WorkerRegistry`) alone: a host's own registry type does not build in.
  Such a registry's subscription can close while it stands, and the task that takes a lost worker out of the trees would end there.

- `LentTrees` pages its token trees by the block size of the document in force.
  Hand `LentTrees::lend` the size the document's applied form answers (`AppliedSpec::block_size`): a follow reads the page from its document, and a retirement lets go of the stores of another page.

[Engine example](../tests/unit/engine/framework/tests/profile_run.rs) · [InProcess API](../src/engine/in_process.rs) · [DecisionGuard API](../src/tracking/decision_guard.rs)

## A later spec

A host that keeps one `InProcess` for its life gives it a later spec with `InProcess::apply`.

- The call refuses a spec whose generation is not above the standing one's.

- The next decision runs under the new spec.
  A decision under way ends under the spec it began under.

- A decision made with a `SpecHandle` taken before the call still runs under the handle's spec.

- Publish each worker list again with a fresh `ListCell` after `InProcess::apply`, as the gateway and controller do with `WorkerRegistry::publish_again`.
  Without republishing, each apply appends a value to the cell's chain that stays allocated and walked past until the list is published again.

**What stands across the call.**

- The session table stands.

- The record of sent prefixes stands as a rule: [The record of sent prefixes](#the-record-of-sent-prefixes) names the new specs that can start one anew.

- The stages of a profile whose name and text did not change stand too, with what they hold.

- That holds where `signals` and every view field except `headers`, `priority` and `routing_key` agree.

- A profile that names a plugin is built anew where the plugin's entry under `plugins` changed.

- A profile is built anew too where one of its stages, built again, describes itself otherwise than the standing one.
  A host's own factory may build such a stage.
  A stage built again under another name is refused at validation.

- A host with a stage table of its own validates both specs over the one table.
  A table built anew for each spec keeps no stage.

- A judge of the host's own on that table builds no stage: the table keeps what it kept.

- [What a new spec keeps](guarantees.md#what-a-new-spec-keeps) has the rules, a tally of sends among them.

**What starts anew.**

- Every other stage is built new by its factory.
  A tally of sends it reads follows the rules named above.

- Before the call returns, the engine tells each scorer and picker built new the workers that stand in the registry the host handed.
  A filter hears no membership.

- A stage that panics at that word is held and counted (`InProcess::unheard`), and the stages behind it do not hear the word.

- A stage that stands is told none of them again by the call.
  The engine's task reads the registry whole once more at its next upkeep.

- A stage that keeps load reports is told the reports at hand at the engine task's next upkeep.
  A decision ahead of that upkeep reads the load snapshot that the engine's task kept last.

- Under every spec, the task keeps the newest snapshot it has read from the host's channel.
  So a spec that starts to read load reports judges its first request on the snapshot the task kept last.

- A snapshot that the host has published and the task has not read yet is read by no decision whose request gives none.

- A call that lands while the task tells a newer snapshot reads the one before until the task has kept the newer one.
  The spec's load limits read the newest at the task's next step: the next publication, or the next upkeep.

- The task tells a new snapshot to a spec's load limits first, and keeps it then.
  When a list joins, admission compares the request's snapshot, the task's publication and the pool's records.
  It uses each worker's latest publication, including withdrawals.

- An engine whose task was never spawned keeps no snapshot, and reads no report but one its request gives (`RequestMaker::loads`).

**Reading the spec in force.**

- `InProcess::spec` answers a `SpecHandle`: a counted reference that reads as the spec, and keeps showing the spec it was asked under.

- Ask `place_for` and `not_alone` of the handle.
  Hand it to `InProcess::pick` and `InProcess::pick_among` with the profile it answered.

- `InProcess::labelled_count` counts the workers of a lent list that the labels of a model's binding leave.
  A host that weighs its lists by the workers a request may be placed on reads it.
  Where it answers nothing, the list's size stands.

- `InProcess::plan_places` says whether a binding places the request a host's route makes: a single request, or a side of a pair.
  A host that sends a model's requests down more routes than one reads it ahead of them.

- A host that reads one word of the spec at each request asks `DecisionEngine::with_spec`, which borrows the spec for the call.

- Two words have a door of their own, read by one load: `InProcess::pairing` is the spec's `plans.pd-pair.pairing`, and `InProcess::keeps_sample` says whether its `explain.sample` is not zero.

- Both turn where a spec is put in force, behind the spec and its number.
  So a decision that began ahead of an apply can read the next word beside the spec before.

**A lease of an earlier spec.**

- What a stage hears of a lease, it hears of such a lease where it stood under the lease's spec and stands still.
  No stage built since hears it.

- A plugin outlives its stage.
  Where an apply builds that stage anew, the new stage of the same name hears on for the plugin where it forwards, and its fallback stage hears nothing.

- A spec that names the plugin under no `score` or `pick` ends that.
  The plugin then hears no more of a lease in flight, even where a later spec names it again.

- A plugin that a spec names hears a lease's words through one stage: its first `score` or `pick` place, with the profiles taken in name order.
  Where an apply builds that stage anew, the new one hears on.

- Where its dispatch counts among sends, every tally of sends in force counts it once, kept or built new.
  A dispatch told while an apply is under way can miss a tally that apply builds new.

**A spec file that a host watches.**

- A host that started from a spec file can watch that file: `document::operator::SpecFileWatch::start`, under the features `operator` and `in-process`.

- The watch is the one a controller keeps of its own file.
  It reads a file that moved once the file stood still for one look, a second.

- Under the feature `fs-watch` the file system's change notices wake the look, and the file is looked at every 30 seconds besides.
  The features `controller` and `follower` turn it on.
  Without it, and where the file's directory cannot be watched, the file is looked at each second.

- Each such file is numbered the engine's next and handed to the host's own check, the one its start runs.
  A document that the check takes goes to the host's `put`, which calls `InProcess::apply`.

- A file that is not put in force is one warning and one count under `smg_policy_spec_apply_total{result="rejected"}`, and the spec in force stays.

- The watch ends where its value is dropped.

## Worker objects

A host built with `worker-host` can keep a worker object for each membership row.
A host whose `Watcher` opened on a link keeps none for a row that names another gateway: see [Following a controller's workers](service.md#following-a-controllers-workers).

- Make the holder with `Objects::new(registry)`.

- A host that names models itself hands the holder those names with `Objects::with_model_aliases`.
  Each object's card then carries the aliases that name its model, as a registration on that host adds them.
  The stock controller hands none.

- A host that dials workers hands the holder its own HTTP clients with `Objects::with_http_clients`.
  Each object that dials over HTTP then takes its client from them: the host's request timeout, its idle timeout and its TLS settings.
  A client certificate in them is presented to every such worker.

- A gRPC worker's object and one of the host-local wire take no client from them.

- The stock controller hands its own, built with no client certificate and no private CA: a worker a `RegisterWorker` call registered takes its client from them.
  Its discovery's workers take its found clients where its start gave a client identity or a CA, and its own else.

- A host with breaker settings of its own hands the holder those settings with `Objects::with_circuit_breaker`.
  Each object is then built with them, and one laid in a standing object's place keeps that object's breaker.
  The stock controller hands none: its objects run on the worker crate's default.

- Write each row through the holder's write calls: `Objects::upsert`, `Objects::patch` and `Objects::remove`.

- A host that files leases over the holder gives the store the holder's reader of counts once: `store.counted_by(move |row| objects.count_of(row))`.
  The call answers whether the store kept the reader: the first one stays.

- A lease then counts on its worker's object from its booking to its end.
  With no reader, a lease books no count.

- A row registered by a decided change around the holder (`MemoryStore::follow`) stands apart from the holder.
  The holder's registration of its key is refused until a snapshot is laid whole.

- A standby and a `Watcher` also lay such a row at the next event that tells it and that the store takes.

- The worker object's status is the one that counts.
  A status told the store the same way does nothing to the object.

- A host writes a status on the worker object, and the store is told.

| What the host says | The call |
|---|---|
| A connect signal | `Objects::connect_row` |
| A drain | `Objects::drain_row` |
| A probe's verdict | `HealthAdapter` |

A `Watcher` lays the status its watch tells.

For example, a worker registered `Pending` can take requests once its connect signal makes it `Ready` and the host's breaker and vetoes allow it.
The registry tells its subscribers each change.
A promotion puts an open breaker on trial, as a health probe's promotion does.

## Cargo features

The crate defaults to `wasm`.
Use `default-features = false` for the library without that runtime.
The last column names the crate's own features that a feature turns on directly.

| Feature | What it adds | It enables |
|---|---|---|
| `wasm` | The WebAssembly plugin host. | |
| `in-process` | `InProcess`, the engine over a host's worker objects. | |
| `operator` | The operators' door for a host's own process. It builds no server, and it builds on every target. | |
| `worker-host` | An optional registry of worker objects, one for each membership row, and the cache feed. A host whose `Watcher` opened on a link keeps none for another gateway's row. | |
| `protocol` | The service's protocol as code: the generated contract, and what its two sides write over it. | |
| `fs-watch` | The file system's change notices wake the watch of a spec file. It brings the discovery crate's watch on a directory, with no provider. | `operator`, `in-process` |
| `controller` | The service, its command line and the gRPC plugin host. | `operator`, `worker-host`, `in-process`, `fs-watch`, `protocol` |
| `follower` | The reference client, the link, the watcher and the worker follower. It builds no part of the service. | `operator`, `worker-host`, `in-process`, `fs-watch`, `protocol` |
| `discovery` | A worker discovery provider that the controller runs. See [Worker discovery](service.md#worker-discovery). | `controller` |
| `kubernetes` | The namespaced Lease backend. | |
| `test-util` | Support for the crate's tests and benches. | |

**The `worker-host` feature.**

- Its worker objects are written through the holder's write calls.

- The stock controller hands its holder a gRPC connector (`Objects::with_connector`), which makes each object's engine connection.
  Without one, an object of a gRPC or a host-local worker refuses its connect.
  A controller of your own can hand another ([Dial workers with a client of your own](service.md#dial-workers-with-a-client-of-your-own)).

- The cache feed has two parts.
  `worker_host::KvAdapter` writes a worker's cache events to the index, and `worker_host::KvHost` gives each event subscription its row.

- A controller built with the feature fills its index itself.
  Every replica asks a gRPC engine for its cache events through a row at rank 0: the engine's row of rank 0, or its one row with no rank.
  That row must ask for events and name a model.

- The stream is its engine's: a row of a rank above 0 opens no stream of cache events, and its engine's rank 0 stream feeds it.

- Several rows at rank 0 of one engine address open a stream each.
  One stream feeds a row above rank 0: the one that took it first.
  Another takes over, from nothing, once that stream has left, is routed there no longer, or lost its own row to another stream.

- The stock controller is built with it: its binary requires `controller`, which enables it.

**The `protocol` feature.**

- Its generated messages, enums and oneofs (`service::proto`) are non-exhaustive.
  Build a message from `Default::default()` and set its fields by name, and end a pattern of one in `..`.
  A `match` on a wire enum or oneof takes a `_` arm.

[Cargo features](../Cargo.toml)

## A decode chosen after its prefill

A host in process sets `request.constraints.decode_later = true` on a pair's request.

- The spec's word for it is `plans.pd-pair.decode: after-prefill`, which a host reads with `AppliedSpec::decode_pick`.

- The first pick names both sides and books the prefill alone.

- The host can decide the decode again once it has reported the prefill's dispatch, and before it reports the prefill's end.

### The calls on a guard

For example, after the prefill is sent, call `guard.dispatched(sent_at)` and then `guard.decide_decode_under(&maker, now)`.
The maker lends the pair's two lists, as at the first decision.
A call that lends none is decided over no worker, and the guard keeps the decode the first pick named.

- The new pick names the held prefill with decodes it can use, four at most.

- Its first decode is booked.
  The lease's dispatch deadline, the `due` of `guard.lease()`, moves to five seconds past the call.

- `guard.take_decode(index)` takes an alternate, and `guard.dispatched_decode(sent_at)` reports the send.

- A guard keeps the pick it holds where the call sheds or is refused.

- The call answers the decision the guard holds, so its answer does not tell a shed from a pick.
  `guard.decode_chosen()` does: it is `false` behind a pick, and still `true` behind a shed.

- A shed leaves the deadline where it stood.

- A host that skips the call can send a decode of the first pick: its dispatch books that side.

- A decode side the host gave up with `released_decode` takes no call after.
  While its prefill runs, a decode call then answers `DecisionRefused::Decode(DecodeRefused::DecodeStands)` and asks the engine nothing.

### What the engine answers the call

- The guard asks its engine with its own view of the pair, a `HeldDecision`.
  The crate alone builds that view: a guard lends its own, and a file of leases lends one of a pair it holds.

- A pick carries the decode side's lease under the pair's id, and a shed carries none.

- That lease keeps the generation and the time of the pair's first issue.

- The guard counts the decode's dispatch from the first decision.

- Behind a new spec the engine in force decides the side.
  It tells the issue to the stages it kept since the pair's spec, and to a plugin whose stage it built anew.

- A refusal comes back as `DecisionRefused::Decode` with its reason, and a decision that panics as `DecisionRefused::Faulted`.

### What a stage hears

- The engine tells a scorer or a picker a side's issue and its dispatch only where it names them (`Lifecycle::hears`).
  `InProcess` tells neither where the sessions rule keeps that side's pick from the profile.
  Each side of a pair answers for itself.

- The engine reads what a stage names when the engine is built, and a plugin's fallback stage may hear more: [What a stateful stage hears](extending.md#what-a-stateful-stage-hears) has both rules.

- A plugin bound as a scorer or a picker hears the events its spec lists (`PluginSpec::observes`, `GrpcPluginSpec::observes`), and none by default.
  It hears no load report through a stage whose fallback said it keeps load reports.

- A filter hears no word of a lease.

- As a rule a stage that keeps state by issue hears the issue of each decode it is told of, before that decode's dispatch.

- Under a pair asked with `decode_later`, a decode call issues the decode side.
  That issue is the one the stage hears.

- A decode sent with no call goes out as the first pick's.
  The stage hears its issue at that dispatch, just ahead of the dispatch's own word.

- A stage that a later spec built new hears none of these words: it never heard the pair's issue.
  A plugin still hears them through such a stage, as under a lease of an earlier spec.

- The lease told at that dispatch names the target taken.

- At that dispatch a guard lends the stage the decision it holds.
  A controller's file lends each target's workers and ranks, with no trace beside the generation and the default row position, 0: there a stage reads a worker by its id.

- One issue can go unheard in a host's own process.
  Where a stage panics at an issue, the stages behind it do not hear that issue.
  `InProcess::unheard` counts it.

- Where a pair's two sides are issued together, a panic at the prefill side's issue leaves the decode side's untold to every stage.
  The guard still tells that side's dispatch and its end.

- A decode sent with no call has its issue and its dispatch told in one word.
  A panic at that issue leaves the dispatch untold to every stage.

**The date of a later decode's issue.**

- The lease of a later decode's issue is dated when its side is filed: at the decode call, or as its dispatch is told.
  A guard dates it by the instant its host hands, and the controller by its own clock at the frame's read.

- It is never dated at the pair's first decision.

- A controller dates it by its own clock, and never by the date a gateway gives the dispatch.

- The lease's later words keep the first decision's instant.

### A host that files leases itself

- A host that files pairs directly through `MemoryStore::issue_pair` can set the decode side to `LeaseState::Chosen`.

- The side keeps the pick's decode targets without booking a worker or starting a dispatch deadline.

- A side still chosen leaves the store when its prefill ends.

- Once the prefill is dispatched, `store.issue_decode(gateway, id, decode, now)` can replace that choice once, while the prefill is held.

- It books the new first target and gives the decode five seconds to dispatch.

- A dispatch on a chosen side can also book a target from the original pick.
  An index outside the pick books none, and the side stays chosen.

- `MemoryStore::expire` returns both sides as the sweep left them.
  For example, a completed decode stays `Completed` when its prefill is released as abandoned.

- A lease the sweep took off its file stays known to `MemoryStore::dispatched` for 120 seconds, the last 4,096 such leases of its file at most.
  A dispatch in that time files it again, books each side that waited and answers `true`.

- A pair takes its prefill's dispatch for that, or its decode's whether the prefill still waits or had ended.
  A pair with a side in flight stays on file and is kept too: a dispatch of the side the sweep ended takes that side up again there.

- Where the side in flight ends first, the lease is kept as it left the file.
  A release or a completion that names the side the sweep ended ends what the file keeps of it.

- A pair with a side released as `ReleaseReason::Abandoned` is not kept so.
  That holds for a release ahead of the sweep, and for one that ends the side in flight behind it.

- A release of the whole lease behind the sweep leaves nothing to file again either.

- A dispatch that names `Side::Encode` on a pair's lease dispatches no side.
  Said while the prefill waits, it keeps the lease out of `MemoryStore::expire` until the prefill's dispatch, a release or the end of its gateway.

`issue_decode` refuses with a reason:

| `DecodeRefused` | When |
|---|---|
| `NoLease` | The gateway has no lease under that id. |
| `NotChosen` | The lease was filed without a chosen side. |
| `PrefillNotHeld` | Its prefill does not stand dispatched. |
| `DecodeStands` | Its chosen side has already been issued or dispatched, or its gateway ended it, or it took as many calls as one lease takes. |

A guard answers the same four from its own note of the pair.
Over a link the guard's own call asks its controller nothing and is refused.
A placement made by a controller's answer asks that decode again over the link in two halves: `Placement::decode_asked`, then `decode_placed`.

## A request an admission holds

An admission with a `scheduler` can make a request of a held band wait.
A host is handed such a spec only where its catalog says `StageRegistry::holding_requests`.
That word promises the four steps below.
A load limit that reads a `load.` name is fed by the engine's own task: a host that holds requests under such a load limit spawns it.

1. `InProcess::place` answers `Unplaced::Held(ticket)`.
   The host keeps the request and its connection, and sends its client nothing.

2. The host awaits `InProcess::turn(ticket)`, on a runtime that has a timer.
   The wait arms one timer and ends by itself.
   A wait dropped before it ends gives the ticket up.

3. At `Turn::Now` the host places the request again within five seconds, with the ticket in `PlaceRequest::ticket`.
   The request passes on the room its turn booked, or is shed as any request is.
   At `Turn::Waited` and at `Turn::Closed` the host refuses the request, with the retry hint.

4. The host gives up a ticket whose client left, with `InProcess::give_up`.
   It calls `InProcess::close_admission` as the first step of its shutdown.

`RequestHold` keeps these steps for one request, between two asks.
The host lends it to each ask: `RequestHold::stated` is the ticket the next ask states, `RequestHold::keep` takes the ticket of an answer, and `RequestHold::turn` is the wait.
It states the wait left to the first ticket.
A request that is held again with its ticket as issued would wait the admission's whole wait again.
A hold that is dropped while it keeps a ticket gives the ticket up, the one whose turn came too.

`Unplaced::Held` names a ticket of this engine's own admission, or of its controller.
A ticket that is on file no more has its turn at once, and giving it up twice is safe.
A ticket handed back with a request of another model is given up, and that request is judged as a new one.

A ticket handed back before its turn is answered `Unplaced::Held` again, with the wait it has left.
Handed back under another admission before its turn, it is given up, and its request is judged as a new one.

A turn has the bound a lease has for its dispatch, five seconds.
A request placed later than that finds its ticket ended: it is judged as a new one and may wait again, for the wait its first ticket was told.
A request whose admission a later spec renamed or replaced passes at its turn with nothing booked.

A ticket whose turn is never asked ends five seconds behind its turn or, with no turn, behind its longest wait.
Until then a waiting ticket counts toward the scheduler's cap, and a turned one keeps the part its turn booked: `InProcess::give_up` is the host's word for it.

Under a controller the same word promises the same four steps.
`Asked::place` answers `Unplaced::Held` with the ticket the controller queued the request under, and the asked call places the request again.
The controller tells the turn, and the longest wait runs on the host's clock.
A host that does not say the word is issued no ticket: its controller sheds the request where it would hold it, under `admission`, with a retry hint.

A wait can end at `Turn::Now` with no turn told: the host then asks again all the same.
It ends so where a session stands on the link, since a controller that took the lead knows no ticket until it is asked with one.
An ask that states a ticket and gets no answer keeps the ticket: `Asked::place` answers `Unplaced::Held` again.
That wait ends behind a `Busy` answer's retry time, or one second on at the latest where no time was named.
The wait a host gives an ask sets no pace.

An answer that comes behind its ask's wait is not taken: a pick's lease is given back, and its request would ask again as a new arrival.
So for a request that states its ticket the asked call waits as long as the ticket has left, where the host's wait is shorter and not zero.
A pick that comes more than a lease's dispatch deadline behind its ask is not placed all the same.

The first ask of a band that the host's own spec holds is kept behind the host's wait, while it is out.
Its frame states its band's longest wait, and the call still returns at the host's wait, with the host's own ticket.
That ticket's turn comes at once: its ask waits for the kept frame's answer, or sends a new frame where none is out.
So the controller's limits charge such a request once, and a request that leaves gives a later answer back.
The link's credit and the scheduler's cap bound the asks that tickets keep.

Where the link had no credit, an ask on the host's own ticket is not sent, and the ticket's next wait ends as soon as the link has room.
That wait ends one second on at the latest.
At each grant of credit the link ends one such wait for each credit it then holds, the lowest ticket number first.
A ticket past that room waits for the next grant.
A ticket that a controller issued does not wait for room: its wait ends at the turn its controller tells, or one second on.

The pick of a request that passes puts its part on the picked worker until its send is counted.
The words of its lease end the booking: `Placement::sent`, a release and the placement's drop.
A retry keeps no booking, and neither does a decision that a placing call makes again behind a pick it gave up.
Such a request stands on no worker's load from that decision to its send.

The placing calls alone take a ticket back.
A request that a host decides by its own lists passes the same hold, and that call hands no ticket back.
Such a host gives up each ticket it is answered, with `InProcess::give_up`.

## Signals a decision can read

The engine reports a profile's input requirements through `Needs`.
The host supplies the request and worker views.
Native stages can read the full view.
Plugins see the projection their host configures.
See [the Rust view types](../src/engine/view.rs) and [the wire records](../contracts/policy_plugin.proto).

| Signal | Where it comes from |
|---|---|
| Model, phase, tenant, namespace seed, streaming, output limit, prompt size, media counts, retry attempt and seed | The caller's `RequestFacts`. |
| Priority | The engine applies the [tenant's cap](policy-spec.md#tenants) under a spec that states or reads priority and otherwise keeps the host's number. |
| Request hashes and headers | The caller: hashes of token blocks or of text windows, and headers as positions in `view.headers`. |
| Ready, draining, stall, breaker and reachability | Membership and health probes, plus the asking gateway's vetoes and wire constraints. |
| Running, queued and waiting uncached work, KV usage and active KV usage, drain rate, resident tokens, admission window, sample age and source | Host load reports. |
| Host requests in flight and dispatch credit | Lease bookings and lifecycle reports. |
| Pins, requests in flight for one key, and active-key counts | The host's session facts, or the engine's session rule. |
| Cache depth, age, growth and size | An affinity column or sent-prefix predictions the host supplies, or the standalone service's own ingestion. |
| Role, ranks, wires, stable worker key, zone, engine family and labels | Membership. |
| Capacity, room, pair and encode compatibility, worker vision | Admission bits and worker facts the host supplies. |
| Pool generation, size and membership, reachability and host constraints | The pool view and `Constraints`. |
| Named values the spec declares under `signals` | Worker load reports, pushed or polled. |

The lists below take the rows in that order.

**The request's own facts.**

- A remote caller sends these facts in `DecideRequest`.

- An otherwise valid frame with raw prompt text receives `Busy`.

- The engine checks the model against the binding's `match` and the phase against its plan.

**Hashes and headers.**

- The caller sends token-block or text-window hashes, their kind and their block size.

- A token request may leave the size out, and then reads the spec's.

- A text request states its window's size in bytes.
  Over the wire, one that carries hashes and states none is refused by `facts.block_size`.

- The applied spec bounds the prefix read (`AppliedSpec::block_hashes_read`).
  A host hashes that many blocks and no more, or hands the first that many of a longer list.

- The caller projects headers as positions in `view.headers`, and resolves the routing or session key.

**Health.**

- A liveness veto is a doubt.

- A held veto represents the asking gateway's breaker, and the liveness fallback cannot lift it.

- The standalone controller reads a worker's breaker on the worker's own object, beside the asking gateway's vetoes.

**Load reports.**

- The standalone leader's load monitor polls the load of each ready worker the controller dials.
  The ranks of one engine that are due share one call.

- A row that one gateway alone reaches is asked for no load.

- Over gRPC it calls the load RPC.
  Over HTTP it reads the worker's native load route, or the `/metrics` gauges of a supported runtime.

- It also takes the load records on a worker's stream, and asks no load of a worker whose records are fresh.

- Its decisions read those reports.
  Under a spec that holds a stage that keeps reports, the controller's load task delivers new reports to those stages first, then keeps that snapshot for decisions.

- The store holds no load row, and a report's fields depend on its reporter.

- A worker whose load call fails keeps its last report, where that report states a running or waiting request sampled within the last 30 seconds.
  The report stays as old as its sample.

- That report stands until the worker's load call answers again, a load record comes on its stream or the worker leaves.

- It stands no further than the first load poll that finds the report or that work 30 seconds old.
  Past that poll the worker has no report.

- Overload is a separate latched verdict.

**Requests in flight.**

- Read counts through `RequestFacts::in_flight`.

- The load scorers can account for dispatched work until a report covers it.

**Sessions.**

- The standalone controller's engine keeps a session table of its own, one for the controller's life.

- It counts a key's requests on each worker's object, by the leases it holds.

- A lease filed under a key counts for that key, under any sessions rule and under none.
  A single's counts on its worker, and a pair's on the worker of each side that is issued.

- A record's count of active keys counts the sessions of those leases.

- No row is premarked as a session hit.

- Its session rule keeps pins using the caller's key.

**The cache.**

- An embedded host can supply an affinity column itself.
  It can also supply sent-prefix predictions.

- With regular standalone ingestion, worker age is available.

- The stock controller can record the prefixes it sends on a pair's side, and for a single request whose profile is handed a whole column.
  Under a `hash` index it can record them for a single request named its rows too.
  [The record of sent prefixes](#the-record-of-sent-prefixes) has the rules.

- Under a `tree` index the stock controller keeps a token tree of the prompts it sent, one a model, and lends it to its engine for a single request.
  [The record of sent prefixes](#the-record-of-sent-prefixes) has its rules too.

- The stock controller asks its gRPC engines for cache events, by the rows [Cargo features](#cargo-features) names.
  A controller of your own built with the `controller` feature does too.

**Membership.**

- The spec projects labels to bits, and zone and family to positions from 1.

- An unlisted or absent zone or family is 0.

- So is every zone in a standalone controller's decision, where a worker's object states none.

**Capacity and classes.**

- `MemoryStore` holds no candidate row: it knows no admission window and derives no class.

- A host derives pair classes itself, by `PairClasses::derive`, and encode classes by `EncodeClasses::derive`.

**The pool and its constraints.**

- The pool view and `Constraints` carry the pool's facts, exclusions, vetoes, a wire mask and an optional subset hint.

- A standalone request can narrow by common wires, or state a zero subset to exclude the pool.

- The controller applies both ahead of the stages.
  The stages are shown the places the gateway may take, no wire mask and no positive hint.

- Hosts can supply further pool facts, such as a regime or zone capacity.
  The standalone view supplies neither.

**Named signals.**

- The values are the ones a report states by name, and the two fixed token counts.

- `InProcess` keeps none.
  It reads them in the load snapshot its decision holds: for a single request, for each side of a pair and for each side of an encode request.

- A native stage that resolved a signal's column reads them.

- In a standalone controller's decision that snapshot is the one its load monitor last published, or the snapshot kept after the controller's load task tells stages that keep reports.

- No plugin contract carries them, and a standby does not follow them.

### Feeding the store and the cache index

- An embedded host can use the store's own entries for health and leases.

- One that keeps no worker objects writes a row as a decided change (`MemoryStore::follow`).
  Its own write hands that call the default place, `Position::default()`.
  A journaled store journals that write only under a term it took.

- The store keeps each row that call lays, and reads it back at the row's next change.

- That host reads no row of the store: it keeps the rows it handed the store.
  `MemoryStore::epoch` gives it the epoch of the store's last write.

- It can hand the row before a change with the change (`MemoryStore::follow_handed`).
  The store then keeps no row of that member: its revision and its status alone.
  A host that writes a row this way writes every later change of that row this way too.

- A member written that way takes no change through `MemoryStore::follow`: the store kept no row to read back, and the change is not written.
  A status of it by that call is written where the store tells no journal, and not where it tells one.

- A snapshot that drops such a member (`MemoryStore::restore_from`, `MemoryStore::watch_from`) files nothing of it, and its key's session pins leave at once.
  The rows a snapshot lays are kept, until `follow_handed` writes over them.

- A snapshot can hold such a member's key again under a new id, as for a worker that restarted.
  The key's session pins leave then too: the store kept no row to tell the worker by.

- It feeds cache events through the worker host, under the `worker-host` feature.

- It hands the holder of its worker objects the KV tables (`worker_host::KvTables`, `Objects::with_kv_tables`).
  `worker_host::KvHost` over that holder gives each event subscription its row.

- The holder makes a row's lane where it states the row's facts, and retires it where the row leaves.
  A row has a lane under its first model, while its signals ask for events.

- A row stated while its model's index is full has no lane until a later statement of its own finds room.

- The crate's adapter alone writes blocks through a lane: nothing outside the crate writes the tables.

- A holder handed no tables makes no lane, and its host indexes nothing.

- The tables hold one event-fed chain index for each model, for up to 1024 workers each.

- The adapter reports sequence gaps, and supports replay and resync.

- A snapshot that its stream cuts short keeps the blocks it had shown: the next snapshot's start replaces them.

- A host reads the tables through four calls.
  They answer a rank's cursor (`KvTables::cursor`), a row's indexed blocks (`KvTables::indexed_blocks`), the resyncs counted under a reason (`KvTables::resyncs`) and a model's block size (`KvTables::block_size`).

- A controller's tables are at `Controller::kv_tables`.

- A host can read the validated `index` settings through `PolicySpec::index_for`, and use them to configure its own index.

- The KV tables use the same index layout for every spec.

### The record of sent prefixes

- A standalone controller's engine keeps a record of the prefixes sent to its workers.
  It keeps the records by model, for a pool whose prefix stage reads sent prefixes.

- A stage that says `source: index` reads cache events alone, and no such record.

- A decision that reads a column can write a placement there: each side of a pair's, and a single request's whose profile is handed a whole column.
  A profile that shows its rows to a plugin is handed one.

- A single request that is named its rows writes none under an index of the kind `tree`.
  Under the kind `hash` it can write one for a request of token ids.

- Under `tree` such a request writes one where its profile's `prefix-affinity` reads an accounting time (`accounting_ttl_ms`), for a model whose KV tables hold a block.
  [Stages](stages.md#prefix-affinity) has the stage's rule.

- It writes for the first target its maker says the caller sends to.
  On the stock controller that is the pick's first.
  Under an encode request it writes none where the maker says the caller sends to a placed encoder no more.

- It writes none for a pick the sessions rule keeps from the profile.

- A model's record takes its room from the index's `max_size`, and has room for one placement at least.
  The index's `kind` says how the record is keyed.
  [Index](policy-spec.md#index) has both rules.

- A placement is a prediction made at the decision.

- A decision turned back after its lease's issue keeps the placement it wrote.
  A later request with that prefix can read it as a predicted hit, which must exceed the stage's `threshold`.

- A decision does not wait to write its placement.
  A write that meets the record's lock held is kept by its thread.
  A write that eight newer ones push out, or that its thread ends with, is left out.

- A kept write is written on only where its thread comes to a record's write again, whether or not the pick there adds a placement.

- Which record names a request's holders, this one or the model's KV tables, is by the kind of index, by the profile's stages and by the request.
  [The cache records](design-worker-data.md#45-the-cache-records) in the design has the rule.

- Under the kind `tree` this record names none for a single request, unless its profile is handed a whole column or reads an accounting time.

- Under the kind `tree` the stock controller's engine can decide a single request in the controller's own token tree, while the model's KV tables hold no block.
  A request hashed by its text is decided there while they hold one too: no table speaks of text.

- A frame names its entry in that tree by its block hashes, behind one page of its cache partition.
  One hashed by its text names its windows the same way, and its match is stated in bytes.

- A frame that holds no whole block names none, and neither does a text frame whose window is no whole number of four bytes.

- The controller holds the tree to the index's `max_size` every `sweep_s` seconds, and takes a worker that left out of it.
  [The cache records](design-worker-data.md#45-the-cache-records) has the rules and what the tree does not do.

- Under an accounting time a placement names its worker for that many milliseconds after its last send.
  Behind the time it is passed over, not forgotten: it stays until the record's bound takes it.

- The time is told by the decision clock, the `now` each request states, in milliseconds.
  A controller reads its own process's record by its own clock.
  A gateway that asks a controller keeps neither.

- A write its thread keeps is stamped at its pick, whenever it is written.
  A block another write stamped since keeps the later stamp.
  Another thread reads a kept write only once it is written, so a time shorter than that wait tells another thread nothing.

- A record read under a time holds four bytes a block more, in a column of its own.
  A record no decision reads under a time holds none of it.

- The store tells the engine each word of its membership.
  The record forgets a worker that left, was replaced, stopped serving a model or changed its role.

- As a rule the record stands across a new spec.
  A new spec can start a model's record anew: one that states another `kind` for the model's index, or other `view.boundaries` under a `hash` index.

- A standby starts with an empty record.

- Under a `tree` index a text request can be recorded too, by the hashes of its windows.
  Under `hash` it is not recorded.

- Under either kind of index a request of token ids that holds no whole block is not recorded and is named none.
  A block is counted by the size the request was hashed by: on a controller, the size its frame states.

- On a pair's side a controller keys a prompt by the blocks its gateway hashed, where the classic policy reads the configured page.
  Where the two sizes differ the two can answer apart.
  [The cache records](design-worker-data.md#45-the-cache-records) has the limit.

- Readers of the record wait for a writer.
  Under many callers that never pause, a fleet whose requests mostly grow decides slower than one that reads no record.

- A host with a store of its own keeps a `tree` index's record with the crate's `PrefixPredictor`.
  It folds a request's keys once (`PrefixPredictor::fold_into`), reads by a shared reference, and writes with a tick of the host's clock.

- `PrefixPredictor::fold_into` folds every hash it is handed.
  Such a host leaves out a request of token ids that holds no whole block itself, to key as the engine does.

### Hashing a request

- `kv_index::salt::request_text_hashes_with_seed` makes a text's window hashes under a cache namespace's seed.
  `engine::TEXT_BYTES_PER_TOKEN` is the four bytes a token.

- Under one namespace's seed, a window of text and a block of token ids over the same bytes hash apart: the text kind is folded into the seed.

- A host hashes a request by its model's block size.
  That is the size the KV tables have on record for the model (`KvTables::block_size`), and the spec's `view.block_size` where they have none.

- The tables take the size from the model's event subscriptions.
  A worker's registration there can state it, and its engines' cache events state their own.
  The doc of `KvTables::block_size` says which of the two stands.

- A worker need not state it.

- The size is dropped where the model's last worker with an event subscription leaves.

- A model first hashed by the spec's size and later by a size its engines state can lose the prefixes sent before, until they are sent again.

[Store API](../src/store/mod.rs) · [Sent-prefix predictor](../src/tracking/prefix_predictor.rs)

## Keys and compare profiles: a host's calls

These calls belong to a host's own code, not to a spec.

**Keys.**

- The host resolves a key and supplies it as `RequestFacts::session_key`, or as `facts.session_key` on the wire.

- The host reads `view.routing_key` for every binding.
  Sending the header in a `DecideRequest` alone creates no key.

- A host reads a binding's sources with `AppliedSpec::key_sources_for` and derives a request's key with `KeySources::derive`.

- Under a spec that matches on a fact of the request, the host asks `AppliedSpec::key_sources_of` with the request's facts.
  If the model's first binding asks such a fact, `key_sources_for` answers only when its bindings read the same sources.
  Where their sessions rules give them different sources, it answers none.

- A host that keys by the request says it where it validates a spec: its catalog says `StageRegistry::keying_by_binding`.
  Over any other catalog it refuses sessions rules that give different key sources to bindings that can take the same request.

- The placing calls keep that word by themselves.
  A host that asks the engine by them alone says `StageRegistry::asking_by_placing_calls`, the sum of such words, and no single one.
  [What a host says on its catalog](extending.md#what-a-host-says-on-its-catalog) has the sum's rule.

- A host in process does both inside `InProcess`: through `InProcess::place`, or with its own `engine::RequestMaker` through `InProcess::decide_under` or `DecisionGuard::decide_under`.
  That maker lends the host's lists by `engine::LendsLists`.

- `InProcess` hands `RequestMaker::make` the applied spec of the world the decision is made under.
  So the key's sources and the rule that pins the key are of one generation, whatever is applied meanwhile.

- A pair's later decode can read another key than its first decision read, and `Placement::decode_again_keyed` names it.
  The host puts its load guard under that key, raised before the old key's count is lowered, where the decode stands and where it moved.

- An answer a host keeps hands its load guard to the decode call (`Placed::decode_again`).
  The call reads its first decode without the request under the key that guard counts under: the engine's key, or the route's own where the first decision named none.

- A pair's later decode is held to the worker object its placement names as the prefill.
  Where the prefill list holds another object in its stead, as after the worker registered again, the call is shed `prefill-gone`.
  The host sends the first decode.
  Its lists hold each worker once.

- A host derives the client's key with `KeySources::derive_client` and states it as `RequestFacts::client_key`.

- The wire's request facts carry it to a standalone controller as `client_key`.
  So a controller at an address places a request with no session key on the plain ring by its client's key, as the host's own process does.

- A gRPC plugin's frame carries zero in that field under every exposure.
  A WebAssembly guest's request record has no such field.

**Compare profiles.**

- A host reads every compare count in one call, `InProcess::shadow_counts`.
  The fault count is `DecisionEngine::faults`.

- A host that drives the engine itself runs a single binding's compare profile through `Engine::shadow`.

- It makes the request's live decision through `Engine::decide_keeping`, and calls `Engine::shadow` with that decision's scratch.

- Under a sessions rule the compare profile then starts from the session pins that decision read, whether or not the decision is committed first.

- With a scratch that holds no reading of that decision, it reads the pins as they stand.

- A host that asks a request's compare profile decides the request through `Engine::decide_keeping`, each time it decides it.
  A debug build can stop on a mix of the two entries on one request.

**A request that names its profile.**

- A host says that it hands names where it validates a spec: its catalog is `StageRegistry::builtin().naming_profiles()`.
  Over any other catalog the validator refuses `override: allowed`.

- The host hands the name to `InProcess::place_overriding`, beside the request.
  It reads the name where its client states it.
  The placing calls read no header for it.

- Under a binding that says `override: allowed`, the named profile decides the request.
  Under any other binding the call places the request as `InProcess::place` does.

- Over a pair's two lists, or an encode request's three, the one name decides the prefill side and the decode side.
  The placement keeps it: `Placement::decode_again` goes by the same profile, and the host hands the name once.

- For such a binding `needs_for`, `needs_for_phase` and `needs_rows` hold every profile's needs.
  A host that feeds what they say feeds a named request too.

- A name the binding cannot take declines the request under `profile-override` (`engine::PROFILE_OVERRIDE`).
  [The policy spec](policy-spec.md#a-request-that-names-its-profile) has the rules.

- A host that asks a controller hands the name to `InProcess::place_asked_overriding`.
  The frame states it over a session of protocol 3, and the answer keeps it: where the host's own engine decides the request, it decides by the name.

- `InProcess::place_asked` is that call with an empty name.
  A request that names none copies and allocates nothing for it.

- `InProcess::takes_profile_names` says whether a binding of the spec in force says `override: allowed`: one load.
  A host reads its client's name only where it answers true.

- `InProcess::named_profile` reads the name for a host, from the header the host names, where that word is true.
  A value over 256 bytes, the longest a frame carries, is handed on as the name of no profile, so the host's engine and its controller answer alike.

**A pair's canary.**

- A host says that it hands a pair's later decode the pair's first decision where it validates a spec: its catalog is `StageRegistry::builtin().following_first_decisions()`.
  Over any other catalog the validator refuses a `canary` on a `pd-pair` or an `epd` binding.

- The canary is asked once, at the pair's first decision, and the pair's target keeps the answer.
  A host that places through `InProcess::place` keeps the word there: `Placement::decode_again` decides the decode by what the placement's pair says.
  A guard's own decode call does the same.

- Each placing call keeps the word so.
  A host that asks the engine by them alone says their sum, `StageRegistry::asking_by_placing_calls`, and no single word.
  An SMG gateway does.

- So does `PairLists::decide` with the pair's first target.
  On these roads a later call that states another key, tenant or header moves no pair.

- That target is the first decision's own.
  One rebuilt from ids by `Target::paired` or `Pair::of` says no canary's bit, and reads as a pair its canary left.
  A host that keeps ids alone asks by `Engine::decide_decode_held`, passing any prefill position hint.

- The engine's own two entries take `(WorkerId, u32)` and hold no pair: they ask the canary again, of the later call's request.
  The `u32` is the prefill's `Target::position`, a hint; on a miss, lookup uses the id.
  A host on them hands the first seed to `Engine::decide_decode_held`.

- `Engine::decide_decode` is handed no first decision.
  A pair with no key under `percent` is decided there by the binding's own decode profile, so a host on it does not say the word.

- A pair says whether the canary decided it in its decode byte: `DecodePlacing::under_canary`.
  A placement labels each side by the profile that ran it, in `Placement::profile` and `Placement::decode_profile`.

- [The policy spec](policy-spec.md#a-canary-profile) has the rules.

**Copies of a request.**

- A host says that it sends the copies of a [`shadow`](policy-spec.md#a-shadow) where it validates a spec: its catalog adds `StageRegistry::sending_copies()`.
  Over any other catalog the validator refuses the field.

- The host runs a second engine under `PolicySpec::for_copies`, over the same worker data.
  That document holds only the bindings with a `shadow`.
  Validate it as the call returns it: read back from text, it no longer says that it is for copies.

- The document holds only the profiles and sessions rules that its bindings name, and the plugins of those profiles.
  Where a new spec gives an equal one (`PolicySpec::digest`), the second engine needs no change.

- At a request's first send it asks the live engine: `InProcess::copied_under`, with the `PlaceRequest` that placed the request.
  The answer is `None`, or `Copied`: the binding whose `shadow` gets a copy, whether that `shadow` has `labels`, and its `live_workers`.
  A request over a pair's lists and a retry get none.

- With `live_workers`, the host sends a copy only where one of so many live workers serves the request.
  `RoutingSnapshot::is_among_the_first` says whether it is one, and picks the same ones in each host.

- Where the `shadow` has no `labels`, the host sends one copy to each set of `WorkerRegistry::shadow_sets`.
  An engine of that set's own places it, over the set's own list, which alone keeps live workers out.
  It sends none where `InProcess::names_a_worker` says that a live worker is named.

- Where the request names no model, the host names it in the copy, because the copy's worker can serve several.

- The second engine places the copy with `InProcess::place`, and the host sends it.
  The host keeps the live request from waiting for the copy, bounds the copies in flight, and counts the ones it drops.

- The engine reads no body, so the host judges what must not be sent twice.
  A body can hold a credential for another service, or have a second server call one again.

- A new spec can move a worker from one side to the other, so the host changes both engines with no copy on its way:

  1. Start no more copies, and let those in flight end.
  2. Hand each engine its own document of the new spec, and join the workers to their peer groups again.
  3. Start copies again once the live requests placed under the old spec have ended.

- Where `for_copies` answers `None`, the new spec has no `shadow`.
  The host then stops after the first step, updates the live engine and asks the second one nothing.

- Under `StageRegistry::asking_controller`, every `shadow` needs `labels` and no local copies engine runs.
  Ask with `InProcess::place_mirror_asked` and the copy's `WireModes` on protocol 4, which takes credit only while more than half the window stays free.

- Drop the copy without local placement when `Asked::by_host()` is set.
  Otherwise place with `Asked::place_saying_without_fallback`, treating `GivenUp::NoTargetHeld` as no worker.

**A peer to read a prefix from.**

- A host says that it names peers where it validates a spec: its catalog is `StageRegistry::builtin().naming_peers()`.
  Over any other catalog the validator refuses `peer_reads`.

- The host asks `InProcess::peer_source` as it sends a request to its worker, once for each prompt it sends.
  The call moves no request, and no placing call makes it.

- It takes the worker that computes the prompt, which is a pair's prefill, the model that the request names, the prompt's token ids and `HashSeeds`.
  It also takes a lookup of a worker by its address, which the host's registry answers by key.

- The answer is a holder's peer endpoint, and how many tokens of the prompt that holder has past the worker's own share.

- The engine finds the holders in the host's index of cache events (`CacheIndex`), among the workers of one group.
  The host keeps a `PeerGroups` beside that index, and `CacheIndex::peers` hands it out: with the trait's default, no peer is named.

- The host indexes the cache events of each worker that `AppliedSpec::peer_groups` answers a group for.

- It joins the worker to those groups as it numbers it (`PeerGroups::join`).
  It joins it again when the worker's status or its labels change, and after an edit of the spec.
  It takes the worker out as it takes its number back (`PeerGroups::leave`).

- Under a spec with a [`shadow`](policy-spec.md#a-shadow), a join also keeps which side the worker is on.
  After an edit of the `shadow`s, and where another `Worker` takes the address, it reads from nobody and nobody reads from it until it joins again.

**A session id the engine issues.**

- A host says that it issues ids where it validates a spec: its catalog is `StageRegistry::builtin().issuing_session_ids()`.
  Over any other catalog the validator refuses `issue_session_id`.

- The host lends each request a value: `request.issued_session = Some(&issued)`, where `issued` is `engine::IssuedSession::over(&headers, own)`.
  `own` names the header that holds the host's own id of the request.

- The engine asks the value at one place: where the binding's rule issues ids and the request brings no key.
  The id is derived of that header's value, and it is the request's routing key.

- A request that is lent no value is issued no id.
  It stays keyless, as under a rule that issues none.

- The host owes that header for the word to act.
  A request that bears none is issued nothing and stays keyless.

- A host that writes its own id onto a request for this word alone asks `InProcess::issues_session_ids` first: one load.

- `IssuedSession::id` then holds the id.
  The host hands it to its client, which sends it back under the header that `KeySources::issues` names.

- The host's owned answer takes both from the value: `Placed::issuing`.
  It says them where the host writes its response: `Placed::issued_session` and `Placed::issued_session_header`.

- One own id is one session id.
  A host may lend a request a new value at each call: each answers the same id.

- A host that asks a controller lends the request a value the same way where it asks.
  Its frame then states the issued id as the request's key.

- A request that was not placed may hold an id with no pin under it.
  [The policy spec](policy-spec.md#a-session-id-the-engine-issues) has the rules.
