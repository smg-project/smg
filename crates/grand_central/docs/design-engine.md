# Grand Central: the design of the engine

Section 5 of [the design](design.md), on a page of its own: section 5 and its parts are below, and any other section number names a section that `design.md` holds or points to.

## 5. The engine

The engine is in `engine/`.

### 5.1 The engine object **[built]**

A gateway has one engine object.
It is built once, from the policy document in force at its start, and holds the document's stages and what they remember.
It holds no worker of its own: the registry that its host hands it (section 8.1) holds them.
A later document is put in force on the same object (`InProcess::apply`).
The engine holds its document as one value and replaces it whole, and a decision reads one document from its entry to its end.

A controller keeps one engine object too, built at its store's start.
The store puts each document it applies in force on it, by `InProcess::apply`, the call of a host that keeps one engine (section 8.1, step 6, and section 10.2).

The session table stands across the call.
So does the record of sent prompts, as a rule: a document that keys a model's record another way can start that record anew, by another kind of the model's index or by other boundaries under a hash index (section 4.5).
So do the stages of a profile whose name and text did not change, with what they remember, under the rules that follow.
No stage is kept unless both documents were validated over one stage table: the stock one, or one table of the host's own that took no stage between the two validations.

A profile's stages are built from its own block, the document's `view`, its `signals` and the `plugins` entry of each plugin the profile names.
A change to `signals` rebuilds every profile.
For the view, `AppliedSpec::keep_from` compares the fields that `ViewSpec::same_for_stages` checks.
A change to `view.headers`, `view.priority`, `view.routing_key` or any of them keeps the stages if the other fields agree.
A change to any other view field rebuilds every profile.

A changed `plugins` entry builds anew the profiles that name its plugin, and no other.
A plugin hears a lease's words through one stage: its first `score` or `pick` place, with the profiles taken in name order.
Where an apply builds that stage anew, the new stage of the plugin's name takes over its hearing: the plugin hears a lease issued before the apply to its end.
A kept profile that names the plugin elsewhere forwards none.

Stages read the headers and key the host supplies for each request.
A validation's own stages read three values of the view: the block size, the boundaries and the bound of block hashes (`check_profile`, `document/spec/validate/profile.rs`).
A host's stage factory receives neither the header list nor the routing key, and no other value of the view (`StageBuild`, `stages/registry.rs`).
The keep's own premise holds here too: a factory builds from what it is handed.

A stage that reads a request's header reads it by its place in the list of the document its decision runs under.
A plugin's stage reads the places its host's exposure names, and a stage of the host's own reads the places its code names.
So a kept stage and one built anew read the same header under any list.
A binding names its headers by name, and every binding is built new.

A profile is built anew too where one of its stages, built again, says otherwise of itself than the standing one.
That is other words of a request's life to hear, or anything else the engine reads of a stage when it builds a profile.
The words to hear and `Lifecycle::keeps_loads` are compared as the two stages answer at the apply, and as each answered at its own build.
A factory of the host's own may build such a stage.
A stage built again under another name is no such stage: the check refuses its document.

A count of sends stands where the standing document holds one under the same settings, whether a profile that reads it is kept or not.
A profile built new reads that count, and a send is counted once, whichever of the two engines is told it.
A count under settings that no standing count has is built new, and takes a copy of the sends the standing counts hold (`Engine::succeed`).
One count is the exception, where both documents state an admission's load limit: a load limit's count under another report delay.
Under no time limit it goes on with a standing count, one under no time limit that counts each send whole.
That is the count its load limit read, where the push leaves it behind or a count that no load limit reads keeps its settings, else one left behind.
It reads that count's entries by its own delay (`Engine::keep_from`).
Where a count that no load limit reads keeps those settings, that count is built new and takes a copy.
Where a second load limit's count holds the count its load limit read, the load limit's count takes a copy of it and is told each later word (`DispatchCredit::copy_told`).
Each profile that reads it is built anew, though its name and text did not change.
The count that an admission's load limit of `sent.uncached_tokens` reads is no such count: it credits a send's remainder.
Under settings that no standing count has it is built new and takes a copy.
Under no time limit its load limit reads that copy as ended.
Under a time limit the load limit reads each send of the copy to that limit, at the size the copied count gave it: whole, where that count counts whole.
Profiles whose stages read a count under the same `sent_ttl_ms` and `sent_report_delay_ms` read one count.
A document that states neither, as the one built from the routing settings does, puts them all under one.

A word of a lease issued under an earlier document is told by one rule, in a gateway's own process and on a controller: the stages kept since the lease's document hear it where they name it (`Lifecycle::hears`), every count of sends in force takes a dispatch, the session table hears it, and a stage built since hears nothing.
A part its request booked on an admission's load limits ends in the lease's own document, which the engine reaches by the lease's generation while that document lives or still holds a booking: a dispatch ends it there with no send, and the document in force counts no booking of an earlier one.
A pair's decode was counted where its side was issued, by the counts then in force, and its dispatch enters none (section 6).
Either host keeps one session table for its engine's life, so a lease's word reaches the table its claim was made in.
On a controller the document in force at a word is the one its store's standing world holds, and a lease of a generation above it tells no stage (section 10.2).

One part of a stage built since hears on.
A stage that forwards a lease's words to something that outlives it, as a plugin's scorer or picker does to its plugin, names the part that forwards (`Lifecycle::lasting_part`).
Where a later document lets that stage's profile go, the stage of the same name in a profile built anew, where it names a part too, takes over its hearing: the engine tells that part, and not the stage's fallback, the later words of a lease the earlier stage could hear.
Stages are matched by name, one for one in the profiles' order, over one stage table that took no stage between the two documents: over a table that took one, nothing is carried.
A document that names the plugin under no `score` or `pick` ends its hearing of the leases in flight, and a later document that names it again does not take them up: a plugin that counts by lease bounds the life of each count.

A request's entry of the engine (a decision, a lease's word, a borrowed read of the document) reads the document through a reference its own thread keeps.
So do two reads that no request makes: the shadow counts a host reads at a scrape (`InProcess::shadow_counts`) and a kept decision a host reads for its explain answer (`InProcess::explained`).
The entries that are handed their document are one exception.
A controller's deciding thread calls such entries under its world's document (section 10.2), among them `decide_without_lease`, `decide_decode_without_lease`, `decide_encode_without_lease` and `count_shadow`.
An entry that is handed its document keeps nothing for its thread.

`InProcess::spec`, which answers a handle of the document in force, keeps nothing for its thread either.
Nor does the telling of a change of membership: each reads the engine's cell.
The engine's own task reads that cell for its load reports, and asks a list's value through the thread's reference, as a request's entry does.

The engine holds the number of the document in force in one atomic word, written behind the document at an apply.
A thread keeps one counted reference of the document it read last, and an entry compares that document's number with the engine's.

Where the two numbers are one, the entry takes a plain count on the thread's reference: no atomic exchange, and nothing allocated.
Otherwise it reads the engine's cell and the thread keeps what it read: at a thread's first entry, at its first entry behind a new document, and at each entry of a thread that asks two engines by turns.
On a thread that is ending and has let its reference go, an entry reads the cell each time and the thread keeps nothing.

So a replaced document lives until its last decision ends, its last handle is let go, and each thread that read it last asks an engine again or ends: at most one replaced document for each thread.

The stages that the document in force did not keep are dropped on the thread that lets the last reference go.
As a rule that is at the thread's next entry of an engine (a decision, a lease's word or a borrowed read of the document), or at its end.
A drop that panics there unwinds out of the entry.
The process aborts where the entry is made while the thread already unwinds, as a request's guard dropped with a report owed speaks for its lease, and at a thread's end.

```rust
// engine/in_process.rs
pub struct InProcess {
    document: ArcSwap<InForce>, // the validated document (profiles, bindings, stage objects and their state), its
                          // number, what is read of it once (which lease events it takes) and its
                          // shadow counts
    applied: AtomicU64,   // the number of the document in force: an entry compares it with the number of
                          // the document its thread read last
    clock: DecisionClock, // one clock for every decision and every load report's age
    leases: OwnWord,      // the last lease id reserved, by a pair or in a thread's run: one atomic counter,
                          // which starts at the bit of a gateway's own ids (bit 63)
    sessions: Arc<SessionTable>, // the pins of every key a sessions rule placed: one table for the
                          // engine's life
    affinity: Affinity,   // cache affinity: the host's index of cache events, and the engine's own
                          // record of the prefixes it sent, one for each model
    epochs: AtomicU64,    // how many list values were made
    held: Arc<HeldFaults>, // the panics the engine held, three counts: decisions that panicked, lease events
                          // and membership changes that panicked inside a stage, and steps of the engine's
                          // own task that panicked (the upkeep, the registry's follow, a telling of load
                          // reports). A controller's store reads the live engine's block through
                          // Applied::faults and shares one store-lifetime block across every copies engine
                          // through with_origin_and_faults (read via Applied::copies_faults)
    loads: task::Loads,   // the host's load channel, once handed, and the newest load snapshot
                          // the engine's own task keeps at hand
    members: membership::Handed, // the host's worker registry, once handed: the engine's own task
                          // follows its events
    lists: HandedLists,   // the host's worker lists, once handed: the engine's own task fills their
                          // cells ahead of their requests
}
```

It compiles under the crate feature `in-process`.

### 5.2 The engine's value for one worker list **[built]**

For each list the registry publishes, the engine keeps one value.
It keeps the value in a cell that the host lends:

- The host keeps an empty cell beside each list it publishes (`ListCell`).
  It lends the list and its cell together with each request (`LentList`).
  The last point names the one list a host lends with another cell.

- The engine makes its value into the cell at the list's first ask, and reads it there from then on.
  Where the host's `ModelLists::lists_of` hands the lists (section 8.2), the engine's own task asks first.
  Otherwise the first decision over the list does.

- When the membership changes, the registry publishes a new list with an empty cell.
  The old value is dropped with the old list.

- A cell holds one value for each document its list was asked under, and a read passes each value made before its own.

- In a build that follows a controller, a cell also holds the places of its list's workers by the address of their objects, for a list of more than 21 workers.
  A host under a controller makes them at the first answer it places over the list, and finds an answer's workers by them.
  The cell is four machine words in such a build and two in every other.

- A host that puts a document in force while its lists stand publishes them again behind it.
  The gateway does so behind each document a worker's label puts in force (section 3.3).

- Such a host lends a list it never publishes again with a cell of the call's own, in place of the kept one.
  The value made for the call falls with it.
  The gateway lends its registry's list of no workers so: that list is built once.
  A cell of the call's own makes the places of a list of more than 21 workers at every call that places a controller's answer.
  That is one map made a request, where a walk stood.
  A host that asks a controller keeps its cell with its list.

An engine that kept no value for a list with no member would spare a host the last point's rule.
That stands open.

A host may know a fact of its workers that their objects do not hold.
It lends such a fact with the list (`LentList::facts`): one value for each worker, in the list's order.
The engine writes it into the worker's record (section 5.3) where it fills the cell.
Three such facts stand today:

- whether a worker takes images;

- the id the host knows the worker by, where the host keeps ids of its own: one for every worker of its lists or for none, and no id twice in a list.
  A debug build checks each list on its own where it fills the cell;

- what the worker states for a request's hard demands, which stands in a column beside the records.

`PublishedList` is a list, its cell and its facts as one value, and lends the three together.
A host builds one with the list at hand.
One built with facts reads its workers there.
So a host whose registry makes a generation's value under its own guard builds it behind the guard, at the list's first lending, in a once-cell of that value, and a lending reads that one cell.
The controller's holder keeps each role's list so.
To let a nonempty list stand (rest, drawn picks, and counted states), the host passes a `PoolRoutingSummary` over exactly its workers to `PublishedList::with_summary` or `PublishedList::stating_with_summary`; a list published with no summary is read object by object.
The host builds those summaries with the generation, under its guard, by `PoolRoutingSummary::by_worker_type`, which blocks on nothing, so no request builds one.

The fill makes the list's records.

```rust
// engine/in_process.rs
pub(crate) struct PoolMembers {
    workers: Arc<[Arc<dyn Worker>]>, // the host's own list of worker objects, shared, not copied
    rotation: OwnWord,               // round robin's counter for this list
    records: OnceLock<PoolRecords>,  // the unchanging half of each worker's record (5.3)
    signal: OnceLock<(Box<str>, Phase, bool)>, // whether a decision over this list reads a named signal
    wires: OnceLock<WireModes>,      // which protocols (HTTP, gRPC, ZMQ) the list's workers speak
    alone: OnceLock<(Box<str>, Option<(AloneProfile, AloneAsks)>)>, // the profile one pick can
                                     // decide, or whose decision reads no built request, beside
                                     // what the short path asks ahead of it (5.6)
    shadow: OnceLock<(Box<str>, Option<ShadowWord>)>,  // the shadow of this list's model, where the
                                     // document names one
    affinity: PoolAffinity,          // this list's lookup table for cache affinity
}
```

The list of workers in it never changes.
The counter is one atomic word.
The cached values are built once or replaced whole.

### 5.3 One worker as a decision sees it **[built]**

A filter, a scorer or a picker never touches a worker object.
It reads one fixed-size record for each worker, 64-byte aligned, in a buffer that belongs to the deciding thread.

```rust
// engine/view.rs
pub struct Candidate {
    // identity: does not change while the list lives
    pub position: u32,       // the worker's place in the host's list; a decision names workers by it
    pub id: WorkerId,        // the id its host states, or a 64-bit fingerprint of the worker's address
    pub key: u32,            // stable identity used by hash-based placement
    pub role: Role,          // regular, prefill, decode or encode
    pub dp_rank: u16,        // data-parallel rank; a rank is a candidate of its own
    pub dp_size: u16,        // how many ranks its engine has
    pub wire_modes: WireModes, // protocols it serves
    pub engine_kind: u16,    // engine family, as a position in the document's list
    pub connector: u16,      // prefill-decode connector, as a number a host assigns; the document declares no list of them, and the crate's rows read 0
    pub pair_class: u32,     // which decodes a prefill can pair with
    pub zone: u16,           // zone, as a position in the document's list
    pub labels: u64,         // one bit for each label the document declares (at most 64)
    pub ec_compatible: bool, // usable for the encode side of an encode-prefill-decode request
    pub vision: bool,        // takes pixel media: an image or a video
    pub host_local: bool,    // reachable from one gateway only
    pub engine: u32,         // its engine's place among the list's engines; ranks share one

    // live: read again at every decision
    pub health: Health,      // healthy, breaker_open, stalled, draining, overloaded
    pub in_flight: u32,      // requests the host has on the worker now
    pub load: Option<LoadRow>,       // the worker's latest load report, if it sends any
    pub load_sampled_at_micros: u64, // when that report was taken
    pub session_hit: bool,   // the request's routing key is pinned to this worker
    pub session_in_flight: u16,      // requests of this routing key in flight here
    pub active_sessions: u16,        // routing keys with a request in flight here
    pub has_capacity: bool,  // the host admits one more prefill here
    pub has_room: bool,      // the host admits one more decode here
}
```

The identity half is filled once for a list and cached (`PoolRecords`, `engine/records/mod.rs`).
The live half is read from the worker object once for each decision.
A thread keeps the rows its decision of a single request wrote whole for a list.
Where its next such decision would copy from the same rows, and reads the same session counts, it writes the live half over them and copies nothing.
It keeps each list of a pair's decision and of an encode request's the same way.
Rows written ready stand as they are for the next decision that writes them ready, which reads no worker and copies no row.
A draw, the one held prefill of a decode decided again and a decode its host counts the request on leave no rows standing.
The load report comes from the load snapshot, a kept report included (decision 12), and is as old as its sample.
A snapshot's reports are converted once for a list and cached for whole-list writes, widened draws and signal cells.
A draw that keeps its pick never converts the whole list: it takes the list's converted row where one stands or reads only the workers it draws by key from the snapshot, and a single-record read does the same.
A record's `report_age_ms` is its report's age at the decision: a plugin's view shows it, and a stage of a host's own reads its row whole.
The stock stages read the sample's instant, so a decision of `InProcess` under the stock stage table stamps no age on a row it takes from the list's reported rows or from a draw's snapshot lookup.
A table that holds a stage of a host's own or a plugin keeps the stamp, and so do a caller's own write (`PoolRecords::write`) and a record looked up alone (`PoolRecords::read`).

A pair's decision and an encode request's fill their records with no read of a worker object where every worker of their lists has published that it is available and nothing the decision runs reads a count: the records are written ready (`PoolRecords::stands`).
That answer is the binding's own (`Engine::rows_stand_under`): the profiles of its pair's two sides and the shadow each names, its rule's placing assignment, and the encode side's profile too for a request that side lays its pass for.
Of the crate's own stages, the pickers `random`, `round-robin` and `passthrough` read none, and `manual` reads none under a rule that assigns at random.
The hash ring with no load bound reads none on a pair's side under the `best` picker.
Neither does `bucket` there: it leads a prefill by its own book of the tokens it booked, and of a record it reads the worker's id and its place.
The ring bounded by load reads one.
So does a ring's profile on an encode side: the encode pass holds a key to the encoders of a prepared input under a load bound of its own.
A `bucket` profile on an encode side is held to a read with it.
A scorer on a side the decision does not run, or under another binding, costs it no read.
A stage that reads a count of a session's requests holds every binding of its document.
Availability is read in constant time from `smg-worker`'s per-pool routing summary (`PoolRoutingSummary`), with no per-worker scan after unrelated publications, and a host's admission reads its workers as it did.
A host must attach the summary built over that list's workers (`PublishedList::with_summary` or `PublishedList::stating_with_summary`): a build with debug assertions checks its length, and a nonempty list with no summary never stands.

An encode request that states several items is read from the worker objects all the same where an encoder of its list hands a prepared input on.
The spread takes the encoders by their count of requests under every profile, and a record written ready states no count.

A decision whose records do not rest reads no worker object's routing state either, where every worker of the list has published that it is available: a single request's decision under any document, and a pair's or an encode request's that reads a count.
The list keeps the handle of each worker's own state from its making (`Worker::runtime_state`).
The record is written ready, and its count of requests in flight is one load of that state (`PoolRecords::counted`).
Where no stage of the document reads a count of sessions, a write from those states over rows that stand names no worker object for its records.
A list published with no summary, holding a worker of a host's own type, or holding a worker under a published veto is read object by object.
The decision reads the pool's routing summary once, ahead of its records: a state published behind that read is read by the next decision.
A read of one record reads its own worker's object, as before, and asks no worker of the list.

The field `engine` numbers the list's data-parallel engines: records that state one number are ranks of one engine.
`InProcess` writes the numbers once for a list, where it finds the list's engines.
A default record leaves 0 on every record, which would read as one engine.
So the field tells engines apart only where the records' maker numbered them.
`InProcess` does, in process and in a controller.
A host that writes its own records numbers them itself, as the crate's example does (`crates/grand_central/examples/in_process/main.rs`).
The number holds within one generation of one list and is no id beyond it.

### 5.4 What a request states **[partly]**

```rust
pub struct Request<'a> {
    pub id: &'a [u8],                 // the request's id, as the host names it
    pub facts: RequestFacts<'a>,      // the request, as a policy may read it
    pub constraints: Constraints<'a>, // what only the deciding host knows
}

// engine/view.rs (31 fields in all)
pub struct RequestFacts<'a> {
    pub model: &'a str,            // the resolved model id
    pub phase: Phase,              // Single, Prefill, Decode or Encode
    pub tenant: Identity<'a>,      // the tenant
    pub priority: i32,             // the requested band on entry, the cut band in a stage's view
    pub streaming: bool,
    pub max_output_tokens: u32,
    pub prompt_tokens: u32,        // the prompt's token ids, counted; 0 for a request of text alone
    pub prompt_chars: u32,         // the text's characters, counted where a stage reads a size
    pub prompt_bytes: u32,         // the text's bytes; `prompt_size()` is the tokens, else these over four
    pub block_hashes: &'a [u64],   // one hash for each whole block of the prompt, in order
    pub hash_kind: HashKind,       // the blocks are token blocks or text blocks
    pub block_size: u32,           // tokens (or bytes) in one block; 0 reads the view's
    pub namespace_seed: u64,       // the cache partition, as one seed
    pub session_key: Identity<'a>, // the routing key, derived from the sources the binding reads
    pub client_key: u64,           // fingerprint of the client's key, 0 if none
    pub attempt: u8,               // 0 for the first try
    pub tried: &'a [WorkerId],     // workers earlier attempts already used
    pub headers: &'a [Header<'a>], // the headers the document allows a policy to read
    pub media: MediaCounts,        // how many images, audio and video inputs; an image or a video asks vision
    pub seed: u64,                 // the only randomness a stage gets; kept in the trace
    pub budget_micros: u32,        // time left for the decision
    pub now_micros: u64,           // the host's clock at the decision
    pub ring: Option<&'a dyn LentRing>, // the hash ring the host keeps, lent to this decision
    pub ring_positions: &'a [u64], // where the request stands on that ring, as the host states it
    pub decode_ring_positions: Option<&'a [u64]>, // a pair's decode side's own places, where its two sides read the ring by two words
    // six more fields: `affinity`, the column the affinity stages read, and `named`, the rows named
    // in its place; `session_key_from_rid`, whether the request's own id gave the routing key; and
    // three that 5.8 speaks of: `signal_cells` and `session_counted`, which stay, and
    // `model_fingerprint`, which has yet to go
}

pub struct Constraints<'a> {
    pub excluded: &'a [WorkerId], // workers this host just failed to reach
    pub wire_modes: WireModes,    // the protocols this host can dial for the request
    pub overload_lifted: bool,    // the overload veto does not apply to this decision
    pub decode_later: bool,       // a pair's decode will be chosen after the prefill has run
    pub counted_on_decode: bool,  // the host counts the request on its first decode at a decode asked again
    pub subset_hint: Option<u32>, // decide over at most this many workers
    pub demands: Demands,         // what the request needs of its worker
    pub stalled: &'a [u32],       // positions the host itself holds back
    pub held: &'a [u32],          // those of `stalled` that no rule may lift
    pub places: Option<&'a [u32]>, // the places of the list the request may take; `None`: every place
    pub target_worker: Option<u32>, // the number a pair names its decode by, where the prefill is the decision's own pick
    pub(crate) counted: bool, // whether that number counts the places its decision's scratch keeps, where a binding's labels cut the side's places below them
}
```

What is not built in the engine: a request that states a subset hint is refused.
So is one that states protocols where a worker of its list, or of either list of a pair, is dialed over one it does not state.
The refusal names the input.
A controller's request states no protocols and no hint above zero: a frame's wires are stated as places of the list (section 10.2), and such a hint is dropped.

A pair's demand is kept a side at a time: each side of its two lists is held to the workers that meet it as that side's role is held to it, and a side it leaves nobody sheds the pair under that demand's stage, the prefills' first.

An encode request's demand is kept the same way for its pair, a side at a time (`EncodeLists::decide`), and by the encode pass for its encoders.
An encoder takes the media of a request that carries items.
So the encoders are held to the runtime, to vision and to the references, and each side of the pair as a pair's side is, less vision and the references (`Demands::beside_encoders`).
Beside the pair an encoder is held to no window and to no way of deciding a constraint (`Demands::beside_pair`): it runs neither the prompt nor the completion.
An encode request that stands alone has no pair beside it, and its one list is held to the whole demand.
A request with no item takes no encoder, and its pair's two lists are held as a pair's own.
A side the demand leaves nobody sheds the request under that demand's stage, the prefills' first.

One list alone is no pair.
A pair one of whose two lists holds no worker is shed with no endpoint under the stage `none`, ahead of its demand.
The call that lends the decision its lists makes that shed (`PairLists::decide`).
The shed names that list's side, the prefills' first.
The refusals a pair's decision makes before it reads a list stand ahead of that shed: among them the decline of a model with no pair plan bound (`binding`).

An encode request is shed the same way where its demand leaves one list nobody and the other list holds no worker.
With an item it says so behind its encoders' own answers.

No encoder is cut ahead of the encode pass.
The pass keeps the encoders' part of the demand in its one test of an encoder, a part at a time, against what each encoder states beside its record (`EncodePool::demands`): the runtime is the rest of the request's wire, the references and their pipeline stand with the items' references, and vision with the request's pixels.
An encoder that fails a part is no member of its class.
So what the encoders lack is named in the pass's own order, as classic names it, whether a request states a fact as a demand or as its own: an encoder that would take the request but for its images (`encode-vision`), a pushing encoder that takes the media (`ec-compatible`), the media (`encode-media`), the encoders (`encoders`).
No encoder is shed under a demand's own stage.

Three answers for the encoders stand ahead of a side's stage: a gap of their membership, encoders none of which is open, and a saturated fleet.
A host's places for the encoders stand beside a demand as beside none: the pass reads every encoder for what the model takes, and the places for what the request may reach.
The encoders' `places` answer waits behind a side's stage, as it waits behind a gap of the pair's membership.

A request with items that demands vision or a way of processing its references leaves that part of the demand to its encoders.
A decode asked again takes no items and would hold the decode to the whole demand, so the decode of such a request is not asked again: the entry declines one that states the later decode under `decode-later`, and a placement books its decode with its prefill.

A pair's encode items are decided over a host's three lists, with the pair's lease issued (`InProcess::decide_encode_at`).
The trait has no method for them: the one it had took no lists and could only refuse, and it was removed.

The encoders are the one list the engine narrows by protocol itself.
An encoder is named by its place in its list, and what its host says of it and of each prefill is laid by that place, so the host has no narrowed list to hand.
The decision leaves out each encoder that serves no protocol the request states, and a request with items is refused under `wires` where the list holds encoders and none serves one.
The pair's two lists are refused as a pair's are.

A request that states places of its list (`Constraints::places`) is refused too, and the refusal names `places`, where the request is a pair or an encode request: one list of places cannot hold a pair's two lists, or an encode request's three.
A single request that states places is decided among them.

A pair's host states each list's places beside its two lists (`PairLists::prefill_places`, `PairLists::decode_places`), and each side is decided among its own.
An encode request's host states its encoders' places as well (`EncodeLists::encoders_places`).
The encode pass decides its pair over the lists whole.
The workers it admits for the items are each side's places, among the places its host states: a place whose worker it left out opens none.
An item's encoder is one at the encoders' places, and a prefill that only other encoders hand to is not the pair's.

Where a list's places name workers and none of them takes the request, though a worker outside them does, the request is shed under `places`: it is held off every worker that takes it.
The places are its host's, or the ones its demand leaves.
No gap of the membership says that, and the gaps stay read over every worker.
A gap of the pairs' membership the encode pass reads (`ec-compatible`, `decode-vision`) is answered ahead of every list's `places`: no other place closes it.
What the pair's own decision answers stays behind the pass, under places as under none.
Places that name no worker of a list are no such case.
Such places of a side shed the request as they shed its pair alone, and such places of the encoders shed it as a list with no open encoder does.

A pair's host states its standing vetoes the same way, the places each list's vetoes mask and those a hold stands on (`PairLists::prefill_stalled`, `prefill_held`, `decode_stalled`, `decode_held`).
Each side reads its own, under an encode request too, and a pair's or an encode request's own mask is refused under the name `places`.
An encode request's host states the encoders' vetoes beside their list as well (`EncodeLists::encoders_stalled`, `encoders_held`), and the encode side reads them.

A pair's host answers its admission a worker at a time (`PairAdmission::has_capacity`, `PairAdmission::has_room`), or a side at once where it keeps no gate on it (`PairAdmission::open_sides`).
A decision that reads its lists whole asks no place of a side its host says is open, and each row of that side reads as its place would answer.

### 5.5 The decision **[built]**

```rust
// engine/decision.rs
pub enum Decision { Pick(Pick), Shed(Shed), Queue(Queue) }

pub struct Pick {
    pub targets: Targets,                // up to four targets, best first
    pub trace: Trace,                    // how the decision was made
    pub session_verdict: SessionVerdict, // what the decision did with the routing key
}
pub struct Target {
    pub position: u32,      // the worker's place in the list the host handed
    pub id: WorkerId,
    pub dp_rank: u16,
    pub pair: Option<Pair>, // the decode worker, when this target is a pair's prefill
}
pub struct Shed {           // the request is refused
    pub reason: ShedReason,
    pub emptied_by: &'static str, // the filter or picker that left no worker; two sheds of a
                                  // pair name it by the list they judged (section 8.2)
    pub retry_after_secs: u16,
    pub wait_allowed: bool,       // the host may hold the request (scale from zero)
    pub amount: Option<LimitAmount>, // the first amount with no room, under a limit's refusal
    pub side: Option<PairSide>,   // the side of a pair the refusal is for
    pub trace: Trace,
}
pub enum ShedReason {
    Saturated,      // the overload filter left no worker; for a pair over whole lists, the one
                    // list judged is wholly over its thresholds (section 8.2)
    FlowLimit,      // a queue is full, or a rate limit's budget is spent
    NoEndpoints,    // another filter left no worker, or the host handed no list
    PolicyDeclined, // the picker declined, no binding matches, or the request states what this
                    // engine does not honour
    Deadline,       // the decision's time budget ran out
}
pub struct Trace {
    pub profile: u16,                      // which profile decided
    pub survivors: Survivors,              // how many workers passed the filters, or none behind a draw
    pub top: [(WorkerId, f32); TRACE_TOP], // the best workers and their scores
    pub top_len: u8,                       // how many of `top` are set; a decision `place` keeps
                                           // for a single request or a pair sets none where no
                                           // stage takes its issue and the document keeps no
                                           // sample: no scan of the scores runs for them
    pub seed: u64,
    pub generation: u64,                   // which generation of the document
    pub lifted: LiftedVeto,                // a soft veto that was lifted for this pick
}
```

`Queue` (the request waits) is answered by the engine over worker lists under an admission with a written `scheduler`, where its host holds requests ([the admission step](admission.md)).
No built-in stage issues one.

A pair's refusal names the side it is for (`Shed::side`): the role the gateway's own pair selection names in the same refusal, for which a host answers.
It is the prefill side where the prefill's picker declined, and where the prefills stand at their admission limit.
It is the decode side where the prefill was picked and the decode's own run refused.
A decode decided again names the decode side where its own run refused, and the prefill side where the held prefill left its list.
At a controller it names the prefill side too where the held prefill's row was written again since the pair's first decision, or the lease keeps no revision of it.

Where the prefill side places nobody else, the side is the first of these that holds, in that selection's order (`pair_pass` in `model_gateway/src/routers/common/placement.rs`):

1. a prefill list that holds no worker: the prefill side;

2. a decode list that holds no worker, and lists that both hold a worker where no prefill pairs with any decode (the index's refusal, `PairingRefusal` in `model_gateway/src/routers/common/pair_index.rs`): the decode side;

3. a prefill that pairs with a decode stands as it is, its admission limit aside: the decode side;

4. anything else: the prefill side.

That order is read over the lists the decision is handed.
One cut is made ahead of it.
Over lists that both hold a worker, a request whose hard demand no worker of a list meets is refused for that list's side, the prefills' first.
An encode request's pass makes no cut.
The workers it admits are each side's places and the lists stay whole, so the tests of a list whole read every worker of it.

Where both lists hold a worker and no prefill pairs with any decode, the demand's refusal parts from that selection, which asks the pairing first: section 8.2 names it open.
A demand's cut parts from it too where a pair stands only among the workers the demand left out: section 8.2 says how.

A pair whose named worker's number reaches nobody names the side it reaches nobody on, the prefills' first.
A named pair that cannot be sent to after all names the decode side where a pair of the call's last decision lost its decode alone.
It names the prefill side otherwise, as that selection asks the prefill first (section 8.2).

A pair held to its named prefill alone can be shed under `target-worker` behind a rule that takes no worker of a list.
It then names that list's side: the prefill side where the rule refuses the named prefill, whatever it would say of the decodes.
An encode request that names its prefill is answered so too (section 8.2).

A call's shed as saturated that stands behind a route's rule names the side of the list that selection judges among the rule's workers.
It is the prefill side where none of the rule's prefills can take the request, whichever list the decision said (section 8.2).
A shed made where no prefill of the lists pairs with a decode keeps its side under a route's rule: the rule is not asked behind it (section 8.2).

No side is named for:

- a single decision;

- a pair refused before either side was read: no binding takes it, or it states what a pair's decision does not honour;

- a call's shed with no endpoint that stands behind a route's rule, whose lists the rule narrowed, but for a pair held to its named prefill alone;

- a call's own refusals of no one list: under the route's rule's name, under the budget, and for what the call does not place;

- an answer that came over a link: the protocol's `Shed` has no field for it.

An encode request's refusal for a hard demand names a side as its pair's alone does.
Over lists that both hold a worker, that is the side the demand left nobody.
Where a list of its pair holds no worker, the request is refused for that list's side instead.
A refusal of its pair's own decision keeps that decision's side.
Its own pass names no side in its other refusals:

- ahead of either side's read: no binding takes the request, or it states a column or a named worker the pass does not honour;

- ahead of either side's read too: it holds an item, and its encode profile shows its rows to a plugin;

- for its encoders, and for an item;

- for the pairs its encoders serve, and for the decodes that take its images;

- for a list's places.

The HTTP status codes belong to the host.
The engine only says why.

### 5.6 One decision, step by step **[built]**

The host calls `InProcess::decide_at(maker, clock)`.
`maker` is the host's object for the request (section 8).
The call runs on the caller's thread.

The engine waits on no lock of its own, but for these.
Under a document that keeps a sample of its decisions (decision 7), a decision that is kept takes the one lock of the sample's ring for its push.
A decision that finds a list no lookup table for cache affinity (5.2) reads one, and a table stands for a second, or until the index of cache events hands a worker's number on to another worker or its word of holding a block moves, before one decision reads it anew.
Such a read takes the lock of the engine's map of the records of sent prefixes, once at most.
A stage that keeps state takes its own short lock (one shard of the session table or the record of sent prefixes, among them).
A decision that meets the one build of a list's value, or of a part of it, waits for it (5.2).

**The short path.**
A request is *plain* when it is a first attempt, names no tried or excluded worker and states no hint, no demand, no lifted overload veto, no later decode, no held-back worker and no places of its list.

A profile is decided by *one pick* when its picker needs nothing of the request, none of its scorers orders a single request's workers, it has no filter beyond the health tests, and its binding has no sessions rule and names no shadow and no canary.
A scorer says which phases' requests it orders (`Scorer::orders_at`).
Of the built-in scorers, `bucket` alone leaves a phase out: it orders a prefill's workers and no other request's.
On main four pickers pick so: round robin, `random`, `passthrough` and `best`.
So the `bucket` preset decides a single request by one pick.
A `least-cost` scorer with no send term and no signal term orders no single request's workers under round robin, `random` or `passthrough`, which read no score: the engine leaves it unasked there.

A binding that names an admission that is on is decided by none: wherever this section asks for no shadow and no canary, it asks for no such admission too, but for the draw of two in step 3.

A binding that lists labels is decided by none either, but for the pick that the one call for a request makes among the workers that carry them (section 3.1): wherever this section asks for no shadow and no canary, it asks for no label too.

A profile whose picker leaves the placement to its binding's sessions rule is decided by one pick too, for a request that states no key of the rule: where the rule's assignment is `random`, the profile holds no scorer and no filter beyond the health tests, and the binding names no shadow and no canary.
The pick is the `random` picker's draws (the table below): they come from the calling thread's sequence, where the assignment's draw on the full path reads the decision's seed.
Under any other assignment such a request takes the full path.

At such a place a request that states a key takes the short path too while its key's pin stands.
The place allows it where the rule holds no cap of a key's requests.
The one call for a request (`InProcess::place`) asks it where the document has it ask a key first (step 2): such a document keeps no sample, and nothing beside its session table takes a lease event.
The call derives the key ahead of the request's making and reads the key's pins.
It follows the first pin whose worker stands in the list and reads eligible, the worker the full path follows.
It follows only a *settled* key: one that holds a pin, on which no claim stands and none was withdrawn whose pin a send may yet put back.
A dispatch on a pin of such a key writes nothing in the table.
A key that is not settled costs that one read ahead of its making, and no clock read.
The key is renewed as the full path's follow renews it.
No request is built, no pick is written and no lease exists.
The placement names the key and owes its send all the same, as under a lease: the send tells the table the request's dispatch.
That word writes nothing while the key stands settled, and puts the worker back among the key's pins where a claim took the pin's place since the follow.
A key that is not settled, a pin that is not eligible, a request under any other document and a host's own maker take the full path, where the rule places the request under a lease.

A profile that one pick decides under no rule is decided by one pick under a sessions rule too, for a request that states no key of the rule, where its binding names no shadow and no canary.
The rule places no such request: it pins a key and counts a key's requests, and the full path runs the profile for a request with no key as under no rule.
The pick is the profile's own picker's (the table's first four rows).
Under round robin such a request and a new key's first request take the turns of one rotation, the list's own.
A request that states a key takes the full path, where the rule places it.

A lone `consistent-hash` under bare `best` also uses one pick for a request with neither a session key nor a client key.
The ring must have neither `prefix_tokens` nor `bounded_load`.
The profile holds no filter beyond the health tests, and its binding names no sessions rule, no shadow and no canary.
With no key the ring ranks no row, so the short path tries up to eight draws from one fresh seed on the calling thread.
After eight misses the full path runs, where `best` uses the decision's seed to break ties.

A request that states either value takes the full path, where the ring places it.
Only a session key can use `session_key_keeps_overloaded_owner`.

1. The engine asks `maker.plain()`.
   The request takes the short path where all of this holds:

   - the request is plain and a single one;

   - the document neither states nor reads priority, or the engine's own placing call asks with the [cut band](policy-spec.md#tenants).

   - the host handed one list;

   - every worker of the list is dialed over a protocol the request states (where it states any);

   - the list's model is bound to a profile that one pick decides, or to a profile that one pick decides for a request with no key, and the maker says the request states none.
     The engine asks the maker there alone, with the document; a maker that does not say reads as one whose request may state a key.
     At a ring's place it asks two words: whether the request states a routing key and, behind a request that states none, whether it states a client's value.

   The picker, or at such a place the rule's assignment, then names a worker by its own rule, and the engine answers with its position.

   | Picker | Its rule |
   |---|---|
   | round robin | It adds one to the list's counter and takes the worker it lands on if that worker is eligible. Where it is not, the engine reads the list once and the rotation picks among the eligible workers. |
   | `random` | It draws a position below the list's size from the calling thread's own draw sequence, and again while the worker drawn is not eligible, eight draws at most. Past them the engine reads the list once and draws among the eligible workers. |
   | `passthrough` | It takes the first eligible worker in the list's order. |
   | `best` | With no scorer that orders the workers, every worker ties. It draws among them as `random` does, by the same rule. |
   | the `manual` picker under a rule of assignment `random`, and bare `best` behind a lone plain ring | With no key, try up to eight draws as for `random`. If none succeeds, take the full path. Together these draw uniformly among eligible workers. |

   Where no worker of the list is eligible, the request takes the full path.
   Where the engine's one read of the list found no eligible worker, the list remembers it under the process's count of published worker states.
   While that count stands, about the next 255 picks that would read the list do not, and the full path behind each reads it once.
   Picks that run at the same moment may take one of the 255 between them, so it can serve more.
   A turn that round robin took of the list's counter is handed back first.
   Where the full path then draws the list's turn, the request takes one turn of its list.
   Where it draws none, the request takes none: a later attempt, and a request the full path declines ahead of its draw.

   Between the two writes another request can take the next turn, and the draw then lands on that turn too.
   Where a worker turns eligible in that moment, both requests can go to that one worker, and one turn of the list is passed over.

   Classic takes one turn too where its pass finds nobody over a whole list that holds a worker.
   Over a list that a wire or a route's rule narrowed it steps no list.
   A retry's list is whole where no untried worker is available and neither a wire nor a rule narrowed it: classic steps it once there, and the engine's retry takes no turn.
   Where a worker came free behind that pass it takes a second step of its list, and the engine's request takes the turn handed back.

   A request can state a route's rule (section 8.2).
   Under a picker that takes turns the rule of a request that names no worker is asked of every worker of the list ahead of the pick.

   Where it refuses a worker and takes another, the pick is made among the workers it takes.
   Each of them is read once, and those that are eligible take turns by a rotation of their own, in strict order.
   The request takes no turn of the whole list, as under classic.
   The rule is asked of the pick all the same, and where it refuses the pick the call decides again among the workers it took.

   Over a list published with its routing summary every worker of which publishes its state available, none of them is read for the pick of a rule regardless of how many workers the rule takes.
   The set of the workers the rule takes is named by the list's own records, and the pick is that set's turn: the same rotation, stepped once.
   A list with no summary, or with a worker that publishes a veto or no state, keeps the read of each.

   Every such rule asks the list whether it rests via its O(1) routing summary, so even a narrow rule skips the pass at rest and falls back to scanning only its own workers when a veto holds.

   It is still one pick, and step 2 holds for it.
   Where none of the workers it takes is eligible, the request takes the full path among them.
   So do a retry and a request that states a demand.
   So does every such request under a host's own picker that takes turns: the pick among a rule's workers is the built-in `round-robin`'s alone.

   Where the rule refuses no worker, the request takes the road a request with no rule takes, and the list's turn.
   The rule is asked of its pick all the same.

   A hard demand holds a first attempt that states no rule the same way, where the one call for a request asks a pick, a draw or a key ahead of its maker (step 2).
   Where every worker of the list meets the demand, the request is asked again as one that states none, and takes the short path where that makes it plain.
   A request so placed by a pick names no routing value in its placement, as a plain request's names none (step 2).
   Where a worker fails the demand and another meets it, under the built-in `round-robin` the pick is made among the workers that meet it: those that are eligible take turns by a rotation of their own, and the request takes no turn of the whole list.
   It is the worker the full path names, held to the same workers.
   Under a spec that names a routing-value source, such a request takes the full path, and its placement names the value.
   Under any other picker a request whose demand a worker fails takes the full path among the workers that meet it.
   So does one whose place asks more of a request than its profile's pick: the charge of an admission, a binding's labels, a key of a sessions rule.
   So do a retry, a request that states a rule too, one whose demand no worker meets, and a list's first request, whose decision makes the list's records.

   A scorer holds a single request the same way where it orders by its rows (`Scorer::orders_by_its_rows`).
   Such a scorer's order of two rows can turn on a third: it sets a row against a figure over every row it is handed, their mean or their least.
   The rule is asked of every worker of the list ahead of the first decision, and every decision of the call is made among the workers the rule takes.

   So the figure counts no worker the request cannot be sent to, as under classic, which narrows its candidates by the rule ahead of its policy.
   Such a request takes the full path.

   The built-in `prefix-affinity`, `warmup-slice`, `least-load`, `resident-work` and `session-affinity` say so.
   So does `least-cost` where it prices a worker with no report over the least cost, or ties the workers within a margin of it.
   So does `consistent-hash` under a bounded-load rule, which holds a key's owner against the mean of the requests in flight.
   So the `cache_aware`, `least_load`, `power_of_two` and `prefix_hash` presets hold such a request.

   A first attempt that states no demand and no budget is the exception, over 16 workers or more, where every single place of the document is a draw of two under no load limit (step 3).
   Its place is drawn ahead of its making: the draw asks the rule of each worker drawn, and draws past one it refuses, as past one a filter refuses.
   So it compares two distinct uniform draws among the rule's workers the filters keep: the full path's pick.
   Past the draws' bound, or over a data-parallel engine's ranks, the rule is asked of the list and the full path decides.

   A list whose draws ran out is asked with no draw tried for its next ruled requests, from one to fifteen, until a draw answers.
   So a rule that takes few workers pays one draw in sixteen requests over a short list, and not one at each.
   A longer list waits later and less: a draw that runs out costs the same over any list, and asking the list costs more.

   Another rule's draw that answers ends that wait, so a list is wary for a while behind a request of a rule that takes few of its workers.
   A ruled request over a wary list asks its rule of two workers drawn at random ahead of its draw, and of a third where the two differ.
   Where the rule refuses most of them, no draw is tried, and the list is asked at once: the full path decides as before.

   Under a profile that holds no request so, the rule is asked of the worker picked.
   Where it refuses that worker, the call decides again among the workers the rule takes.
   Under the crate's own `passthrough`, which picks in the list's order, the call decides no second time there: the rule is asked on of the list in that order, from the worker behind the pick, and the first eligible worker it takes is the request's place.
   A document that keeps a sample of its decisions or takes a word on a lease, a host's own picker and a call that holds places already keep the second decision.
   A retry that one pick answers is picked among the workers its rule takes (a retry, below).

   A pair and an encode request take the full path, and they are held to their rule's workers the same way where a profile that may decide a side of the pair holds it.
   Such a profile's picker takes turns, or it draws no two rows and one of its scorers orders that side by its rows.
   Under the crate's own pickers that draw two rows a pair's rule is asked of the pick.
   The rule is asked of every prefill and then of every decode ahead of the first decision.
   For a pair's own request that states a hard demand it is asked among the workers that meet the demand.
   A list of which it refuses a worker and takes another is decided among the workers it takes, and a list of which it refuses none takes the turn a request with no rule takes.
   Where it takes no worker of a list, or no prefill that pairs with a decode, the first decision is made over the lists whole.
   A side of that decision takes no turn of its list where every profile that may decide the side runs under the crate's own `round-robin`.

   A host whose rule answers of a worker's construction alone can lend a cell beside it (`RuleCell`, `PlaceRequest::admits_kept`): one cell a rule, for the two lists of one generation.
   The first request asks, and the cell keeps the places the rule takes.
   A later request is held to them and asks the rule of neither list ahead.
   A pair's own request that states a hard demand is held to the ones of them that meet the demand.
   Where they leave no prefill that pairs with a decode, or no decode, it is decided as the first was, over the lists whole.
   The rule is asked of each pick's two workers all the same, so a rule that turns under its cell sends no request to a worker it refuses.
   It costs the evenness of its turns, and a placement where it takes no kept place: that request is shed.
   A build with debug assertions asks both lists again and panics there.

   The picker's word and the scorers' are read by the request's model, ahead of the request's facts, where one binding takes the model's every request.
   They are read of that binding's profile and of its canary's: a canary decides the requests it takes, and the hold is asked ahead of the key and the seed that say which of the two decides one.
   For a pair and an encode request it is read of every pair binding the model's requests can take, and of each one's canary: the call is held where any of those profiles holds a side.
   A request that is then decided under profiles that hold none is decided among its rule's workers all the same.
   A single request of a model whose first binding states a fact of the request (section 3.1) has no one profile: the call states the facts a binding's match reads, once for the hold, and reads the two words of the profiles of the binding they find, its own and its canary's.
   The decision behind the hold states the same facts, so the hold and the decision find one binding.
2. If no stage of the document needs lease events, that is all.
   No request is built, no clock is read, no lease exists, and the host owes the engine nothing more.
   Where the session table alone takes them, that is all too: the table is told nothing of such a pick, whose binding names no sessions rule or whose request states no key.
   A settled key's pin followed on the short path builds no request and holds no lease either: the clock is read once, for the key's renewal, and the placement owes the table its send (the short path, above).
   Under both the worker is handed with no second read of it.

   The one call for a request (`InProcess::place`) asks that pick ahead of its own maker, so that nothing of the request is gathered for it.
   One pick must decide every single place, and the view must name no target source whose header names a worker by number.
   No stage, count of sends or session table takes a lease's events, and no sample is kept.
   A place whose admission states a limit of tokens is answered no pick there: its request is built, and takes its whole decision.
   The session table may be the only reader of lease events, with no sample kept.
   If one pick decides every single place for a keyless request, the call first checks the sources its binding reads for a key.
   A request that states none is picked there.
   One that states a key follows its key's settled pin there, where the rule's assignment decides its place's request with no key and the rule holds no cap (the short path, above).
   Any other one that states a key is made with the key that word derived, and its rule decides it: no source is read twice.
   Where the counts of sends, with an admission's load limits, are all that take a lease's events and no sample is kept, the call asks that pick ahead of its maker too.
   The placement owes its send where a load limit can read it (section 6).
   It does so where one pick decides a single place for every request and the request of every other single place is built.
   So no single place asks a key or is decided with no request built, and no binding matches by a fact of the request.
   A request of another place has no pick by its list's word, and is asked its decision behind that word.
   Under any other document the call reads a named target, asks a draw of two (step 3) or asks a decision first, and that decision asks the pick, as every other entry's does.
   A request that names its profile (`InProcess::place_overriding`) is asked what the document that decides it asks.

   A document a binding of which asks a fact of the request in its `match` is asked that pick too, where one pick decides every single place but for its match.
   A match by the estimated uncached tokens is the exception: each request of such a document is built (section 3.1).
   The document's `view` lists no header, and no binding reads a key source.
   A placement for a built request names its key, and a pick names none.
   The call asks the list's word first, as under any document that asks a pick: a model one binding takes whole is picked by it.
   Behind a word that names no pick, the call states what a match reads of a plain request with no request built (step 3), and the binding those facts find names the profile that picks.
   Each request is placed by its picker's own rule, as its decision placed it: the rotation's turn of the list's own word, the first worker of the list that passes, or a uniform draw among those that pass.
   A request no binding takes, and one whose pick keeps nobody, is asked a decision behind the pick.

   Under a document that keeps a sample (decision 7) the engine asks the maker the request's id behind the pick, and reads the clock for a place it keeps.
   A maker that answers the id itself builds no request for it, as the maker inside `InProcess::place` and a request stated ahead do.
   Under any other maker the request is made for its id.

**The full path**, in logical order (the code interleaves some steps to save work):

3. **The request is built**: `maker.make(&spec)`.
   It is built under the document in force, so the routing key is derived by the same generation that decides.

   The one call for a request (`InProcess::place`) builds none where steps 4 to 10 read no fact the building would gather.
   That is a plain single request at a place where all of this holds:
   - every scorer and the picker of its profile say they read of a request its seed and the decision's instant alone (`Scorer::reads_request`, `Picker::reads_request`).
     A stage that does not say is taken to read the request, so a host's own stage and a plugin's are;

   - the profile draws first for every request, leaves no placement to a sessions rule's assignment, holds no scope of a decision, declares no need beyond load reports and has no filter beyond the health tests;

   - its binding plans single requests and asks no request fact in its `match`.
     It names no sessions rule, shadow or canary, and the view names no routing key.

   - no single decision of the document reads cache affinity (step 6).

   Of the built-in stages the `power-of-two` picker and the `least-load` and `least-requests` scorers say it, so the `power_of_two` preset is decided so, and so is that profile over `least-requests`.
   The steps then run over the request's *bare facts*: the model, the phase, a seed drawn as a built request's is, the budget, the prompt's size in tokens, the length of its text in characters and in bytes, and the request's id.
   At one seed the decision names the same workers, issues the same lease and tells each stage the same as the decision over the built request.
   Under a document where a count of sends is all that takes a lease's event, and no sample is kept, the bare decision issues no lease.
   Neither does the decision over a single request that the one call built (section 6).

   This pass derives no routing key, hashes no block and asks no ring.
   Its picker and scorer read no header.
   A document that keeps a sample keeps one as on the whole pass.
   The list's value keeps the place's answer beside the profile one pick decides (5.2).
   A host's own maker states its request's seed where it builds the request, so its request is built.

   Suppose every single place meets these conditions and its picker draws two rows for every request.
   Only the count of sends takes a lease's events, no sample is kept, and no binding reads a key source.
   The view also names no target source.
   For a plain request that states no rule of its route, the call asks nothing of its maker, as in step 2.
   Under a seed drawn as a built request's is, the bare decision names the place: the first worker it names takes the request, no request is built, and the placement owes its send.
   Over a list of two workers or more, every one of which publishes its routing state available, with no ranks of a data-parallel engine, that is the draw alone: the two rows the seed draws are written, scored and put in the picker's order, and nothing else of a decision is made.
   It is asked under the size a decision asks its own draw from (step 7) too: with every row kept the draw's pick of a seed is the pass's at any size.
   Over any other list, and where that draw names no worker, the decision runs whole at that seed and its first worker takes the request.
   The worker is read once: one that leaves ready between that read and the call's answer is handed, as under a pick, and no alternate stands behind it.
   A plain request that states a rule and no budget is drawn among the workers its rule takes, over 16 workers or more with no such ranks (step 1).

   A place whose admission states report-only load limits and nothing else is drawn too, where the engine ends no send under them ([admission-spec.md](admission-spec.md) names the terms).
   One count of the admission's room says how many workers the verdicts refuse, and each write of a worker's marks keeps it.
   It reads the marks as a verdict does, so a worker refused for want of a first judgment counts too.
   At zero the draw stands as above.
   Else the decision runs whole at that seed, under the verdicts.
   A request that states a rule is asked its decision there.

   A document a binding of which asks a fact of the request in its `match` is asked that draw too, where every single place is such a place but for its match and the document's `view` lists no header.
   A match by the estimated uncached tokens is the exception here too: no request of such a document is drawn ahead of its making.
   The binding of each single place names no sessions rule, no shadow, no canary, no label and no admission that is on, but for such load limits.
   No single decision of the document reads who holds a prompt: under a binding that says `override: allowed`, that counts every profile.
   The call states the model, phase, tenant, priority band and prompt size without building the request.
   The binding those facts find names the profile that draws the place.
   Where the draw is not asked, the decision runs whole over the same facts, under the same binding.
   A request no binding takes is built and declined as before.
4. **The binding.**
   A request passes over bindings whose plans have no profile for its phase.
   The first remaining binding whose `match` fields all hold gives the plan and the profile.
   No match is a refusal, `PolicyDeclined`, naming `binding`.

5. **Short answers for a routing key.**
   A request with a routing key may be answered from the key's pin in the session table, or from the workers its key reaches on the ring its host lends.
   Only the records of the workers the key names are read, with the one exception this step names below.
   On the first ask of the engine's own call the ring's answer is its first worker alone, for a request that states no rule of its route under a document where nobody reads a decision's best rows: that call sends to the first target or decides again.
   One record is read.
   The ring is asked for that one worker, and its walk ends there: the answer stands whatever the ring names behind it.
   A request that keeps its key's worker over the overload veto reads on in one case: where that worker is over its thresholds, the next places of the host's list are read, three at the most, until a worker there is under its thresholds.
   The ring is not asked again: any worker the filters keep that is under its thresholds says the veto did not empty the pool, whether the key named it or not.
   Where the three are down or over their thresholds too, the whole decision answers: a host whose list keeps one node's workers side by side meets that when the node is in trouble.
   A host's scorer has the bound of one worker where it writes the walk held to its most (`Scorer::own_by_place_most`).
   Where the call cannot send to that worker, the ask is none of the call's three decisions: three follow it, so the call reaches no fewer workers than three answers of four do.
   Every other caller is answered up to four workers.

6. **Cache affinity.**
   A profile that reads which worker holds the prompt's beginning has those workers named before the pass, unless it is named no row, as one that shows its rows to a plugin is: such a profile is handed a column that says of each worker what it holds.
   After the pass the prompt can be stored for the first target the request's caller sends to, and for none where it sends to none.
   Under a tree index a request that is named its rows and that no tree decides stores no prefix (section 4.5).

7. **Records.**
   One `Candidate` for each worker is written into the thread's buffer.
   Over a list of 16 workers or more, a profile whose picker draws first (`random`, `round-robin`, `passthrough`, power of two, `best` with a sample) has only the drawn workers' records written.
   A profile whose picker draws two workers and compares them draws so from 8 workers on where every profile of the document is of that kind and its filters are one test of a worker's record; beside a profile of any other kind it draws so from 16, and under `power-of-two` a list that holds the ranks of a data-parallel engine is decided over its engines at any size.
   Under 16 it draws only where no filter refuses a worker: the request names no worker tried or excluded, is held to no places and stands under no veto of its host, and every worker of the list publishes its routing state available; a request with a session key is not drawn under 16, and neither is a list that holds the ranks of a data-parallel engine.
   Every other decision under 16 has every record written and is the whole pass's.
   The two workers such a draw hands out are the two the whole pass hands out for that seed, in that order; a worker whose state moved since the list said so ends the draw at once where the draw asks about it, and the whole pass decides as if nothing had been drawn.

   When both sides use power of two, each compares at most two candidates and writes a record for each place it tries.
   A pair whose two sides pick under `random` or `passthrough` is drawn so too, from 8 workers a side, under a binding whose own pair rests (nothing its decision runs reads a count a worker object holds): the prefill side's one record and the decode side's four at most are written, with no read of a worker object.

   A drawn pair asks the host's gate only for the places it tries, once per place.
   With no refusals at the gates or in the sets, the targets and trace match the whole pass for that seed.
   Without a set, a draw can miss a refusal and pick a different pair from the whole pass.
   The trace counts every prefill unless the prefill draw excludes a place or retries.

   From 16 places a side, a pick of two draws again past a drawn place its filters refuse, up to eight refused draws a side.
   Under 16, and under `random` or `passthrough`, the first refused place leaves the pair to the whole pass.

   Only an eligible power-of-two pair borrows refusal views from the worker snapshot (`PairAdmission::refused_places`).
   Each view must match its list in size and order.
   Prefills use theirs only with `has-capacity`, decodes only with `has-room`.
   Each side draws among the places left open and still checks each drawn place at the gate.

   An exact view matches the whole pass when every other filter keeps every open place and the draw needs no retries.
   A hint with one open place draws that place alone if its filters keep it.
   An all-open or all-refused view uses live draws by position.
   With half the decodes full, or all but one, such a pick adds under 1 microsecond to a pair with every place open.

   Prefills draw from the request seed and decodes from a stream seeded by its first value.
   A lost rank shrinks the next draw's range.
   With a view, a place that fails a filter spends the refusal budget once across hinted and live draws.
   Live draws use the remaining budget when the view reports zero open ranks or eight draws hit missing ranks or previously refused places.
   A live draw that repeats a refused place draws a fresh rank among the untried places.
   After a retry, ties use the side's stream past the draws.

   If the draws give up, the whole pass reuses the gate answers and checks the remaining places.
   After a filter rejects a place or a draw loses a rank, that pass masks the seed so spent values cannot bias the pick.
   The trace keeps the original seed.

   A drawn pair of either kind asks both lists again behind its draws, whose host's answers take their own time: a worker that turned not available meanwhile leaves the pair to the whole pass.
   A pair is drawn so only where each list holds 8 workers or more, in any document (a pair's pick of two keeps that floor beside a profile of another kind, where a single request's draws from 16), and no ranks of a data-parallel engine, and every worker of both lists publishes its routing state available; where the request states nothing beside its two lists (no session key, no worker tried or excluded, no place, no held decode, no veto of its host); where each side holds one partner class and the draws do not give up behind a place the host's admission refuses; and where the document names no shadow and reads neither signal cells nor affinity.
   Every other pair has every record of both lists written.

   If a draw fails after either side's gate filter rejects a place, the prefill list uses the whole pass for a tenth of a second.
   Losing a rank alone or discarding a completed pick after availability changes leaves later draws enabled.

   A request whose session key holds no pin is decided on a draw too, where its sessions rule leaves a new key to a profile whose picker takes turns and whose filters are one test of a worker's record.
   The worker the list's counter points at has its record written first, with no turn taken.
   Where the filters keep that worker, the workers the draw then takes have theirs written, and so has a worker that another request claimed for the key meanwhile.
   Where they refuse it, or the worker the draw's own turn lands on, every worker's record is written (decision 15).
   For a request held to places no worker is drawn first.
   Where its profile is one that draws and its filters are one test of a worker's record, over a list of 16 workers or more, and its places are a third of the list or fewer, the records of the workers at its places are written and no other worker is read: every stage of such a profile reads one record at a time, and the pass opens with the places.
   They are written over the records the thread wrote for its last decision that read the whole list, so the first such decision of a thread, and the first behind a new snapshot of load reports, writes every worker's record.
   The decision's look at the list reads the records at the places alone.
   Where a hard filter refuses every place, its rule asks whether a worker at a place is over its thresholds or doubted.
   A worker at no place opens no pass of that rule.
   A host's own filter is handed the whole list, so a profile that holds one has every record written.
   A record written on its own costs about twice a record of the whole write, so a request held to more of its list is written whole.
   For every other request held to places every worker's record is written.
   Under a binding that names a shadow every worker's record is written, for the two decisions.

8. **Filters.**
   Each filter removes records.
   If a filter leaves nothing, the binding's rule for a list wholly over its thresholds may still pick among the workers the overload filter removed.
   Next the rule may pick among the workers their liveness flag keeps out, whether or not the binding sheds.
   A binding that sheds keeps the overload filter in that pick, unless the host lifted the overload veto for the request.
   The rule lifts nothing harder: a veto the host holds (`Constraints::held`), an open breaker, a worker that is not ready or is draining.
   Otherwise the decision is a refusal that names the filter: `Saturated` for the overload filter, `NoEndpoints` for any other.
   An encode request's encoders enter a rule of their own.
   Where the overload filter leaves none of them, the refusal is `Saturated` under a binding that sheds, and a gateway answers its client by its own lines behind it (section 9.2).
   Under one that steers the encode pass reads the encoders once more with the overload veto lifted, and places the items among them.
   An encoder that is open under the veto keeps it standing for every other.
   So classic may still send an item to an encoder over its thresholds where the engine does not.
   That is beside an open encoder that serves no pair classic can place (section 9.2).

   Under `single`, a ring with `session_key_keeps_overloaded_owner: true` keeps a session on its overloaded owner even beside free workers.
   The binding must steer and every eligible worker must be a single worker.
   A sessions rule adds conditions of its own.
   Over workers of another role the veto stands, and the key passes on to the next worker its ring reaches.

9. **Scorers and the picker.**
   Each scorer scores the survivors.
   The scores are combined by the document's weights.
   The picker orders up to four targets.
   No target is a refusal, `PolicyDeclined`, naming the picker.
   A scorer that writes fixed levels and whose weight outweighs every stage behind it is a rank: the workers at its top level come ahead of every other worker.
   Where every worker holds a current load report and the picker takes the best score, a decision may ask the stages behind a rank of the workers at its top level alone, while those are at most half of the survivors and each of those stages orders a part of the workers as it orders them among all.
   A decision that reads every worker of a list of 16 or more does so where they are four or more.
   The first decision of the one call (`InProcess::place`) for a single request does so where they are one or more, at any size of the list, and names them as its targets: one to four workers, and none behind them.
   One worker at the top level is that decision: no stage behind the rank is asked of it, and no picker.
   That call reads its first decision's first target alone: it sends to that worker, or gives the decision up and decides again.
   So under `cache_aware` a prompt's one holder under its spill gate is that decision's one target.
   Every other decision is named up to four: a later decision of the call, a request that states a rule of its route, a request its binding's canary decides, a document that names a shadow, keeps a sample of its decisions or holds a stage that takes a lease's issue, and every other entry of the engine.
   Four things follow, for that first decision alone:

   - Where the call can send to none of that decision's targets, it pays one decision more, and one lease given up where the document issues one.
     A first decision that named fewer than four workers is none of the call's three decisions, as a ring's first worker named alone is none (step 5): three follow it, so the call reaches no fewer workers, and fifteen at most.

   - The stages behind the rank order two workers or more in front among themselves.
     Two holders whose waits meet in one score beside the whole list's are ordered by their waits, where a decision over every worker draws between them.

   - A stage that says it orders a part of the workers (`Scorer::front_wise`) is not asked where one worker stands at the top level.
     A host's own stage gives up two words there: its tie band, under which a draw among the workers inside the band could follow, and its word that it must be asked of every worker, under which four targets came with the same first.
     The stock load stage says neither of one worker that holds a current report.

   - Where every worker's expected wait lies within one microsecond, not all are equal and a prompt's one holder waits the longest, that decision names the holder.
     Every other decision draws there between the holder and the workers of the shortest wait.
     Classic's `cache_aware` names the holder (`select_final_from_affinity` in `model_gateway/src/policies/cache_aware.rs`).

10. **The lease.**
    If the decision is a pick that has a lease (section 6), the engine issues it and tells the stages, unless a sessions rule keeps the pick from them.

11. The answer is the decision with its lease.

**A retry** names the workers it tried and takes the full path, but for the two below that a set's turn or one pick answers.
How its tried workers are widened:

- Where its list holds several workers of one engine, the ranks of a data-parallel engine, the engine over worker lists names every worker of a tried worker's engine as tried before the key's pin is read and the filters run.
  So `not-tried` passes the whole engine over while another worker is left, and hands it again where none is.

- A tried worker the list no longer holds names itself alone: the list does not say which engine it was a rank of.

- A pair's retry is widened the same way, each of its two lists by its own engines, and an encode request's over its three.

Under a document whose every profile is the built-in `round-robin` alone, a single request's retry is asked no draw.
Over a list whose every worker is available, no record is written and no worker is read for it.
The workers it has not tried take their own rotation's turn, read off the list's fixed rows.
Over any other list of 16 workers or more, every record is written at once and the full path decides.
The answer is the full path's either way, to its targets and its trace.

The one call for a request (`InProcess::place`) picks one more retry with no request built, on its first ask.
It does so where no stage, count of sends or session table takes a lease's events and no sample is kept.
That is a retry that is plain but for its attempt, the workers it tried, its route's rule and a hard demand that every worker of its list meets.
Its place is one that a pick decides for every request, under the built-in `passthrough`, `random` or `best`.
The pick is the picker's own rule over the list (step 1's table), held off the workers tried where the profile lists `not-tried`.
`passthrough` so takes the first eligible worker that the retry did not try, and a draw is uniform over those workers.
The pick is made among the workers the route's rule takes.
The rule is asked of each worker the pick lands on that is eligible and that the retry did not try, and of the pick once more.
It is asked there of four workers at the most, as many as a decision names targets.
Where it refuses all four, the pick names nobody: the rule is asked of the whole list only behind a decision, as before.
A rule that refuses the pick at that second call sends the retry on as a first attempt whose pick it refuses.
Under `passthrough` the rule is then asked on of the workers behind the pick, a walk that leaves no worker out.
So a retry that states a rule is picked there only where each worker it tried stands ahead of the pick.
No road then hands a retry a worker it tried while another can be sent to.
Where the pick names nobody, the retry takes the full path, which hands a tried worker again where no other is left.
A retry that names a worker it tried, over a list of ranks and under a profile that lists `not-tried`, takes the full path too.
So does one under a host's own picker or beside a scorer.
So does one whose demand a worker of its list fails: the full path holds it to the workers that meet the demand.

Every other retry is decided as a first attempt is, by the full path where its draw keeps nobody.
That is a retry under a document that holds a profile of another kind, and one under 16 workers over a list where a worker is not available.
A retry held to places takes the full path.
So does one whose host excludes a worker or states a veto, and one over a list of ranks.
A `round-robin` profile that holds a scorer, or lists no `not-tried`, is of another kind too.

A decision that panics is caught, counted and answered as refused.
It never takes the host down.
A stage that panics at a word of a lease, its issue among them, or at a change of membership is held and counted apart: the request keeps its decision and its lease, and a registration, a removal or an apply goes on.
A gateway shows both counts and the count of its upkeep's panics at each scrape of its metrics endpoint, as the series `smg_policy_faults_total` by `kind`: `decision`, `event` and `upkeep`.
A controller shows the same series on its metrics page, counted on its store's one engine, so a count outlasts the document it rose under.
Its `event` is a change of membership alone: a controller holds a stage's panic at a word of a lease under catches of its own, and counts it in series of its own ([the service's metrics](metrics.md#the-services-metrics) name them).
Where such a panic unwinds the decision that told the word, as at the issue of a single's or a pair's lease, the request is answered with no decision.

A request whose host hands no list (`WorkerLists::None`) is decided over no worker: it is shed with no endpoint under the stage `none`, and its trace names no profile.
A controller hands none for a model no worker serves, and for a gateway that dials no worker of the model's list.

What one decision writes:

- the thread's own buffer;

- on the short path under `round-robin`, over a list that holds a worker, one atomic add on the list's counter.
  Where no worker of the list is eligible, one step back, and the full path's own add where it draws the turn;

- one atomic add for the lease id of a pair, an encode request's pair too, or for each run of 64 ids a thread takes for single requests, where a pick has a lease (section 6).
  A thread takes a new run too where it issues a single request's lease under another document than its run was taken under, and the ids left of its old run name no lease;

- a session pin, where a sessions rule decides;

- the sample's ring, for a decision that is kept (decision 7);

- the record of sent prefixes, where a cache-affinity profile decides;

- once for each new load snapshot and list, the converted load reports, which allocates (pre-converted off the decision path for whole-list load profiles, with lazy fallback when a list has not been pre-converted yet).

On the short path a decision allocates only for what is kept for later decisions, among it:

- the calling thread's reference of the document in force, where the thread kept another document or none;

- a list's value, where the decision asks the list ahead of any task of the engine (section 5.2);

- the model's name, which a list's value keeps beside the profile one pick decides;

- the calling thread's list of the eligible workers, where the engine reads the list once (step 1);

- the sample's ring, at the first decision a document keeps (decision 7).

The one call (`InProcess::place`) allocates once more for the pick it places, where that pick is leased, on either path: the guard of its lease.
Its placement keeps the guard behind a pointer and frees it at the request's end (section 8.2).
A pick that owes its send under no lease (section 6) costs one allocation as well: the room behind the pointer of its placement's encoders keeps the send.

A draw converts its list only when it widens, and then only where it takes the list's claim, which it tries and never waits for.

### 5.7 One engine **[partly]**

Main has one engine, `InProcess`, behind the trait `DecisionEngine` (`engine/decision_engine.rs`).
It implements a second trait, `Decides`, for each maker that lends its lists (`LendsLists`): the two deciding entries stand there.
It decides over its host's worker objects, read in place.
It keeps no lease: the host hands the lease back with each event.
This document also calls it the kept engine, its name while a second engine stood beside it.

A second engine stood beside it: the store-backed engine, also called the old engine here.
It decided over records copied into the policy store and kept its leases there.
Its type is deleted, a step of stage 4 (section 16).
The store's copies of the worker data that only it read are deleted in the steps behind it (sections 10.2 and 10.3).
A controller decides a pair at its prefill, its decode call and an encode request that carries its items over worker lists too (decision 5).

The types the two engines shared stay where they were moved ahead of the deletion: `Request`, `DecideOutcome`, `DecisionRefused` and `DecodeRefused` in the trait's file, and `Said` (section 6) beside `Lease`.
`GatewayId` is still defined in the store.

### 5.8 What changes in the engine **[partly]**

- It honours what it once refused: an encode request's pair held to some workers of its two lists, and its encoders held to some of theirs (`EncodeLists::decide` decides the request among the places its host states for each of the three lists, section 5.4, which is built); an encode request's demands, its pair's kept a side at a time as a pair's are kept and its encoders' by the encode pass, in classic's order of refusals (section 5.4), which is built.

- The request fields that only the old engine's host fills leave with it.
  `model_fingerprint` has yet to go.
  Another, `session_counted`, stays, which is built: by it a host says that somebody counts a key's requests on each worker, and a sessions rule with a cap asks nothing more of it.
  Where that count stands on a worker object is the request's maker's to say (`RequestMaker::session_counted_under`, a provided method): under the key's text for a host whose own load guard counts, and under the session's number for a controller, which counts by the leases it holds (10.2).
  `Constraints::pins`, the session pins a host kept outside the engine, is removed with its trait `PinSource`: no host lent any.
  A session's worker outlives a document on the same engine object, which is built.
  The call that puts a later document in force there shares the engine's table with the new document's engine (`Engine::share_sessions`, section 5.1).
  A controller's store makes that call on its one engine object, so a session's worker outlives a document there too (section 10.2).

- The trait's method that the kept engine answers with a constant, `decide_encode_pair`, is built or removed.
  It is removed, and the guard's maker of that name with it, which is done: a host asks the engine's own entry with its three lists (`InProcess::decide_encode_at`) and holds the answer (`DecisionGuard::holding`).

- The record of sent prefixes leaves the single decision.
  Under a tree index that is built: no decision that is named its rows reads or writes it there, a request of a side's phase asked alone among them, but one whose prefix stage reads an accounting time, for a model whose index holds a block (section 4.5).
  The two trees a request is then decided in are the host's own, lent (section 4.5).
  It has left a side of a pair that walks the token tree its host lends, and a single decision handed its column whole that is decided inside one.
  The tree's match fills the column there.
  Such a single decision takes the tree for a request that carries no list of hashes: one that carries its list still reads the record by it.
  Every other side and every other such decision still read the record.
  Under a hash index it has left a request decided inside a placement map its host lends: that map names it alone, whatever the index holds.
  Another decision can still read it there.

`signal_cells` stays, and it is built for a single request: where the request's profile or its binding's shadow reads a named signal, the engine fills the field itself, whatever cells its caller put there: from the reports of the load snapshot the decision holds, and with none under no snapshot.
The cells are the list's own where the list holds the cells of the decision's snapshot.
Upkeep pre-converts these cells off the decision path ahead of publishing a new snapshot; where a list does not hold them yet, the decision converts the list's reports, ahead of a routing key's short answer too, and the decisions behind it read what it left.
A decision that is not the one to convert writes cells of its own and waits for nothing: another holds the list's claim, or the held rows outlast its snapshot.
A row that is one rank of a data-parallel worker reads its own rank's values.
A worker object that stands for several ranks reads one value a name: its ranks' values made one as the signal's `across_ranks` says, under the oldest sample among them.
The worker crate's report states each rank's own sample instant, so a rank that stopped reporting ends the worker's value at the signal's `max_age_ms`.
The report is read where it lists as many ranks as the object's registration states it stands for, its width with no rank of its own: a pushed report counts the rows it holds, so the object's word is what says a rank is still to report.
A report of several ranks is read of no other object, and a report that lists fewer ranks than it counts gives no value.
A report of one rank is read as the worker's whole, so the first record of an object of several ranks stands for it until a second rank's record.

A pair is lent them a side.
Where the prefill profile or the binding's prefill shadow reads a named signal, the prefill side reads its prefill list's cells, and the decode side reads its decode list's where the decode profile or the binding's decode shadow reads one.
Both are of the snapshot the decision holds, and a decode decided again reads those of its own call.
The pair's pools carry each side's cells (`PairPools::prefill_signal_cells`, `decode_signal_cells`), so the request is not copied.

An encode request decided over its three lists is lent them a side too.
The two sides of its pair are lent as a pair's first decision's.
Its encode side reads its encoder list's cells (`EncodePool::signal_cells`) where the encode profile of its pair's binding reads a named signal: that side runs under the binding the prefill lookup resolves to, whatever binding covers the encode phase first, and the engine's answer for an encode decision carries that profile's needs.
