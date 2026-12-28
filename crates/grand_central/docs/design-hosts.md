# Grand Central: the design for a host

Sections 8 and 12 of [the design](design.md), on a page of their own: sections 8 and 12 and their parts are below, and any other section number names a section that `design.md` holds or points to.

## 8. What a host does

This is the contract between the engine and the program that embeds it.
The gateway and a controller keep it differently on main.

- **At start.**
  The gateway takes steps 1 to 3 of section 8.1's start.
  It hands no lists yet (step 4).
  A controller takes step 3 alone: its holder lends each role's list with its cell (section 4.1).
  Its store builds one engine object at its start, with no hand-over but the index of cache events the controller lends it (section 4.6), and puts each document it applies in force on it (section 10.2).

- **For each request.**
  The gateway makes the one call of section 8.2 and keeps the placement.
  A controller states worker ids of its own and keeps no placement: it calls the entry that issues nothing and files its own record.

### 8.1 On main today

A host's start has these steps.

1. **It starts the engine with its own data, once.**
   The call is `InProcess::start(spec, WorkerData::of(registry, loads, cache_indexes))`.
   It builds the engine from the document and takes three things of the host:

   - its worker registry (the host implements `Members`, and the worker crate's registry is one);

   - its load monitor's channel;

   - its indexes of cache events (the host implements `CacheIndexes` and `CacheIndex`).
     The same hand-over also lends the host's two trees, where it keeps them (`CacheIndexes::token_tree`, `CacheIndexes::string_tree`), and under a hash index its placement map (`CacheIndexes::placement_map`).

   A host with no load monitor or no index says `None`.
   The call returns the engine, which lives as long as the process, and the engine's own task.
2. **It spawns that task, once,** on a runtime of its choice, which needs its timer on.
   The task does six things:

   - it runs the upkeep once a second;

   - it keeps the newest load snapshot at hand;

   - it follows the registry and tells the policies a worker that joined or was removed (the table below);

   - it tells each new load report to the policies that keep them;

   - it fills the cells of the lists the host handed, ahead of their requests;

   - it wakes orders owed a deferred pass after a starved promotion or a filing pass that emptied its queue.

3. **It keeps an empty cell beside each published worker list**: a `ListCell` in its value of a membership generation.
   The cell is lent with the list as a `LentList`, with `facts` where the host knows a fact of its workers that their objects do not hold.
   `PublishedList` keeps the three as one value (section 5.2).

   - A list the host never publishes again is lent with a cell of the call's own where the host puts documents in force (section 5.2, the last point).

4. **It hands its worker lists by model, once**: `engine.set_lists(lists)`, beside the start, which does not take them yet.
   The host implements `ModelLists` over its registry.
   The engine's task fills a list's cell after the registry's event of the membership change.
   A later call is ignored.
   Where the host also answers the optional `ModelLists::role_lists_of`, the task's upkeep asks for the next list of a regular single-role admission pool whose list expired.
   So the host hands them ahead of its first request.

5. **It hands its load monitor's channel again where it builds another monitor**: `engine.set_loads(channel)`.
   The engine keeps the channel under any document, and its task keeps the channel's newest snapshot under any document.
   Where the document reads no load report and no named signal, and none of its policies keeps a report, nothing reads that snapshot.
   A later document that reads load reports finds the last report at hand from its first decision.

6. **It puts a later document in force on the running engine**: `engine.apply(spec)`, refused where the document's generation is not above the standing one.
   The next decision runs under it, and a decision under way ends under the one it began under.
   The session table and the record of sent prompts stand, and so do the policies of a profile whose name and text did not change, under the rules of section 5.1.
   The policies built new are told the workers that stand before the call returns.

A caller that builds its engine with `InProcess::new(spec)`, as the crate's own cases and bench do over lists made by hand, makes each hand-over itself:

- `engine.set_registry(registry)`.
  With no registry the caller says `engine.forget(address)` when a worker is removed and `engine.joined(address)` when one joins.
  It says a removal and a registration at one address in that order.

- `engine.affinity().set_indexes(indexes)`.

- `engine.set_loads(channel)`.

- It spawns `engine.run()`.

A host makes none of these calls but `engine.set_loads`, where it builds another load monitor.

The table says what the engine's task tells the policies at each event of the registry.
The task names a worker by the id the host states of it (`Members::facts_of`), which is the id the host's lists name it by.
A worker whose host states none is named by the fingerprint of its address.

| The registry's event | The policies are told |
|---|---|
| `Registered` | a join |
| `Removed` | a leave, under the id told at the worker's join |
| `Replaced` | nothing where the host states the same id of the new object and that object serves every model of the old one; the models it left where it serves one of them no more; a leave of the old id and a join of the new one where the host states another id; nothing of an object the task does not hold |
| `StatusChanged` | nothing: a decision reads a worker's status on its object |

Three cases need more words:

- **Two workers at one address.**
  A worker removed and another registered at its address come as a `Removed` and a `Registered`: a leave and then a join.
  Where the registration is heard first, the worker is read as its id's next life: a leave and a join of the id, and the removal then tells no leave of the id.
  A model the removed worker alone named is told left.
  A worker of the two that its host gives another id leaves the first in the same way, and joins the other.
  That holds under the registry's own id of a worker too: a removal tells a leave only of the worker the task holds.
  While the task holds two workers under one id, a replacement of one tells a model left only where the other named no such model when the task took it.

- **A reader that falls behind.**
  The events are a broadcast that drops its oldest for a reader that falls behind.
  The task then reads the registry whole, tells what changed, and last tells the ids that stand.
  So a stage keeps nothing of a worker whose whole life the channel dropped.
  Where the read finds a worker replaced under the id it held, with its state kept, it tells the models the id left, ahead of the ids that stand.
  It judges them by the models the worker named where the task took it.
  The task does the same behind a channel that closed.

- **A host that states ids.**
  The task reads the registry whole in the same way at its next upkeep behind every registration, replacement and removal of a host known to state ids, from the first ask it answers with one.
  Such a host may have stated an id of a worker and taken it back ahead of the event.

The session table is told nothing: a pin on a worker that is gone stands until the session's idle time or two other workers end it.

For each request a host implements a small trait and calls the engine.
A controller does so for each frame it decides.
The gateway makes the one call of section 8.2, and the crate implements the trait for that call.
A host writes `model` and `make`; every other method has a default body.
A host of `InProcess` lends its worker lists by a second trait, `LendsLists`, whose one method lends none by default:

```rust
// engine/decision_engine.rs
pub trait RequestMaker {
    fn model(&self) -> &str;                          // the request's model
    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w>; // builds the request
    fn shadow_ring<'w>(&'w self, spec: &'w AppliedSpec, shadow: u16) -> Option<(&'w dyn LentRing, &'w [u64])>; // the ring it lends its binding's shadow profile and its places on it, by that profile's own rule
    fn plain(&self) -> Option<Plain>;                 // what a plain request states, if it is plain
    fn states_session_key(&self, spec: &AppliedSpec) -> bool; // whether it states a value for its sessions rule's key, asked ahead of its making; `true` from a maker that does not say
    fn states_client_key(&self, spec: &AppliedSpec) -> bool; // whether it states a client's value, which a hash ring places it by where it states no session's key; `true` from a maker that does not say
    fn prompt_chars(&self) -> u32;                    // the length of its text in characters, asked for a plain request's lease
    fn prompt_bytes(&self) -> u32;                    // the same length in bytes
    fn request_id<'w>(&'w self, spec: &'w AppliedSpec) -> &'w [u8]; // the request's id, asked under a document that keeps a sample, for a plain request one pick decided
    fn explain_id(&self) -> &[u8];                    // its host's name for a request that states no id of its own: a kept decision is found by it
    fn session_counted_under(&self) -> SessionCountedUnder; // where a worker object counts its session key's requests
    fn loads(&self) -> Option<&Arc<LoadSnapshot>>;    // a request's snapshot of the host's own; without one the engine reads its own
    fn token_key(&self, page: usize) -> Option<TokenKey<'_>>; // the prompt's entry in the host's token tree or placement map, where the host lends one
    fn prefill_token_key(&self, page: usize) -> Option<TokenKey<'_>>; // the prompt's prefill-side token tree entry and prefill predictor override when it differs from `token_key`
    fn event_seed(&self) -> u64;                      // the token-block event seed used to hash `prefill_token_key` in the prefill predictor (`HashSeeds::PLAIN.event` by default)
    fn text_key(&self) -> Option<TextKey<'_>>;        // the entry of a prompt the host holds as text in its string tree, where the host lends one
    fn sends_to(&self, target: &Target) -> bool;      // whether its caller sends to this target of a pick: the prompt is stored for the first such
    fn sends_to_encoder(&self, position: u32) -> bool; // whether its caller sends to this encoder of an encode request's pick: the prompt is stored for no target behind one it does not
}

// engine/in_process.rs
pub trait LendsLists: RequestMaker {
    fn workers(&self) -> WorkerLists<'_>;             // the worker list, a pair's two lists, or an encode request's three
}

pub enum WorkerLists<'a> {
    None,
    Single(LentList<'a>),    // one list, for a single request or one that stands alone, lent with its cell
    Pair(PairLists<'a>),     // a pair's prefill list and decode list
    Encode(EncodeLists<'a>), // an encode request's three lists: its pair's two and its encoders
}

// engine/decision_engine.rs
pub enum Decided {
    Alone(AlonePick),           // a position in the list; nothing is owed to the engine afterwards
    Whole(DecideOutcome, bool), // a full decision with its lease
}
```

A host that calls the engine through this trait alone has more to do itself.
Among its duties:

- derive the routing key by the document's rule and hash the prompt into blocks, inside `make`;

- try the targets in order, checking each worker's health again;

- keep the decision's lease and report each event;

- turn a refusal into a status.

That is too much.
The gateway's earlier integration needed a module of its own of 19 files and 13,856 lines (tests included) for it, and a branch in every route.
For a single request, a pair and an encode request, `place` of section 8.2 now derives the key, hashes the prompt where a decision reads its hashes, and tries the targets, and its `Placement` keeps the lease.
The host still says the two events and turns a refusal into a status.

**A lent hash ring.**
A host that keeps a hash ring of a model's workers can lend it with a request.
The request's facts carry the ring, behind one trait (`LentRing`), and where the request stands on it (`RequestFacts::ring`, `RequestFacts::ring_positions`).

There is a trap for the lender: classic asks its ring for two different texts.

| Policy | What classic asks its ring for |
|---|---|
| `prefix_hash` | the sixteen hex digits of the hash of the bytes a request is placed by, also where those bytes are a routing key's (`ring_key` and `find_worker_with_load_balance` in `model_gateway/src/policies/prefix_hash.rs`) |
| `consistent_hashing` | the routing key's own text (`find_by_consistent_hash` in `model_gateway/src/policies/consistent_hashing.rs`) |

A lender that states a request's place from the wrong text sends routing keys to other workers than classic does, and no test in the crate sees it.

The trait keeps the two questions apart: `position` answers for a key's own text, `head_position` for a head of the request, each by the lender's own recipe.

A caller of the one call states the ring alone (`PlaceRequest::ring`).
The engine reads where the routing value stands on it with the request's keys, under a profile whose ring stage places a value by its own text.
Under `prefix_hash` the engine cuts the request into the heads classic cuts it into and asks the ring where each stands (`LentRing::head_position`): the routing value where a header handed the request one, else the prompt's heads.
Where a document names the request's own id as a source, the value it hands is no head: it names the session alone, as classic hashes a header's key and never the id's.
A ring whose lender places no head answers nothing: such a request is lent no ring, the lender is asked about no further head, and the stage's own ring places the request.
A request that has no head states no place and is lent no ring either.
The stage's own ring keys a request by its block hashes.
A request that states a place on the lent ring is keyed by none, so the one call hashes no block of it: a single request, under a document where no other stage reads the hashes or what the workers hold of a request, and no binding names a shadow.
A pair under such a document carries no block either, where each of its sides states a place.
A side that states none is keyed by its blocks on its stage's own ring, so that pair is hashed.
The items of an encode request are placed on that one ring too, each by its own text, where the encode profile's ring stage reads it.

Under a document no stage of which declares a request's hashes, and none of which reads what the workers hold of it, the one call makes no value of them.
It writes the prompt's sizes into the request's facts and looks up no model's block size: such a request states a block size of `0`, which reads the view's.

A pair is lent the one ring for its two lists, and where its two sides read it by one word, one list of places is both sides'.
Where they read it by two forms, or cut a prompt at two depths, each side is stated what a single request of its own profile is stated: the request's facts carry the decode side's list beside the prefill side's (`RequestFacts::decode_ring_positions`), and each side's stage walks the lent ring from its own places, as each classic policy walks the model's ring from its own.
A side whose own profile reads the ring by two words is stated nothing, as a single request of that profile is, and its stage places by its own ring.

**One ring under a controller.**
A controller has no ring of a host's to be lent, so it lays that ring itself.
The wire contract spells the recipe, with answers a build can check itself against (`RequestFacts.ring_positions` in `policy_plugin.proto`).
A worker takes 150 points, each at the BLAKE3 position of the worker's registration key, a `#` and the point's number.
A gateway's frame states where its request's routing value stands on its own ring.
The controller walks its lay of that ring from there, over the workers of the request's model.
So a routing key keeps one worker in a gateway's own process and under its controller.
Under a plain ring's profile the frame states that one place.
Under `prefix_hash` it states where the prompt's heads stand, the deepest head's first and 64 at the most, or the one place of its routing key.
The controller reads the list under a profile of its own document that reads the ring by one word, and walks its lay from the first place.
Under a bounded-load rule it tries the places in their order.
So a prompt under `prefix_hash` keeps one worker in a gateway's own process and under its controller too.
A pair's frame states the one list for its two sides, and a decode asked again states it again.
A pair whose two sides read the ring by two words is stated two lists, and those cross in no frame.
A gateway and a controller that read two generations of a spec may hold two words for one request: the controller then reads the first place by its own.
A request that names its profile is decided under that profile's document, and its frame states the list of that document's word.
A request whose own binding places a routing value by its own text is the one exception: its frame then states that place alone, as a gateway of an older build does.
The controller's own ring places a prompt that is named to `prefix_hash` there.
The items of an encode request follow the same ring.
A key that carries its text is placed by that text on the controller's lay of the ring, where the encode profile is the plain ring.
A key stated as a hash states no place, and the encode stage's own ring places it.
The ring is a generation's: its first decision that reads the ring lays it, 150 hashes a worker.

### 8.2 The contract as designed **[partly]**

Section 14 says what of it is missing, under the host contract.

Everything in the list above that is the same for every host moves into the crate.
A host does three things.
The names below may change; the contract may not.

**1. At start, hand over what it already has, once.**

```rust
// engine/in_process/start.rs
let data = WorkerData::of(
    registry,                              // the worker registry: the engine's task follows its events
    Some(load_monitor.subscribe()),        // the load monitor's channel
    Some(kv_monitor),                      // the host's indexes of cache events
);
let (engine, task) = InProcess::start(spec, data);
engine.set_lists(lists);                   // the worker lists by model: the task fills their cells
runtime.spawn(task);                       // the engine's own background task
```

The start's call is built, and section 8.1 lists it step by step.
The engine lives as long as the process, so a placement holds a plain reference to it.

The start answers the task, and the host spawns it on a runtime of its choice: the start spawns nothing.
The call is marked `#[must_use]`, with the reason that the task does nothing until it is spawned.
So the compiler warns a caller that drops the whole answer.
It does not warn a caller that keeps the engine and drops the task.
That caller's engine keeps no load snapshot, runs no upkeep, skips deferred order wakes, tells no policy a load report and fills no cell ahead of a request.
By itself it tells the policies no worker either, with one exception: a later document put in force has the policies it builds new told the workers that stand (section 8.1, step 6).

The start takes no worker lists.
Each request gives its own.
The engine's task asks only the lists a host hands it beside the start, to fill their cells (the fifth job below) and to give admission pools their next lists at its upkeep.

The engine's background task does what a host did by hand.
Six of its jobs are built (`InProcess::run`), the six that section 8.1's step 2 lists:

1. the upkeep, once a second;

2. the newest load snapshot kept at hand, swapped when the monitor publishes one, so that a decision reads it without touching the channel;

3. a worker that joined or was removed told to the policies, read from the events of the registry the host hands at the start (section 8.1);

4. each new load report told to a policy that keeps a number of it;

5. a model's cells filled ahead of its requests, for a host that handed its lists;

6. deferred passes woken on the orders owed one after a starved promotion or a filing pass that emptied its queue (a controller's `Gateways::run` runs the same wake).

A host that builds another load monitor hands its channel again (`engine.set_loads`): a channel ends with its monitor.

The task's first upkeep runs at its first poll, where it reads the registry and takes the load channel.
So a host relies on both once the task has been polled once, not when the start returns.

The fourth job serves a policy that keeps a number of each worker's load report (`Lifecycle::keeps_loads`).
No stock policy keeps one: the job serves a policy a host registers.
At each load snapshot the task takes, it tells such a policy the reports that are new in it, for the workers it follows in the host's registry, and only then keeps the snapshot at hand.
A report is new where its sample instant is not the one the task told last of its worker.
The channel keeps one snapshot, so of two reports of one worker the task took no snapshot between, the earlier is told to no policy.
A told report states its named values too, one cell a signal the document declares and in the document's order.
It states them under a document in which a stage that keeps reports keeps a signal's column.
That stage reads its column's cell (`SignalColumn::told`) for the time of the call and copies out what it keeps.
A report that is not the whole of its worker object states none, as a list's cells hold none of it, and neither plugin view carries the values yet.

The fifth job fills a model's cells ahead of its requests, for a host that handed its lists (`InProcess::set_lists`).
The task asks the host for lists (`ModelLists::lists_of`):

- after an event of a registration, a replacement or a removal, for the lists of each model the event's worker serves;

- behind a whole read of the registry, for the lists of each model a standing worker serves.

It asks each handed list's value, which fills a cell that holds none, so the list's first request reads a filled cell.
Words that stand ready together are heard first, and each model is asked once behind the last of them.
The upkeep asks what is owed at that minute too, with words still standing.
Lists handed behind the task's first poll are owed at its next upkeep, every list that stands once.

The task asks at those moments alone, and it fills the lists that stand at its ask.
So six kinds of list are filled ahead only where a later ask of their model finds them, and by their first request otherwise:

- one a request asks ahead of the task;

- one published again ahead of the task's ask;

- one the registry publishes with no event (the worker crate's registry does so where a worker's model cards are refreshed);

- one of a model its word's worker no longer states;

- one lent under no model a worker serves;

- one the host builds behind the task's ask.

These faults are held and counted with the task's faults (`InProcess::upkeep_faults`), which an operator reads under [faults of the engine](metrics.md#faults-of-the-engine):

- a panic of the host's own code where a worker names its models, which costs that worker's fills and, where the worker was replaced under its id, its record of sent prefixes and the stages' word of the models it left;

- a list refused for its facts, which costs its own fill alone;

- a panic of the host's own code where it hands a model's lists, which costs the lists of that model not yet handed.

The policies are told the event all the same.

A host may also answer `ModelLists::role_lists_of`.
It is optional: its default answers `false`, and an admission's pool then takes its next list from a request alone.
A `false` lets the pool's workers go at that sweep, so it does not say "not now".
A host that answers `true` hands the lists that the model has for the role, and none where no worker serves it.
The model is named as requests are placed under it, not by another name that it goes by.
The upkeep asks it for a regular single-role pool whose list expired, so the pool counts the workers that stand within one sweep, with no request.
Until then the pool keeps the workers it had, with their counts and bookings.
It keeps them for one sweep more where a part of the answer is missing, or where a request staffed the pool since it was asked, and then no longer.
An answer can be older than a worker that a request staffed at the same address, so it takes an address only for a worker that is ready, from one that is not.
The engine keeps no list past the sweep, so the host lends the lists that it keeps published: one made for the call has expired before the sweep can take it.
The call is off the request path: it must not wait, and it holds no guard of the registry across `hand`.
A panic in it is held and counted with the same faults.

The host keeps one empty cell beside each worker list it publishes.
That is one field in the host's `Generation` type.
The engine fills the cell at the list's first ask: the task's where the host handed its lists (the fifth job above), and the first decision's otherwise.

The cell is built.
A request's `WorkerLists` name each list as a `LentList`, and the decision that needs a list asks its cell.
The start does not take the lists' trait yet.
A host hands its lists by `InProcess::set_lists`, and the field of the start's data comes with the change in which the gateway hands its own lists.

**2. For each request, one call.**

A nonzero `PlaceRequest::priority` supplies the requested number when the [priority header](policy-spec.md#tenants) has no listed value.
With a priority table, zero leaves the choice to the tenant's priority or the table's default when the header states none.

```rust
// engine/in_process/request.rs, place.rs and unplaced.rs, behind the feature `in-process`: built for a single request, a pair and an encode request
pub struct PlaceRequest<'a> {
    pub model: &'a str,
    pub lists: WorkerLists<'a>,       // one list, a pair's two lists with their pair classes, or an encode request's three
    pub prompt: Prompt<'a>,           // token ids or text, and the seeds of its cache partition
    pub headers: &'a dyn HeaderRead,  // the engine reads the headers the document names
    pub request_id: Option<&'a str>,
    pub explain_id: Option<&'a str>,  // its host's name for it: what a kept decision is found by where it states no id
    pub explain_id_header: Option<&'a str>,  // the header that holds that name: read under a document that keeps a sample
    pub issued_session: Option<&'a IssuedSession<'a>>, // what a host that issues session ids lends: asked for an id where the binding issues one
    pub tenant: Option<&'a str>,
    pub tenant_hash: u64,             // the tenant's fingerprint, from a host that hands no text of it: zero states none
    pub priority: i32,
    pub streaming: bool,
    pub max_output_tokens: u32,
    pub body_tokens: u32,             // the size of the request's whole body: an admission's limit of tokens charges it
    pub media: MediaCounts,
    pub demands: Demands,             // what the request needs of its worker
    pub encode: Option<EncodeItems<'a>>, // the items of an encode request
    pub attempt: u8,
    pub tried: &'a [WorkerId],        // workers earlier attempts used
    pub budget_micros: u32,           // time left for the decision
    pub asked_again: bool,            // the host asks the request again at one attempt: no limit is charged and no admission judges it
    pub decode_again: bool,           // the caller asks a pair's decode again behind its prefill
    pub counted_on_decode: bool,      // the caller counts the request on its first decode at that ask
    pub ring: Option<&'a dyn LentRing>, // the hash ring the caller keeps of the model's workers
    pub admits: Option<WorkerRule<'a>>, // the route's own rule, asked of the pick
    pub admits_kept: Option<&'a RuleCell>, // a cell lent beside that rule: the places it takes of a pair's two lists
    pub ticket: Option<Ticket>,       // the ticket the request waited on, where an admission held it and its turn came
}

pub type WorkerRule<'a> = &'a dyn Fn(&dyn Worker) -> bool;

impl InProcess {
    pub fn place<'a>(&'static self, request: &PlaceRequest<'a>) -> Result<Placement<'a>, Unplaced>;
}

pub struct Placement<'a> {               // built, see part 3
    pub worker: Arc<dyn Worker>,         // where the request goes
    pub decode: Option<Arc<dyn Worker>>, // a pair's decode worker
    pub encoders: Encoders,              // an encode request's encoders, one a placed key: one pointer wide
    pub routing_key: Option<&'a str>,    // the key the document derived, for the in-flight counters
    pub profile: &'static str,           // the label of the profile that picked, for the host's own counts
    pub decode_profile: Option<&'static str>, // a pair's decode side's profile, by its label
    pub overlap: Overlap,                // how much of the request the worker it goes to holds, of how much: leading blocks, or a lent tree's tokens or UTF-8 bytes
    // private: the lease, where the pick has one (section 6): an encode request's always
}

pub enum Unplaced {
    Shed { reason: ShedReason, emptied_by: &'static str, retry_after_secs: u16, side: Option<PairSide> },
    Queued,
    Held(Ticket), // an admission of this engine or of its controller holds the request: the host awaits the ticket's turn
    PrefillsFull, // the host's admission holds back every prefill of a pair that has an open partner: the host waits for room
    NoWorkers,
    Refused(DecisionRefused),
}

impl Unplaced {
    pub fn refusal(&self) -> Option<Refusal>;   // built: a typed refusal: a limit's, a full hold's, or that of the admission step a shutdown closed
    pub fn declined(&self) -> Option<Declined>; // built: a decline by name, read once for a host; `None` for a shed that `refusal` reads
}

pub enum Declined {
    Unbound,          // the spec in force binds no plan of the request's kind for its model: no retry changes it
    Profile,          // the request names a profile its binding cannot take: the request's own fault
    By(&'static str), // any other decline: the name the engine declined the request under
}
```

Inside `place` the crate derives the routing key, hashes the prompt where a decision reads its hashes, decides, and tries the targets best first: health and circuit breaker are read again, and the route's rule is asked of the picked worker.
A place that one pick decided is handed on the pick's own read of its worker (section 5.6).
Where that pick holds a lease, the call tries its one target, and a request that states no rule has the worker read no second time.
If none holds, it decides again over what is left.
The host sees a worker or a reason.

The crate reads a request's headers by the names the document writes: its key sources, the header a request names its worker by, and its view's list.
Each name is parsed once, where the document is applied, and the request's reader is asked by the parsed name (`HeaderRead::header_by`).
An HTTP server's map of headers answers by it and parses no name at a request.
A reader that provides `header` alone is asked by the name's text, as the document writes it.
The header a routing key came from is read once a request: where the view lists it, the key's own text states that header to a stage.
Where `strip_lineage` took a turn or retry suffix off the key, the header is read for the view.

Built so far, for a single request, a pair over its two lists and an encode request over its three: the key, the hashes, the decision, and its targets tried best first by health, circuit breaker and the route's rule.
Where none holds, a lease the pick was issued is given up at once and the decision is made again, told to leave out the workers that could not be sent to, three decisions a call at most, and one more behind a first decision of the call's own first ask that named fewer than four workers: its ring's first, those a rank left in front, or every worker a list of fewer than four has; then the request has no worker (`NoWorkers`).
A single request's first decision may name fewer than four targets, down to one (section 5.6, step 9).

A pair's target holds where both its workers can be sent to.

A profile's `not-tried` filter leaves those workers out while another worker remains, and a profile that lists no such filter decides over the whole list again, or over the workers the rule takes once a call is held to them.
Of a pair's target they are the sides that could not be sent to: a side that held stays a candidate.
Where a target's prefill alone could not be sent to, the call's next decision keeps that target's decode under a picker that takes turns: the request takes one turn of the decode list.
The decode is kept for the same decode profile and partner classes, while the decode profile's filters keep it.
Where the key's claim finds a worker standing for it at its cap, the kept decode or another, the decode is placed again, with a turn of its own.
Where every target lost its decode alone, the call's next decision keeps that prefill under a picker that takes turns: the request takes one turn of the prefill list.
The prefill is kept for the same prefill profile, open classes and stated places, while the prefill profile's filters keep it.
A worker the rule refuses is left out like one that is not ready.

Behind the first decision of a single request or of a pair none of whose targets holds, whether the rule refused them or they were not ready, a rule the request states is asked of every worker of the list once, ready or not, and the later decisions are held to the workers it takes.
A single request that was held ahead of its first decision (a picker that takes turns or a scorer that orders by its rows, section 5.6) keeps those workers, and its rule is not asked of the list a second time.
Under the crate's own `passthrough` a single request whose pick the rule refused takes no later decision where the rule takes an eligible worker behind the pick: the rule is asked on of the list in its order, and that worker is the request's place (section 5.6).
Where the rule takes none there, its answers are the hold, and the call decides again as above.
A pair's rule is asked of each of its two lists, among the places its host states for that side, and its later decisions are held to the workers it takes on each.
For a pair's own request that states a hard demand it is asked among the workers that meet the demand: its decisions are handed no other.

A pair's first decision that sheds the request as saturated has the rule asked the same way.
It judged the overload over the whole lists, and the next decision judges it over the workers the rule takes.
So has a pair's first decision that sheds the request with no endpoint for a side of the pair.

So has one that says the wait for room on the prefill side, for a pair that names no worker.
So has one for a pair that names its decode alone where no prefill the rule takes opens the pair: its number is not read.
The next decision says the wait again where the rule's prefills stand at their limit.
An encode request's first decision has the rule asked in each of those cases too, where it answers for its pair, with an item and with none.

A pair or an encode request that was held ahead of its first decision to the workers its rule takes of both lists (a picker that takes turns or a scorer that orders a side by its rows, section 5.6) keeps that decision's shed and its wait.
The decision judged the rule's workers alone, so the rule is asked no second time and no decision more is made.

Workers that stand in the whole lists and that the rule refuses keep the pair's default from the workers the rule takes.
Among those alone the default crosses a liveness doubt.

Where no prefill of the lists pairs with a decode, such a shed answers the call as it is, with its stage and its side.
The rule is not asked behind it: no rule changes that.
The gateway's own selection answers a list with no worker, and lists where nothing pairs, whatever its filter takes (`pair_pass` in `model_gateway/src/routers/common/placement.rs`: its tests of the lists whole).

An encode request that states a hard demand keeps its first shed with no endpoint the same way, with its stage and its side.
Its decision was handed a part of each list, the workers that meet the demand.
The rule is asked behind such a request's shed as saturated alone.
A pair's own request that states a hard demand is held as one that states none: its decision asked its question among the workers that meet the demand.

So the rule's one worker of a long list is found, one over its overload thresholds is answered by the binding's rule for a list wholly over them, and one an earlier attempt tried is handed again where no other is left.
A request whose rule takes no worker of a list is shed with no endpoint under `admits`, but for four cases of a pair and of an encode request's pair.
A pair held to its named prefill alone is shed under `target-worker` there instead, on that list's side, as said below.

The first of the four stands behind a first decision that shed the request with no endpoint.
That shed is the answer, under the stage that decision names and with no side, but where the fourth case answers in its place.
That decision judged the lists it was handed, as the gateway's own selection judges every worker of a list on its wire where its filter takes none of them.
The rule's lists are the caller's to judge a role by.

The second and the third stand behind a first decision that shed the request as saturated and said the list it shed over.
They hold for a request held to no part of a list.
Its host states no places of the prefills or the decodes, and it is no encode request that states a hard demand.
They hold under a binding that sheds a list wholly over its thresholds, and in both that shed is the answer.

A prefill that pairs with no decode is no prefill of the rule's in either: the gateway's own selection holds no such prefill.
So a rule that takes only such prefills is answered as one that takes none, by the one test the call holds of the rule's prefills.
In the second the rule takes no prefill, and the decision shed over the prefills: the decodes are then not asked.

In the third the rule takes a prefill and no decode, and the decision said a list.
There the shed is the answer where one of the rule's prefills can take the request and the decision shed over the decodes, and where none can, one of them is ready and every ready one is over its thresholds.

A shed that stands names the side of the list the gateway's own selection judges there.
That is the decision's own side, but the prefill side where none of the rule's prefills can take the request, whichever list the decision said.

The fourth case stands where the rule takes a prefill and no decode, and no shed as saturated stands.
So it is behind a first decision that picked, shed the request with no endpoint or said the wait.
It is also behind a shed as saturated that does not stand.
The request is held to no part of a list, as in the second and the third.
One decision more is then held to the rule's prefills, with no decode lent.

Under a binding that sheds a list wholly over its thresholds, that decision may shed the request as saturated: that shed is the answer, for the prefill side.
It does where the rule's prefills that pair with a decode are so and none of them stands under the prefill side's hard filters, its limit set aside.
Under a side that lists no overload veto, one over its thresholds may stand, and the answer stays as it was.

Any other shed of that decision leaves the answer as it was.
So does a shed as saturated that an encode request's decision makes over its encoders, which it judges first.
A decision that panics there is answered as refused, as any is.
The gateway's own selection judges the rule's prefills first there (`pair_pass` in `model_gateway/src/routers/common/placement.rs`, where no prefill is eligible).

A pair's decision asks one question where its prefill side sheds, with no pair for its default and no prefill that waits on its admission limit alone.
The question is the gateway's own selection's: is the one list that selection judges wholly over its thresholds?
The list is every decode at the request's places, where a prefill at those places that pairs with a decode of the pool stands as it is, its limit aside.
A decode that pairs with no prefill is of that list too.
Else the list is those prefills.

Under a binding that sheds a list wholly over its thresholds the decision sheds the request as saturated exactly where that list is so, and says the list.
Under a binding that steers no such shed is saturated.
The count holds every worker that is ready with a closed breaker, one under a liveness doubt too.
Such a worker under its thresholds keeps its list from being wholly over them.
The count asks each row the health stage's own test, with no doubt on the row, and a row that passes it the overload veto's own test.

A picker that declines keeps its own reason.
Every other shed there has no endpoint, under the stage that left a pass nobody.
Where that stage is the overload veto, whose name stands for saturation, one rule names the shed.
The shed takes the name of the stage that refused a worker with room of the list judged.
That is `healthy` for a worker under a liveness doubt, and `partnered` for one that stands and pairs with nobody that stands.

Where two stages each refused such a worker, the first of them in the profile's order of filters names the shed.
Where no worker of the list has room, the first worker the count names is asked the same way, and a list that holds no worker names `partnered`.

The question is asked over whole lists, and for a pair's own request that states a hard demand among the workers that meet it.
The gateway's own selection judges those very workers, narrowed by its filter, where one of the list is on the request's wire (`admitted_pool` in `model_gateway/src/routers/common/placement.rs`).
An encode request's hard demand hands its pair's decision a part of each list, the workers that meet it.
Behind that part the decision asks no question.
Its shed keeps the name of the stage that left a pass nobody, the overload veto's too.

An encode request's pass hands the decision no part.
It runs for a request that states an item, or holds its decode to the ones that take images.
The workers it admits are each side's places: for an item the prefills an open encoder serves, and for such a decode the ones that take images.
The lists stay whole, and the decision asks its question as for a pair whose host states those places.
Section 8.2 says where that parts from the gateway's own selection.

Behind a part the decision says its list as it did before the question stood, where the overload veto ended the pass.
That is the decode list whole beside a prefill that stands, and else the prefills that pair, each where wholly over its thresholds.
The count is read there for that word alone, and names no shed.

Over whole lists and behind a part alike, a shed under the prefill side's admission limit says a wait for room.
A picker's decline aside, where the side's own run sheds the request, the decision names that limit for a prefill with an open partner that stands but for its limit.
It names it too where the pair's default takes a prefill at its limit, under a profile that lists the limit as a hard filter.

A rule the request states is asked before the call waits.
A pair that names a worker has it asked at its count, ahead of its first decision.
An encode request is asked as its pair is, with an item and with none.

Behind the pair's default and its question of saturation, where no prefill at the request's places stands but for its limit, the limit names no shed.
The prefill side's stage is read there with the limit set aside.
So the limit's place among the prefill side's filters changes no answer there, under filters whose word on a row does not turn on how often they are asked.

Under this rule the limit is set aside on the prefill side alone.
A decode side that lists the limit reads it in its own profile's order, where the pass over the partners names the shed.
That pass can end at the limit.

The places a host states for the prefills or the decodes hand the decision the workers at them, and it counts those.
So do the places of an encode request's pass: the prefills an open encoder serves for an item, and the decodes that take images for a decode held to them.
Places are judged as stated, with no fallback to the list whole.
A host that wants the gateway's own selection's filter, with its fallback, states it as the route's rule.

For a request whose host states such places the call acts on no word of the prefills or the decodes.
A shed made over the encoders stands for it as for any, ahead of that test.

Places of the encoders alone hold an encode request to no part of its pair's two lists, and nor does its encode pass.
Where the pass leaves a prefill or a decode out, the call acts on the decision's word of a list all the same.
The gateway's own selection judges the workers its filter takes there.
Where that filter takes none of a list it judges the list whole, which the call does not.

The gateway's own pair selection answers its overload shed in both cases, and over the lists as the decision counted them the shed stands in no case where that selection answers that it has no worker.
It judges one list: the prefills where no prefill the rule takes can take the request, and else the decodes.
It judges that list over the rule's workers of it, and whole where the rule takes none of it (`pair_pass` and `admitted_pool` in `model_gateway/src/routers/common/placement.rs`).

It reads a list's overload over the workers that are ready with a closed breaker, one under a liveness doubt too (`all_overloaded` in `model_gateway/src/routers/common/overload.rs`).
It holds no prefill that pairs with no decode (`PdPairIndex::build` in `model_gateway/src/routers/common/pair_index.rs`).
That selection sheds for overload under its shed option alone (`failure_from` in `model_gateway/src/routers/common/placement.rs`).
It narrows its lists by the route's filter ahead of every judgment of a worker (the `admitted` test of `pair_pass` there).

A call's later decision is given what the call has left of the request's budget, and a request with none left when a decision is due is shed under `budget`.
Where a call holds its request to its rule's workers ahead of the first decision, the budget is counted from that hold, and the first decision is given what is left.
The budget of a ruled request whose binding its own facts find is counted from ahead of those facts, whether or not a hold follows: stating them reads its headers by the host's reader, and under a match by its estimated uncached tokens it hashes the prompt and reads the list's index.
A panic while they are stated costs that request alone and is counted, as a panic in a decision is.
A pair's call and an encode request's count as a single request's does: one budget a call.
A pair's shed under `budget` names no side.

Where one decision more is held to the rule's prefills alone and no budget is left, it is not made: the call answers the rule's own shed.
A call's first decision may say the wait for a prefill's room.
Where none of its budget is left once its rule was asked, the call does not wait: it is shed under `budget` too.

One answer of a pair stands open there under rule 6.
In it the engine's answer is of another kind than the gateway's own selection's: a shed as saturated beside anything but its overload shed, or a shed with no endpoint beside anything but its answer that it has no worker.

- A part of a list.
  An encode request's hard demand hands its pair's decision the workers that meet the demand.
  The places a request's host states for the prefills or the decodes hand it the workers at them.

  Behind such a demand the decision asks no question.
  The call acts on no word of the prefills or the decodes for a request whose host states places of them, a word of a list that stayed whole too.
  An encode request's pass makes no part: the workers it admits are places of its pair's decision, and the call acts on that decision's word of a list.

  Where the rule takes no worker of a list the engine sheds a request held to a part with no endpoint.
  It does so under `admits` behind a first decision that picked or that shed it as saturated, as it did before a shed stood behind a rule.
  No decision more is held to the rule's prefills for such a request.
  So where no shed as saturated stands, one whose rule takes prefills wholly over their thresholds and no decode keeps that shed.
  The gateway's own selection answers its overload shed under a filter that takes those workers.

  Behind a first shed with no endpoint, a request whose host states places is shed under that shed's own stage.
  An encode request that states a hard demand keeps that shed with its side, whatever the rule takes.
  Where the rule takes only workers of a list that the demand left out, the decision held to them gives the demand's refusal for that list's side.

  The gateway's own selection states no places: it holds such a need in its filter and its wire.
  It judges the workers on the request's wire that its filter takes, and the wire's workers where its filter takes none.
  Where no worker of a list is on the wire it judges every worker of that list, with no filter (`admitted_pool` in `model_gateway/src/routers/common/placement.rs`).
  It sheds for overload where those are wholly over their thresholds.

  A pair's own request that states a hard demand is held to no part.
  Its decision asks its question among the workers that meet the demand, and its rule is asked among them.

  Where a prefill on the request's wire pairs with a decode on it, the engine's answer is of that selection's kind.
  A probe of 245,976 states of a pair pinned to a wire holds none of another kind there.
  That is so with a rule and with none, under pickers that keep no order and under ones that take turns.
  A request whose hard demand is no wire is answered by the same rule: the workers that meet the demand are its list.

  Behind an encode request's hard demand the decision's own shed parts from that judgment too.
  No count of the workers it is handed names its shed: the shed is saturated where the overload veto left a pass nobody, and else has no endpoint.
  That selection counts the list above, a wider one where no worker is on the wire.
  The two differ in kind where the stage's name and the count read otherwise.

  An encode request's pass ended its part.
  Its pair's decision is handed both lists whole and asks its question.
  The gateway's own selection judges such a request under its encode filter.
  That filter takes the workers an encoder it may use is fit for and, for an image need, the decodes that take images (`encode_selection_over` in `model_gateway/src/routers/grpc/common/stages/worker_selection.rs`).
  The pass admits the prefills an open encoder serves, for an item, and the decodes that take images, for a decode held to them.

  A probe of 415,800 states of a request with one item reads that selection's kind and its side in each, under a binding that sheds and under one that steers.
  So does a probe of 46,200 states of an item that needs a decode that takes images.
  Both probes hold one runtime, open encoders alone and no rule.

  Outside them two shapes stand open.
  In the first a decode is of a runtime that no encoder that selection may use is of.
  Its filter leaves that decode out, and it judges the decodes left.
  The lists the engine is handed say one state for the two fleets, so it judges that decode too.
  The kind of a shed can differ, and a request that selection places across a liveness doubt is placed nobody.

  A host that states that filter as its route's rule leaves the decode out of the engine's judgment too.
  The gateway's encode stage states it where the engine placed nobody under the route's three rules (section 9.2).
  A case of that stage holds a fleet of two runtimes.
  For a host that states no such rule the shape stays open.

  In the second the one prefill an open encoder serves pairs with no decode.
  The prefill that pairs hands to an encoder that is registered and not open.
  Where both are over their thresholds under a binding that sheds, the engine sheds with no endpoint under `partnered`, for the prefill side.
  That selection answers its overload shed there, for the prefill's role (`admitted_pool` in `model_gateway/src/routers/common/placement.rs`): read from its lines, not run.

  One refusal made behind a demand's cut differs too, where no prefill pairs with any decode.

  It is a request whose hard demand no prefill meets, over lists that both hold a worker.
  It is given the demand's refusal ahead of the pair's decision: no endpoint under the demand's stage, for the prefill side.

  The gateway's own selection tests its pools whole first there and refuses for the decode's role, with no compatible pair or no decode (`pair_pass` in `model_gateway/src/routers/common/placement.rs`).
  It holds a demand in its filter and its wire (`with_pd_pair_inputs` in `model_gateway/src/routers/grpc/common/stages/worker_selection.rs`).

  An encode request none of whose open encoders serves a prefill is refused there as that selection refuses.
  Where the pass makes no refusal of its own, the pairing is asked of the lists whole ahead of the pass's places, and the shed names the decode side.

  A hard demand parts the two further where no pair stands among the workers it leaves and one stands among those it left out.
  The engine refuses over what the demand left: the demand's refusal for a list it left nobody, and else the decision's own shed, saturated or with no endpoint.

  Behind a rule that a pair's own request states, that refusal names no side where the rule is asked behind it.
  The rule is asked among the workers the demand left and takes none of that list.
  A pair held ahead of its first decision, by a picker's turns or a scorer's word, keeps the side that refusal names.

  Over gRPC, where no prefill is on the request's wire, the gateway's own selection judges the prefills that pair, all of them and with no filter (`admitted_pool` in `model_gateway/src/routers/common/placement.rs`).
  It refuses for the prefill's role, by its overload shed where they are wholly over their thresholds.
  So the kind differs where one of the two sheds for overload and the other does not, and the side where the engine named the decodes or named none.

  A limit of a pair's own request stands among those states.
  A worker of each list is on the wire, no prefill on it pairs with a decode on it, and a pair stands among the workers off it.
  The engine answers with no endpoint under `partnered`, for the prefill side: no pair stands among the workers that meet the demand.

  In 211 states of the probe that selection sheds for overload there, for the prefill's role, and the engine shed as saturated before.
  They are 108 with no rule and 103 with one.
  Under pickers that take turns they are 212, 108 and 104.
  The two agreed there by the overload veto's name alone, before the decision asked its question behind a demand.

  Each is a defect with its cure owed.
  The answer's defect is cured where the call holds the rule's workers to the part and reads the word of a list that was whole.
  The defect of the shed behind an encode request's hard demand is cured where its decision judges the list that selection judges there.
  That of an encode request's two shapes is cured where the engine is told which workers that selection's encode filter leaves out.

  The refusal ends where the pairing of the lists whole is asked ahead of the demand's cut, and so does the limit of a pair's own request.
  The last ends where the engine judges the prefills a demand left out as that selection does.

**[built]** A single request can name its worker.

- **Where it is named.**
  The spec names a target source in `view.routing_key` (`KeySourceSpec::target`).
  Its header holds the number of the one worker the request goes to.
  The number holds a request only where the profile that decides it is the plain hash ring: a single request's own profile, and each side's of a pair.
  A binding's canary has sentences of its own on the spec's page, under a target entry.
  The `consistent_hashing` preset names `x-smg-target-worker`, the header classic reads.
  The gateway writes that source for the whole spec when `consistent_hashing` reads a request's key.

- **How the number counts.**
  The one call reads the header once, ahead of its decision.
  The number counts, from 0 and in the list's order, the workers that are available by the worker's own test and that the route's rule takes, as classic counts them (`select_pass` in `model_gateway/src/routers/common/placement.rs`; `target_among` in `model_gateway/src/policies/consistent_hashing.rs`).
  A worker that fails a hard demand of the request takes no number: classic counts over the pool it narrowed to a pinned request's wire (`Candidates::of` in `placement.rs`).

- **What the call does with it.**
  The call's one decision is held to the place of the worker the number reaches (`Constraints::places`), and the request goes to that worker or to none.
  A retry is a new call and counts again by the same tests: a worker an earlier attempt tried takes a number where it passes them, and is handed again where the number reaches it.

- **When the request is shed.**
  Where some worker of the list can be sent to, the request is shed with no endpoint, under `target-worker`, in each of these cases: the text is no number, the number reaches no worker, or the worker it reaches cannot take the request after all.

- **What it costs under a document that names none.**
  When the document is applied, the engine records whether the view names a target source.
  Under a document that names none, a request pays one test and reads no header for a target.

Where no worker of the list can be sent to, there is none to count.
Classic answers such a request by its default for workers that are all vetoed, as it answers any request, and lifts no veto for its routing value (`veto_fallback` in `placement.rs`; `routes_by_session_key` in `consistent_hashing.rs`).
The engine places it as a request that names no worker and carries no routing value, by the binding's rule for workers that are all vetoed.

**[built]** A pair can name its worker too, a side at a time.
Classic reads the header once a side, each side's policy over its own workers (`pair_pass` in `placement.rs`), and a side it holds is narrowed by no admission filter and by no retry (`strict_target`, `admission_prefilters`).
Both sides of a pair share the spec's target header.
A side uses its number where its profile reads the hash ring with no prefix (`Engine::names_worker_on`).

The call counts the prefill's number as classic counts its candidates: the prefills that can be sent to and have a partner that can, at the places the caller states for each side, and those with such a partner among their first partners alone where there is one.
A worker that fails a hard demand its side's role is held to takes no number on that side: classic narrows both pools of a pinned pair to its wire ahead of the count.
A place its host masks takes no number either, as one that fails its own test.
The mask (`PairLists::prefill_stalled`, `PairLists::decode_stalled`) states a veto the host's worker objects do not carry, and classic's carry every veto its count reads.

Where the decode's side is the ring's too, its number counts those partners of the prefill reached, and the pair's one decision is held to the two places (`PairLists::prefill_places`, `PairLists::decode_places`).
Where it is not, the decision is held to the prefill's place and the decode is its own profile's pick.

A named prefill at the admission limit is waited for (`Unplaced::PrefillsFull`) where the count reached its pair and the decision held to it says the wait.
Classic's selection tests the capacity of its prefill pick too, ahead of its decode.
A named decode with no free room is taken, because the `has-room` filter is soft (classic, `retain_decodes_with_a_room`).
A retry is handed the pair again.
A number that reaches no worker on a side sheds the pair under `target-worker` and names that side, as classic refuses for the role whose policy found no target.

A named pair that cannot be sent to after all is shed under `target-worker` too, and moves to no other worker.
Its side follows the order of classic's reads, the prefill's first.
The shed names the decode side where a pair of the call's last decision lost its decode alone.
It names the prefill side otherwise: a pair that lost both workers is no such pair.

Classic's hash policy reads the health of the worker at the named place once more at its pick.
One that is not healthy and eligible then is that policy's miss: the pair is declined for the prefill's role, and no decode is picked.
Behind the prefill's pick classic reads the pick's partners a second time.
It refuses for the decode's role where none is open, or where its number reaches none.

One such refusal follows the route's rule, for a pair held to its prefill alone.
Behind the call's first ask of it, where that sent to nobody, the route's rule is asked of the named prefill's place.
It is asked of the decodes where it takes that prefill.
It is asked so behind a first decision's shed that goes to the rule too.
A pair held on both sides is asked no second time, except its encode request behind an encoder alone that could not be sent to.

Where the rule takes no worker of a list, the call ends on the rule's refusal there, under `target-worker`, and names that list's side.
That is the prefill side where the rule refuses the named prefill, and the decode side where it takes that prefill and no decode.
No decode is asked behind a refused prefill, so a rule that refuses both names the prefill side.
It needs a rule that took the worker at the count and refuses it later in the same call.
An encode request that names its prefill is answered alike, with its item or without.

Classic asks such a rule at other reads than the engine's, and of every prefill it can pair.
So its answer there can differ: it can place the pair, or refuse for the other role.
Where the rule turns no more it can differ too: the engine's side is the rule's alone, and classic's role follows each worker's state and partners.

Behind a refused named prefill classic judges the prefills that are left.
It can place the pair on one of them, by its number or by its fallback over a veto.
Where one of them is open and none pairs with an open decode, it refuses for the decode's role, unless its fallback finds a pair.

Where no decode can be sent to, a decode over its thresholds alone counts as a partner, and the decode goes by load, as classic pairs such a pool.
Under a binding that sheds a pool over its thresholds on every worker, no decode counts so, as under classic's shedding.
Where no prefill is counted, the pair is placed as one that names no worker, and a pool its binding sheds is shed as for any pair.

A pair held to the two workers it names books its decode with its prefill under every document, as classic picks a decode once, with its prefill: a decode asked again behind the prefill is refused as one that never stood chosen (`DecodeRefused::NotChosen`).
Classic's side of every clause is `pair_pass`, and the cases name its lines (`place/tests/pair/named.rs`).

**[built]** Where the decode's side alone is the plain hash ring, the prefill is its own profile's pick, known inside a decision alone, and classic counts the decode's number behind that pick (`pair_pass`; its case `an_explicit_target_under_consistent_hashing_keeps_its_full_decode_partner` in `model_gateway/tests/unit/routers/common/placement/tests.rs`).

The call lends the places of the decodes that can be sent to, counted as a pair named on both sides counts them (a hard demand a decode is held to, a place its host masks), and states the number to each of its decisions (`Constraints::target_worker`).
A decision counts it among the partners at those places of the prefill it picks, its first partners where the pair is made among those, and its decode side keeps that one decode through every pass.
It books that decode with its prefill under every document, as a pair held on both sides does.
Under a binding that lists labels the decode side is cut to the decodes that carry them, and the number still counts the lent places: a decode it reaches outside the cut sheds the pair under `target-worker`.

A number that reaches no partner sheds the pair under `target-worker`, and so does a decode the decision cannot name: the partners of no other prefill are asked, as classic refuses there.
The pair's default for a pool its vetoes refuse reads no number, as classic's reads no header, and a decode pool all over its thresholds states none.

The call states none either where no prefill opens the pair: none that can be sent to, read as a pair named on both sides reads its prefills, has a partner among the decodes counted.
Classic reads no header there: it answers as for a pair that names no worker, and pairs by load a pool whose every worker is vetoed (`relaxed_pair`).
So does the engine, whose default pairs over the caller's own places.
A prefill over its thresholds alone opens the pair too where its profile weighs load itself and its binding steers, as classic lifts the veto for such a policy with its shedding off.

A decision that states a number beside no places of its decode side is declined under `target-worker`, a pair's and an encode request's alike.
A controller's served decision is lent the same decodes and stated the number its pair's frame carries (section 10.1).

Beside places, a hard demand that leaves a side of an encode request's pair nobody sheds it under the demand's stage, behind its encoders' own answers, whatever its number.
Over a list of the pair that holds no worker, the request is answered as its pair alone is: a number is declined there, as a pair's is.

**[built]** An encode request can name its worker too: the number names its pair's workers, on each side that reads it, and no encoder.
Classic takes such a request's pair by its pair selection, and picks an item's encoder under headers that hold the item's content hash alone (`assign_encode_workers` in `model_gateway/src/routers/grpc/common/stages/worker_selection.rs`).
A request that names no worker is placed as under any other document.
A bound request reads the spec's target header once where the view names one.

A request the encode pass is not laid for is its pair's alone: it states no item and holds its decode to no images.
Where it names a worker, it is answered as a pair that names that worker is, by the pair's own rule.
The pair's entry answers it: that entry's refusals apply, and it is observed as a pair's request is.

For any other request, where its prefill's side reads the number, the call counts the pair as it counts a pair's own, by the same lines.
Those are the one read of the header for its number, the sides that read it, the demands, the masks and the count.
A side is counted among the workers that meet its part of the hard demands.
The media's part is the encoders' where the request carries an item.
The call then asks as an encode request's call does, lent the three lists with the pair held to the places the number reached.

The count asks no encoder.
Classic's encode stage states which workers an encoder serves as the request's filter, and its pair selection counts the workers that filter takes (`eligible` in `worker_selection.rs`; `pair_pass`).
That filter also keeps the decodes that take images, for a request that holds its decode to them.
The engine's count asks the route's rule of each worker it counts, so a host states that rule for a request that names a worker.
The cases state it as the stage does, and name its lines (`place/tests/encode/named.rs`).

Under no rule the number counts as a pair's does.
It can reach a prefill no encoder serves beside one that an encoder does.
It can reach a decode that takes no images beside one that does, for a request that holds its decode to them.
The decision held to that place names no worker, and the request is shed under `target-worker`: it takes the worker it names or none.
Such a shed names no side where the encode pass made it.

The number names no encoder, so what the call answers for its encoders stands as it is.
A shed made for the encoders keeps its own name, and so does one by the places a host states for them.
So does a gap the encode pass says over the lists whole: no pair that an encoder serves, or none whose decode takes images the request needs.
Where the call has no worker for its asks and its last ask was given up for an encoder alone, that answer stands.

A request can be shed under `target-worker` because its call's last ask could send to no pair.
For a request the encode pass is laid for, that shed names no side.
The walk of its targets writes none, where a pair's own names the side it could not send to.

The count runs ahead of the call's decision, as a pair's does.
So where a prefill is counted, a number that reaches no worker is said first, under `target-worker`.
Classic's stage answers first where the request carries an item and no encoder it may use takes it.

Where an encoder alone cannot be sent to, the call asks again, held as it was: three decisions at most.
A pair held on both sides books its decode with its prefill, as a pair's own does.
It is asked again behind an ask given up for an encoder alone, and the route's rule is asked of no list there.

A pair held on its prefill alone asks again as any pair's does.
Behind its first ask given up, a rule the request states is asked of the place the prefill is held to.
A rule that refuses the prefill there sheds the request under `target-worker`, whatever that ask was given up for.

**[built]** Where the decode's side alone is the plain hash ring, an encode request the pass is laid for is held to the decode it names as a pair is.
Its call lends the places of the decodes that can be sent to, and states the number to each of its decisions.
A request with no prefill that opens its pair is placed as one that names no worker.

A decision counts the number among the lent decodes that its encode pass admits, over the partners of the prefill it picks.
A decode that takes no images takes no number of a request held to them.
Classic's stage keeps such a request off those decodes ahead of its pair selection's count (`eligible` in `worker_selection.rs`).

A number that reaches none of the decodes the pass admits sheds the request under `target-worker`, for the decode's side, as a number past the list does.
Under a binding that lists labels the number still counts those decodes, whatever their labels, and one that reaches a decode they leave out misses its worker so.
Any other answer of the call stands as it is, as for a pair named on its decode alone, and so does what the call answers for its encoders.

A controller's served decision holds an encode request's frame by the same count (section 10.1).

One limit is a supplied policy spec's own.
The spec's target source holds a single request or a side of a pair only where its profile is the plain hash ring.
A binding's canary has sentences of its own on the spec's page, under a target entry.

An encode request is placed over its three lists as a pair is over its two, and its call's decisions spend one budget as a pair's do.
Where it carries items its call makes three decisions at most.
The later ones are held to the workers the rule takes on each of its pair's two lists, as a pair's are.
That is so behind the first decision none of whose targets holds or whose encoder cannot be sent to.

It is so behind a first decision that sheds the request for its pair as saturated over a list of it.
It is so behind a shed with no endpoint for a side of its pair too, with an item and with none.
That takes a request with no hard demand, and a prefill of the lists that pairs with a decode.

The rule is asked of no encoder, and the encoders' list is decided as its caller lent it.
A shed made for the encoders stands, and no rule is asked behind it.
One as saturated is told by the decision's own word of it, and one with no endpoint names no side of the pair.

One decision names its pair and each item's encoder, and the pair's targets are tried as a pair's are.
The placement names each item's encoder beside the pair (`Placement::encoders`).

An item has one encoder: where it cannot be sent to, the decision is given up and made again with that encoder left out, and each side of the pair that could not be sent to either.
An encoder is read by its health and its circuit breaker alone: the route's rule is asked of the pair's two workers.

Three lists with no item are placed as their pair.
A request whose decode is held to the workers that take images books its decode with its prefill, whatever its caller states of asking the decode again: a decode asked again reads no image fact.
So does a request with items that demands vision or a way of processing its references: its encoders meet that part of the demand, and a decode asked again would hold the decode to it.
That decode never stands chosen.

A retry stays on its wire by its demand alone.
The host gives one number to each runtime and transport it dials.
It writes that number as each worker's fact and as the retry's demand, and it states no wire modes for a list it dials whole.
The engine compares the two numbers and reads no more of them.
So a pool on two transports is handed as one list, and no host keeps a list by wire.
An encode request's retry is held the same way, a list at a time.
Asked again for its pair alone it states no item and is held as a pair is.
Asked again with its items, its encoders are held to that number too.

Two things keep the short path of section 5.6 as cheap as it is today.
The route's rule is asked of the one picked worker.
A retry that one pick answers has it asked of each worker that pick lands on, four at the most, and of the pick once more.
It is asked of a whole list only behind a decision that leaves its call no placement.
That is one none of whose picks can be sent to, or an encode request's whose encoder cannot be.
So is the first of a pair's or of an encode request's that sheds the request for its pair, in the three cases the text above names.

A picker that takes turns is one exception, and a scorer that orders by its rows is the other (`Scorer::orders_by_its_rows`).
Under either the rule of a single request that names no worker is asked of its whole list ahead of the first decision.
A model whose first binding states a fact of the request has no one profile: its request is held by the word of its own binding's profile (section 5.6).
Under a picker that takes turns, a rule that refuses a worker and takes another then costs its request one read of each worker it takes.
Over a list published with its routing summary every worker of which publishes its state available it costs none, regardless of how many workers the rule takes.
The pick is made among them, still on the short path.
A retry and a request that states a demand take the full path among them.
Under a scorer that orders by its rows the request takes the full path among them too.
Such a scorer sets a worker against a figure over every row it is handed, their mean or their least, and that figure then counts no worker the rule refuses.
The built-in `prefix-affinity`, `warmup-slice`, `least-load` and `resident-work` are such scorers.
So is `least-cost` where it prices a worker with no report over the least cost, or ties the workers within a margin of it.
So is `consistent-hash` under a bounded-load rule.
So the `cache_aware`, `least_load`, `power_of_two` and `prefix_hash` presets hold such a request.

A first attempt that states no demand and no budget is the exception over 16 workers or more, where every single place of the document is a draw of two.
Its draw asks the rule of each worker drawn; the list is asked where the draws run out, and where it holds a data-parallel engine's ranks (section 5.6).

A rule that takes none sheds the request ahead of a decision, under the rule's name.
Where no worker of the list meets the request's demands, its first decision refuses it instead, by its own word.

A pair and an encode request are held so too, over both of the pair's lists, where a picker that may decide a side of the pair takes turns or a scorer orders that side by its rows (section 5.6).
Of those presets `cache_aware`, `least_load` and `prefix_hash` hold a pair on either side, and `bucket` holds one by its prefills.
`power_of_two` holds none where its picker draws two rows, as its default form's does: a pair's rule is asked of the pick there.
For a pair's own request that states a hard demand the rule is asked there among the workers that meet the demand.
No such request is shed ahead of a decision.
Where its rule takes no worker of a list, or no prefill that pairs with a decode, its first decision is made over the lists whole, and the rule is asked of both again behind it.
On a side that every profile that may decide it runs under the crate's own `round-robin`, that first decision takes no turn of a list.
A decision behind it is made among the rule's workers, as any held request's is.
Where the rule takes a worker of each list, the first decision is made among the rule's workers, and its shed or its wait answers the call.

A rule that is the same for every request of a route belongs to the list itself.
And a plain request touches neither the load snapshot nor the other fields of the request, with one exception in a gateway's own process:
Where a stage needs lease events, the lease states the text's bytes, and its characters where a stage reads a size.
Counting the characters is the one pass over a plain request's text.

A request decided inside a lent tree has the rule asked inside the tree's walk, of the pick's targets best first, so the tree stores the prompt for a worker the rule takes.
The call takes that answer and asks the rule of that worker no second time.
A request decided inside a lent placement map has it asked the same way, ahead of the map's write.

**3. Keep the placement with the request.**

```rust
// tracking/placement.rs, behind the feature `in-process`
impl Placement<'_> {
    pub fn sent(&mut self, side: Side);                    // one side of the request went out
    pub fn ended(&mut self, side: Side, outcome: Outcome); // one side ended
    pub fn id(&self) -> WorkerId;                // the worker's id, for the next attempt's `tried`
    pub fn decode_id(&self) -> Option<WorkerId>; // a pair's decode worker's id
    pub fn owes_events(&self) -> bool; // an event is still owed: a lease's, a send's or a tell's
    pub fn kept(self) -> Placement<'static>;     // without the borrowed key, to keep to the end
    // a pair's decode stands chosen: decode_again may pick it again
    pub fn decode_chosen(&self) -> bool;
    // a pair's decode decided again behind its prefill's answer, the request stated again
    pub fn decode_again(&mut self, request: &PlaceRequest<'_>) -> Result<(), Unplaced>;
    // the same call, answering the key it read where the first call read another or none
    pub fn decode_again_keyed<'k>(
        &mut self,
        request: &PlaceRequest<'k>,
    ) -> Result<Option<&'k str>, Unplaced>;
    // dropped with a side not ended: the engine hears a release before the side went out,
    // and an end of class cancelled after it
}
```

What a placement holds, and so what these calls do, depends on the request:

- **A single request.**
  Its placement holds a lease only where its pick has one (section 6).
  With no lease, `sent` and `ended` tell the engine nothing, but for a placement that owes its send (section 6): its `sent` says the send once, an `ended` with no send before it says it first, and `owes_events` answers yes until its end is said, as under a lease.
  The send is counted by every count of sends in force, or told to the session table where the request followed its key's settled pin (section 5.6).
  Under a spec that states a load limit, its end tells those counts that the send ended, and so does a placement let go behind its send.
  It tells them only while the spec in force at its send stands: the placement names that spec, and no generation.
  `decode_again` refuses a single request with a lease or without one: it has no decode side.

- **A pair.**
  Its placement holds a lease only where its first pick has one (section 6).
  That is where a stage or a count of sends takes a word of a lease, where the session table takes one and the request states a session key, or where the request states a later decode.
  With no lease, `sent` and `ended` tell the engine nothing.

- **An encode request.**
  Its placement always holds a lease: it reports its pair's two sides as a pair under a lease does.
  Of an encode side it reports the dispatch alone: the place call says it where a controller placed the request and the placement names an encoder (section 6).
  No lease stands for an encoder, so `sent` and `ended` under the encode side tell no stage and end no side.
  The host that sends an encode call counts it on the worker itself, as the gateway's encode stage does.

`place` answers a single request, a pair and an encode request with a placement, and no host makes one itself.

**A pair's decode decided again.**
A pair's decode can be decided again on its placement:

1. Under a document that picks the decode after the prefill, a caller whose request states `decode_again` is placed with its prefill booked alone.
   The decode the first decision named stands chosen.

2. When the prefill has answered, the caller calls `decode_again` with the request stated again, as its first call stated it.
   A caller that counts the request on its first decode across this call states `counted_on_decode` beside it, and the decision reads that decode without the request: one request less in flight, and one less of its key where a capped sessions rule reads that count.

3. The engine makes the request anew from what the caller stated, as it makes a first call's, and decides under the binding that request takes.
   Every fact of the decode's decision is that request's: the pair's two lists as they stand then, the request's size, its routing value and the workers it tried among them.
   The engine decides the decode on the records of that instant, behind the prefill that was sent.
   Of the prefills it writes that one's record alone and reads no other prefill's state.
   Where the list names no place of that prefill, it writes every prefill's.

4. The placement takes the first decode the engine names that can be sent to.
   Its routing key and its two profile labels stay as the first call wrote them.

5. A call that reads another key than the first call read takes the request off no count of that key: the caller counted it under the first.
   `decode_again_keyed` answers the key, and the caller counts the decode under it from then on, where it stands and where it moved.
   An answer a host keeps (`Placed::decode_again`) moves its load guard there by itself.
   That answer holds the guard across the call and says the key the guard counts under: the engine's, or the route's own where the first call named none.
   The call reads its first decode without the request under that very key, and under no other.

The order is part of the contract.
The caller asks the decode again, or says the send of the first decision's decode, before it says the prefill's end: a decode still chosen at that end leaves with it.
Behind a decode the call took, the prefill's end is said when the prefill answers, and the decode's send at its own later instant.

Where the call takes no decode, the placement stands as it stood.
A shed is answered by its name.
A decision none of whose decodes can be sent to answers `NoWorkers` and gives up the side it issued.
The caller may then ask again, send the first decision's decode, or answer its client.

**The sides of a placement.**
A host that keeps a value with each send, as a gateway keeps a worker's load guard, takes a kept placement apart into its sides.
A side says its dispatch by one call and its end at its drop.
Whoever reads the side's answer reports its outcome through a handle on the side's end:

```rust
// tracking/placement_side.rs, behind the feature `in-process`
impl Placement<'static> {
    // a single request's one side; a pair's prefill and its decode
    pub fn sides(self) -> (PlacementSide, Option<PlacementSide>);
}
impl PlacementSide {
    pub fn sent(&mut self); // this side of the request went out
    pub fn profile(&self) -> &'static str; // the label of the profile that picked this side
    // a pair's decode side: its decode stands chosen and may be decided again
    pub fn decode_chosen(&self) -> bool;
    // a pair's decode side: its decode decided again, answered the decode the request goes to
    pub fn decode_again(&mut self, request: &PlaceRequest<'_>) -> Result<Arc<dyn Worker>, Unplaced>;
    pub fn side_end(&self) -> SideEnd; // a handle on this side's end
    // dropped with no outcome reported: a release where the side never went out, an end of
    // class cancelled where it did
}
impl SideEnd {
    pub fn reported(&self, outcome: Outcome); // the side ended with this outcome
    // the same for a side several readers tell: a failure reported before stands against a
    // good outcome
    pub fn reported_unless_failed(&self, outcome: Outcome);
    pub fn is_empty(&self) -> bool;           // a report through it reaches nobody
}
```

**A handle on a side's end.**
The value a host keeps with a send is often not where the answer is read: a streamed response's guard is held in the response's body, and another task reads the worker's answer.
So whoever reads the answer holds a handle, which is cheap to clone and may outlive the side.

The side's end is said once the side and every handle on it are gone.
It is said with the outcome last reported or, where none was, in the words of a dropped side: a release or an end of class cancelled.
Into a reported outcome the side writes its own name, the worker that served and the span from its dispatch to the report.
A host that asks no handle, and a handle dropped with no report, change nothing.

A side whose answer several readers tell is reported through `reported_unless_failed`.
A failure then stands against a good outcome reported behind it.

A document takes an end where one of its stages does, or where one of its admissions states a limit of tokens.
So does one that keeps a count of sends where one of its admissions states a load limit.
Under a document that takes none, a handle is empty and costs nothing: no allocation and no lock.
Under one that does, a side shares its placement with its handles: one allocation a side.
The document asked is the one the placement was decided under, whichever is in force when its host splits it.

A leased pair's two sides share the pair's one placement behind a lock of that one request.
The crate keeps the order of a pair's words itself: a prefill side let go while the decode still stands chosen holds its word back until the decode side speaks, and says it then as it stood.
A prefill that went out says its end, with the outcome reported or with the instant of its own drop.
One that never went out is released.
So a host that sends a pair's decode and no prefill orders nothing by hand.

A pair with no lease shares nothing: each side keeps its own worker alone and tells nothing.

A host that keeps sides asks the decode again on the pair's decode side, once the prefill side's send was said.
It asks first whether the decode still stands chosen (`decode_chosen`), and makes no call where it does not: the call would be refused by name, with no decision made.
It may let the prefill side go before that call or behind it.
A prefill's end that waits is said behind the decode the call took.
Behind a call that took none, it still waits.
A side that is not a pair's decode side is refused by name, with no decision made.

Whatever a request lends that second decision (its rule, its headers, its ring, its lists' admission and their workers' own calls) is asked under the pair's lock.
None of it may send or drop a side of the pair, or report through or drop a handle on a side's end: it would wait on a lock it is asked under and never return.

Nothing else is asked of a host that makes the one call (`place`).
In particular it never names a policy, never looks inside a decision, never keeps a lease and never runs a timer for the engine.

### 8.3 What is reused and what is added

The design adds no second mechanism where one exists.

| Need | Reused, as it exists | Added |
|---|---|---|
| a model's worker lists | the registry's published lists (`Generation`) | one field beside each list: the engine's value |
| a worker's health, breaker, overload, in-flight count | the worker object, read in place | one bit at a pair's decode asked again: that the caller counts the request on that decode already (section 8.2) |
| load reports | the load monitor's `LoadSnapshot` | the last report of a worker whose load call fails, kept in the worker's entry for scoring, and the one read that gives it (decision 12) |
| which worker holds a prompt, by cache events | the kv-index crate's index, through two traits | the gateway's two readers of its index for those traits (section 9.2) |
| which prefill pairs with which decode | the gateway's pair index (`PdPairIndex`) | the pair classes read from it, one file (section 9.2) |
| which worker was sent a prompt | the host's own trees, of the kv-index crate's two tree types, under an index of the kind `tree`, and its placement map under the kind `hash` | one more question on the trait the host already answers for cache events, and one for the map |
| a request's lifetime on a worker | the load guard every route keeps | one optional field (decision 4) |
| the place where a worker is chosen | classic's four placement functions | one call in each |
| the rank a request is sent with | the worker object's own rank, where its registration states one | nothing: no rank choice runs behind the pick of a worker registered rank by rank, and the classic rank option is refused at the start beside the engine (section 9.2 names the two places a rank is still chosen) |
| the lease's reporting | `DecisionGuard` | `Placement`, which holds it |
| proof against classic | classic's recorders and their sheets | replays through the engine |

## 12. User stages **[partly]**

| Way | On main |
|---|---|
| A stage compiled into the program by its builder | **[built]**: `StageRegistry`, and validation against that table |
| A stage in WebAssembly | **[partly]**: the runtime stands under the feature `wasm`, which is on in the crate's default build; a document names a plugin that its host loaded and handed to the stage table (`StageRegistry::plugin`); no stock program loads one |
| A stage served over gRPC | **[partly]**: the client stands under the feature `controller`; a document names a plugin that its host loaded and handed to the stage table, as for a WebAssembly one; no stock program loads one |

A document reaches both runtimes.
Its `plugins` block names a plugin by the name its host loaded it under, and a profile names it as a filter, a scorer or a picker.
The block states no source.
What code a process runs, and what address it dials, is said by the process's own operator at its start, and by no document: a document can come over the controller's wire.
So an apply, a dry run, a file read again and a replicated or pushed document load nothing and dial nothing.
They bind plugins that stand loaded, and a name the process does not hold is refused at `plugins.<name>`.
Each process checks a document against its own plugins.

Neither stock program takes a list of plugins yet: an option of each, with one start-up file, is **[planned]** (decision 8).
