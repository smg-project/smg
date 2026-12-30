# Grand Central: the design of the data the engine reads

Section 4 of [the design](design.md), on a page of its own: section 4 and its parts are below, and any other section number names a section that `design.md` holds or points to.

## 4. The data the engine reads

Rule 2 says the engine keeps no copy of worker data.
This section says where the data lives: in structures of the worker crate and of the kv-index crate.
The Grand Central crate adds structures of its own, among them the engine's hash table (section 4.5) and the controller's value for a worker list and its holder (section 4.1).

### 4.1 The worker registry **[built]** (`smg-worker`)

The registry holds every worker object and publishes, for each model, the list of its workers.

```rust
// crates/worker/src/registry.rs (the fields that matter here)
pub struct WorkerRegistry<G> {
    workers: Arc<DashMap<WorkerId, Arc<dyn Worker>>>, // every worker, by id
    model_index: ModelIndex<G>,                       // model id -> the published value of that model
    event_tx: broadcast::Sender<WorkerEvent>,         // Registered, Removed, Replaced, StatusChanged
    // ...
}

// The value the registry builds each time a model's list changes.
pub trait Generation: std::fmt::Debug + Send + Sync + 'static {
    fn of(members: Arc<[Arc<dyn Worker>]>) -> Self; // build the value for this list
    fn members(&self) -> &Arc<[Arc<dyn Worker>]>;   // the list it was built for
}
```

`G` is the host's own type.
Whenever a worker joins, leaves or is replaced, the registry builds a new list and a new `G` for each model the worker serves, and for each model it leaves, and readers get the new value whole.
A published list is never changed.

The gateway's `G` holds the model's workers and its lists by role and protocol (prefill workers over gRPC, regular workers over HTTP, and so on).
The controller's `G` holds its lists by role alone, with the workers of every protocol in one list.

The controller's holder lends each role's list with its cell (section 5.2) and with what its rows state of each worker (`Objects::lent`).
It stages row facts on the writer thread so `Members::of` (and `Members::of_model` under `controller`) cuts each model generation before publication; `Objects::lent` is O(1), while stray writes and uncarried fleet generations fall back lazily.
Each cell carries its role's routing summary, which the worker crate builds with the generation (`PoolRoutingSummary::by_worker_type`): no request builds one.
A list that leaves a member out is lent with no summary, and the engine asks its workers.

Beside a pair's two lists it hands their pair classes (`Objects::pair_classes`): each worker's class by its place in the list as lent, under the store's own pairing rule over what the rows state.
On a wire that carries one runtime's request, a pair with a worker whose runtime is unknown goes behind every other pair: the rule states a prefill's partners in those other pairs as its first partners.
So a controller makes a pair on one known runtime ahead of a pair with such a worker, as a gateway does on that wire (section 9.2).
The classes hold a model's workers of both wires in one table, so a pair of the HTTP wire is a first pair too: no order stands between the wires, and a frame decided over both has no twin in a gateway's own placement, which places each request on one wire.

A row whose facts change gets a new worker object, so the registry builds a new list and a new `G` for each model the worker serves, and for each model it leaves.
The classes are derived once for a `G` and a pairing mode, at the first ask, and stand with it.

A controller knows no admission window of a gateway.
So it reads a pair's admission open (`OpenAdmission`), as the rows its store builds state it.
It says both sides open at once (`PairAdmission::open_sides`), so a pair's decision over its whole lists asks it of no place.
The gateway that asks gates capacity when it commits: the HTTP pair router and the gRPC pair stage each place the answer under their own prefill admission's read (section 11).
The gRPC encode stage places an encode request's answer so too.
The crate's call for a pair reads that admission where it places the answer: of the target's two places (`Asked::place`).
A host that queues a pair at an admission of its own reads the controller's refusal first (`Asked::refused`) and places it at once: a pair its controller refused takes no place in that queue.

All of it stands in a build with the `worker-host` and `in-process` features, as a controller's is ([Cargo features](embedding.md#cargo-features) lists the crate's).
A controller's decision of a pair, at its prefill and at its decode call, reads it (section 10.1).

Beside its encoder list and its prefill list the holder hands the two columns an encode request's decision reads (`Objects::encode_columns`).
They are what the encode side reads of each encoder and the encode class each prefill names, by a worker's place in the list as lent.
The classes are the engine's encode rule (`EncodeClasses::derive`) over what the rows state.
The columns stand in the same build.
A controller's decision of an encode request that carries its items reads them (section 10.1).

### 4.2 The worker object **[built]** (`smg-worker`)

```rust
// crates/worker/src/identity/basic.rs (shortened)
pub struct BasicWorker {
    pub metadata: WorkerMetadata,                 // the worker as configured: URL, models, role, protocol
    pub runtime: ArcSwap<WorkerRuntime>,          // its changing state
    pub circuit_breaker: ArcSwap<CircuitBreaker>, // closed, open or half-open
    // connections and clients
}

// crates/worker/src/runtime.rs (the fields a decision reads)
pub struct WorkerRuntime {
    status: AtomicU8,                              // Pending, Ready, NotReady, Failed, Draining
    load_counter: AtomicUsize,                     // requests in flight on this worker
    worker_routing_key_load: WorkerRoutingKeyLoad, // requests in flight for each routing key
    overloaded: AtomicBool,                        // the overload flag
    stall: AtomicU8,                               // the liveness flag and its reason
    // health-check counters, prefill admission, warm-up marks ...
}
```

Who writes it: the health checker (status), the load monitor (overload, liveness), the request's load guard (the in-flight counters), request outcomes (the circuit breaker).
A controller serves no request: the leases its store holds on file write the in-flight counter there (`HostCount`), and a gateway's report of such a lease's completion writes the circuit breaker (section 11).

A pool's overload regime (`OverloadRegime`) counts the overload flags that stand over the workers a decision may take before the overload veto: the veto refuses none of them, some, or every one.
A controller's leader tells it for each model and zone on `WatchRegime`, read off the worker objects as a decision reads them.
The stock controller hands a decision no regime.

These are the main writers, not all of them.
The status is also written at a drain, at a registration's activation, by the registry itself where a worker leaves or comes from a peer's record, and, on a host that follows a controller, by its worker host, which lays each status it is told.
A controller's standby is told by its leader's log.
A gateway's watcher (`service/watcher.rs`) is told by its watch of the controller's workers: a gateway under a controller's address runs it (section 11).
The liveness flag is also written on the word of the stream a worker pushes on (section 4.3), of a passed probe and of a request's own token stream.

A decision reads a worker's routing state in one read: `Worker::routing_state()` gives ready, circuit breaker, stalled, overloaded, the in-flight count and the count of requests processed.

### 4.3 The load reports **[built]** (`smg-worker`)

```rust
// crates/worker/src/load/state.rs
pub struct LoadSnapshot {
    entries: PersistentMap<LoadEntry>, // worker URL -> live, retained or starting load reading
    stream: u64,
    sequence: u64,
    delta_len: u8,
    deltas: [ChangedKeys; DELTA_HISTORY],
}
pub type LoadReceiver = watch::Receiver<Arc<LoadSnapshot>>; // how a reader follows new snapshots
```

The load monitor polls each worker (every 10 seconds by the gateway's default, and by a controller's own: section 10.1) and takes the load records that workers push.
A worker whose pushed records are fresh is not polled.
A new snapshot is published after each poll, and for pushed records at most once in 20 ms.
A snapshot is never changed after it is published.

After a failed load call, the worker's entry stays, but its report is no longer live: `LoadSnapshot::get` and `LoadSnapshot::report` skip it.
A report whose running or waiting work was sampled in the last 30 seconds stays eligible for scoring, and any other is kept for admission only.
Scoring loses that report no later than the first poll that finds the report or that work 30 seconds old (decision 12).
`LoadSnapshot::report_or_kept` reads the live report or the one kept for scoring, by URL.
Controller metrics use `LoadSnapshot::report_or_kept_for`, and the engine's signal cells and every row but a decode worker's use `LoadSnapshot::report_or_kept_for_worker` with its sample instant.
A decode worker's row uses `LoadSnapshot::decode_report`, which gives the same report and sample instant with the row's decode position.
Each answers only for the worker object that produced the report, so a worker restarted at the same URL reads no report of its last life until the monitor publishes its own.

**Who opens the stream.**
A worker pushes on a stream that its host opens to it.
The worker crate's collector connects to the worker and subscribes, and the worker answers on that stream (`crates/worker/src/kv_events/`).
It sends its cache events with the load records that ride them, or its load records alone, as its host asks.

A gateway asks a worker for its cache events where what places the worker reads them.
Otherwise it asks for the load records alone, and opens no stream where its load monitor wants no loads of the worker.

A controller asks a worker for its cache events where the worker's registration asks for them, or, for a worker its own discovery found, where the document in force reads cache events for the worker's first model: its record states that at the find, and again behind each document applied later.
Otherwise it asks for the load records alone, on every replica: its load monitor wants the loads of every worker the replica dials.
It asks for an engine's cache events on one stream: a data-parallel engine's rank 0 streams every rank's events.
Each upper rank takes its load records from that stream, or all ranks share one stream of load records alone when none reads cache events.

The collector hands the load records to the load monitor and the cache events to the index of cache events (section 4.5).
Only a worker dialed over gRPC has such a stream; the monitor polls the others.
A worker dials nobody for this, so it needs no address of a gateway or of a controller.

The host that opens the stream is the process that holds the workers' data (the table of section 1): the gateway in classic and with the engine in the gateway, the controller with the engine in a controller (section 10.2).
So a worker's data takes one way in every mode.
Only the process that opens the stream changes.
A controller's collector hands its load monitor the load records while the replica leads, and a standby drops them (section 10.2).

### 4.4 The in-flight counters **[built]** (`smg-worker`)

A route creates one `WorkerLoadGuard` for the worker it chose.
The guard adds one to the worker's in-flight counter, and to its routing key's counter.
It lives as long as the request is on that worker.
At its drop it takes one off and tells the worker's `RequestCompletionSink` that a request ended.
Every path passes through it: success, error and a client that went away.

### 4.5 The cache records

A cache-aware policy sends a prompt to a worker that already holds its beginning.
Three records can name that worker.

| Record | What it holds | Written by | Lives in |
|---|---|---|---|
| A. the index of cache events | for each block of tokens, which workers hold it | the workers' own cache events | `kv-index`: `ChainIndex`, wrapped by the gateway's `KvIndex`; one for each model |
| B. the token tree | the token prefixes this process sent to each worker | the policy, at each decision | `kv-index`: `TokenTree`, one for each model in the `ModelTrees` of each policy object |
| C. the string tree | the same for text prompts | the policy, at each decision | `kv-index`: `StringTree`, one for each model in the same `ModelTrees` |

A prefill-decode setup has a classic policy object for each side, so each side keeps its own trees.

Classic reads exactly one record for a request:

| The request | The model | Record |
|---|---|---|
| has token ids | has an index of cache events that holds at least one block | A |
| has token ids | has no index, or its index is empty | B |
| has no token ids (text) | any | C |

This is classic under its default, `--cache-index tree`.
Under `--cache-index hash` classic reads none of the three: it keeps a table of placements with a time to live for requests with token ids, and balances a text request by load.

A host may lend the engine that table (`CacheIndexes::placement_map`).
The engine asks for it at the single phase alone, and the gateway lends it there.
A single request is then decided inside the table's read and write, as classic decides it.
As a rule the deepest boundary with a live holder that the decision's pass keeps names the holders, of three addresses at most.
A holder that soft filters alone refuse is still named where no other worker passes every filter: the pass lets a soft filter step aside there, and says itself which rows stay.
The stock filters hold one soft filter, the one of the workers a retry tried.
So under them a retry that has tried every worker is still named its holder.
Classic's retry reads its map among them all too, unless KV pressure sheds the read.
The worker the request goes to is written at every boundary the prompt reaches.
There the engine reads no record of its own and no cache events.

So under a host that lends the table, the table serves the single phase and the engine's record every other phase, and neither reads what the other holds.
A prompt sent at the single phase and again alone at another, over the same workers, can then go to another worker.
Under a host that lends no table, the phases that read a record of the model read one.
The gateway asks for a request over one list by the one call (`InProcess::place`) alone, which states the single phase for it, so the gateway meets no such prompt.

The table's read and write are classic's own two functions (`live_holders_in`, `record_in`).
What still differs from classic lies in what the engine asks around them.
A route's own rule on a worker is asked behind the pick, where classic narrows its workers by it ahead of its read: a deepest head whose one kept holder the rule refuses is not passed for the next, and the request goes to the first of the pick's targets the rule admits, where there is one.
A document of an operator's own can list two soft filters, a room rule beside the retry's.
The holder test does not run the pass, so it has a limit there.
Where no worker passes both filters, the pass can drop the named holder, and the request is decided with nobody named, where an exact reading would try the next head.
A request the overload fallback steers is written for its worker, where classic's fallback writes none.
The table is the one of the model the request names, where classic takes its first healthy worker's first model: the two part for a model that workers of different first models serve.
A head of more than 16,777,216 tokens is priced in single precision, where classic's double holds every count.
And as under a tree index, a pool of more than twice the preset's sample, 32 workers, can be decided over a draw of 16 rows and the rows the table names, where classic scans every worker: a request no holder keeps can then go to another worker.

A head names a row for each worker of the list at a holder's address, and more rows than the pick's sample are drawn among.
The routing settings sample 16 where a head holds three addresses, and the gateway's registry keeps one worker an address.
So a document of an operator's own with a smaller sample, or a host that lists more workers at one address, may draw a holder out untested.
In such a document a `prefix-affinity` threshold above zero also follows a head by its share of the request, which classic's hash decision does not read: the routing settings write zero.

Under either, the routing settings translate to a `prefix-affinity` threshold of zero and a `warmup-slice` that names nobody.

Where a host lends no table, and at every phase but the single one, for a side of a pair as for a request asked alone there, the engine follows classic by its record of sent prefixes: under an index of the kind `hash` the record is keyed at `view.boundaries` alone.
So a request of token ids can go back to the worker its head at a boundary was sent to.
A request that carries fewer block hashes than its first boundary has whole blocks, or one hashed by its text, is recorded nowhere.
Neither is a request of token ids that holds no whole block: classic's map keys no prompt shorter than its first boundary.
Several things differ from classic there.
The engine keeps no time to live: as a rule a placement stays until the record's size bound takes it.
As a rule it keeps every worker sent a head as its holder, where classic keeps three.
A key ends at the last whole block under its boundary and keys every request that holds those blocks, where classic asks for the boundary's every token.
A head is priced by those blocks, where classic prices the boundary's tokens.
A boundary under one block, or of more whole blocks than `view.max_block_hashes`, keys nothing, where classic keys every boundary the prompt reaches.
The record names a request the deepest head it holds for a worker of the list it is read for, ready or not: where the decision refuses that head's every holder, the head is not passed for a shallower one, as classic passes it.
And where the model's index of cache events holds a block, the engine reads record A for a request of token ids, which classic under `hash` does not read.
The routing settings never raise `view.max_block_hashes`, so a gateway whose settings state a boundary past those blocks says so at its start in one warning that names the setting, `cache_boundaries`; a supplied document states its own view and gets none.

Both trees are read and written in one walk: the walk finds the longest stored prefix, hands the match to the policy, and stores the request for the worker the policy chose.
So no write is lost when many requests decide at once.
A tree is brought back under a size bound (67,108,864 for a model by default, summed over the workers: the tokens each worker holds, or for text the characters of the nodes each worker stands on plus 1024 for each such node) by an eviction pass every 120 seconds.
Between two passes it grows past the bound.

A request's prompt is stored under its **cache partition** (cache salt, extra value, adapter), so that two tenants' prompts never match.
The gateway derives the partition once for each request.

The rest of this section describes the engine under an index of the kind `tree`.
Under `hash` it asks its host for no tree.
A request decided inside a lent table reads no record, so none of the record's faults below reaches it.
Where the record stands under `hash`, it keys a request as said above: one given as text has no key there.
Its second fault below stands there too.
So does a rule of its third: on a request of token ids, a profile a scorer of which reads the index's holders neither reads nor writes the record for a worker the index holds a block for.

**The engine today [built].**
It reads record A through two small traits that the host implements over its own index (`CacheIndexes`, `CacheIndex`, in `engine/in_process/overlap.rs`).
For what it sent itself it keeps a record of its own: a hash table behind one lock for each model (`tracking/prefix_predictor.rs`), not a tree.
That record has three faults, each seen on a cluster (section 13.3):

1. It holds at most the first `view.max_block_hashes` blocks of a prompt: 4,096 by default, 65,536 tokens at 16 tokens a block.
   It cannot say where a match of them all ends in a longer prompt, so such a match counts as the whole prompt.
   A long conversation goes back to its holder at any length.
   So does another prompt that shares those blocks alone, where a tree would see the smaller share.
   A match that ends ahead of the last block counts by its share of the prompt.

2. Its write waits for no lock.
   On the cluster a write that met the lock held was lost, so writes were lost when many requests arrived at once.
   The deciding thread now keeps what such a write has left and writes it on behind a later pick of its own.
   Until that stands no other thread reads it, and a thread keeps eight: what newer ones push out is lost.

3. Under a tree index a decision that reads a column can read and write it: each side of a pair, and a single decision whose profile is named no row.
   A decision that is named its rows asks it for no worker there, below: a single request, and a side's phase asked alone.
   Under a hash index a decision that is named its rows can read and write it too, where its profile reads sent prefixes and no lent table decides it, by the next paragraph's rules.

   Where a decision reads the record, these rules say for which worker.
   For a request that has token ids, a profile a scorer of which reads the index's holders neither reads nor writes it for a worker the index holds a block for.
   A profile that reads the record alone (`source: predictor`) can read and write it for any worker of its list.
   A request given as text asks no index: a decision that reads a column under a tree index can read and write the record for any worker, and a hash index keys no text.

   One limit follows: a profile that reads the record alone knows its own sends to a worker with a block, and none that a profile reading cache events placed there over the same pool.
   A pair's decode side and a decode request asked alone can be two such profiles.
   Classic keeps one policy for a model and one for each side of a pair, so it has no twin for this limit.
   A single request with token ids that the index names alone, below, asks the record for no worker at all: that is classic's rule and no fault.

   So under a tree index a side's column holds what its own side sent, and nothing of a request of its phase that was asked alone and named its rows.
   One that was handed its column whole can write the model's record as the side can, and the side's column can read it.
   Where both are decided inside the token tree lent for the side's phase, each reads there what the other sent, and neither writes the record.

   Under either kind of index the record keys nothing of a request of token ids that holds no whole block.
   Such a request is named nobody and written for nobody.
   Classic's tree stores a prompt's whole pages and none of a prompt under one page, and its accounting keys a prompt's whole blocks.
   Under a hash index it shows where the first boundary is one block: classic's placement map keys no prompt shorter than its first boundary.
   A block is counted by the size that hashed the prompt.
   On a served controller that is the size the frame states, whatever size the controller itself holds of the model.

   A second limit stands on a pair's side that its host lends no tree, as a served controller's is.
   The record keys a prompt by the blocks its gateway hashed.
   A gateway hashes by the size its workers registered, and by the configured page where they registered none.
   Classic's tree reads the configured page alone, so the two answers part where the two sizes differ.
   Under a registered size of 16 and a page of 64, a prompt of 48 tokens sent again stays on its pair here and goes by load in classic.
   Under 64 and 16 it is the reverse.

One more limit is in its reading of record A: it asks the index by at most the first 4,096 blocks of a prompt, where classic asks by every block.
Two conversations alike in their first 65,536 tokens then tie.
A local probe showed the cap at the earlier default of 256 blocks (18 of 32 next turns kept, where classic kept every one).

**The engine as designed [partly].**
It follows classic's rule above: one request reads one record.
For B and C the engine keeps no tree of its own.
The host lends its own trees, through the trait it already answers for cache events (`CacheIndexes`).
A host can keep them in the crate's owner of lent trees (`LentTrees`), which the host makes and holds.
The engine decides inside the lent tree's one walk, as classic does, and the walk stores the request once, for the worker the request goes to.

- **[built]** A single request that hands token ids, for a model with no index of cache events, under a profile that reads sent prefixes and names the holders' rows, as the `cache_aware` preset does: the host lends its token tree (`CacheIndexes::token_tree`) and hands the request's entry already named under its cache partition (`RequestMaker::token_key`), so the naming stays written once, in the host.
  The engine calls the tree's walk alone.
  The tree's size bound and a worker that left stay the host's to keep.

- **[built]** Under a tree index a request that is named its rows, and whose host lends no tree for it or names no entry, is named its holders by nothing but the index of cache events.
  Where the index names none, such a request is named no holder (the rule below).
  Under a hash index no tree is asked for.
  A request whose host lends no placement map for it can be named by the hash table there (above), and one that a lent placement map decides is named nobody where it names no entry.

- **[built]** A request placed by the one call (`InProcess::place`) hands its entry too.
  Its caller states the entry with the prompt (`Prompt::entry`), and the call's own maker asks it where a decision reads the tree.

- **[built]** The tree is written for the worker the request goes to.
  The tree's walk asks the request's maker which target of the pick its caller sends to (`RequestMaker::sends_to`), best first, and stores the prompt for the first one: for no worker where the caller sends to none.
  The one call answers by the read it makes of a target itself: ready, and admitted by the route's rule.
  So a call that decides again stores the prompt once, for the worker it sends to, and a call shed under the rule's name stores nothing.
  A maker that does not answer is stored for the pick's first target.
  A pick that a session's pin made ahead of the walk stores nothing where the engine's record of sent prefixes was told to forget a worker, or told the workers that stand, in between: its worker may be gone.

- **[built]** The one call takes a target by the answer the tree's walk was given on it: a worker's state is read, and its route's rule asked, once a decision.
  So the tree names the worker the prompt went to.
  A worker that stops being ready behind that read is still sent to, as under classic, which also stores its selection ahead of the send.
  The hash table is written by the same answer, where a decision writes it: for the first target its caller sends to, and for none where it sends to none.

- **[built]** A request given as text can be decided the same way in the string tree its host lends, where the host names the request's entry by its text (`RequestMaker::text_key`).
  The tree is asked for whatever the model's index holds: an index speaks of token blocks.
  The gateway lends its string trees, and names a request's entry there by classic's own key.
  A host that lends no string tree can name such a request in its token tree, by ids of its own making.
  The engine asks for that tree beside an index that holds a block too, and a request of text alone reads it there.

- **[built]** A decision inside a lent tree reads the match by its own two numbers: its size and the request's, in the tree's unit, tokens or UTF-8 bytes, a partition's marker in neither.
  A host whose ids are no token ids states how many tokens one page of its tree stands for (`TokenKey::page_tokens`), and the engine counts both numbers by it.
  The built-in prefix stage divides them as classic does, with nothing rounded to a block.
  Where the share is over the stage's threshold every worker of the match is a holder, though the match is under one block.
  The held prefix's price counts the match's whole blocks, as classic's does.
  A pick of any worker the match named states the two numbers, whatever the share, and names the tree as where they came from.
  A holder's row still counts the request's whole blocks, a text's windows in bytes: a host's own stage or a plugin's reads those.

- **[built]** Where no lent tree decides a single request that is named its rows under a tree index, the index of cache events names its holders, or nobody does.
  Which is by the stages of its profile and by the request:

  - the request hands token ids, its model's index holds a block, and its profile is not the next item's: the index, as on classic's road of cache events.
    A worker the index holds no block for is named by nothing.
    So where the index holds blocks for some of a model's workers alone, no holder is named among the others;

  - every other request is named no holder.
    One is a request under a profile that reads its holders in a tree alone.
    A scorer of such a profile reads sent prefixes (`source: predictor`), and no scorer, filter or picker of it reads the index's holders.
    The engine names such a profile no warming row.
    So a warm-up stage of it says nothing of a single request: it sends no miss to a warming worker and diverts no hit.
    A picker that draws its rows takes in no warming row beside its draw either.
    A tree's rows carry no block of the index's, which that stage tells a miss by, and classic slices its misses on its road of cache events alone.
    One is a request with token ids under a model whose index holds no block.
    One is a request given as text, which asks no index.

  For a profile that reads its holders in a tree alone the engine asks for the token tree beside an index too.
  So under a profile that reads sent prefixes, a host that lends its trees and names the entry of each request that hands a prompt meets none of the three: the gateway does.
  With no tree lent, a single request whose rows the engine names under a tree index is named its holders by the index, or by nothing.

  Beside an index that holds a block no other profile's request of token ids is decided in a token tree.
  So a prefix stage that reads sent prefixes alone, beside another stage that reads the index's holders, is told none for a request of token ids there.
  A request given as text, whose host names its entry, can be decided in the lent string tree all the same, and that stage is then told its match.
  So can one in the token tree of a host that lends no string tree.

  Under a hash index the hash table can name a single request too, where no lent placement map decides it: for the workers the index holds no block for, and for none where the index names it alone.
  Where the request's profile reads the hash table alone, the table's holders are named ahead of the index's.

  The engine reads an index that holds no block as no index.
  The gateway hands the engine a model's index whenever the model has one, and the index says whether it holds a block (`CacheIndex::holds_a_block`).
  A decision asks whether the index holds a block where it takes its list's table, and an answer that moved reads the table again.
  So a model's first block, and its last block's leaving, decide the next request.
  Classic asks its index ahead of its trees too, for a request of token ids under a tree index that it does not shed for KV pressure first.

  While one decision reads the table again, the others decide by the table that stands.
  So the old word decides for the length of one read.
  A host of its own may hand no index while its index holds no block (`CacheIndexes::index`) and keep the word's default.
  The engine then learns of a first block, and of a last block's leaving, with the list's next table, up to a second later.

  Two more things are left under a tree index, each at a model's start.
  A list whose table was read before its host had the model's index was handed none, and learns of the index with its next table.
  A table read between the chain index's link of a model's first block and its count for that worker reads the worker as holding none.
  The index then names nobody for that worker until the table's next read, as for any worker's first block under an index that already holds one.
  Counting ahead of the link, in the index's own crate, ends it.
- **[built]** A naming that fills the picker's sample is held to the pass's own test.
  Past the sample the holders named are a draw: of the index's deepest holders, or of a tree's match.
  A draw full of refused holders would hide one that the pass takes.

  A table of placements that a host lends has a rule of its own, above.
  There a boundary whose holders the pass refuses is passed for the next, and the test also asks whether a soft filter steps aside.
  This one need not: it passes holders over only for holders that pass every filter.
  No soft filter steps aside while a worker passes them all.

  So the engine asks the holders named the test that their decision's own pass asks of a row (`Engine::keeps_for`).
  It asks them up to the first that the pass keeps, and where one passes, the naming stands as made.
  Where none passes, the naming reads once more, four samples of holders at most.
  The index's lookup reads within the workers not refused.
  A tree's match is drawn again among its other workers, with no second walk of the tree.

  A plain single decision is not asked that test ahead: its own draw puts the profile's filters to each holder named.
  Where they keep none, the draw makes no decision, and the engine reads once more and asks it again.
  So a full sample whose holder passes pays no test of its own.
  Any other decision has the test asked ahead of it: one behind a step, a canary or a second profile, and one that draws nothing, as over a list of fewer than sixteen workers.

  The holders of that second read are asked in the lookup's own order: the deepest first, and those of one depth in a drawn order.
  Those that pass stand, a sample of them at most.
  Where none does, the first naming stands, and the pass rules on its rows itself.

  Two bounds are left beside classic.
  The holders named first are a draw of the sample, tested behind the draw.
  Classic takes its deepest holders among the workers it may send to.
  Where none of the deepest it drew is one, it reads every such holder (`top_group`).

  And the samples are five: where every holder within five samples is refused, a holder that the pass takes is not named.
  The request is then decided among the first naming's rows, where classic follows that holder.

  A third bound is the engine's own.
  The second read is the index's: the hash table is not read again, and its holders past the sample are not asked.
  Where the naming asks the index nothing, a full sample stands as made and the test is not asked.
  That is so under a hash index whose host lends no table, until the model's first cache event.

  A fourth bound is the count's.
  A naming short of its sample is not read past, also where the sample cut its lookup: the record of sent prefixes and the index can name one worker twice, and it counts once.
  The draw's own ask leaves that corner: whoever asks the test, it is asked by the count of holders that stand.

  The test answers none where the pass alone can say which rows stay, and the naming then stands as made.
  That is so under a filter that does not answer row by row, and under one that declares the naming's column or the key's counts.
  It is so where a stage holds a decision's scope while the filters are asked by a call, and for a profile under the key's mark.
  A naming under its sample asks nothing.
  Neither does a pair's side, a pin's answer handed through the lookup, or a profile with no sample.
- **[partly]** Under a tree index the hash table left every decision that is named its rows: a single request, and a request of a side's phase asked alone.
  It is neither read nor written there.
  A host of its own that asks a side's phase alone is named by its index or by the tree it lends for that phase, else by nobody.

  A side of a pair that walks the token tree its host lends no longer uses the hash table, two items below, and every other side of a pair still does.
  A single decision whose profile is named no row and reads the hash table is decided inside its lent token tree for a request that carries no list of hashes, below.
  Every other decision that is handed its column whole still uses the hash table.
  Under a hash index it left a single request that is decided inside a placement map its host lends (above).
  Another decision can still read it there: where the host lends no map, at a phase other than the single one, or for a profile that is handed its column whole.
- **[built]** A prefill-decode pair decided over worker lists reads the host's index of cache events and the hash table for each side, by the side's own list: the index, where the request has token ids, for the workers it holds a block for, and the hash table for the others.
  A request given as text reads the hash table for every worker of each side's list.
  So does a side whose own profile reads the hash table alone, whichever profile a request of its phase asked alone resolves to.
  Behind its pick it writes the first target its caller sends to into the hash table, a side at a time, where the index does not speak for that side's worker: it speaks for none on a request given as text, and for none to a side whose profile reads the hash table alone.
  When the host returns `RequestMaker::prefill_token_key`, the prefill side hashes that key under `RequestMaker::event_seed` for its hash-table reads and writes (or skips the hash table when `page_tokens` is nonzero) while the event index and the decode side keep the request's original block hashes.
  An encode request's first decision does the same for its pair, including `RequestMaker::prefill_token_key` on its prefill side.
  It writes neither side where its caller cannot send to an encoder the decision placed (`RequestMaker::sends_to_encoder`).
  Classic keeps trees for each side.

- **[built]** The engine reads a token tree a side.
  A side of a pair whose own profile reads the hash table is decided inside the token tree its host lends for the side's phase, for a request with token ids whose host names its entry (`RequestMaker::prefill_token_key` for prefill when returned, otherwise `RequestMaker::token_key`, which decode always keeps), where the model's index holds no block.
  The side's match fills its column, in whole blocks, and the same walk stores the request for the side's worker of the first target its caller sends to.
  The hash table is neither read nor written for that side.
  The sides answer apart: one can walk its tree while the other reads the hash table, and when the prefill side falls back to the hash table it still hashes `RequestMaker::prefill_token_key` under `RequestMaker::event_seed` (or skips the hash table when `page_tokens` is nonzero) while the event index and decode keep the original block hashes.
  When prefill uses `RequestMaker::prefill_token_key`, decode asks `RequestMaker::token_key` at its own page size; otherwise the shared entry is asked for once a decision, by the page of the first side that holds a tree: of two trees of two pages the prefills' is walked, and the decode side reads the hash table.
  The decode asked again walks the decodes' tree alone, and an encode request's pair walks as a pair does.
  A host lends a side its tree from the start.
  Where a list's table was read with none lent, the decision that reads the first table lent one still reads the hash table.
  The one call (`InProcess::place`) hashes no block of a pair's prompt where both of its lists hold such a tree: a side that walks reads no hash, and a side that walks no tree after all has them hashed for its read of the hash table. **[planned]** A side's string tree, for a request given as text: such a request reads the hash table on both sides.
- **[built]** A single decision that is handed its column whole reads the token tree lent for its place.
  Its profile is named no row and reads the hash table.
  Its request has token ids and carries no list of hashes, its host names its entry, and the model's index holds no block.
  The match fills its column, in whole blocks, and the same walk stores the request for the worker of the first target its caller sends to.
  The hash table is neither read nor written for that request, and the one call hashes no block of its prompt.
  At a side's phase the tree is the side's own: such a request asked alone and the pair's side read there what the other sent.
  Every other request of such a profile keeps its road: one that carries its list of hashes, a request given as text, one whose host names no entry, and each beside an index that holds a block.
  The road follows what the request carries: a host that hashed ahead reads the hash table by its hashes, and one that hashed nothing pays the tree's walk.
  So a host that hashes ahead keeps two stores, and its hash table still knows a prompt by its first 4,096 blocks.
  The crate's controller is such a host: every frame carries its block hashes.

A decision of the engine publishes no insert to other gateways.

**What the workers send and what they do not.**
Only record A comes from the workers: the cache events they push fill the index and nothing else.
Records B and C are the deciding process's own account of the prompts it sent, written by its policy at each decision.
No worker pushes them and no worker's stream carries them.
In classic the gateway's policy keeps them.
With the engine in the gateway the gateway keeps them, in the crate's owner of lent trees, and lends them to the engine.
Section 14's entry of `cache_aware` holds the cases of a single request that follow.
On main it lends both trees to a single request, and a token tree of its own to each side of a pair, under a document that reads the prefixes sent to each worker (section 9.2).
A single request with token ids is decided inside its token tree, by classic's own key.
That holds where its model has no index of cache events, or one that holds no block, and its profile reads sent prefixes and names the holders' rows.
It holds too for a profile that is handed its column whole, where the request carries no list of hashes: the built item above has the rule.
A request the gateway holds as text alone is decided inside its string tree, by classic's own key, under such a profile and whatever the model's index holds.
Under a tree index a single request with token ids of a model whose index holds a block reads the index alone, where the table its decision takes read the index as holding one and a prefix stage of its profile reads cache events.
Where that stage writes an accounting time (`accounting_ttl_ms`), such a request reads the engine's record of sent prefixes beside the index, and its pick is written there: a placement names its worker for that many milliseconds after its last send, as the classic policy's booked dispatch does beside its index of cache events.
A hash index reads no such time, as the classic policy's hash index books none.
Under a profile that reads its holders in a tree alone it can be decided inside its token tree beside that index.
Under a tree index a single request that is named its rows is named no holder where no tree decides it and the index does not name it.
Under a hash index the gateway lends the model's placement map in the trees' place.
Under a profile that reads sent prefixes and names the holders' rows, a single request with token ids is decided inside it whatever the model's index holds, and the engine asks for no index there.
A gateway lends each side of a prefill-decode pair a token tree of the side's own: one of the prompts sent to the model's prefills, one of those sent to its decodes.
The engine asks for a side's tree under a tree index, where the side's profile reads sent prefixes and the model's index holds no block.
A pair's request with token ids is then decided inside the trees, a side at a time (the built item above).
An encode request's pair is decided the same way.
A gateway lends a pair no string tree and no placement map.
So each side of a pair reads the hash table for a request given as text, and for every request under a hash index.
Where the model's index holds a block, a side reads the index and the hash table by the side's own list, worker by worker: on a request with token ids the index speaks for each worker it holds a block for, and the hash table for every other, or for every worker under a side's profile that reads the hash table alone.

**A controller keeps a tree of its own [built].**
Its worker host keeps one token tree a model (`SentTrees`) and lends the model's tree to its engine for a single request.
No token id crosses the contract between a gateway and a controller, `crates/grand_central/contracts/grand_central.proto` (section 11), so the tree is keyed by block hashes.
A frame of token blocks names its entry by the block hashes it carries, as deep as the decision reads them.
Each block stands as its hash.
The tree's page is two ids, the hash's two halves, and a block is one page, whatever its size.
So a match is whole hashes, and the request's key states the block's size as the tokens one page stands for (`TokenKey::page_tokens`).
The engine counts each page of the match as that many tokens: it reads the match as a count of tokens, as it reads a gateway's tree, and asks for the tree by the rules above.
So under a tree index a served single request of token blocks can be decided inside the tree, where the model's index holds no block and its profile reads sent prefixes and names the holders' rows, as the preset does.
A pair's side is lent no tree: the controller's engine can read its hash table there, and the index of cache events that its worker host keeps (section 10.1).
Under a hash index no tree is asked for, and the hash table can name a single request's holders.
One page leads an entry: the request's cache partition, as the two halves of its seed.
A frame's block hashes leave a partition's extra key out, so that page parts two partitions that carry the same hashes, and the engine takes it off a match's length.
A frame hashed by windows of text names its entry the same way, a page a window.
Its key states the tokens one window stands for: the window's bytes over four.
Its leading page is the partition's seed with every bit turned, so the two kinds share no entry in the one tree.
The engine states such a request's match in bytes again, and it ends where a window ends.
Such a frame reads no index: it is decided inside the tree beside an index of cache events that holds a block too.

The controller keeps the tree as a host must.
It holds each model's tree to that model's `index` entry: `max_size`, in tokens summed over the workers, met every `sweep_s` seconds.
A page counts there as one block of the spec's size: the tree is held to `max_size` divided by that size, in pages, and to one page at least.
The hash table is held by the same rule under a tree index, over the block size its model's workers registered where they registered one.
Between two passes a tree grows past it, and at the longest `sweep_s`, 4294967295, no pass starts ([`index`](policy-spec.md#index)): that tree is held to no size, as a gateway's is.
It takes a removed worker out of every tree, by the worker's address.
Both run on the tick of its presence sweep, on a thread that may block: no decision runs either.
A worker's next life at its address is no removal where it is its old life's worker with models added: its entries stay.
It serves every model of its old life, and its row states every other fact as before.
A standby's restore is the exception: it ends the worker that stands at such an address first, and that address's entries leave at the next pass.
A next life that left a model or changed its role is taken out of every tree, as a removed worker is.
Entries of a worker that left a tree's list would hide another worker's shorter match there.
The old life's models are the ones its row stated: a refresh of a worker's cards moves no list.
A worker that stated no model left no list by stating its first: its entries stay.
A next life whose row moves any other fact is taken out too: a wire, who dials it, what it states for a hard demand, a label.
A request that took the old life could find its entries there and no place.
An engine id with a value, which a health loop writes among the labels, is not compared: a worker's object holds it as no label.
An engine id with no value is a label like any other, and is compared.
A spec that changes a model's `index` entry changes what the tree that stands is held to from its next pass on, and nothing leaves at the apply.
A replica clears its trees and predictor records before serving a new leadership term, so a cache flush served by another leader in between is never undone.

What it does not do.
A prompt is matched by its hashed head alone, 4,096 blocks by default: two prompts alike that far tie.
A frame can state a block so long that its blocks' tokens together pass 4,294,967,295: its match and its size are each read as that most.
A frame that states another block size than the spec's is counted at the spec's by the size's pass.
A frame of text whose window is no whole number of four bytes names no entry, and is named no holder.
A served text request's match is whole windows in bytes, where a gateway's string tree counts exact UTF-8 bytes.
A frame that names its worker writes no entry.
An entry is written at the decision, for the answer's first target: an answer that does not leave has written it, and a gateway that sends to a later target leaves the tree naming the first.
A replica's trees are its own: one that takes the lead holds nothing of what the leader before it sent.
A worker's entries leave at the pass behind its removal, so a worker registered at that address ahead of the pass loses what it was sent by then.
An engine that restarted into its next life is read as warm until each prefix is sent again: one cold run a prefix.
A frame that holds no whole block names no entry: it carries one hash and states fewer tokens than one block, as the hash table keys nothing of it under a tree index.
The tree's limit is the hash table's on a pair's side: an entry holds the blocks its gateway hashed, at the size its workers registered, where classic's tree reads the configured page.
So the two answers part where those sizes differ.

One change was made outside the Grand Central crate first **[built]**: classic's trees moved out of its policy object into one store type of the kv-index crate (`ModelTrees`), with no behaviour change.
Classic's policy object keeps its trees in that type.
The gateway keeps the trees it lends the engine in the same type **[built]**.

### 4.6 Who writes and who reads

| Structure | Written by | Read by classic | Read by the engine |
|---|---|---|---|
| a model's worker list | the registry, at each membership change | yes | yes, the same list |
| the worker object's state | health checker, load monitor, load guard (on a controller, the leases on file), outcomes | yes | yes, at each decision, and once more for each worker of a target the placement call tests behind the pick; the rows of a pair's decision and of an encode request's are filled with no read of it where every worker of their lists has published that it is available and no stage reads a count; every other decision over a list whose workers have all published so writes its rows ready too, and reads each count of the worker's own state; the follow of a key's settled pin on the short path reads its worker's object |
| `LoadSnapshot` | the load monitor | `least_load`, `cache_aware`, `power_of_two` | yes, the latest snapshot; a controller's deciding thread gives it with each request, where the document keeps no report |
| the index of cache events | the workers' event streams | `cache_aware` | yes, through `CacheIndex`; a controller lends its engine the index in its worker host's KV tables (`worker_host/kv_read.rs`) |
| the two trees | the deciding policy: classic's, or the engine inside the tree's walk | `cache_aware` | the host's own trees, lent: the token tree **[built]**, the string tree **[built]** |
