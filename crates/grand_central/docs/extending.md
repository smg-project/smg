# Extend the engine

A host can add policy code of its own in three ways.
This page covers each way, what a plugin is shown and what happens when one fails.

| Way | What you write | Where it runs |
|---|---|---|
| [A Rust stage](#register-a-rust-stage) | A `Filter`, a `Scorer` or a `Picker`, and its factory in the host's stage catalog. | In the host's own binary, trusted as a stock stage is. |
| [A WebAssembly component](#load-a-webassembly-component) | A component for the `smg:policy` package. | Inside the host, under a memory cap and a metered budget. |
| [A gRPC plugin](#call-a-grpc-plugin) | A `PolicyPlugin` service. | Behind a Unix socket, or TCP with mutual TLS. |

Host code loads both plugin kinds, and [Plugin inputs and fallback](#plugin-inputs-and-fallback) covers what they share.
A spec can name a loaded plugin of either kind: see [Name a plugin in a spec](#name-a-plugin-in-a-spec).
[The built-in stages](stages.md) lists the stock stages.
[Embed the engine](embedding.md) covers a host that decides in its own process.

## Register a Rust stage

Implement `Filter`, `Scorer` or `Picker`.
Add a factory to `StageRegistry::builtin()` and hand the catalog to `PolicySpec::validate_in`, `Controller::bind_with` or `service::controller::run`.
Each stage name is unique across the catalog.

| Call | It registers | Its entry in a spec |
|---|---|---|
| `scorer` | A scorer that takes a `weight` alone. | The bare name, at weight one, or `{ name: { weight: 2 } }`. |
| `scorer_with` | A scorer that reads parameters beside `weight`. | The bare name, or the name mapped to its parameters. |
| `filter` | A filter that takes no parameter. | The bare name. A map under it is refused. |
| `filter_with` | A filter that reads parameters. | The bare name, or `{ name: { .. } }`. |
| `picker` | A picker that takes no parameter. | The bare name. A map under it is refused. |
| `picker_with` | A picker that reads parameters. | The bare name, or `pick: { name: { .. } }`. |
| `plugin` | A loaded plugin, under the name it was loaded under. | The name under `plugins`, and at one place of a profile. |

- A factory handed to `scorer`, `filter` or `picker` runs once at a registration that finds its name free: its stage's name is checked there.
  It runs again where a validation reads an entry that names the stage, a dry run too.

- Under one of [the engine's own refusal names](#the-engines-own-refusal-names), such as `binding`, such a factory runs at registration alone: validation refuses a spec that names the stage.

- A factory handed to `scorer_with`, `filter_with` or `picker_with` does not run at registration.
  [A stage with parameters](#a-stage-with-parameters) says when it runs.

- Keep a factory's effects inside the stage it returns.

- A stage's `name()` must return the name it is registered under.
  `scorer`, `filter` and `picker` refuse another name at registration.
  Validation refuses it at every build, for all six calls.

### The engine's own refusal names

The engine sheds and declines requests under names of its own, which no stock stage bears.
The registry takes a host's stage under one of them.
Validation then refuses a spec that names that stage.
`engine::refuses_under` says whether a name is one, and a later release can keep more.

| Name | Name | Name | Name |
|---|---|---|---|
| `wires` | `subset-hint` | `places` | `target-worker` |
| `binding` | `vision` | `references` | `pipeline` |
| `context-window` | `decoding` | `affinity-column` | `written-rows` |
| `none` | `partners` | `partnered` | `prefill-gone` |
| `encoders` | `encode-vision` | `ec-compatible` | `encode-media` |
| `decode-vision` | `encode-column` | `encode-scope` | `decode-later` |
| `encode-items` | `admits` | `budget` | `controller` |
| `profile-override` | `shadow-frames` | `binding-labels` | `admission` |
| `admission-closed` | `admission-limit` | `realtime` | `admission-preempted` |
| `cache-partition` | | | |

### What a host says on its catalog

A catalog also says what its host does for a request.
The validator takes a field of this kind over a catalog that says so.
Over any other it refuses the field as not in this build.

| Call | What the host owes | The field it opens |
|---|---|---|
| `naming_profiles` | It places a request that names a profile with `InProcess::place_overriding`, or asks its controller with `InProcess::place_asked_overriding`, and hands that call the name. | `override: allowed` on a binding. |
| `naming_peers` | It asks `InProcess::peer_source` as it sends a request to its worker, and sends the peer's name with it. It keeps an index of its workers' cache events. | `peer_reads` in an `index` entry. |
| `sending_copies` | It asks `InProcess::copied_under` at a request's first send, and sends the copy to a worker that a second engine under `PolicySpec::for_copies` picks. [The embedding page](embedding.md#keys-and-compare-profiles-a-hosts-calls) has the steps. | `shadow` on a binding. |
| `issuing_session_ids` | It lends each request an `engine::IssuedSession` in `PlaceRequest::issued_session`, which names the header that holds its own id of the request. It hands the issued id to its client. | `issue_session_id` in a sessions rule. |
| `stating_tenants` | It states each request's tenant in `PlaceRequest::tenant`, as its own check of the caller resolved it, or the tenant's fingerprint in `PlaceRequest::tenant_hash`. | `match.tenant` on a binding, a canary by `tenants`, and a named tenant's `priority` or `max_priority`. |
| `stating_hosts` | It states how many hosts decide alone under the spec, itself among them, with `InProcess::set_hosts`: ahead of its first request, and again as the count moves. | `share: auto` follows the count. Before the first count, load limits allow one request and rate limits stay shut. Without `stating_hosts` or `finding_share`, the host takes the whole. |
| `finding_share` | It counts worker load on every route (as in `counting_worker_load`), hands in its load feed (`set_loads`, publishing at least every 25 s), and runs the engine's task. | `share: auto` follows own in-flight over reported running and waiting at 16 in flight (gaps over 25 s reset timers), warning under 60%; ignored beside `stating_hosts` or copies. |
| `lending_rings` | It hands every request a ring places its ring and the request's place on it, in `PlaceRequest::ring`. | No field. It lifts a bound: in a profile the lent ring places, `prefix_tokens` and the view's `boundaries` are held to no block. |
| `holding_labels` | It decides every request through the engine over worker lists (`InProcess`). That engine holds a binding's requests to the workers that carry its labels. | `labels` on a binding. |
| `keying_by_binding` | It reads the key by binding through `InProcess::place`, `InProcess::place_overriding`, or `AppliedSpec::key_sources_of` in its own maker. | Beside a match on a request fact, bindings that can take the same request may read different keys through their `sessions` rules. |
| `asking_by_placing_calls` | It asks the engine by the placing calls alone: `InProcess::place`, `InProcess::place_by`, `InProcess::place_overriding`, `InProcess::place_asked`, `InProcess::place_asked_overriding` and what their answers hand on. No maker of its own makes a request. | What its sum opens: what `keying_by_binding` and `following_first_decisions` open, and what its three words with no call of their own open, below. |
| `following_first_decisions` | It asks a pair's later decode with what its first decision held. The placing calls do so, and `PairLists::decide` with the pair's target. Over worker ids, `Engine::decide_decode_held` takes its seed. | `canary` on a `pd-pair` or an `epd` binding. |
| `holding_requests` | It keeps a request that an admission holds, with its connection, until the request's turn. Then it asks the engine again with the ticket. | `scheduler` on an admission. The engine over worker lists then holds a request of a held band and answers its ticket (`Unplaced::Held`). |
| `answering_refusal_blocks` | It lends each placing call an empty cell, `PlaceRequest::refusal_block_kept`, and answers a refused request by the block that `PlaceRequest::refusal_block` reads: its status, and its headers added. | `refusal` on a rate limit or a scheduler of an admission that a binding names. |
| `counting_worker_load` | It keeps a `WorkerLoadGuard` on the worker from dispatch until completion (via `Placed::guard` / `Placed::ahead`, `Unsent::ahead` for a pair's prefill, or `Placement::guard` / `Placement::guard_ahead`) for every route sharing the pool. | `candidate.in_flight` in a `single` or `prefill` load limit of an admission that a binding names. |
| `asking_controller` | It forwards decisions to a standalone controller over the wire. | No field. A load-limited spec keeps its priority table for frames sent before a push. |

Each call takes the catalog by value, and a catalog can say more than one, as in `StageRegistry::builtin().stating_tenants().lending_rings()`.
`naming_profiles`, `naming_peers`, `sending_copies`, `issuing_session_ids`, `holding_labels`, `holding_requests`, `answering_refusal_blocks`, `counting_worker_load`, `asking_controller` and `asking_by_placing_calls` are in a build with the `in-process` feature, as the engine over worker lists is.

The SMG gateway says `lending_rings`, `asking_by_placing_calls`, `holding_labels`, `naming_profiles`, `issuing_session_ids` and `stating_tenants`, and `holding_requests` where its priority scheduler is off.
It also declares `answering_refusal_blocks` and applies the block to rate limits, full queues and queue timeouts.
When deciding in its own process, it says `counting_worker_load` and `naming_peers`, and `sending_copies` where its HTTP router serves single workers; under a controller address it says `asking_controller` instead.

The standalone service declares `stating_tenants`, `holding_labels`, `keying_by_binding`, `naming_profiles`, `issuing_session_ids`, `holding_requests`, `sending_copies` and `answering_refusal_blocks` over every catalog.
Its clients' frames state the tenant, requested priority and key, and it decides every frame through that engine.
For a custom `refusal` block on a rate limit, scheduler or `has-capacity` filter, the controller sends the block on `Decision.refusal`.
A gateway that sends no copies clears `sending_copies` from a catalog it is handed.
The service holds no worker load guards and clears `counting_worker_load` and `asking_controller`, so it refuses `candidate.in_flight` on a named admission.

`stating_tenants` is said of every request the host places, under any plan.
A pair's request and an encode request state their tenant too, and a `pd-pair` or an `epd` binding matches by it.
Every catalog accepts a binding's `match.priority`, which reads the [band after the tenant's cap](policy-spec.md#tenants).

The SMG gateway's own table says `stating_hosts` where it runs a mesh or its Kubernetes discovery names a router selector (`--router-selector`), and the standalone service does not say it.
With neither and no controller address, the gateway says `finding_share` instead.
The reader of a controller's pushes says `stating_hosts` for its host: [A pushed policy spec](service.md#a-pushed-policy-spec) has the rule.

`asking_by_placing_calls` is a sum.
It says each word the placing calls keep with nothing more asked of their host.

Today those are `keying_by_binding`, `following_first_decisions` and three words with no call of their own.
By the first the engine over worker lists keeps a table of holders for each profile that reads rows of its own, so one model takes two such profiles.
By the second each request states its place on a lent ring by the profile that decides it: a canary's own, and one of two ring rules for one model.
By the third it takes each request's estimated uncached tokens, ahead of the request's binding, so a binding matches by `match.uncached_tokens`.

A host that links the library runs unscheduled `load_limits` and rate limits under every catalog, and a written `scheduler` where its catalog says `holding_requests`.
This holds there in this build:

- `InProcess::admission_counts` tells the host each admission's counts, by band and by answer.
  `InProcess::admission_load_limits` tells each load limit's sums over the workers it counts, which judge no request: their loads, their ceilings and their number.
  `InProcess::render_series` writes both as a scrape's text, and the engine logs a load limit's turns.

- A placing call judges its request once, at its first ask.
  A stage may place a request, or ask a decision, from inside a decision of its thread.
  Such a request is judged at the first ask of its own call.

- A limit charges a request ahead of its admission's judge and hold, in the same call and once.
  `InProcess::render_series` writes a limit's three families beside the others.
  The engine's sweep drops the counters that have filled again, and says a limit's warnings.

- A limit of tokens charges the size that the host states of a request's body, `PlaceRequest::body_tokens`.
  A request that states none is charged one request and no token.

- A limit of tokens trues a request up at its lease's end, so the pick of a request that it charges takes a lease.
  An end that states `Outcome::tokens_in` or `Outcome::tokens_out` settles each limit that charged the request.
  A pair settles at its decode's end.

- An end that is not `TransportClass::Ok` refunds no input and confirms no cached estimate: it takes the output and any prompt overrun.
  A handle dropped with counts and no report ends `TransportClass::Cancelled`.

- Under such a spec a placement that holds a lease asks its host for the request's end.
  `Placement::owes_events` answers `true`, and the handle of `RequestEnd::of` is not empty.
  The host states the request's counts through it, `RequestEnd::add_tokens`, ahead of its report.

- An end gives tokens back only where the engine knows that the limits in force charged its request.
  It knows so at a later decision of the request's first call.
  So it is at the first decision of a ticket's turn, under the spec that issued its ticket.

- Behind a pushed spec, it knows so for each limit that charged the ticket and that the push carried over.

- A retry is given no tokens back, and pays what it used beyond the size it states.
  So does an ask that states `PlaceRequest::asked_again`.

- So does a ticket's turn behind a pushed spec where an ask of it was charged with a cached part.
  So does the turn of a request that was put out and queued again.

- A request that no limit of tokens charges is placed and leased as under a spec that states none.
  Its binding names no admission, or one whose limits count no token.
  It keeps its pick or its draw ahead of a request's making, and holds no lease for the limit.

- A request that follows its key's settled pin ahead of its making is one of them: its binding names no admission that is on.

- The charge of a single request is kept under its seed until that end.
  A host that makes its own requests states a seed of its own for each, `RequestFacts::seed`: two requests under one seed at once share one record.

- A request over a budget in `enforce` is refused at that charge, ahead of the hold: it takes no ticket.
  The placing call answers `Unplaced::Shed` with the reason `FlowLimit`, under the name `admission-limit`.
  Its retry hint is the wait in seconds, and zero says that no retry helps.

- A request that hands a ticket back at the ticket's turn is charged no second time.
  One that hands back any other ticket is a new arrival to the limits.
  The hold takes it for one too, but answers again a ticket of its own admission that still waits.

- `InProcess::decide_at` and `PairLists::decide` judge and charge at each decision.
  A host that asks one again for the same request states a later attempt, or the request is judged and charged again.
  `PairLists::decide` takes no hold step and keeps no booking: it issues no lease.

- A pair that `PairLists::decide` decides is never trued up: no lease tells its end.
  Nor is it charged a token at its decision: that call states no size of its body.
  So no budget of tokens takes anything of it, of every kind or of one.

- A host that places a request again at one attempt, with no ticket, states `PlaceRequest::asked_again`.
  That ask is charged, judged, counted and held nowhere, and without the word the request is judged and charged again.

- A host that decides over rows of its own, by `Engine::decide` or `Engine::decide_pair`, has no request judged or charged.

- The engine's own task feeds the load limits each load snapshot.
  Where a host does not spawn it, a load limit that reads a `load.` name takes no report behind its list's first ask.
  A held band's request soon waits out its ticket there.

- A load limit lets a send go where its request ends, and the request's placement tells that end.
  A placement tells it by the outcome its host reports, and by its drop where its host reported none.

- A host keeps a request's placement, or the load guard that holds it, until the request has ended.
  A placement dropped at its send ends the send there, and the load limit then reads less than its workers hold.

- A host that says no word of its request tells no end: its load limits count each send until a report states it.
  So does a load limit whose side's profile sets `sent_ttl_ms`: it counts each send to that limit, whatever its host tells.

- A sessions rule can keep a pick from its profile (`rule_placed: untold`).
  Such a pick leaves its load limit at its request's end too: the admissions count it in a tally of their own.

- A worker list's load limits are those of the model the list was first asked for.
  A request of another model over the same list is not judged.

A word joins the sum only where those calls keep it by themselves, and a case through `InProcess::place` shows it.
From that landing every host that says the sum takes what the word opens.
A host with a maker or rows of its own says each word it keeps, by that word's own call.

One entry is handed no first decision: `Engine::decide_decode`.
A host that decides a later decode by it does not say `following_first_decisions`.
The standalone service says the word of itself, over every catalog.
It decides a later decode off a file of leases, which keeps whether the canary took the pair.

The policy spec has the rules of [the two fields](policy-spec.md#the-tenant-and-the-priority-band), of [a binding's labels](policy-spec.md#the-workers-labels), of [a request that names its profile](policy-spec.md#a-request-that-names-its-profile) and of [a sessions rule beside a match](policy-spec.md#sessions).
It has those of [a pair's canary](policy-spec.md#a-canary-profile) and of [an issued id](policy-spec.md#a-session-id-the-engine-issues) too.

A lent ring places a profile whose scorers read a ring at one `prefix_tokens` and which no binding names as a compare profile.
Any other profile keys by its own blocks, and its depths are held to them.
A compare profile is held by its name alone, at its live profile's own depth too.

### What a host says a spec cannot hold

The validator asks what callers a host can serve after the host's judge and before its own checks.
This applies at every door that validates over the catalog.

| Call | What the host says | What the validator refuses |
|---|---|---|
| `resolving_callers` | `Callers::tenant` answers why no request can belong to a given tenant. | An unreachable tenant in `tenants`, `match.tenant` or `canary.tenants`, by the field's path, its value and the host's reason. |

- The validator asks about each binding's `match.tenant`, then its canary's tenants, binding by binding.
  It asks about the named ids under `tenants` last.
  A pair's binding is asked as a single's is.

- A question of `Callers` that its host does not write answers nothing.
  A catalog without `resolving_callers` is asked nothing here.

- A later `resolving_callers` replaces the answers before it.

- The SMG gateway calls `resolving_callers`.
  It checks tenant keys against four forms and takes priority ranges over the spec's own numbers.

- The gateway's answers replace any on a table its host hands it.
  That host refuses more by its own judge, which stays.

### A host's own check of a spec

A catalog can carry its host's own judge of a spec: `StageRegistry::builtin().judged_by(|spec| ...)`.
The judge refuses a spec for a reason the crate cannot know, such as a field no request of that host can hold.

- The validator asks the judge first, ahead of its own checks, at every door that validates over the catalog.

- The doors are a start and a later spec (`validate_in`), and the operator door's `apply`, `enforce`, `dry_run` and `roll_back`.

- A stored spec and a leader's generation are judged as they enter.
  So are `dry_run_against` and a spec a controller pushes (`service::client::apply_pushes`).

- A refusal reads as the validator's own, in the judge's words.
  A door that counts a refusal counts it, and the spec in force stays.

- The judge sees the spec as it was read, with nothing checked yet.
  It can be asked on any thread, and more than once a spec.

- At the operator door, a stored spec, a rollback and a push, the spec's `generation` is the number the door wrote.

- It is asked of the standing spec again, of a stored spec and of a rollback too.

- A spec that lets a request name its profile is validated once more for each such profile, and the judge is asked each time.

- A refusal there leaves that profile out of those a request may name, and the spec stands.

- It reads the spec against its host's settings.
  It waits for nothing and takes no lock a request holds.

- A judge that panics is held where a door holds a spec's fault, as a stage's check that panics is.

- A judge builds no stage.
  A judged table keeps a profile's stages across specs as the same table with no judge does.

- A later `judged_by` replaces the judge.
  The stock catalog judges nothing, and no request reads the catalog.

- `judged_also_by` keeps the judge the catalog holds.
  That one is asked first, and the new one of a spec it took.

- The SMG gateway's catalog carries one.
  It refuses an admission with a written `scheduler` whose hold that gateway cannot keep.
  It says the two calls of the section above too, and the validator asks them behind its judge.

- A judge on a table its host hands the gateway stays, and is asked ahead of the gateway's and of those two calls.

### The example program

The [example program](../../../examples/grand-central) registers a scorer with `stages.scorer("pack", || Box::new(Pack))?`.
The scorer favors workers with more reported running requests.
Its spec names it in `score: [pack]`, and uses `not-overloaded` to steer away at the threshold.

```sh
cargo build --release --locked -p grand-central-example
target/release/grand-central-example --controller-id controller-0 \
  --spec-file examples/grand-central/policy.yaml
```

### A stage that draws

- A filter or a scorer you register opens a stream of its own where it draws: `Draw::for_stage(facts.seed, self.name())`.

- The seed's own stream is `Draw::new(facts.seed)`.
  `best` reads it between tied rows.

- A stage that draws one of two from that stream can draw the very number `best` draws between two tied rows.
  The two choices are then one draw, not two.

### A stage that reads no request

- A scorer or a picker you register is taken to read the request it is handed: `Scorer::reads_request` and `Picker::reads_request` answer yes by default.

- A stage that reads the request's seed and the decision's instant, and no other fact of the request, can answer no.
  The rows it is handed are no fact of the request.

- Where every scorer and the picker of a profile answer no, `InProcess::place` can decide a plain single request of that profile without building the request.
  The design's section 5.6 lists what else the place must hold.

- The stages are then handed the request's model, phase, seed, budget and prompt sizes and the decision's instant, and every other fact at its default.

- The engine reads the answer when it is built for a spec.
  A stage that answers no and reads another fact reads that default: nothing reports it.

### A host with a store of its own

- A host that holds a store of its own, with no controller around it, validates a spec over the same catalog.

- `AppliedSpec::validate_in(&document, &stages, &denied_headers)` returns the generation that `MemoryStore::apply` takes.

- The host numbers its specs with `generation`.
  The store takes a number above the one that stands, so it refuses a spec with no number.

### A stage with parameters

A stage can take settings of its own from the spec.
Register it with `scorer_with`, `filter_with` or `picker_with`.
The factory reads the entry's parameters into a type of its own and returns the stage, or refuses a value.

**A scorer.**

```rust
#[derive(Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct PreferWorker {
    preferred: u64,
}

impl Lifecycle for PreferWorker {}

impl Scorer for PreferWorker {
    fn name(&self) -> &'static str {
        "prefer-worker"
    }

    fn score(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        for (&row, score) in kept.iter().zip(out) {
            *score = if candidates[row as usize].id.0 == self.preferred {
                1.0
            } else {
                0.0
            };
        }
        TieBand::NORMALIZED
    }

    // True: a row's score reads that row alone.
    fn row_wise(&self) -> bool {
        true
    }

    // False: it only places, and turns no request away.
    fn refuses_by_reports(&self) -> bool {
        false
    }
}

stages.scorer_with("prefer-worker", |build| {
    Ok(Box::new(build.params::<PreferWorker>()?))
})?;
```

```text
score:
  - least-requests
  - prefer-worker: { preferred: 89, weight: 7 }
```

**A filter.**
Write its entry as the name mapped to its parameters.

```rust
#[derive(Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct MinFree {
    slots: u32,
}

impl Filter for MinFree {
    fn name(&self) -> &'static str {
        "min-free"
    }

    fn keep(&self, facts: &RequestFacts<'_>, candidate: &Candidate, _: &Constraints<'_>) -> bool {
        facts.in_flight(candidate).saturating_add(self.slots) <= 8
    }

    // True: its answer for a row reads that row alone.
    fn row_wise(&self) -> bool {
        true
    }
}

stages.filter_with("min-free", |build| {
    let rule: MinFree = build.params()?;
    if rule.slots == 0 {
        return Err(StageError::bad("slots", rule.slots, "above zero"));
    }
    Ok(Box::new(rule))
})?;
```

```text
filter:
  - healthy
  - min-free: { slots: 2 }
```

**A picker.**
Write the pick entry as the name mapped to its parameters.

```rust
#[derive(Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct PastFirst {
    rows: u32,
}

impl Lifecycle for PastFirst {}

impl Picker for PastFirst {
    fn name(&self) -> &'static str {
        "past-first"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        let from = (self.rows as usize).min(kept.len());
        Best.pick(facts, candidates, &kept[from..], &scores[from..], band, out);
    }

    // True where it passes over no row: it then takes the best of every row.
    fn takes_best(&self) -> bool {
        self.rows == 0
    }

    // False: it declines only where it passes over every row, and reads no report.
    fn refuses_by_reports(&self) -> bool {
        false
    }
}

stages.picker_with("past-first", |build| {
    let rule: PastFirst = build.params()?;
    if rule.rows > 2 {
        return Err(StageError::bad("rows", rule.rows, "at most 2"));
    }
    Ok(Box::new(rule))
})?;
```

```text
pick:
  past-first: { rows: 1 }
```

**The rules the three kinds share.**

- A bare name hands the factory an empty map.

- A scorer's factory and a filter's run once for each entry that names the stage, as a validation reaches it: at a start, an apply or a dry run.
  A picker's runs likewise, once for each profile that names it.

- Under one of the engine's own refusal names such a factory runs for none.

- For `scorer_with`, `filter_with` and `picker_with`, a name mapped to a value that is no map is refused ahead of the factory.
  So is a `scorer_with` entry whose `weight` is not a finite number above zero.

- A value the factory refuses with `StageError::bad` is reported at its field's path in the spec.
  A refusal by `StageError::other` is reported at the stage's own path, which ends at its name.
  So is a parameter's deserialization error that the factory passes on.

- Put `#[serde(deny_unknown_fields)]` on the parameters' type.
  Without it a struct like those above ignores a misspelled key: a field with a default takes it, and a required field is reported missing.

- The keys of a parameter map carry no order.
  The factory reads them in key order, and two files that differ in that order alone have one digest.
  A key written twice is refused.

- A stage is asked what it needs while the spec that names it is built, and not at a decision.
  The engine keeps the answer, so a stage's `needs` must give the same answer every time.

**Where the three kinds part.**

| What | A scorer | A filter | A picker |
|---|---|---|---|
| The map its factory gets | The entry's map less `weight`, which is the profile's. | The whole map: a filter has no weight. | The whole map: a picker has no weight. |
| The path of a value refused with `StageError::bad` | `profiles.<profile>.score[<index>].<name>.<field>` | `profiles.<profile>.filter[<index>].<name>.<field>` | `profiles.<profile>.pick.<name>.<field>` |
| Stock stages that take parameters | Every stock scorer: its `weight` at least. | `has-room` alone. | `best`, which takes `sample`, and `best-with-temperature`, which requires `temperature`. |

- Whatever a spec writes under a stock stage that takes no parameter is refused.

- A Rust caller that makes a `ProfileSpec` by `ProfileSpec::of(pick)` and assigns its filters holds them as `document::FilterSpec`.
  `"healthy".into()` reads as before.
  A `String` pushed or compared does not: use `.into()` and `FilterSpec::name()`.

- A Rust caller that matches on `document::PickSpec` adds a wildcard arm: the type is non-exhaustive and holds `Added`.

### What a stage costs

Over a large pool the engine decides many requests without a pass over every worker.
It does so only where each stage of the profile says it may.
Each of the three stages above says so in one method, which answers `false` by default.
One stage that keeps the default gives up, for its whole profile, what the table's last column names.

| Method | A stage answers `true` where | What the answer spares |
|---|---|---|
| `Scorer::row_wise` | It scores a row from that row alone, whichever rows it is handed and in whatever order. | The pass over every worker, under a picker that draws first, as `power-of-two` and `best` with a sample do. |
| `Filter::row_wise` | It keeps or drops a row by that row alone, and answers the same however often it is asked. | That pass, and the pass under a hash ring that places a keyed request by itself. |
| `Picker::takes_best` | It compares every row it is handed and takes the best scores among them, in their order. It draws between equal scores alone. | The pass where `consistent-hash` is the profile's one scorer. Under any other scorer its profile reads every worker. |

One more method costs on a served controller alone.
`refuses_by_reports` answers `true` by default.
A stage that only places, or refuses by nothing its gateways report, answers `false`, as the scorer and the picker above do.
The filter above refuses by a count of requests in flight, so it keeps the default.
Where one stage keeps the default, the controller applies its gateways' late reports ahead of each decision.

One more method costs a request that states a route's rule, in a host's own process.
`Scorer::orders_by_its_rows` answers `false` by default.
A scorer answers `true` where the order it gives two workers can turn on a third.
Such a scorer sets a worker against a mean, a least or another figure it takes over every row it is handed.

A single request that states a rule is then decided among the workers the rule takes, so the figure counts no worker the request cannot be sent to.
That costs one call of the rule for each worker of the list, ahead of the first decision, as under a picker that takes turns.
The stock `prefix-affinity`, `warmup-slice`, `least-load` and `resident-work` answer `true`.
So does `least-cost` where its `unreported` says `over-least`, or its `margin` is above zero.
So does `consistent-hash` where it sets `bounded_load`.

A stock picker that draws two workers spares a first attempt with no demand and no budget that cost: the draw asks the rule of the workers it lands on.
It does so in a spec whose every single place is such a draw under no load limit, over sixteen workers or more, none of several ranks.

A pair and an encode request that state a rule are held the same way, where the scorer orders a prefill's rows or a decode's (`orders_at`).
That costs one call of the rule for each prefill and for each decode, ahead of the first decision.
The stock `bucket` answers `true` too, and it orders a prefill's rows alone.
A stock picker that draws two workers is the exception: under it no scorer holds a pair, and the rule is asked of the pick.

The engine build reads that hint per phase through `Scorer::orders_by_its_rows_at`, which defaults to `orders_by_its_rows() && orders_at(phase)`.
A plugin's scorer answers as its fallback does, at the phases the fallback orders, and an adapter over a `Box<dyn Scorer>` forwards both `orders_by_its_rows` and `orders_by_its_rows_at`.

These methods may move behind one `hints()` value before the first release.
[`best` with a sample](stages.md#best-with-a-sample) lists the stock scorers that work on a draw.

The first table counts the instructions of one decision: a single request's, and a pair's in its last three rows.
Each row is a cell of the `in_process` benchmark, counted under callgrind as [the head of its file](../benches/in_process.rs) says.
A count is the median of three runs.
A silent stage is the stage shown above with none of these methods.

| Profile | Cell | 8 workers | 64 workers | 512 workers |
|---|---|---|---|---|
| The `power_of_two` preset | `power_of_two` | 3,659 | 3,688 | 3,727 |
| With the scorer, silent | `host_scorer` | 4,828 | 14,036 | 87,701 |
| With the scorer as shown | `host_scorer_hinted` | 3,872 | 3,901 | 3,940 |
| The `consistent_hashing` preset | `consistent_hashing` | 3,258 | 3,388 | 3,520 |
| With the filter, silent | `host_filter` | 4,487 | 16,632 | 113,011 |
| With the filter as shown | `host_filter_hinted` | 3,597 | 3,727 | 3,859 |
| The picker in the place of `best`, silent | `host_picker` | 3,971 | 14,530 | 98,175 |
| The picker in the place of `best`, at `rows: 0` | `host_picker_hinted` | 3,243 | 3,373 | 3,505 |
| With the scorer as shown | `host_scorer_keyed` | 4,245 | 15,737 | 106,807 |
| The `least_load` preset | `least_load` | 5,942 | 25,032 | 172,367 |
| With the scorer as shown | `host_scorer_whole` | 6,238 | 26,258 | 181,663 |
| A pair under `power_of_two` | `pair_power_of_two` | 7,983 | 9,120 | 19,010 |
| With the scorer on both sides, silent | `pair_host_scorer` | 11,590 | 38,689 | 255,767 |
| With the scorer on both sides, as shown | `pair_host_scorer_hinted` | 8,415 | 9,552 | 19,442 |

- `least_load` reads every worker for each request.
  A stage beside it costs its own work, whatever its method answers.

- The hash ring's scorer places a keyed request by itself while it is its profile's one scorer.
  A second scorer ends that, whatever its method answers.

- The counts move as the engine does.
  Between two runs of one build a cell moves by under twenty instructions.
  Run the cells to read them on your build.

A plugin's decision is timed.
The second table gives the nanoseconds of one decision whose three stages are one plugin, beside the same profile out of built-in stages.
Read each row against the row of built-in stages: a time holds for the machine that measured it.

| Profile | Benchmark id | 8 workers | 64 workers | 512 workers |
|---|---|---|---|---|
| Built-in stages | `policy_wasm/native/<n>` | 116 | 351 | 2,450 |
| A WebAssembly component of the `policy-packed` world | `policy_wasm/decide/packed/<n>` | 2,250 | 3,650 | 14,300 |
| A WebAssembly component of the `policy` world | `policy_wasm/decide/record/<n>` | 4,140 | 16,000 | 112,000 |
| A gRPC plugin over a Unix socket | `policy_grpc/decide/all/<n>` | 43,600 | 63,800 | 203,000 |

The gRPC benchmark times the same floor as `policy_grpc/native/<n>`.

### What a factory can ask

A factory of the three `_with` calls takes a build context, `StageBuild`.
It reads its parameters there, and it can ask two things more.

| Call | What it hands |
|---|---|
| `build.dispatch_credit()` | The profile's tally of sends, a `DispatchCredit`. |
| `build.signal_column(name)` | The column of a signal the spec declares. [Named signals](#named-signals) covers it. |

**The tally of sends.**

- A factory of any of the three `_with` calls can call `build.dispatch_credit()`.
  The tally holds the host's sends to each row that still count, as the rules below say.

- A profile may set `sent_ttl_ms` or `sent_report_delay_ms` only where one of its stages or a bound admission load limit reads the tally.
  Otherwise the validator refuses the field.

- The stage reads a row's `CreditedDispatches { requests, tokens, unsized_requests, estimated_tokens }` with `read`.

- `tokens` holds the prompt tokens the sends stated, each send's count held under 2^30.
  `unsized_requests` counts the sends that stated none, and the stage chooses their price.

- `estimated_tokens` is one price: the text bytes the host stated for each such send, over four, summed.

- The type is open to further numbers: code outside the crate reads the fields and matches them with `..`.

- A scorer that takes that price reads the pair `DispatchCounts { requests, tokens }` with `pass(facts).counts(row)`.
  Its `tokens` are the stated ones and the estimates together, as the `sent.` terms read them.

- As a rule a read that releases no sends reads three words for each row that holds sends, where the whole read reads four.

**When a send stops counting.**

- A send is a dispatch the host reports.

- As a rule it stops counting at a report of the row sampled at or after it, or at the profile's `sent_ttl_ms`.

- Membership words end it too, among them a removal, a replacement or a resize of the row's worker and a join told of it.

- Where the profile sets `sent_report_delay_ms`, the report that ends a send is sampled at least that long after it.

- In a standalone controller's decision the report is its load monitor's, kept after the load task tells any stage that keeps reports.

- A row folds what stands past 8,192 entries: its newest sends keep an entry each, and one or two folds hold the older ones.
  A folded send counts on, and stops counting when the newest send of its fold does.

- `DispatchCreditPass::sends` hands the sends that have an entry of their own and no folded send.

- A row with 49,152 folded sends folds no more: where it would fold, it lets go the oldest sends outside its folds, down to 8,192 of them.

### Named signals

A stage can read a named value that the spec declares under `signals`.
The factory asks the build context for the signal's column and the stage keeps it.
In a decision the stage reads a row's value with `SignalColumn::read(facts, row)`.

```rust
stages.scorer_with("least-pending", |build| {
    let pending = build.signal_column("pending_tokens")?;
    Ok(Box::new(LeastPending { pending }))
})?;
```

- The read returns `None` when the decision's facts hold no cells, when the row has no value, and when the value is older than the signal's `max_age_ms`.

- A filter registered with `filter_with` resolves a column the same way, and so does a picker registered with `picker_with`.
  A stage registered with `scorer`, `filter` or `picker` resolves none.

- A stage that keeps a column sets `signal_cells` in the `Needs` it declares.
  Validation holds the two together: it refuses a stage whose factory resolved a column without the need, and one that sets the need where its factory resolved none.

- For a name the spec does not declare, `signal_column` returns an error.
  A factory that passes it on with `?` has its stage refused at the stage's entry.

**A host that asks `Engine::decide` itself builds the cells.**

- It hands the values beside the rows: `RequestFacts::signal_cells` for a single pool, `PairPools::prefill_signal_cells` and `PairPools::decode_signal_cells` for a pair, and `EncodePool::signal_cells` for the encoders.

- A pair decision and an encode pair read each pool's cells: cells on the request are not read there.

- `SignalCells::new(cells, signals)` takes one cell per declared signal for each row.
  The cells stand in the rows' order, with a row's cells in the order of the names.

- `AppliedSpec::signal_columns()` lists the declared signals in that order.

- A `SignalCells` owns its cells.
  A host keeps the one it built and refills it in place through `cells_mut()`: it builds no new one for a decision.

- The count of cells per row stays as built.
  For a spec that declares another count of signals, build a new `SignalCells`, which can take the old one's `Vec`.
  A spec that declares no signal needs no cells.

- A value is finite, of magnitude at most 1e15.
  Where a host has none, or its source states one outside that bound, it writes `SignalCell::NONE`.
  It makes every other cell by `SignalCell::of(value, sampled_at_micros)`, which checks nothing.

**`InProcess` makes the cells for you.**

- A worker's load report can state values by name, pushed or polled.
  The engine reads the ones the spec declares, where the report states them under the declared unit.

- The two fixed token counts are offered under `kv_tokens_used` and `kv_tokens_capacity`, in `tokens`.

- A host of `InProcess` builds no cells, for a single request, for a pair or for an encode request.
  That engine reads the values in the load snapshot its decision holds.
  Where the request's profile reads a named signal, cells on the request are set aside.

- Each side of a pair reads its own list.
  An encode request decided over its three lists reads them a side too: its pair's two sides as a pair's, and its encode side from its encoder list.

- The encode side reads them where the encode profile of its pair's binding reads a named signal.

- That engine honours a value's own age and its signal's `max_age_ms`.
  The bounds of a report's list are kept where the list is read off the wire.

- A decision of that engine reads what its snapshot's reports state.
  So a pushed record that leaves a name out reads as no value until a report states it again.

- The two fixed token counts are the worker's report's to keep.
  Behind a record that leaves one out, a rank is still read its last stated count, until the signal's `max_age_ms`.

**A worker of several ranks under `InProcess`.**

- A worker object that stands for several ranks reads one value a name.
  Its ranks' values are made one as `across_ranks` says, under the oldest sample among them: the worker's report states each rank's own sample instant.

- Its report is read where it lists as many ranks as the worker's registration states it stands for: its `dp_size`, with no rank of its own.

- A report of several ranks is read of no other worker, and a report that lists fewer ranks than it counts gives no value.

- A report of one rank is read as the worker's whole.
  So the first record of a worker of several ranks stands for it until a second rank's record.

- A worker registered one row a rank reads each rank's own values, pushed or polled.

**What to expect of a value.**

- A value is as old as its report.
  A value reported with its own age is that much older.

- The stock controller's load monitor dates a polled report when it takes the answer in.

- It takes a group's answers in by batches.
  So a report can be dated some 20 ms after its answer came, and more on a busy host.

- A polled report that keeps a rank's pushed record takes the earlier of two instants.
  One is the poll's own.
  The other is the newest kept record's, of a rank that has reported where one has.
  Each kept rank keeps its own record's instant.

- While a worker's ranks are renumbered, a polled report that reads none of the poll's own ranks takes the second instant alone.

- Where one row's report lists several ranks, the row has a value only where every rank it lists states the name under one unit.
  The listed values are then made one as `across_ranks` says, under the oldest sample among them.

- A worker that pushes its load dates each rank by that rank's own record.
  So a rank that stops reporting ends the row's value once its last record is older than `max_age_ms`.

- A report offers the two fixed counts as `kv_tokens_used` and `kv_tokens_capacity` where its source states them, zero too.
  A rank with no token capacity offers neither fixed count.
  A value its list states under one of the two names stands in the fixed count's place.

- A worker that pushes its load also offers a count its record leaves out, for each of its ranks: the count as that rank last stated it.
  That count carries the age the monitor measures since that statement, rounded up to a millisecond and cut at 4,294,967,295 ms.

- So declare `max_age_ms` on a signal that reads one of the two counts.

- A metrics scrape states no value by name.

- A report's list off the wire is held to the worker crate's bounds: a pushed record's where the record is read, a polled answer's where the load monitor takes it.

- Those are its first 64 entries, each with a name of 1 to 63 bytes, a unit of at most 31 bytes and a finite value.
  Of a name stated twice, the first entry inside the bounds stands.

- The controller counts what its own poll leaves out in `smg_grand_central_load_values_dropped_total`.

**Values behind a change of lead.**

- Values are not replicated, and neither are load reports or overload verdicts.
  A controller that follows holds none, and a lead's reports end with the lead.

- A controller that takes the lead starts its load monitor empty, and its first poll goes out at the start.

- Until that poll lands, or the first load record on a worker's stream, a spec that reads them decides by each stage's fallback.
  No worker reads overloaded until then.

- One exception stands until the worker crate's stop awaits every poll loop.
  A registration, a removal or a change of interval can retire a loop just ahead of a lead's end.
  That loop can still publish its reports and write its verdicts behind that end.

- They stand through the follow.
  A decision admitted in the instant before the next start clears them reads them.

- Another stands too: a replica that loses the lead and takes it again before its monitor reads the loss keeps the monitor, and what it holds.

### The schema and the validator

- The stock schema takes any stage name, written bare or mapped to an object.
  It lists the stock names a spec can write bare as examples of each entry.

- Validate an extended spec against the host's catalog: the validator refuses a name the catalog does not hold.
  Its refusal carries the path of the field that names the stage, such as `profiles.<profile>.score`.

- The standalone controller serves a stage that declares a need for the full lifecycle.
  It reports each lease's issue, dispatch, completion and release.

### What a stateful stage hears

- Stateful scorers and pickers can observe issue, dispatch, completion, release, membership and signals when the host supplies them.

- The engine tells a stage the issue, the dispatch, the completion and the release only where the stage names the word's kind (`Lifecycle::hears`).
  By default a stage that declares `needs_lifecycle` names every one, and another names none.

- The engine reads a scorer's or a picker's answer when the engine is built for a spec.
  A stage whose answer changes later is told by its first answer still.

- A fallback stage is the exception.
  A plugin's scorer or picker adapter passes it each word the adapter is told, whatever the fallback names, unless the plugin's own call at that word panics.

- A stage that observes membership may be told a join again of a worker that stands, and a leave of a worker it did not hear join.
  A stage takes each word as a statement of what stands.

- Where the host handed a registry, `InProcess::apply` tells the scorers and pickers it builds new the workers that stand there: each as joined, then the list of them.
  A stage behind one that panics at a word does not hear that word.

- The call tells a stage kept from the spec before none of them again.
  [A later spec](embedding.md#a-later-spec) has the rules.

- A stage built anew hears no more of a lease issued before it.
  A stage that forwards to something that outlives it names the part that forwards (`Lifecycle::lasting_part`), and that part hears on.

- A plugin's scorer or picker that forwards names such a part.
  Behind a spec that builds it anew, the plugin still hears the end of a lease it heard issued: [What a new spec keeps](guarantees.md#what-a-new-spec-keeps).

- A host stage wrapping a plugin's scorer or picker must visit that inner stage and its forwarded events in `Lifecycle::forwards_to`.
  The default visits `lasting_part` with `EventSet::ALL`, which skips a quiet adapter's fallback when sizing sends and hides narrower forwarding on reload.

- Use `Forwarding::stage` for a single child or interchangeable siblings whose visit order does not matter.
  Use `Forwarding::slot` with a stable slot id when siblings play distinct roles, so swapping their forwarded events triggers a rebuild regardless of traversal order.

- A scorer of your own has a place for a pick's overlap too: `Scorer::states_overlap` and `Scorer::said`.
  Both have a default that says nothing, and no entry of the engine asks them now.

**A stage that keeps load reports.**

- A stage that keeps a number of each worker's load report says so through `Lifecycle::keeps_loads`.
  Its host then tells it the reports through `Lifecycle::on_signal`.

- `InProcess` tells a stage that does not say so no report, and no stock stage says so.

- A plugin's scorer or picker says so where its fallback stage does.
  It reads the fallback's answer once, where it is made.
  A load report told to such a stage goes to the fallback alone: the plugin hears none of it.

- A standalone controller delivers each worker's new report from its load task, across worker updates and spec reloads, before keeping that snapshot for decisions.

- On a controller, `keeps_loads` callbacks run serially outside the holder's turn and store locks.
  Reading worker rows from `on_signal` does not deadlock concurrent writes, though blocking delays later callbacks.

- At each load snapshot it takes, `InProcess` tells the reports whose sample instant is new, before it keeps the snapshot for its decisions.
  It tells them for the workers its task follows in the host's registry.

- In process the load signal names two more things: the report's sample instant and the named values the report states.

- `InProcess` states a report's named values under a spec in which a stage that keeps load reports keeps a signal's column.

- That stage reads its column's value through `SignalColumn::told`, with the value's own sample instant and at any age.

- A report that lists fewer ranks than it counts states none, and no plugin is told them.

- A host that builds the signal itself makes it with `Signal::load` and puts its report's values on it with `Signal::with_signals`.

[Runnable Rust example](../../../examples/grand-central) · [StageRegistry API](../src/stages/registry.rs)

## Load a WebAssembly component

- Compile a component for the `smg:policy` package, at the version the WIT file names.

- The `policy` world takes records.
  `policy-packed` takes byte blocks with the layout given in the WIT.

- The host refuses imports from WASI.
  It provides log, clock, counter and seeded random calls.

- A component implements `init`, a decision resource with filter, score and pick, and `observe`.

- A score answer can carry `tie-band` on the scores' 0 to 1 scale.
  The host uses its default band where the guest sends none.

- Beside other scorers the band counts by the plugin's share of the weights.

- The host keeps instances per decider and meters their calls.

This host function loads the repository's policy component, using the default session bonus, and makes a scorer with an in-flight-count fallback.
Use the returned scorer in a `WeightedScorer` entry of a `Profile`.

```rust
use std::{path::Path, sync::Arc};
use smg_grand_central::{
    stages::LeastRequests,
    plugins::shared::OpenDecisions,
    plugins::wasm::{Plugin, PluginSpec, Runtime, WasmScorer},
};

fn component_scorer(
    decisions: &Arc<OpenDecisions>,
    path: &Path,
) -> Result<WasmScorer, Box<dyn std::error::Error>> {
    let runtime = Arc::new(Runtime::new(decisions)?);
    let spec = PluginSpec::new("component-score", std::fs::read(path)?);
    let plugin = Plugin::load(&runtime, spec)?;
    Ok(WasmScorer::new(plugin.bind(), Some(Box::new(LeastRequests))))
}
```

- Use one `OpenDecisions` for the host's plugin runtimes.
  It accounts for the decision budget across plugins and sides.

- `PluginSpec` takes bytes, an optional ABI pin and opaque config.
  It also takes exposure, needs, counters, an event subscription, a fallback policy and breaker settings.

- Four more of its settings have a default, in the table below.

- The loader refuses zero memory or fuel, a component that fails to compile or link, an unsupported world, ABI or import, and a failing `init`.

- `Plugin::check_memory_budget` can check a host's total memory limit per decider.

- A trap or invalid output discards the instance.

| Setting of `PluginSpec` | Default |
|---|---|
| The memory cap | 16 MiB an instance. |
| The fuel calibration | 1,000 units a microsecond. |
| The log limit | 10 lines a second, at level 2. |
| The frame budget | 100 ms where it is zero, clamped to the decision's remaining budget as a stated one is. |

[Component build and host example](../../../examples/wasm/wasm-guest-policy) · [WIT](../contracts/smg-policy.wit) · [Host configuration](../src/plugins/wasm/config.rs)

## Name a plugin in a spec

A host can hand a loaded plugin to its stage catalog: a WebAssembly component or a gRPC plugin.
A spec then names the plugin, and no host code builds its stages.

```rust
use std::sync::Arc;
use smg_grand_central::{
    plugins::shared::OpenDecisions,
    plugins::wasm::{Plugin, PluginSpec, Runtime},
    stages::StageRegistry,
};

fn catalog_with(
    decisions: &Arc<OpenDecisions>,
    component: Vec<u8>,
) -> Result<StageRegistry, Box<dyn std::error::Error>> {
    let runtime = Arc::new(Runtime::new(decisions)?);
    let plugin = Plugin::load(&runtime, PluginSpec::new("team-scorer", component))?;
    let mut stages = StageRegistry::builtin();
    stages.plugin(&plugin)?;
    Ok(stages)
}
```

```text
plugins:
  team-scorer: { failure: open }
profiles:
  default:
    score:
      - least-load
      - team-scorer: { weight: 2 }
    pick: best
```

- Hand the catalog to the validator as for a Rust stage.
  [The `plugins` field](policy-spec.md#plugins) lists the spec's rules.

- A plugin's name is the name of its `PluginSpec` or its `GrpcPluginSpec`.
  Plugins and stages share one namespace: `plugin` refuses a name that is held.

- A spec states no source of a plugin.
  The code a process runs and the address it dials are those its host loaded.

- So an apply, a dry run and a spec read again load nothing.
  They bind the plugins that are loaded.

- The validator refuses a spec that names a plugin the catalog does not hold.
  Its error stands at `plugins.<name>`.

- The stages are the adapters of this page, with no fallback stage.
  The spec's `failure` word decides where the plugin fails, whatever the plugin's own row says.

- Each validation takes one binder of the plugin.
  So the profiles of one spec forward a lifecycle event once.

- A filter's stage forwards no event.
  So the validator refuses a plugin that subscribes to events where the spec names it under `filter` alone.

- The validator refuses a gRPC plugin at a place whose stage its acknowledgement left out when the host loaded it.
  A WebAssembly component exports all three stages.
  So a spec cannot name a gRPC plugin that lists no stage: host code binds it.

- A gRPC plugin's decision on a thread whose stream is not open takes the `failure` word at once.
  Call `Plugin::warm` on each deciding thread.

- The validator refuses a plugin loaded under one of [the engine's own refusal names](#the-engines-own-refusal-names).

- Neither stock program loads a plugin yet: `plugin` is a call of host code.

## Call a gRPC plugin

- Implement the `PolicyPlugin` service with the supplied proto.

- Build the host with the crate's `controller` feature: `plugins::grpc` stands behind it.

- Its `Decide` stream starts with a hello and an acknowledgement with a protocol version (1 or 2) and supported stages.
  It handles decision frames by ID.

- An optional `Observe` stream sends ordered lifecycle events.

- A filter or scorer can start its call while native stages work.
  A picker bound on its own receives the combined scores at the pick.

- A scoring answer can carry `tie_band` on the scores' 0 to 1 scale.
  The host uses its default band when the field is unset.

- Beside other scorers the band counts by the plugin's share of the weights.

- Use a Unix socket with a checked peer user ID, or TCP with mutual TLS and a pinned server name.

This host function connects to a plugin that listens on a Unix socket under the same user and makes a picker.
Use it as a profile's picker.

```rust
use std::{path::PathBuf, sync::Arc};
use smg_grand_central::{
    stages::Best,
    plugins::grpc::{GrpcPicker, GrpcPluginSpec, Plugin, Runtime, Transport},
    plugins::shared::OpenDecisions,
};

fn socket_picker(
    decisions: &Arc<OpenDecisions>,
    path: PathBuf,
) -> Result<GrpcPicker, Box<dyn std::error::Error>> {
    let runtime = Runtime::new(decisions)?;
    let spec = GrpcPluginSpec::new("socket-pick", Transport::Unix { path, peer_uid: None });
    let plugin = Plugin::load(&runtime, spec)?;
    Ok(GrpcPicker::new(plugin.bind(), Some(Box::new(Best))))
}
```

- `GrpcPluginSpec` takes the transport, opaque config, exposure, needs, counter names, an event subscription, a failure policy and breaker settings.
  It also takes the plugin's budget for a frame and the connect budget, 100 ms by default.

- A frame sees the whole candidate view up to `max_candidates`, 128 by default.
  Beyond it the stage falls back.

- A decision that finds its stream cold, connecting or failed falls back at once and waits for no connect.
  It asks for the stream in the background where the stream is cold, or failed at least 100 ms ago.

- A decision that falls back sooner asks for no stream: for example behind an open breaker, with no budget left, or over `max_candidates`.

- Call `Plugin::warm` on a deciding thread to establish its stream in advance.

- A failed initial handshake or initialization can refuse loading the plugin.

- The host bounds a decision's waits and frames.

[Service contract](../contracts/policy_plugin.proto) · [Host configuration](../src/plugins/grpc/config.rs) · [Test service](../tests/support/grpc_plugin.rs)

## Plugin inputs and fallback

Host code loads both plugin kinds.
A policy spec can name a loaded plugin under `plugins`: see [Name a plugin in a spec](#name-a-plugin-in-a-spec).
It can also name a stage adapter that the host registered in its catalog, with no `plugins` entry.
Under one of the engine's own refusal names it can name neither: validation refuses that spec.

A host building a profile in Rust can bind several adapters to one plugin binding.
Catalog registration requires a distinct stage name for each entry, and each adapter takes its name from its plugin.

**What a plugin is shown.**

- Exposure defaults to hashed tenant and session identities and no headers.

- A plugin reads the same [priority after the tenant's cap](policy-spec.md#tenants) as a binding or an admission.
  Under a spec that neither states nor reads priority, the plugin sees the number the host supplied.

- A host can withhold identities, expose the clear form it holds, and expose selected allow-listed header positions.

- Request hashes are passed only when declared in the plugin's needs, up to 8,190.

- Lifecycle events default to none.
  Scorer and picker adapters forward the subscribed events, and a filter adapter forwards none.
  An adapter whose fallback stage said it keeps load reports forwards no load report: the fallback alone is told it.

- Among the adapters made from one binder's bindings, the first scorer or picker made is the one that forwards.
  `Plugin::bind` takes a binder of its own.

- So a catalog factory that keeps one binding has one adapter forward: the first made from that binder, which can be a name check's or an earlier validation's.
  Where it is one of those, no adapter made from that binder for the spec in force forwards.

- One that calls `Plugin::bind` for each adapter has each scorer or picker adapter forward, so a plugin named in two profiles can hear one event twice.

- A plugin hears a lease to its end across a spec that builds its stage anew, where the new stage forwards: that stage hands it the later events.
  Behind a factory that keeps one binding it forwards nothing.
  [What a new spec keeps](guarantees.md#what-a-new-spec-keeps) has the rule.

- A spec that names the plugin under no `score` or `pick` ends that hearing: some leases the plugin heard issued never end for it.
  So a plugin that counts by lease bounds the life of each count.

- A gRPC stream on protocol version 1 is not sent `Membership::Left`.

- The gRPC observe queue holds 1,024 events.
  Gaps in the sequence identify lost events.

**When a plugin fails.**

- A well-formed decline takes the configured stage fallback and leaves a healthy instance or stream in use.

- A trap, invalid output, timeout or open breaker can also trigger fallback.

- Surviving positions must be unique and in range.
  A scoring answer holds one finite value for each candidate it was shown, which the host clamps to 0–1.
  The pick must be a permitted position.

- With no fallback stage, the plugin's failure policy decides, as the table below says.

| Failure policy | At a filter | At a scorer | At a picker |
|---|---|---|---|
| `Open`, the default | Keeps the rows it was given. | Gives a flat score. | Ranks the combined scores. |
| `Closed` | Keeps no row. | Gives a flat score. | Names no target, and the request is shed. |

A hard filter that keeps no row empties the pool, as any hard filter can.
A soft one that keeps none steps aside.

**The breaker.**

- The breaker defaults to five failures in ten seconds and a 30-second cooldown.

- Its latency rule can also open it.
  A sample is the time a decision counts as the plugin's own, as a share of the frames of its calls there.

- The frames' sum is cut at the budget the decision began with.
  A charged gRPC call counts the plugin's own frame whole, whatever the decision had left for it.

- The samples stand in windows of 128 at most.
  A plugin can hold several windows, as one for each deciding thread.

- The rule reads a window at each 64th sample.
  It opens the breaker where the middle share is past one half, the lower of two middle ones, or the second-slowest is past the whole.

- A share counts in thousandths, rounded down.

- Give a plugin a budget of at least twice its usual time.

- Hosts can read `Plugin::stats` and declared `Plugin::counters` in code.

[Shared plugin settings](../src/plugins/shared/config.rs)
