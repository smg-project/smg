//! The cases of a request placed under a document one of whose bindings
//! matches by a fact of the request: the call makes the request, and the
//! binding the request resolves to decides it and names its kept record.
//! A plain request of a document whose every single place is drawn but for
//! its match is not made: its cases stand with the draw's
//! (`drawn::by_request`).

use kv_index::ChainIndex;

use super::*;
use crate::{
    document::spec::ProfileNames,
    engine::{framework::InTheWay, view::fingerprint},
};

mod by_name;
mod held;
mod keys;
mod rings;
mod second_ring;
mod sessions;
mod shadows;
mod targets;

/// Prompts of eight tokens or more under `long`, every other request
/// under `short`, with every decision kept as a sample.
fn by_size() -> &'static InProcess {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,"explain":{"sample":1},
        "profiles":{
          "long":{"filter":["healthy","not-tried"],"score":["least-requests"],"pick":"best"},
          "short":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*","prompt_tokens":{"min":8}},"profile":"long"},
          {"match":{"model":"*"},"profile":"short"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    hosted(engine_of(&document))
}

/// A request is placed by the binding its prompt's size names: by its
/// count of token ids, and by its text's bytes over four where it states
/// text alone. A request that states no prompt has the size zero. The
/// second binding's profile would be picked alone under a document that
/// states no request field: here the call makes each request, and its
/// place says so. The record kept of a decision names the binding the
/// request resolved to.
#[test]
fn a_request_is_placed_by_the_binding_its_prompt_size_names() {
    let engine = by_size();
    assert_eq!(
        engine.spec().place_for(MODEL, Phase::Single),
        Place::NotAlone {
            profile: "long",
            in_the_way: InTheWay::RequestMatch
        }
    );
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let placed_by = |prompt: Prompt<'_>, id: &str| {
        let request = PlaceRequest {
            prompt,
            request_id: Some(id),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let profile = engine.place(&request).expect("a placement").profile;
        let record = engine
            .explained(id.as_bytes())
            .expect("the decision is kept");
        (profile, record.binding)
    };
    let tokens = |tokens| Prompt {
        tokens: Some(tokens),
        ..Prompt::NONE
    };
    let text = |text| Prompt {
        text: Some(text),
        ..Prompt::NONE
    };
    assert_eq!(placed_by(tokens(&[7; 7]), "seven"), ("short", Some(1)));
    assert_eq!(placed_by(tokens(&[7; 8]), "eight"), ("long", Some(0)));
    let (under, at) = ("x".repeat(31), "x".repeat(32));
    assert_eq!(placed_by(text(&under), "text-31"), ("short", Some(1)));
    assert_eq!(placed_by(text(&at), "text-32"), ("long", Some(0)));
    assert_eq!(placed_by(Prompt::NONE, "none"), ("short", Some(1)));
}

/// A host that hands its index of cache events and lends nothing else.
pub(super) struct Hands(pub(super) Arc<ChainIndex>);

impl CacheIndexes for Hands {
    fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
        Some(Arc::clone(&self.0) as Arc<dyn CacheIndex>)
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        None
    }
}

/// A request's headers that carry none and store a prompt at the second
/// read of `x-tier`. The index learns the prompt between the lookup of a
/// name's binding and the placing behind it.
pub(super) struct StoresAtItsSecondRead<'a> {
    pub(super) engine: &'static InProcess,
    pub(super) index: &'a ChainIndex,
    pub(super) holder: &'a dyn Worker,
    pub(super) tokens: &'a [u32],
    pub(super) reads: Cell<u32>,
}

impl StoresAtItsSecondRead<'_> {
    /// Counts a read of the header the case watches.
    fn read(&self) {
        let read = self.reads.get();
        self.reads.set(read + 1);
        if read == 1 {
            prompt_entry::stores(self.engine, self.index, self.holder, self.tokens);
        }
    }
}

impl HeaderRead for StoresAtItsSecondRead<'_> {
    fn header(&self, name: &str) -> Option<&[u8]> {
        if name == "x-tier" {
            self.read();
        }
        None
    }
}

/// Requests of 512 estimated uncached tokens or more under `cold`, every
/// other request under `warm`, with every decision kept as a sample: the
/// engine of the document as a host of the placing calls validates it,
/// over an index of cache events its host hands.
fn by_estimate() -> (&'static InProcess, Arc<ChainIndex>) {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,"explain":{"sample":1},
        "profiles":{
          "cold":{"filter":["healthy","not-tried"],"score":["least-requests"],"pick":"best"},
          "warm":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*","uncached_tokens":{"min":512}},"profile":"cold"},
          {"match":{"model":"*"},"profile":"warm"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let catalog = StageRegistry::builtin().asking_by_placing_calls();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = InProcess::new(applied.expect("the document validates"));
    let index = Arc::new(ChainIndex::new());
    let host = Hands(Arc::clone(&index));
    engine.affinity.set_indexes(Arc::new(host));
    (hosted(engine), index)
}

/// A request is placed by the binding its estimated uncached tokens name:
/// its prompt's size less the deepest prefix that a worker of its list
/// holds by the model's index of cache events, in whole blocks. While the
/// index holds no block a prompt is uncached whole. Once a worker's events
/// store a prompt, that prompt reads as held, and a longer one that begins
/// with it is estimated at its tail alone. A prompt of text asks no index
/// and is estimated whole, at its bytes over four, and a request that
/// states no prompt at zero. The record kept of a decision names the
/// binding the request resolved to.
#[test]
fn a_request_is_placed_by_the_binding_its_estimate_names() {
    let (engine, index) = by_estimate();
    assert_eq!(
        engine.spec().place_for(MODEL, Phase::Single),
        Place::NotAlone {
            profile: "cold",
            in_the_way: InTheWay::RequestMatch
        }
    );
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let placed_by = |prompt: Prompt<'_>, id: &str| {
        let request = PlaceRequest {
            prompt,
            request_id: Some(id),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let profile = engine.place(&request).expect("a placement").profile;
        let record = engine
            .explained(id.as_bytes())
            .expect("the decision is kept");
        (profile, record.binding)
    };
    let tokens = |tokens| Prompt {
        tokens: Some(tokens),
        ..Prompt::NONE
    };
    let (cold, warm) = (("cold", Some(0)), ("warm", Some(1)));
    // No worker holds a block: a prompt is uncached whole.
    let long: Vec<u32> = (0..1_600).collect();
    assert_eq!(placed_by(tokens(&long), "whole"), cold);
    assert_eq!(placed_by(tokens(&long[..512]), "at-the-bound"), cold);
    assert_eq!(placed_by(tokens(&long[..511]), "under-the-bound"), warm);
    // A worker's events store the long prompt whole: the prompt reads as
    // held, whichever worker of the list holds it.
    prompt_entry::stores(engine, &index, list[2].as_ref(), &long);
    assert_eq!(placed_by(tokens(&long), "held"), warm);
    // A longer prompt that begins with it is estimated at its tail: 512
    // tokens past the 1,600 held are the bound, and 496 are under it.
    let grown: Vec<u32> = (0..2_112).collect();
    assert_eq!(placed_by(tokens(&grown), "a-tail-at-the-bound"), cold);
    assert_eq!(placed_by(tokens(&grown[..2_096]), "a-shorter-tail"), warm);
    // Another prompt of the same length shares no block with it.
    let other: Vec<u32> = (10_000..11_600).collect();
    assert_eq!(placed_by(tokens(&other), "another-prompt"), cold);
    // A prompt of text asks no index: it is estimated whole.
    let text = |text| Prompt {
        text: Some(text),
        ..Prompt::NONE
    };
    let (under, at) = ("x".repeat(2_047), "x".repeat(2_048));
    assert_eq!(placed_by(text(&under), "text-under"), warm);
    assert_eq!(placed_by(text(&at), "text-at"), cold);
    assert_eq!(placed_by(Prompt::NONE, "none"), warm);
}

/// One estimate stands for a call's request, taken at its first statement:
/// the facts stated with no request made and every making of the call read
/// that number, whatever the index learns meanwhile. A second call takes
/// an estimate of its own. A list no worker of which the index holds a
/// block for is asked the same way: another list's request reads whole.
#[test]
fn one_estimate_stands_for_a_calls_request() {
    let (engine, index) = by_estimate();
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let long: Vec<u32> = (0..1_600).collect();
    let prompt = Prompt {
        tokens: Some(&long),
        ..Prompt::NONE
    };
    let request = PlaceRequest {
        prompt,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let spec = engine.standing_spec();
    let call = Call::default();
    let made = Made::asked(engine.loaded(), &request, &call);
    assert_eq!(made.matched(spec).uncached_tokens(), 1_600);
    // The index learns the prompt behind the call's first statement.
    prompt_entry::stores(engine, &index, list[1].as_ref(), &long);
    assert_eq!(made.make(spec).facts.uncached_tokens(), 1_600);
    assert_eq!(made.matched(spec).uncached_tokens(), 1_600);
    // A later ask of the call makes its request anew, and reads the call's
    // one number.
    let again = Made::asked(engine.loaded(), &request, &call);
    assert_eq!(again.make(spec).facts.uncached_tokens(), 1_600);
    // A second call takes its own.
    let next = Call::default();
    let made = Made::asked(engine.loaded(), &request, &next);
    assert_eq!(made.make(spec).facts.uncached_tokens(), 0);
    assert_eq!(made.matched(spec).uncached_tokens(), 0);
    // The holder is no worker of another list: its request reads whole.
    let elsewhere: Arc<[Arc<dyn Worker>]> = (0..4)
        .map(|at| ready_worker(&format!("http://elsewhere-{at}:8000"), MODEL))
        .collect();
    let apart = PublishedList::new(elsewhere);
    let request = PlaceRequest {
        prompt,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(apart.lent()))
    };
    let call = Call::default();
    let made = Made::asked(engine.loaded(), &request, &call);
    assert_eq!(made.make(spec).facts.uncached_tokens(), 1_600);
}

/// Under a document that matches by the estimate no request is picked or
/// drawn ahead of its making: the estimate is taken of a request's hashed
/// prompt. The same document that matches by the prompt's size picks each
/// plain request by its binding with none made.
#[test]
fn a_match_by_the_estimate_makes_every_request() {
    let picked = |field: &str| {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "profiles":{{
                  "long":{{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
                  "short":{{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}}}},
                "bindings":[
                  {{"match":{{"model":"*","{field}":{{"min":8}}}},"profile":"long"}},
                  {{"match":{{"model":"*"}},"profile":"short"}}]}}"#
        );
        let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
        let catalog = StageRegistry::builtin().asking_by_placing_calls();
        let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
        let engine = hosted(InProcess::new(applied.expect("the document validates")));
        let document = engine.loaded().document;
        (
            document.first_ask.picked_by_request,
            document.first_ask.drawn_by_request,
        )
    };
    assert_eq!(picked("prompt_tokens"), (true, false));
    assert_eq!(picked("uncached_tokens"), (false, false));
}

/// A request is placed by the binding its tenant, its priority band or a
/// header of it names. The tenant is matched by its text or its fingerprint,
/// the band by its number, and the header among the request's own.
/// A request that states none of the three falls to the last binding.
/// Every tenant's cap is 10 so a request can reach the band's binding.
#[test]
fn a_request_is_placed_by_the_binding_its_tenant_band_or_header_names() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,"explain":{"sample":1},
        "view":{"headers":["x-tier"]},
        "tenants":{"acme":{},"*":{"max_priority":10}},
        "profiles":{
          "reserved":{"filter":["healthy","not-tried"],"score":["least-requests"],"pick":"best"},
          "shared":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*","tenant":"acme"},"profile":"reserved"},
          {"match":{"model":"*","header":{"name":"x-tier","values":["gold"]}},
           "profile":"reserved"},
          {"match":{"model":"*","priority":{"min":10}},"profile":"reserved"},
          {"match":{"model":"*"},"profile":"shared"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    // The tenant matcher needs a host that states each request's tenant.
    let catalog = StageRegistry::builtin().stating_tenants();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(applied.expect("the document validates")));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let placed = |tenant: Option<&str>, priority: i32, headers: &dyn HeaderRead, id: &str| {
        let request = PlaceRequest {
            tenant,
            priority,
            headers,
            request_id: Some(id),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let profile = engine.place(&request).expect("a placement").profile;
        let record = engine
            .explained(id.as_bytes())
            .expect("the decision is kept");
        (profile, record.binding)
    };
    let (gold, bronze) = ([("x-tier", "gold")], [("x-tier", "bronze")]);
    assert_eq!(placed(Some("acme"), 0, &(), "acme"), ("reserved", Some(0)));
    assert_eq!(placed(Some("other"), 0, &(), "other"), ("shared", Some(3)));
    assert_eq!(placed(None, 0, &gold, "gold"), ("reserved", Some(1)));
    assert_eq!(placed(None, 0, &bronze, "bronze"), ("shared", Some(3)));
    assert_eq!(placed(None, 10, &(), "band-10"), ("reserved", Some(2)));
    assert_eq!(placed(None, 9, &(), "band-9"), ("shared", Some(3)));
    assert_eq!(placed(None, 0, &(), "plain"), ("shared", Some(3)));

    // A host that holds a tenant's fingerprint alone states that: the
    // tenant's binding takes the request as it takes the text, and another
    // fingerprint is not its. Where a request states both, the text is the
    // one read.
    let by_hash = |tenant: Option<&str>, tenant_hash: u64| {
        let request = PlaceRequest {
            tenant,
            tenant_hash,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&request).expect("a placement").profile
    };
    let acme = fingerprint(b"acme");
    assert_eq!(by_hash(None, acme), "reserved");
    assert_eq!(by_hash(None, acme ^ 1), "shared");
    assert_eq!(by_hash(Some("other"), acme), "shared");
}

/// One profile of a document that matches by a fact of the request may
/// read who holds a prompt: here the cache-aware policy takes prompts of
/// 128 tokens or more, and a profile that reads no holder takes the rest.
/// A request the first decides is named its holders: its prompt's next
/// request goes to the worker that was sent it, and the pick states what
/// that worker holds. A request the other decides is stated nothing, and
/// nothing is kept of where its prompt went: its requests go round the
/// list, and a longer prompt that begins with it reads a miss.
#[test]
fn a_request_is_named_its_holders_under_the_binding_whose_profile_reads_them() {
    use crate::engine::{
        decision::{Overlap, OverlapSource},
        in_process::single::tests::keyed_by_block,
    };

    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let mut document = keyed_by_block(document);
    let plain = r#"{"filter":["healthy"],"pick":"round-robin"}"#;
    let plain = serde_json::from_str(plain).expect("a profile");
    document.profiles.insert("plain".to_owned(), plain);
    let aware = document.bindings[0].clone();
    let Some(ProfileNames::One(held)) = aware.profile.clone() else {
        panic!("expected one profile");
    };
    document.bindings[0].matcher.prompt_tokens = serde_json::from_str(r#"{"min":128}"#).ok();
    assert!(document.bindings[0].matcher.prompt_tokens.is_some());
    document.bindings.push(aware);
    document.bindings[1].profile = Some("plain".into());
    let engine = hosted(engine_of(&document));

    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |tokens: &[u32]| {
        let prompt = Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        };
        let request = PlaceRequest {
            prompt,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placed = engine.place(&request).expect("a placement");
        (placed.profile, placed.id(), placed.overlap)
    };
    let miss = |overlap: Overlap| {
        assert_ne!(overlap.of, 0, "a miss is stated of the request's blocks");
        let none = Overlap {
            of: overlap.of,
            ..Overlap::NONE
        };
        assert_eq!(overlap, none);
    };

    let long: Vec<u32> = (0..256).collect();
    let (profile, holder, first) = place(&long);
    assert_eq!(profile, held);
    miss(first);
    let all = Overlap {
        blocks: first.of,
        source: OverlapSource::Predictor,
        ..first
    };
    assert_eq!(place(&long), (profile, holder, all));

    // Under the other binding: nothing is stated, and one prompt's four
    // requests go round the four workers.
    let short: Vec<u32> = (1_000..1_064).collect();
    let mut took = BTreeSet::new();
    for _ in 0..4 {
        let (profile, id, overlap) = place(&short);
        assert_eq!((profile, overlap), ("plain", Overlap::NONE));
        took.insert(id);
    }
    assert_eq!(took.len(), 4);

    // The record learned nothing of it: a long prompt that begins with it
    // reads a miss, and the first long prompt is still its holder's.
    let grown: Vec<u32> = (1_000..1_256).collect();
    let (profile, _, overlap) = place(&grown);
    assert_eq!(profile, held);
    miss(overlap);
    assert_eq!(place(&long), (profile, holder, all));
}

/// Two bindings that one model's requests can take may each name a
/// profile that reads who holds a prompt, where the two are named alike:
/// the model's list keeps one table, and a request of either profile is
/// named its holders there and recorded there. Here the cache-aware
/// policy takes prompts of 128 tokens or more, and the same policy less
/// its last scorer takes the rest. A short prompt goes to the worker that
/// was sent a long prompt it begins, and a long prompt to the worker that
/// was sent a short prompt it begins with.
///
/// A canary of the first binding that is named alike decides over the
/// same table: a prompt it decides is written there, and a request of the
/// second binding's profile reads its holder.
///
/// Bindings of two models that share none hold a profile each, named
/// alike or not: each model's requests are named their holders in that
/// model's own list.
#[test]
fn two_profiles_named_alike_read_and_write_one_table_of_a_models_holders() {
    use crate::engine::{decision::OverlapSource, in_process::single::tests::keyed_by_block};

    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let mut document = keyed_by_block(document);
    let rest = document.bindings[0].clone();
    let Some(ProfileNames::One(held)) = rest.profile.clone() else {
        panic!("expected one profile");
    };
    let mut alike = document.profiles[&held].clone();
    assert!(alike.score.pop().is_some());
    document.profiles.insert("alike".to_owned(), alike);
    document.bindings[0].matcher.prompt_tokens = serde_json::from_str(r#"{"min":128}"#).ok();
    assert!(document.bindings[0].matcher.prompt_tokens.is_some());
    document.bindings.push(rest);
    document.bindings[1].profile = Some("alike".into());
    let two_models = document.clone();
    let with_canary = document.clone();
    let engine = hosted(engine_of(&document));

    // What decided a prompt of `tokens` for `model` over `members`: the
    // profile's label, the worker it went to and what that worker held.
    let place =
        |engine: &'static InProcess, members: &PublishedList, model: &str, tokens: &[u32]| {
            let prompt = Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            };
            let request = PlaceRequest {
                prompt,
                ..PlaceRequest::of(model, WorkerLists::Single(members.lent()))
            };
            let placed = engine.place(&request).expect("a placement");
            (placed.profile, placed.id(), placed.overlap)
        };
    let members = PublishedList::new(pool(4));

    // A long prompt, under the first binding: a miss, and its worker holds
    // it. The prompt it begins with is the second binding's, and is named
    // that holder.
    let long: Vec<u32> = (0..256).collect();
    let (profile, holder, first) = place(engine, &members, MODEL, &long);
    assert_eq!(profile, held);
    assert_eq!(first.blocks, 0);
    let (profile, id, overlap) = place(engine, &members, MODEL, &long[..120]);
    assert_eq!(profile, "alike");
    assert_eq!(id, holder);
    assert_ne!(overlap.blocks, 0);
    assert_eq!(overlap.source, OverlapSource::Predictor);

    // The other way: a short prompt under the second binding is recorded
    // too, and a long prompt that begins with it reads its holder.
    let short: Vec<u32> = (1_000..1_120).collect();
    let (profile, kept, overlap) = place(engine, &members, MODEL, &short);
    assert_eq!(profile, "alike");
    assert_eq!(overlap.blocks, 0);
    let grown: Vec<u32> = (1_000..1_136).collect();
    let (profile, id, overlap) = place(engine, &members, MODEL, &grown);
    assert_eq!(profile, held);
    assert_eq!(id, kept);
    assert_ne!(overlap.blocks, 0);
    assert_eq!(overlap.source, OverlapSource::Predictor);

    // A canary of the first binding that is named alike decides over the
    // same table. Here it takes every long prompt: the prompt it decides
    // is written there, and the second binding's profile reads its holder.
    let mut document = with_canary;
    let second = document.profiles[&held].clone();
    document.profiles.insert("second".to_owned(), second);
    let canary = r#"{"profile":"second","percent":100}"#;
    document.bindings[0].canary = serde_json::from_str(canary).ok();
    assert!(document.bindings[0].canary.is_some());
    let engine = hosted(engine_of(&document));
    let members = PublishedList::new(pool(4));
    let (profile, holder, first) = place(engine, &members, MODEL, &long);
    assert_eq!(profile, "second");
    assert_eq!(first.blocks, 0);
    let (profile, id, overlap) = place(engine, &members, MODEL, &long[..120]);
    assert_eq!(profile, "alike");
    assert_eq!(id, holder);
    assert_ne!(overlap.blocks, 0);
    assert_eq!(overlap.source, OverlapSource::Predictor);

    // Two models that share none, under two profiles that are not named
    // alike: the second holds a naming to one filter alone. The document
    // is taken, and each model's requests are named their holders. A
    // list keeps its record under the model its workers list, so each
    // model's workers list that model here.
    let mut document = two_models;
    let other = "another-model";
    let mut apart = document.profiles[&held].clone();
    assert!(apart.filter.len() > 1);
    apart.filter.truncate(1);
    document.profiles.insert("apart".to_owned(), apart);
    document.bindings[0].matcher.model = MODEL.to_owned();
    document.bindings[1].matcher.model = other.to_owned();
    document.bindings[1].profile = Some("apart".into());
    let engine = hosted(engine_of(&document));
    for (model, decides) in [(MODEL, held.as_str()), (other, "apart")] {
        let serving = |at: usize| ready_worker(&format!("http://{model}-{at}:8000"), model);
        let list: Arc<[Arc<dyn Worker>]> = (0..4).map(serving).collect();
        let members = PublishedList::new(list);
        let (profile, holder, first) = place(engine, &members, model, &long);
        assert_eq!(profile, decides, "{model}");
        assert_eq!(first.blocks, 0, "{model}");
        let (_, id, overlap) = place(engine, &members, model, &long);
        assert_eq!(id, holder, "{model}");
        assert_eq!(overlap.blocks, overlap.of, "{model}");
    }
}

/// A canary stands beside a binding that matches by the request, and
/// decides a share of that binding's requests. Here prompts of eight
/// tokens or more are the first binding's, whose canary takes half of
/// them, and every other request is the second's, which names none. The
/// call gives each request a seed of its own, and this document names no
/// source of a key: each long prompt is drawn anew, about half fall to
/// the canary, and one prompt sent again may change sides. The
/// placement names the profile that decided, and the kept record the
/// binding the request resolved to. No short prompt is the canary's.
#[test]
fn a_canary_beside_a_request_match_takes_a_share_of_its_bindings_requests() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,"explain":{"sample":1},
        "profiles":{
          "long":{"filter":["healthy","not-tried"],"score":["least-requests"],"pick":"best"},
          "next":{"filter":["healthy","not-tried"],"pick":"random"},
          "short":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*","prompt_tokens":{"min":8}},"profile":"long",
           "canary":{"profile":"next","percent":50}},
          {"match":{"model":"*"},"profile":"short"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let engine = hosted(engine_of(&document));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let placed_by = |tokens: &[u32], id: &str| {
        let prompt = Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        };
        let request = PlaceRequest {
            prompt,
            request_id: Some(id),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let profile = engine.place(&request).expect("a placement").profile;
        let record = engine
            .explained(id.as_bytes())
            .expect("the decision is kept");
        (profile, record.binding)
    };
    let mut taken = 0;
    for at in 0..400 {
        let (profile, binding) = placed_by(&[7; 8], &format!("long-{at}"));
        assert_eq!(binding, Some(0), "request {at}");
        assert!(
            ["long", "next"].contains(&profile),
            "request {at}: {profile}"
        );
        taken += u32::from(profile == "next");
        let short = placed_by(&[7; 7], &format!("short-{at}"));
        assert_eq!(short, ("short", Some(1)), "request {at}");
    }
    assert!(
        (150..=250).contains(&taken),
        "{taken} of 400 at a share of 50"
    );
}

/// Where 600 requests that state a route's rule go over `list`, three
/// workers the first of which the rule refuses, the first six of them in
/// their order, and how often the rule was asked. Each request states
/// `prompt`, and `profile` decides each.
fn ruled_600(
    engine: &'static InProcess,
    list: &Arc<[Arc<dyn Worker>]>,
    prompt: Prompt<'_>,
    profile: &str,
) -> ([u32; 3], Vec<usize>, u32) {
    let members = PublishedList::new(Arc::clone(list));
    let refused = worker_id(list[0].as_ref());
    let asked = Cell::new(0_u32);
    let admits = |worker: &dyn Worker| {
        asked.set(asked.get() + 1);
        worker_id(worker) != refused
    };
    let request = PlaceRequest {
        prompt,
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let mut shares = [0; 3];
    let mut six = Vec::new();
    for at in 0..600 {
        let placement = engine.place(&request).expect("a placement");
        assert_eq!(placement.profile, profile, "request {at}");
        let placed = |worker| Arc::ptr_eq(worker, &placement.worker);
        let place = list.iter().position(placed).expect("a worker of the list");
        shares[place] += 1;
        if at < 6 {
            six.push(place);
        }
    }
    (shares, six, asked.get())
}

/// A request that states a route's rule, of a model whose first binding
/// asks a fact of the request, is held to the workers its rule takes ahead
/// of its first decision, by the word of its own binding's profile. No
/// one profile is such a model's, so the call finds the request's binding
/// by the facts a binding's match reads, stated once for the hold. Over
/// three workers with the first refused, 600 requests of the second
/// binding, whose picker takes turns, go 300 and 300, turn about, as they
/// do under a document that states no request field. The rule is asked of
/// the list once a request and then of the pick: four asks a request.
#[test]
fn a_ruled_request_of_a_model_bound_by_a_request_fact_is_held_ahead() {
    // A request with no prompt is the second binding's.
    let (shares, six, asked) = ruled_600(by_size(), &pool(3), Prompt::NONE, "short");
    assert_eq!(shares, [0, 300, 300]);
    let turn_about = six.windows(2).all(|pair| pair[0] != pair[1]);
    assert!(turn_about, "the first six: {six:?}");
    assert_eq!(asked, 2_400, "the list once a request, then the pick");
}

/// The hold reads the profile of the request's own binding, and of no
/// other binding of its model. Here prompts of eight tokens or more are a
/// binding's whose picker takes turns, and every other request is one's
/// whose picker draws and holds no request. A ruled request of eight
/// tokens is held: 600 go 300 and 300 over three workers with the first
/// refused, and the rule is asked of the list once a request. A ruled
/// request with no prompt is not held: its rule is asked of its
/// decision's targets in their order and never of the list whole, and the
/// refused worker takes none.
#[test]
fn a_ruled_request_is_held_by_the_profile_of_its_own_binding() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{
          "turns":{"filter":["healthy","not-tried"],"pick":"round-robin"},
          "draws":{"filter":["healthy","not-tried"],"pick":"random"}},
        "bindings":[
          {"match":{"model":"*","prompt_tokens":{"min":8}},"profile":"turns"},
          {"match":{"model":"*"},"profile":"draws"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let engine = hosted(engine_of(&document));
    let eight = [7_u32; 8];
    let long = Prompt {
        tokens: Some(&eight[..]),
        ..Prompt::NONE
    };
    let (shares, six, asked) = ruled_600(engine, &pool(3), long, "turns");
    assert_eq!(shares, [0, 300, 300]);
    let turn_about = six.windows(2).all(|pair| pair[0] != pair[1]);
    assert!(turn_about, "the first six: {six:?}");
    assert_eq!(asked, 2_400, "the list once a request, then the pick");
    let (shares, _, asked) = ruled_600(engine, &pool(3), Prompt::NONE, "draws");
    assert_eq!(shares[0], 0, "the refused worker");
    assert_eq!(shares[1] + shares[2], 600);
    assert!(asked < 1_800, "the list is never asked whole: {asked}");
}

/// A binding's canary decides the requests it takes, and the hold is
/// asked ahead of the key and the seed that say which of the binding's
/// two profiles decides a request. So a ruled request is held where
/// either profile holds one: by its model where one binding takes the
/// model's every request, and by its own facts where a binding asks one.
/// Here a canary takes every request of its binding. Under an own
/// profile that draws beside a canary whose picker takes turns, 600 ruled
/// requests go 300 and 300 over three workers with the first refused,
/// turn about. Under an own profile that takes turns beside a canary
/// that draws, the request is held all the same: the canary's draw is
/// made among the rule's workers, and the rule is asked of the list once
/// a request.
#[test]
fn a_ruled_request_is_held_where_its_bindings_canary_may_decide_it() {
    let engine_of_bindings = |bindings: String| {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{
              "turns":{{"filter":["healthy","not-tried"],"pick":"round-robin"}},
              "draws":{{"filter":["healthy","not-tried"],"pick":"random"}}}},
            "bindings":[{bindings}]}}"#
        );
        let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
        hosted(engine_of(&document))
    };
    let names = |own: &str, next: &str| {
        format!(r#""profile":"{own}","canary":{{"profile":"{next}","percent":100}}"#)
    };
    // One binding takes the model's every request: the model answers.
    let by_model = |own: &str, next: &str| {
        let names = names(own, next);
        engine_of_bindings(format!(r#"{{"match":{{"model":"*"}},{names}}}"#))
    };
    // Prompts of eight tokens or more are the first binding's: the
    // request answers.
    let by_request = |own: &str, next: &str| {
        let names = names(own, next);
        engine_of_bindings(format!(
            r#"{{"match":{{"model":"*","prompt_tokens":{{"min":8}}}},{names}}},
            {{"match":{{"model":"*"}},"profile":"draws"}}"#
        ))
    };
    let eight = [7_u32; 8];
    let long = || Prompt {
        tokens: Some(&eight[..]),
        ..Prompt::NONE
    };
    let turned = [
        (by_model("draws", "turns"), Prompt::NONE),
        (by_request("draws", "turns"), long()),
    ];
    for (engine, prompt) in turned {
        let (shares, six, asked) = ruled_600(engine, &pool(3), prompt, "turns");
        assert_eq!(shares, [0, 300, 300]);
        let turn_about = six.windows(2).all(|pair| pair[0] != pair[1]);
        assert!(turn_about, "the first six: {six:?}");
        assert_eq!(asked, 2_400, "the list once a request, then the pick");
    }
    let drawn = [
        (by_model("turns", "draws"), Prompt::NONE),
        (by_request("turns", "draws"), long()),
    ];
    for (engine, prompt) in drawn {
        let (shares, _, asked) = ruled_600(engine, &pool(3), prompt, "draws");
        assert_eq!(shares[0], 0, "the refused worker");
        assert_eq!(shares[1] + shares[2], 600);
        assert_eq!(asked, 2_400, "the list once a request, then the pick");
    }
}

/// The header the view of [`shows_a_header`]'s spec shows.
const SHOWN: &str = "x-tier";

/// Prompts of eight tokens or more under `long`, every other request
/// under `short`, whose picker takes turns, as [`by_size`] binds them. The
/// spec's view shows a stage one header: the facts that find a request's
/// binding read it by the request's reader, as a match may ask it.
fn shows_a_header() -> &'static InProcess {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{
          "long":{"filter":["healthy","not-tried"],"score":["least-requests"],"pick":"best"},
          "short":{"filter":["healthy","not-tried"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*","prompt_tokens":{"min":8}},"profile":"long"},
          {"match":{"model":"*"},"profile":"short"}]}"#;
    let mut document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    document.view.headers = vec![SHOWN.to_owned()];
    hosted(engine_of(&document))
}

/// A header reader that panics while the call states the facts that find
/// a ruled request's binding costs that request alone. The facts are
/// stated under the engine's catch, as a decision is made: the call
/// answers a fault, the engine counts it as a decision's, and the next
/// request is held and placed.
#[test]
fn a_header_reader_that_panics_at_the_hold_costs_its_request_alone() {
    /// Headers whose read of the shown header panics.
    struct Panics;

    impl HeaderRead for Panics {
        fn header(&self, name: &str) -> Option<&[u8]> {
            assert_ne!(name, SHOWN, "the case's reader panics here");
            None
        }
    }

    let engine = shows_a_header();
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    let refused = worker_id(list[0].as_ref());
    let admits = |worker: &dyn Worker| worker_id(worker) != refused;
    let request = PlaceRequest {
        headers: &Panics,
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let faults = engine.faults();
    let answer = engine.place(&request).err();
    let faulted = Unplaced::Refused(DecisionRefused::Faulted);
    assert_eq!(answer, Some(faulted), "the reader's panic is caught");
    assert_eq!(engine.faults(), faults + 1, "counted as a decision's");
    let (shares, _, _) = ruled_600(engine, &list, Prompt::NONE, "short");
    assert_eq!(shares, [0, 300, 300], "the next are held and placed");
}

/// The time the facts that find a ruled request's binding take is the
/// request's, as the hold's behind them is: its budget is counted from
/// ahead of the facts. A header reader whose first read, the hold's, takes
/// two milliseconds spends a budget of one millisecond ahead of a
/// decision: the request is shed under `budget`. So is a request whose
/// reader takes no time and whose rule takes two milliseconds a worker.
/// Each is placed, behind the same wait, under the widest budget a request
/// states.
#[test]
fn the_facts_at_a_hold_spend_the_requests_budget() {
    /// Headers whose first read of the shown header takes `takes`.
    struct Slow {
        takes: Duration,
        read: Cell<bool>,
    }

    impl HeaderRead for Slow {
        fn header(&self, name: &str) -> Option<&[u8]> {
            if name == SHOWN && !self.read.replace(true) {
                thread::sleep(self.takes);
            }
            None
        }
    }

    let engine = shows_a_header();
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    let refused = worker_id(list[0].as_ref());
    let spent = Unplaced::Shed {
        reason: ShedReason::Deadline,
        emptied_by: "budget",
        retry_after_secs: 1,
        side: None,
    };
    let slow = Duration::from_millis(2);
    for (at_facts, at_rule) in [(slow, Duration::ZERO), (Duration::ZERO, slow)] {
        let headers = Slow {
            takes: at_facts,
            read: Cell::new(false),
        };
        let admits = |worker: &dyn Worker| {
            thread::sleep(at_rule);
            worker_id(worker) != refused
        };
        let request = PlaceRequest {
            headers: &headers,
            budget_micros: 1_000,
            admits: Some(&admits),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let said = format!("the facts take {at_facts:?}, the rule {at_rule:?}");
        let answer = engine.place(&request).err();
        assert_eq!(answer.as_ref(), Some(&spent), "{said}");
        // Over seventy minutes: no run of the case lasts so long. The
        // reader's next read is its slow one again.
        headers.read.set(false);
        let roomy = PlaceRequest {
            budget_micros: u32::MAX,
            ..request
        };
        let placement = engine.place(&roomy).expect("a placement");
        assert_eq!(placement.profile, "short", "{said}");
    }
}

/// A ruled request of such a model takes no turn of the whole list: the
/// requests with no rule keep the list's turns to themselves. Over three
/// workers with the first refused, 600 times two requests with no rule
/// and one ruled request, all of the binding whose picker takes turns:
/// the first go 400, 400 and 400, and the ruled ones 300 and 300, as
/// under a document that states no request field.
#[test]
fn a_ruled_request_bound_by_a_request_fact_takes_no_turn_of_the_whole_list() {
    let engine = by_size();
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    let refused = worker_id(list[0].as_ref());
    let admits = |worker: &dyn Worker| worker_id(worker) != refused;
    let plain = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    let ruled = PlaceRequest {
        admits: Some(&admits),
        made: Default::default(),
        ..plain
    };
    let placed = |request: &PlaceRequest<'_>| {
        let placement = engine.place(request).expect("a placement");
        assert_eq!(placement.profile, "short");
        let at = |worker| Arc::ptr_eq(worker, &placement.worker);
        list.iter().position(at).expect("a worker of the list")
    };
    let (mut unruled, mut held) = ([0; 3], [0; 3]);
    for _ in 0..600 {
        unruled[placed(&plain)] += 1;
        unruled[placed(&plain)] += 1;
        held[placed(&ruled)] += 1;
    }
    assert_eq!(unruled, [400; 3], "the requests with no rule");
    assert_eq!(held, [0, 300, 300], "the ruled ones");
}

/// Under a document a binding of which matches by a request's estimated
/// uncached tokens, the hold finds the request's binding by the estimate,
/// as the decision behind it does, and not by the prompt's whole size.
/// Here a worker of the list holds a prompt of 1,600 token ids whole, by
/// the model's index of cache events: a request of that prompt is
/// estimated at nothing, and is the second binding's, whose picker takes
/// turns. Its whole size would name the first binding, which holds no
/// request. Ruled, 600 such requests go 300 and 300 over three workers
/// with the first refused, and the rule is asked of the list once a
/// request: the hold read the binding that decides them.
#[test]
fn a_ruled_request_bound_by_its_estimate_is_held_ahead() {
    let (engine, index) = by_estimate();
    let list = pool(3);
    let long: Vec<u32> = (0..1_600).collect();
    prompt_entry::stores(engine, &index, list[2].as_ref(), &long);
    let prompt = Prompt {
        tokens: Some(&long),
        ..Prompt::NONE
    };
    let (shares, six, asked) = ruled_600(engine, &list, prompt, "warm");
    assert_eq!(shares, [0, 300, 300]);
    let turn_about = six.windows(2).all(|pair| pair[0] != pair[1]);
    assert!(turn_about, "the first six: {six:?}");
    assert_eq!(asked, 2_400, "the list once a request, then the pick");
}

/// Two profiles that read who holds a prompt by rows of their own decide
/// one model's requests through the placing call: the catalog of a host
/// that asks by its placing calls says that it reads holders by the
/// profile. Here the cache-aware policy takes prompts of 128 tokens or
/// more, or the rest, and `indexed` takes the others: the same policy
/// reading the workers' cache events alone. No event reaches this list,
/// so `indexed` is named nobody. Each profile stands first in one
/// document and later in the other, and each request is named its
/// holders from its own profile's table. A prompt the policy decides goes
/// back to the worker it was sent to, by the engine's record of sent
/// prefixes. A prompt `indexed` decides shares its head with that prompt:
/// it is named no holder, and nothing is kept of where it went.
///
/// The record of sent prefixes is the model's: two profiles that both
/// read it, each by rows of its own, hear each other's sends.
///
/// The later binding's canary, named as that binding's profile is, reads
/// the later table too. So does a pin of the later binding's sessions
/// rule: the pinned request's prompt is recorded as its own profile
/// records one, and a request with no key reads its holder.
#[test]
fn two_profiles_that_read_rows_of_their_own_each_place_by_their_own_table() {
    use crate::{
        document::spec::{AffinitySource, BestParams, PickStage, ScoreSpec, ScoreStage},
        engine::{decision::OverlapSource, in_process::single::tests::keyed_by_block},
        tracking::TransportClass,
    };

    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let mut document = keyed_by_block(document);
    document.view.headers = vec!["x-talk".to_owned()];
    let rest = document.bindings[0].clone();
    let Some(ProfileNames::One(held)) = rest.profile.clone() else {
        panic!("expected one profile");
    };
    let mut indexed = document.profiles[&held].clone();
    for stage in &mut indexed.score {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(params)) = stage {
            params.source = Some(AffinitySource::Index);
        }
    }
    let mut narrow = document.profiles[&held].clone();
    narrow.pick = PickStage::Best(BestParams { sample: 1 }).into();
    let second = document.profiles[&held].clone();
    for (name, profile) in [("indexed", indexed), ("narrow", narrow), ("second", second)] {
        document.profiles.insert(name.to_owned(), profile);
    }
    document.bindings[0].matcher.prompt_tokens = serde_json::from_str(r#"{"min":128}"#).ok();
    assert!(document.bindings[0].matcher.prompt_tokens.is_some());
    document.bindings.push(rest);
    // The document whose prompts of 128 tokens or more `long` decides and
    // whose every other request `short` does, and its engine as a host of
    // the placing calls holds it.
    let bound = |long: &str, short: &str| {
        let mut document = document.clone();
        document.bindings[0].profile = Some(long.into());
        document.bindings[1].profile = Some(short.into());
        document
    };
    let sum = StageRegistry::builtin().asking_by_placing_calls();
    let taken = |document: &PolicySpec| {
        let applied = AppliedSpec::validate_in(document, &sum, &[]);
        hosted(InProcess::new(applied.expect("the sum takes it")))
    };
    // What decided a prompt of `tokens`, sent and ended, under the session
    // `key` where it states one: the profile's label, the worker, and what
    // the pick said that worker held.
    let place = |engine: &'static InProcess, members: &PublishedList, tokens: &[u32], key: &str| {
        let talk = [("x-talk", key)];
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            },
            headers: if key.is_empty() { &() } else { &talk },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let mut placed = engine.place(&request).expect("a placement");
        placed.sent(Side::Single);
        let read = (placed.profile, placed.id(), placed.overlap);
        placed.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
        read
    };
    let long: Vec<u32> = (0..256).collect();
    let short = &long[..120];

    // Each profile first, then later: `sent` is the policy's prompt and
    // `shared` the one `indexed` decides, which shares its head.
    for (first, later, sent, shared) in [
        (held.as_str(), "indexed", &long[..], short),
        ("indexed", held.as_str(), short, &long[..]),
    ] {
        let engine = taken(&bound(first, later));
        let members = PublishedList::new(pool(4));
        let (profile, holder, miss) = place(engine, &members, sent, "");
        assert_eq!((profile, miss.blocks), (held.as_str(), 0), "{later} later");
        let (_, id, hit) = place(engine, &members, sent, "");
        assert_eq!((id, hit.blocks), (holder, hit.of), "{later} later");
        assert_eq!(hit.source, OverlapSource::Predictor, "{later} later");
        for _ in 0..2 {
            let (profile, _, overlap) = place(engine, &members, shared, "");
            assert_eq!((profile, overlap.blocks), ("indexed", 0), "{later} later");
        }
    }

    // Two profiles that both read the record: the policy reads the holder
    // of a prompt that `narrow` decided, which its own prompt begins with.
    let engine = taken(&bound(&held, "narrow"));
    let members = PublishedList::new(pool(4));
    let (profile, holder, _) = place(engine, &members, short, "");
    assert_eq!(profile, "narrow");
    let (profile, id, overlap) = place(engine, &members, &long, "");
    assert_eq!((profile, id), (held.as_str(), holder));
    assert_ne!(overlap.blocks, 0);
    assert_eq!(overlap.source, OverlapSource::Predictor);

    // The later binding's canary takes each of its requests here.
    let mut document = bound("indexed", &held);
    let canary = r#"{"profile":"second","percent":100}"#;
    document.bindings[1].canary = serde_json::from_str(canary).ok();
    assert!(document.bindings[1].canary.is_some());
    let engine = taken(&document);
    let members = PublishedList::new(pool(4));
    let (profile, holder, miss) = place(engine, &members, short, "");
    assert_eq!((profile, miss.blocks), ("second", 0));
    let (_, id, hit) = place(engine, &members, short, "");
    assert_eq!((id, hit.blocks), (holder, hit.of));

    // A pin of the later binding's rule: the key's second request is
    // another prompt, which its pin places and its profile records.
    let mut document = bound("indexed", &held);
    let rule = r#"{"sticky_header":"x-talk"}"#;
    document.set_rule(1, serde_json::from_str(rule).ok());
    assert!(document.bindings[1].sessions.is_some());
    let engine = taken(&document);
    let members = PublishedList::new(pool(4));
    let fresh: Vec<u32> = (2_000..2_120).collect();
    let (_, pinned, _) = place(engine, &members, short, "t-1");
    let (profile, id, miss) = place(engine, &members, &fresh, "t-1");
    assert_eq!((profile, id, miss.blocks), (held.as_str(), pinned, 0));
    let (_, id, hit) = place(engine, &members, &fresh, "");
    assert_eq!((id, hit.blocks), (pinned, hit.of));
    assert_eq!(hit.source, OverlapSource::Predictor);
}
