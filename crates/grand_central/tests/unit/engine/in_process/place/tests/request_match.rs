//! The record identifies the matched binding. The placement names the deciding profile,
//! which may be a canary or an override. See `drawn::by_request` for plain requests drawn
//! without building a request when all single placements otherwise qualify for a draw.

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
mod short_paths;
mod targets;

/// Without request fields, `short` could pick early. This spec requires building each request.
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

/// Count token IDs, or text bytes divided by four for text alone. An absent prompt has size zero.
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

pub(super) struct Hands(pub(super) Arc<ChainIndex>);

impl CacheIndexes for Hands {
    fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
        Some(Arc::clone(&self.0) as Arc<dyn CacheIndex>)
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        None
    }
}

/// [`Hands`] with a block size of record that a test moves, as a model's workers teach a host.
pub(super) struct Resized(Arc<ChainIndex>, AtomicU32);

impl Resized {
    pub(super) fn of(index: &Arc<ChainIndex>, block_size: u32) -> Arc<Self> {
        Arc::new(Self(Arc::clone(index), AtomicU32::new(block_size)))
    }

    pub(super) fn learns(&self, block_size: u32) {
        self.1.store(block_size, atomic::Ordering::Relaxed);
    }
}

impl CacheIndexes for Resized {
    fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
        Some(Arc::clone(&self.0) as Arc<dyn CacheIndex>)
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        Some(self.1.load(atomic::Ordering::Relaxed))
    }
}

/// The second `x-tier` read stores the prompt between override lookup and placement.
/// Neither read supplies a header value.
pub(super) struct StoresAtItsSecondRead<'a> {
    pub(super) engine: &'static InProcess,
    pub(super) index: &'a ChainIndex,
    pub(super) holder: &'a dyn Worker,
    pub(super) tokens: &'a [u32],
    pub(super) reads: Cell<u32>,
}

impl StoresAtItsSecondRead<'_> {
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

/// Deduct the longest whole-block prefix the model's cache index reports for a worker on this list.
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
    let long: Vec<u32> = (0..1_600).collect();
    assert_eq!(placed_by(tokens(&long), "whole"), cold);
    assert_eq!(placed_by(tokens(&long[..512]), "at-the-bound"), cold);
    assert_eq!(placed_by(tokens(&long[..511]), "under-the-bound"), warm);
    prompt_entry::stores(engine, &index, list[2].as_ref(), &long);
    assert_eq!(placed_by(tokens(&long), "held"), warm);
    // After the cached prefix, 512 tokens meet the minimum and 496 fall short.
    let grown: Vec<u32> = (0..2_112).collect();
    assert_eq!(placed_by(tokens(&grown), "a-tail-at-the-bound"), cold);
    assert_eq!(placed_by(tokens(&grown[..2_096]), "a-shorter-tail"), warm);
    let other: Vec<u32> = (10_000..11_600).collect();
    assert_eq!(placed_by(tokens(&other), "another-prompt"), cold);
    // Text alone bypasses the index and counts in full.
    let text = |text| Prompt {
        text: Some(text),
        ..Prompt::NONE
    };
    let (under, at) = ("x".repeat(2_047), "x".repeat(2_048));
    assert_eq!(placed_by(text(&under), "text-under"), warm);
    assert_eq!(placed_by(text(&at), "text-at"), cold);
    assert_eq!(placed_by(Prompt::NONE, "none"), warm);
}

/// Matching and placement reuse the call's first estimate even if the index changes between asks.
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
    prompt_entry::stores(engine, &index, list[1].as_ref(), &long);
    assert_eq!(made.make(spec).facts.uncached_tokens(), 1_600);
    assert_eq!(made.matched(spec).uncached_tokens(), 1_600);
    let again = Made::asked(engine.loaded(), &request, &call);
    assert_eq!(again.make(spec).facts.uncached_tokens(), 1_600);
    let next = Call::default();
    let made = Made::asked(engine.loaded(), &request, &next);
    assert_eq!(made.make(spec).facts.uncached_tokens(), 0);
    assert_eq!(made.matched(spec).uncached_tokens(), 0);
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

/// A match by estimate needs prompt hashes, ruling out early picks and draws.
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

/// The wildcard priority cap must let requests reach the priority-10 binding.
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

    // Tenant text takes precedence over a supplied fingerprint.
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

/// The plain profile neither reads holders nor records sends for later prefix matches.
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

    let short: Vec<u32> = (1_000..1_064).collect();
    let mut took = BTreeSet::new();
    for _ in 0..4 {
        let (profile, id, overlap) = place(&short);
        assert_eq!((profile, overlap), ("plain", Overlap::NONE));
        took.insert(id);
    }
    assert_eq!(took.len(), 4);

    let grown: Vec<u32> = (1_000..1_256).collect();
    let (profile, _, overlap) = place(&grown);
    assert_eq!(profile, held);
    miss(overlap);
    assert_eq!(place(&long), (profile, holder, all));
}

/// A canary that names holders the same way also reads and writes the shared table.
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

    let long: Vec<u32> = (0..256).collect();
    let (profile, holder, first) = place(engine, &members, MODEL, &long);
    assert_eq!(profile, held);
    assert_eq!(first.blocks, 0);
    let (profile, id, overlap) = place(engine, &members, MODEL, &long[..120]);
    assert_eq!(profile, "alike");
    assert_eq!(id, holder);
    assert_ne!(overlap.blocks, 0);
    assert_eq!(overlap.source, OverlapSource::Predictor);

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

    // Models with disjoint bindings can use different holder rules. Each list keys its
    // record by the model its workers advertise, so each pool must list its own model.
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

/// With a fresh seed per request and no key source, a repeated long prompt may switch sides.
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

/// Requires three workers. Returns counts by worker, the first six picks in order and rule calls.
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

/// The hold resolves the binding once from request facts before the first decision.
#[test]
fn a_ruled_request_of_a_model_bound_by_a_request_fact_is_held_ahead() {
    let (shares, six, asked) = ruled_600(by_size(), &pool(3), Prompt::NONE, "short");
    assert_eq!(shares, [0, 300, 300]);
    let turn_about = six.windows(2).all(|pair| pair[0] != pair[1]);
    assert!(turn_about, "the first six: {six:?}");
    assert_eq!(asked, 2_400, "the list once a request, then the pick");
}

/// Here `draws` skips the hold, so the rule checks targets in decision order.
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

/// Either profile can require a hold because it precedes the key and seed used for the draw.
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
    let by_model = |own: &str, next: &str| {
        let names = names(own, next);
        engine_of_bindings(format!(r#"{{"match":{{"model":"*"}},{names}}}"#))
    };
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

const SHOWN: &str = "x-tier";

/// Binding lookup reads the header exposed by the view even though these bindings match by size.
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

/// The engine counts a panic reading headers for the hold as a decision fault.
#[test]
fn a_header_reader_that_panics_at_the_hold_costs_its_request_alone() {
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

/// The budget starts before binding lookup and includes the hold's per-worker rule checks.
#[test]
fn the_facts_at_a_hold_spend_the_requests_budget() {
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
        // Repeat the same delay with over 70 minutes of budget.
        headers.read.set(false);
        let roomy = PlaceRequest {
            budget_micros: u32::MAX,
            ..request
        };
        let placement = engine.place(&roomy).expect("a placement");
        assert_eq!(placement.profile, "short", "{said}");
    }
}

/// When the rule excludes a worker, the remaining workers take turns independently.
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

/// Using the full size for the hold would select `cold` and skip the hold `warm` requires.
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

/// Here profiles that read sent prefixes share the model's record even with separate holder tables.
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

    // `indexed` uses only cache events. It gets none here and records no sent prefixes.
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

    let engine = taken(&bound(&held, "narrow"));
    let members = PublishedList::new(pool(4));
    let (profile, holder, _) = place(engine, &members, short, "");
    assert_eq!(profile, "narrow");
    let (profile, id, overlap) = place(engine, &members, &long, "");
    assert_eq!((profile, id), (held.as_str(), holder));
    assert_ne!(overlap.blocks, 0);
    assert_eq!(overlap.source, OverlapSource::Predictor);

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

    // The pin places a new prompt. The keyless repeat tests whether the profile recorded it.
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
