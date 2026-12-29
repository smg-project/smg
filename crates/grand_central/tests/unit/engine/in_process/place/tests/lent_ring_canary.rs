use super::{lent_ring_shadows::Walked, overriding::went, *};
use crate::document::spec::{ProfileNames, TenantSpec};

const BY_HEADER: &str = "x-canary";

/// The `zz-` prefix puts the canary after the live profile.
const NEXT: &str = "zz-next";

fn canary_of(document: &mut PolicySpec, by: serde_json::Value) {
    let mut canary = by;
    canary["profile"] = NEXT.into();
    document.bindings[0].canary = serde_json::from_value(canary).ok();
    assert!(
        document.bindings[0].canary.is_some(),
        "a canary of this build"
    );
    document.view.headers.push(BY_HEADER.to_owned());
    document.generation = 1;
}

fn by_header() -> serde_json::Value {
    serde_json::json!({ "header": { "name": BY_HEADER } })
}

fn ring_canary(own: &str, ring: &str, by: serde_json::Value) -> PolicySpec {
    let mut document = PolicySpec::preset(ring).expect("a built-in preset");
    let next = document.profiles.clone().into_values().next();
    let live = PolicySpec::preset(own).expect("a built-in preset");
    let live = live.profiles.into_values().next();
    document.profiles.clear();
    document
        .profiles
        .insert("live".into(), live.expect("the preset's profile"));
    document
        .profiles
        .insert(NEXT.into(), next.expect("the ring preset's profile"));
    document.bindings[0].profile = Some("live".into());
    canary_of(&mut document, by);
    document
}

fn lender() -> StageRegistry {
    StageRegistry::builtin()
        .lending_rings()
        .asking_by_placing_calls()
}

fn lender_of(document: &PolicySpec) -> &'static InProcess {
    let spec = AppliedSpec::validate_in(document, &lender(), &[]);
    hosted(InProcess::new(spec.expect("the document validates")))
}

#[test]
fn a_canary_alone_walks_the_lent_ring_for_the_requests_it_takes() {
    let document = ring_canary("least_load", "consistent_hashing", by_header());
    let engine = lender_of(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let addresses = list.iter().map(|worker| worker.url().to_owned());
    let ring = Walked(Lent(addresses.collect()), AtomicU32::new(0));
    // Make the key's owner busy so `least_load` and the ring choose different workers.
    assert_eq!(ring.position("conv-1") % 2, 1, "the key's owner");
    for _ in 0..8 {
        list[1].increment_load();
    }
    let keyed = [("x-smg-routing-key", "conv-1")];
    let taken = [("x-smg-routing-key", "conv-1"), (BY_HEADER, "1")];
    let placed = |canary: bool| {
        let headers: &dyn HeaderRead = if canary { &taken } else { &keyed };
        let request = PlaceRequest {
            headers,
            ring: Some(&ring),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let (at, label) = went(&list, engine.place(&request));
        (at, label, ring.1.load(atomic::Ordering::Relaxed))
    };
    assert_eq!(placed(false), (0, "live", 0), "a request the canary leaves");
    assert_eq!(placed(true), (1, NEXT, 1), "a request the canary takes");
    assert_eq!(placed(false), (0, "live", 1), "and one it leaves again");
    assert_eq!(engine.faults(), 0, "no fault");
}

#[test]
fn a_decision_made_again_in_one_call_states_the_canary_profiles_place_again() {
    let mut document = ring_canary("least_load", "consistent_hashing", by_header());
    for profile in document.profiles.values_mut() {
        profile
            .filter
            .retain(|filter| *filter != FilterSpec::Name("healthy".to_owned()));
    }
    let engine = lender_of(&document);
    let list = pool(6);
    let members = PublishedList::new(Arc::clone(&list));
    let addresses = list.iter().map(|worker| worker.url().to_owned());
    let ring = Walked(Lent(addresses.collect()), AtomicU32::new(0));
    let from = (ring.position("conv-1") % 6) as usize;
    for behind in 0..4 {
        list[(from + behind) % 6].set_status(WorkerStatus::NotReady);
    }
    let taken = [("x-smg-routing-key", "conv-1"), (BY_HEADER, "1")];
    let request = PlaceRequest {
        headers: &taken,
        ring: Some(&ring),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placed = went(&list, engine.place(&request));
    assert_eq!(placed, ((from + 4) % 6, NEXT), "the fifth from the key");
    let walks = ring.1.load(atomic::Ordering::Relaxed);
    assert_eq!(walks, 2, "each ask walked the ring from the canary's place");
    assert_eq!(engine.faults(), 0, "no fault");
}

/// The live depth stays at 256 tokens. The stock weight lets the owner beat the idle worker here.
fn prefix_canary(depth: u32) -> PolicySpec {
    let mut document = PolicySpec::preset("prefix_hash").expect("a built-in preset");
    let own = document.profiles.values().next().cloned();
    let mut next = own.expect("the preset's profile");
    next.score[0] = ScoreStage::ConsistentHash(ConsistentHashParams {
        weight: 8.0,
        prefix_tokens: Some(depth),
        ..ConsistentHashParams::default()
    })
    .into();
    document.profiles.insert(NEXT.into(), next);
    canary_of(&mut document, by_header());
    document
}

#[test]
fn a_canary_of_another_depth_walks_the_lent_ring_from_its_own_head() {
    let engine = lender_of(&prefix_canary(16));
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    for busy in [1, 2] {
        for _ in 0..8 {
            list[busy].increment_load();
        }
    }
    let ring = ByDepth {
        shallowest: list[2].url().to_owned(),
        deeper: list[1].url().to_owned(),
    };
    let ids: Vec<u32> = (0..256).collect();
    let taken = [(BY_HEADER, "1")];
    let placed = |canary: bool| {
        let headers: &dyn HeaderRead = if canary { &taken } else { &() };
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids),
                ..Prompt::NONE
            },
            headers,
            ring: Some(&ring),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        went(&list, engine.place(&request)).0
    };
    assert_eq!(placed(false), 1, "the binding's own depth");
    assert_eq!(placed(true), 2, "the canary's depth");
    assert_eq!(placed(false), 1, "the binding's own depth again");
    assert_eq!(placed(true), 2, "the canary's depth again");
    assert_eq!(engine.faults(), 0, "no fault");
}

/// Separate workers distinguish the two forms. `asked` counts key lookups first, then heads.
#[derive(Debug)]
struct ByForm {
    of_key: String,
    of_head: String,
    asked: [AtomicU32; 2],
}

impl ByForm {
    fn of(of_key: &Arc<dyn Worker>, of_head: &Arc<dyn Worker>) -> Self {
        Self {
            of_key: of_key.url().to_owned(),
            of_head: of_head.url().to_owned(),
            asked: [AtomicU32::new(0), AtomicU32::new(0)],
        }
    }

    fn asked(&self) -> [u32; 2] {
        [0, 1].map(|at| self.asked[at].load(atomic::Ordering::Relaxed))
    }
}

impl LentRing for ByForm {
    fn position(&self, _: &str) -> u64 {
        self.asked[0].fetch_add(1, atomic::Ordering::Relaxed);
        1
    }

    fn head_position(&self, _: Head<'_>) -> Option<u64> {
        self.asked[1].fetch_add(1, atomic::Ordering::Relaxed);
        Some(2)
    }

    fn walk(&self, position: u64, take: &mut dyn FnMut(&str) -> bool) {
        let _ = take(if position == 1 {
            &self.of_key
        } else {
            &self.of_head
        });
    }
}

fn two_forms(by: serde_json::Value) -> PolicySpec {
    let mut document = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    let prefix = PolicySpec::preset("prefix_hash").expect("a built-in preset");
    let next = prefix.profiles.into_values().next();
    document
        .profiles
        .insert(NEXT.into(), next.expect("the preset's profile"));
    canary_of(&mut document, by);
    document
}

#[test]
fn a_canary_of_the_prefix_form_reads_heads_behind_a_profile_that_reads_the_key() {
    let document = two_forms(by_header());
    let Some(ProfileNames::One(own)) = document.bindings[0].profile.clone() else {
        panic!("expected one profile");
    };
    let engine = lender_of(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let ring = ByForm::of(&list[1], &list[0]);
    let keyed = [("x-smg-routing-key", "conv-1")];
    let taken = [("x-smg-routing-key", "conv-1"), (BY_HEADER, "1")];
    let placed = |canary: bool| {
        let headers: &dyn HeaderRead = if canary { &taken } else { &keyed };
        let request = PlaceRequest {
            headers,
            ring: Some(&ring),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let (at, label) = went(&list, engine.place(&request));
        (at, label.to_owned(), ring.asked()[1])
    };
    assert_eq!(placed(false), (1, own.clone(), 0), "the key's own place");
    assert_eq!(placed(true), (0, NEXT.to_owned(), 1), "the key as a head");
    assert_eq!(placed(false), (1, own, 1), "the key's own place again");
    assert_eq!(engine.faults(), 0, "no fault");
}

fn two_forms_turned(by: serde_json::Value) -> PolicySpec {
    let mut document = PolicySpec::preset("prefix_hash").expect("a built-in preset");
    let plain = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    let next = plain.profiles.into_values().next();
    document
        .profiles
        .insert(NEXT.into(), next.expect("the preset's profile"));
    canary_of(&mut document, by);
    document
}

#[test]
fn a_canary_that_reads_the_key_states_its_place_behind_a_profile_of_the_prefix_form() {
    let document = two_forms_turned(by_header());
    let Some(ProfileNames::One(own)) = document.bindings[0].profile.clone() else {
        panic!("expected one profile");
    };
    let engine = lender_of(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let ring = ByForm::of(&list[1], &list[0]);
    let keyed = [("x-smg-routing-key", "conv-1")];
    let taken = [("x-smg-routing-key", "conv-1"), (BY_HEADER, "1")];
    let placed = |canary: bool| {
        let headers: &dyn HeaderRead = if canary { &taken } else { &keyed };
        let request = PlaceRequest {
            headers,
            ring: Some(&ring),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let (at, label) = went(&list, engine.place(&request));
        (at, label.to_owned(), ring.asked()[0])
    };
    assert_eq!(placed(false), (0, own.clone(), 0), "the key as a head");
    assert_eq!(placed(true), (1, NEXT.to_owned(), 1), "the key's own place");
    assert_eq!(placed(false), (0, own, 1), "the key as a head again");
    assert_eq!(engine.faults(), 0, "no fault");
}

#[test]
fn the_side_that_decides_a_request_is_the_side_its_places_are_stated_by() {
    let document = two_forms(serde_json::json!({ "percent": 50 }));
    let Some(ProfileNames::One(own)) = document.bindings[0].profile.clone() else {
        panic!("expected one profile");
    };
    let engine = lender_of(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let ring = ByForm::of(&list[1], &list[0]);
    let mut sides = [0_u32; 2];
    for key in 0..64 {
        let key = format!("conv-{key}");
        let headers = [("x-smg-routing-key", key.as_str())];
        let request = PlaceRequest {
            headers: &headers,
            ring: Some(&ring),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let mut said = Vec::new();
        for _ in 0..2 {
            let before = ring.asked();
            let (at, label) = went(&list, engine.place(&request));
            let [keys, heads] = ring.asked();
            let asked = [keys - before[0], heads - before[1]];
            if label == NEXT {
                assert_eq!((at, asked[1]), (0, 1), "{key}: a head's place");
            } else {
                assert_eq!(label, own, "{key}: one of the binding's two");
                assert_eq!((at, asked), (1, [1, 0]), "{key}: the key's place");
            }
            said.push(label);
        }
        assert_eq!(said[0], said[1], "{key}: one side at every call");
        sides[usize::from(said[0] == NEXT)] += 1;
    }
    assert!(sides.iter().all(|side| *side > 8), "{sides:?} of 64 keys");
    let before = ring.asked();
    let request = PlaceRequest {
        ring: Some(&ring),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let mut drawn = [0_u32; 2];
    for _ in 0..64 {
        let (_, label) = went(&list, engine.place(&request));
        drawn[usize::from(label == NEXT)] += 1;
    }
    assert_eq!(ring.asked(), before, "a request with no key asks nothing");
    assert!(drawn.iter().all(|side| *side > 8), "{drawn:?} of 64 seeds");
    assert_eq!(engine.faults(), 0, "no fault");
}

#[test]
fn a_canary_by_tenants_states_its_tenants_requests_the_canary_profiles_places() {
    let mut document = two_forms(serde_json::json!({ "tenants": ["acme"] }));
    document
        .tenants
        .insert("acme".to_owned(), TenantSpec::default());
    let Some(ProfileNames::One(own)) = document.bindings[0].profile.clone() else {
        panic!("expected one profile");
    };
    let catalog = lender().stating_tenants();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(spec.expect("the document validates")));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let ring = ByForm::of(&list[1], &list[0]);
    let keyed = [("x-smg-routing-key", "conv-1")];
    let placed = |tenant: Option<&str>| {
        let before = ring.asked();
        let request = PlaceRequest {
            headers: &keyed,
            tenant,
            ring: Some(&ring),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let (at, label) = went(&list, engine.place(&request));
        let [keys, heads] = ring.asked();
        (at, label.to_owned(), [keys - before[0], heads - before[1]])
    };
    for _ in 0..4 {
        let taken = (0, NEXT.to_owned(), [1, 1]);
        assert_eq!(placed(Some("acme")), taken, "the canary's tenant");
        let left = (1, own.clone(), [1, 0]);
        assert_eq!(placed(Some("other")), left, "another tenant");
        assert_eq!(placed(None), left, "no tenant");
    }
    assert_eq!(engine.faults(), 0, "no fault");
}

#[test]
fn a_canary_and_a_shadow_each_walk_the_lent_ring_by_a_place_of_their_own() {
    let mut document = ring_canary("least_load", "consistent_hashing", by_header());
    let prefix = PolicySpec::preset("prefix_hash").expect("a built-in preset");
    let twin = prefix.profiles.into_values().next();
    document
        .profiles
        .insert("zz-twin".into(), twin.expect("the preset's profile"));
    document.bindings[0].compare = Some(ShadowSpec::Profile("zz-twin".into()));
    let engine = lender_of(&document);
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    for busy in [1, 2] {
        for _ in 0..8 {
            list[busy].increment_load();
        }
    }
    let ring = ByForm::of(&list[1], &list[2]);
    let keyed = [("x-smg-routing-key", "conv-1")];
    let taken = [("x-smg-routing-key", "conv-1"), (BY_HEADER, "1")];
    // Shadow counts are agreement, different target, different outcome and skipped, in order.
    let placed = |canary: bool| {
        let headers: &dyn HeaderRead = if canary { &taken } else { &keyed };
        let request = PlaceRequest {
            headers,
            ring: Some(&ring),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let (at, _) = went(&list, engine.place(&request));
        (at, ring.asked(), engine.shadow_kinds(0))
    };
    assert_eq!(placed(true), (1, [1, 0], [0; 4]), "the canary's");
    assert_eq!(placed(false), (0, [1, 1], [0, 1, 0, 0]), "the shadow's");
    assert_eq!(
        placed(true),
        (1, [2, 1], [0, 1, 0, 0]),
        "the canary's again"
    );
    assert_eq!(
        placed(false),
        (0, [2, 2], [0, 2, 0, 0]),
        "the shadow's again"
    );
    assert_eq!(engine.faults(), 0, "no fault");
}

#[test]
fn a_request_that_names_its_profile_states_the_named_profiles_places() {
    let mut document = ring_canary("least_load", "consistent_hashing", by_header());
    let turns = PolicySpec::preset("round_robin").expect("a built-in preset");
    let turns = turns.profiles.into_values().next();
    document
        .profiles
        .insert("turns".into(), turns.expect("the preset's profile"));
    let allowed = serde_json::from_value(serde_json::json!("allowed"));
    document.bindings[0].profile_override = allowed.expect("the word of this build");
    let catalog = lender().naming_profiles();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(spec.expect("the document validates")));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let ring = ByForm::of(&list[1], &list[0]);
    for _ in 0..8 {
        list[1].increment_load();
    }
    let taken = [("x-smg-routing-key", "conv-1"), (BY_HEADER, "1")];
    let request = PlaceRequest {
        headers: &taken,
        ring: Some(&ring),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    assert_eq!(went(&list, engine.place(&request)), (1, NEXT));
    assert_eq!(ring.asked(), [1, 0], "the key's place, once");
    let named = went(&list, engine.place_overriding(&request, NEXT.as_bytes()));
    assert_eq!(
        (named, ring.asked()),
        ((1, NEXT), [2, 0]),
        "its own request"
    );
    let (_, label) = went(&list, engine.place_overriding(&request, b"turns"));
    assert_eq!((label, ring.asked()), ("turns", [2, 0]), "another profile");
    assert_eq!(engine.faults(), 0, "no fault");
}

#[test]
fn a_canary_with_a_ring_of_its_own_walks_the_lent_ring_beside_a_request_match() {
    let mut document = two_forms(by_header());
    let Some(ProfileNames::One(own)) = document.bindings[0].profile.clone() else {
        panic!("expected one profile");
    };
    let mut fallback = document.bindings[0].clone();
    fallback.canary = None;
    document.bindings[0].matcher.prompt_tokens =
        serde_json::from_value(serde_json::json!({ "min": 64 })).ok();
    document.bindings.push(fallback);
    let engine = lender_of(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let ring = ByForm::of(&list[1], &list[0]);
    let keyed = [("x-smg-routing-key", "conv-1")];
    let taken = [("x-smg-routing-key", "conv-1"), (BY_HEADER, "1")];
    let long: Vec<u32> = (0..128).collect();
    let short: Vec<u32> = (0..16).collect();
    let placed = |ids: &[u32], canary: bool| {
        let headers: &dyn HeaderRead = if canary { &taken } else { &keyed };
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(ids),
                ..Prompt::NONE
            },
            headers,
            ring: Some(&ring),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        went(&list, engine.place(&request))
    };
    assert_eq!(placed(&long, false), (1, own.as_str()), "long baseline");
    assert_eq!(placed(&long, true), (0, NEXT), "long canary");
    assert_eq!(placed(&short, true), (1, own.as_str()), "short fallback");
    assert_eq!(engine.faults(), 0, "no fault");
}

#[test]
fn a_canary_with_a_ring_of_its_own_beside_a_shadow_and_request_match_skips_the_shadow() {
    let mut document = ring_canary("least_load", "consistent_hashing", by_header());
    let turns = PolicySpec::preset("round_robin")
        .expect("preset")
        .profiles
        .into_values()
        .next()
        .expect("profile");
    document.profiles.insert("zz-shade".into(), turns);
    let mut fallback = document.bindings[0].clone();
    fallback.canary = None;
    document.bindings[0].compare = Some(ShadowSpec::Profile("zz-shade".into()));
    document.bindings[0].matcher.prompt_tokens =
        serde_json::from_value(serde_json::json!({ "min": 64 })).ok();
    document.bindings.push(fallback);
    let engine = lender_of(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    for _ in 0..8 {
        list[1].increment_load();
    }
    let ring = ByForm::of(&list[1], &list[0]);
    let keyed = [("x-smg-routing-key", "conv-1")];
    let taken = [("x-smg-routing-key", "conv-1"), (BY_HEADER, "1")];
    let long: Vec<u32> = (0..128).collect();
    let placed = |canary: bool| {
        let headers: &dyn HeaderRead = if canary { &taken } else { &keyed };
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&long),
                ..Prompt::NONE
            },
            headers,
            ring: Some(&ring),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        went(&list, engine.place(&request))
    };
    assert_eq!(placed(true), (1, NEXT), "canary walks ring");
    assert_eq!(engine.shadow_kinds(0), [0; 4], "canary skips shadow");
    assert_eq!(placed(false), (0, "live"), "baseline picks idle");
    let kinds = engine.shadow_kinds(0);
    assert_eq!(kinds[0] + kinds[1], 1, "baseline runs shadow: {kinds:?}");
    assert_eq!(engine.faults(), 0, "no fault");
}
