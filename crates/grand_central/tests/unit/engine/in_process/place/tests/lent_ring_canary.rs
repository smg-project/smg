//! The cases of a canary profile on the ring a request's caller lends: a
//! canary whose profile reads the ring by a place of its own. A request the
//! canary takes stands on the lent ring where the canary profile reads it,
//! a request it leaves where the binding's own profile does, and each is
//! stated one list of places: its deciding profile's.

use super::{lent_ring_shadows::Walked, overriding::went, *};
use crate::document::spec::{ProfileNames, TenantSpec};

/// The header a case's canary names its requests by.
const BY_HEADER: &str = "x-canary";

/// The name a case gives its canary's profile: the last of its document's
/// names.
const NEXT: &str = "zz-next";

/// Makes the profile [`NEXT`] of `document` the canary of its first
/// binding, for the requests `by` names: a header the request carries, or
/// a share.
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

/// A canary for the requests that carry the header [`BY_HEADER`]: nothing
/// is drawn, so a case says which side each of its requests falls on.
fn by_header() -> serde_json::Value {
    serde_json::json!({ "header": { "name": BY_HEADER } })
}

/// The document of the preset `own` with the profile of the preset `ring`
/// as [`NEXT`], its binding's canary ([`canary_of`]). Where the binding's
/// own preset reads no ring, the document is the ring preset's with the
/// own preset's profile in the binding's place: the binding keeps the
/// ring preset's routing key.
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

/// The catalog of a host that lends its ring and asks by the placing
/// calls. The calls' sum says that a request states its canary profile's
/// own places, and the validator takes a case's canary by that word.
fn lender() -> StageRegistry {
    StageRegistry::builtin()
        .lending_rings()
        .asking_by_placing_calls()
}

/// The engine of `document` as such a host holds it: validated over the
/// catalog of [`lender`].
fn lender_of(document: &PolicySpec) -> &'static InProcess {
    let spec = AppliedSpec::validate_in(document, &lender(), &[]);
    hosted(InProcess::new(spec.expect("the document validates")))
}

/// A canary profile that places by a ring walks the ring its request is
/// lent, behind a binding's own profile that reads none. A request the
/// canary leaves states no place: the lent ring is not walked, and the
/// binding's own profile takes the idle worker. A request the canary
/// takes is stated the place of its key by the canary profile's word, and
/// goes to the ring's owner, which is the busy worker. The lender is asked
/// for the canary's requests alone.
#[test]
fn a_canary_alone_walks_the_lent_ring_for_the_requests_it_takes() {
    let document = ring_canary("least_load", "consistent_hashing", by_header());
    let engine = lender_of(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let addresses = list.iter().map(|worker| worker.url().to_owned());
    let ring = Walked(Lent(addresses.collect()), AtomicU32::new(0));
    // The key stands at the second address: the ring's owner is the busy
    // worker, and the binding's own profile takes the idle one.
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

/// A decision made again in one call keeps the places its request stated.
/// The document keeps no health filter, and the four workers the ring
/// reaches first from the key are not ready. The canary's first decision
/// names those four. The call can send to none of them, gives the decision
/// up and asks again. The request is made anew, the canary takes it again,
/// and it is stated the canary profile's place again: the second decision
/// is the canary profile's too, and its walk of the lent ring ends on the
/// fifth worker from the key.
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
    // The ring stands in the list's order: a walk from the key's place
    // reaches the workers in that order, around.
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

/// The prefix preset with a second profile of the prefix form, `depth`
/// tokens deep, as its binding's canary ([`canary_of`]): the binding's own
/// profile cuts a request by the stock depth, 256 tokens. The stock weight
/// keeps a ring's owner above the least loaded worker.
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

/// A canary profile of the prefix form that cuts a request by another
/// depth than the binding's own profile is stated the places of its own
/// heads. The binding's own profile walks the lent ring from the place of
/// the prompt's 256 tokens, and the canary's from the place of the first
/// sixteen: each walk reaches a worker of its own, and neither is the idle
/// worker. A request falls on one side at each call, by the header it
/// carries, and the two sides' lists do not mix across calls.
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

/// A ring that places a key's own text at one place and a head at another,
/// and counts what it is asked about, the keys first. Its walk reaches one
/// worker from the key's place and another from a head's.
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

    /// The keys and the heads the ring was asked about so far.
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

/// The ring preset whose profile places a routing value by its own text,
/// with the prefix preset's profile as its binding's canary: the two read
/// the ring by two forms.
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

/// A canary profile of the prefix form behind a binding's own profile that
/// places a routing value by its own text. A request the canary leaves is
/// stated the place of its key, and one the canary takes the places of its
/// heads: the key leads the prompt, so its text is the one head, asked of
/// the lender as a head.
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

/// The mirror of [`two_forms`]: the prefix preset, whose profile places a
/// prompt by its heads, with the ring preset's profile as its binding's
/// canary.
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

/// A canary profile that places a routing value by its own text behind a
/// binding's own profile of the prefix form. A request the canary leaves
/// is stated the places of its heads, and one the canary takes the place
/// of its key's own text. The binding's own statement fills no place for
/// a key's text, so the canary's statement is the first to ask the lender
/// for it, once a request the canary takes.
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

/// The canary is asked once, of the made request, and the side it says is
/// the side whose places the request states. Under a canary of half its
/// binding's requests, behind an own profile of another ring form, each
/// keyed request is decided by one of the two profiles. One the canary's
/// profile decides was asked of the lender as a head and went where a
/// head's walk reaches. One the binding's own decides was asked as a key's
/// own text and went where that walk reaches. A key falls on one side at
/// every call. A request with no key is drawn by its seed, on either side,
/// and asks the lender nothing.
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
    // No key: nothing to place by either form.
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

/// A canary by tenants on the lent ring, over a lender's catalog that says
/// it states each request's tenant. The tenant a request states names its
/// side, at every call, and the side's profile is the one whose places the
/// request states. A request of the canary's tenant is asked of the lender
/// as a head, behind the place of its key that its making stated. A
/// request of another tenant, or of none, is asked as a key's own text
/// alone.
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
    // Where the request went and under which profile, and the keys and the
    // heads the call asked the lender about.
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

/// A binding that names a canary and a shadow, each with a ring place of
/// its own behind an own profile that reads no ring. A request the canary
/// takes asks no shadow, and walks the lent ring by the canary's place.
/// A request the canary leaves is decided by the binding's own profile,
/// which reads no ring, and its shadow walks the lent ring by the shadow's
/// own place. The two profiles' lists stand apart, in either order of the
/// calls.
#[test]
fn a_canary_and_a_shadow_each_walk_the_lent_ring_by_a_place_of_their_own() {
    // The canary places the key's own text, and the shadow the key as the
    // prompt's one head.
    let mut document = ring_canary("least_load", "consistent_hashing", by_header());
    let prefix = PolicySpec::preset("prefix_hash").expect("a built-in preset");
    let twin = prefix.profiles.into_values().next();
    document
        .profiles
        .insert("zz-twin".into(), twin.expect("the preset's profile"));
    document.bindings[0].shadow = Some(ShadowSpec::Profile("zz-twin".into()));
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
    // Where the request went, the keys and the heads the lender was asked
    // about so far, and the shadow's counts: agreed, another target,
    // another outcome, skipped.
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
    // The canary's request goes to the owner of the key's place, and no
    // shadow is asked: no head is placed, and nothing is counted.
    assert_eq!(placed(true), (1, [1, 0], [0; 4]), "the canary's");
    // The binding's own profile takes the idle worker, and its shadow
    // walks the ring from the head's place to another target.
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

/// A request that names its profile is the canary's at no draw: the
/// document held for a name leaves the canary out, and states the named
/// profile's own places. Under a binding that says `override: allowed`,
/// with an own profile that reads no ring and a canary that places by one,
/// a request that carries the canary's header and names the canary's
/// profile walks the lent ring as that profile's own request. One that
/// names another profile of the document is placed by it, and the lender
/// is asked nothing.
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
    // The canary takes the request that names no profile.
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
