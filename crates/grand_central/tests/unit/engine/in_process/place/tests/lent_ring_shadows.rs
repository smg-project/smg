//! Shadow profiles on the ring a request's caller lends: which shadow is lent it, where it walks
//! it beside a live profile that reads none, what a filter declaring the ring need is shown, the
//! ring a prefill's shadow judges its admission limit on, and what the lender is asked for a
//! pair's two shadows.

use super::*;
use crate::document::spec::ProfileNames;

/// A shadow reading a ring by another kind of place than the live profile is lent none: for a
/// client-keyed request `prefix_hash` has no place and takes the fewest-requests worker
/// (`PrefixHashPolicy::select_worker_impl`), so the shadow names the idle worker, another target.
#[test]
fn a_shadow_of_another_ring_form_is_lent_no_ring() {
    let mut document = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    let prefix = PolicySpec::preset("prefix_hash").expect("a built-in preset");
    let twin = prefix.profiles.into_values().next();
    document
        .profiles
        .insert("twin".into(), twin.expect("the preset's profile"));
    document.bindings[0].shadow = Some(ShadowSpec::Profile("twin".into()));
    document.generation = 1;
    let engine = hosted(engine_of(&document));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let ring = Lent(vec![list[0].url().to_owned()]);
    list[0].increment_load();
    list[0].increment_load();
    let headers = [("x-forwarded-for", "10.0.0.1")];
    let request = PlaceRequest {
        headers: &headers,
        ring: Some(&ring),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placement = engine.place(&request).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &list[0]), "the ring's owner");
    // Agreed, another target, another outcome, skipped.
    let counted = engine.shadow_kinds(0);
    assert_eq!(counted, [0, 1, 0, 0]);
}

/// [`Lent`], with a count of its walks.
#[derive(Debug)]
pub(super) struct Walked(pub(super) Lent, pub(super) AtomicU32);

impl LentRing for Walked {
    fn position(&self, key: &str) -> u64 {
        self.0.position(key)
    }

    fn head_position(&self, head: Head<'_>) -> Option<u64> {
        self.0.head_position(head)
    }

    fn walk(&self, position: u64, take: &mut dyn FnMut(&str) -> bool) {
        self.1.fetch_add(1, atomic::Ordering::Relaxed);
        self.0.walk(position, take);
    }
}

/// A shadow that places as its live profile does is lent the ring and walks it; one of the prefix
/// form cutting by another depth is lent none, as the places stated are the live profile's heads'.
#[test]
fn a_shadow_is_lent_the_ring_where_it_places_as_its_live_profile_does() {
    // The lent ring's walks under one request, and the shadow's counts.
    let walks = |live: &str, twin: &str, depth: Option<u32>| {
        let mut document = PolicySpec::preset(live).expect("a built-in preset");
        let twin = PolicySpec::preset(twin).expect("a built-in preset");
        let mut twin = twin.profiles.into_values().next().expect("its profile");
        if let Some(depth) = depth {
            twin.score[0] = ScoreStage::ConsistentHash(ConsistentHashParams {
                prefix_tokens: Some(depth),
                ..ConsistentHashParams::default()
            })
            .into();
        }
        document.profiles.insert("twin".into(), twin);
        document.bindings[0].shadow = Some(ShadowSpec::Profile("twin".into()));
        document.generation = 1;
        let engine = hosted(engine_of(&document));
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let ring = Walked(Lent(vec![list[0].url().to_owned()]), AtomicU32::new(0));
        let ids: Vec<u32> = (0..64).collect();
        let headers = [("x-smg-routing-key", "conv-1")];
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids),
                ..Prompt::NONE
            },
            headers: &headers,
            ring: Some(&ring),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placement = engine.place(&request).expect("a placement");
        assert!(Arc::ptr_eq(&placement.worker, &list[0]), "the ring's owner");
        let counted = engine.shadow_kinds(0);
        (ring.1.load(atomic::Ordering::Relaxed), counted)
    };
    let (plain, prefix) = ("consistent_hashing", "prefix_hash");
    for (live, other) in [(plain, prefix), (prefix, plain)] {
        let (alone, _) = walks(live, other, None);
        assert!(alone > 0, "{live}: the live profile walks the lent ring");
        let (both, counted) = walks(live, live, None);
        assert_eq!(both, 2 * alone, "{live}: its twin walks it too");
        assert_eq!(counted, [1, 0, 0, 0], "{live}: the two agree");
    }
    let (alone, _) = walks(prefix, plain, None);
    let (another_depth, _) = walks(prefix, prefix, Some(128));
    assert_eq!(another_depth, alone, "a shadow of another depth");
}

/// Behind a live profile that reads no ring, a ring-placing shadow is lent it and names the owner.
/// The lender is asked by the shadow's rules: not under its budget floor; a panic costs nothing.
#[test]
fn a_shadow_alone_walks_the_lent_ring() {
    // The view keeps the ring preset's key; its profile is the shadow and `least_load`'s decides.
    let mut document = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    let twin = document.profiles.keys().next().cloned();
    let live = PolicySpec::preset("least_load").expect("a built-in preset");
    let live = live.profiles.into_values().next();
    document
        .profiles
        .insert("live".into(), live.expect("the preset's profile"));
    document.bindings[0].profile = Some("live".into());
    document.bindings[0].shadow = twin.map(ShadowSpec::Profile);
    document.generation = 1;
    let engine = hosted(engine_of(&document));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let addresses = list.iter().map(|worker| worker.url().to_owned());
    let ring = Walked(Lent(addresses.collect()), AtomicU32::new(0));
    // The key stands at the second address: the ring's owner is the
    // busy worker, and the live profile takes the idle one.
    assert_eq!(ring.position("conv-1") % 2, 1, "the key's owner");
    for _ in 0..8 {
        list[1].increment_load();
    }
    let headers = [("x-smg-routing-key", "conv-1")];
    let counted = || engine.shadow_kinds(0);
    let placed = |ring: &dyn LentRing, budget_micros| {
        let request = PlaceRequest {
            headers: &headers,
            ring: Some(ring),
            budget_micros,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placement = engine.place(&request).expect("a placement");
        assert!(Arc::ptr_eq(&placement.worker, &list[0]), "the idle worker");
        (counted(), engine.faults())
    };
    let said = placed(&ring, 0);
    let walks = ring.1.load(atomic::Ordering::Relaxed);
    assert_eq!((walks, said), (1, ([0, 1, 0, 0], 0)), "the lent ring");
    // Under the shadow's floor the lender is asked nothing.
    assert_eq!(placed(&Unasked, 500), ([0, 1, 0, 1], 0), "a short budget");
    // A lender that panics is its shadow's fault: counted, and nothing is compared.
    assert_eq!(placed(&Unasked, 0), ([0, 1, 0, 1], 1), "a lender's panic");
    // A request no worker serves is refused ahead of its shadow.
    let unserved = PlaceRequest {
        headers: &headers,
        ring: Some(&Unasked),
        demands: Demands {
            vision: true,
            ..Demands::default()
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let refused = |emptied_by| {
        Some(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            emptied_by,
            retry_after_secs: 1,
            side: None,
        })
    };
    assert_eq!(engine.place(&unserved).err(), refused("vision"));
    assert_eq!((counted(), engine.faults()), ([0, 1, 0, 1], 1), "a refusal");
    // With no worker listed the lender is asked nothing, and the two refusals count as agreed.
    let nobody = PublishedList::new(pool(0));
    let empty = PlaceRequest {
        headers: &headers,
        ring: Some(&Unasked),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(nobody.lent()))
    };
    assert_eq!(engine.place(&empty).err(), refused("none"));
    assert_eq!((counted(), engine.faults()), ([1, 1, 0, 1], 1), "nobody");
}

/// The `least_load` pair with the ring pair of `prefill` and `decode` as its sides' shadows; the
/// view keeps the ring pair's routing key and the `least_load` profiles decide. `after` picks the
/// decode once the prefill is sent.
fn ring_shadowed(prefill: &str, decode: &str, after: bool) -> PolicySpec {
    let document = PolicySpec::pair_presets(prefill, decode);
    let mut document = document.expect("the pair presets");
    let live = PolicySpec::pair_presets("least_load", "least_load").expect("the pair presets");
    let profiles = &mut document.profiles;
    let sides = live.profiles.into_iter().map(|(side, live)| {
        let twin = profiles.insert(side.clone(), live);
        let name = format!("{side}-next");
        profiles.insert(name.clone(), twin.expect("the side's ring profile"));
        (side, name)
    });
    let sides = ShadowSpec::Sides(sides.collect());
    document.bindings[0].shadow = Some(sides);
    if after {
        document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    }
    document.generation = 1;
    document
}

/// What each side's shadow said under `engine`, as `[agreed, another target, another outcome,
/// skipped]`: the prefill's shadow, the decode's, and the decode's beside a decode decided again.
fn sides_said(engine: &InProcess) -> [[u64; 4]; 3] {
    use crate::engine::explain::shadow::ShadowSide;

    let mut kinds = [[0; 4]; 3];
    let _ = engine.shadow_counts(|count| {
        let side = match count.side {
            ShadowSide::Prefill => 0,
            ShadowSide::Decode => 1,
            ShadowSide::DecodeAgain => 2,
            _ => return,
        };
        kinds[side][count.kind.index()] = count.count;
    });
    kinds
}

/// Behind live sides that read no ring, each side's ring-placing shadow is lent it and names the
/// owner; a plain-ring shadow is stated the key's text, a prefix-form one the key as the one head.
#[test]
fn a_sides_shadow_alone_walks_the_lent_ring() {
    // Walks of the lent ring under one request, each side's shadow's words, and the faults.
    let walks = |prefill: &str, decode: &str, lifted: bool| {
        let document = ring_shadowed(prefill, decode, false);
        let engine = hosted(engine_of(&document));
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
        let addresses = list.iter().map(|worker| worker.url().to_owned());
        let ring = Walked(Lent(addresses.collect()), AtomicU32::new(0));
        // As in the test above: the key's owner is the busy worker.
        assert_eq!(ring.position("conv-1") % 2, 1, "the key's owner");
        for _ in 0..8 {
            list[1].increment_load();
        }
        // Every worker overloaded: no prefill stands but for the veto, and
        // the pair is made past it, which the prefill's buffer marks.
        if lifted {
            for worker in list.iter() {
                worker.set_overloaded(true);
            }
        }
        let headers = [("x-smg-routing-key", "conv-1")];
        let request = PlaceRequest {
            headers: &headers,
            ring: Some(&ring),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair_of(&members, &classes)))
        };
        let placement = engine.place(&request).expect("a pair");
        assert!(Arc::ptr_eq(&placement.worker, &list[0]), "the idle worker");
        (
            ring.1.load(atomic::Ordering::Relaxed),
            sides_said(engine),
            engine.faults(),
        )
    };
    let (plain, prefix) = ("consistent_hashing", "prefix_hash");
    let (agreed, another) = ([1, 0, 0, 0], [0, 1, 0, 0]);
    assert_eq!(
        walks(plain, plain, false),
        (2, [another, another, [0; 4]], 0),
        "the ring's owner"
    );
    // The key as the prefix form's one head stands at the idle worker on the lent ring: that side's
    // shadow agrees with its live side, and the plain ring's beside it names the key's owner.
    assert_eq!(
        walks(plain, prefix, false),
        (2, [another, agreed, [0; 4]], 0),
        "the decode's prefix form"
    );
    assert_eq!(
        walks(prefix, plain, false),
        (2, [agreed, another, [0; 4]], 0),
        "the prefill's prefix form"
    );
    // Beside a pair made past a veto that left the prefills nobody, each
    // side's shadow follows the pair's default, and its scorer picks the
    // ring's owner there on the lent ring, as it would promoted.
    assert_eq!(
        walks(plain, plain, true),
        (2, [another, another, [0; 4]], 0),
        "the veto's mark"
    );
}

/// An encode request placed in one call asks each side's shadow of its pair at its first decision,
/// lent the ring as for a pair: with no item it walks it once a side, with an item no less.
#[test]
fn an_encode_requests_sides_shadows_walk_the_ring_its_call_lends() {
    use crate::{document::spec::PlanName, engine::EncoderFacts};

    // Walks of the lent ring under one request of `keys`, and each side's shadow's words.
    let walks = |keys: &[Identity<'_>]| {
        let plain = "consistent_hashing";
        let mut document = ring_shadowed(plain, plain, false);
        let encode = PolicySpec::preset("least_load").expect("a built-in preset");
        let encode = encode.profiles.into_values().next();
        let encode = encode.expect("the preset's profile");
        document.profiles.insert("encode".into(), encode);
        let binding = &mut document.bindings[0];
        binding.plan = Some(PlanName::Epd);
        let Some(ProfileNames::Sides(sides)) = &mut binding.profile else {
            panic!("expected profiles by side");
        };
        sides.insert("encode".into(), "encode".into());
        let engine = hosted(engine_of(&document));
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let encoder = [ready_worker("http://encoder-0:8000", MODEL)];
        let encoder: Arc<[Arc<dyn Worker>]> = encoder.into_iter().collect();
        let encoders = PublishedList::new(encoder);
        let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
        let addresses = list.iter().map(|worker| worker.url().to_owned());
        let ring = Walked(Lent(addresses.collect()), AtomicU32::new(0));
        // As above: the key's owner is the busy worker.
        assert_eq!(ring.position("conv-1") % 2, 1, "the key's owner");
        for _ in 0..8 {
            list[1].increment_load();
        }
        let said = [EncoderFacts {
            class: 1,
            ..EncoderFacts::default()
        }];
        let lists = EncodeLists {
            pair: pair_of(&members, &classes),
            encoders: encoders.lent(),
            encoders_places: None,
            encoders_stalled: &[],
            encoders_held: &[],
            facts: &said,
            prefill_classes: &[1, 1],
            prepared_input: false,
        };
        let headers = [("x-smg-routing-key", "conv-1")];
        let items = EncodeItems {
            keys,
            ..EncodeItems::default()
        };
        let request = PlaceRequest {
            headers: &headers,
            ring: Some(&ring),
            encode: Some(items),
            ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
        };
        let placement = engine.place(&request).expect("a placement");
        assert!(Arc::ptr_eq(&placement.worker, &list[0]), "the idle worker");
        assert_eq!(placement.encoders.workers().len(), keys.len());
        (ring.1.load(atomic::Ordering::Relaxed), sides_said(engine))
    };
    let another = [0, 1, 0, 0];
    let said = [another, another, [0; 4]];
    assert_eq!(walks(&[]), (2, said), "a request with no item");
    let (walked, with_an_item) = walks(&[Identity::plain("item")]);
    assert!(walked >= 2, "once a side: {walked}");
    assert_eq!(with_an_item, said, "a request with an item");
}

/// [`ring_shadowed`] with the prefix form as both sides' shadows, the
/// decode's `depth` tokens deep where one is named: the prefill's cuts a
/// request by the stock depth, 256 tokens. The stock weight keeps the
/// ring's owner above the least loaded worker.
fn prefix_shadowed(depth: Option<u32>, after: bool) -> PolicySpec {
    let mut document = ring_shadowed("prefix_hash", "prefix_hash", after);
    if let Some(depth) = depth {
        let decode = document.profiles.get_mut("decode-next");
        decode.expect("the decode's shadow").score[0] =
            ScoreStage::ConsistentHash(ConsistentHashParams {
                weight: 8.0,
                prefix_tokens: Some(depth),
                ..ConsistentHashParams::default()
            })
            .into();
    }
    document
}

/// A pair's two shadows of the prefix form walk the lent ring once each, of one depth and of two:
/// a routing value that leads the prompt is the request's one head under both rules.
#[test]
fn both_sides_shadows_of_the_prefix_form_walk_the_lent_ring() {
    let walks = |depth: Option<u32>| {
        let document = prefix_shadowed(depth, false);
        let engine = hosted(engine_of(&document));
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
        let addresses = list.iter().map(|worker| worker.url().to_owned());
        let ring = Walked(Lent(addresses.collect()), AtomicU32::new(0));
        let headers = [("x-smg-routing-key", "conv-1")];
        let request = PlaceRequest {
            headers: &headers,
            ring: Some(&ring),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair_of(&members, &classes)))
        };
        engine.place(&request).expect("a pair");
        (ring.1.load(atomic::Ordering::Relaxed), engine.faults())
    };
    assert_eq!(walks(None), (2, 0), "one depth");
    assert_eq!(walks(Some(128)), (2, 0), "another depth");
}

/// A decode's shadow of another depth walks the lent ring from its own head's place, at the pair's
/// decision and at the decode decided again: the prefill's shadow agrees, the decode's does not.
#[test]
fn a_decodes_shadow_of_another_depth_walks_the_lent_ring_from_its_own_head() {
    let engine = hosted(engine_of(&prefix_shadowed(Some(16), true)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
    for _ in 0..8 {
        list[1].increment_load();
    }
    // The prompt's 256 tokens place the prefill's shadow at the idle worker; the first sixteen
    // place the decode's at the busy one.
    let ring = ByDepth {
        shallowest: list[1].url().to_owned(),
        deeper: list[0].url().to_owned(),
    };
    let ids: Vec<u32> = (0..256).collect();
    let request = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&ids),
            ..Prompt::NONE
        },
        ring: Some(&ring),
        decode_again: true,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair_of(&members, &classes)))
    };
    let (agreed, another) = ([1, 0, 0, 0], [0, 1, 0, 0]);
    let mut placement = engine.place(&request).expect("a pair");
    assert!(Arc::ptr_eq(&placement.worker, &list[0]), "the idle worker");
    let first = sides_said(engine);
    placement.sent(Side::Prefill);
    let decided = placement.decode_again(&request);
    assert!(decided.is_ok(), "the decode decided again");
    assert_eq!(
        (first, sides_said(engine)),
        ([agreed, another, [0; 4]], [agreed, another, another]),
        "the pair's decision, then the later call"
    );
    assert_eq!(engine.faults(), 0, "no fault");
}

/// A maker that hands on the engine's own and keeps the shadow profiles
/// it was asked for.
struct Recorded<'r, 'a>(Made<'r, 'a>, RefCell<Vec<u16>>);

impl RequestMaker for Recorded<'_, '_> {
    fn model(&self) -> &str {
        self.0.model()
    }

    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
        self.0.make(spec)
    }

    fn shadow_ring<'w>(
        &'w self,
        spec: &'w AppliedSpec,
        shadow: u16,
    ) -> Option<(&'w dyn LentRing, &'w [u64])> {
        self.1.borrow_mut().push(shadow);
        self.0.shadow_ring(spec, shadow)
    }
}

impl LendsLists for Recorded<'_, '_> {
    fn workers(&self) -> WorkerLists<'_> {
        self.0.workers()
    }
}

/// A decode's shadow of another depth moves no live side (same pair as with no shadow, at both
/// decisions), and a maker is asked once for each side's shadow.
#[test]
fn a_decodes_shadow_of_another_depth_asks_its_own_profile_and_moves_no_live_side() {
    let live = |shadowed: bool| {
        let mut document = prefix_shadowed(Some(16), true);
        if !shadowed {
            document.bindings[0].shadow = None;
        }
        let engine = hosted(engine_of(&document));
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
        for _ in 0..8 {
            list[1].increment_load();
        }
        let ring = ByDepth {
            shallowest: list[1].url().to_owned(),
            deeper: list[0].url().to_owned(),
        };
        let ids: Vec<u32> = (0..256).collect();
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids),
                ..Prompt::NONE
            },
            ring: Some(&ring),
            decode_again: true,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair_of(&members, &classes)))
        };
        let at = |placed: &_| list.iter().position(|member| Arc::ptr_eq(member, placed));
        let mut placement = engine.place(&request).expect("a pair");
        let first = (
            at(&placement.worker),
            placement.decode.as_ref().and_then(at),
        );
        placement.sent(Side::Prefill);
        let decided = placement.decode_again(&request);
        assert!(decided.is_ok(), "the decode decided again");
        let again = placement.decode.as_ref().and_then(at);
        let sides = (first, again, engine.faults());
        // The pair's decision once more through a maker that keeps what it was asked, then the
        // request made again on it: a shadow's ask leaves no ring or place in that request.
        let maker = Recorded(Made::new(engine, &request, &[]), RefCell::default());
        let decided = engine.decide_at(&maker, Instant::now);
        assert!(decided.is_ok(), "the pair's decision");
        let facts = maker.0.make(engine.standing_spec()).facts;
        let unstated = facts.ring.is_none()
            && facts.ring_positions.is_empty()
            && facts.decode_ring_positions.is_none();
        (sides, unstated, maker.1.take())
    };
    let (shadowed, plain) = (live(true), live(false));
    assert_eq!(shadowed.0, plain.0, "the live pair, shadowed or not");
    let pair = plain.0;
    assert!(
        matches!(pair, ((Some(0), _), Some(_), 0)),
        "the idle prefill, a decode, no fault: {pair:?}"
    );
    assert!(
        shadowed.1 && plain.1,
        "the request made again states no place"
    );
    let (asked, none) = (shadowed.2, plain.2);
    assert_eq!(none, [0_u16; 0], "no shadow, no ask");
    assert_eq!(asked.len(), 2, "one ask a side's shadow: {asked:?}");
    assert_ne!(asked[0], asked[1], "each side's own profile");
}

/// A lender that places no head is asked about one head across a pair's two shadows of two depths:
/// it declines the prefill's, is asked none for the decode's, and neither shadow walks the ring.
#[test]
fn a_lender_that_declined_one_sides_shadow_is_asked_nothing_for_the_other() {
    let engine = hosted(engine_of(&prefix_shadowed(Some(16), false)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
    let ring = Scripted(&[None], AtomicU32::new(0));
    let ids: Vec<u32> = (0..256).collect();
    let request = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&ids),
            ..Prompt::NONE
        },
        ring: Some(&ring),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair_of(&members, &classes)))
    };
    engine.place(&request).expect("a pair");
    let asked = ring.1.load(atomic::Ordering::Relaxed);
    assert_eq!((asked, engine.faults()), (1, 0), "one head, no walk");
}

/// A pair whose request states less than the shadow budget's floor asks the lender nothing, as no
/// shadow runs; at the floor it asks about one head, as with no budget stated.
/// where no budget is stated.
#[test]
fn a_pair_under_the_shadows_floor_asks_the_lender_nothing() {
    use crate::engine::explain::shadow::SHADOW_FLOOR;

    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
    let ids: Vec<u32> = (0..256).collect();
    let floor = u32::try_from(SHADOW_FLOOR.as_micros()).expect("a floor in microseconds");
    let asked = |budget_micros: u32| {
        let engine = hosted(engine_of(&prefix_shadowed(Some(16), false)));
        let ring = Scripted(&[None], AtomicU32::new(0));
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids),
                ..Prompt::NONE
            },
            ring: Some(&ring),
            budget_micros,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair_of(&members, &classes)))
        };
        engine.place(&request).expect("a pair");
        (ring.1.load(atomic::Ordering::Relaxed), engine.faults())
    };
    assert_eq!(asked(floor - 1), (0, 0), "under the floor no shadow runs");
    assert_eq!(asked(floor), (1, 0), "one head, no walk");
}

/// A lender that panics at a head's place faults each shadow that asks it, of one depth or two:
/// two faults a decision, no shadow says a word, and the pair is placed all the same.
#[test]
fn a_lender_that_panics_at_a_head_faults_both_sides_shadows() {
    let reading = |depth: Option<u32>| {
        let engine = hosted(engine_of(&prefix_shadowed(depth, false)));
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
        let ids: Vec<u32> = (0..256).collect();
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids),
                ..Prompt::NONE
            },
            ring: Some(&Unasked),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair_of(&members, &classes)))
        };
        let placed = engine.place(&request).is_ok();
        (placed, engine.faults(), sides_said(engine))
    };
    let both = (true, 2, [[0; 4]; 3]);
    assert_eq!(reading(None), both, "one depth");
    assert_eq!(reading(Some(16)), both, "two depths");
}

/// A decode decided again runs the decode's shadow once more and states it its own place on the
/// lent ring once more: one further walk, naming the owner beside the idle worker the call takes.
#[test]
fn a_decode_decided_again_walks_the_lent_ring_once_more() {
    let plain = "consistent_hashing";
    let engine = hosted(engine_of(&ring_shadowed(plain, plain, true)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
    let addresses = list.iter().map(|worker| worker.url().to_owned());
    let ring = Walked(Lent(addresses.collect()), AtomicU32::new(0));
    // The key's owner is the busy worker, as in the test above.
    for _ in 0..8 {
        list[1].increment_load();
    }
    let headers = [("x-smg-routing-key", "conv-1")];
    let request = PlaceRequest {
        headers: &headers,
        ring: Some(&ring),
        decode_again: true,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair_of(&members, &classes)))
    };
    let seen = || (ring.1.load(atomic::Ordering::Relaxed), sides_said(engine));
    let another = [0, 1, 0, 0];
    let mut placement = engine.place(&request).expect("a pair");
    assert_eq!(
        seen(),
        (2, [another, another, [0; 4]]),
        "the first decision"
    );
    placement.sent(Side::Prefill);
    let decided = placement.decode_again(&request);
    assert!(decided.is_ok(), "the decode decided again");
    assert_eq!(seen(), (3, [another; 3]), "one more walk");
    assert_eq!(engine.faults(), 0, "no fault");
}

/// A decode's shadow steered by the all-vetoed rule, with no ring-declaring filter, is stated its
/// place on the lent ring, and its scorer picks among the partners over their thresholds by it.
#[test]
fn a_steered_decodes_shadow_is_stated_its_place_on_the_lent_ring() {
    let plain = "consistent_hashing";
    let mut document = ring_shadowed(plain, plain, true);
    // The decode's shadow alone: the prefill's would ask for its place.
    if let Some(ShadowSpec::Sides(sides)) = document.bindings[0].shadow.as_mut() {
        sides.retain(|side, _| side.contains("decode"));
    }
    let engine = hosted(engine_of(&document));
    let members = PublishedList::new(pool(1));
    let decodes: Arc<[Arc<dyn Worker>]> = (0..2)
        .map(|at| ready_worker(&format!("http://decode-{at}:8000"), MODEL))
        .collect();
    let decode_members = PublishedList::new(Arc::clone(&decodes));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..]]);
    for worker in decodes.iter() {
        worker.set_overloaded(true);
    }
    // One decode the busier: the live side's pick is the other.
    for _ in 0..8 {
        decodes[1].increment_load();
    }
    // The lent ring's owner is the idle decode (the key stands at the second address in this
    // order), so the shadow agrees where its own ring would pick the other. The lender is walked
    // at the pair's decision and again at the decode decided again.
    let addresses = decodes.iter().rev().map(|worker| worker.url().to_owned());
    let ring = Walked(Lent(addresses.collect()), AtomicU32::new(0));
    assert_eq!(ring.position("conv-1") % 2, 1, "the key's owner");
    let headers = [("x-smg-routing-key", "conv-1")];
    let pair = PairLists {
        decode: decode_members.lent(),
        ..pair_of(&members, &classes)
    };
    let request = PlaceRequest {
        headers: &headers,
        ring: Some(&ring),
        decode_again: true,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let seen = || {
        let walks = ring.1.load(atomic::Ordering::Relaxed);
        (walks, sides_said(engine), engine.faults())
    };
    let agreed = [1, 0, 0, 0];
    let mut placement = engine.place(&request).expect("a pair");
    assert_eq!(
        seen(),
        (1, [[0; 4], agreed, [0; 4]], 0),
        "the pair's decision"
    );
    placement.sent(Side::Prefill);
    let decided = placement.decode_again(&request);
    assert!(decided.is_ok(), "the decode decided again");
    assert_eq!(seen(), (2, [[0; 4], agreed, agreed], 0), "the later call");
}

/// A prefix-form shadow behind a live profile that reads no ring is stated its request's heads'
/// places and walks the lent ring; a lender that places no head lends it none: asked nothing more.
#[test]
fn a_prefix_shadow_alone_walks_the_lent_ring() {
    let mut document = PolicySpec::preset("prefix_hash").expect("a built-in preset");
    let twin = document.profiles.keys().next().cloned();
    let live = PolicySpec::preset("least_load").expect("a built-in preset");
    let live = live.profiles.into_values().next();
    document
        .profiles
        .insert("live".into(), live.expect("the preset's profile"));
    document.bindings[0].profile = Some("live".into());
    document.bindings[0].shadow = twin.map(ShadowSpec::Profile);
    document.generation = 1;
    let engine = hosted(engine_of(&document));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let addresses = list.iter().map(|worker| worker.url().to_owned());
    let ring = Walked(Lent(addresses.collect()), AtomicU32::new(0));
    let ids: Vec<u32> = (0..64).collect();
    // The shadow's skips and the faults, behind one more request.
    let placed = |ring: &dyn LentRing| {
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids),
                ..Prompt::NONE
            },
            ring: Some(ring),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&request).expect("a placement");
        let [.., skipped] = engine.shadow_kinds(0);
        (skipped, engine.faults())
    };
    assert_eq!(placed(&ring), (0, 0), "the shadow ran");
    assert_eq!(ring.1.load(atomic::Ordering::Relaxed), 1, "the lent ring");
    // A lender that places no head panics where it is asked for a key's
    // place or walked: the shadow ran, and no fault is counted.
    assert_eq!(placed(&Headless), (0, 0), "a lender of no head");
}

/// What a [`SeesPlace`] was shown: at each ask whether a ring, and the
/// places.
type Shown = BTreeSet<(bool, Vec<u64>)>;

/// A filter of the host's own that records what each ask shows it. It
/// declares the ring need or not.
#[derive(Debug)]
struct SeesPlace {
    name: &'static str,
    declares: bool,
    shown: Arc<Mutex<Shown>>,
}

impl Filter for SeesPlace {
    fn name(&self) -> &'static str {
        self.name
    }

    fn keep(&self, facts: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        let shown = (facts.ring.is_some(), facts.ring_positions.to_vec());
        self.shown.lock().insert(shown);
        true
    }

    fn needs(&self) -> Needs {
        Needs {
            ring: self.declares,
            ..Needs::default()
        }
    }
}

/// A filter declaring the ring need in a side's shadow, and one declaring nothing listed ahead of
/// it, are shown the lent ring and the key's place at every ask; the other side's filter, neither.
#[test]
fn a_filter_that_declares_the_ring_need_is_shown_the_ring_a_sides_shadow_is_lent() {
    let names = ["declares-ring", "declares-nothing", "listed-first"];
    // What the three filters were shown at the pair's decision and then at
    // What the three filters were shown at the pair's decision and then at the decode decided
    // again, the shadow of the side `declaring` holding the third ahead of the first and the
    // other side's the second, the place of the key on the lent ring, and what each side's
    // shadow said by the end with the engine's faults.
    let shown = |declaring: &str| {
        let cells = [(); 3].map(|()| Arc::new(Mutex::new(Shown::new())));
        let mut stages = StageRegistry::builtin();
        for (at, name) in names.into_iter().enumerate() {
            let cell = Arc::clone(&cells[at]);
            let added = stages.filter(name, move || {
                Box::new(SeesPlace {
                    name,
                    declares: at == 0,
                    shown: Arc::clone(&cell),
                })
            });
            added.expect("a free name");
        }
        let plain = "consistent_hashing";
        let mut document = ring_shadowed(plain, plain, true);
        for shadow in ["prefill-next", "decode-next"] {
            let declares = shadow == declaring;
            let filter = names[usize::from(!declares)];
            let shadow = document.profiles.get_mut(shadow);
            let shadow = shadow.expect("the side's shadow profile");
            shadow.filter.push(FilterSpec::Name(filter.to_owned()));
            if declares {
                let first = FilterSpec::Name(names[2].to_owned());
                shadow.filter.insert(0, first);
            }
        }
        let spec = AppliedSpec::validate_in(&document, &stages, &[]);
        let engine = hosted(InProcess::new(spec.expect("the stages hold the filters")));
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
        let addresses = list.iter().map(|worker| worker.url().to_owned());
        let ring = Lent(addresses.collect());
        // The key's owner is the busy worker: each live side takes the idle one.
        for _ in 0..8 {
            list[1].increment_load();
        }
        let headers = [("x-smg-routing-key", "conv-1")];
        let request = PlaceRequest {
            headers: &headers,
            ring: Some(&ring),
            decode_again: true,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair_of(&members, &classes)))
        };
        let read = || [0, 1, 2].map(|at| std::mem::take(&mut *cells[at].lock()));
        let mut placement = engine.place(&request).expect("a pair");
        let first = read();
        placement.sent(Side::Prefill);
        let decided = placement.decode_again(&request);
        assert!(decided.is_ok(), "the decode decided again");
        let said = (sides_said(engine), engine.faults());
        (first, read(), ring.position("conv-1"), said)
    };
    // Each side's shadow names the ring's owner, as under no such filter.
    let another = [0, 1, 0, 0];
    // The decode's shadow alone is asked again: `later` are the filters it
    // holds.
    for (declaring, later) in [("prefill-next", &[1][..]), ("decode-next", &[0, 2][..])] {
        let (first, again, place, said) = shown(declaring);
        let ring = Shown::from([(true, vec![place])]);
        let none = Shown::from([(false, Vec::new())]);
        // The filter listed first is shown what the declaring one is: none runs before the lender.
        let all = [ring.clone(), none, ring];
        let mut alone = [Shown::new(), Shown::new(), Shown::new()];
        for &at in later {
            alone[at].clone_from(&all[at]);
        }
        assert_eq!((first, again), (all, alone), "{declaring} declares");
        assert_eq!(said, ([another; 3], 0), "the sides' words, and no fault");
    }
}

/// A side's shadow follows the pair's default steps, and its ring-declaring filter is shown the
/// lent ring and the key's place there as in its own run; the lender is asked once a side's shadow.
#[test]
fn a_filter_that_declares_the_ring_need_is_shown_the_lent_ring_in_the_defaults_steps() {
    // The prefill's shadow follows the default's first step behind its own run's refusal, the
    // decode's its second, beside a pair the default made, where it makes no run of its own. Every
    // worker is overloaded: no prefill stands but for the veto, so the pair is made past it.
    let names = ["prefill-declares", "decode-declares"];
    let cells = [(); 2].map(|()| Arc::new(Mutex::new(Shown::new())));
    let mut stages = StageRegistry::builtin();
    for (at, name) in names.into_iter().enumerate() {
        let cell = Arc::clone(&cells[at]);
        let added = stages.filter(name, move || {
            Box::new(SeesPlace {
                name,
                declares: true,
                shown: Arc::clone(&cell),
            })
        });
        added.expect("a free name");
    }
    let plain = "consistent_hashing";
    let mut document = ring_shadowed(plain, plain, false);
    for (shadow, name) in ["prefill-next", "decode-next"].into_iter().zip(names) {
        let shadow = document.profiles.get_mut(shadow);
        let shadow = shadow.expect("the side's shadow profile");
        shadow.filter.push(FilterSpec::Name(name.to_owned()));
    }
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = hosted(InProcess::new(spec.expect("the stages hold the filters")));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
    let addresses = list.iter().map(|worker| worker.url().to_owned());
    let ring = Lent(addresses.collect());
    for worker in list.iter() {
        worker.set_overloaded(true);
    }
    let headers = [("x-smg-routing-key", "conv-1")];
    let request = PlaceRequest {
        headers: &headers,
        ring: Some(&ring),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair_of(&members, &classes)))
    };
    let maker = Recorded(Made::new(engine, &request, &[]), RefCell::default());
    assert!(engine.decide_at(&maker, Instant::now).is_ok(), "a pair");
    let [prefill, decode, again] = sides_said(engine);
    assert_eq!((again, engine.faults()), ([0; 4], 0));
    for side in [prefill, decode] {
        assert_eq!((side.iter().sum::<u64>(), side[3]), (1, 0), "compared");
    }
    let shown = [0, 1].map(|at| std::mem::take(&mut *cells[at].lock()));
    let placed = Shown::from([(true, vec![ring.position("conv-1")])]);
    assert_eq!(shown, [placed.clone(), placed], "each side's filter");
    let asked = maker.1.take();
    assert_eq!(asked.len(), 2, "one ask a side's shadow: {asked:?}");
    assert_ne!(asked[0], asked[1], "each side's own profile");
}

/// A filter that declares the ring need and answers by the ring it is
/// shown: with a ring it keeps the one worker it holds, with none every
/// row.
#[derive(Debug)]
struct OwnerAlone(WorkerId);

impl Filter for OwnerAlone {
    fn name(&self) -> &'static str {
        "owner-alone"
    }

    fn keep(&self, facts: &RequestFacts<'_>, row: &Candidate, _: &Constraints<'_>) -> bool {
        facts.ring.is_none() || row.id == self.0
    }

    fn needs(&self) -> Needs {
        Needs {
            ring: true,
            ..Needs::default()
        }
    }
}

/// A prefill's shadow with a ring-declaring filter judges its admission limit on the lent ring: its
/// run is refused and none stands but for the limit, so it reruns over every open class: the owner.
#[test]
fn a_prefills_shadow_judges_its_admission_limit_on_the_lent_ring() {
    let list = pool(2);
    let owner = worker_id(list[1].as_ref());
    let name = "owner-alone";
    let mut stages = StageRegistry::builtin();
    let added = stages.filter(name, move || Box::new(OwnerAlone(owner)));
    added.expect("a free name");
    let plain = "consistent_hashing";
    let mut document = ring_shadowed(plain, plain, false);
    // The prefill's shadow alone: every ask of the lender is its own.
    if let Some(ShadowSpec::Sides(sides)) = document.bindings[0].shadow.as_mut() {
        sides.retain(|side, _| side.contains("prefill"));
    }
    let shadow = document.profiles.get_mut("prefill-next");
    let shadow = shadow.expect("the prefill's shadow profile");
    shadow.filter.push(FilterSpec::Name(name.to_owned()));
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = hosted(InProcess::new(spec.expect("the stages hold the filter")));
    let members = PublishedList::new(Arc::clone(&list));
    // The pair is made among the first prefill and the first decode; the key's owner, the second
    // worker, is not listed, and the filter keeps the owner alone where it is shown a ring.
    let both = &[0_u32, 1][..];
    let classes = PartnerClasses::number_first(2, [(both, &[0][..]), (both, &[][..])]);
    let addresses = list.iter().map(|worker| worker.url().to_owned());
    let ring = Lent(addresses.collect());
    assert_eq!(ring.position("conv-1") % 2, 1, "the key's owner");
    let headers = [("x-smg-routing-key", "conv-1")];
    let request = PlaceRequest {
        headers: &headers,
        ring: Some(&ring),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair_of(&members, &classes)))
    };
    let maker = Counted(Made::new(engine, &request, &[]), AtomicU32::new(0));
    let decided = engine.decide_at(&maker, Instant::now);
    assert!(decided.is_ok(), "the pair's decision");
    // Another target, the owner, not the limit's shed: no other outcome, no fault, and one ask of
    // the lender across the shadow's two runs.
    let asks = maker.1.load(atomic::Ordering::Relaxed);
    let said = (sides_said(engine)[0], engine.faults(), asks);
    assert_eq!(said, ([0, 1, 0, 0], 0, 1), "the prefill's shadow");
}

/// A prefill's shadow that sheds in its own runs still shows its ring-declaring filter the lent
/// ring in the default's first step; it keeps its shed, with one ask across its runs and that step.
#[test]
fn a_prefills_shadow_that_sheds_is_shown_the_lent_ring_in_the_defaults_step() {
    let list = pool(2);
    let stranger = worker_id(pool(3)[2].as_ref());
    let cell = Arc::new(Mutex::new(Shown::new()));
    let seen = Arc::clone(&cell);
    // The recording filter is asked ahead of the refusing one, which keeps a worker outside the
    // pool alone where it is shown a ring: both runs are refused, so the default's step takes none.
    let [records, refuses] = ["prefill-declares", "owner-alone"];
    let mut stages = StageRegistry::builtin();
    let added = stages.filter(records, move || {
        Box::new(SeesPlace {
            name: records,
            declares: true,
            shown: Arc::clone(&seen),
        })
    });
    added.expect("a free name");
    let added = stages.filter(refuses, move || Box::new(OwnerAlone(stranger)));
    added.expect("a free name");
    let plain = "consistent_hashing";
    let mut document = ring_shadowed(plain, plain, false);
    if let Some(ShadowSpec::Sides(sides)) = document.bindings[0].shadow.as_mut() {
        sides.retain(|side, _| side.contains("prefill"));
    }
    let shadow = document.profiles.get_mut("prefill-next");
    let shadow = shadow.expect("the prefill's shadow profile");
    for name in [records, refuses] {
        shadow.filter.push(FilterSpec::Name(name.to_owned()));
    }
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = hosted(InProcess::new(spec.expect("the stages hold the filters")));
    let members = PublishedList::new(Arc::clone(&list));
    let both = &[0_u32, 1][..];
    let classes = PartnerClasses::number_first(2, [(both, &[0][..]), (both, &[][..])]);
    let addresses = list.iter().map(|worker| worker.url().to_owned());
    let ring = Lent(addresses.collect());
    let headers = [("x-smg-routing-key", "conv-1")];
    let request = PlaceRequest {
        headers: &headers,
        ring: Some(&ring),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair_of(&members, &classes)))
    };
    let maker = Counted(Made::new(engine, &request, &[]), AtomicU32::new(0));
    let decided = engine.decide_at(&maker, Instant::now);
    assert!(decided.is_ok(), "the pair's decision");
    let ids = [0, 1].map(|at| worker_id(list[at].as_ref()));
    assert!(!ids.contains(&stranger), "a worker outside the pool");
    let asks = maker.1.load(atomic::Ordering::Relaxed);
    let said = (sides_said(engine)[0], engine.faults(), asks);
    assert_eq!(said, ([0, 0, 1, 0], 0, 1), "the prefill's shadow");
    let shown = std::mem::take(&mut *cell.lock());
    let placed = Shown::from([(true, vec![ring.position("conv-1")])]);
    assert_eq!(shown, placed, "the filter at every ask");
}

/// What a [`SeesEachRow`] was shown, ask by ask: whether a ring, and the
/// places.
type AsksShown = Vec<(bool, Vec<u64>)>;

/// A filter of the host's own that declares the ring need and reads a row
/// alone. It keeps every row and records what each ask shows it.
#[derive(Debug)]
struct SeesEachRow(Arc<Mutex<AsksShown>>);

impl Filter for SeesEachRow {
    fn name(&self) -> &'static str {
        "decode-declares"
    }

    fn keep(&self, facts: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        let shown = (facts.ring.is_some(), facts.ring_positions.to_vec());
        self.0.lock().push(shown);
        true
    }

    fn row_wise(&self) -> bool {
        true
    }

    fn needs(&self) -> Needs {
        Needs {
            ring: true,
            ..Needs::default()
        }
    }
}

/// A filter that keeps no row and declares nothing.
#[derive(Debug)]
struct KeepsNone;

impl Filter for KeepsNone {
    fn name(&self) -> &'static str {
        "keeps-none"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        false
    }
}

/// A prefill's shadow that reads the ring by another kind of place is lent none; where its runs
/// shed, the default's step still shows the live decode's ring-declaring filter the lent ring.
#[test]
fn a_prefills_shadow_lent_no_ring_shows_the_live_decodes_filter_the_ring_in_the_defaults_step() {
    let list = pool(2);
    let cell = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&cell);
    let [records, refuses] = ["decode-declares", "keeps-none"];
    let mut stages = StageRegistry::builtin();
    let added = stages.filter(records, move || Box::new(SeesEachRow(Arc::clone(&seen))));
    added.expect("a free name");
    let added = stages.filter(refuses, || Box::new(KeepsNone));
    added.expect("a free name");
    let members = PublishedList::new(Arc::clone(&list));
    let both = &[0_u32, 1][..];
    let classes = PartnerClasses::number_first(2, [(both, &[0][..]), (both, &[][..])]);
    let addresses = list.iter().map(|worker| worker.url().to_owned());
    let ring = Lent(addresses.collect());
    let headers = [("x-smg-routing-key", "conv-1")];
    let request = PlaceRequest {
        headers: &headers,
        ring: Some(&ring),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair_of(&members, &classes)))
    };
    // The live pair places by the routing value's own text, the shadow by a prompt's head. The
    // shadow's filter keeps no prefill, so both its runs shed and the default's step asks the
    // live decode profile's hard filters once more, on the request as the pair's decision
    // showed it. The decode's filter reads a row alone, so the default asks it more often than
    // beside no shadow, and it is shown the same at every ask.
    // What it was shown at each ask of one decision, beside the prefill's shadow or none.
    let shown_beside = |shadowed: bool| {
        let plain = "consistent_hashing";
        let mut document = PolicySpec::pair_presets(plain, plain).expect("the pair presets");
        let decode = document.profiles.get_mut("decode");
        let decode = decode.expect("the live decode profile");
        decode.filter.push(FilterSpec::Name(records.to_owned()));
        if shadowed {
            let prefix = PolicySpec::pair_presets("prefix_hash", "prefix_hash");
            let mut sides = prefix.expect("the pair presets").profiles.into_iter();
            let shadow = sides.find(|(side, _)| side == "prefill");
            let (side, mut shadow) = shadow.expect("the prefix form's prefill profile");
            shadow.filter.push(FilterSpec::Name(refuses.to_owned()));
            let name = format!("{side}-next");
            document.profiles.insert(name.clone(), shadow);
            let sides = ShadowSpec::Sides([(side, name)].into_iter().collect());
            document.bindings[0].shadow = Some(sides);
        }
        document.generation = 1;
        let spec = AppliedSpec::validate_in(&document, &stages, &[]);
        let engine = hosted(InProcess::new(spec.expect("the stages hold the filters")));
        let maker = Made::new(engine, &request, &[]);
        let decided = engine.decide_at(&maker, Instant::now);
        assert!(decided.is_ok(), "the pair's decision");
        // The shadow keeps its shed: another outcome, and no fault.
        let said = (sides_said(engine)[0], engine.faults());
        assert_eq!(said, ([0, 0, u64::from(shadowed), 0], 0), "the shadow");
        std::mem::take(&mut *cell.lock())
    };
    let alone = shown_beside(false);
    let beside = shown_beside(true);
    assert!(beside.len() > alone.len(), "the default asks the filter");
    let placed = (true, vec![ring.position("conv-1")]);
    assert!(alone.iter().all(|shown| *shown == placed), "{alone:?}");
    assert!(beside.iter().all(|shown| *shown == placed), "{beside:?}");
}

/// A steered decode's shadow with a ring-declaring filter asks the lender ahead of its filters: a
/// ring that panics counts one fault at each decision; the shadow says nothing, live ones stand.
#[test]
fn a_steered_decodes_shadow_whose_filter_declares_the_ring_need_asks_the_lender() {
    let mut stages = StageRegistry::builtin();
    let added = stages.filter("declares-ring", || {
        Box::new(SeesPlace {
            name: "declares-ring",
            declares: true,
            shown: Arc::default(),
        })
    });
    added.expect("a free name");
    let plain = "consistent_hashing";
    let mut document = ring_shadowed(plain, plain, true);
    // The decode's shadow alone, as under the steered shadow that asks
    // nothing.
    if let Some(ShadowSpec::Sides(sides)) = document.bindings[0].shadow.as_mut() {
        sides.retain(|side, _| side.contains("decode"));
    }
    let shadow = document.profiles.get_mut("decode-next");
    let shadow = shadow.expect("the decode's shadow profile");
    shadow
        .filter
        .push(FilterSpec::Name("declares-ring".to_owned()));
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = hosted(InProcess::new(spec.expect("the stages hold the filter")));
    let members = PublishedList::new(pool(1));
    let decodes: Arc<[Arc<dyn Worker>]> = (0..2)
        .map(|at| ready_worker(&format!("http://decode-{at}:8000"), MODEL))
        .collect();
    let decode_members = PublishedList::new(Arc::clone(&decodes));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..]]);
    for worker in decodes.iter() {
        worker.set_overloaded(true);
    }
    let headers = [("x-smg-routing-key", "conv-1")];
    let pair = PairLists {
        decode: decode_members.lent(),
        ..pair_of(&members, &classes)
    };
    let request = PlaceRequest {
        headers: &headers,
        ring: Some(&Unasked),
        decode_again: true,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let seen = || (sides_said(engine), engine.faults());
    let mut placement = engine.place(&request).expect("a pair");
    assert_eq!(seen(), ([[0; 4]; 3], 1), "the pair's decision");
    placement.sent(Side::Prefill);
    let decided = placement.decode_again(&request);
    assert!(decided.is_ok(), "the decode decided again");
    assert_eq!(seen(), ([[0; 4]; 3], 2), "the later call");
}

/// A maker that hands on the engine's own and counts the asks for a
/// shadow's ring.
struct Counted<'r, 'a>(Made<'r, 'a>, AtomicU32);

impl RequestMaker for Counted<'_, '_> {
    fn model(&self) -> &str {
        self.0.model()
    }

    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
        self.0.make(spec)
    }

    fn shadow_ring<'w>(
        &'w self,
        spec: &'w AppliedSpec,
        shadow: u16,
    ) -> Option<(&'w dyn LentRing, &'w [u64])> {
        self.1.fetch_add(1, atomic::Ordering::Relaxed);
        self.0.shadow_ring(spec, shadow)
    }
}

impl LendsLists for Counted<'_, '_> {
    fn workers(&self) -> WorkerLists<'_> {
        self.0.workers()
    }
}

/// A pair's decision asks the lender for a side's shadow ring once, whether its filters keep a
/// worker or empty the set on overload alone: ahead of them if one declares the need, else behind.
#[test]
fn a_sides_shadow_asks_the_lender_once_a_decision_or_never() {
    // The asks of one pair's decision and the engine's faults, under the
    // decode's shadow alone: its profile holds a filter that declares the
    // ring need or not, and every decode stands over its thresholds or
    // none does.
    let asks = |declares: bool, emptied: bool| {
        let mut stages = StageRegistry::builtin();
        let added = stages.filter("sees-place", move || {
            Box::new(SeesPlace {
                name: "sees-place",
                declares,
                shown: Arc::default(),
            })
        });
        added.expect("a free name");
        let plain = "consistent_hashing";
        let mut document = ring_shadowed(plain, plain, true);
        if let Some(ShadowSpec::Sides(sides)) = document.bindings[0].shadow.as_mut() {
            sides.retain(|side, _| side.contains("decode"));
        }
        let shadow = document.profiles.get_mut("decode-next");
        let shadow = shadow.expect("the decode's shadow profile");
        let filter = FilterSpec::Name("sees-place".to_owned());
        shadow.filter.push(filter);
        let spec = AppliedSpec::validate_in(&document, &stages, &[]);
        let engine = hosted(InProcess::new(spec.expect("the stages hold the filter")));
        let members = PublishedList::new(pool(1));
        let decodes: Arc<[Arc<dyn Worker>]> = (0..2)
            .map(|at| ready_worker(&format!("http://decode-{at}:8000"), MODEL))
            .collect();
        let decode_members = PublishedList::new(Arc::clone(&decodes));
        let classes = PartnerClasses::number(2, [&[0_u32, 1][..]]);
        for worker in decodes.iter() {
            worker.set_overloaded(emptied);
        }
        let addresses = decodes.iter().map(|worker| worker.url().to_owned());
        let ring = Lent(addresses.collect());
        let headers = [("x-smg-routing-key", "conv-1")];
        let pair = PairLists {
            decode: decode_members.lent(),
            ..pair_of(&members, &classes)
        };
        let request = PlaceRequest {
            headers: &headers,
            ring: Some(&ring),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
        };
        let maker = Counted(Made::new(engine, &request, &[]), AtomicU32::new(0));
        let decided = engine.decide_at(&maker, Instant::now);
        assert!(decided.is_ok(), "the pair's decision");
        (maker.1.load(atomic::Ordering::Relaxed), engine.faults())
    };
    assert_eq!(asks(true, false), (1, 0), "declared, a worker kept");
    assert_eq!(asks(true, true), (1, 0), "declared, the set emptied");
    assert_eq!(asks(false, false), (1, 0), "not declared, a worker kept");
    assert_eq!(asks(false, true), (1, 0), "not declared, the set emptied");
}

/// A decode's shadow of another depth with a ring-declaring filter asks for its own profile ahead
/// of its filters, also where they drop every worker; a maker is asked once for each shadow.
#[test]
fn a_declaring_decodes_shadow_of_another_depth_is_asked_ahead_of_its_filters() {
    let mut stages = StageRegistry::builtin();
    let added = stages.filter("sees-place", || {
        Box::new(SeesPlace {
            name: "sees-place",
            declares: true,
            shown: Arc::default(),
        })
    });
    added.expect("a free name");
    let mut document = prefix_shadowed(Some(16), true);
    let shadow = document.profiles.get_mut("decode-next");
    let shadow = shadow.expect("the decode's shadow profile");
    let filter = FilterSpec::Name("sees-place".to_owned());
    shadow.filter.push(filter);
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = hosted(InProcess::new(spec.expect("the stages hold the filter")));
    let members = PublishedList::new(pool(1));
    let decodes: Arc<[Arc<dyn Worker>]> = (0..2)
        .map(|at| ready_worker(&format!("http://decode-{at}:8000"), MODEL))
        .collect();
    let decode_members = PublishedList::new(Arc::clone(&decodes));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..]]);
    for worker in decodes.iter() {
        worker.set_overloaded(true);
    }
    let ring = ByDepth {
        shallowest: decodes[0].url().to_owned(),
        deeper: decodes[1].url().to_owned(),
    };
    let ids: Vec<u32> = (0..256).collect();
    let pair = PairLists {
        decode: decode_members.lent(),
        ..pair_of(&members, &classes)
    };
    let request = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&ids),
            ..Prompt::NONE
        },
        ring: Some(&ring),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let maker = Recorded(Made::new(engine, &request, &[]), RefCell::default());
    let decided = engine.decide_at(&maker, Instant::now);
    assert!(decided.is_ok(), "the pair's decision");
    let asked = maker.1.take();
    let faults = engine.faults();
    assert_eq!(asked.len(), 2, "one ask a side's shadow: {asked:?}");
    assert_ne!(asked[0], asked[1], "each side's own profile");
    assert_eq!(faults, 0, "no fault");
}
