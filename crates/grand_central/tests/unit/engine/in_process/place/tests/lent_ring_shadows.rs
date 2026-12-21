use super::*;
use crate::document::spec::ProfileNames;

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
    let counted = engine.shadow_kinds(0);
    assert_eq!(counted, [0, 1, 0, 0]);
}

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

#[test]
fn a_shadow_is_lent_the_ring_where_it_places_as_its_live_profile_does() {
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

#[test]
fn a_shadow_alone_walks_the_lent_ring() {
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
    assert_eq!(placed(&Unasked, 500), ([0, 1, 0, 1], 0), "a short budget");
    assert_eq!(placed(&Unasked, 0), ([0, 1, 0, 1], 1), "a lender's panic");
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
    let nobody = PublishedList::new(pool(0));
    let empty = PlaceRequest {
        headers: &headers,
        ring: Some(&Unasked),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(nobody.lent()))
    };
    assert_eq!(engine.place(&empty).err(), refused("none"));
    assert_eq!((counted(), engine.faults()), ([1, 1, 0, 1], 1), "nobody");
}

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

#[test]
fn a_sides_shadow_alone_walks_the_lent_ring() {
    let walks = |prefill: &str, decode: &str, lifted: bool| {
        let document = ring_shadowed(prefill, decode, false);
        let engine = hosted(engine_of(&document));
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
        let addresses = list.iter().map(|worker| worker.url().to_owned());
        let ring = Walked(Lent(addresses.collect()), AtomicU32::new(0));
        assert_eq!(ring.position("conv-1") % 2, 1, "the key's owner");
        for _ in 0..8 {
            list[1].increment_load();
        }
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
    assert_eq!(
        walks(plain, plain, true),
        (2, [another, another, [0; 4]], 0),
        "the veto's mark"
    );
}

#[test]
fn an_encode_requests_sides_shadows_walk_the_ring_its_call_lends() {
    use crate::{document::spec::PlanName, engine::EncoderFacts};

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
            encoder_decode_classes: &[],
            decode_classes: &[],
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

/// The prefill's shadow cuts a request by the stock depth, 256 tokens.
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

#[test]
fn a_decodes_shadow_of_another_depth_walks_the_lent_ring_from_its_own_head() {
    let engine = hosted(engine_of(&prefix_shadowed(Some(16), true)));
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

#[test]
fn a_decode_decided_again_walks_the_lent_ring_once_more() {
    let plain = "consistent_hashing";
    let engine = hosted(engine_of(&ring_shadowed(plain, plain, true)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
    let addresses = list.iter().map(|worker| worker.url().to_owned());
    let ring = Walked(Lent(addresses.collect()), AtomicU32::new(0));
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

#[test]
fn a_steered_decodes_shadow_is_stated_its_place_on_the_lent_ring() {
    let plain = "consistent_hashing";
    let mut document = ring_shadowed(plain, plain, true);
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
    for _ in 0..8 {
        decodes[1].increment_load();
    }
    // The addresses are reversed so the key stands at the second address, which is the idle decode.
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
    assert_eq!(placed(&Headless), (0, 0), "a lender of no head");
}

type Shown = BTreeSet<(bool, Vec<u64>)>;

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

#[test]
fn a_filter_that_declares_the_ring_need_is_shown_the_ring_a_sides_shadow_is_lent() {
    let names = ["declares-ring", "declares-nothing", "listed-first"];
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
    let another = [0, 1, 0, 0];
    for (declaring, later) in [("prefill-next", &[1][..]), ("decode-next", &[0, 2][..])] {
        let (first, again, place, said) = shown(declaring);
        let ring = Shown::from([(true, vec![place])]);
        let none = Shown::from([(false, Vec::new())]);
        let all = [ring.clone(), none, ring];
        let mut alone = [Shown::new(), Shown::new(), Shown::new()];
        for &at in later {
            alone[at].clone_from(&all[at]);
        }
        assert_eq!((first, again), (all, alone), "{declaring} declares");
        assert_eq!(said, ([another; 3], 0), "the sides' words, and no fault");
    }
}

#[test]
fn a_filter_that_declares_the_ring_need_is_shown_the_lent_ring_in_the_defaults_steps() {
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
    if let Some(ShadowSpec::Sides(sides)) = document.bindings[0].shadow.as_mut() {
        sides.retain(|side, _| side.contains("prefill"));
    }
    let shadow = document.profiles.get_mut("prefill-next");
    let shadow = shadow.expect("the prefill's shadow profile");
    shadow.filter.push(FilterSpec::Name(name.to_owned()));
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = hosted(InProcess::new(spec.expect("the stages hold the filter")));
    let members = PublishedList::new(Arc::clone(&list));
    // The pair is made among the first prefill and first decode, so the key's owner, the second
    // worker, is not listed.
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
    let asks = maker.1.load(atomic::Ordering::Relaxed);
    let said = (sides_said(engine)[0], engine.faults(), asks);
    assert_eq!(said, ([0, 1, 0, 0], 0, 1), "the prefill's shadow");
}

#[test]
fn a_prefills_shadow_that_sheds_is_shown_the_lent_ring_in_the_defaults_step() {
    let list = pool(2);
    let stranger = worker_id(pool(3)[2].as_ref());
    let cell = Arc::new(Mutex::new(Shown::new()));
    let seen = Arc::clone(&cell);
    // The filter that records is asked ahead of the one that refuses.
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

type AsksShown = Vec<(bool, Vec<u64>)>;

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

#[test]
fn a_sides_shadow_asks_the_lender_once_a_decision_or_never() {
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
