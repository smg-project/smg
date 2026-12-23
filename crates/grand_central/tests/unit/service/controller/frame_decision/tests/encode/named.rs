use std::{collections::BTreeSet, sync::Arc, time::Instant};

use smg_worker::load::state::LoadSnapshot;

use super::{
    super::{
        demanding, holder, pair::shadow_kinds, pairs_of, shed_of, staged, stand, taken_at, Checked,
        Part, Shed, GATEWAY, OTHER,
    },
    decided_on, encode_frame, encoders_of, filed_encode, served_encode,
};
use crate::{
    document::spec::{OverloadSpec, Override, PolicySpec, ShadowSpec},
    engine::{
        decision::{Decision, PairSide, ShedReason, PROFILE_OVERRIDE, WIRES},
        view::{Role, WireModes, WorkerId},
        DemandFacts,
    },
    service::{
        controller::{
            decision_slots::tests::{
                encode::{frame_of, member_facts, member_stating, Stated, ENCODED, PUSHING},
                written_ready,
            },
            frame_decision::{decide_encode, FrameBuffers},
            wire,
        },
        proto,
    },
    stages::registry::StageRegistry,
    store::{LeaseState, MemoryStore, WorkerStatus},
    tracking::lease::Side,
    worker_host::{Members, Objects},
};

const RING: &str = "consistent_hashing";

const MISSED: Shed = Some((ShedReason::NoEndpoints, "target-worker"));

fn store_of(mut document: PolicySpec) -> Arc<MemoryStore> {
    document.generation = 1;
    let store = Arc::new(MemoryStore::new());
    let applied = store.apply(staged(&document, &StageRegistry::builtin()));
    applied.expect("above the unbound start");
    store
}

fn encode_plan_of(encode: &str, prefill: &str, decode: &str) -> PolicySpec {
    let document = PolicySpec::epd_presets(encode, prefill, decode);
    document.expect("presets of this build")
}

fn store_under(prefill: &str, decode: &str) -> Arc<MemoryStore> {
    store_of(encode_plan_of("random", prefill, decode))
}

pub(super) fn overload(objects: &Objects<Members>, name: &str) {
    let object = objects
        .registry()
        .get_by_url(&format!("http://{name}:8000"));
    object.expect("its object").set_overloaded(true);
}

/// Ready members dialable by every gateway. Returns IDs in input order and in
/// the order of the role's `lent` list, which worker numbering follows.
fn side<const N: usize>(
    store: &MemoryStore,
    objects: &Objects<Members>,
    role: Role,
    names: [(&'static str, u32, bool, bool); N],
) -> ([WorkerId; N], Vec<WorkerId>) {
    let members = names.map(|(name, runtime, vision, pushes)| {
        let stated = Stated {
            pushes,
            vision,
            ..PUSHING
        };
        let facts = DemandFacts {
            runtime,
            ..DemandFacts::default()
        };
        let id = member_stating(store, objects, ENCODED, (name, role), stated, facts);
        (name, id)
    });
    let generation = objects.registry().model_generation(ENCODED);
    let generation = generation.expect("the model's members");
    let lent = objects.lent(&generation, role);
    let named = |url: &str| {
        let member = |&&(name, _): &&(&str, WorkerId)| format!("http://{name}:8000") == url;
        members.iter().find(member).expect("a member of the case").1
    };
    let order: Vec<WorkerId> = lent.workers.iter().map(|at| named(at.url())).collect();
    assert_eq!(order.len(), N, "the list holds each member");
    (members.map(|(_, id)| id), order)
}

const fn plain(name: &'static str) -> (&'static str, u32, bool, bool) {
    (name, 0, false, true)
}

fn numbered<'a>(
    ahead: &'a [WorkerId],
    behind: &'a [WorkerId],
) -> impl Iterator<Item = (u32, (WorkerId, WorkerId))> + 'a {
    (0..).zip(ahead.iter().copied().zip(behind.iter().copied()))
}

fn but(order: &[WorkerId], out: WorkerId) -> Vec<WorkerId> {
    order.iter().copied().filter(|&id| id != out).collect()
}

fn naming(mut frame: proto::DecideRequest, number: u32) -> proto::DecideRequest {
    frame.named_worker = Some(number);
    frame
}

fn to_images(mut frame: proto::DecideRequest) -> proto::DecideRequest {
    let items = frame.encode.as_mut().expect("an encode request's frame");
    items.decode_images = true;
    frame
}

fn beside_pixels(mut frame: proto::DecideRequest, video: bool) -> proto::DecideRequest {
    let items = frame.encode.as_mut().expect("an encode request's frame");
    items.references = true;
    let facts = frame.facts.as_mut().expect("a frame's facts");
    facts.media = Some(proto::MediaCounts {
        images: u32::from(!video),
        video: u32::from(video),
        ..proto::MediaCounts::default()
    });
    frame
}

fn beside_audio(mut frame: proto::DecideRequest) -> proto::DecideRequest {
    let items = frame.encode.as_mut().expect("an encode request's frame");
    items.references = true;
    let facts = frame.facts.as_mut().expect("a frame's facts");
    facts.media = Some(proto::MediaCounts {
        audio: 1,
        ..proto::MediaCounts::default()
    });
    frame
}

type Named = (Vec<(WorkerId, WorkerId)>, Vec<WorkerId>);

fn answered(
    store: &MemoryStore,
    objects: &Objects<Members>,
    frame: proto::DecideRequest,
    now: Instant,
) -> Result<Named, Shed> {
    let (answer, placed) = served_encode(store, objects, frame, GATEWAY, now);
    match answer.pick() {
        Some(_) => Ok((pairs_of(&answer), encoders_of(placed.as_ref()))),
        None => Err(shed_of(&answer)),
    }
}

fn shed_at(
    store: &MemoryStore,
    objects: &Objects<Members>,
    frame: proto::DecideRequest,
    now: Instant,
) -> (Shed, Option<PairSide>, bool) {
    let (answer, placed) = served_encode(store, objects, frame, GATEWAY, now);
    assert!(placed.is_none(), "a shed names no encoder: {answer:?}");
    match &answer {
        Decision::Shed(shed) => (
            shed_of(&answer),
            shed.side,
            shed.trace.made_under().is_some(),
        ),
        other => panic!("a shed, not {other:?}"),
    }
}

#[test]
fn an_encode_requests_frame_that_names_its_worker_is_answered_that_worker_on_each_side() {
    let store = store_under(RING, RING);
    let objects = holder(&store);
    let prefills = ["p0", "p1", "p2"].map(plain);
    let (_, ahead) = side(&store, &objects, Role::Prefill, prefills);
    let decodes = ["d0", "d1", "d2"].map(plain);
    let (_, behind) = side(&store, &objects, Role::Decode, decodes);
    let ([e], _) = side(&store, &objects, Role::Encode, [plain("e0")]);
    let now = Instant::now();
    let mut picks = BTreeSet::new();
    for n in 1..=8 {
        let unnamed = answered(&store, &objects, encode_frame(n, 1), now);
        let (pairs, encoders) = unnamed.expect("a frame that names no worker is picked");
        assert_eq!(encoders, [e], "frame {n}: its item's encoder");
        picks.extend(pairs.first().copied());
        for (keys, encoders) in [(1, vec![e]), (0, Vec::new())] {
            for (place, pair) in numbered(&ahead, &behind) {
                let frame = naming(encode_frame(n, keys), place);
                let held = Ok((vec![pair], encoders.clone()));
                let answer = answered(&store, &objects, frame, now);
                assert_eq!(answer, held, "frame {n}, {keys} keys, place {place}");
            }
        }
    }
    assert!(picks.len() > 1, "the unnamed frames' picks: {picks:?}");
    for (place, pair) in numbered(&ahead, &behind) {
        let mut frame = naming(encode_frame(9, 2), place);
        let items = frame.encode.as_mut().expect("an encode request's frame");
        items.one = Some(proto::Identity {
            form: Some(proto::identity::Form::Hash(99)),
        });
        let (answer, placed) = served_encode(&store, &objects, frame, GATEWAY, now);
        assert_eq!(pairs_of(&answer), [pair], "place {place}");
        let placed = placed.expect("a pick says where its items go");
        let as_one = (encoders_of(Some(&placed)), placed.one);
        assert_eq!(as_one, (vec![e], true), "place {place}");
    }
}

#[test]
fn an_encode_requests_number_that_reaches_no_worker_sheds_it_under_target_worker() {
    let store = store_under(RING, RING);
    let objects = holder(&store);
    let prefills = ["p0", "p1", "p2"].map(plain);
    let (_, ahead) = side(&store, &objects, Role::Prefill, prefills);
    let (_, behind) = side(&store, &objects, Role::Decode, ["d0", "d1"].map(plain));
    side(&store, &objects, Role::Encode, [plain("e0")]);
    let now = Instant::now();
    for keys in [1, 0] {
        let at = |number: u32| naming(encode_frame(9, keys), number);
        let past = (MISSED, Some(PairSide::Prefill), false);
        // The client sends `u32::MAX` for target text it cannot parse as a number.
        for number in [3, 4, 1 << 20, u32::MAX] {
            let shed = shed_at(&store, &objects, at(number), now);
            assert_eq!(shed, past, "{keys} keys, {number}: past the prefills");
        }
        let unpaired = (MISSED, Some(PairSide::Decode), false);
        let shed = shed_at(&store, &objects, at(2), now);
        assert_eq!(shed, unpaired, "{keys} keys: no third partner");
        for (number, pair) in numbered(&ahead, &behind) {
            let pairs = answered(&store, &objects, at(number), now).map(|named| named.0);
            assert_eq!(pairs, Ok(vec![pair]), "{keys} keys, {number}");
        }
    }
}

fn decodes_of(named: Result<Named, Shed>) -> Result<(Vec<WorkerId>, Vec<WorkerId>), Shed> {
    named.map(|(pairs, encoders)| (pairs.iter().map(|pair| pair.1).collect(), encoders))
}

#[test]
fn an_encode_requests_frame_named_on_its_decode_side_alone_goes_to_the_decode_it_names() {
    let store = store_under("round_robin", RING);
    let objects = holder(&store);
    let (_, ahead) = side(&store, &objects, Role::Prefill, ["p0", "p1"].map(plain));
    let (_, behind) = side(&store, &objects, Role::Decode, ["d0", "d1"].map(plain));
    let ([e], _) = side(&store, &objects, Role::Encode, [plain("e0")]);
    let now = Instant::now();
    for keys in [1, 0] {
        let unnamed = answered(&store, &objects, encode_frame(5, keys), now);
        assert!(unnamed.is_ok(), "{keys} keys: a frame that names none");
    }
    let missed = (MISSED, Some(PairSide::Decode));
    for (keys, encoders) in [(1, vec![e]), (0, Vec::new())] {
        let mut turns = BTreeSet::new();
        for (number, decode) in (0..).zip(behind.iter().copied()) {
            for _ in 0..4 {
                let frame = naming(encode_frame(5, keys), number);
                let answer = answered(&store, &objects, frame, now);
                let (pairs, placed) = answer.expect("the decode at the number");
                let decodes: Vec<WorkerId> = pairs.iter().map(|pair| pair.1).collect();
                let held = (vec![decode], encoders.clone());
                assert_eq!((decodes, placed), held, "{keys} keys, {number}");
                turns.extend(pairs.iter().map(|pair| pair.0));
            }
        }
        let both: BTreeSet<WorkerId> = ahead.iter().copied().collect();
        assert_eq!(turns, both, "{keys} keys: the prefill takes its turns");
        for number in [2, 7, u32::MAX] {
            let past = shed_at(&store, &objects, naming(encode_frame(5, keys), number), now);
            assert_eq!((past.0, past.1), missed, "{keys} keys, {number}: past");
        }
    }
    let laid = to_images(naming(encode_frame(5, 0), 0));
    let shed = shed_at(&store, &objects, laid, now);
    let unseen = Some((ShedReason::NoEndpoints, "decode-vision"));
    assert_eq!((shed.0, shed.1), (unseen, None), "no decode takes images");
    for video in [false, true] {
        let laid = beside_pixels(naming(encode_frame(5, 0), 1), video);
        let answer = decodes_of(answered(&store, &objects, laid, now));
        let held = Ok((vec![behind[1]], Vec::new()));
        assert_eq!(answer, held, "no key, references, a video: {video}");
    }
    let heard = beside_audio(naming(encode_frame(5, 0), 1));
    let answer = decodes_of(answered(&store, &objects, heard, now));
    let held = Ok((vec![behind[1]], Vec::new()));
    assert_eq!(answer, held, "an audio: a pair's frame");
}

#[test]
fn a_frames_named_decode_is_counted_among_the_decodes_its_encode_pass_admits() {
    let store = store_under("round_robin", RING);
    let objects = holder(&store);
    side(&store, &objects, Role::Prefill, ["p0", "p1"].map(plain));
    let decodes = [
        ("d0", 0, false, true),
        ("d1", 0, true, true),
        ("d2", 0, true, true),
    ];
    let ([blind, _, _], order) = side(&store, &objects, Role::Decode, decodes);
    let seen = but(&order, blind);
    let sees = Stated {
        vision: true,
        ..PUSHING
    };
    let mut facts = member_facts(ENCODED, ("e0", Role::Encode), sees, DemandFacts::default());
    facts.encode.references = true;
    let e = written_ready(&store, &objects, facts);
    let now = Instant::now();
    type Ask = fn(proto::DecideRequest) -> proto::DecideRequest;
    let asks: [(&str, Ask, bool); 3] = [
        ("an item", |frame| frame, false),
        ("its decode held to images", to_images, true),
        (
            "references beside an image",
            |frame| beside_pixels(frame, false),
            true,
        ),
    ];
    let missed = (MISSED, Some(PairSide::Decode));
    for (what, ask, images) in asks {
        let counted = if images { &seen } else { &order };
        for (number, decode) in (0..).zip(counted.iter().copied()) {
            let frame = ask(naming(encode_frame(6, 1), number));
            let answer = decodes_of(answered(&store, &objects, frame, now));
            assert_eq!(answer, Ok((vec![decode], vec![e])), "{what}: {number}");
        }
        let past = u32::try_from(counted.len()).expect("three decodes");
        let shed = shed_at(&store, &objects, ask(naming(encode_frame(6, 1), past)), now);
        assert_eq!((shed.0, shed.1), missed, "{what}: {past} is past them");
    }
    for name in ["d1", "d2"] {
        overload(&objects, name);
    }
    for (what, ask, images) in asks {
        for number in [0, 1, 2] {
            let frame = ask(naming(encode_frame(6, 1), number));
            if images || number > 0 {
                let shed = shed_at(&store, &objects, frame, now);
                assert_eq!((shed.0, shed.1), missed, "{what}: {number}, one lent");
            } else {
                let answer = decodes_of(answered(&store, &objects, frame, now));
                assert_eq!(answer, Ok((vec![blind], vec![e])), "{what}: the one lent");
            }
        }
    }
}

#[test]
fn a_refusal_of_the_prefills_places_stands_for_a_frame_named_on_its_decode_alone() {
    let store = store_under("round_robin", RING);
    let objects = holder(&store);
    let theirs = Stated {
        only: Some(OTHER),
        ..PUSHING
    };
    let none = DemandFacts::default;
    member_stating(
        &store,
        &objects,
        ENCODED,
        ("p0", Role::Prefill),
        theirs,
        none(),
    );
    let unserved = Stated {
        pushes: false,
        ..PUSHING
    };
    member_stating(
        &store,
        &objects,
        ENCODED,
        ("p1", Role::Prefill),
        unserved,
        none(),
    );
    side(&store, &objects, Role::Decode, ["d0", "d1"].map(plain));
    side(&store, &objects, Role::Encode, [plain("e0")]);
    let now = Instant::now();
    let held_off = (Some((ShedReason::NoEndpoints, "places")), None);
    let unnamed = shed_at(&store, &objects, encode_frame(7, 1), now);
    assert_eq!((unnamed.0, unnamed.1), held_off, "names no worker");
    for number in [0, 1, 7] {
        let frame = naming(encode_frame(7, 1), number);
        let shed = shed_at(&store, &objects, frame, now);
        assert_eq!(shed, unnamed, "{number}: as with no worker named");
    }
}

#[test]
fn where_no_prefill_opens_the_pair_a_frames_decode_number_is_not_read() {
    let store = store_under("round_robin", RING);
    let objects = holder(&store);
    side(&store, &objects, Role::Prefill, ["p0", "p1"].map(plain));
    side(&store, &objects, Role::Decode, ["d0", "d1"].map(plain));
    let ([e], _) = side(&store, &objects, Role::Encode, [plain("e0")]);
    let now = Instant::now();
    let past = shed_at(&store, &objects, naming(encode_frame(8, 1), 7), now);
    let missed = (MISSED, Some(PairSide::Decode));
    assert_eq!((past.0, past.1), missed, "while a prefill opens the pair");
    for name in ["p0", "p1"] {
        overload(&objects, name);
    }
    for number in [0, 1, 7, u32::MAX] {
        let frame = naming(encode_frame(8, 1), number);
        let answer = answered(&store, &objects, frame, now);
        let (pairs, encoders) = answer.expect("decided as a frame that names none");
        assert_eq!((pairs.is_empty(), encoders), (false, vec![e]), "{number}");
    }
}

#[test]
fn an_encode_requests_frame_named_on_its_prefill_side_alone_is_held_to_that_prefill() {
    let store = store_under(RING, "round_robin");
    let objects = holder(&store);
    let prefills = ["p0", "p1", "p2"].map(plain);
    let (_, ahead) = side(&store, &objects, Role::Prefill, prefills);
    side(&store, &objects, Role::Decode, ["d0", "d1"].map(plain));
    let ([e], _) = side(&store, &objects, Role::Encode, [plain("e0")]);
    let now = Instant::now();
    let (mut picks, mut decodes) = (BTreeSet::new(), BTreeSet::new());
    for n in 1..=8 {
        let unnamed = answered(&store, &objects, encode_frame(n, 1), now);
        let (pairs, _) = unnamed.expect("a frame that names no worker is picked");
        picks.extend(pairs.first().map(|pair| pair.0));
        for (number, prefill) in (0..).zip(ahead.iter().copied()) {
            let frame = naming(encode_frame(n, 1), number);
            let answer = answered(&store, &objects, frame, now);
            let (pairs, encoders) = answer.expect("held to its prefill");
            let held = !pairs.is_empty() && pairs.iter().all(|pair| pair.0 == prefill);
            assert!(held, "frame {n}, {number}: {pairs:?}");
            assert_eq!(encoders, [e], "frame {n}, {number}");
            decodes.extend(pairs.iter().map(|pair| pair.1));
        }
    }
    assert!(picks.len() > 1, "the unnamed frames' picks: {picks:?}");
    assert_eq!(decodes.len(), 2, "the number holds no decode: {decodes:?}");
    let past = shed_at(&store, &objects, naming(encode_frame(1, 1), 3), now);
    let missed = (MISSED, Some(PairSide::Prefill), false);
    assert_eq!(past, missed, "past the prefills");
}

#[test]
fn what_a_named_encode_requests_frame_is_answered_for_its_encoders_stands() {
    let store = store_under(RING, RING);
    let objects = holder(&store);
    let (_, ahead) = side(&store, &objects, Role::Prefill, ["p0", "p1"].map(plain));
    let (_, behind) = side(&store, &objects, Role::Decode, ["d0", "d1"].map(plain));
    let now = Instant::now();
    let lacking = (Some((ShedReason::NoEndpoints, "encoders")), None, true);
    let unnamed = shed_at(&store, &objects, encode_frame(3, 1), now);
    assert_eq!(unnamed, lacking, "names no worker");
    for (number, pair) in numbered(&ahead, &behind) {
        let frame = naming(encode_frame(3, 1), number);
        let shed = shed_at(&store, &objects, frame, now);
        assert_eq!(shed, lacking, "{number}: as with no worker named");
        let frame = naming(encode_frame(3, 0), number);
        let held = Ok((vec![pair], Vec::new()));
        assert_eq!(answered(&store, &objects, frame, now), held, "{number}");
    }
    let past = shed_at(&store, &objects, naming(encode_frame(3, 1), 2), now);
    let first = (MISSED, Some(PairSide::Prefill), false);
    assert_eq!(past, first, "a miss is said ahead of the decision");

    let mut document = encode_plan_of("power_of_two", RING, RING);
    for binding in &mut document.bindings {
        binding.overload = Some(OverloadSpec {
            shed_when_all_vetoed: true,
            ..OverloadSpec::default()
        });
    }
    let store = store_of(document);
    let objects = holder(&store);
    side(&store, &objects, Role::Prefill, ["p0", "p1"].map(plain));
    side(&store, &objects, Role::Decode, ["d0", "d1"].map(plain));
    side(&store, &objects, Role::Encode, [plain("e0")]);
    overload(&objects, "e0");
    let unnamed = shed_at(&store, &objects, encode_frame(3, 1), now);
    let reason = unnamed.0.map(|shed| shed.0);
    assert_eq!((reason, unnamed.1), (Some(ShedReason::Saturated), None));
    for number in [0, 1] {
        let frame = naming(encode_frame(3, 1), number);
        let shed = shed_at(&store, &objects, frame, now);
        assert_eq!(shed, unnamed, "{number}: as with no worker named");
    }
    let past = shed_at(&store, &objects, naming(encode_frame(3, 1), 2), now);
    assert_eq!(past, first, "saturated encoders: a miss is said first");
}

/// A pair decision leaves item placement untouched, so the shared buffer must be cleared first.
#[test]
fn a_named_frame_with_no_key_carries_no_item_of_its_threads_earlier_frame() {
    let store = store_under(RING, RING);
    let objects = holder(&store);
    let (_, ahead) = side(&store, &objects, Role::Prefill, ["p0", "p1"].map(plain));
    let (_, behind) = side(&store, &objects, Role::Decode, ["d0", "d1"].map(plain));
    let ([e], _) = side(&store, &objects, Role::Encode, [plain("e0")]);
    let now = Instant::now();
    let mut frames = FrameBuffers::default();
    let mut asked = |frame| decided_on(&mut frames, &store, &objects, frame, (GATEWAY, now));
    let (answer, placed) = asked(naming(encode_frame(6, 2), 0));
    assert_eq!(pairs_of(&answer), [(ahead[0], behind[0])]);
    assert_eq!(encoders_of(placed.as_ref()), [e, e], "an encoder a key");
    let (answer, placed) = asked(naming(encode_frame(7, 0), 1));
    assert_eq!(pairs_of(&answer), [(ahead[1], behind[1])]);
    let named = placed.map(|placed| placed.encoders.len());
    assert_eq!(named, Some(0), "no encoder of the first frame's");
    let mut grouped = naming(encode_frame(8, 2), 0);
    let items = grouped.encode.as_mut().expect("an encode request's frame");
    items.one = Some(proto::Identity {
        form: Some(proto::identity::Form::Hash(99)),
    });
    let (_, placed) = asked(grouped);
    let placed = placed.expect("a pick says where its items go");
    assert_eq!((encoders_of(Some(&placed)), placed.one), (vec![e], true));
    let (answer, placed) = asked(naming(encode_frame(9, 0), 1));
    assert_eq!(pairs_of(&answer), [(ahead[1], behind[1])]);
    let named = placed.map(|placed| (placed.encoders.len(), placed.one));
    assert_eq!(named, Some((0, false)), "nothing of the pick placed as one");
    let (_, placed) = asked(naming(encode_frame(10, 1), 0));
    assert_eq!(encoders_of(placed.as_ref()), [e], "one key, one encoder");
    let (answer, placed) = asked(naming(encode_frame(11, 0), 1));
    assert_eq!(pairs_of(&answer), [(ahead[1], behind[1])]);
    let named = placed.map(|placed| (placed.encoders.len(), placed.one));
    assert_eq!(named, Some((0, false)), "nothing of the pick with one key");
}

#[test]
fn a_named_frame_the_pass_is_not_laid_for_is_its_pairs_under_a_plan_with_no_encode_side() {
    let document = PolicySpec::pair_presets(RING, RING);
    let store = store_of(document.expect("presets of this build"));
    let objects = holder(&store);
    let (_, ahead) = side(&store, &objects, Role::Prefill, ["p0", "p1"].map(plain));
    let (_, behind) = side(&store, &objects, Role::Decode, ["d0", "d1"].map(plain));
    side(&store, &objects, Role::Encode, [plain("e0")]);
    let now = Instant::now();
    let declined = (Some((ShedReason::PolicyDeclined, "binding")), None);
    let at = |keys: u64, number: Option<u32>| {
        let frame = encode_frame(2, keys);
        match number {
            Some(number) => naming(frame, number),
            None => frame,
        }
    };
    let shed = |frame: proto::DecideRequest| {
        let (shed, side, _) = shed_at(&store, &objects, frame, now);
        (shed, side)
    };
    assert_eq!(shed(at(0, None)), declined, "no key, no number");
    for (number, pair) in numbered(&ahead, &behind) {
        let held = Ok((vec![pair], Vec::new()));
        let answer = answered(&store, &objects, at(0, Some(number)), now);
        assert_eq!(answer, held, "no key, {number}");
        assert_eq!(shed(at(1, Some(number))), declined, "a key, {number}");
    }
    let past = (MISSED, Some(PairSide::Prefill));
    for keys in [0, 1] {
        let missed = shed(at(keys, Some(2)));
        assert_eq!(missed, past, "{keys} keys: past the prefills");
    }
}

#[test]
fn the_encoders_a_gateway_may_take_hold_beside_a_named_pair() {
    let store = store_under(RING, RING);
    let objects = holder(&store);
    let (_, ahead) = side(&store, &objects, Role::Prefill, ["p0", "p1"].map(plain));
    let (_, behind) = side(&store, &objects, Role::Decode, ["d0", "d1"].map(plain));
    let encoder = |name: &str, stated: Stated| {
        let none = DemandFacts::default();
        member_stating(
            &store,
            &objects,
            ENCODED,
            (name, Role::Encode),
            stated,
            none,
        )
    };
    let seeing = Stated {
        only: Some(OTHER),
        vision: true,
        ..PUSHING
    };
    let theirs = encoder("e0", seeing);
    encoder("e1", PUSHING);
    let now = Instant::now();
    let vision = proto::Demands {
        vision: true,
        ..proto::Demands::default()
    };
    let held_off = (Some((ShedReason::NoEndpoints, "places")), None, true);
    let unnamed = demanding(encode_frame(5, 1), vision);
    let unnamed = shed_at(&store, &objects, unnamed, now);
    assert_eq!(unnamed, held_off, "names no worker");
    for (number, pair) in numbered(&ahead, &behind) {
        let frame = demanding(naming(encode_frame(5, 1), number), vision);
        let shed = shed_at(&store, &objects, frame.clone(), now);
        assert_eq!(shed, held_off, "{number}: as with no worker named");
        let (answer, placed) = served_encode(&store, &objects, frame, OTHER, now);
        let named = (pairs_of(&answer), encoders_of(placed.as_ref()));
        assert_eq!(named, (vec![pair], vec![theirs]), "{number}: theirs");
    }
}

#[test]
fn a_number_that_reaches_a_prefill_no_encoder_serves_sheds_its_frame_under_target_worker() {
    let store = store_under(RING, RING);
    let objects = holder(&store);
    let prefills = [plain("p0"), ("p1", 0, false, false), plain("p2")];
    let ([_, unserved, _], ahead) = side(&store, &objects, Role::Prefill, prefills);
    let decodes = ["d0", "d1", "d2"].map(plain);
    let (_, behind) = side(&store, &objects, Role::Decode, decodes);
    let ([e], _) = side(&store, &objects, Role::Encode, [plain("e0")]);
    let now = Instant::now();
    for (number, pair) in numbered(&ahead, &behind) {
        let frame = naming(encode_frame(4, 1), number);
        if pair.0 == unserved {
            let shed = shed_at(&store, &objects, frame, now);
            assert_eq!(shed, (MISSED, None, true), "{number}: its pair or none");
        } else {
            let held = Ok((vec![pair], vec![e]));
            assert_eq!(answered(&store, &objects, frame, now), held, "{number}");
        }
    }
}

#[test]
fn where_no_prefill_is_counted_an_encode_requests_frame_leaves_its_hold() {
    let store = store_under(RING, RING);
    let objects = holder(&store);
    let (_, ahead) = side(&store, &objects, Role::Prefill, ["p0", "p1"].map(plain));
    let (_, behind) = side(&store, &objects, Role::Decode, ["d0", "d1"].map(plain));
    let ([e], _) = side(&store, &objects, Role::Encode, [plain("e0")]);
    let now = Instant::now();
    for (number, pair) in numbered(&ahead, &behind) {
        let frame = naming(encode_frame(1, 1), number);
        let held = Ok((vec![pair], vec![e]));
        assert_eq!(answered(&store, &objects, frame, now), held, "{number}");
    }
    for name in ["p0", "p1"] {
        overload(&objects, name);
    }
    for n in 1..=6 {
        let unnamed = answered(&store, &objects, encode_frame(n, 1), now);
        let (pairs, encoders) = unnamed.clone().expect("a frame that names none is picked");
        assert_eq!((pairs.is_empty(), encoders), (false, vec![e]), "frame {n}");
        for number in [0, 1, 7, u32::MAX] {
            let frame = naming(encode_frame(n, 1), number);
            let answer = answered(&store, &objects, frame, now);
            assert_eq!(answer, unnamed, "frame {n}, {number}");
        }
    }
}

#[test]
fn an_encode_requests_number_is_not_read_under_a_view_that_names_no_target_source() {
    let mut document = encode_plan_of("random", RING, RING);
    let block = document.view.routing_key.as_mut();
    let block = block.expect("the ring's block of sources");
    block.sources.retain(|source| !source.target);
    let store = store_of(document);
    let objects = holder(&store);
    let prefills = ["p0", "p1", "p2"].map(plain);
    side(&store, &objects, Role::Prefill, prefills);
    let decodes = ["d0", "d1", "d2"].map(plain);
    side(&store, &objects, Role::Decode, decodes);
    let ([e], _) = side(&store, &objects, Role::Encode, [plain("e0")]);
    let now = Instant::now();
    let mut picks = BTreeSet::new();
    for n in 1..=8 {
        let unnamed = answered(&store, &objects, encode_frame(n, 1), now);
        let picked = unnamed.clone().expect("a frame that names none is picked");
        assert_eq!(picked.1, [e], "frame {n}: its item's encoder");
        picks.extend(picked.0.first().copied());
        for number in [0, 1, 2, 3, u32::MAX] {
            let frame = naming(encode_frame(n, 1), number);
            let answer = answered(&store, &objects, frame, now);
            assert_eq!(answer, unnamed, "frame {n}, {number}");
        }
    }
    assert!(picks.len() > 1, "the unnamed frames' picks: {picks:?}");
}

#[test]
fn an_encode_requests_numbers_count_among_the_workers_that_meet_its_pairs_part_of_a_demand() {
    let store = store_under(RING, RING);
    let objects = holder(&store);
    let prefills = [
        ("p0", 2, false, true),
        ("p1", 2, true, true),
        ("p2", 1, true, true),
    ];
    let ([blind_ahead, both_ahead, off_ahead], ahead) =
        side(&store, &objects, Role::Prefill, prefills);
    let decodes = [
        ("d0", 2, false, true),
        ("d1", 2, true, true),
        ("d2", 1, true, true),
    ];
    let ([blind_behind, both_behind, off_behind], behind) =
        side(&store, &objects, Role::Decode, decodes);
    let ([e], _) = side(&store, &objects, Role::Encode, [("e0", 2, true, true)]);
    let now = Instant::now();
    let at = |number: u32, demands: proto::Demands, keys: u64| {
        let frame = demanding(naming(encode_frame(1, keys), number), demands);
        answered(&store, &objects, frame, now)
    };
    let media = proto::Demands {
        vision: true,
        ..proto::Demands::default()
    };
    let wire = proto::Demands {
        runtime: 2,
        ..media
    };

    for (number, pair) in numbered(&ahead, &behind) {
        let held = Ok((vec![pair], vec![e]));
        assert_eq!(at(number, media, 1), held, "images, {number}");
    }
    let (on_ahead, on_behind) = (but(&ahead, off_ahead), but(&behind, off_behind));
    for (number, pair) in numbered(&on_ahead, &on_behind) {
        let held = Ok((vec![pair], vec![e]));
        assert_eq!(at(number, wire, 1), held, "the runtime 2, {number}");
    }
    assert_eq!(at(2, wire, 1), Err(MISSED), "two a side on the runtime");

    let (seeing_ahead, seeing_behind) = (but(&ahead, blind_ahead), but(&behind, blind_behind));
    for (number, pair) in numbered(&seeing_ahead, &seeing_behind) {
        let held = Ok((vec![pair], Vec::new()));
        assert_eq!(at(number, media, 0), held, "images, no key, {number}");
    }
    assert_eq!(at(2, media, 0), Err(MISSED), "two a side take images");
    let one = Ok((vec![(both_ahead, both_behind)], Vec::new()));
    assert_eq!(at(0, wire, 0), one, "the one that meets both");
    assert_eq!(at(1, wire, 0), Err(MISSED), "one a side meets both");

    let held = |number: u32| {
        let frame = to_images(naming(encode_frame(1, 0), number));
        answered(&store, &objects, demanding(frame, media), now)
    };
    for (number, pair) in numbered(&seeing_ahead, &seeing_behind) {
        let named = Ok((vec![pair], Vec::new()));
        assert_eq!(held(number), named, "a decode held to images, {number}");
    }
    assert_eq!(held(2), Err(MISSED), "two a side take images");
}

#[test]
fn a_named_frame_that_states_its_later_decode_has_the_decode_at_its_number_chosen() {
    let store = store_under(RING, RING);
    let objects = holder(&store);
    let (_, ahead) = side(&store, &objects, Role::Prefill, ["p0", "p1"].map(plain));
    let (_, behind) = side(&store, &objects, Role::Decode, ["d0", "d1"].map(plain));
    let ([e], _) = side(&store, &objects, Role::Encode, [plain("e0")]);
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    for (n, (number, (p, d))) in (4..).zip(numbered(&ahead, &behind)) {
        let mut frame = naming(encode_frame(n, 1), number);
        frame.decode_later = true;
        let (encoders, prefill, decode) = filed_encode(&store, &objects, frame, now);
        assert_eq!(encoders, [e], "{number}");
        let filed = (prefill.side, prefill.booked);
        assert_eq!(filed, (Side::Prefill, p), "{number}");
        assert_eq!(decode, None, "{number}: the decode comes later");
        let sides = MemoryStore::sides(&store, GATEWAY, prefill.id).expect("on file");
        let chosen = sides.decode.map(|side| (side.state, side.target));
        assert_eq!(chosen, Some((LeaseState::Chosen, d)), "{number}");
    }
    let seen = |frame: proto::DecideRequest| {
        let mut frame = beside_pixels(frame, false);
        frame.decode_later = true;
        let (shed, side, _) = shed_at(&store, &objects, frame, now);
        (shed, side)
    };
    let declined = (Some((ShedReason::PolicyDeclined, "decode-later")), None);
    assert_eq!(
        seen(naming(encode_frame(9, 0), 0)),
        declined,
        "a number that reaches a pair"
    );
    assert_eq!(seen(encode_frame(10, 0)), declined, "no number");
}

#[test]
fn a_gateways_reach_is_answered_ahead_of_a_named_frames_number() {
    let store = store_under(RING, RING);
    let objects = holder(&store);
    let both = Stated {
        wires: WireModes::HTTP.union(WireModes::GRPC),
        ..PUSHING
    };
    let member = |name: &str, role: Role, stated: Stated| {
        let none = DemandFacts::default();
        member_stating(&store, &objects, ENCODED, (name, role), stated, none)
    };
    let p = member("p0", Role::Prefill, both);
    let d = member("d0", Role::Decode, both);
    member("e0", Role::Encode, PUSHING);
    let now = Instant::now();
    let at = |keys: u64, number: u32| {
        let frame = frame_of(ENCODED, 1, keys, WireModes::GRPC, None);
        naming(frame, number)
    };
    let by_wires = (Some((ShedReason::NoEndpoints, WIRES)), None, false);
    for number in [0, 7] {
        let shed = shed_at(&store, &objects, at(1, number), now);
        assert_eq!(shed, by_wires, "a key, {number}: the encoders' wire");
    }
    let held = Ok((vec![(p, d)], Vec::new()));
    assert_eq!(answered(&store, &objects, at(0, 0), now), held, "no key");
    let past = shed_at(&store, &objects, at(0, 7), now);
    let missed = (MISSED, Some(PairSide::Prefill), false);
    assert_eq!(past, missed, "no key: past the prefills");
}

fn shadowed_under(prefill: &str, decode: &str) -> PolicySpec {
    let mut document = encode_plan_of("random", prefill, decode);
    let next = PolicySpec::preset("random").expect("a preset of this build");
    let next = next.profiles.into_values().next();
    let next = next.expect("the preset's profile");
    document.profiles.insert("next".into(), next);
    let sides = ["prefill", "decode"].map(|side| (side.to_owned(), "next".to_owned()));
    document.bindings[0].shadow = Some(ShadowSpec::Sides(sides.into_iter().collect()));
    document
}

#[test]
fn a_served_encode_request_that_names_its_worker_has_its_side_shadows_counted_too() {
    for (live, keys) in [
        (["random", "random"], 1),
        ([RING, RING], 1),
        ([RING, RING], 0),
    ] {
        let store = store_of(shadowed_under(live[0], live[1]));
        let objects = holder(&store);
        let ([p], _) = side(&store, &objects, Role::Prefill, [plain("p0")]);
        let ([d], _) = side(&store, &objects, Role::Decode, [plain("d0")]);
        side(&store, &objects, Role::Encode, [plain("e0")]);
        MemoryStore::set_term(&store, 1);
        let frame = naming(encode_frame(1, keys), 0);
        let (_, prefill, decode) = filed_encode(&store, &objects, frame, Instant::now());
        let filed = (prefill.booked, decode.map(|decode| decode.booked));
        assert_eq!(filed, (p, Some(d)), "{live:?}, {keys} keys");
        let counted = [[1, 0, 0, 0], [1, 0, 0, 0], [0; 4]];
        assert_eq!(shadow_kinds(&store), counted, "{live:?}, {keys} keys");
    }
}

#[test]
fn an_unready_or_overloaded_worker_is_skipped_when_counting_a_named_encode_frame() {
    let store = store_under(RING, RING);
    let objects = holder(&store);
    let (_, ahead) = side(
        &store,
        &objects,
        Role::Prefill,
        ["p0", "p1", "p2"].map(plain),
    );
    let (_, behind) = side(
        &store,
        &objects,
        Role::Decode,
        ["d0", "d1", "d2"].map(plain),
    );
    let ([e], _) = side(&store, &objects, Role::Encode, [plain("e0")]);
    stand(&objects, &store, ahead[0], WorkerStatus::NotReady);
    objects
        .object_of(behind[0])
        .expect("first decode")
        .set_overloaded(true);
    let now = Instant::now();
    let at = |number: u32| naming(encode_frame(1, 1), number);

    assert_eq!(
        answered(&store, &objects, at(0), now),
        Ok((vec![(ahead[1], behind[1])], vec![e]))
    );
    assert_eq!(
        answered(&store, &objects, at(1), now),
        Ok((vec![(ahead[2], behind[2])], vec![e]))
    );
    assert_eq!(
        shed_at(&store, &objects, at(2), now),
        (MISSED, Some(PairSide::Prefill), false)
    );

    stand(&objects, &store, ahead[0], WorkerStatus::Ready);
    assert_eq!(
        answered(&store, &objects, at(0), now),
        Ok((vec![(ahead[0], behind[1])], vec![e]))
    );
    assert_eq!(
        answered(&store, &objects, at(1), now),
        Ok((vec![(ahead[1], behind[2])], vec![e]))
    );
    assert_eq!(
        shed_at(&store, &objects, at(2), now),
        (MISSED, Some(PairSide::Decode), false)
    );
}

#[test]
fn a_named_encode_frame_with_mixed_keyed_and_unkeyed_items_places_every_item() {
    let store = store_of(encode_plan_of(RING, RING, RING));
    let objects = holder(&store);
    let (_, ahead) = side(&store, &objects, Role::Prefill, ["p0", "p1"].map(plain));
    let (_, behind) = side(&store, &objects, Role::Decode, ["d0", "d1"].map(plain));
    let (encoders, _) = side(
        &store,
        &objects,
        Role::Encode,
        ["e0", "e1", "e2"].map(plain),
    );
    let now = Instant::now();
    let mut plain_owners = BTreeSet::new();
    for n in 1..=6 {
        let mut frame = naming(encode_frame(n, 0), 1);
        frame.encode.as_mut().expect("encode items").keys = vec![
            proto::Identity {
                form: Some(proto::identity::Form::Plain("img-0".to_owned())),
            },
            proto::Identity { form: None },
            proto::Identity {
                form: Some(proto::identity::Form::Hash(42)),
            },
        ];
        let (pairs, placed) = answered(&store, &objects, frame, now).expect("a placement");
        assert_eq!(pairs, [(ahead[1], behind[1])], "frame {n}");
        assert_eq!(placed.len(), 3, "frame {n}: one encoder per item");
        assert!(placed.iter().all(|id| encoders.contains(id)), "frame {n}");
        plain_owners.insert(placed[0]);
    }
    assert_eq!(plain_owners.len(), 1, "keyed item keeps its ring owner");
}

#[test]
fn a_named_encode_frame_with_a_profile_override_is_judged_by_the_named_profile() {
    let mut document = encode_plan_of("random", "round_robin", "round_robin");
    document.generation = 1;
    let ring_preset = PolicySpec::preset(RING).expect("preset");
    let ring_profile = ring_preset
        .profiles
        .into_values()
        .next()
        .expect("consistent-hashing profile");
    document.profiles.insert("ring".to_owned(), ring_profile);
    document.view.routing_key = ring_preset.view.routing_key;
    document.bindings[0].profile_override = Override::Allowed;
    let catalog = StageRegistry::builtin().naming_profiles();
    let store = Arc::new(MemoryStore::new());
    store
        .apply(staged(&document, &catalog))
        .expect("above the unbound start");
    let objects = holder(&store);
    let (_, ahead) = side(&store, &objects, Role::Prefill, ["p0", "p1"].map(plain));
    let (_, behind) = side(&store, &objects, Role::Decode, ["d0", "d1"].map(plain));
    let ([e], _) = side(&store, &objects, Role::Encode, [plain("e0")]);
    let now = Instant::now();
    let ask = |n: u8, number: u32, profile: &[u8]| {
        let mut frame = naming(encode_frame(n, 1), number);
        frame.named_profile = profile.to_vec();
        frame
    };

    for n in 1..=4 {
        let answer = answered(&store, &objects, ask(n, 1, b"ring"), now);
        assert_eq!(answer, Ok((vec![(ahead[1], behind[1])], vec![e])));
    }
    assert_eq!(
        shed_at(&store, &objects, ask(5, 9, b"ring"), now),
        (MISSED, Some(PairSide::Prefill), false)
    );
    assert!(
        answered(&store, &objects, ask(6, 9, b""), now).is_ok(),
        "binding's own round_robin ignores target number"
    );
    let declined = Some((ShedReason::PolicyDeclined, PROFILE_OVERRIDE));
    assert_eq!(
        shed_at(&store, &objects, ask(7, 1, b"nobody"), now).0,
        declined
    );
}

fn answered_tls(
    store: &MemoryStore,
    objects: &Objects<Members>,
    frame: proto::DecideRequest,
    dials_tls: bool,
    now: Instant,
) -> Result<Named, Shed> {
    let mut request = Checked::new(frame).expect("a frame the record holds");
    if dials_tls {
        request.say_dials_tls();
    }
    let mut frames = FrameBuffers::default();
    let own = Part::default();
    let loads = Arc::new(LoadSnapshot::default());
    let decision = {
        let taken = taken_at(&request, GATEWAY, (now, now), None);
        store
            .deciding(|world| {
                decide_encode(store, world, objects, &taken, &mut frames, &loads, &own)
            })
            .expect("the engine decides")
            .0
    };
    let (id, placed) = frames.answered(request, &decision);
    let answer = wire::decided(id, 1, &decision, None, placed, None, None);
    match decision.pick() {
        Some(_) => Ok((pairs_of(&decision), encoders_of(answer.encode.as_ref()))),
        None => Err(shed_of(&decision)),
    }
}

fn grpc_member(
    store: &MemoryStore,
    objects: &Objects<Members>,
    scheme: &str,
    name: &str,
    role: Role,
    vision: bool,
    references: bool,
) -> WorkerId {
    let stated = Stated {
        wires: WireModes::GRPC,
        vision,
        ..PUSHING
    };
    let mut facts = member_facts(ENCODED, (name, role), stated, DemandFacts::default());
    facts.key = format!("{scheme}://{name}:50051");
    facts.engine = facts.key.clone();
    facts.engine_kind = "vllm".to_owned();
    if role == Role::Encode {
        facts.encode.references = references;
    }
    written_ready(store, objects, facts)
}

#[test]
fn an_unreachable_tls_vision_decoder_does_not_reject_a_reachable_plaintext_decoder_on_optional_vision(
) {
    let now = Instant::now();
    let places = Some((ShedReason::NoEndpoints, "places"));
    for (prefill_policy, decode_policy) in
        [(RING, RING), ("round_robin", RING), (RING, "round_robin")]
    {
        let store = store_under(prefill_policy, decode_policy);
        let objects = holder(&store);
        let p0 = grpc_member(&store, &objects, "grpc", "p0", Role::Prefill, false, false);
        let e0 = grpc_member(&store, &objects, "grpc", "e0", Role::Encode, true, true);
        let d_plain = grpc_member(
            &store,
            &objects,
            "grpc",
            "d-plain",
            Role::Decode,
            false,
            false,
        );
        let d_tls = grpc_member(
            &store,
            &objects,
            "grpcs",
            "d-tls",
            Role::Decode,
            true,
            false,
        );

        for (keys, expected_encoders) in [(1, vec![e0]), (0, Vec::new())] {
            let frame = beside_pixels(naming(encode_frame(1, keys), 0), false);
            assert_eq!(
                answered_tls(&store, &objects, frame, false, now),
                Ok((vec![(p0, d_plain)], expected_encoders)),
                "{prefill_policy}/{decode_policy}, keys={keys}: target 0 picks reachable plaintext decoder"
            );
        }
        let unnamed = beside_pixels(encode_frame(2, 1), false);
        assert_eq!(
            answered_tls(&store, &objects, unnamed, false, now),
            Ok((vec![(p0, d_plain)], vec![e0])),
            "{prefill_policy}/{decode_policy}: unnamed optional vision picks reachable plaintext decoder"
        );
        let past = beside_pixels(naming(encode_frame(3, 1), 1), false);
        assert_eq!(
            answered_tls(&store, &objects, past, false, now),
            Err(MISSED),
            "{prefill_policy}/{decode_policy}: target 1 is past the single reachable pair"
        );

        let mandatory_named = to_images(naming(encode_frame(4, 1), 0));
        assert_eq!(
            answered_tls(&store, &objects, mandatory_named, false, now),
            Err(MISSED),
            "{prefill_policy}/{decode_policy}: decode_images=true still refuses non-vision plaintext decoder"
        );
        let mandatory_unnamed = to_images(encode_frame(5, 1));
        assert_eq!(
            answered_tls(&store, &objects, mandatory_unnamed, false, now),
            Err(places),
            "{prefill_policy}/{decode_policy}: unnamed decode_images=true refuses non-vision plaintext decoder"
        );

        let tls_unnamed = beside_pixels(encode_frame(6, 1), false);
        assert_eq!(
            answered_tls(&store, &objects, tls_unnamed, true, now),
            Ok((vec![(p0, d_tls)], vec![e0])),
            "{prefill_policy}/{decode_policy}: TLS-capable gateway still prefers reachable TLS vision decoder"
        );
        if (prefill_policy, decode_policy) == ("round_robin", RING) {
            let tls_named = beside_pixels(naming(encode_frame(7, 1), 0), false);
            assert_eq!(
                answered_tls(&store, &objects, tls_named, true, now),
                Ok((vec![(p0, d_tls)], vec![e0])),
                "TLS-capable decode-named target 0 picks reachable TLS vision decoder"
            );
            let tls_past = beside_pixels(naming(encode_frame(8, 1), 1), false);
            assert_eq!(
                answered_tls(&store, &objects, tls_past, true, now),
                Err(MISSED)
            );
        }
    }

    // With another reachable plaintext vision decoder present, optional vision is still decided
    // before applying the worker target number so targeting the blind decoder is refused.
    let store = store_under(RING, RING);
    let objects = holder(&store);
    let p0 = grpc_member(&store, &objects, "grpc", "p0", Role::Prefill, false, false);
    let p1 = grpc_member(&store, &objects, "grpc", "p1", Role::Prefill, false, false);
    let e0 = grpc_member(&store, &objects, "grpc", "e0", Role::Encode, true, true);
    let d_plain = grpc_member(
        &store,
        &objects,
        "grpc",
        "d-plain",
        Role::Decode,
        false,
        false,
    );
    let d_plain_vision = grpc_member(
        &store,
        &objects,
        "grpc",
        "d-plain-vision",
        Role::Decode,
        true,
        false,
    );
    grpc_member(
        &store,
        &objects,
        "grpcs",
        "d-tls",
        Role::Decode,
        true,
        false,
    );
    let generation = objects
        .registry()
        .model_generation(ENCODED)
        .expect("model generation");
    let prefill_order: Vec<WorkerId> = objects
        .lent(&generation, Role::Prefill)
        .workers
        .iter()
        .map(|w| if w.url() == "grpc://p0:50051" { p0 } else { p1 })
        .collect();
    let decode_order: Vec<WorkerId> = objects
        .lent(&generation, Role::Decode)
        .workers
        .iter()
        .filter(|w| !w.url().starts_with("grpcs://"))
        .map(|w| {
            if w.url() == "grpc://d-plain-vision:50051" {
                d_plain_vision
            } else {
                d_plain
            }
        })
        .collect();
    assert_eq!(decode_order.len(), 2);
    for (number, (&prefill, &decode)) in prefill_order.iter().zip(&decode_order).enumerate() {
        let frame = beside_pixels(naming(encode_frame(9, 1), number as u32), false);
        let got = answered_tls(&store, &objects, frame, false, now);
        if decode == d_plain {
            assert_eq!(
                got,
                Err(MISSED),
                "target {number} naming blind decoder must still shed when a reachable vision decoder exists"
            );
        } else {
            assert_eq!(
                got,
                Ok((vec![(prefill, d_plain_vision)], vec![e0])),
                "target {number} naming reachable vision decoder must succeed"
            );
        }
    }
}
