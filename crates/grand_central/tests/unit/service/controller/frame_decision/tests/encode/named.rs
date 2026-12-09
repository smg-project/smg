//! The cases of an encode request's frame whose request names its worker
//! by a number (`DecideRequest.named_worker`): its ask
//! [`decide_encode`](crate::service::controller::frame_decision::decide_encode)
//! as a deciding thread asks it, under encode plans whose pair is made of
//! the stock presets, and in one case under a pair's plan alone.
//!
//! A case names the case of the one call that holds the same rule in a
//! host's own process, where one does: those of
//! `engine/in_process/place/tests/encode/named.rs`.

use std::{collections::BTreeSet, sync::Arc, time::Instant};

use super::{
    super::{
        demanding, holder, pair::shadow_kinds, pairs_of, shed_of, staged, Shed, GATEWAY, OTHER,
    },
    decided_on, encode_frame, encoders_of, filed_encode, served_encode,
};
use crate::{
    document::spec::{OverloadSpec, PolicySpec, ShadowSpec},
    engine::{
        decision::{Decision, PairSide, ShedReason, WIRES},
        view::{Role, WireModes, WorkerId},
        DemandFacts,
    },
    service::{
        controller::{
            decision_slots::tests::{
                encode::{frame_of, member_facts, member_stating, Stated, ENCODED, PUSHING},
                written_ready,
            },
            frame_decision::FrameBuffers,
        },
        proto,
    },
    stages::registry::StageRegistry,
    store::{LeaseState, MemoryStore},
    tracking::lease::Side,
    worker_host::{Members, Objects},
};

/// The preset whose profile is the plain hash ring: the one a side reads
/// the number under.
const RING: &str = "consistent_hashing";

/// The shed of a request whose named worker cannot take it.
const MISSED: Shed = Some((ShedReason::NoEndpoints, "target-worker"));

/// A store under `document` as generation 1, with this build's own
/// stages. It holds no member yet.
fn store_of(mut document: PolicySpec) -> Arc<MemoryStore> {
    document.generation = 1;
    let store = Arc::new(MemoryStore::new());
    let applied = store.apply(staged(&document, &StageRegistry::builtin()));
    applied.expect("above the unbound start");
    store
}

/// The encode plan's document whose pair is the presets `prefill` and
/// `decode`, with the encoders under the preset `encode`. A side that is
/// the hash ring brings the binding its target source.
fn encode_plan_of(encode: &str, prefill: &str, decode: &str) -> PolicySpec {
    let document = PolicySpec::epd_presets(encode, prefill, decode);
    document.expect("presets of this build")
}

/// A store under the encode plan whose pair is the presets `prefill` and
/// `decode` and whose encoders go by a seeded draw ([`store_of`]).
fn store_under(prefill: &str, decode: &str) -> Arc<MemoryStore> {
    store_of(encode_plan_of("random", prefill, decode))
}

/// Says that the worker object of the member `name` is over its
/// thresholds.
pub(super) fn overload(objects: &Objects<Members>, name: &str) {
    let object = objects
        .registry()
        .get_by_url(&format!("http://{name}:8000"));
    object.expect("its object").set_overloaded(true);
}

/// The ready members `names` of [`ENCODED`] in `role`, every gateway's to
/// dial. An entry says a member's name, the runtime it states, whether it
/// takes images and whether it states its end of the push. They come by
/// id in the order of `names`, and then in the order of the list `objects`
/// lends for the role: the order a number counts in.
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

/// A member that states no runtime, takes no images and states its end of
/// the push, for [`side`].
const fn plain(name: &'static str) -> (&'static str, u32, bool, bool) {
    (name, 0, false, true)
}

/// The pair each number reaches over two sides that pair whole: the
/// number, then the prefill and the decode at that place of each side.
fn numbered<'a>(
    ahead: &'a [WorkerId],
    behind: &'a [WorkerId],
) -> impl Iterator<Item = (u32, (WorkerId, WorkerId))> + 'a {
    (0..).zip(ahead.iter().copied().zip(behind.iter().copied()))
}

/// `order` but the worker `out`: a side's workers that a demand keeps, in
/// the order a number counts in.
fn but(order: &[WorkerId], out: WorkerId) -> Vec<WorkerId> {
    order.iter().copied().filter(|&id| id != out).collect()
}

/// `frame` with its request's worker named by `number`.
fn naming(mut frame: proto::DecideRequest, number: u32) -> proto::DecideRequest {
    frame.named_worker = Some(number);
    frame
}

/// `frame` with its decode held to the workers that take images, by its
/// items' own word.
fn to_images(mut frame: proto::DecideRequest) -> proto::DecideRequest {
    let items = frame.encode.as_mut().expect("an encode request's frame");
    items.decode_images = true;
    frame
}

/// `frame` with items that are references, beside one image, or with
/// `video` beside one video and no image.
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

/// `frame` with items that are references, beside one audio and no pixel.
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

/// The pairs and the encoders an answer names.
type Named = (Vec<(WorkerId, WorkerId)>, Vec<WorkerId>);

/// What `frame` is answered as [`GATEWAY`]'s at `now`: the prefill and the
/// decode of each target its pick names with each item's encoder, or its
/// shed.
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

/// The shed `frame` is answered as [`GATEWAY`]'s at `now`, with the side
/// it names and whether its trace names a profile. A shed made with
/// nothing asked of the engine names none. Neither does a decline the
/// engine's entry makes where the spec binds the model no plan: the word
/// tells a decision under a profile from every other shed, and no more.
/// Its answer names no encoder.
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

/// An encode request's frame that names its worker is answered the prefill
/// and the decode at that number, with each item's encoder beside them.
/// Under an encode plan whose pair's two sides are plain hash rings, over
/// three prefills and three decodes its gateway can be sent to, each
/// number takes the frame to the worker at that place of each side's list,
/// whichever pair the frame's own decision picks. The frame's one decision
/// is held to the two places: its answer names one target. No encoder
/// takes a number: the one encoder takes the item of each.
///
/// A frame with no key is held the same way, and its answer names no
/// encoder. A frame that states no number is decided as it was: over a run
/// of frames its picks are more than one pair. The frames state no routing
/// key, so each pick is the ring's own draw for its frame.
///
/// The decision is lent the frame's items whole. Two keys stated with
/// their one key are placed as one by the encoder, which pushes: the
/// answer names one encoder beside the pair at the number, and says so.
///
/// The one call:
/// `an_encode_request_that_names_its_worker_goes_to_that_worker_on_each_side`,
/// and for the one key
/// `a_named_encode_requests_items_are_lent_the_ring_their_request_states`.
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

/// An encode request's frame whose number reaches no worker on a side is
/// shed with no endpoint under `target-worker`, for that side, and the
/// engine is asked for no other pair. Over three prefills and two decodes:
/// a number past the prefills, the widest number, which a host states for
/// a text that is no number, and a number that reaches the third prefill
/// and no third partner of it. With a key and with none.
///
/// The one call:
/// `an_encode_request_whose_number_reaches_no_worker_is_shed_on_that_side`.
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

/// The decodes an answer names, a target each, with its items' encoders.
fn decodes_of(named: Result<Named, Shed>) -> Result<(Vec<WorkerId>, Vec<WorkerId>), Shed> {
    named.map(|(pairs, encoders)| (pairs.iter().map(|pair| pair.1).collect(), encoders))
}

/// Where the decode's side alone is the plain hash ring, an encode
/// request's frame that carries a key and names its worker is answered
/// the decode at its number, behind the prefill its decision picks, with
/// its item's encoder: the decision is lent the decodes its gateway can
/// be sent to and counts the number itself. A number past the decodes is
/// shed under `target-worker`, for the decode's side. The same frame with
/// no number is picked. A frame with no key is one the encode pass is not
/// laid for: it is its pair's alone, and is decided as a pair's frame
/// that names that worker. A frame with no key that holds its decode to
/// images is one the pass is laid for: no decode of this fleet takes
/// images, and it is shed under `decode-vision`, on no side, whatever its
/// number. One whose references stand beside an image or a video holds
/// its decode to nobody here, and is answered the decode at its number.
/// References beside an audio alone lay no pass: that frame is its
/// pair's.
///
/// The one call:
/// `an_encode_request_named_on_its_decode_side_alone_goes_to_the_decode_it_names`.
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
    // No key, and the pass laid all the same.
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
    // References beside no pixel lay no pass.
    let heard = beside_audio(naming(encode_frame(5, 0), 1));
    let answer = decodes_of(answered(&store, &objects, heard, now));
    let held = Ok((vec![behind[1]], Vec::new()));
    assert_eq!(answer, held, "an audio: a pair's frame");
}

/// The number of a frame named on its decode side alone counts the
/// decodes its encode pass admits, as in a host's own process: a frame
/// that holds its decode to the workers that take images passes over a
/// decode that takes none, by its own word and by the preference of
/// references beside an image, and one that holds its decode to nothing
/// counts every decode. The first of three decodes takes no images. Each
/// row reads what the one call answers for it:
/// `a_named_decode_is_counted_among_the_decodes_the_encode_pass_admits`.
///
/// Where the pass admits none of the lent decodes the frame is shed under
/// `target-worker`, for the decode's side, whatever its number. The two
/// decodes that take images are over their thresholds there, so the
/// decision is lent the first alone. The one call:
/// `a_named_decode_no_admitted_decode_stands_for_is_missed_on_its_side`.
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
    // The decodes that take images, in the order a number counts in.
    let seen = but(&order, blind);
    // The one encoder takes images and processes references.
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

/// The encode pass's refusal of the prefills' places is no miss of the
/// decode a frame names: it stands as it is, under the places' name and
/// on no side, as for a frame that names no worker. The asking gateway
/// may take the second of two prefills alone, which states no end of the
/// push, so no encoder serves it: that prefill opens the pair, and the
/// pass admits no prefill among the gateway's places.
///
/// The one call:
/// `a_refusal_of_the_prefills_places_stands_for_a_request_named_on_its_decode_alone`.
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

/// Where no prefill opens the pair the number of a frame named on its
/// decode side alone is not read: the frame is decided as one that names
/// no worker, with its item's encoder, by the entry for three lists. Both
/// prefills are over their thresholds under a profile that weighs no
/// load, and a number past the decodes is answered a pair all the same.
///
/// The one call:
/// `where_no_prefill_opens_the_pair_an_encode_requests_decode_number_is_not_read`.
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

/// Where the prefill's side alone is the plain hash ring, an encode
/// request's frame that names its worker is held to the prefill at its
/// number, and its decode is the decision's own pick. Over three prefills
/// each number takes each of eight frames to the prefill at that place,
/// whichever prefill the frame's own decision picks, with its item's
/// encoder beside the pair: every target the answer names stands on that
/// prefill. The number holds no decode: over the frames the answers name
/// both decodes. A number past the prefills is the target's miss, on the
/// prefill's side.
///
/// The one call:
/// `a_pair_held_on_its_prefill_alone_stays_on_it_behind_an_encoder`.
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

/// The number names no encoder, so what the frame's one decision answers
/// for its encoders stands as it does for a frame that names no worker.
/// Over a model with no encoder, a frame with a key is shed under the
/// encode side's own name, with a number that reaches a pair as with
/// none: a shed of the decision that ran, which names no side. The count
/// runs ahead of that decision: a number past the prefills is the
/// target's miss, and the engine is asked nothing. A frame with no key
/// takes no encoder, and its number reaches its pair.
///
/// Encoders that are all over their thresholds, under a binding that
/// sheds such a list, shed the frame as saturated, with a number that
/// reaches a pair as with none: the shed is the encoders' own whatever
/// its reason.
///
/// The one call: `a_shed_made_for_the_encoders_of_a_named_pair_stands`,
/// and `an_encode_request_whose_number_reaches_no_worker_is_shed_on_that_side`.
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

    // Encoders all over their thresholds, under a binding that sheds such
    // a list.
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

/// A named frame the encode pass is not laid for is decided as its
/// pair's alone, by a pair's decision, and its answer carries no item of
/// its thread's earlier frame. Behind a pick with two keys, a frame with
/// no key that names its worker is answered the pair at its number and no
/// encoder: a pair's decision writes nothing where the thread keeps its
/// last encode decision's items, so that room is emptied for the frame.
/// So behind a pick whose two keys were placed as one: the answer names no
/// encoder and does not say its items were placed as one. And so behind a
/// pick with one key, whose room holds one encoder.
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
    // Behind a pick with one key the room holds one encoder: it is emptied
    // the same way.
    let (_, placed) = asked(naming(encode_frame(10, 1), 0));
    assert_eq!(encoders_of(placed.as_ref()), [e], "one key, one encoder");
    let (answer, placed) = asked(naming(encode_frame(11, 0), 1));
    assert_eq!(pairs_of(&answer), [(ahead[1], behind[1])]);
    let named = placed.map(|placed| (placed.encoders.len(), placed.one));
    assert_eq!(named, Some((0, false)), "nothing of the pick with one key");
}

/// A named frame the encode pass is not laid for is its pair's alone
/// under a plan with no encode side too: its entry is the pair's, and
/// what the engine's entry for three lists declines does not apply to it.
/// Under the stock pair of two hash rings, which binds no encode plan, a
/// frame that states an empty list of items and a number is answered the
/// pair at that number and no encoder. The same frame with no number goes
/// to the entry for three lists, which declines it by its binding. A
/// frame with a key is one the pass is laid for: with a number that
/// reaches a pair it is declined so too, by the decision that ran, and a
/// number past the prefills is the target's miss, said first.
///
/// The one call:
/// `a_request_that_names_no_worker_is_placed_as_before_under_a_target_source`.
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
    // The second frame with `keys` keys, naming its worker where the case
    // names one.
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

/// The encoders a gateway may take hold beside a named pair. The one
/// encoder that takes images is dialed by another gateway alone, and the
/// encoder the asking gateway dials takes none. Its frame with a key that
/// demands vision is held off every encoder that takes it: it is shed
/// under the places' name, on no side, with a number that reaches a pair
/// as with none. The encode pass says by the decision's own word that
/// the shed is for its encoders, so it is no miss of the pair the frame
/// names. The other gateway's frame is answered the pair at its number
/// and that encoder.
///
/// The one call: `places_stated_for_the_encoders_stand_beside_a_named_pair`.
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

/// The count asks no encoder, so a number can reach a prefill no encoder
/// serves beside one that an encoder does: the second of three prefills
/// states no end of the push. The frame's one decision is held to that
/// place, the encode pass refuses it, and the frame is shed under
/// `target-worker`, on no side: a shed of the decision that ran. The
/// request moves to no other pair. The numbers that reach a prefill the
/// encoder serves are answered there, with the item's encoder.
///
/// The one call:
/// `a_number_that_reaches_a_prefill_no_encoder_serves_is_shed_under_the_targets_name`.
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

/// Where no prefill is counted there is nobody to name: an encode
/// request's frame leaves its hold and is decided as one that names no
/// worker, whatever its number. Over prefills that are all over their
/// thresholds the frame is answered the pair and the encoder the same
/// frame is answered with no number. While those prefills are counted,
/// one frame goes to the pair at each of its numbers.
///
/// The one call:
/// `where_no_prefill_is_counted_an_encode_request_leaves_its_hold`.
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

/// Under a binding that names no target source an encode request's frame
/// is read for no number: its host read the number under another
/// document. The encode plan here pairs two hash rings, and its binding's
/// block of sources is left the target source out. Over three prefills and
/// three decodes, each of eight frames is answered with a number as it is
/// with none, by its own decision's pick: over the frames the picks are
/// more than one pair. The numbers are those that reach a pair where a
/// side reads them, one past the workers, and the widest.
#[test]
fn an_encode_requests_number_is_not_read_under_a_binding_that_names_no_target_source() {
    let mut document = encode_plan_of("random", RING, RING);
    let block = document.bindings[0].routing_key.as_mut();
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

/// The numbers count among the workers that meet what the frame's decision
/// holds each side of its pair to. A frame with a key leaves the media's
/// part of its hard demand to its encoders: a worker of its pair that
/// takes no images takes a number all the same, and one off the frame's
/// runtime takes none. A frame with no key takes no encoder and holds its
/// pair to the whole demand: a worker that takes no images takes no number
/// there. That is so for a frame the encode pass is not laid for, which
/// is its pair's alone, and for one that holds its decode to images with
/// no key.
///
/// The first prefill and the first decode take no images, the third of
/// each state another runtime than the frame stays on, and the encoder
/// takes images on that runtime.
///
/// The one call:
/// `the_numbers_count_among_the_workers_that_meet_the_pairs_part_of_a_demand`.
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

    // A key: its encoder meets the media's part, and the pair the rest.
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

    // No key: the pair meets the whole demand.
    let (seeing_ahead, seeing_behind) = (but(&ahead, blind_ahead), but(&behind, blind_behind));
    for (number, pair) in numbered(&seeing_ahead, &seeing_behind) {
        let held = Ok((vec![pair], Vec::new()));
        assert_eq!(at(number, media, 0), held, "images, no key, {number}");
    }
    assert_eq!(at(2, media, 0), Err(MISSED), "two a side take images");
    let one = Ok((vec![(both_ahead, both_behind)], Vec::new()));
    assert_eq!(at(0, wire, 0), one, "the one that meets both");
    assert_eq!(at(1, wire, 0), Err(MISSED), "one a side meets both");

    // No key, and a decode held to images: an encode request's own
    // decision, whose pair meets the whole demand too.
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

/// A named frame keeps its word of a later decode. Its prefill side's
/// lease is filed on the prefill at its number, and its decode side is
/// filed chosen, with the decode at its number: no decode's lease is
/// issued with the prefill's. A frame with no key whose later decode must
/// take images is declined under `decode-later`, with a number that
/// reaches a pair as with none.
///
/// A host's own process books the decode a request names with its
/// prefill: the one call
/// `an_encode_request_held_to_the_decode_it_names_books_it_with_its_prefill`.
#[test]
fn a_named_frame_that_states_its_later_decode_has_the_decode_at_its_number_chosen() {
    let store = store_under(RING, RING);
    let objects = holder(&store);
    let (_, ahead) = side(&store, &objects, Role::Prefill, ["p0", "p1"].map(plain));
    let (_, behind) = side(&store, &objects, Role::Decode, ["d0", "d1"].map(plain));
    let ([e], _) = side(&store, &objects, Role::Encode, [plain("e0")]);
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    // A frame of its own for each number: a lease is filed for each.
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
    // A frame with no key whose references stand beside an image is one
    // the encode pass is laid for, with a later decode as with none: the
    // engine's entry declines it, as it declines a frame that names no
    // worker.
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

/// What the asking gateway can take of a frame's lists is answered ahead
/// of its number, as for a frame that names none. The one encoder is
/// dialed on the HTTP wire alone, and the frame states the other wire.
/// With a key the encoders' list is emptied: the frame is shed under the
/// wires, on no side, with a number that reaches a pair and with one past
/// the prefills. The same frame with no key reads no encoder: its number
/// is counted, and reaches its pair or misses it.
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
    // The first frame on the gRPC wire alone, with `keys` keys.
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

/// The document of [`encode_plan_of`] under `random` encoders whose binding
/// names a twin of the `random` preset's profile as the shadow of each side
/// of its pair.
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

/// An encode request's frame that names its worker lends its decision the
/// room for what its sides' shadows say, whichever way it goes to its
/// answer, and its filing counts the two, as a pair's frame's does. Under
/// a plan no side of which reads the number the frame is decided as one
/// that names no worker. Under two hash rings a frame with a key is held
/// to the pair its number reaches by the entry for three lists, and a
/// frame with no key by its pair's entry. Over one worker a side each
/// shadow agrees with its live side.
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
