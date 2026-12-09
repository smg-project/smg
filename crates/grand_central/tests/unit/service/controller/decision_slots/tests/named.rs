//! The cases of a pair's frame that names its worker through the deciding
//! threads: the later decode it states, and the decode call behind it.

use std::{sync::atomic::Ordering, time::Duration};

use super::{
    applied, bed, booked, busy, call, decode_on_file, outcome, pair_frame, pair_of, ready, sent,
    sides_of, Bed, Step, GATEWAY, MODEL,
};
use crate::{
    document::spec::{AppliedSpec, Bounds, Override, PolicySpec, ProfileNames},
    engine::view::{Role, WireModes, WorkerId},
    service::{
        controller::Controller,
        proto::{self, busy::Reason, decide_answer::Answer, decision::Outcome},
    },
    stages::registry::StageRegistry,
    store::LeaseState,
    tracking::lease::{LeaseId, Side, DISPATCH_TTL},
};

/// The preset whose profile is the plain hash ring: the one a side reads
/// the number under.
const RING: &str = "consistent_hashing";

/// The stock pair of the presets `prefill` and `decode` as `generation`. A
/// side that is the hash ring brings the binding its target source.
fn pair_spec(prefill: &str, decode: &str, generation: u64) -> AppliedSpec {
    let mut document = PolicySpec::pair_presets(prefill, decode).expect("presets of this build");
    document.generation = generation;
    applied(&document)
}

/// A leader under the stock pair of two hash rings, behind one decider,
/// over two prefills and two decodes. With the bed: the prefills and then
/// the decodes, each side in the order of the list the bed's holder lends,
/// the order a number counts in.
fn rings_bed() -> (Bed, [Vec<WorkerId>; 2]) {
    let bed = bed(Some(pair_spec(RING, RING, 1)), true, (1, 8), []);
    for (name, role) in [("p1", Role::Prefill), ("d1", Role::Decode)] {
        ready(
            &bed.store,
            &bed.reads.objects,
            name,
            MODEL,
            role,
            WireModes::NONE,
        );
    }
    let objects = &bed.reads.objects;
    let generation = objects.registry().model_generation(MODEL);
    let generation = generation.expect("the model's members");
    let listed = [Role::Prefill, Role::Decode].map(|role| {
        let lent = objects.lent(&generation, role);
        let member = |url: &str| bed.reads.objects.read_row_under(url);
        let ids = lent
            .workers
            .iter()
            .map(|worker| member(worker.url()).expect("a member of the fleet").id);
        ids.collect()
    });
    (bed, listed)
}

/// `frame` with its request's worker named by `number`.
fn naming(mut frame: proto::DecideRequest, number: u32) -> proto::DecideRequest {
    frame.named_worker = Some(number);
    frame
}

/// `frame`'s answer, handed over and decided `at` after the take: the
/// case's clock shows that instant.
async fn asked_at(bed: &mut Bed, frame: proto::DecideRequest, at: Duration) -> proto::DecideAnswer {
    assert_eq!(bed.submit_at(frame, GATEWAY, at), None);
    bed.answer().await
}

/// A pair asked under `id` with its decode later, which names its worker
/// by `number` where the case names one, and its prefill dispatched: the
/// lease's id.
async fn held_later(bed: &mut Bed, id: u8, number: Option<u32>) -> u64 {
    let frame = pair_frame(id, true);
    let frame = match number {
        Some(number) => naming(frame, number),
        None => frame,
    };
    held(bed, frame).await
}

/// A pair asked by `frame`, which states its decode later, and its prefill
/// dispatched: the lease's id.
async fn held(bed: &mut Bed, frame: proto::DecideRequest) -> u64 {
    let answer = bed.ask(frame).await;
    let lease = sides_of(&answer).first().expect("the prefill's lease").0;
    let at = bed.script.taken;
    assert!(bed
        .store
        .dispatched(GATEWAY, LeaseId(lease), sent(Side::Prefill), at));
    lease
}

/// The stock pair of two hash rings as `generation`, stated by two
/// bindings over a catalog that says its host keys a request by its own
/// binding. A prompt of eight token ids or more pairs under the first,
/// which names the ring's target source, and every other request under
/// the second, whose key names no target source.
fn rings_by_size(generation: u64) -> AppliedSpec {
    let mut document = PolicySpec::pair_presets(RING, RING).expect("presets of this build");
    document.generation = generation;
    let mut rest = document.bindings[0].clone();
    let key = rest.routing_key.as_mut().expect("the ring's key");
    key.sources.retain(|source| !source.target);
    document.bindings[0].matcher.prompt_tokens = Some(Bounds {
        min: Some(8),
        max: None,
    });
    document.bindings.push(rest);
    let catalog = StageRegistry::builtin().keying_by_binding();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    applied.expect("the document validates")
}

/// `frame` with a prompt of `tokens` token ids.
fn sized(mut frame: proto::DecideRequest, tokens: u32) -> proto::DecideRequest {
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    facts.prompt_tokens = tokens;
    frame
}

/// A pair's frame that names its two workers keeps its word of its later
/// decode. The frame's decision is held to the two workers, and its answer
/// carries the prefill side's lease alone: the decode side is filed chosen
/// with the one decode the request named, and books nothing. The same
/// frame with no later decode is issued with both sides, as any pair's is.
///
/// The prefill is dispatched and the clock passes the dispatch deadline. A
/// decision behind it ends the pair that was issued whole and never
/// dispatched, and the chosen side still stands: no deadline bounds it.
/// The decode call that names the worker is refused as one whose decode
/// never stood chosen, and moves nothing. A dispatch that names the decode
/// then books the side on the worker the request named.
#[tokio::test]
async fn a_named_pairs_later_decode_stands_chosen_past_the_dispatch_deadline() {
    let (mut bed, [prefills, decodes]) = rings_bed();
    let (prefill, decode) = (prefills[1], decodes[1]);
    let named = [(prefill.0, Some(decode.0))];
    let answer = bed.ask(naming(pair_frame(1, true), 1)).await;
    let (targets, sides) = pair_of(&answer);
    assert_eq!(targets, named, "held to the two workers");
    let later = sides[0].0;
    assert_eq!(sides, [(later, proto::Side::Prefill, 0)]);
    assert_eq!(decode_on_file(&bed, later), (LeaseState::Chosen, decode));
    assert_eq!(
        booked(&bed, [prefill, decode]),
        [1, 0],
        "chosen books nothing"
    );

    let answer = bed.ask(naming(pair_frame(2, false), 1)).await;
    let (targets, sides) = pair_of(&answer);
    assert_eq!(targets, named, "held to the two workers");
    let whole = sides[0].0;
    let both = [proto::Side::Prefill, proto::Side::Decode].map(|side| (whole, side, 0));
    assert_eq!(sides, both, "issued with both sides");
    assert_eq!(decode_on_file(&bed, whole), (LeaseState::ISSUED, decode));
    assert_eq!(booked(&bed, [prefill, decode]), [2, 1]);

    let at = bed.script.taken;
    let sent_to = |bed: &Bed, side: Side, at| {
        let store = &bed.store;
        store.dispatched(GATEWAY, LeaseId(later), sent(side), at)
    };
    assert!(sent_to(&bed, Side::Prefill, at));
    let late = DISPATCH_TTL + Duration::from_secs(1);
    bed.script.steps.lock().push_back(Step::At(late));
    let behind = asked_at(&mut bed, pair_frame(3, false), late).await;
    assert!(matches!(outcome(&behind), Outcome::Pick(_)), "{behind:?}");
    let on_file = bed.store.sides(GATEWAY, LeaseId(whole));
    assert_eq!(on_file, None, "abandoned whole");
    assert_eq!(decode_on_file(&bed, later), (LeaseState::Chosen, decode));

    let refused = asked_at(&mut bed, naming(call(4, later), 1), late).await;
    assert_eq!(busy(&refused), Reason::DecodeNotChosen);
    assert_eq!(decode_on_file(&bed, later), (LeaseState::Chosen, decode));
    let before = booked(&bed, [decode]);
    assert!(sent_to(&bed, Side::Decode, at + late));
    let (state, on) = decode_on_file(&bed, later);
    assert!(matches!(state, LeaseState::Dispatched { .. }), "{state:?}");
    assert_eq!(on, decode, "the decode the request named");
    assert_eq!(booked(&bed, [decode]), before.map(|held| held + 1));
}

/// A decode call that names its worker is refused where the decode side of
/// the binding in force at the call reads the number, and is judged by
/// nothing else: not by what the pair's first frame stated, and not by the
/// spec that decided it.
///
/// Under the pair of two hash rings a call whose frame leaves the number
/// out is decided again as any pair's decode, though its pair's first
/// frame named its worker. A call that names its worker is refused as one
/// whose decode never stood chosen, though its pair's first frame named
/// none, and its side stands chosen. Behind a spec whose decode side is no
/// ring, a call that names its worker is decided again. Behind the two
/// rings again, such a call is refused. Each refusal is counted once, at
/// its reason.
#[tokio::test]
async fn a_decode_call_that_names_its_worker_is_judged_by_the_spec_in_force_at_the_call() {
    let (mut bed, _) = rings_bed();
    let unnamed = held_later(&mut bed, 1, None).await;
    let named = held_later(&mut bed, 2, Some(0)).await;
    let third = held_later(&mut bed, 3, Some(1)).await;
    let fourth = held_later(&mut bed, 4, Some(0)).await;
    let decided = |answer: &proto::DecideAnswer, lease: u64| {
        assert!(matches!(outcome(answer), Outcome::Pick(_)), "{answer:?}");
        assert_eq!(sides_of(answer), [(lease, proto::Side::Decode, 0)]);
    };
    let chosen = |bed: &Bed, lease: u64| decode_on_file(bed, lease).0.is_chosen();

    decided(&bed.ask(call(5, named)).await, named);
    let refused = bed.ask(naming(call(6, unnamed), 0)).await;
    assert_eq!(busy(&refused), Reason::DecodeNotChosen);
    assert!(chosen(&bed, unnamed), "the side stands chosen");

    let turning = pair_spec(RING, "round_robin", 2);
    bed.store.apply(turning).expect("a later generation");
    decided(&bed.ask(naming(call(7, third), 1)).await, third);

    let rings = pair_spec(RING, RING, 3);
    bed.store.apply(rings).expect("a later generation");
    let refused = bed.ask(naming(call(8, fourth), 0)).await;
    assert_eq!(busy(&refused), Reason::DecodeNotChosen);
    assert!(chosen(&bed, fourth), "the side stands chosen");
    let counted = bed.counts.busy[Reason::DecodeNotChosen as usize].load(Ordering::Relaxed);
    assert_eq!(counted, 2, "each refusal at its reason");
}

/// Under a spec whose pair bindings ask a fact of the request, a frame's
/// number is read off the binding the frame's own facts find, at a pair's
/// first frame and at a decode call alike. A long prompt's binding names
/// the target source, and a short prompt's names none.
///
/// A long prompt's frame that names its worker is held to the two workers
/// at its number, and a number past them sheds it. A short prompt's frame
/// names nobody: with a number past the workers it is answered a pick.
///
/// A decode call is a request of its own. One whose frame states a long
/// prompt and the number is refused as one whose decode never stood
/// chosen, and its side stands chosen. One whose frame states a short
/// prompt is decided again, though it states the number and its pair's
/// first frame named its worker: the binding its own facts find names no
/// target source. One that leaves the number out is decided again, as
/// under any spec.
#[tokio::test]
async fn a_frames_number_is_read_off_the_binding_its_own_facts_find() {
    let (mut bed, [prefills, decodes]) = rings_bed();
    let by_size = rings_by_size(2);
    bed.store.apply(by_size).expect("a later generation");
    let long = |id: u8, later: bool, number: u32| {
        let frame = sized(pair_frame(id, later), 8);
        naming(frame, number)
    };

    let answer = bed.ask(long(1, false, 1)).await;
    let (targets, _) = pair_of(&answer);
    let named = [(prefills[1].0, Some(decodes[1].0))];
    assert_eq!(targets, named, "held to the two workers");
    let past = bed.ask(long(2, false, 7)).await;
    assert!(!matches!(outcome(&past), Outcome::Pick(_)), "{past:?}");
    let short = bed.ask(naming(pair_frame(3, false), 7)).await;
    assert!(matches!(outcome(&short), Outcome::Pick(_)), "{short:?}");

    let first = held(&mut bed, long(4, true, 0)).await;
    let second = held(&mut bed, long(5, true, 1)).await;
    let third = held(&mut bed, long(6, true, 0)).await;
    let decided = |answer: &proto::DecideAnswer, lease: u64| {
        assert!(matches!(outcome(answer), Outcome::Pick(_)), "{answer:?}");
        assert_eq!(sides_of(answer), [(lease, proto::Side::Decode, 0)]);
    };
    let refused = bed.ask(naming(sized(call(7, first), 8), 0)).await;
    assert_eq!(busy(&refused), Reason::DecodeNotChosen);
    let on_file = decode_on_file(&bed, first).0;
    assert!(on_file.is_chosen(), "the side stands chosen");
    decided(&bed.ask(naming(call(8, second), 1)).await, second);
    decided(&bed.ask(sized(call(9, third), 8)).await, third);
}

/// The plain hash ring and the rotation as `generation`, under the names
/// `ring` and `turns`, over the catalog a stock controller serves. The
/// stock pair's binding names the ring's target source, runs `own` on both
/// sides and lets a request name its profile. Where `by_size`, that binding
/// takes a prompt of eight token ids or more, and a second one, locked,
/// whose key names no target source, takes every other request.
fn rings_allowed(own: &str, by_size: bool, generation: u64) -> AppliedSpec {
    let mut document = PolicySpec::pair_presets(RING, RING).expect("presets of this build");
    document.generation = generation;
    document.profiles.clear();
    for (name, preset) in [("ring", RING), ("turns", "round_robin")] {
        let mut stock = PolicySpec::preset(preset).expect("a preset of this build");
        let profile = stock.profiles.remove(preset).expect("the preset's profile");
        document.profiles.insert(name.to_owned(), profile);
    }
    let sides = ["prefill", "decode"].map(|side| (side.to_owned(), own.to_owned()));
    document.bindings[0].profile = Some(ProfileNames::Sides(sides.into()));
    if by_size {
        let mut rest = document.bindings[0].clone();
        let key = rest.routing_key.as_mut().expect("the ring's key");
        key.sources.retain(|source| !source.target);
        document.bindings[0].matcher.prompt_tokens = Some(Bounds {
            min: Some(8),
            max: None,
        });
        document.bindings.push(rest);
    }
    document.bindings[0].profile_override = Override::Allowed;
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    applied.expect("the document validates")
}

/// `frame` with its request's profile named `name`.
fn named_to(mut frame: proto::DecideRequest, name: &str) -> proto::DecideRequest {
    frame.named_profile = name.as_bytes().to_vec();
    frame
}

/// `frame` under a session key that hashes to `key`: the routing value a
/// hash ring places it by.
fn keyed_by(mut frame: proto::DecideRequest, key: u64) -> proto::DecideRequest {
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    facts.session_key = Some(proto::Identity {
        form: Some(proto::identity::Form::Hash(key)),
    });
    frame
}

/// The reason `answer` is `Busy` under, and `None` for a decision.
fn refusal(answer: &proto::DecideAnswer) -> Option<Reason> {
    match &answer.answer {
        Some(Answer::Busy(busy)) => Some(busy.reason()),
        _ => None,
    }
}

/// A decode call that names a profile is judged under that profile, as its
/// pair's first frame was decided under it: under a spec that matches by
/// the model alone, and under one whose pair bindings ask a prompt's size.
///
/// The binding's own profile takes turns and reads no number. A pair that
/// names the plain hash ring and its worker is held to the two workers at
/// its number, and its decode side is filed chosen on the decode it named:
/// here a decode its routing value does not own. Its decode call states
/// the name and the number again. It is refused as one whose decode never
/// stood chosen, and the side stands on that decode: a call decided again
/// would move it to the routing value's owner. A call that names no
/// profile goes by the binding's own, and is decided again.
///
/// Under a binding whose own profile is the ring, a call that names the
/// rotation is decided again: the profile that decides it reads no number.
/// One that names no profile is refused, as under any spec of two rings.
#[tokio::test]
async fn a_decode_call_that_names_a_profile_is_judged_under_that_profile() {
    for by_size in [false, true] {
        let (mut bed, [_, decodes]) = rings_bed();
        let turns = rings_allowed("turns", by_size, 2);
        bed.store.apply(turns).expect("a later generation");
        // The case's frames, each under an id of its own: a long prompt
        // under one routing value, a pair's first frame or the decode call
        // of `lease`.
        let mut asked = 0_u8;
        let mut pair = |later: bool, lease: Option<u64>| {
            asked += 1;
            let frame = match lease {
                Some(lease) => call(asked, lease),
                None => pair_frame(asked, later),
            };
            keyed_by(sized(frame, 8), 17)
        };
        // The decode the routing value owns under the ring, and the number
        // of one it does not own.
        let owned = bed.ask(named_to(pair(false, None), "ring")).await;
        let owner = pair_of(&owned).0[0].1.expect("a pair's decode");
        let number = decodes.iter().position(|decode| decode.0 != owner);
        let number = number.expect("a decode the value does not own");
        let off = (LeaseState::Chosen, decodes[number]);
        let number = u32::try_from(number).expect("a small number");

        let first = named_to(naming(pair(true, None), number), "ring");
        let ringed = held(&mut bed, first).await;
        assert_eq!(decode_on_file(&bed, ringed), off, "held to its number");
        let again = named_to(naming(pair(false, Some(ringed)), number), "ring");
        let ring_call = bed.ask(again).await;
        let own = held(&mut bed, naming(pair(true, None), number)).await;
        let own_call = bed.ask(naming(pair(false, Some(own)), number)).await;

        let rings = rings_allowed("ring", by_size, 3);
        bed.store.apply(rings).expect("a later generation");
        let first = named_to(naming(pair(true, None), number), "turns");
        let turned = held(&mut bed, first).await;
        let again = named_to(naming(pair(false, Some(turned)), number), "turns");
        let turned_call = bed.ask(again).await;
        let own_ring = held(&mut bed, naming(pair(true, None), number)).await;
        let own_ring_call = bed.ask(naming(pair(false, Some(own_ring)), number)).await;

        let refused = Some(Reason::DecodeNotChosen);
        let said = [&ring_call, &own_call, &turned_call, &own_ring_call].map(refusal);
        assert_eq!(said, [refused, None, None, refused], "by size: {by_size}");
        assert_eq!(decode_on_file(&bed, ringed), off, "the side stands");
        for (answer, lease) in [(&own_call, own), (&turned_call, turned)] {
            assert!(matches!(outcome(answer), Outcome::Pick(_)), "{answer:?}");
            assert_eq!(sides_of(answer), [(lease, proto::Side::Decode, 0)]);
        }
    }
}
