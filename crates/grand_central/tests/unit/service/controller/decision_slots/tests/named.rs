//! The decode profile in force at call time determines whether the call's own number matters.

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

/// The plain hash ring reads the worker number.
const RING: &str = "consistent_hashing";

/// A ring on either side adds its target source to the view.
fn pair_spec(prefill: &str, decode: &str, generation: u64) -> AppliedSpec {
    let mut document = PolicySpec::pair_presets(prefill, decode).expect("presets of this build");
    document.generation = generation;
    applied(&document)
}

/// Worker numbers index each role's list in the order the holder lends it.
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

fn naming(mut frame: proto::DecideRequest, number: u32) -> proto::DecideRequest {
    frame.named_worker = Some(number);
    frame
}

/// The caller sets the scripted clock to `at`, the receipt offset from the election take.
async fn asked_at(bed: &mut Bed, frame: proto::DecideRequest, at: Duration) -> proto::DecideAnswer {
    assert_eq!(bed.submit_at(frame, GATEWAY, at), None);
    bed.answer().await
}

async fn held_later(bed: &mut Bed, id: u8, number: Option<u32>) -> u64 {
    let frame = pair_frame(id, true);
    let frame = match number {
        Some(number) => naming(frame, number),
        None => frame,
    };
    held(bed, frame).await
}

/// Pass a frame with deferred decode. Returns its lease ID after prefill dispatch.
async fn held(bed: &mut Bed, frame: proto::DecideRequest) -> u64 {
    let answer = bed.ask(frame).await;
    let lease = sides_of(&answer).first().expect("the prefill's lease").0;
    let at = bed.script.taken;
    assert!(bed
        .store
        .dispatched(GATEWAY, LeaseId(lease), sent(Side::Prefill), at));
    lease
}

/// The host keys by binding. Prompts of eight or more tokens use the first binding.
fn rings_by_size(generation: u64) -> AppliedSpec {
    let mut document = PolicySpec::pair_presets(RING, RING).expect("presets of this build");
    document.generation = generation;
    let rest = document.bindings[0].clone();
    document.bindings[0].matcher.prompt_tokens = Some(Bounds {
        min: Some(8),
        max: None,
    });
    document.bindings.push(rest);
    let catalog = StageRegistry::builtin().keying_by_binding();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    applied.expect("the document validates")
}

fn sized(mut frame: proto::DecideRequest, tokens: u32) -> proto::DecideRequest {
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    facts.prompt_tokens = tokens;
    frame
}

/// After prefill dispatch, the named decode has no dispatch deadline while chosen.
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

/// The ring refuses a numbered call and leaves the side chosen. Round robin ignores the number.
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

/// An out-of-range number sheds this pair. Either binding can decide an unnumbered decode again.
#[tokio::test]
async fn a_pairs_first_frame_and_its_decode_call_each_state_their_own_number() {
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
    let short = bed.ask(pair_frame(3, false)).await;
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
    decided(&bed.ask(call(8, second)).await, second);
    decided(&bed.ask(sized(call(9, third), 8)).await, third);
}

/// The ring preset supplies the view's target source. Both sides default to `own`.
/// The first binding allows overrides. With `by_size`, prompts below eight tokens
/// use a second binding that locks the profile.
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
        let rest = document.bindings[0].clone();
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

fn named_to(mut frame: proto::DecideRequest, name: &str) -> proto::DecideRequest {
    frame.named_profile = name.as_bytes().to_vec();
    frame
}

/// `key` is the ring's routing value.
fn keyed_by(mut frame: proto::DecideRequest, key: u64) -> proto::DecideRequest {
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    facts.session_key = Some(proto::Identity {
        form: Some(proto::identity::Form::Hash(key)),
    });
    frame
}

fn refusal(answer: &proto::DecideAnswer) -> Option<Reason> {
    match &answer.answer {
        Some(Answer::Busy(busy)) => Some(busy.reason()),
        _ => None,
    }
}

/// A permitted override controls whether the decode call reads the number.
#[tokio::test]
async fn a_decode_call_that_names_a_profile_is_judged_under_that_profile() {
    for by_size in [false, true] {
        let (mut bed, [_, decodes]) = rings_bed();
        let turns = rings_allowed("turns", by_size, 2);
        bed.store.apply(turns).expect("a later generation");
        let mut asked = 0_u8;
        let mut pair = |later: bool, lease: Option<u64>| {
            asked += 1;
            let frame = match lease {
                Some(lease) => call(asked, lease),
                None => pair_frame(asked, later),
            };
            keyed_by(sized(frame, 8), 17)
        };
        // Choose a non-owner so a second ring decision would visibly move the decode.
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
