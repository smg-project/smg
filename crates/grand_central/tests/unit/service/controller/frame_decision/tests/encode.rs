//! The cases of an encode request's frame: its ask [`decide_encode`] as a
//! deciding thread asks it, over the three lists the store's holder lends
//! for its model, and the two that file its pick ask [`issue_pair`] behind
//! it.

use std::{
    collections::BTreeSet,
    sync::{atomic::Ordering, Arc},
    time::{Duration, Instant},
};

use smg_worker::load::state::LoadSnapshot;

use super::{
    a_frame_under_the_second_files_watch, file, holder, leased_call,
    leaving::inside_removal,
    pair::{shadow_kinds, shadow_kinds_of},
    pairs_of, shed_of, staged, stock_pair_plan, taken_at, ByReports, Checked, FrameBuffers, Part,
    GATEWAY, OTHER,
};
use crate::{
    document::spec::{AppliedSpec, Bounds, PolicySpec},
    engine::{
        decision::{Decision, ShedReason, Targets, SUBSET_HINT, WIRES},
        decision_slot::DecisionSlot,
        framework::{Picker, TieBand},
        view::{Candidate, RequestFacts, Role, WireModes, WorkerId},
        DemandFacts,
    },
    service::{
        controller::{
            decision_slots::tests::encode::{
                encode_plan, encode_plan_in, frame_of, member_of, member_stating, Stated, ENCODED,
                PUSHING,
            },
            frame_decision::{decide_encode, issue_pair},
            wire, Controller,
        },
        proto,
    },
    stages::{lifecycle::Lifecycle, pickers::target_of, registry::StageRegistry},
    store::{GatewayId, LeaseState, LookOutcome, MemoryStore},
    tracking::lease::{Dispatch, LeaseId, Side},
    worker_host::{Members, Objects},
};

mod admitted;
mod canary;
mod labelled;
mod sessions;

/// [`member_of`] for [`ENCODED`].
fn member(
    store: &MemoryStore,
    objects: &Objects<Members>,
    name: &str,
    role: Role,
    stated: Stated,
) -> WorkerId {
    member_of(store, objects, ENCODED, name, role, stated)
}

/// A store under the encode plan.
fn encode_store() -> Arc<MemoryStore> {
    let store = Arc::new(MemoryStore::new());
    store.apply(encode_plan()).expect("above the unbound start");
    store
}

/// [`frame_of`] for [`ENCODED`], from a gateway that states no wires and no
/// hint.
fn encode_frame(n: u8, keys: u64) -> proto::DecideRequest {
    frame_of(ENCODED, n, keys, WireModes::NONE, None)
}

/// One encode request's decision on `frames`, a deciding thread's buffers,
/// and where its answer says its items go (`DecideAnswer.encode`): what
/// the thread asks for `frame` as `gateway`'s at `now`. The load monitor
/// published nothing: the request reads no report.
fn decided_on(
    frames: &mut FrameBuffers,
    store: &MemoryStore,
    objects: &Objects<Members>,
    frame: proto::DecideRequest,
    (gateway, now): (GatewayId, Instant),
) -> (Decision, Option<proto::EncodePlaced>) {
    let request = Checked::new(frame).expect("a frame the record holds");
    assert!(request.carries_items(), "an encode request's frame");
    let own = Part::default();
    let loads = Arc::new(LoadSnapshot::default());
    let decision = {
        let taken = taken_at(&request, gateway, (now, now), None);
        let decided = store
            .deciding(|world| decide_encode(store, world, objects, &taken, frames, &loads, &own));
        decided.expect("the engine decides").0
    };
    let (id, placed) = frames.answered(request, &decision);
    let answer = wire::decided(id, 1, &decision, None, placed);
    (decision, answer.encode)
}

/// [`decided_on`] with buffers of the frame's own.
pub(super) fn served_encode(
    store: &MemoryStore,
    objects: &Objects<Members>,
    frame: proto::DecideRequest,
    gateway: GatewayId,
    now: Instant,
) -> (Decision, Option<proto::EncodePlaced>) {
    let mut frames = FrameBuffers::default();
    decided_on(&mut frames, store, objects, frame, (gateway, now))
}

/// The encoders an answer names, by id, in the keys' order.
pub(super) fn encoders_of(placed: Option<&proto::EncodePlaced>) -> Vec<WorkerId> {
    let encoders = placed.into_iter().flat_map(|placed| &placed.encoders);
    encoders.map(|encoder| WorkerId(encoder.id)).collect()
}

/// An encode request's frame is decided for its pair and for each of its
/// items, over its model's three lists. The pick names the prefill with its
/// decode, and the answer names each key's encoder beside it, in the keys'
/// order, by the store's id and with no pair. An encoder that states no end
/// takes no item. A request that states the items' one key has that key
/// placed in the items' stead by a class that pushes, and the answer says
/// so.
#[test]
fn an_encode_request_is_decided_for_its_pair_and_for_each_items_encoder() {
    let store = encode_store();
    let objects = holder(&store);
    let p = member(&store, &objects, "p0", Role::Prefill, PUSHING);
    let d = member(&store, &objects, "d0", Role::Decode, PUSHING);
    let e = member(&store, &objects, "e0", Role::Encode, PUSHING);
    let unstated = Stated {
        pushes: false,
        ..PUSHING
    };
    member(&store, &objects, "e1", Role::Encode, unstated);
    let now = Instant::now();
    for n in 1..=16 {
        let frame = encode_frame(n, 2);
        let (answer, placed) = served_encode(&store, &objects, frame, GATEWAY, now);
        assert_eq!(pairs_of(&answer), [(p, d)], "frame {n}: {answer:?}");
        let placed = placed.expect("a pick of an encode request says where its items go");
        assert!(!placed.one, "frame {n}: each item on its own");
        let named = |encoder: &proto::Target| (WorkerId(encoder.id), encoder.pair.is_none());
        let encoders: Vec<_> = placed.encoders.iter().map(named).collect();
        assert_eq!(encoders, [(e, true), (e, true)], "frame {n}: a key an item");
    }
    let mut frame = encode_frame(17, 2);
    frame.encode.as_mut().expect("the case's items").one = Some(proto::Identity {
        form: Some(proto::identity::Form::Hash(99)),
    });
    let (answer, placed) = served_encode(&store, &objects, frame, GATEWAY, now);
    assert_eq!(pairs_of(&answer), [(p, d)]);
    let placed = placed.expect("a pick of an encode request says where its items go");
    assert_eq!((encoders_of(Some(&placed)), placed.one), (vec![e], true));
}

/// A request's items are taken as one where it states their one key, with
/// a form or with none: the form is only what that one placement is placed
/// by. So a one key that is stated with no form crosses a link as it is.
/// The crate's own client makes the frame. A class that pushes places the
/// key in the items' stead, with no affinity, as the engine's pass does in
/// process ([`Engine::decide_encode_pair`](crate::engine::Engine::decide_encode_pair)).
/// The client reads one encoder for the items, and that they were placed as
/// one. A host that states no one key is answered an encoder an item.
///
/// The classic router takes one encoder a prompt under a push handoff with
/// no image to fan out on, whatever the keys say. Its selection hands one
/// hash for all the items
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2680-2693`
/// on main cb9aca544), and its push plan refuses a second encoder
/// (`model_gateway/src/routers/grpc/common/stages/encode.rs:328-333`).
#[cfg(feature = "follower")]
#[test]
fn a_one_key_with_no_form_crosses_a_link_as_one_placement() {
    use crate::{
        engine::{
            decision_engine::Request,
            framework::{EncodeItems, EncodePlaced},
            view::{Constraints, Identity, Phase},
        },
        service::client::wire::{encode_request, placed},
    };
    let store = encode_store();
    let objects = holder(&store);
    let p = member(&store, &objects, "p0", Role::Prefill, PUSHING);
    let d = member(&store, &objects, "d0", Role::Decode, PUSHING);
    let e0 = member(&store, &objects, "e0", Role::Encode, PUSHING);
    let e1 = member(&store, &objects, "e1", Role::Encode, PUSHING);
    let now = Instant::now();
    let keys = [11, 12, 13].map(Identity::hashed);
    let each = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let formless = EncodeItems {
        one: Some(Identity::NONE),
        ..each
    };
    let hashed = EncodeItems {
        one: Some(Identity::hashed(99)),
        ..each
    };
    let mut room = EncodePlaced::new();
    // One request over the link: the frame the client makes of it, the
    // controller's decision, and the answer as the client reads it.
    let mut linked = |n: u8, items: EncodeItems<'_>| {
        let id = [n];
        let asked = Request {
            id: &id,
            facts: RequestFacts {
                model: ENCODED,
                seed: u64::from(n),
                phase: Phase::Prefill,
                budget_micros: 200_000,
                ..RequestFacts::default()
            },
            constraints: Constraints::default(),
        };
        let (frame, _) = encode_request(&asked, items);
        let (answer, told) = served_encode(&store, &objects, frame, GATEWAY, now);
        assert_eq!(pairs_of(&answer), [(p, d)], "frame {n}: {answer:?}");
        placed(told.as_ref(), &answer, &items, &mut room).expect("an answer the client reads");
        let encoders: Vec<_> = room.encoders().iter().map(|encoder| encoder.id).collect();
        assert!(encoders.iter().all(|id| [e0, e1].contains(id)), "frame {n}");
        (encoders.len(), room.one())
    };
    for n in 1..=16 {
        assert_eq!(linked(n, formless), (1, true), "frame {n}: no form");
        assert_eq!(linked(n, hashed), (1, true), "frame {n}: a hash");
        assert_eq!(linked(n, each), (3, false), "frame {n}: no one key");
    }
}

/// The field's presence marks an encode request, with a key or with none.
/// One with no key is decided as its pair and takes no encoder: its answer
/// carries the field with no encoder in it. Nothing is read of the
/// encoders for it: it is picked over a model with no encoder at all, and
/// for a gateway that dials none of the encoders there are.
#[test]
fn an_encode_request_with_no_key_is_decided_as_its_pair_and_takes_no_encoder() {
    let now = Instant::now();
    let theirs = Stated {
        only: Some(OTHER),
        ..PUSHING
    };
    for encoders in [&[][..], &[theirs][..]] {
        let store = encode_store();
        let objects = holder(&store);
        let p = member(&store, &objects, "p0", Role::Prefill, PUSHING);
        let d = member(&store, &objects, "d0", Role::Decode, PUSHING);
        for (n, &stated) in encoders.iter().enumerate() {
            member(&store, &objects, &format!("e{n}"), Role::Encode, stated);
        }
        let frame = encode_frame(1, 0);
        let (answer, placed) = served_encode(&store, &objects, frame, GATEWAY, now);
        assert_eq!(pairs_of(&answer), [(p, d)], "{} encoders", encoders.len());
        let none = proto::EncodePlaced {
            encoders: Vec::new(),
            one: false,
        };
        assert_eq!(placed, Some(none), "{} encoders", encoders.len());
    }
}

/// A request with a key takes its encoders by their own list's places and
/// vetoes, as each side of its pair takes its own. Another gateway alone
/// dials one encoder and the asking gateway vetoes another: every item of
/// the asking gateway's goes to the one encoder left. The other gateway
/// dials all three and vetoes none: its items go to each of them.
#[test]
fn an_encode_request_takes_its_encoders_by_their_own_places_and_vetoes() {
    let store = encode_store();
    let objects = holder(&store);
    let p = member(&store, &objects, "p0", Role::Prefill, PUSHING);
    let d = member(&store, &objects, "d0", Role::Decode, PUSHING);
    let theirs = Stated {
        only: Some(OTHER),
        ..PUSHING
    };
    let encoders = [
        member(&store, &objects, "e0", Role::Encode, PUSHING),
        member(&store, &objects, "e1", Role::Encode, theirs),
        member(&store, &objects, "e2", Role::Encode, PUSHING),
    ];
    let now = Instant::now();
    store.gateway_veto(GATEWAY, encoders[2], Some(now + Duration::from_secs(60)));
    let named = |gateway: GatewayId| -> BTreeSet<WorkerId> {
        let mut named = BTreeSet::new();
        for n in 1..=64 {
            let frame = encode_frame(n, 2);
            let (answer, placed) = served_encode(&store, &objects, frame, gateway, now);
            assert_eq!(pairs_of(&answer), [(p, d)], "frame {n}: {answer:?}");
            let placed = encoders_of(placed.as_ref());
            assert_eq!(placed.len(), 2, "frame {n}: an encoder a key");
            named.extend(placed);
        }
        named
    };
    assert_eq!(named(GATEWAY), BTreeSet::from([encoders[0]]));
    assert_eq!(named(OTHER), BTreeSet::from(encoders));
}

/// The answers of an encode request's frame come in a pair's order, and a
/// request with a key takes its encoders' list as a third list in it. A
/// list the gateway dials and can take nothing of sheds the frame under
/// that stage, the encoders' as a side's, though the gateway dials no
/// worker of another list. Else a list it dials no worker of is decided
/// over no worker, the encoders' as a side's. A model with no encoder at
/// all is the engine's to answer, under the encode side's own name. A side
/// with no worker at all is decided over no worker ahead of them all.
#[test]
fn an_encode_requests_frame_answers_its_three_lists_in_a_pairs_order() {
    let now = Instant::now();
    let (http, grpc) = (WireModes::HTTP, WireModes::GRPC);
    let both = Stated {
        wires: http.union(grpc),
        ..PUSHING
    };
    let theirs = Stated {
        only: Some(OTHER),
        ..PUSHING
    };
    // GATEWAY's answer for one key over a fleet of one prefill, `decodes`
    // and `encoders`, stating `wires` and `hint`.
    let answered = |prefill: bool, decodes: &[Stated], encoders: &[Stated], wires, hint| {
        let store = encode_store();
        let objects = holder(&store);
        if prefill {
            member(&store, &objects, "p0", Role::Prefill, both);
        }
        for (n, &stated) in decodes.iter().enumerate() {
            member(&store, &objects, &format!("d{n}"), Role::Decode, stated);
        }
        for (n, &stated) in encoders.iter().enumerate() {
            member(&store, &objects, &format!("e{n}"), Role::Encode, stated);
        }
        let frame = frame_of(ENCODED, 1, 1, wires, hint);
        let (answer, placed) = served_encode(&store, &objects, frame, GATEWAY, now);
        assert_eq!(placed.is_some(), answer.pick().is_some(), "{answer:?}");
        answer
    };
    let over_none = Some((ShedReason::NoEndpoints, "none"));
    let by_wires = Some((ShedReason::NoEndpoints, WIRES));
    let by_hint = Some((ShedReason::NoEndpoints, SUBSET_HINT));
    // Every list taken: a pick.
    let picked = answered(true, &[both], &[both], grpc, None);
    assert!(matches!(picked, Decision::Pick(_)), "{picked:?}");
    // The encoders state the HTTP wire alone and the gateway states the
    // other: the encoders' list is emptied, and the frame is shed under the
    // wires. It is too where the gateway dials no decode.
    let emptied = answered(true, &[both], &[PUSHING], grpc, None);
    assert_eq!(shed_of(&emptied), by_wires);
    let emptied = answered(true, &[theirs], &[PUSHING], grpc, None);
    assert_eq!(shed_of(&emptied), by_wires, "ahead of a side not dialed");
    // A hint of 0 empties the prefills first, whatever the encoders.
    let hinted = answered(true, &[both], &[theirs], http, Some(0));
    assert_eq!(shed_of(&hinted), by_hint);
    // Encoders another gateway alone dials: over no worker, as a side.
    let undialed = answered(true, &[both], &[theirs], http, None);
    assert_eq!(shed_of(&undialed), over_none);
    let undialed = answered(true, &[theirs], &[both], http, None);
    assert_eq!(shed_of(&undialed), over_none, "a side not dialed");
    // No encoder at all: the engine's own answer, under the encode side.
    let none = answered(true, &[both], &[], http, None);
    assert_eq!(shed_of(&none), Some((ShedReason::NoEndpoints, "encoders")));
    // A side with no worker at all: over no worker, though the gateway's
    // wires take every encoder.
    for (prefill, decodes) in [(true, &[][..]), (false, &[both][..])] {
        let lone = answered(prefill, decodes, &[PUSHING], grpc, None);
        assert_eq!(shed_of(&lone), over_none, "a prefill: {prefill}");
    }
}

/// An encode request's pick is filed as its pair's: a lease a side under
/// one id, on the pick's prefill and on its decode, and none for an
/// encoder. Each side's worker is booked, and the items' encoder is not. A
/// frame that states the later decode files its decode side chosen, as a
/// pair's frame does.
#[test]
fn an_encode_requests_pick_is_filed_its_pairs_leases_and_none_for_an_encoder() {
    let store = encode_store();
    let objects = holder(&store);
    let p = member(&store, &objects, "p0", Role::Prefill, PUSHING);
    let d = member(&store, &objects, "d0", Role::Decode, PUSHING);
    let e = member(&store, &objects, "e0", Role::Encode, PUSHING);
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let leased = |n: u8, later: bool| {
        let mut frame = encode_frame(n, 1);
        frame.decode_later = later;
        let request = Checked::new(frame).expect("a frame the record holds");
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        let (decision, filed) = {
            let taken = taken_at(&request, GATEWAY, (now, now), None);
            store.deciding(|world| {
                let decided =
                    decide_encode(&store, world, &objects, &taken, &mut frames, &loads, &own);
                let (decision, booked) = decided.expect("the engine decides");
                let filed = issue_pair(&store, world, &taken, 1, &decision, booked);
                (decision, filed.expect("the store's own term"))
            })
        };
        let (id, placed) = frames.answered(request, &decision);
        let answer = wire::decided(id, 1, &decision, None, placed);
        assert_eq!(encoders_of(answer.encode.as_ref()), [e], "frame {n}");
        filed.expect("a pick")
    };
    // What the leases on file book on each worker, as its object counts it.
    let booked = || {
        [p, d, e].map(|id| {
            let row = objects.read_row(id).expect("the row");
            let object = objects.registry().get_by_url(&row.facts.key);
            object.expect("its object").load()
        })
    };
    let (prefill, decode) = leased(1, false);
    let decode = decode.expect("issued with its prefill");
    assert_eq!((prefill.side, prefill.booked), (Side::Prefill, p));
    assert_eq!((decode.side, decode.booked), (Side::Decode, d));
    assert_eq!(prefill.id, decode.id, "one id for the pair");
    assert_eq!(booked(), [1, 1, 0], "no lease books an encoder");
    assert_eq!(store.live(GATEWAY), 1, "one lease on file");

    let (prefill, decode) = leased(2, true);
    assert_eq!(decode, None, "the decode comes later");
    let sides = MemoryStore::sides(&store, GATEWAY, prefill.id).expect("on file");
    let chosen = sides.decode.map(|side| (side.state, side.target));
    assert_eq!(chosen, Some((LeaseState::Chosen, d)));
    assert_eq!(booked(), [2, 1, 0], "a chosen side books nothing");
}

/// The encode plan's document of this build's own stages as generation 1,
/// with a twin of the pair's profiles named as each side's shadow.
fn shadowed_encode_plan() -> AppliedSpec {
    staged(&shadowed_encode_document(), &StageRegistry::builtin())
}

/// [`shadowed_encode_plan`], its `epd` binding stated twice. A prompt of
/// `long` token ids or more is decided under the first binding, and a
/// prompt within `rest` under the second: with no bounds, every other
/// request. `named` says which of the two names its sides' shadows, the
/// first then the second.
fn shadowed_encode_by_size(named: [bool; 2], long: u32, rest: Option<Bounds<u32>>) -> AppliedSpec {
    let mut document = shadowed_encode_document();
    let mut first = document.bindings[0].clone();
    first.matcher.prompt_tokens = Some(Bounds {
        min: Some(long),
        max: None,
    });
    document.bindings[0].matcher.prompt_tokens = rest;
    document.bindings.insert(0, first);
    for (binding, named) in document.bindings.iter_mut().zip(named) {
        if !named {
            binding.shadow = None;
        }
    }
    staged(&document, &StageRegistry::builtin())
}

/// The document of [`shadowed_encode_plan`].
fn shadowed_encode_document() -> PolicySpec {
    let document = r#"{
      "apiVersion": "smg.policy/v1",
      "generation": 1,
      "profiles": {
        "encoders": { "filter": ["healthy"], "pick": "random" },
        "prefills": { "filter": ["healthy"], "pick": "random" },
        "decodes": { "filter": ["healthy"], "pick": "random" },
        "next": { "filter": ["healthy"], "pick": "random" }
      },
      "bindings": [
        { "plan": "epd",
          "profiles": { "encode": "encoders", "prefill": "prefills", "decode": "decodes" },
          "shadow": { "prefill": "next", "decode": "next" } }
      ]
    }"#;
    serde_json::from_str(document).expect("a document of this build")
}

/// An encode request's frame decided under a document whose `epd` binding
/// names a shadow for each side of the pair has each side decided once
/// more by it, right behind the engine's pass. What the two said is counted
/// where a pair's two words are: behind a filing that stands, each word
/// under its side, and behind a shed, which files none. The decision alone
/// counts nothing, and neither does a decision whose filing the store
/// refuses.
///
/// Over one worker a side each shadow agrees with its live side. Beside a
/// request its pair's profiles shed no side is asked, and each is said as
/// skipped.
#[test]
fn a_served_encode_requests_side_shadows_are_counted_behind_its_filing_and_a_shed() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(shadowed_encode_plan())
        .expect("above the unbound start");
    let p = member(&store, &objects, "p0", Role::Prefill, PUSHING);
    let d = member(&store, &objects, "d0", Role::Decode, PUSHING);
    member(&store, &objects, "e0", Role::Encode, PUSHING);
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    // One frame with an item decided, and its answer filed under `term`
    // where the case states one.
    let filed = |n: u8, term: Option<u64>| {
        let request = Checked::new(encode_frame(n, 1)).expect("a frame the record holds");
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        let taken = taken_at(&request, GATEWAY, (now, now), None);
        store.deciding(|world| {
            let decided = decide_encode(&store, world, &objects, &taken, &mut frames, &loads, &own);
            let (decision, booked) = decided.expect("the engine decides");
            let filed = term.map(|term| issue_pair(&store, world, &taken, term, &decision, booked));
            (decision, filed)
        })
    };
    // The decision alone: its words wait for a filing.
    let (alone, _) = filed(1, None);
    assert_eq!(pairs_of(&alone), [(p, d)]);
    assert_eq!(shadow_kinds(&store), [[0; 4]; 3]);
    // The store stands under term 1 and refuses a filing under another.
    let (_, refused) = filed(2, Some(2));
    assert!(matches!(refused, Some(Err(_))), "{refused:?}");
    assert_eq!(shadow_kinds(&store), [[0; 4]; 3]);
    // A filing that stands counts each side's word once.
    let (_, stood) = filed(3, Some(1));
    assert!(matches!(stood, Some(Ok(Some(_)))), "{stood:?}");
    assert_eq!(shadow_kinds(&store), [[1, 0, 0, 0], [1, 0, 0, 0], [0; 4]]);
    // The gateway vetoes the one decode, and the pair's profiles shed.
    store.gateway_veto(GATEWAY, d, Some(now + Duration::from_secs(60)));
    let (shed, none) = filed(4, Some(1));
    assert!(matches!(shed, Decision::Shed(_)), "{shed:?}");
    assert!(matches!(none, Some(Ok(None))), "{none:?}");
    assert_eq!(shadow_kinds(&store), [[1, 0, 0, 1], [1, 0, 0, 1], [0; 4]]);
}

/// A decode call behind an encode request is a pair's decode call. Under a
/// binding that names a shadow for each side, the request's first decision
/// asks each side's shadow, and its filing counts the two. Its decode call
/// asks the decode side's shadow beside the decode decided again, and the
/// side's issue counts that word apart.
#[test]
fn a_decode_call_behind_an_encode_request_counts_its_decode_shadow() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(shadowed_encode_plan())
        .expect("above the unbound start");
    let p = member(&store, &objects, "p0", Role::Prefill, PUSHING);
    let d = member(&store, &objects, "d0", Role::Decode, PUSHING);
    member(&store, &objects, "e0", Role::Encode, PUSHING);
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    // The request's frame states the later decode: its decode side is
    // filed chosen.
    let mut frame = encode_frame(1, 1);
    frame.decode_later = true;
    let request = Checked::new(frame).expect("a frame the record holds");
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let filed = store.deciding(|world| {
        let decided = decide_encode(&store, world, &objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        issue_pair(&store, world, &taken, 1, &decision, booked)
    });
    let (prefill, _) = filed.expect("the store's own term").expect("a pick");
    let first = [[1, 0, 0, 0], [1, 0, 0, 0], [0; 4]];
    assert_eq!(shadow_kinds(&store), first, "the first decision");
    let sent = Dispatch {
        side: Side::Prefill,
        target_index: 0,
        since_decision_micros: 0,
    };
    assert!(MemoryStore::dispatched(
        &store, GATEWAY, prefill.id, sent, now
    ));
    // The call's frame carries no item and names the request's lease.
    let mut call = encode_frame(2, 0);
    (call.encode, call.decode_of) = (None, Some(prefill.id.0));
    let (again, issued) = leased_call(&store, &objects, call, now);
    assert_eq!(pairs_of(&again), [(p, d)]);
    assert!(issued.is_some(), "a pick's issue");
    assert_eq!(shadow_kinds(&store), [[1, 0, 0, 0]; 3]);
}

/// Under a document whose `epd` bindings ask a fact of the request, a
/// served encode request's sides ask the shadows of the binding its frame
/// takes, and its decode call's decode asks the shadow of the binding the
/// call's own frame takes, as under a host's own process. A frame of the
/// binding that names no shadow asks none. Where no binding takes a call's
/// frame, the call runs under the first of them and asks that one's
/// shadow. Every count stands under the place of the binding that names
/// the shadows, whichever of the two that is. Over one worker a side each
/// shadow agrees with its live side.
#[test]
fn a_served_encode_request_beside_a_match_asks_the_shadows_of_its_frames_binding() {
    const LONG: u32 = 2_048;
    // The second binding takes the short prompts alone: a prompt of a
    // size between the two is no binding's.
    let short = Bounds {
        min: None,
        max: Some(99),
    };
    for (named, at, [own, other]) in [
        ([true, false], 0, [LONG, 16]),
        ([false, true], 1, [16, LONG]),
    ] {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        let spec = shadowed_encode_by_size(named, LONG, Some(short.clone()));
        store.apply(spec).expect("above the unbound start");
        member(&store, &objects, "p0", Role::Prefill, PUSHING);
        member(&store, &objects, "d0", Role::Decode, PUSHING);
        member(&store, &objects, "e0", Role::Encode, PUSHING);
        MemoryStore::set_term(&store, 1);
        let now = Instant::now();
        // The `n`th request's lease: its frame states one item and
        // `tokens`, and asks for its decode later. Its prefill is
        // dispatched.
        let request = |n: u8, tokens: u32| {
            let mut frame = encode_frame(n, 1);
            frame.decode_later = true;
            let facts = frame.facts.as_mut().expect("the case's frame has facts");
            facts.prompt_tokens = tokens;
            let checked = Checked::new(frame).expect("a frame the record holds");
            let (mut frames, own) = (FrameBuffers::default(), Part::default());
            let loads = Arc::new(LoadSnapshot::default());
            let taken = taken_at(&checked, GATEWAY, (now, now), None);
            let filed = store.deciding(|world| {
                let decided =
                    decide_encode(&store, world, &objects, &taken, &mut frames, &loads, &own);
                let (decision, booked) = decided.expect("the engine decides");
                issue_pair(&store, world, &taken, 1, &decision, booked)
            });
            let (prefill, _) = filed.expect("the store's own term").expect("a pick");
            let sent = Dispatch {
                side: Side::Prefill,
                target_index: 0,
                since_decision_micros: 0,
            };
            assert!(MemoryStore::dispatched(
                &store, GATEWAY, prefill.id, sent, now
            ));
            prefill.id
        };
        // One call of `lease`: its own frame carries no item and states
        // `tokens`.
        let call = |n: u8, lease: LeaseId, tokens: u32| {
            let mut frame = encode_frame(n, 0);
            (frame.encode, frame.decode_of) = (None, Some(lease.0));
            let facts = frame.facts.as_mut().expect("the case's frame has facts");
            facts.prompt_tokens = tokens;
            let (_, issued) = leased_call(&store, &objects, frame, now);
            assert!(issued.is_some(), "{named:?}: a pick's issue");
        };
        let kinds = || shadow_kinds_of(&store, at);
        let agreed = |n: u64| [n, 0, 0, 0];

        // A request of the other binding asks none, and one of the
        // binding that names the shadows asks each side's.
        let plain = request(1, other);
        assert_eq!(kinds(), [[0; 4]; 3], "{named:?}");
        let shadowed = request(2, own);
        assert_eq!(kinds(), [agreed(1), agreed(1), [0; 4]], "{named:?}");
        // A call asks by its own frame, whichever binding its request's
        // first decision ran under.
        call(3, plain, own);
        assert_eq!(kinds()[2], agreed(1), "{named:?}");
        call(4, shadowed, other);
        assert_eq!(kinds()[2], agreed(1), "{named:?}: the other binding's");
        // No binding takes the call's frame: it runs under the first.
        let third = request(5, own);
        call(6, third, 1_000);
        let first = u64::from(named[0]);
        let counted = [agreed(2), agreed(2), agreed(1 + first)];
        assert_eq!(kinds(), counted, "{named:?}");
    }
}

/// A frame with items is never decided without them. Under a plan with no
/// encode side the engine declines it by its binding: a pair's plan does
/// not decide it as a plain pair, and a single profile does not decide it
/// alone. No item is placed.
#[test]
fn a_frame_with_items_under_a_plan_with_no_encode_side_is_declined_by_its_binding() {
    let now = Instant::now();
    let single = {
        let document = PolicySpec::preset("random").expect("a preset of this build");
        staged(&document, &StageRegistry::builtin())
    };
    for (plan, spec) in [("pd-pair", stock_pair_plan()), ("single", single)] {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        store.apply(spec).expect("above the unbound start");
        member(&store, &objects, "p0", Role::Prefill, PUSHING);
        member(&store, &objects, "d0", Role::Decode, PUSHING);
        member(&store, &objects, "e0", Role::Encode, PUSHING);
        for keys in [0, 1] {
            let frame = encode_frame(1, keys);
            let (answer, placed) = served_encode(&store, &objects, frame, GATEWAY, now);
            let declined = Some((ShedReason::PolicyDeclined, "binding"));
            assert_eq!(shed_of(&answer), declined, "{plan}, {keys} keys");
            assert_eq!(placed, None, "{plan}, {keys} keys");
        }
    }
}

/// A picker that leaves the placement to an assignment runs on the pair's
/// two sides of the encode plan, where the binding names no sessions rule.
/// It does so in a controller, whose catalog says its leases are on file.
/// Each side then takes the worker that holds the fewest requests, by those
/// leases, and an item goes to its encoder beside the pair. A sessions rule
/// that tells its stages runs under that plan in such a build too, each
/// side by its own session.
///
/// The gateway's manual policy always keeps its table, so it has no twin of
/// a binding with no rule. Its nearest answer is for a request that states
/// no key, placed by the assignment mode: `select_new_worker`
/// (`model_gateway/src/policies/manual.rs`). Under `MinLoad` and `Delegate`
/// that is the least loaded worker, as in this case. Under `Random`, the
/// mode's default, it is a random one.
#[test]
fn a_picker_by_assignment_places_an_encode_requests_pair_under_no_rule() {
    let catalog = StageRegistry::builtin();
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let plan = encode_plan_in(&catalog, 1, ["random", "manual", "manual"]);
    store.apply(plan).expect("above the unbound start");
    let members = |role: Role, named: [&str; 3]| {
        named.map(|name| member(&store, &objects, name, role, PUSHING))
    };
    let prefills = members(Role::Prefill, ["p0", "p1", "p2"]);
    let decodes = members(Role::Decode, ["d0", "d1", "d2"]);
    let e = member(&store, &objects, "e0", Role::Encode, PUSHING);
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    // The second prefill and the third decode hold no lease.
    let held = [prefills[0], prefills[0], prefills[2]];
    let held = held.into_iter().chain([decodes[0], decodes[1], decodes[1]]);
    for (target, id) in held.zip(1..) {
        file(&store, id, target, now);
    }
    for n in 1..=4 {
        let frame = encode_frame(n, 1);
        let (answer, placed) = served_encode(&store, &objects, frame, GATEWAY, now);
        let pairs = pairs_of(&answer);
        assert_eq!(pairs.first(), Some(&(prefills[1], decodes[2])), "frame {n}");
        assert_eq!(encoders_of(placed.as_ref()), [e], "frame {n}");
    }
}

/// A picker that reads the request's key: of the candidates kept, the one
/// at the key's fingerprint over their count. An item's facts state the
/// item's own key, so two keys' encoders are told apart.
#[derive(Debug)]
struct ByKey;

impl Lifecycle for ByKey {}

impl Picker for ByKey {
    fn name(&self) -> &'static str {
        "by-key"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        _: &[f32],
        _: TieBand,
        out: &mut Targets,
    ) {
        let count = u64::try_from(kept.len()).expect("a count of candidates");
        let at = usize::try_from(facts.session_key.hash % count).expect("a place among them");
        out.push(target_of(&candidates[kept[at] as usize]));
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }
}

/// The answer names each key's encoder in the keys' order. Under a pick
/// that reads an item's key, two keys go to two encoders. Asked for both,
/// the answer names the first key's encoder first, and asked for them the
/// other way round it names that encoder last.
#[test]
fn an_answer_names_its_encoders_in_the_order_of_the_frames_keys() {
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("by-key", || Box::new(ByKey))
        .expect("a free name");
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let plan = encode_plan_in(&catalog, 1, ["by-key", "random", "random"]);
    store.apply(plan).expect("above the unbound start");
    member(&store, &objects, "p0", Role::Prefill, PUSHING);
    member(&store, &objects, "d0", Role::Decode, PUSHING);
    member(&store, &objects, "e0", Role::Encode, PUSHING);
    member(&store, &objects, "e1", Role::Encode, PUSHING);
    let now = Instant::now();
    let asked = |n, keys: &[u64]| {
        let mut frame = encode_frame(n, 0);
        let stated = frame.encode.as_mut().expect("an encode request's frame");
        stated.keys = keys
            .iter()
            .map(|&key| proto::Identity {
                form: Some(proto::identity::Form::Hash(key)),
            })
            .collect();
        let (answer, placed) = served_encode(&store, &objects, frame, GATEWAY, now);
        assert!(matches!(answer, Decision::Pick(_)), "{keys:?}: {answer:?}");
        encoders_of(placed.as_ref())
    };
    let (a, b) = (6, 7);
    let (of_a, of_b) = (asked(1, &[a])[0], asked(2, &[b])[0]);
    assert_ne!(of_a, of_b, "the two keys' encoders are told apart");
    assert_eq!(asked(3, &[a, b]), [of_a, of_b]);
    assert_eq!(asked(4, &[b, a]), [of_b, of_a]);
    assert_eq!(asked(5, &[b, a, a]), [of_b, of_a, of_a]);
}

/// A deciding thread keeps where its last encode request's items went, and
/// an answer carries no item of an earlier frame. Behind a pick with a key,
/// a frame the engine is asked nothing for places none, and a pick with no
/// key names no encoder.
#[test]
fn an_answer_carries_no_item_of_the_threads_earlier_frame() {
    let store = encode_store();
    let objects = holder(&store);
    let p = member(&store, &objects, "p0", Role::Prefill, PUSHING);
    let d = member(&store, &objects, "d0", Role::Decode, PUSHING);
    let e = member(&store, &objects, "e0", Role::Encode, PUSHING);
    let now = Instant::now();
    let mut frames = FrameBuffers::default();
    let mut asked =
        |frame, gateway| decided_on(&mut frames, &store, &objects, frame, (gateway, now));
    let (answer, placed) = asked(encode_frame(1, 2), GATEWAY);
    assert_eq!(pairs_of(&answer), [(p, d)]);
    assert_eq!(encoders_of(placed.as_ref()), [e, e]);
    // A hint of 0: shed where the gateway's places are read.
    let hinted = frame_of(ENCODED, 2, 2, WireModes::NONE, Some(0));
    let (answer, placed) = asked(hinted, GATEWAY);
    assert_eq!(
        shed_of(&answer),
        Some((ShedReason::NoEndpoints, SUBSET_HINT))
    );
    assert_eq!(placed, None);
    // No key: a pick, and no encoder of the first frame's.
    let (answer, placed) = asked(encode_frame(3, 0), GATEWAY);
    assert_eq!(pairs_of(&answer), [(p, d)]);
    assert_eq!(placed.map(|placed| placed.encoders.len()), Some(0));
}

/// An encode request any of whose three sides holds a stage that may refuse
/// by a report of leases is decided behind an apply of what waits at the
/// other files, as a pair's frame is: the encode side asks it as each side
/// of the pair does. A request whose stages refuse by none takes no turn
/// there, and the frame waits for its own file's look.
#[test]
fn an_encode_request_any_of_whose_sides_may_refuse_by_reports_applies_what_waits() {
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("by-reports", || Box::new(ByReports))
        .expect("a free name");
    let cases = [
        (["by-reports", "random", "random"], LookOutcome::Quiet),
        (["random", "by-reports", "random"], LookOutcome::Quiet),
        (["random", "random", "by-reports"], LookOutcome::Quiet),
        (["random", "random", "random"], LookOutcome::Fed),
    ];
    for (picks, waited) in cases {
        let store = Arc::new(MemoryStore::new().with_decision_slots(2));
        let objects = holder(&store);
        store
            .apply(encode_plan_in(&catalog, 1, picks))
            .expect("above the unbound start");
        let p = member(&store, &objects, "p0", Role::Prefill, PUSHING);
        member(&store, &objects, "d0", Role::Decode, PUSHING);
        member(&store, &objects, "e0", Role::Encode, PUSHING);
        MemoryStore::set_term(&store, 1);
        let mut watch = a_frame_under_the_second_files_watch(&store, p);
        // The first file's decision, its place lent.
        let _acting = DecisionSlot::new(0).enter();
        let place = store.at_work();
        let now = Instant::now();
        let request = Checked::new(encode_frame(1, 1)).expect("a frame the record holds");
        let taken = taken_at(&request, GATEWAY, (now, now), Some(&place));
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        let decided = store.deciding(|world| {
            decide_encode(&store, world, &objects, &taken, &mut frames, &loads, &own)
        });
        let (decision, _) = decided.expect("the engine decides");
        assert!(
            matches!(decision, Decision::Pick(_)),
            "{picks:?}: {decision:?}"
        );
        assert_eq!(watch.look(), waited, "{picks:?}");
    }
}

/// The encoders the asking gateway's wires take are counted in its
/// decider's part with the sides', for a request with a key. A request
/// with no key reads no encoder: it counts none, an earlier frame's
/// neither.
#[test]
fn the_encoders_a_gateways_wires_take_are_counted_for_a_request_with_a_key() {
    let store = encode_store();
    let objects = holder(&store);
    let (http, grpc) = (WireModes::HTTP, WireModes::GRPC);
    let both = Stated {
        wires: http.union(grpc),
        ..PUSHING
    };
    member(&store, &objects, "p0", Role::Prefill, both);
    member(&store, &objects, "d0", Role::Decode, both);
    member(&store, &objects, "e0", Role::Encode, PUSHING);
    let other_wire = member(&store, &objects, "e1", Role::Encode, both);
    let now = Instant::now();
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let mut counted = |n: u8, keys: u64| {
        let frame = frame_of(ENCODED, n, keys, grpc, None);
        let request = Checked::new(frame).expect("a frame the record holds");
        let decision = {
            let taken = taken_at(&request, GATEWAY, (now, now), None);
            let decided = store.deciding(|world| {
                decide_encode(&store, world, &objects, &taken, &mut frames, &loads, &own)
            });
            decided.expect("the engine decides").0
        };
        let (id, placed) = frames.answered(request, &decision);
        let answer = wire::decided(id, 1, &decision, None, placed);
        (
            encoders_of(answer.encode.as_ref()),
            own.undialed.load(Ordering::Relaxed),
        )
    };
    // The encoder on the HTTP wire alone is dialed and shares no wire.
    assert_eq!(counted(1, 1), (vec![other_wire], 1));
    assert_eq!(counted(2, 0), (Vec::new(), 1), "no key reads no encoder");
    assert_eq!(counted(3, 1), (vec![other_wire], 2));
}

/// An encode request's frame is read for no number its request names its
/// worker by. Under an encode plan whose pair's two sides are plain hash
/// rings, so that its binding names a target source, a frame that states a
/// number is answered the pair the same frame is answered with none,
/// whatever the number: the widest one sheds nothing.
#[test]
fn an_encode_requests_frame_is_read_for_no_number() {
    let ring = "consistent_hashing";
    let document = PolicySpec::epd_presets("random", ring, ring);
    let mut document = document.expect("presets of this build");
    document.generation = 1;
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(staged(&document, &StageRegistry::builtin()))
        .expect("above the unbound start");
    for name in ["p0", "p1", "p2"] {
        member(&store, &objects, name, Role::Prefill, PUSHING);
    }
    for name in ["d0", "d1", "d2"] {
        member(&store, &objects, name, Role::Decode, PUSHING);
    }
    member(&store, &objects, "e0", Role::Encode, PUSHING);
    let now = Instant::now();
    let asked = |number: Option<u32>| {
        let mut frame = encode_frame(1, 1);
        frame.named_worker = number;
        pairs_of(&served_encode(&store, &objects, frame, GATEWAY, now).0)
    };
    let unnamed = asked(None);
    assert!(!unnamed.is_empty(), "a pick");
    for number in [0, 1, 2, u32::MAX] {
        assert_eq!(asked(Some(number)), unnamed, "{number}");
    }
}

/// This frame states no demand, so what the workers of an encode request
/// state for one changes no decision either. Its
/// prefill, its decode and its encoder each state a runtime, a pipeline for
/// media by reference, a way to decide a constraint and a window of sixteen
/// tokens. The frame is answered the pair and the encoders it is answered
/// over workers that state nothing.
#[test]
fn an_encode_request_is_decided_over_rows_that_state_demand_facts_as_over_rows_that_state_none() {
    let answers = |stated: DemandFacts| {
        let store = encode_store();
        let objects = holder(&store);
        for member in [
            ("p0", Role::Prefill),
            ("d0", Role::Decode),
            ("e0", Role::Encode),
        ] {
            member_stating(&store, &objects, ENCODED, member, PUSHING, stated);
        }
        let frame = encode_frame(1, 2);
        let (answer, placed) = served_encode(&store, &objects, frame, GATEWAY, Instant::now());
        (pairs_of(&answer), encoders_of(placed.as_ref()))
    };
    let stated = DemandFacts {
        runtime: 7,
        references: true,
        host_pipeline: true,
        window: 16,
        decoding: 3,
        realtime: true,
    };
    let (pairs, encoders) = answers(stated);
    assert_eq!(
        (pairs.len(), encoders.len()),
        (1, 2),
        "a pair, a key an item"
    );
    assert_eq!((pairs, encoders), answers(DemandFacts::default()));
}

/// An encode request's frame that states a hard demand is held to it a
/// list at a time, as the engine's entry holds it in a host's own process.
/// Two workers stand in each role, one on the runtime 7 and one on the
/// runtime 8. A frame that stays on a runtime is answered the pair and the
/// encoder on it.
///
/// A frame's references and its vision are its encoders' to meet. No
/// encoder here processes media by reference or takes images, so a frame
/// that demands either is shed under the encode pass's own word for it.
/// The way a constraint was decided is the decode's alone: a way no decode
/// states sheds the frame under `decoding`.
///
/// A frame that states the later decode is declined where its demand names
/// its media: its decode call states no items, and would hold the decode
/// to the whole demand. One that stays on a runtime is picked.
///
/// The one call:
/// `an_encode_request_that_states_a_demand_is_held_to_it_a_list_at_a_time`
/// and
/// `a_list_the_demand_leaves_nobody_sheds_an_encode_request_under_that_demands_stage`
/// of `engine/in_process/encode/tests/demands.rs`.
#[test]
fn an_encode_requests_frame_that_states_a_demand_is_held_to_it_a_list_at_a_time() {
    use super::{demanding, together};

    let store = encode_store();
    let objects = holder(&store);
    let on = |name: &str, role, runtime| {
        let stated = DemandFacts {
            runtime,
            ..DemandFacts::default()
        };
        member_stating(&store, &objects, ENCODED, (name, role), PUSHING, stated)
    };
    let (prefill, decode, encode) = (Role::Prefill, Role::Decode, Role::Encode);
    let seven = [
        on("p0", prefill, 7),
        on("d0", decode, 7),
        on("e0", encode, 7),
    ];
    let eight = [
        on("p1", prefill, 8),
        on("d1", decode, 8),
        on("e1", encode, 8),
    ];
    let now = Instant::now();
    // The pairs and the encoders sixteen frames are answered, or the one
    // shed each of them was. Each pick names its one item's encoder.
    let answered = |demands: proto::Demands| {
        let picks = together((1..=16).map(|n| {
            let frame = demanding(encode_frame(n, 1), demands);
            let (answer, placed) = served_encode(&store, &objects, frame, GATEWAY, now);
            match answer.pick() {
                Some(_) => Ok((pairs_of(&answer), encoders_of(placed.as_ref()))),
                None => Err(shed_of(&answer)),
            }
        }))?;
        let mut named = (BTreeSet::new(), BTreeSet::new());
        for (pairs, encoders) in picks {
            assert_eq!(encoders.len(), 1, "an item, an encoder");
            named.0.extend(pairs);
            named.1.extend(encoders);
        }
        Ok(named)
    };
    let none = proto::Demands::default();
    for (runtime, [p, d, e]) in [(7, seven), (8, eight)] {
        let stays = proto::Demands { runtime, ..none };
        let held = (BTreeSet::from([(p, d)]), BTreeSet::from([e]));
        assert_eq!(answered(stays), Ok(held), "the runtime {runtime}");
    }
    let (pairs, encoders) = answered(none).expect("a frame that states no demand is picked");
    assert!(!pairs.is_empty() && !encoders.is_empty());

    let references = proto::Demands {
        references: proto::demands::References::Any.into(),
        ..none
    };
    let media = Some((ShedReason::NoEndpoints, "encode-media"));
    assert_eq!(answered(references), Err(media), "no encoder's to meet");
    let vision = proto::Demands {
        vision: true,
        ..none
    };
    let images = Some((ShedReason::NoEndpoints, "encode-vision"));
    assert_eq!(answered(vision), Err(images), "no encoder takes images");
    let decided = proto::Demands {
        decoding: 5,
        ..none
    };
    let way = Some((ShedReason::NoEndpoints, "decoding"));
    assert_eq!(answered(decided), Err(way), "no decode states the way");

    let later = |demands| {
        let mut frame = demanding(encode_frame(17, 1), demands);
        frame.decode_later = true;
        served_encode(&store, &objects, frame, GATEWAY, now).0
    };
    let declined = Some((ShedReason::PolicyDeclined, "decode-later"));
    assert_eq!(shed_of(&later(references)), declined, "the encoders' part");
    assert_eq!(shed_of(&later(vision)), declined, "vision: the encoders'");
    // A runtime is no part of the media: its later decode is not declined,
    // and the pair on it is picked.
    let stays = proto::Demands { runtime: 7, ..none };
    let [p, d, _] = seven;
    assert_eq!(pairs_of(&later(stays)), [(p, d)], "the pair on runtime 7");
}

/// An encode request's decision inside the removal of an encoder places no
/// item on that encoder. An encoder gets no lease, so no issuer tests it:
/// the hold at the encoders' taking alone keeps it back. Ahead of the
/// removal the items go to either encoder.
#[test]
fn an_encode_decision_inside_a_removal_places_no_item_on_the_leaving_encoder() {
    use std::rc::Rc;

    use crate::worker_host::tests::JournaledReplica;

    let replica = Rc::new(JournaledReplica::new());
    let (store, objects) = (&replica.store, &replica.objects);
    store.apply(encode_plan()).expect("above the unbound start");
    member(store, objects, "p0", Role::Prefill, PUSHING);
    member(store, objects, "d0", Role::Decode, PUSHING);
    let stays = member(store, objects, "e0", Role::Encode, PUSHING);
    let leaves = member(store, objects, "e1", Role::Encode, PUSHING);
    let now = Instant::now();
    // The encoders the items of eight requests are placed on.
    let asked = move |store: &MemoryStore, objects: &Objects<Members>| {
        let placed = |n| served_encode(store, objects, encode_frame(n, 2), GATEWAY, now).1;
        let encoders = (1..=8).flat_map(|n| encoders_of(placed(n).as_ref()));
        encoders.collect::<BTreeSet<_>>()
    };
    let either = BTreeSet::from([stays, leaves]);
    assert_eq!(asked(store, objects), either, "ahead of the removal");
    let inside = inside_removal(&replica, leaves, asked);
    assert_eq!(inside, BTreeSet::from([stays]), "the leaving encoder");
}

/// An encode request's items go by the encode profile of the binding its
/// frame finds, at a served controller as in a host's own process. Two
/// `epd` bindings are told apart by a prompt's size and name an encode
/// profile each: the first takes turns over the encoders, and the second
/// takes the first encoder its filter keeps. A long prompt's items take
/// each of the three encoders in turn, and a short prompt's take one. Both
/// pick one pair.
#[test]
fn an_encode_requests_items_go_by_the_encode_profile_of_the_binding_its_frame_finds() {
    let document: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{
              "first":{"filter":["healthy"],"pick":"passthrough"},
              "turns":{"filter":["healthy"],"pick":"round-robin"}},
            "bindings":[
              {"match":{"prompt_tokens":{"min":1024}},"plan":"epd",
               "profiles":{"encode":"turns","prefill":"first","decode":"first"}},
              {"plan":"epd",
               "profiles":{"encode":"first","prefill":"first","decode":"first"}}]}"#,
    )
    .expect("a well-formed document");
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(staged(&document, &catalog))
        .expect("above the unbound start");
    let p = member(&store, &objects, "p0", Role::Prefill, PUSHING);
    let d = member(&store, &objects, "d0", Role::Decode, PUSHING);
    for n in 0..3 {
        member(&store, &objects, &format!("e{n}"), Role::Encode, PUSHING);
    }
    let now = Instant::now();
    // The encoders the items of eight requests of one size are placed on.
    let asked = |tokens: u32| {
        let mut encoders = BTreeSet::new();
        for n in 1..=8 {
            let mut frame = encode_frame(n, 1);
            let facts = frame.facts.as_mut().expect("the case's frame has facts");
            facts.prompt_tokens = tokens;
            let (answer, placed) = served_encode(&store, &objects, frame, GATEWAY, now);
            assert_eq!(pairs_of(&answer), [(p, d)], "frame {n} of {tokens} tokens");
            encoders.extend(encoders_of(placed.as_ref()));
        }
        encoders
    };
    assert_eq!(asked(1024).len(), 3, "a long prompt's items take turns");
    assert_eq!(asked(1023).len(), 1, "a short prompt's items take one");
}
