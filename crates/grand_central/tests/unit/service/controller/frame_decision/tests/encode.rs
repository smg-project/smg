//! For an encode pick, `DecideAnswer.encode` lists unpaired encoder targets by store ID
//! in key order. With push, `one` requests a single placement for all items.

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
            frame_decision::{decide_encode, filing::issue_pair},
            wire, Controller,
        },
        proto,
    },
    stages::{lifecycle::Lifecycle, pickers::target_of, registry::StageRegistry},
    store::{GatewayId, LeaseState, LookOutcome, MemoryStore},
    tracking::lease::{Dispatch, Lease, LeaseId, Side},
    worker_host::{Members, Objects},
};

mod admitted;
mod canary;
mod credited;
mod labelled;
mod named;
mod sessions;

fn member(
    store: &MemoryStore,
    objects: &Objects<Members>,
    name: &str,
    role: Role,
    stated: Stated,
) -> WorkerId {
    member_of(store, objects, ENCODED, name, role, stated)
}

fn encode_store() -> Arc<MemoryStore> {
    let store = Arc::new(MemoryStore::new());
    store.apply(encode_plan()).expect("above the unbound start");
    store
}

fn encode_frame(n: u8, keys: u64) -> proto::DecideRequest {
    frame_of(ENCODED, n, keys, WireModes::NONE, None)
}

/// The deciding thread reuses `frames` across requests. The load snapshot here has no reports.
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
    let answer = wire::decided(id, 1, &decision, None, placed, None);
    (decision, answer.encode)
}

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

pub(super) fn encoders_of(placed: Option<&proto::EncodePlaced>) -> Vec<WorkerId> {
    let encoders = placed.into_iter().flat_map(|placed| &placed.encoders);
    encoders.map(|encoder| WorkerId(encoder.id)).collect()
}

/// Requires a pick. The leases follow the order in `sessions::Filed`.
fn filed_encode(
    store: &MemoryStore,
    objects: &Objects<Members>,
    frame: proto::DecideRequest,
    now: Instant,
) -> (Vec<WorkerId>, Lease, Option<Lease>) {
    let (_, encoders, filed) = sessions::leased_encode(store, objects, frame, now);
    let (prefill, decode) = filed.expect("a pick");
    (encoders, prefill, decode)
}

/// An encoder that advertises no handoff cannot take an item.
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

/// As in the in-process engine, push honors a formless `one` as one placement without affinity.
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
    // Without `one`, push places each item separately here. Classic push without image
    // fanout uses one prompt hash regardless of item keys and rejects a second encoder.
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
        let (frame, _) = encode_request(&asked, items, None);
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

/// `encode` marks even a keyless request, which skips encoder reach checks.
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

/// An absent pair side takes precedence over all three lists' gateway checks.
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
    let picked = answered(true, &[both], &[both], grpc, None);
    assert!(matches!(picked, Decision::Pick(_)), "{picked:?}");
    // A stage that empties a dialed list takes precedence over a list the gateway cannot dial.
    let emptied = answered(true, &[both], &[PUSHING], grpc, None);
    assert_eq!(shed_of(&emptied), by_wires);
    let emptied = answered(true, &[theirs], &[PUSHING], grpc, None);
    assert_eq!(shed_of(&emptied), by_wires, "ahead of a side not dialed");
    // A hint of 0 empties the prefills first, whatever the encoders.
    let hinted = answered(true, &[both], &[theirs], http, Some(0));
    assert_eq!(shed_of(&hinted), by_hint);
    let undialed = answered(true, &[both], &[theirs], http, None);
    assert_eq!(shed_of(&undialed), over_none);
    let undialed = answered(true, &[theirs], &[both], http, None);
    assert_eq!(shed_of(&undialed), over_none, "a side not dialed");
    // No encoder at all: the engine's own answer, under the encode side.
    let none = answered(true, &[both], &[], http, None);
    assert_eq!(shed_of(&none), Some((ShedReason::NoEndpoints, "encoders")));
    for (prefill, decodes) in [(true, &[][..]), (false, &[both][..])] {
        let lone = answered(prefill, decodes, &[PUSHING], grpc, None);
        assert_eq!(shed_of(&lone), over_none, "a prefill: {prefill}");
    }
}

/// A deferred decode is filed as chosen and books nothing until issued or dispatched.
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
        let (encoders, prefill, decode) = filed_encode(&store, &objects, frame, now);
        assert_eq!(encoders, [e], "frame {n}");
        (prefill, decode)
    };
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

fn shadowed_encode_plan() -> AppliedSpec {
    staged(&shadowed_encode_document(), &StageRegistry::builtin())
}

/// The first binding takes prompts of at least `long` tokens. The second takes the remaining
/// prompts within `rest` (all remaining if unbounded). `named` selects shadows in binding order.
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
          "profile": { "encode": "encoders", "prefill": "prefills", "decode": "decodes" },
          "shadow": { "prefill": "next", "decode": "next" } }
      ]
    }"#;
    serde_json::from_str(document).expect("a document of this build")
}

/// After the live pick, each shadow must agree with its side's only worker.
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
    // A pick counts each shadow once on successful filing. A shed by these pair profiles
    // counts both as skipped without running them.
    let filed = |n: u8, term: Option<u64>| {
        let request = Checked::new(encode_frame(n, 1)).expect("a frame the record holds");
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        let taken = taken_at(&request, GATEWAY, (now, now), None);
        store.deciding(|world| {
            let decided = decide_encode(&store, world, &objects, &taken, &mut frames, &loads, &own);
            let (decision, booked) = decided.expect("the engine decides");
            let filed = term
                .map(|term| issue_pair(&store, world, &objects, &taken, term, &decision, booked));
            (decision, filed)
        })
    };
    let (alone, _) = filed(1, None);
    assert_eq!(pairs_of(&alone), [(p, d)]);
    assert_eq!(shadow_kinds(&store), [[0; 4]; 3]);
    let (_, refused) = filed(2, Some(2));
    assert!(matches!(refused, Some(Err(_))), "{refused:?}");
    assert_eq!(shadow_kinds(&store), [[0; 4]; 3]);
    let (_, stood) = filed(3, Some(1));
    assert!(matches!(stood, Some(Ok(Some(_)))), "{stood:?}");
    assert_eq!(shadow_kinds(&store), [[1, 0, 0, 0], [1, 0, 0, 0], [0; 4]]);
    store.gateway_veto(GATEWAY, d, Some(now + Duration::from_secs(60)));
    let (shed, none) = filed(4, Some(1));
    assert!(matches!(shed, Decision::Shed(_)), "{shed:?}");
    assert!(matches!(none, Some(Ok(None))), "{none:?}");
    assert_eq!(shadow_kinds(&store), [[1, 0, 0, 1], [1, 0, 0, 1], [0; 4]]);
}

/// Issuing the later decode counts its shadow separately from the pair's initial shadows.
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
    let mut frame = encode_frame(1, 1);
    frame.decode_later = true;
    let request = Checked::new(frame).expect("a frame the record holds");
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let filed = store.deciding(|world| {
        let decided = decide_encode(&store, world, &objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        issue_pair(&store, world, &objects, &taken, 1, &decision, booked)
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
    let mut call = encode_frame(2, 0);
    (call.encode, call.decode_of) = (None, Some(prefill.id.0));
    let (again, issued) = leased_call(&store, &objects, call, now);
    assert_eq!(pairs_of(&again), [(p, d)]);
    assert!(issued.is_some(), "a pick's issue");
    assert_eq!(shadow_kinds(&store), [[1, 0, 0, 0]; 3]);
}

/// As in the in-process engine, each frame's binding governs its shadows and their counts,
/// even when a later decode matches a different binding.
#[test]
fn a_served_encode_request_beside_a_match_asks_the_shadows_of_its_frames_binding() {
    const LONG: u32 = 2_048;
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
                issue_pair(&store, world, &objects, &taken, 1, &decision, booked)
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

        let plain = request(1, other);
        assert_eq!(kinds(), [[0; 4]; 3], "{named:?}");
        let shadowed = request(2, own);
        assert_eq!(kinds(), [agreed(1), agreed(1), [0; 4]], "{named:?}");
        call(3, plain, own);
        assert_eq!(kinds()[2], agreed(1), "{named:?}");
        call(4, shadowed, other);
        assert_eq!(kinds()[2], agreed(1), "{named:?}: the other binding's");
        // No size range matches the call, so the first binding's shadow settings apply.
        let third = request(5, own);
        call(6, third, 1_000);
        let first = u64::from(named[0]);
        let counted = [agreed(2), agreed(2), agreed(1 + first)];
        assert_eq!(kinds(), counted, "{named:?}");
    }
}

/// A named frame that needs no encode pass uses the pair path if either side reads its
/// worker number. See `encode/named.rs`.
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

/// Without a sessions rule, the manual picker here favors the fewest leases on each pair side.
#[test]
fn a_picker_by_assignment_places_an_encode_requests_pair_under_no_rule() {
    // The gateway's manual policy always keeps a session table. For a keyless request,
    // `select_new_worker` minimizes load under `MinLoad` and `Delegate`. The default is `Random`.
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

/// Each item's key becomes its own session key, so the picker can expose placement order.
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

/// The zero hint sheds before the engine can replace the previous frame's placements.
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
    let hinted = frame_of(ENCODED, 2, 2, WireModes::NONE, Some(0));
    let (answer, placed) = asked(hinted, GATEWAY);
    assert_eq!(
        shed_of(&answer),
        Some((ShedReason::NoEndpoints, SUBSET_HINT))
    );
    assert_eq!(placed, None);
    let (answer, placed) = asked(encode_frame(3, 0), GATEWAY);
    assert_eq!(pairs_of(&answer), [(p, d)]);
    assert_eq!(placed.map(|placed| placed.encoders.len()), Some(0));
}

/// With a decision slot, `apply_waiting` precedes placement if any side may refuse based on
/// lease reports. Otherwise the other slot's pending work here waits for its own `look`.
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
        let answer = wire::decided(id, 1, &decision, None, placed, None);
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

/// With no demand, even a 16-token window on all three roles must leave the decision unchanged.
#[test]
fn an_encode_request_is_decided_over_rows_that_state_demand_facts_as_over_rows_that_state_none() {
    let answers = |stated: DemandFacts<()>| {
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
        support: (),
    };
    let (pairs, encoders) = answers(stated);
    assert_eq!(
        (pairs.len(), encoders.len()),
        (1, 2),
        "a pair, a key an item"
    );
    assert_eq!((pairs, encoders), answers(DemandFacts::default()));
}

/// For frames with item keys, the controller and in-process engine check runtime on all lists,
/// references and vision on encoders, and the constraint method on decodes alone.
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
    // A later call would apply the whole demand to the decode without the items.
    // That rules out deferral for references or vision here, but permits a runtime demand alone.
    let stays = proto::Demands { runtime: 7, ..none };
    let [p, d, _] = seven;
    assert_eq!(pairs_of(&later(stays)), [(p, d)], "the pair on runtime 7");
}

/// Encoders get no lease, so the removal hold must exclude a leaving encoder at selection.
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

/// As in the in-process engine, passthrough takes the first encoder the filter keeps.
#[test]
fn an_encode_requests_items_go_by_the_encode_profile_of_the_binding_its_frame_finds() {
    let document: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{
              "first":{"filter":["healthy"],"pick":"passthrough"},
              "turns":{"filter":["healthy"],"pick":"round-robin"}},
            "bindings":[
              {"match":{"prompt_tokens":{"min":1024}},"plan":"epd",
               "profile":{"encode":"turns","prefill":"first","decode":"first"}},
              {"plan":"epd",
               "profile":{"encode":"first","prefill":"first","decode":"first"}}]}"#,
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
