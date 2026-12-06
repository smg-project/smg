//! The cases of a pair's frame at its prefill. A pair's ask [`decide_pair`]
//! for a pair at its prefill, and those that file its leases ask
//! [`issue_pair`] behind it. Three cases go on to a decode call: one holds
//! the document's pairing there too, one a controller's pair classes, and
//! one the row a pair's lease holds its prefill to.

use super::{
    super::{generation_of, row_moved, row_word, ROW_MOVED},
    *,
};
use crate::{
    document::spec::{Bounds, ShadowSpec},
    engine::{
        decision::{PARTNERED, PREFILL_GONE},
        explain::shadow::{ShadowSide, ShadowsRead},
    },
    store::{LeaseRefused, Listed, Sides, WorkerPatch},
    worker_host::tests::PREPARED,
};

/// A pair at its prefill is decided over its model's two lists, and each
/// side's list is the asking gateway's to take by that side's own places
/// and vetoes. On each side another gateway alone dials one worker and the
/// asking gateway vetoes another, at places that differ between the sides.
/// Every frame is answered a pick, and every target of it names the one
/// prefill left with the one decode left: a place of one list says nothing
/// of the other. The other gateway dials all six and vetoes none: its
/// picks name every pair.
#[test]
fn a_pair_at_its_prefill_takes_each_side_by_that_sides_own_places_and_vetoes() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(stock_pair_plan())
        .expect("above the unbound start");
    let member = |name: &str, role, only| side_member(&store, &objects, name, role, only);
    let (prefill, decode) = (Role::Prefill, Role::Decode);
    let prefills = [
        member("p0", prefill, None),
        member("p1", prefill, Some(OTHER)),
        member("p2", prefill, None),
    ];
    let decodes = [
        member("d0", decode, None),
        member("d1", decode, None),
        member("d2", decode, Some(OTHER)),
    ];
    let now = Instant::now();
    let until = Some(now + Duration::from_secs(60));
    store.gateway_veto(GATEWAY, prefills[2], until);
    store.gateway_veto(GATEWAY, decodes[0], until);
    let named = |gateway: GatewayId| -> BTreeSet<(WorkerId, WorkerId)> {
        let mut named = BTreeSet::new();
        for n in 1..=64 {
            let frame = at_prefill(n, WireModes::NONE, None);
            let answer = served_pair(&store, &objects, frame, gateway, now);
            let Decision::Pick(pick) = &answer else {
                panic!("frame {n} is answered no pick: {answer:?}");
            };
            let pairs = pairs_of(&answer);
            assert_eq!(pairs.len(), pick.targets.len(), "a decode a target");
            named.extend(pairs);
        }
        named
    };
    assert_eq!(named(GATEWAY), BTreeSet::from([(prefills[0], decodes[1])]));
    let every = prefills
        .iter()
        .flat_map(|&p| decodes.iter().map(move |&d| (p, d)));
    let every: BTreeSet<(WorkerId, WorkerId)> = every.collect();
    assert_eq!(named(OTHER), every);
}

/// A pair's request is given the load monitor's snapshot as a single
/// request's is, and both sides read it: under a plan whose sides go by
/// the least load, every pick names first the prefill and the decode whose
/// reports show no queue. Under a snapshot that holds no report no worker
/// stands out, and the picks name more than one pair first.
#[test]
fn a_pairs_sides_read_the_reports_of_the_snapshot_their_request_is_given() {
    let document = r#"{
      "apiVersion": "smg.policy/v1",
      "generation": 1,
      "profiles": {
        "side": { "filter": ["healthy"], "score": ["least-load"], "pick": "best" }
      },
      "bindings": [
        { "match": { "phase": ["prefill", "decode"] }, "plan": "pd-pair",
          "profiles": { "prefill": "side", "decode": "side" } }
      ]
    }"#;
    let document: PolicySpec = serde_json::from_str(document).expect("a document of this build");
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(staged(&document, &StageRegistry::builtin()))
        .expect("above the unbound start");
    let prefills =
        ["p0", "p1"].map(|name| side_member(&store, &objects, name, Role::Prefill, None));
    let decodes = ["d0", "d1"].map(|name| side_member(&store, &objects, name, Role::Decode, None));
    let now = Instant::now();
    // The second prefill and the first decode report no queue, and the
    // other two are deep in theirs.
    let reports = ["p0", "p1", "d0", "d1"].map(|name| {
        let load = if name == "p1" || name == "d0" {
            one_rank_load(0, 0.1, 10.0)
        } else {
            one_rank_load(900_000, 0.9, 10.0)
        };
        (format!("http://{name}:8000"), load)
    });
    let published = LoadSnapshot::from_loads_for_test(reports.into_iter().collect());
    let unread = Arc::new(LoadSnapshot::default());
    let firsts = |loads: &Arc<LoadSnapshot>| -> BTreeSet<(WorkerId, WorkerId)> {
        let frames = (1..=32).map(|n| at_prefill(n, WireModes::NONE, None));
        let asked = (GATEWAY, now);
        let picks = frames.map(|frame| served_pair_reading(&store, &objects, frame, asked, loads));
        let firsts = picks.map(|pick| *pairs_of(&pick).first().expect("a pick"));
        firsts.collect()
    };
    let idle = (prefills[1], decodes[0]);
    assert_eq!(firsts(&published), BTreeSet::from([idle]));
    assert!(firsts(&unread).len() > 1, "no report, and one pair alone");
}

/// Two pairs' frames decided and leased with no dispatch frame between
/// them take two decodes. A controller's counts of sends take a pair's
/// decode where its issue is told, under the store's turn, so the second
/// decision reads the first one's decode a request heavier. A gateway
/// sends a pair's decode behind its prefill's answer. The pairs decided
/// meanwhile read that pick, as the classic policy's do: it credits its
/// winner inside the pick
/// (`model_gateway/src/policies/least_load.rs:1127-1160`, at main
/// `57e5dd111`).
///
/// The first decode reports an empty queue and the second one token in
/// its queue, under one snapshot sampled ahead of both frames.
#[test]
fn a_second_pairs_frame_ahead_of_the_firsts_decode_dispatch_takes_another_decode() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(least_load_pair_plan())
        .expect("above the unbound start");
    MemoryStore::set_term(&store, 1);
    let prefill = side_member(&store, &objects, "p0", Role::Prefill, None);
    let decodes = ["d0", "d1"].map(|name| side_member(&store, &objects, name, Role::Decode, None));
    let reports = [("p0", 0), ("d0", 0), ("d1", 1)].map(|(name, queued)| {
        (
            format!("http://{name}:8000"),
            one_rank_load(queued, 0.1, 10.0),
        )
    });
    let loads = LoadSnapshot::from_loads_for_test(reports.into_iter().collect());
    // Both frames stand behind the snapshot's sample: no report ends the
    // first one's send.
    let now = Instant::now() + Duration::from_millis(10);
    let leased = |n: u8| -> (WorkerId, WorkerId) {
        let frame = at_prefill(n, WireModes::NONE, None);
        let (decision, ..) = leased_pair_reading(&store, &objects, frame, now, &loads);
        *pairs_of(&decision).first().expect("a pick")
    };
    assert_eq!(leased(7), (prefill, decodes[0]));
    // No dispatch frame came: the first pair's decode waits for its prefill.
    assert_eq!(leased(8), (prefill, decodes[1]));
}

/// A hold of the asking gateway on a side's only worker sheds the pair's
/// frame under the health filter, on either side: no rule lifts a hold,
/// where a doubt of a side's every worker is lifted as the last resort.
/// Another gateway holds no veto, and the pair is its pick.
#[test]
fn a_hold_on_the_only_worker_of_either_side_sheds_a_pairs_frame_under_the_health_filter() {
    for held in [Role::Prefill, Role::Decode] {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        store
            .apply(stock_pair_plan())
            .expect("above the unbound start");
        let p = side_member(&store, &objects, "p0", Role::Prefill, None);
        let d = side_member(&store, &objects, "d0", Role::Decode, None);
        let now = Instant::now();
        let answered = |gateway| {
            let frame = at_prefill(1, WireModes::NONE, None);
            served_pair(&store, &objects, frame, gateway, now)
        };
        assert_eq!(pairs_of(&answered(GATEWAY)), [(p, d)]);
        let on = if held == Role::Prefill { p } else { d };
        store.gateway_veto(GATEWAY, on, Some(now + Duration::from_secs(60)));
        let shed = Some((ShedReason::NoEndpoints, "healthy"));
        assert_eq!(shed_of(&answered(GATEWAY)), shed, "a hold on the {held:?}");
        assert_eq!(pairs_of(&answered(OTHER)), [(p, d)]);
    }
}

/// The answers of a pair's frame come in one order. A side with no worker
/// at all is decided over no worker, whatever the gateway's wires take of
/// the other side: one side alone is no pair. Else a side the gateway dials
/// and can take nothing of sheds the frame under that stage, though the
/// gateway dials no worker of the other side. Else a side it dials no
/// worker of is decided over no worker. A model nobody serves is too.
#[test]
fn a_pairs_frame_answers_a_side_with_no_worker_then_one_emptied_then_one_not_dialed() {
    let now = Instant::now();
    // The answer of GATEWAY's frame over a fleet of `decodes`, beside one
    // prefill every gateway dials where `prefill` says so, with the
    // engine's own answer over no worker for the same frame.
    let answered = |prefill: bool, decodes: &[Option<GatewayId>], wires, hint: Option<u32>| {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        store
            .apply(stock_pair_plan())
            .expect("above the unbound start");
        if prefill {
            side_member(&store, &objects, "p0", Role::Prefill, None);
        }
        for (n, &only) in decodes.iter().enumerate() {
            side_member(&store, &objects, &format!("d{n}"), Role::Decode, only);
        }
        let frame = at_prefill(1, wires, hint);
        let request = Checked::new(frame.clone()).expect("a frame the record holds");
        let over_none = store.deciding(|world| {
            let mut lists = Lists::default();
            let read = lists.of(&request);
            let maker = FrameRequest::new(&request, &read, BUDGET, WorkerLists::None);
            let decided = world.front().decide_without_lease(&maker, now);
            shed_of(&decided.expect("the engine decides").0)
        });
        assert!(over_none.is_some(), "no worker is no pick");
        let answer = served_pair(&store, &objects, frame, GATEWAY, now);
        (answer, over_none)
    };
    let (http, grpc) = (WireModes::HTTP, WireModes::GRPC);
    // A side with no worker at all: over no worker, though the gateway's
    // wires take every worker of the other side and a hint of 0 takes them
    // too.
    let lone: [(bool, &[Option<GatewayId>]); 2] = [(true, &[]), (false, &[None])];
    for (prefill, decodes) in lone {
        for (wires, hint) in [(WireModes::NONE, None), (grpc, None), (http, Some(0))] {
            let (answer, over_none) = answered(prefill, decodes, wires, hint);
            assert_eq!(shed_of(&answer), over_none, "{wires:?}, a hint of {hint:?}");
        }
    }
    // A decode another gateway alone dials, beside a prefill the gateway's
    // wires or its hint take: the emptied side sheds.
    let theirs = [Some(OTHER)];
    let wires = Some((ShedReason::NoEndpoints, WIRES));
    assert_eq!(shed_of(&answered(true, &theirs, grpc, None).0), wires);
    let hinted = Some((ShedReason::NoEndpoints, SUBSET_HINT));
    assert_eq!(shed_of(&answered(true, &theirs, http, Some(0)).0), hinted);
    // The same decode beside a prefill the gateway takes: over no worker.
    let (answer, over_none) = answered(true, &theirs, http, None);
    assert_eq!(shed_of(&answer), over_none);
    // And with a decode it dials, the pair is picked.
    let (answer, _) = answered(true, &[None], http, None);
    assert!(matches!(answer, Decision::Pick(_)), "{answer:?}");
    // A model nobody serves: over no worker.
    let (answer, over_none) = answered(false, &[], WireModes::NONE, None);
    assert_eq!(shed_of(&answer), over_none);
}

/// A pair's pick is filed a lease a side under one id: the prefill side's
/// on the pick's prefill, the decode side's on its decode, each under the
/// session the frame's own reader states of a request of that side's phase,
/// and each side's worker is booked for the decisions behind it. A frame
/// that states the later decode files its decode side chosen: the answer
/// carries the prefill's lease alone, and the decode's worker is booked no
/// more.
#[test]
fn a_pairs_pick_is_filed_a_lease_a_side_and_a_later_decode_stands_chosen() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let read = Arc::new(Mutex::new(Vec::new()));
    let mut catalog = StageRegistry::builtin();
    let (kept, own) = (Arc::clone(&read), Arc::downgrade(&store));
    let stage = move || -> Box<dyn Filter> {
        Box::new(Late {
            store: Weak::clone(&own),
            late: Arc::default(),
            read: Arc::clone(&kept),
        })
    };
    catalog.filter("late", stage).expect("a free name");
    let late = r#"["healthy", "late"]"#;
    store
        .apply(pair_plan(&catalog, late, ["random", "random"]))
        .expect("above the unbound start");
    let p = side_member(&store, &objects, "p0", Role::Prefill, None);
    let d = side_member(&store, &objects, "d0", Role::Decode, None);
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    // The `n`th frame of one conversation, at `phase`: its key goes plain,
    // so each phase's reader makes the session of its own phase.
    let framed = |n: u8, phase: proto::Phase| {
        let mut frame = at_prefill(n, WireModes::NONE, None);
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        (facts.phase, facts.prompt_tokens) = (phase.into(), 300);
        facts.session_key = Some(proto::Identity {
            form: Some(proto::identity::Form::Plain("conversation-7".to_owned())),
        });
        frame
    };
    let leased = |n: u8, later: bool| {
        let mut frame = framed(n, proto::Phase::Prefill);
        frame.decode_later = later;
        let (_, prefill, decode) = leased_pair(&store, &objects, frame, now);
        (prefill, decode)
    };
    // A side's session, as the frame's own reader states it of a request
    // of that phase.
    let session_at = |phase: proto::Phase| {
        let request = Checked::new(framed(9, phase)).expect("a frame the record holds");
        let mut lists = Lists::default();
        let read = lists.of(&request);
        request.facts(&read, 0, 0).session()
    };
    // What the two sides of the newest decision read of their workers.
    let counts = || -> Counts {
        let read = read.lock();
        let sides = read.iter().rev().take(2);
        let mut counts: Counts = sides.flat_map(|side| side[0].clone()).collect();
        counts.sort_unstable();
        counts
    };
    let side_on_file = |lease: &Lease| {
        let sides = MemoryStore::sides(&store, GATEWAY, lease.id).expect("on file");
        (sides.record.decode, sides.decode.map(|side| side.state))
    };

    let (prefill, decode) = leased(1, false);
    let decode = decode.expect("issued with its prefill");
    assert_eq!(
        (prefill.side, prefill.booked, prefill.tokens),
        (Side::Prefill, p, 300)
    );
    let sessions = [proto::Phase::Prefill, proto::Phase::Decode].map(session_at);
    assert_ne!(sessions[0], sessions[1], "a session a side");
    assert_eq!(prefill.session, sessions[0]);
    let beside = Lease {
        side: Side::Decode,
        booked: d,
        session: sessions[1],
        ..prefill
    };
    assert_eq!(decode, beside, "one id, and the prompt's tokens on both");
    let issued = (Some(DecodeMark), Some(LeaseState::ISSUED));
    assert_eq!(side_on_file(&prefill), issued);

    // The next pair reads both workers booked, and states the later decode.
    let (prefill, decode) = leased(2, true);
    assert_eq!(counts(), by_id(&[p, d], &[1, 1]));
    assert_eq!(decode, None, "the answer carries the prefill's lease alone");
    let chosen = (Some(DecodeMark), Some(LeaseState::Chosen));
    assert_eq!(side_on_file(&prefill), chosen);
    assert_eq!(MemoryStore::live(&store, GATEWAY), 2);

    // A third reads the prefill booked twice and the decode once.
    leased(3, false);
    assert_eq!(counts(), by_id(&[p, d], &[2, 1]));
}

/// A pair's side that is issued on no member of the store meets the
/// store's word on the decision's term first, as a member's pair does:
/// one refusal under a term the store left behind and under one it has
/// not taken, with the prefill gone and with the decode gone. Under the
/// store's own term the side is refused as no member. A decode that is
/// sent later is no side issued: with the prefill a member the pair is
/// filed, its decode chosen.
#[test]
fn a_pairs_side_on_no_member_meets_the_stores_word_on_its_term_first() {
    use crate::store::LeaseRefused;

    let behind = Some(LeaseRefused::Unminted { lease: 1, store: 2 });
    let ahead = Some(LeaseRefused::TermAhead { lease: 3, store: 2 });
    for prefill_gone in [true, false] {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        store
            .apply(stock_pair_plan())
            .expect("above the unbound start");
        let p = side_member(&store, &objects, "p0", Role::Prefill, None);
        let d = side_member(&store, &objects, "d0", Role::Decode, None);
        MemoryStore::set_term(&store, 2);
        let now = Instant::now();
        // The refusal the pair's pick meets under `term`, with its decode
        // issued beside the prefill or sent `later`.
        let refused = |term: u64, later: bool| {
            let mut frame = at_prefill(1, WireModes::NONE, None);
            frame.decode_later = later;
            let request = Checked::new(frame).expect("a frame the record holds");
            let taken = taken_at(&request, GATEWAY, (now, now), None);
            let (mut frames, own) = (FrameBuffers::default(), Part::default());
            let loads = Arc::new(LoadSnapshot::default());
            store.deciding(|world| {
                let decided =
                    decide_pair(&store, world, &objects, &taken, &mut frames, &loads, &own);
                let (decision, booked) = decided.expect("the engine decides");
                assert_eq!(pairs_of(&decision), [(p, d)], "its one pair");
                issue_pair(&store, world, &taken, term, &decision, booked).err()
            })
        };
        let by_term = || [refused(1, false), refused(3, false)];
        assert_eq!(by_term(), [behind, ahead], "a member's");
        // The row leaves around the holder: the object stands, and neither
        // the standing world nor the store's table lists it.
        let gone = if prefill_gone { p } else { d };
        let row = objects.read_row(gone).expect("the row");
        store.remove_handed(row).expect("removed");
        assert_eq!(by_term(), [behind, ahead], "no member's");
        assert_eq!(refused(2, false), Some(LeaseRefused::NoMember));
        assert_eq!(MemoryStore::live(&store, GATEWAY), 0, "nothing on file");
        let later = prefill_gone.then_some(LeaseRefused::NoMember);
        assert_eq!(refused(2, true), later, "a decode sent later");
        let filed = usize::from(!prefill_gone);
        assert_eq!(MemoryStore::live(&store, GATEWAY), filed);
    }
}

/// A pair picked under a world that lists both its workers is filed
/// whole where either side's row left behind the decision's read: that
/// world lists each side, and each side's count is booked. The store's
/// slower lookup, which lists the row that left no more, is not asked.
#[test]
fn a_pair_under_a_world_that_lists_its_sides_is_filed_behind_a_rows_leave() {
    for prefill_gone in [true, false] {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        store
            .apply(stock_pair_plan())
            .expect("above the unbound start");
        let p = side_member(&store, &objects, "p0", Role::Prefill, None);
        let d = side_member(&store, &objects, "d0", Role::Decode, None);
        MemoryStore::set_term(&store, 1);
        let now = Instant::now();
        let frame = at_prefill(1, WireModes::NONE, None);
        let request = Checked::new(frame).expect("a frame the record holds");
        let taken = taken_at(&request, GATEWAY, (now, now), None);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        let filed = store.deciding(|world| {
            let decided = decide_pair(&store, world, &objects, &taken, &mut frames, &loads, &own);
            let (decision, booked) = decided.expect("the engine decides");
            assert_eq!(pairs_of(&decision), [(p, d)], "its one pair");
            // The row leaves around the holder while the decision holds
            // its world.
            let gone = if prefill_gone { p } else { d };
            let row = objects.read_row(gone).expect("the row");
            store.remove_handed(row).expect("removed");
            assert!(!store.lists(gone), "the store lists it");
            assert!(world.lists(p) && world.lists(d), "the decision's world");
            assert_eq!([p, d].map(|id| load_of(&objects, id)), [0, 0]);
            issue_pair(&store, world, &taken, 1, &decision, booked)
        });
        let (prefill, decode) = filed.expect("the store files it").expect("a pick");
        let decode = decode.expect("issued with its prefill");
        assert_eq!((prefill.booked, decode.booked), (p, d));
        // Each side books its worker's count.
        assert_eq!([p, d].map(|id| load_of(&objects, id)), [1, 1]);
    }
}

/// A pair's lease keeps each target of its pick for a dispatch that names
/// one by its index: the prefill side's record the target's prefill, and
/// the decode side's its decode.
#[test]
fn a_pairs_lease_keeps_each_targets_prefill_and_decode_for_a_dispatch_by_index() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(stock_pair_plan())
        .expect("above the unbound start");
    side_member(&store, &objects, "p0", Role::Prefill, None);
    for name in ["d0", "d1", "d2"] {
        side_member(&store, &objects, name, Role::Decode, None);
    }
    MemoryStore::set_term(&store, 1);
    let frame = at_prefill(1, WireModes::NONE, None);
    let (decision, prefill, _) = leased_pair(&store, &objects, frame, Instant::now());
    let targets = &decision.pick().expect("a pick").targets;
    assert!(targets.len() > 1, "a target behind the first: {decision:?}");
    let on_file = MemoryStore::sides(&store, GATEWAY, prefill.id).expect("on file");
    for (index, target) in (0u8..).zip(targets.iter()) {
        let pair = target.pair.expect("a decode a target");
        let sides = [Side::Prefill, Side::Decode].map(|side| on_file.target_of(side, index));
        let named = [
            (target.id, target.dp_rank),
            (pair.decode_id, pair.decode_dp_rank),
        ];
        assert_eq!(sides, named.map(Some), "the target at {index}");
    }
    let past = u8::try_from(targets.len()).expect("a few targets");
    assert_eq!(on_file.target_of(Side::Decode, past), None);
}

/// A pair either of whose sides holds a stage that may refuse by a report
/// of leases is decided behind an apply of what waits at the other files:
/// a frame left under another file's watch is applied by the decision,
/// where its decider lent its place. A pair whose stages refuse by none
/// takes no turn there, and the frame waits for its own file's look.
#[test]
fn a_pair_either_of_whose_sides_may_refuse_by_reports_applies_what_waits_at_the_other_files() {
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("by-reports", || Box::new(ByReports))
        .expect("a free name");
    let cases = [
        (["by-reports", "random"], LookOutcome::Quiet),
        (["random", "by-reports"], LookOutcome::Quiet),
        (["random", "random"], LookOutcome::Fed),
    ];
    for (picks, waited) in cases {
        let store = Arc::new(MemoryStore::new().with_decision_slots(2));
        let objects = holder(&store);
        store
            .apply(pair_plan(&catalog, "[]", picks))
            .expect("above the unbound start");
        let p = side_member(&store, &objects, "p0", Role::Prefill, None);
        side_member(&store, &objects, "d0", Role::Decode, None);
        MemoryStore::set_term(&store, 1);
        let mut watch = a_frame_under_the_second_files_watch(&store, p);
        // The first file's decision, its place lent.
        let _acting = DecisionSlot::new(0).enter();
        let place = store.at_work();
        let now = Instant::now();
        let frame = at_prefill(1, WireModes::NONE, None);
        let request = Checked::new(frame).expect("a frame the record holds");
        let taken = taken_at(&request, GATEWAY, (now, now), Some(&place));
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        let decided = store.deciding(|world| {
            decide_pair(&store, world, &objects, &taken, &mut frames, &loads, &own)
        });
        let (decision, _) = decided.expect("the engine decides");
        assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
        assert_eq!(watch.look(), waited, "{picks:?}");
    }
}

/// A ready member `name` of [`PAIRED`] on `role`'s side, as [`side_member`]
/// lays one, that offers a partner the KV transport `transport`.
fn transport_member(
    store: &MemoryStore,
    objects: &Objects<Members>,
    name: &str,
    role: Role,
    transport: &str,
) -> WorkerId {
    let stated = DemandFacts::default();
    paired_member(store, objects, name, role, transport, stated)
}

/// [`transport_member`] for a worker that states `stated` for a request's
/// hard demands.
pub(super) fn paired_member(
    store: &MemoryStore,
    objects: &Objects<Members>,
    name: &str,
    role: Role,
    transport: &str,
    stated: DemandFacts,
) -> WorkerId {
    let key = format!("http://{name}:8000");
    let descriptor = PairingDescriptor {
        transport: Some(transport.to_owned()),
        ..PairingDescriptor::default()
    };
    let facts = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 1,
        role,
        wire_modes: WireModes::HTTP,
        models: vec![PAIRED.to_owned()],
        dp_size: 1,
        max_running: Some(4),
        pairing: Some(Arc::new(descriptor)),
        demand_facts: stated,
        ..WorkerFacts::default()
    };
    written_ready(store, objects, facts)
}

/// A ready member `name` of [`PAIRED`] on `role`'s side, as [`side_member`]
/// lays one, whose row states no descriptor and whose labels state the
/// prepared-input contract `contract`: the row a controller's door lays.
fn contract_member(
    store: &MemoryStore,
    objects: &Objects<Members>,
    name: &str,
    role: Role,
    contract: &str,
) -> WorkerId {
    let key = format!("http://{name}:8000");
    let facts = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 1,
        role,
        wire_modes: WireModes::HTTP,
        models: vec![PAIRED.to_owned()],
        dp_size: 1,
        max_running: Some(4),
        labels: [(PREPARED.to_owned(), contract.to_owned())].into(),
        ..WorkerFacts::default()
    };
    written_ready(store, objects, facts)
}

/// A pair's two sides pair by the classes of the document's own pairing, at
/// the pair's first decision and at its decode call. Under the pairing of
/// the stock plan a decode on another KV transport than the prefill's is no
/// partner: no pick and no call names it. Under a plan whose pairing is
/// off every decode is a partner: no worker there states a prepared-input
/// contract.
///
/// A decode whose labels state another prepared-input contract than the
/// prefill's is no partner under either pairing, off among them. Where no
/// decode states the prefill's, the frame is answered no pick: the shed
/// names the stage that found no partner, and says nothing of a contract.
///
/// A decode's call pairs its held prefill by the class the prefill's worker
/// has at that call, and the lease keeps the revision of that prefill's
/// row as the pair's first decision read it. So once the prefill's labels
/// are patched to state another contract, the call takes no worker, as a
/// call whose prefill left its list, under either pairing. Its gateway
/// sends the first decode, which takes what the prefill prepared.
#[test]
fn a_pair_and_its_decode_call_pair_by_the_classes_of_the_documents_pairing() {
    /// What lays a member that states `a` or `b` of itself: its KV
    /// transport ([`transport_member`]) or its prepared-input contract
    /// ([`contract_member`]).
    type Stating = fn(&MemoryStore, &Objects<Members>, &str, Role, &str) -> WorkerId;
    let plan = |pairing: Option<&str>| {
        let plans = pairing.map_or_else(String::new, |mode| {
            format!(r#""plans": {{ "pd-pair": {{ "pairing": "{mode}" }} }},"#)
        });
        let document = format!(
            r#"{{
              "apiVersion": "smg.policy/v1",
              "generation": 1,
              {plans}
              "profiles": {{ "side": {{ "pick": "random" }} }},
              "bindings": [
                {{ "match": {{ "phase": ["prefill", "decode"] }}, "plan": "pd-pair",
                  "profiles": {{ "prefill": "side", "decode": "side" }} }}
              ]
            }}"#
        );
        let document: PolicySpec =
            serde_json::from_str(&document).expect("a document of this build");
        staged(&document, &StageRegistry::builtin())
    };
    let now = Instant::now();
    let unread = Arc::new(LoadSnapshot::default());
    // The decodes the pair's first decisions name, and those its decode
    // calls name behind the one prefill. That prefill and one decode state
    // `a` by `member`, and one decode states `b`. Each decision is a pick,
    // and each call names a decode.
    let named = |pairing: Option<&str>, member: Stating| {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        store.apply(plan(pairing)).expect("above the unbound start");
        let p = member(&store, &objects, "p0", Role::Prefill, "a");
        let same = member(&store, &objects, "d0", Role::Decode, "a");
        let other = member(&store, &objects, "d1", Role::Decode, "b");
        let mut firsts = BTreeSet::new();
        let mut calls = BTreeSet::new();
        for n in 1..=32 {
            let frame = at_prefill(n, WireModes::NONE, None);
            let first = pairs_of(&served_pair(&store, &objects, frame, GATEWAY, now));
            assert!(!first.is_empty(), "frame {n} is answered a pick");
            firsts.extend(first.into_iter().map(|pair| pair.1));
            let frame = at_call(n, LeaseId(1), WireModes::NONE, None);
            let (asked, given) = ((GATEWAY, now), (&unread, None));
            let call = served_call(&store, &objects, frame, asked, (p, None), given);
            let call = pairs_of(&call);
            assert!(!call.is_empty(), "call {n} names a decode");
            calls.extend(call.into_iter().map(|pair| pair.1));
        }
        ([firsts, calls], same, other)
    };
    let (sides, same, _) = named(None, transport_member);
    assert_eq!(sides, [BTreeSet::from([same]), BTreeSet::from([same])]);
    let (sides, same, other) = named(Some("off"), transport_member);
    let both = BTreeSet::from([same, other]);
    assert_eq!(sides, [both.clone(), both]);

    for pairing in [None, Some("off")] {
        // Two contracts: the decode that states the prefill's, alone.
        let (sides, same, _) = named(pairing, contract_member);
        let one = [BTreeSet::from([same]), BTreeSet::from([same])];
        assert_eq!(sides, one, "{pairing:?}");
        // No decode states the prefill's contract: no pick.
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        store.apply(plan(pairing)).expect("above the unbound start");
        contract_member(&store, &objects, "p0", Role::Prefill, "a");
        contract_member(&store, &objects, "d1", Role::Decode, "b");
        let frame = at_prefill(1, WireModes::NONE, None);
        let answer = served_pair(&store, &objects, frame, GATEWAY, now);
        let shed = Some((ShedReason::NoEndpoints, PARTNERED));
        assert_eq!(shed_of(&answer), shed, "{pairing:?}");

        // A contract patched between a pair's first decision and its
        // decode's call. The prefill and its first decode state `a`, and
        // the pair's decode is asked for later. The prefill's labels then
        // state `b`, and a decode of `b` joins. The patch moved the row
        // whose revision the lease keeps: the call takes no worker and
        // issues nothing, so its gateway sends the first decode.
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        store.apply(plan(pairing)).expect("above the unbound start");
        let p = contract_member(&store, &objects, "p0", Role::Prefill, "a");
        let first = contract_member(&store, &objects, "d0", Role::Decode, "a");
        MemoryStore::set_term(&store, 1);
        let mut frame = at_prefill(1, WireModes::NONE, None);
        frame.decode_later = true;
        let (sent, prefill, decode) = leased_pair(&store, &objects, frame, now);
        assert_eq!(pairs_of(&sent), [(p, first)], "{pairing:?}");
        assert_eq!(decode, None, "the decode side stands chosen");
        let dispatch = Dispatch {
            side: Side::Prefill,
            target_index: 0,
            since_decision_micros: 0,
        };
        let told = MemoryStore::dispatched(&store, GATEWAY, prefill.id, dispatch, now);
        assert!(told, "the prefill's dispatch is filed");
        let row = objects.read_row(p).expect("the prefill's row");
        let patch = WorkerPatch {
            labels: Some([(PREPARED.to_owned(), "b".to_owned())].into()),
            ..WorkerPatch::default()
        };
        let patched = objects.patch(&store, row.id, patch, row.revision);
        assert!(patched.is_some(), "the store takes the patch");
        contract_member(&store, &objects, "d1", Role::Decode, "b");
        let frame = at_call(1, prefill.id, WireModes::NONE, None);
        let (call, issued) = leased_call(&store, &objects, frame, now);
        let gone = Some((ShedReason::NoEndpoints, PREFILL_GONE));
        let answered = (shed_of(&call), issued.is_none());
        assert_eq!(answered, (gone, true), "{pairing:?}");
    }
}

/// A pair of [`PAIRED`] under the stock plan, over one prefill and one
/// decode whose labels state the contract `a`, with its decode asked for
/// later and its prefill sent: the prefill and the decode, then the pair's
/// lease.
fn sent_pair(
    store: &MemoryStore,
    objects: &Objects<Members>,
    now: Instant,
) -> ([WorkerId; 2], LeaseId) {
    store
        .apply(stock_pair_plan())
        .expect("above the unbound start");
    let p = contract_member(store, objects, "p0", Role::Prefill, "a");
    let first = contract_member(store, objects, "d0", Role::Decode, "a");
    MemoryStore::set_term(store, 1);
    let mut frame = at_prefill(1, WireModes::NONE, None);
    frame.decode_later = true;
    let (sent, prefill, _) = leased_pair(store, objects, frame, now);
    assert_eq!(pairs_of(&sent), [(p, first)]);
    let dispatch = Dispatch {
        side: Side::Prefill,
        target_index: 0,
        since_decision_micros: 0,
    };
    let told = MemoryStore::dispatched(store, GATEWAY, prefill.id, dispatch, now);
    assert!(told, "the prefill's dispatch is filed");
    ([p, first], prefill.id)
}

/// A pair whose decode is asked for later is held to the row of its
/// prefill. Its lease keeps that row's word as the pair's first decision
/// read it, and the pair's decode call takes a worker while the prefill
/// list lends the prefill under the same word.
///
/// The word is the row's, and no pairing fact's. A patch of the prefill
/// that moves no pairing fact, its priority, refuses the call as a patch
/// of its labels does. A status its worker takes writes no fact of the row
/// and refuses nothing. A patch of a decode's labels leaves the prefill's
/// row as it stood: the call is decided again among the partners the
/// prefill has at the call, and a decode that states another contract by
/// then is none.
///
/// A lease that says no word takes no decode call. A pair laid from its
/// gateway's page is one: a page states no word of a row. Its call is shed
/// as a moved row's is, whatever its prefill's row reads by then, and the
/// pair keeps the decode its first decision chose.
///
/// The test itself refuses a call under any word but the one its list
/// lends the prefill under, no word among them. It refuses none for a
/// worker the prefill list does not lend. The word of a row that was
/// written again behind its generation equals no row's.
#[test]
fn a_decode_call_is_held_to_the_row_its_pairs_first_decision_read_of_the_prefill() {
    let now = Instant::now();
    let stating = |contract: &str| WorkerPatch {
        labels: Some([(PREPARED.to_owned(), contract.to_owned())].into()),
        ..WorkerPatch::default()
    };
    let bed = || {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        let (pair, lease) = sent_pair(&store, &objects, now);
        (store, objects, pair, lease)
    };
    let patched = |store: &MemoryStore, objects: &Objects<Members>, id, patch| {
        let row = objects.read_row(id).expect("the worker's row");
        let patched = objects.patch(store, id, patch, row.revision);
        assert!(patched.is_some(), "the store takes the patch");
    };
    // The pair's decode call, decided and issued: the decodes it names,
    // its shed, and whether its side was issued.
    let call = |store: &MemoryStore, objects: &Objects<Members>, lease| {
        let frame = at_call(1, lease, WireModes::NONE, None);
        let (call, issued) = leased_call(store, objects, frame, now);
        let decodes = pairs_of(&call).into_iter().map(|pair| pair.1);
        let decodes: Vec<WorkerId> = decodes.collect();
        (decodes, shed_of(&call), issued.is_some())
    };
    let gone = Some((ShedReason::NoEndpoints, PREFILL_GONE));

    // Nothing moved: the call names the pair's first decode again.
    let (store, objects, [_, first], lease) = bed();
    assert_eq!(call(&store, &objects, lease), (vec![first], None, true));

    // The prefill's priority is patched: the row moved, and no pairing
    // fact of it did.
    let (store, objects, [p, _], lease) = bed();
    let priority = WorkerPatch {
        priority: Some(7),
        ..WorkerPatch::default()
    };
    patched(&store, &objects, p, priority);
    assert_eq!(call(&store, &objects, lease), (vec![], gone, false));

    // The prefill's worker is stood down and up again: no row is written.
    let (store, objects, [p, first], lease) = bed();
    stand(&objects, &store, p, WorkerStatus::NotReady);
    stand(&objects, &store, p, WorkerStatus::Ready);
    assert_eq!(call(&store, &objects, lease), (vec![first], None, true));

    // The first decode's labels are patched to `b`, and a decode of `a`
    // joins: the prefill's row stands, and the call names its one partner.
    let (store, objects, [_, first], lease) = bed();
    patched(&store, &objects, first, stating("b"));
    let joined = contract_member(&store, &objects, "d1", Role::Decode, "a");
    assert_eq!(call(&store, &objects, lease), (vec![joined], None, true));

    // A pair laid from its gateway's page, as a new leader holds it. The
    // file lets the gateway's leases go and its page lays the pair: the
    // prefill sent, the decode chosen, and no word of the prefill's row.
    let (store, objects, [p, _], lease) = bed();
    let on_file = MemoryStore::sides(&store, GATEWAY, lease).expect("the pair's lease");
    let page = Sides {
        record: LeaseRecord {
            state: LeaseState::ISSUED,
            ..on_file.record
        },
        ..on_file
    };
    assert_eq!(MemoryStore::restore(&store, GATEWAY, &[]), 0);
    let laid = store.remember(page, [true, false], now);
    assert_eq!(laid, Listed::Sent([Some(0), None]));
    let dispatch = Dispatch {
        side: Side::Prefill,
        target_index: 0,
        since_decision_micros: 0,
    };
    let told = MemoryStore::dispatched(&store, GATEWAY, lease, dispatch, now);
    assert!(told, "the prefill's dispatch files the pair");
    let held = store.held_pair(GATEWAY, lease);
    let word = held.expect("the laid pair takes a decode side").6;
    assert_eq!(word, 0, "a page states no word");
    // Its call takes no worker while nothing moved. Then the prefill's
    // labels are patched to `b` and a decode of `b` joins: the call takes
    // neither decode.
    assert_eq!(call(&store, &objects, lease), (vec![], gone, false));
    patched(&store, &objects, p, stating("b"));
    contract_member(&store, &objects, "d1", Role::Decode, "b");
    assert_eq!(call(&store, &objects, lease), (vec![], gone, false));

    // The test itself, over the prefill as its list lends it. Its word is
    // one whatever place the asker states: its own, none, or one past the
    // list.
    let (store, objects, [p, first], _) = bed();
    let generation = generation_of(&objects, PAIRED).expect("the model's workers");
    let word_at = |id, place| row_word(&objects, &generation, id, |_| place);
    let word = word_at(p, None).expect("the list lends the prefill");
    assert_eq!(
        [Some(0), Some(1)].map(|place| word_at(p, place)),
        [Some(word); 2]
    );
    let moved = |sent_under: u64| row_moved(&objects, &generation, p, sent_under, |_| None);
    assert_eq!(
        [word, 0, word + 1, ROW_MOVED].map(moved),
        [false, true, true, true]
    );
    assert_eq!(
        [None, Some(0)].map(|place| word_at(first, place)),
        [None; 2]
    );
    assert!(!row_moved(&objects, &generation, first, word, |_| None));
    // The row is written again behind the generation: its list lends an
    // object that stands for the row no more.
    patched(&store, &objects, p, stating("b"));
    assert_eq!(word_at(p, Some(0)), Some(ROW_MOVED));
}

/// A ready member `name` of [`PAIRED`] on `role`'s side, on the gRPC wire,
/// written through `objects`, whose registration names the engine kind
/// `kind`: none where it is empty.
pub(super) fn kind_member(
    store: &MemoryStore,
    objects: &Objects<Members>,
    name: &str,
    role: Role,
    kind: &str,
) -> WorkerId {
    let key = format!("grpc://{name}:8000");
    let facts = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 1,
        role,
        wire_modes: WireModes::GRPC,
        engine_kind: kind.to_owned(),
        models: vec![PAIRED.to_owned()],
        dp_size: 1,
        max_running: Some(4),
        ..WorkerFacts::default()
    };
    written_ready(store, objects, facts)
}

/// A controller's pair classes hold a model's workers of both wires in one
/// table, and state which pairs go first: every pair but one that, on the
/// wire that carries one runtime's request, has a worker of unknown
/// runtime. One prefill and one decode stand on the plain wire here, and
/// on the other wire a prefill and a decode of one known runtime beside a
/// prefill and a decode of none. Every worker of a wire pairs with every
/// other of it under the stock plan's pairing.
///
/// A frame held to one wire reads the gateway's own order on it. On the
/// runtime-specific wire every target names the pair on the known runtime
/// while it is open, and a pair with a worker of unknown runtime once the
/// asking gateway holds the known decode back
/// (`model_gateway/src/routers/common/placement.rs:2754-2771`,
/// `:2884-2887`, on main `4b41f39a7`). On the plain wire the one pair
/// there is made: that wire has no such order.
///
/// A frame of a gateway that speaks both wires, or states none, is decided
/// over both. No replay on main shows this: no request of a gateway's own
/// pair placement is placed over two wires. The plain pair and the pair on
/// the known runtime are both made, and a pair with a worker of unknown
/// runtime is made only while neither is open.
///
/// A decode call behind the prefill of the known runtime names the decode
/// of its runtime alone, and one behind the prefill of unknown runtime
/// names either decode of its wire.
#[test]
fn a_served_pair_with_a_worker_of_unknown_runtime_goes_behind_every_other_pair() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let applied = store.apply(stock_pair_plan());
    applied.expect("above the unbound start");
    let nameless = kind_member(&store, &objects, "p0", Role::Prefill, "");
    let known = kind_member(&store, &objects, "p1", Role::Prefill, "runtime-a");
    let any = kind_member(&store, &objects, "d0", Role::Decode, "");
    let same = kind_member(&store, &objects, "d1", Role::Decode, "runtime-a");
    let plain = (
        side_member(&store, &objects, "p2", Role::Prefill, None),
        side_member(&store, &objects, "d2", Role::Decode, None),
    );
    let now = Instant::now();
    // One gateway holds the known decode back, and another the plain
    // decode too.
    let until = Some(now + Duration::from_secs(60));
    let (one_held, both_held) = (OTHER, GatewayId(13));
    store.gateway_veto(one_held, same, until);
    store.gateway_veto(both_held, same, until);
    store.gateway_veto(both_held, plain.1, until);
    let made = |gateway: GatewayId, wires: WireModes| -> BTreeSet<(WorkerId, WorkerId)> {
        let mut made = BTreeSet::new();
        for n in 1..=64 {
            let frame = at_prefill(n, wires, None);
            let answer = served_pair(&store, &objects, frame, gateway, now);
            assert!(answer.pick().is_some(), "frame {n}: {answer:?}");
            made.extend(pairs_of(&answer));
        }
        made
    };
    let first = (known, same);
    let behind = BTreeSet::from([(known, any), (nameless, any)]);
    assert_eq!(made(GATEWAY, WireModes::GRPC), BTreeSet::from([first]));
    assert_eq!(made(one_held, WireModes::GRPC), behind);
    assert_eq!(made(GATEWAY, WireModes::HTTP), BTreeSet::from([plain]));
    for wires in [WireModes::HTTP.union(WireModes::GRPC), WireModes::NONE] {
        let both = BTreeSet::from([first, plain]);
        assert_eq!(made(GATEWAY, wires), both, "{wires:?}");
        assert_eq!(made(one_held, wires), BTreeSet::from([plain]), "{wires:?}");
        assert_eq!(made(both_held, wires), behind, "{wires:?}");
    }

    let unread = Arc::new(LoadSnapshot::default());
    let mut calls = [BTreeSet::new(), BTreeSet::new()];
    for n in 1..=32 {
        for (prefill, named) in [known, nameless].into_iter().zip(&mut calls) {
            let frame = at_call(n, LeaseId(1), WireModes::GRPC, None);
            let (asked, given) = ((GATEWAY, now), (&unread, None));
            let call = served_call(&store, &objects, frame, asked, (prefill, None), given);
            named.extend(pairs_of(&call).into_iter().map(|pair| pair.1));
        }
    }
    let either = BTreeSet::from([any, same]);
    assert_eq!(calls, [BTreeSet::from([same]), either]);
}

/// The pair plan of the case of a served prefill's credit: the prefills'
/// `least-load` reads their count of sends under a mean prefill of 64
/// tokens, beside a `prefix-affinity` that writes `spill.uncached_credit`,
/// and the decodes are drawn.
fn crediting_pair_plan() -> AppliedSpec {
    let document = r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": {
            "prefills": {
              "score": [
                { "least-load": { "mean_prefill_tokens": 64 } },
                { "prefix-affinity": { "spill": { "uncached_credit": true } } }
              ],
              "pick": "best"
            },
            "decodes": { "pick": "random" }
          },
          "bindings": [
            { "match": { "phase": ["prefill", "decode"] }, "plan": "pd-pair",
              "profiles": { "prefill": "prefills", "decode": "decodes" } },
            { "profile": "prefills" }
          ]
        }"#;
    let document: PolicySpec = serde_json::from_str(document).expect("a document of this build");
    AppliedSpec::validate(&document).expect("the document validates")
}

/// A served pair's prefill sent to a worker that holds the request's head
/// counts the prompt left to prefill, under a document that writes the
/// uncached credit: a pair's pick states what its prefill holds, the
/// prefill side's record keeps the statement, and the prefill's dispatch
/// is lent it. The first pair meets no holder, and its prefill counts
/// whole. The second states the same head and as much again behind it,
/// and its prefill counts the half left. A pick states nothing of a
/// decode: each decode's send counts whole.
#[test]
fn a_served_pairs_prefill_sent_to_a_holder_counts_the_prompt_left_to_prefill() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(crediting_pair_plan())
        .expect("above the unbound start");
    let prefill = side_member(&store, &objects, "p0", Role::Prefill, None);
    let decode = side_member(&store, &objects, "d0", Role::Decode, None);
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let hand = open(&store, GATEWAY);
    // The `n`th pair, of a prompt of `blocks` blocks of sixteen tokens
    // whose hashes count up from one: decided, leased, and each side sent
    // on the pick's first target. The answer is what the pick states.
    let sent_pair = |n: u8, blocks: u64| {
        let mut frame = at_prefill(n, WireModes::NONE, None);
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.block_hashes = (1..=blocks).collect();
        facts.hash_kind = proto::HashKind::Token.into();
        facts.prompt_tokens = (blocks * 16).try_into().expect("a prompt of thousands");
        let (decision, lease, issued) = leased_pair(&store, &objects, frame, now);
        assert!(issued.is_some(), "issued with its prefill");
        for side in [proto::Side::Prefill, proto::Side::Decode] {
            let word = sent(&lease, side, 0);
            lifecycle::dispatched(&store, &hand, &word, now).expect("the frame reads");
        }
        decision.pick().expect("a pair's pick").overlap()
    };
    let tokens = |worker: WorkerId| {
        let count = store.deciding(|world| Arc::clone(&world.spec().engine().sent_credits[0]));
        let row = Candidate {
            id: worker,
            ..Candidate::default()
        };
        count.read(&RequestFacts::default(), &row).tokens
    };
    let first = sent_pair(1, 256);
    assert_eq!(first.blocks, 0, "nobody holds the first prompt: {first:?}");
    assert_eq!((tokens(prefill), tokens(decode)), (4_096, 4_096));
    let second = sent_pair(2, 512);
    let held = (second.blocks, second.of);
    assert_eq!(held, (256, 512), "its prefill holds the head: {second:?}");
    assert_eq!(tokens(prefill), 4_096 + 4_096, "the half left");
    assert_eq!(tokens(decode), 4_096 + 8_192, "a decode counts whole");
}

/// The stock pair of the presets `live`, the prefills' then the decodes',
/// as generation 1 with this build's own stages. A twin of the `random`
/// preset's profile is named as each side's shadow.
pub(super) fn shadowed_pair(live: [&str; 2]) -> AppliedSpec {
    staged(&shadowed_document(live), &StageRegistry::builtin())
}

/// The document of [`shadowed_pair`].
fn shadowed_document(live: [&str; 2]) -> PolicySpec {
    let [prefill, decode] = live;
    let mut document = PolicySpec::pair_presets(prefill, decode).expect("presets of this build");
    document.generation = 1;
    let next = PolicySpec::preset("random").expect("a preset of this build");
    let next = next.profiles.into_values().next();
    let next = next.expect("the preset's profile");
    document.profiles.insert("next".into(), next);
    let sides = ["prefill", "decode"].map(|side| (side.to_owned(), "next".to_owned()));
    document.bindings[0].shadow = Some(ShadowSpec::Sides(sides.into_iter().collect()));
    document
}

/// [`shadowed_pair`] of the `random` presets, its pair binding stated
/// twice. A prompt of `long` token ids or more pairs under the first
/// binding, and a prompt within `rest` under the second: with no bounds,
/// every other request. `named` says which of the two names its sides'
/// shadows, the first then the second.
pub(super) fn shadowed_by_size(
    named: [bool; 2],
    long: u32,
    rest: Option<Bounds<u32>>,
) -> AppliedSpec {
    let mut document = shadowed_document(["random", "random"]);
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

/// The counts of the shadows of the first binding's pairs as the store's
/// scrape reads them (`MemoryStore::shadow_growth`): the prefill's and the
/// decode's beside a pair's first decision, then the decode's beside a
/// decode decided again. Each is agreed, another target, another outcome,
/// skipped. The singles' table counts in no case here.
pub(super) fn shadow_kinds(store: &MemoryStore) -> [[u64; 4]; 3] {
    shadow_kinds_of(store, 0)
}

/// [`shadow_kinds`] of the pairs of the binding at `binding`, the one
/// binding of the document that names a shadow: the scrape reads no count
/// of another.
pub(super) fn shadow_kinds_of(store: &MemoryStore, binding: u32) -> [[u64; 4]; 3] {
    let mut kinds = [[0; 4]; 3];
    store.shadow_growth(&mut ShadowsRead::default(), |count, _| {
        let side = match count.side {
            ShadowSide::Prefill => 0,
            ShadowSide::Decode => 1,
            ShadowSide::DecodeAgain => 2,
            other => return assert_eq!(count.count, 0, "{other:?} counts none"),
        };
        assert_eq!(count.binding, binding, "the one binding's");
        kinds[side][count.kind.index()] = count.count;
    });
    kinds
}

/// [`shadow_kinds`] of a pair's first decisions, the prefill's then the
/// decode's, in a case that decides no decode again: that table counts
/// none.
fn side_kinds(store: &MemoryStore) -> [[u64; 4]; 2] {
    let [prefill, decode, again] = shadow_kinds(store);
    assert_eq!(again, [0; 4], "no decode is decided again");
    [prefill, decode]
}

/// The store's word on the filing of a pair's answer: the prefill side's
/// lease, then the decode side's where it was issued, and none for a shed.
type Filed = Result<Option<(Lease, Option<Lease>)>, LeaseRefused>;

/// One frame of [`GATEWAY`]'s decided and its answer filed under `term`,
/// as a deciding thread does both under one load of the world: the
/// decision, and the store's word on its filing. The load monitor
/// published nothing.
fn filed_pair(
    store: &MemoryStore,
    objects: &Objects<Members>,
    frame: proto::DecideRequest,
    term: u64,
    now: Instant,
) -> (Decision, Filed) {
    let request = Checked::new(frame).expect("a frame the record holds");
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let unread = Arc::new(LoadSnapshot::default());
    store.deciding(|world| {
        let decided = decide_pair(store, world, objects, &taken, &mut frames, &unread, &own);
        let (decision, booked) = decided.expect("the engine decides");
        let filed = issue_pair(store, world, &taken, term, &decision, booked);
        (decision, filed)
    })
}

/// A pair's frame decided under a document whose pair binding names a
/// shadow for each side has each side decided once more by it, behind the
/// live pair. What the two said is counted where a single's shadow is:
/// behind a filing that stands, each word under its side, and behind a
/// shed, which files none. The decision alone counts nothing, and neither
/// does a decision whose filing the store refuses.
///
/// Over one worker a side each shadow agrees with its live side. Beside a
/// pair its profiles shed no side is asked, and each is said as skipped.
#[test]
fn a_served_pairs_side_shadows_are_counted_behind_its_filing_and_a_shed() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(shadowed_pair(["random", "random"]))
        .expect("above the unbound start");
    MemoryStore::set_term(&store, 1);
    let prefill = side_member(&store, &objects, "p0", Role::Prefill, None);
    let decode = side_member(&store, &objects, "d0", Role::Decode, None);
    let now = Instant::now();
    let frame = |n| at_prefill(n, WireModes::NONE, None);
    // The decision alone: its words wait for a filing.
    let alone = served_pair(&store, &objects, frame(1), GATEWAY, now);
    assert_eq!(pairs_of(&alone), [(prefill, decode)]);
    assert_eq!(side_kinds(&store), [[0; 4]; 2]);
    // The store stands under term 1 and refuses a filing under another.
    let (decision, refused) = filed_pair(&store, &objects, frame(2), 2, now);
    assert_eq!(pairs_of(&decision), [(prefill, decode)]);
    assert!(refused.is_err(), "{refused:?}");
    assert_eq!(side_kinds(&store), [[0; 4]; 2]);
    // A filing that stands counts each side's word once.
    let (_, filed) = filed_pair(&store, &objects, frame(3), 1, now);
    assert!(matches!(filed, Ok(Some(_))), "{filed:?}");
    assert_eq!(side_kinds(&store), [[1, 0, 0, 0]; 2]);
    // The gateway vetoes the one decode, and the pair's profiles shed.
    store.gateway_veto(GATEWAY, decode, Some(now + Duration::from_secs(60)));
    let (shed, filed) = filed_pair(&store, &objects, frame(4), 1, now);
    assert!(matches!(shed, Decision::Shed(_)), "{shed:?}");
    assert!(matches!(filed, Ok(None)), "{filed:?}");
    assert_eq!(side_kinds(&store), [[1, 0, 0, 1]; 2]);
}

/// A pair's frame that names its worker lends the same room, whichever
/// way it goes to its answer: the engine's decision is asked its sides'
/// shadows, and the filing counts them. Under a pair no side of which
/// reads the number, the frame is decided as one that names no worker.
/// Under two hash rings the decision is held to the pair the number
/// reaches. Under a ring on the decode's side alone the number names the
/// decode.
#[test]
fn a_served_pair_that_names_its_worker_has_its_side_shadows_counted_too() {
    let ring = "consistent_hashing";
    for live in [["random", "random"], [ring, ring], ["round_robin", ring]] {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        store
            .apply(shadowed_pair(live))
            .expect("above the unbound start");
        MemoryStore::set_term(&store, 1);
        let prefill = side_member(&store, &objects, "p0", Role::Prefill, None);
        let decode = side_member(&store, &objects, "d0", Role::Decode, None);
        let mut frame = at_prefill(1, WireModes::NONE, None);
        frame.named_worker = Some(0);
        let (decision, filed) = filed_pair(&store, &objects, frame, 1, Instant::now());
        assert_eq!(pairs_of(&decision), [(prefill, decode)], "{live:?}");
        assert!(matches!(filed, Ok(Some(_))), "{live:?}: {filed:?}");
        assert_eq!(side_kinds(&store), [[1, 0, 0, 0]; 2], "{live:?}");
    }
}

/// Under a document that names no shadow a pair's frame is decided and
/// filed as before, and the store's scrape is told no count.
#[test]
fn a_served_pair_under_a_document_that_names_no_shadow_counts_none() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(stock_pair_plan())
        .expect("above the unbound start");
    MemoryStore::set_term(&store, 1);
    let prefill = side_member(&store, &objects, "p0", Role::Prefill, None);
    let decode = side_member(&store, &objects, "d0", Role::Decode, None);
    let frame = at_prefill(1, WireModes::NONE, None);
    let (decision, filed) = filed_pair(&store, &objects, frame, 1, Instant::now());
    assert_eq!(pairs_of(&decision), [(prefill, decode)]);
    assert!(matches!(filed, Ok(Some(_))), "{filed:?}");
    let mut told = 0;
    store.shadow_growth(&mut ShadowsRead::default(), |_, _| told += 1);
    assert_eq!(told, 0, "no binding names a shadow");
}

/// A pair with a list that holds no worker is answered ahead of the pair's
/// decision: no side's shadow is asked, and none is counted. A host's own
/// process hands such a pair to its profiles, which shed it, and counts
/// each named side as skipped.
#[test]
fn a_served_pair_with_a_list_that_holds_no_worker_counts_no_side() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(shadowed_pair(["random", "random"]))
        .expect("above the unbound start");
    MemoryStore::set_term(&store, 1);
    side_member(&store, &objects, "p0", Role::Prefill, None);
    let frame = at_prefill(1, WireModes::NONE, None);
    let (shed, filed) = filed_pair(&store, &objects, frame, 1, Instant::now());
    assert!(matches!(shed, Decision::Shed(_)), "{shed:?}");
    assert!(matches!(filed, Ok(None)), "{filed:?}");
    assert_eq!(side_kinds(&store), [[0; 4]; 2]);
}
