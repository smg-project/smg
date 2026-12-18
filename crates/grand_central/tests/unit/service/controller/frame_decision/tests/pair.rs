//! Controller tests for `decide_pair` and `issue_pair`. On a pick at prefill, the controller
//! files a deferred decode as chosen without booking its worker.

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

/// Different positions on each side expose a veto or reachability check using the wrong list.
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

/// Both least-load scorers read the same snapshot. With no reports here, no pair stands out.
#[test]
fn a_pairs_sides_read_the_reports_of_the_snapshot_their_request_is_given() {
    let document = r#"{
      "apiVersion": "smg.policy/v1",
      "generation": 1,
      "profiles": {
        "side": { "filter": ["healthy"], "score": ["least-load"], "pick": "best" }
      },
      "bindings": [
        { "plan": "pd-pair",
          "profile": { "prefill": "side", "decode": "side" } }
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

/// The gateway waits for prefill to reply. Issuing the decode under the store's turn adds one
/// request before dispatch, as the classic least-load policy credits its winner at pick time.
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
    // Both frames follow the sample, so the first credit still competes with one queued token.
    let now = Instant::now() + Duration::from_millis(10);
    let leased = |n: u8| -> (WorkerId, WorkerId) {
        let frame = at_prefill(n, WireModes::NONE, None);
        let (decision, ..) = leased_pair_reading(&store, &objects, frame, now, &loads);
        *pairs_of(&decision).first().expect("a pick")
    };
    assert_eq!(leased(7), (prefill, decodes[0]));
    assert_eq!(leased(8), (prefill, decodes[1]));
}

/// Last resort lifts doubts covering a whole side. It never lifts a gateway's hold.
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

/// An unserved model or missing side gives the empty fleet result. Otherwise, a stage that
/// empties a dialed side causes a shed even if the gateway dials no worker on the other side.
#[test]
fn a_pairs_frame_answers_a_side_with_no_worker_then_one_emptied_then_one_not_dialed() {
    let now = Instant::now();
    // Use the engine's empty fleet answer as the baseline for absent or unreachable workers.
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
    // Neither incompatible wires nor a zero hint on the remaining side changes this result.
    let lone: [(bool, &[Option<GatewayId>]); 2] = [(true, &[]), (false, &[None])];
    for (prefill, decodes) in lone {
        for (wires, hint) in [(WireModes::NONE, None), (grpc, None), (http, Some(0))] {
            let (answer, over_none) = answered(prefill, decodes, wires, hint);
            assert_eq!(shed_of(&answer), over_none, "{wires:?}, a hint of {hint:?}");
        }
    }
    // Here the undialed decode gives the empty fleet result only if the prefill passes filtering.
    let theirs = [Some(OTHER)];
    let wires = Some((ShedReason::NoEndpoints, WIRES));
    assert_eq!(shed_of(&answered(true, &theirs, grpc, None).0), wires);
    let hinted = Some((ShedReason::NoEndpoints, SUBSET_HINT));
    assert_eq!(shed_of(&answered(true, &theirs, http, Some(0)).0), hinted);
    let (answer, over_none) = answered(true, &theirs, http, None);
    assert_eq!(shed_of(&answer), over_none);
    let (answer, _) = answered(true, &[None], http, None);
    assert!(matches!(answer, Decision::Pick(_)), "{answer:?}");
    let (answer, over_none) = answered(false, &[], WireModes::NONE, None);
    assert_eq!(shed_of(&answer), over_none);
}

/// Issued sides share a lease ID and prompt count. With a plain key, each session must match
/// what the frame reader derives for that phase of the same conversation.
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
    let session_at = |phase: proto::Phase| {
        let request = Checked::new(framed(9, phase)).expect("a frame the record holds");
        let mut lists = Lists::default();
        let read = lists.of(&request);
        request.facts(&read, 0, 0).session()
    };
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

    let (prefill, decode) = leased(2, true);
    assert_eq!(counts(), by_id(&[p, d], &[1, 1]));
    assert_eq!(decode, None, "the answer carries the prefill's lease alone");
    let chosen = (Some(DecodeMark), Some(LeaseState::Chosen));
    assert_eq!(side_on_file(&prefill), chosen);
    assert_eq!(MemoryStore::live(&store, GATEWAY), 2);

    leased(3, false);
    assert_eq!(counts(), by_id(&[p, d], &[2, 1]));
}

/// At the store's term, a deferred decode need not be listed. The prefill still must be.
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
                issue_pair(&store, world, &objects, &taken, term, &decision, booked).err()
            })
        };
        let by_term = || [refused(1, false), refused(3, false)];
        assert_eq!(by_term(), [behind, ahead], "a member's");
        // Bypass the holder so the object survives removal from the current world and store table.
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

/// When the decision's snapshot lists both workers, issuing both sides skips the store lookup
/// that would miss a worker removed after the read.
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
            let gone = if prefill_gone { p } else { d };
            let row = objects.read_row(gone).expect("the row");
            store.remove_handed(row).expect("removed");
            assert!(!store.lists(gone), "the store lists it");
            assert!(world.lists(p) && world.lists(d), "the decision's world");
            assert_eq!([p, d].map(|id| load_of(&objects, id)), [0, 0]);
            issue_pair(&store, world, &objects, &taken, 1, &decision, booked)
        });
        let (prefill, decode) = filed.expect("the store files it").expect("a pick");
        let decode = decode.expect("issued with its prefill");
        assert_eq!((prefill.booked, decode.booked), (p, d));
        assert_eq!([p, d].map(|id| load_of(&objects, id)), [1, 1]);
    }
}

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

/// With a decision slot lent, apply pending lease reports across files first if either side
/// may refuse on them. Otherwise the other file handles its own pending frame.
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

/// The worker offers `transport` for KV transfer and supplies `stated` for hard demands.
pub(super) fn paired_member(
    store: &MemoryStore,
    objects: &Objects<Members>,
    name: &str,
    role: Role,
    transport: &str,
    stated: DemandFacts<()>,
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

/// Controller registrations can state a prepared-input contract by label without a descriptor.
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

/// Stock pairing requires matching KV transports here. Turning it off allows either transport
/// when no prepared-input contract is stated. Contract mismatches still exclude partners.
#[test]
fn a_pair_and_its_decode_call_pair_by_the_classes_of_the_documents_pairing() {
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
                {{ "plan": "pd-pair",
                  "profile": {{ "prefill": "side", "decode": "side" }} }}
              ]
            }}"#
        );
        let document: PolicySpec =
            serde_json::from_str(&document).expect("a document of this build");
        staged(&document, &StageRegistry::builtin())
    };
    let now = Instant::now();
    let unread = Arc::new(LoadSnapshot::default());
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
        let (sides, same, _) = named(pairing, contract_member);
        let one = [BTreeSet::from([same]), BTreeSet::from([same])];
        assert_eq!(sides, one, "{pairing:?}");
        // With no matching contract, the shed names the stage and omits the contract.
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        store.apply(plan(pairing)).expect("above the unbound start");
        contract_member(&store, &objects, "p0", Role::Prefill, "a");
        contract_member(&store, &objects, "d1", Role::Decode, "b");
        let frame = at_prefill(1, WireModes::NONE, None);
        let answer = served_pair(&store, &objects, frame, GATEWAY, now);
        let shed = Some((ShedReason::NoEndpoints, PARTNERED));
        assert_eq!(shed_of(&answer), shed, "{pairing:?}");

        // The patch changes the leased prefill row. Even with a new matching partner, the call
        // issues nothing, so the gateway sends the original decode to consume the prepared input.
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

/// Returns the prefill and chosen decode IDs with the lease ID after prefill dispatch.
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

/// The lease pins the entire prefill row revision. A priority patch changes it even though
/// pairing facts stay the same. Status changes leave the revision intact.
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
    let call = |store: &MemoryStore, objects: &Objects<Members>, lease| {
        let frame = at_call(1, lease, WireModes::NONE, None);
        let (call, issued) = leased_call(store, objects, frame, now);
        let decodes = pairs_of(&call).into_iter().map(|pair| pair.1);
        let decodes: Vec<WorkerId> = decodes.collect();
        (decodes, shed_of(&call), issued.is_some())
    };
    let gone = Some((ShedReason::NoEndpoints, PREFILL_GONE));

    let (store, objects, [_, first], lease) = bed();
    assert_eq!(call(&store, &objects, lease), (vec![first], None, true));

    let (store, objects, [p, _], lease) = bed();
    let priority = WorkerPatch {
        priority: Some(7),
        ..WorkerPatch::default()
    };
    patched(&store, &objects, p, priority);
    assert_eq!(call(&store, &objects, lease), (vec![], gone, false));

    let (store, objects, [p, first], lease) = bed();
    stand(&objects, &store, p, WorkerStatus::NotReady);
    stand(&objects, &store, p, WorkerStatus::Ready);
    assert_eq!(call(&store, &objects, lease), (vec![first], None, true));

    // Patching decode labels leaves the prefill revision intact. The call uses current partners.
    let (store, objects, [_, first], lease) = bed();
    patched(&store, &objects, first, stating("b"));
    let joined = contract_member(&store, &objects, "d1", Role::Decode, "a");
    assert_eq!(call(&store, &objects, lease), (vec![joined], None, true));

    // A new leader restoring a gateway page has no prefill row word. The call must fail
    // even for an unchanged row, leaving the pair's original decode in place.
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
    let word = held.expect("the laid pair takes a decode side").prefill_row;
    assert_eq!(word, 0, "a page states no word");
    assert_eq!(call(&store, &objects, lease), (vec![], gone, false));
    patched(&store, &objects, p, stating("b"));
    contract_member(&store, &objects, "d1", Role::Decode, "b");
    assert_eq!(call(&store, &objects, lease), (vec![], gone, false));

    // For a listed prefill, `row_moved` rejects a missing or mismatched word even if the place
    // hint is absent or invalid. The engine handles a prefill missing from the list.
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
    // After a rewrite, `row_word` returns `ROW_MOVED` for the old object. No row has that word.
    patched(&store, &objects, p, stating("b"));
    assert_eq!(word_at(p, Some(0)), Some(ROW_MOVED));
}

/// An empty `kind` leaves the registered gRPC runtime unknown.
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

/// Both wires share a table per model. Each follows gateway order, with known runtimes first
/// on gRPC and no runtime preference on HTTP. Gateway placement uses a single wire.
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
    // With both wires or none specified, any open HTTP pair here also outranks unknown gRPC.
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
            { "plan": "pd-pair",
              "profile": { "prefill": "prefills", "decode": "decodes" } },
            { "profile": "prefills" }
          ]
        }"#;
    let document: PolicySpec = serde_json::from_str(document).expect("a document of this build");
    AppliedSpec::validate(&document).expect("the document validates")
}

/// With `uncached_credit`, the prefill record passes the pick's overlap to dispatch.
/// The pick gives no such credit to the decode, which counts the full prompt.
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
    // Shared block hashes make the first prompt the head of the second. Each block has 16 tokens.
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

/// Generation 1 uses `live` in prefill, decode order and a copy of `random` for both shadows.
pub(super) fn shadowed_pair(live: [&str; 2]) -> AppliedSpec {
    staged(&shadowed_document(live), &StageRegistry::builtin())
}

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

/// `named` enables shadows in binding order. The first takes prompts of at least `long` tokens.
/// The second takes the remainder within `rest`, all remaining prompts if unbounded.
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

/// `shadow_kinds_of` for the first binding.
pub(super) fn shadow_kinds(store: &MemoryStore) -> [[u64; 4]; 3] {
    shadow_kinds_of(store, 0)
}

/// `binding` must be the sole binding with shadows. Singles count zero. Rows cover prefill,
/// decode and decode again. Columns count agreement, different first target, other outcome
/// and skipped decisions.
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

fn side_kinds(store: &MemoryStore) -> [[u64; 4]; 2] {
    let [prefill, decode, again] = shadow_kinds(store);
    assert_eq!(again, [0; 4], "no decode is decided again");
    [prefill, decode]
}

/// A shed has no lease. A filed pick gives the prefill lease first, then any issued decode.
type Filed = Result<Option<(Lease, Option<Lease>)>, LeaseRefused>;

/// Decide and file under one snapshot with no published load reports.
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
        let filed = issue_pair(store, world, objects, &taken, term, &decision, booked);
        (decision, filed)
    })
}

/// For a live pick, each named shadow runs afterward and counts only if filing succeeds.
/// A profile shed counts both named sides as skipped without running their shadows.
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
    let alone = served_pair(&store, &objects, frame(1), GATEWAY, now);
    assert_eq!(pairs_of(&alone), [(prefill, decode)]);
    assert_eq!(side_kinds(&store), [[0; 4]; 2]);
    let (decision, refused) = filed_pair(&store, &objects, frame(2), 2, now);
    assert_eq!(pairs_of(&decision), [(prefill, decode)]);
    assert!(refused.is_err(), "{refused:?}");
    assert_eq!(side_kinds(&store), [[0; 4]; 2]);
    let (_, filed) = filed_pair(&store, &objects, frame(3), 1, now);
    assert!(matches!(filed, Ok(Some(_))), "{filed:?}");
    assert_eq!(side_kinds(&store), [[1, 0, 0, 0]; 2]);
    store.gateway_veto(GATEWAY, decode, Some(now + Duration::from_secs(60)));
    let (shed, filed) = filed_pair(&store, &objects, frame(4), 1, now);
    assert!(matches!(shed, Decision::Shed(_)), "{shed:?}");
    assert!(matches!(filed, Ok(None)), "{filed:?}");
    assert_eq!(side_kinds(&store), [[1, 0, 0, 1]; 2]);
}

/// Here random ignores the worker number. Two hash rings use it for the pair, and a ring
/// on the decode side alone uses it for that side. All three paths collect side shadows.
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

/// An empty list bypasses the controller's pair decision. An in-process host lets the profiles
/// shed instead and counts each named shadow as skipped.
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
