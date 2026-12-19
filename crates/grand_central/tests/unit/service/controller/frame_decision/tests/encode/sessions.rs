//! The sessions rule runs on the pair in the decision entry that issues no lease.
//! With an in-flight cap, each side reads its own session's count from filed leases.
//! The rule leaves item placement to the encode profile.

use std::{sync::Arc, time::Instant};

use parking_lot::Mutex;
use smg_worker::load::state::LoadSnapshot;

use super::{
    super::{file, file_of, keyed, keys_on, leased_call, pins_of, sent, Lists},
    encode_frame, encoders_of, holder, member, pairs_of, shed_of, staged, taken_at, Checked,
    FrameBuffers, Part, GATEWAY,
};
use crate::{
    document::{
        applied::AppliedSpec,
        spec::{Assignment, PolicySpec, SessionsSpec},
    },
    engine::{
        decision::Decision,
        framework::Filter,
        sticky_sessions::SessionVerdict,
        view::{Candidate, Constraints, Phase, RequestFacts, Role, WorkerId},
    },
    service::{
        controller::{
            decision_slots::tests::encode::PUSHING,
            frame_decision::{decide_encode, filing::issue_pair},
            lifecycle::{self, tests::open},
            wire,
        },
        proto,
    },
    stages::registry::StageRegistry,
    store::MemoryStore,
    tracking::lease::{Lease, LeaseId, ReleaseReason},
    worker_host::{Members, Objects},
};

/// The rule starts uncapped (65535) before `set` configures it.
fn ruled_encode_plan_in(
    catalog: &StageRegistry,
    filters: &str,
    set: impl FnOnce(&mut SessionsSpec),
) -> AppliedSpec {
    let document = format!(
        r#"{{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "view": {{ "headers": ["x-session-id"] }},
          "profiles": {{
            "encoders": {{ "filter": {filters}, "pick": "random" }},
            "prefills": {{ "filter": {filters}, "pick": "random" }},
            "decodes": {{ "filter": {filters}, "pick": "random" }}
          }},
          "sessions": {{ "sticky": {{ "sticky_header": "x-session-id", "inflight_cap": 65535 }} }},
          "bindings": [
            {{ "plan": "epd",
              "profile": {{ "encode": "encoders", "prefill": "prefills", "decode": "decodes" }},
              "sessions": "sticky" }}
          ]
        }}"#
    );
    let mut document: PolicySpec =
        serde_json::from_str(&document).expect("a document of this build");
    let rule = document.rule_mut(0);
    set(rule.expect("the binding's rule"));
    staged(&document, catalog)
}

fn ruled_encode_plan(assignment: Assignment, cap: u16) -> AppliedSpec {
    let catalog = StageRegistry::builtin();
    ruled_encode_plan_in(&catalog, r#"["healthy"]"#, |rule| {
        (rule.assignment, rule.inflight_cap) = (assignment, cap);
    })
}

/// The prefill lease comes first. A decode lease appears only when issued with it.
type Filed = Option<(Lease, Option<Lease>)>;

/// As on a deciding thread, decision and filing share one store snapshot.
/// This fixture uses term 1 and an empty load snapshot.
pub(super) fn leased_encode(
    store: &MemoryStore,
    objects: &Objects<Members>,
    frame: proto::DecideRequest,
    now: Instant,
) -> (Decision, Vec<WorkerId>, Filed) {
    let request = Checked::new(frame).expect("a frame the record holds");
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let (decision, filed) = {
        let taken = taken_at(&request, GATEWAY, (now, now), None);
        store.deciding(|world| {
            let decided = decide_encode(store, world, objects, &taken, &mut frames, &loads, &own);
            let (decision, booked) = decided.expect("the engine decides");
            let filed = issue_pair(store, world, objects, &taken, 1, &decision, booked);
            (decision, filed.expect("the store's own term"))
        })
    };
    let (id, placed) = frames.answered(request, &decision);
    let answer = wire::decided(id, 1, &decision, None, placed, None);
    (decision, encoders_of(answer.encode.as_ref()), filed)
}

/// Dispatch to the first target pins each side's claimed key there.
fn sent_both(store: &MemoryStore, prefill: &Lease, now: Instant) {
    let hand = open(store, GATEWAY);
    for side in [proto::Side::Prefill, proto::Side::Decode] {
        let own = sent(prefill, side, 0);
        lifecycle::dispatched(store, &hand, &own, now).expect("the frame reads");
    }
}

#[test]
fn a_served_encode_requests_key_follows_its_pins_with_an_item_and_with_none() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(ruled_encode_plan(Assignment::Delegate, u16::MAX))
        .expect("above the unbound start");
    let sides = [
        (Role::Prefill, ["p0", "p1", "p2"]),
        (Role::Decode, ["d0", "d1", "d2"]),
    ];
    for (role, names) in sides {
        for name in names {
            member(&store, &objects, name, role, PUSHING);
        }
    }
    let e = member(&store, &objects, "e0", Role::Encode, PUSHING);
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let leased = |n: u8, items: u64| {
        let frame = keyed(encode_frame(n, items), 7);
        let (decision, encoders, filed) = leased_encode(&store, &objects, frame, now);
        let (prefill, decode) = filed.expect("a pick");
        let decode = decode.expect("issued with its prefill");
        let verdicts = (prefill.session_verdict, decode.session_verdict);
        (pairs_of(&decision)[0], encoders, verdicts, prefill)
    };
    let (first, encoders, claims, prefill) = leased(1, 1);
    let claimed = (
        SessionVerdict::Claimed(first.0),
        SessionVerdict::Claimed(first.1),
    );
    assert_eq!((encoders, claims), (vec![e], claimed));
    sent_both(&store, &prefill, now);
    let pinned = (SessionVerdict::Pinned, SessionVerdict::Pinned);
    for n in 2..=17 {
        let items = u64::from(n % 2);
        let (pair, encoders, follows, _) = leased(n, items);
        assert_eq!((pair, follows), (first, pinned), "frame {n}");
        let named = if items == 0 { vec![] } else { vec![e] };
        assert_eq!(encoders, named, "frame {n}: an encoder an item");
    }
}

/// Each row's phase and in-flight request count for the session key.
type Counts = Arc<Mutex<Vec<(Phase, u16)>>>;

#[derive(Debug)]
struct ReadsCounts(Counts);

impl Filter for ReadsCounts {
    fn name(&self) -> &'static str {
        "reads-counts"
    }

    fn keep(&self, facts: &RequestFacts<'_>, row: &Candidate, _: &Constraints<'_>) -> bool {
        self.0.lock().push((facts.phase, row.session_in_flight));
        true
    }
}

#[test]
fn a_served_encode_request_hands_each_sides_key_on_at_its_rules_cap() {
    let counts = Counts::default();
    let kept = Arc::clone(&counts);
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter("reads-counts", move || {
            Box::new(ReadsCounts(Arc::clone(&kept)))
        })
        .expect("a free filter name");
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    // At the cap, `MinLoad` favors the worker with fewer requests on each side.
    let plan = ruled_encode_plan_in(&catalog, r#"["healthy", "reads-counts"]"#, |rule| {
        (rule.assignment, rule.inflight_cap) = (Assignment::MinLoad, 2);
    });
    store.apply(plan).expect("above the unbound start");
    for (role, names) in [(Role::Prefill, ["p0", "p1"]), (Role::Decode, ["d0", "d1"])] {
        for name in names {
            member(&store, &objects, name, role, PUSHING);
        }
    }
    let e = member(&store, &objects, "e0", Role::Encode, PUSHING);
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let leased = |n: u8| {
        counts.lock().clear();
        let frame = keyed(encode_frame(n, 1), 7);
        let (decision, encoders, filed) = leased_encode(&store, &objects, frame, now);
        assert_eq!(encoders, [e], "frame {n}");
        let (prefill, decode) = filed.expect("a pick");
        let decode = decode.expect("issued with its prefill");
        let verdicts = (prefill.session_verdict, decode.session_verdict);
        (pairs_of(&decision)[0], verdicts, prefill, decode)
    };
    let most = || {
        [Phase::Prefill, Phase::Decode, Phase::Encode].map(|phase| {
            let seen = counts.lock();
            let of_phase = seen.iter().filter(|row| row.0 == phase).map(|row| row.1);
            of_phase.max()
        })
    };
    let (first, claims, prefill, decode) = leased(1);
    let claimed = (
        SessionVerdict::Claimed(first.0),
        SessionVerdict::Claimed(first.1),
    );
    assert_eq!((claims, most()), (claimed, [Some(0); 3]));
    sent_both(&store, &prefill, now);
    // Even at the cap under both sessions, the encoder's rows must report zero.
    let sessions = [prefill.session, decode.session];
    for (id, session) in (1..).zip(sessions.into_iter().chain(sessions)) {
        file_of(&store, id, e, session, now);
    }
    let pinned = (SessionVerdict::Pinned, SessionVerdict::Pinned);
    let (second, stays, ..) = leased(2);
    assert_eq!((second, stays), (first, pinned));
    assert_eq!(most(), [Some(1), Some(1), Some(0)], "one a side");
    // The pins move at the decision, before either side dispatches the third request.
    let (third, respills, prefill, decode) = leased(3);
    assert!(
        third.0 != first.0 && third.1 != first.1,
        "{first:?} {third:?}"
    );
    assert_eq!(respills, (SessionVerdict::Respill, SessionVerdict::Respill));
    assert_eq!(most(), [Some(2), Some(2), Some(0)], "the cap a side");
    let pins = [prefill.session, decode.session].map(|session| pins_of(&store, session));
    let moved = [Some([third.0, first.0]), Some([third.1, first.1])];
    assert_eq!(
        pins, moved,
        "each side's pin, moved where the pair is decided"
    );
    let (fourth, follows, ..) = leased(4);
    assert_eq!((fourth, follows), (third, pinned));
}

/// `MinGroup` favors the worker with the fewest active keys on each side.
#[test]
fn a_served_encode_requests_keyed_lease_counts_its_key_on_each_sides_worker() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(ruled_encode_plan(Assignment::MinGroup, u16::MAX))
        .expect("above the unbound start");
    let side = |role: Role, names: [&str; 2]| {
        names.map(|name| member(&store, &objects, name, role, PUSHING))
    };
    let [p0, p1] = side(Role::Prefill, ["p0", "p1"]);
    let [d0, d1] = side(Role::Decode, ["d0", "d1"]);
    member(&store, &objects, "e0", Role::Encode, PUSHING);
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let keys = || keys_on(&objects, ["p0", "p1", "d0", "d1", "e0"]);
    let made = |pairs: &[(WorkerId, WorkerId)]| {
        let carried = |id| {
            let carrying = pairs.iter().filter(|pair| pair.0 == id || pair.1 == id);
            carrying.count()
        };
        let [a, b, c, d] = [p0, p1, d0, d1].map(carried);
        [a, b, c, d, 0]
    };
    let leased = |n: u8, key: Option<u64>| {
        let frame = encode_frame(n, 1);
        let frame = match key {
            Some(key) => keyed(frame, key),
            None => frame,
        };
        let (decision, _, filed) = leased_encode(&store, &objects, frame, now);
        let (prefill, _) = filed.expect("a pick");
        (pairs_of(&decision)[0], prefill.id)
    };
    let released = |lease: LeaseId| {
        let gone = ReleaseReason::ClientGone;
        assert!(MemoryStore::released(&store, GATEWAY, lease, None, gone));
    };
    let (_, keyless) = leased(1, None);
    assert_eq!(keys(), [0; 5], "a request with no key counts for none");
    released(keyless);
    let (first, held) = leased(2, Some(7));
    assert_eq!(keys(), made(&[first]), "a key on each side's worker");
    let (second, _) = leased(3, Some(8));
    let apart = second.0 != first.0 && second.1 != first.1;
    assert!(apart, "{first:?} {second:?}");
    assert_eq!(keys(), [1, 1, 1, 1, 0]);
    released(held);
    assert_eq!(keys(), made(&[second]), "the released request's key left");
    let (third, _) = leased(4, Some(9));
    assert_eq!(third, first);
}

/// `encode_frame` puts the item number above the low byte of the key hash.
#[derive(Debug)]
struct RefusesTheSecondItem;

impl Filter for RefusesTheSecondItem {
    fn name(&self) -> &'static str {
        "refuses-the-second-item"
    }

    fn keep(&self, facts: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        facts.phase != Phase::Encode || facts.session_key.hash >> 8 != 2
    }
}

/// If the second item fails after the first was placed, both session claims must unwind.
#[test]
fn a_served_encode_request_an_item_turns_away_gives_its_keys_claims_back() {
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter("refuses-the-second-item", || Box::new(RefusesTheSecondItem))
        .expect("a free filter name");
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let filters = r#"["healthy", "refuses-the-second-item"]"#;
    let plan = ruled_encode_plan_in(&catalog, filters, |rule| {
        rule.assignment = Assignment::MinLoad;
    });
    store.apply(plan).expect("above the unbound start");
    let side = |role: Role, names: [&str; 2]| {
        names.map(|name| member(&store, &objects, name, role, PUSHING))
    };
    let [p0, p1] = side(Role::Prefill, ["p0", "p1"]);
    let [d0, d1] = side(Role::Decode, ["d0", "d1"]);
    member(&store, &objects, "e0", Role::Encode, PUSHING);
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    for (id, target) in (1..).zip([p1, d1]) {
        file(&store, id, target, now);
    }
    let asked = |n: u8, items: u64| {
        let frame = keyed(encode_frame(n, items), 7);
        leased_encode(&store, &objects, frame, now)
    };
    let (turned, encoders, filed) = asked(1, 2);
    let stage = shed_of(&turned).map(|shed| shed.1);
    assert_eq!(stage, Some("refuses-the-second-item"));
    assert_eq!((encoders, filed), (vec![], None), "nothing is filed");
    let sessions = {
        let frame = keyed(encode_frame(9, 1), 7);
        let request = Checked::new(frame).expect("a frame the record holds");
        let mut lists = Lists::default();
        let read = lists.of(&request);
        let facts = request.facts(&read, 0, 0);
        [Phase::Prefill, Phase::Decode].map(|phase| RequestFacts { phase, ..facts }.session())
    };
    let unpinned = [WorkerId(0); 2];
    let pins = sessions.map(|session| pins_of(&store, session).unwrap_or(unpinned));
    assert_eq!(pins, [unpinned; 2], "the claims are given back");
    // Reverse the load so a stale claim would act like a pin and override the new choice.
    for (id, target) in (3..).zip([p0, p0, d0, d0]) {
        file(&store, id, target, now);
    }
    let (next, _, filed) = asked(2, 1);
    let (prefill, decode) = filed.expect("a pick");
    let decode = decode.expect("issued with its prefill");
    assert_eq!([prefill.session, decode.session], sessions);
    assert_eq!(pairs_of(&next).first(), Some(&(p1, d1)), "placed again");
    let claims = (prefill.session_verdict, decode.session_verdict);
    let claimed = (SessionVerdict::Claimed(p1), SessionVerdict::Claimed(d1));
    assert_eq!(claims, claimed, "the key followed a pair it never reached");
}

/// A chosen decode adds no in-flight request. Its key counts where the later call issues it.
#[test]
fn a_decode_call_behind_an_encode_request_hands_its_sides_key_on_at_its_rules_cap() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(ruled_encode_plan(Assignment::MinLoad, 2))
        .expect("above the unbound start");
    let p = member(&store, &objects, "p0", Role::Prefill, PUSHING);
    let decodes = ["d0", "d1"].map(|name| member(&store, &objects, name, Role::Decode, PUSHING));
    member(&store, &objects, "e0", Role::Encode, PUSHING);
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let leased = |n: u8, later: bool| {
        let mut frame = keyed(encode_frame(n, 1), 7);
        frame.decode_later = later;
        let (decision, _, filed) = leased_encode(&store, &objects, frame, now);
        let (prefill, decode) = filed.expect("a pick");
        assert_eq!(decode.is_none(), later, "frame {n}");
        (pairs_of(&decision)[0], prefill)
    };
    let (first, whole) = leased(1, false);
    sent_both(&store, &whole, now);
    let (second, held) = leased(2, true);
    assert_eq!(second, first);
    let hand = open(&store, GATEWAY);
    let own = sent(&held, proto::Side::Prefill, 0);
    lifecycle::dispatched(&store, &hand, &own, now).expect("the frame reads");
    // Only the first and third requests count toward the decode cap when the call arrives.
    let (third, _) = leased(3, false);
    assert_eq!(third, first);
    let other = usize::from(first.1 == decodes[0]);
    let keys = || keys_on(&objects, ["d0", "d1"]);
    let mut counted = [1, 1];
    counted[other] = 0;
    assert_eq!(keys(), counted, "the key's decode alone");
    let mut call = keyed(encode_frame(4, 0), 7);
    (call.encode, call.decode_of) = (None, Some(held.id.0));
    let (again, issued) = leased_call(&store, &objects, call, now);
    let placed = [(p, decodes[other])];
    assert_eq!(pairs_of(&again), placed, "the call is placed again");
    let (side, _) = issued.expect("a pick's issue");
    assert_eq!(side.session_verdict, SessionVerdict::Respill);
    let moved = Some([decodes[other], first.1]);
    assert_eq!(pins_of(&store, side.session), moved);
    assert_eq!(keys(), [1, 1], "the call's issue, on the decode it picked");
}
