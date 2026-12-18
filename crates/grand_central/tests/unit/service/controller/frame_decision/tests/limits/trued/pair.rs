//! A token limit charges a pair once. For a pick, the deciding thread holds one charge record
//! for both sides until filing puts it under the lease. Only a successful decode with token
//! counts settles the charge. If the decode never runs, the pair keeps the original charge.

use super::*;
use crate::engine::framework::admission::booked::tests::chosen as chosen_words;

/// Two prefills and two decodes for `PAIRED` under the controller's spec.
fn pair_bed_of(spec: &PolicySpec) -> Bed {
    let store = store_serving(spec);
    let objects = holder(&store);
    for (name, role) in [("p0", Role::Prefill), ("p1", Role::Prefill)] {
        side_member(&store, &objects, name, role, None);
    }
    for (name, role) in [("d0", Role::Decode), ("d1", Role::Decode)] {
        side_member(&store, &objects, name, role, None);
    }
    (store, objects)
}

/// Generation 1 applies `limits` without queuing requests.
pub(super) fn pair_bed(limits: &Value) -> Bed {
    pair_bed_of(&limiting(true, 1, 1.0, limits))
}

/// `size` counts body tokens. Set `later` to defer issuing the decode.
pub(super) fn pair_asking(n: u8, size: u32, later: bool) -> proto::DecideRequest {
    let mut frame = sized(at_prefill(n, WireModes::HTTP, None), size, 0);
    frame.decode_later = later;
    frame
}

/// Term 1 leases, with a decode lease only if issued alongside the prefill.
fn filed_pair((store, objects): &Bed, frame: proto::DecideRequest) -> (Lease, Option<Lease>) {
    let (_, prefill, decode) = leased_pair(store, objects, frame, Instant::now());
    (prefill, decode)
}

/// Counts charge records for pairs whose decode is still chosen.
fn chosen(store: &MemoryStore) -> usize {
    store.with_snapshot(|world| {
        let admitted = world.spec().engine().admitted();
        chosen_words(admitted.expect("an admission is on"))
    })
}

pub(super) fn side_sent(store: &MemoryStore, hand: &Hand, lease: &Lease, side: proto::Side) {
    let frame = sent(lease, side, 0);
    lifecycle::dispatched(store, hand, &frame, Instant::now()).expect("the frame reads");
}

/// Reports a successful completion with prompt and answer token counts, in that order.
pub(super) fn side_ended(
    store: &MemoryStore,
    hand: &Hand,
    (lease, side): (&Lease, proto::Side),
    served: WorkerId,
    (tokens_in, tokens_out): (u32, u32),
) {
    let frame = proto::Completed {
        side: side.into(),
        class: Class::Ok.into(),
        tokens_in,
        tokens_out,
        ..a_completed(lease.id.0, served)
    };
    completed(store, hand, &frame).expect("the frame reads");
}

fn side_given_up(store: &MemoryStore, hand: &Hand, lease: &Lease, side: proto::Side) {
    let frame = proto::Released {
        side: side.into(),
        ..a_released(lease.id.0)
    };
    lifecycle::released(store, hand, &frame).expect("the frame reads");
}

#[test]
fn a_pair_is_trued_up_at_its_decodes_end_and_never_at_its_prefills() {
    let bed = pair_bed(&sixty());
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let (prefill, decode) = filed_pair(&bed, pair_asking(1, 40, false));
    let decode = decode.expect("issued with its prefill");
    let (charged, at_filing) = stands(store);
    side_sent(store, &hand, &prefill, proto::Side::Prefill);
    side_sent(store, &hand, &prefill, proto::Side::Decode);

    let ended = (&prefill, proto::Side::Prefill);
    side_ended(store, &hand, ended, prefill.booked, (10, 0));
    let (at_prefill, kept_past_it) = stands(store);
    let ended = (&prefill, proto::Side::Decode);
    side_ended(store, &hand, ended, decode.booked, (10, 5));
    let (trued, at_end) = stands(store);

    about(charged, 40.0);
    about(at_prefill, 40.0);
    about(trued, 15.0);
    assert_eq!(
        [at_filing, kept_past_it, at_end],
        [1, 1, 0],
        "one word a pair, to its decode's end"
    );
}

/// Prefill completion, prefill release or whole-pair release clears a chosen decode's record.
/// A decode issued with prefill keeps it past prefill completion until its own release if unsent.
#[test]
fn a_pair_whose_decode_never_went_keeps_its_charge() {
    for road in ["its end", "its release", "a release of both sides"] {
        let bed = pair_bed(&sixty());
        let store = &bed.0;
        let hand = open(store, GATEWAY);
        let (prefill, decode) = filed_pair(&bed, pair_asking(1, 40, true));
        assert_eq!(decode, None, "{road}: the decode stands chosen");
        assert_eq!((kept(store), chosen(store)), (1, 1), "{road}");
        match road {
            "its end" => {
                side_sent(store, &hand, &prefill, proto::Side::Prefill);
                let ended = (&prefill, proto::Side::Prefill);
                side_ended(store, &hand, ended, prefill.booked, (10, 5));
            }
            "its release" => side_given_up(store, &hand, &prefill, proto::Side::Prefill),
            _ => say_given_up(store, &hand, &prefill),
        }
        let (spent, kept) = stands(store);
        about(spent, 40.0);
        assert_eq!(kept, 0, "{road}: the prefill's last word takes the word");
    }

    let bed = pair_bed(&sixty());
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let (prefill, decode) = filed_pair(&bed, pair_asking(1, 40, false));
    assert!(decode.is_some(), "issued with its prefill");
    side_sent(store, &hand, &prefill, proto::Side::Prefill);
    let ended = (&prefill, proto::Side::Prefill);
    side_ended(store, &hand, ended, prefill.booked, (10, 5));
    assert_eq!(kept(store), 1, "the decode is still to go");
    side_given_up(store, &hand, &prefill, proto::Side::Decode);
    let (spent, kept) = stands(store);
    about(spent, 40.0);
    assert_eq!(kept, 0, "given up ahead of its send");
}

/// Taking back the issue before the next lease event restores the chosen decode's record.
/// Prefill completion then drops it without adjusting the charge.
#[test]
fn a_decode_that_a_call_issues_settles_and_its_take_back_stands_chosen_again() {
    let bed = pair_bed(&sixty());
    let (store, objects) = (&bed.0, &bed.1);
    let hand = open(store, GATEWAY);
    let now = Instant::now();
    let called = |n: u8| {
        let (prefill, decode) = filed_pair(&bed, pair_asking(n, 25, true));
        assert_eq!(decode, None, "the decode stands chosen");
        side_sent(store, &hand, &prefill, proto::Side::Prefill);
        let call = at_call(n, prefill.id, WireModes::HTTP, None);
        let (_, issued) = leased_call(store, objects, call, now);
        let (side, _) = issued.expect("the call issues the side");
        assert_eq!((kept(store), chosen(store)), (1, 0), "behind the call");
        (prefill, side)
    };

    let (prefill, side) = called(1);
    side_sent(store, &hand, &prefill, proto::Side::Decode);
    let ended = (&prefill, proto::Side::Decode);
    side_ended(store, &hand, ended, side.booked, (10, 5));
    let (trued, kept_past_it) = stands(store);
    about(trued, 15.0);
    assert_eq!(kept_past_it, 0, "the decode's end takes the word");

    let (prefill, _) = called(2);
    let late = ReleaseReason::Abandoned;
    assert!(store.take_back_decode(GATEWAY, prefill.id, late));
    assert_eq!((kept(store), chosen(store)), (1, 1), "chosen again");
    let ended = (&prefill, proto::Side::Prefill);
    side_ended(store, &hand, ended, prefill.booked, (10, 5));
    let (spent, kept) = stands(store);
    about(spent, 40.0);
    assert_eq!(kept, 0, "the prefill's end takes it untrued");
}

/// Dispatch can send a chosen decode without a call. The record then survives prefill completion.
#[test]
fn a_later_decode_that_its_dispatch_sends_settles_at_its_own_end() {
    let bed = pair_bed(&sixty());
    let (store, objects) = (&bed.0, &bed.1);
    let hand = open(store, GATEWAY);
    let (decision, prefill, decode) =
        leased_pair(store, objects, pair_asking(1, 40, true), Instant::now());
    assert_eq!(decode, None, "the decode stands chosen");
    let (_, chosen_decode) = pairs_of(&decision)[0];
    side_sent(store, &hand, &prefill, proto::Side::Prefill);
    side_sent(store, &hand, &prefill, proto::Side::Decode);
    assert_eq!((kept(store), chosen(store)), (1, 0), "the side went");

    let ended = (&prefill, proto::Side::Prefill);
    side_ended(store, &hand, ended, prefill.booked, (10, 0));
    let (at_prefill, kept_past_it) = stands(store);
    let ended = (&prefill, proto::Side::Decode);
    side_ended(store, &hand, ended, chosen_decode, (10, 5));
    let (trued, at_end) = stands(store);

    about(at_prefill, 40.0);
    about(trued, 15.0);
    assert_eq!(
        [kept_past_it, at_end],
        [1, 0],
        "the word waits for the decode's end"
    );
}

/// Limits use the lease file's target check. An invalid index leaves the decode chosen for
/// a call or valid dispatch. If still chosen at prefill completion, its charge stands.
#[test]
fn a_later_decodes_dispatch_that_names_no_target_moves_no_word() {
    let bed = pair_bed(&sixty());
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let (prefill, decode) = filed_pair(&bed, pair_asking(1, 40, true));
    assert_eq!(decode, None, "the decode stands chosen");
    side_sent(store, &hand, &prefill, proto::Side::Prefill);
    // No pick over two decodes holds a tenth target.
    let astray = sent(&prefill, proto::Side::Decode, 9);
    lifecycle::dispatched(store, &hand, &astray, Instant::now()).expect("the frame reads");
    assert_eq!((kept(store), chosen(store)), (1, 1), "the side waits on");

    let ended = (&prefill, proto::Side::Prefill);
    side_ended(store, &hand, ended, prefill.booked, (10, 5));
    let (spent, kept) = stands(store);
    about(spent, 40.0);
    assert_eq!(kept, 0, "the prefill's end takes the word untrued");
}

/// A term ahead of the store prevents filing but consumes the thread's record without a refund.
#[test]
fn a_pairs_pick_that_is_filed_no_lease_keeps_no_word() {
    let bed = pair_bed(&sixty());
    let (store, objects) = (&bed.0, &bed.1);
    let request = Checked::new(pair_asking(1, 40, false)).expect("a frame the record holds");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let (ahead, refused) = store.deciding(|world| {
        let decided = decide_pair(store, world, objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        let ahead = kept(store);
        (
            ahead,
            issue_pair(store, world, objects, &taken, 9, &decision, booked),
        )
    });
    assert!(
        matches!(refused, Err(LeaseRefused::TermAhead { .. })),
        "{refused:?}"
    );
    let (spent, behind) = stands(store);
    about(spent, 40.0);
    assert_eq!([ahead, behind], [0, 0], "no word waits under a key");
    let waits = take_unfiled();
    assert!(!waits.any(), "the refused filing took the word: {waits:?}");
}

/// The queue covers negative priorities. The load limit allows one outstanding send per prefill.
fn holding_pairs() -> PolicySpec {
    let admission = json!({
        "load_limits": { "prefill": [{ "limit": 1.0, "metrics": [{ "name": "sent.requests" }] }] },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
        "rate_limits": sixty()
    });
    admitting(true, 1, &admission)
}

fn held_pair(n: u8, size: u32, ticket: Option<u64>) -> proto::DecideRequest {
    let mut frame = pair_asking(n, size, false);
    frame.facts.as_mut().expect("the frame's facts").priority = -100;
    frame.ticket = ticket;
    frame.holds_requests = true;
    frame
}

/// Decide and file under term 1 in one snapshot. A pick must issue both sides here.
/// The result pairs the prefill lease with the decode worker.
pub(super) fn asked_pair(
    (store, objects): &Bed,
    frame: proto::DecideRequest,
) -> (Decision, Option<(Lease, WorkerId)>) {
    let request = Checked::new(frame).expect("a frame the record holds");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    store.deciding(|world| {
        let decided = decide_pair(store, world, objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        let filed = issue_pair(store, world, objects, &taken, 1, &decision, booked);
        let filed = filed.expect("the store's own term");
        let sides = filed.map(|(prefill, decode)| {
            let decode = decode.expect("issued with its prefill");
            (prefill, decode.booked)
        });
        (decision, sides)
    })
}

/// The issuing spec charges once. No charge record waits in the queue. The turn rebuilds it
/// from the resubmitted frame's size and files it under the same lease as the booking.
#[test]
fn a_held_pairs_turn_keeps_the_word_made_again_under_its_lease() {
    let bed = pair_bed_of(&holding_pairs());
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    // Zero-token pairs fill the prefill limit without spending tokens.
    let fitted = [1, 2].map(|n| {
        let (decision, sides) = asked_pair(&bed, held_pair(n, 0, None));
        sides.unwrap_or_else(|| panic!("no pick: {decision:?}")).0
    });
    let ahead = kept(store);
    let (waits, _) = asked_pair(&bed, held_pair(3, 40, None));
    let Decision::Queue(queue) = &waits else {
        panic!("the load limit is full: {waits:?}");
    };
    let (charged, waiting) = stands(store);
    for lease in &fitted {
        say_given_up(store, &hand, lease);
    }
    // Elapsed time alone cannot wake the queue. The controller tick does.
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
    let (turn, sides) = asked_pair(&bed, held_pair(3, 40, Some(queue.ticket)));
    let (prefill, decode) = sides.unwrap_or_else(|| panic!("no pick at its turn: {turn:?}"));
    let (at_turn, at_filing) = stands(store);
    side_sent(store, &hand, &prefill, proto::Side::Prefill);
    side_sent(store, &hand, &prefill, proto::Side::Decode);
    let ended = (&prefill, proto::Side::Decode);
    side_ended(store, &hand, ended, decode, (10, 5));
    let (spent, at_end) = stands(store);

    about(charged, 40.0);
    about(at_turn, 40.0);
    about(spent, 15.0);
    assert_eq!(waiting, ahead, "a ticket's wait keeps no word");
    assert_eq!(
        [at_filing, at_end],
        [1, 0],
        "the turn's word, which the decode's end takes"
    );
}

/// Band 0 counts from the active spec, passed first and would-hold second.
pub(super) fn band_counts(store: &MemoryStore) -> [u64; 2] {
    let mut counts = [0; 2];
    store.with_snapshot(|world| {
        let admitted = world.spec().engine().admitted();
        admitted.expect("an admission is on").counts(|count| {
            if count.band == Some(0) {
                let held = count.result == crate::engine::AdmissionResult::WouldHold;
                counts[usize::from(held)] = count.count;
            }
        });
    });
    counts
}

/// The default count-only scheduler still judges band 0 after the token charge.
#[test]
fn a_charged_pair_is_judged_behind_its_charge() {
    let admission = json!({
        "load_limits": { "prefill": [{ "limit": 4.0, "metrics": [{ "name": "sent.requests" }] }] },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": 0, "size": 8, "timeout_ms": 1000 }],
        },
        "rate_limits": sixty()
    });
    let bed = pair_bed_of(&admitting(true, 1, &admission));
    let (decision, sides) = asked_pair(&bed, pair_asking(1, 40, false));
    assert!(sides.is_some(), "no pick: {decision:?}");
    assert_eq!(band_counts(&bed.0), [1, 0], "the judge counted the pair");
    let (spent, words) = stands(&bed.0);
    about(spent, 40.0);
    assert_eq!(words, 1, "and its word is kept under its lease");
}

fn second_member(store: &MemoryStore, objects: &Objects<Members>, name: &str, role: Role) {
    let key = format!("http://{name}:8000");
    let facts = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 1,
        role,
        wire_modes: WireModes::HTTP,
        models: vec![SECOND.to_owned()],
        dp_size: 1,
        max_running: Some(4),
        ..WorkerFacts::default()
    };
    written_ready(store, objects, facts);
}

/// Both threads must decide before either files. A record keyed by seed could mix up the
/// tenants when the threads file in reverse order.
#[test]
fn two_pairs_of_one_seed_filed_crossed_each_true_up_their_own_tenant() {
    let limits = json!([{ "by": "tenant", "tokens_per_minute": 60, "mode": "enforce" }]);
    let bed = pair_bed(&limits);
    let (store, objects) = (&bed.0, &bed.1);
    for (name, role) in [("q0", Role::Prefill), ("e0", Role::Decode)] {
        second_member(store, objects, name, role);
    }
    // Both models use 7 as request ID and seed.
    let turn = |model: &str, size: u32, tenant: &str, between: &dyn Fn()| {
        let mut frame = of_tenant(pair_asking(7, size, false), tenant);
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        model.clone_into(&mut facts.model);
        let request = Checked::new(frame).expect("a frame the record holds");
        let now = Instant::now();
        let taken = taken_at(&request, GATEWAY, (now, now), None);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        store.deciding(|world| {
            let decided = decide_pair(store, world, objects, &taken, &mut frames, &loads, &own);
            let (decision, booked) = decided.expect("the engine decides");
            between();
            let filed = issue_pair(store, world, objects, &taken, 1, &decision, booked);
            let (prefill, decode) = filed.expect("the store's own term").expect("a pick");
            (prefill, decode.expect("issued with its prefill").booked)
        })
    };
    let (decided, deciding) = mpsc::channel::<()>();
    let (file, filing) = mpsc::channel::<()>();
    let wait = Duration::from_secs(30);
    let ahead = Cell::new(0);
    let (ours, theirs) = thread::scope(|scope| {
        let turn = &turn;
        let first = scope.spawn(move || {
            turn(PAIRED, 40, "acme", &|| {
                decided.send(()).expect("the case's thread listens");
                filing.recv_timeout(wait).expect("the case's thread filed");
            })
        });
        deciding
            .recv_timeout(wait)
            .expect("the first thread decided");
        let theirs = turn(SECOND, 20, "zeta", &|| ahead.set(kept(store)));
        file.send(()).expect("the first thread waits");
        (first.join().expect("the first thread files"), theirs)
    });
    let ahead = ahead.get();
    let spent = |tenant: &str| spent_of(store, fingerprint(tenant.as_bytes()));
    let both = kept(store);
    let hand = open(store, GATEWAY);
    for (lease, _) in [&ours, &theirs] {
        side_sent(store, &hand, lease, proto::Side::Prefill);
        side_sent(store, &hand, lease, proto::Side::Decode);
    }
    let (lease, decode) = &theirs;
    side_ended(store, &hand, (lease, proto::Side::Decode), *decode, (5, 0));
    let one = kept(store);
    about(spent("zeta"), 5.0);
    about(spent("acme"), 40.0);
    let (lease, decode) = &ours;
    side_ended(store, &hand, (lease, proto::Side::Decode), *decode, (10, 5));
    about(spent("acme"), 15.0);
    about(spent("zeta"), 5.0);
    assert_eq!(
        [ahead, both, one, kept(store)],
        [0, 2, 1, 0],
        "no word under the seed, and a word a lease"
    );
}
