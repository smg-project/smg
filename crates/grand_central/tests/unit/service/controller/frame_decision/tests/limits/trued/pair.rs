//! The cases of a pair's true-up under a served controller. A pair that a
//! limit of tokens charges keeps one word of its charge, under its lease
//! from the filing on. Between its decision and its filing the word waits
//! with the thread that decides the pair, as a single request's does. The
//! good end of its decode settles the limits: that side states the
//! request's tokens. The prefill's last word ends the word of a pair whose
//! decode never went, and the request keeps its charge.
//!
//! Each case decides a pair's frame, files its pick and says the words of
//! its lease a side at a time, as a deciding thread and a gateway's session
//! do.

use super::*;
use crate::engine::framework::admission::booked::tests::chosen as chosen_words;

/// A store under `spec` of the pair plan as a controller's store applies
/// it, with two prefills and two decodes of [`PAIRED`].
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

/// [`pair_bed_of`] the pair plan's spec of generation 1 whose admission
/// holds no request and states `limits`.
pub(super) fn pair_bed(limits: &Value) -> Bed {
    pair_bed_of(&limiting(true, 1, 1.0, limits))
}

/// The `n`th pair's frame of `size` tokens at its prefill, which sends its
/// decode `later` where the case says so.
pub(super) fn pair_asking(n: u8, size: u32, later: bool) -> proto::DecideRequest {
    let mut frame = sized(at_prefill(n, WireModes::HTTP, None), size, 0);
    frame.decode_later = later;
    frame
}

/// A pair's frame decided and filed under term 1: the prefill side's
/// lease, and the decode side's where it was issued with its prefill.
fn filed_pair((store, objects): &Bed, frame: proto::DecideRequest) -> (Lease, Option<Lease>) {
    let (_, prefill, decode) = leased_pair(store, objects, frame, Instant::now());
    (prefill, decode)
}

/// How many of the words the engine in force keeps are a pair's whose
/// decode stands chosen.
fn chosen(store: &MemoryStore) -> usize {
    store.with_snapshot(|world| {
        let admitted = world.spec().engine().admitted();
        chosen_words(admitted.expect("an admission is on"))
    })
}

/// Says the dispatch of `side` of the pair's `lease` through `hand`.
pub(super) fn side_sent(store: &MemoryStore, hand: &Hand, lease: &Lease, side: proto::Side) {
    let frame = sent(lease, side, 0);
    lifecycle::dispatched(store, hand, &frame, Instant::now()).expect("the frame reads");
}

/// Says a good end of `side` of the pair's `lease` through `hand`, from
/// the worker `served`: it states `counts`, the tokens of its prompt and
/// of its answer.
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

/// Says the release of `side` of the pair's `lease` through `hand`.
fn side_given_up(store: &MemoryStore, hand: &Hand, lease: &Lease, side: proto::Side) {
    let frame = proto::Released {
        side: side.into(),
        ..a_released(lease.id.0)
    };
    lifecycle::released(store, hand, &frame).expect("the frame reads");
}

/// A pair is charged once and trued up once, at its decode's end: that
/// side states the request's tokens. The word of the charge stands under
/// the pair's lease from the filing on, through both dispatches and the
/// prefill's end, which states no token of the request.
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
    // A prompt of ten tokens and an answer of five: 25 under the charge.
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

/// A pair whose decode never went ends untrued at its prefill's last
/// word, and the request keeps its charge. A decode that the request sends
/// later stands chosen at the filing, and its pair's word stands apart:
/// the prefill's end takes it, and so do the prefill's release and a
/// release of both sides. A decode that was issued with its prefill keeps
/// the word past the prefill's end, and its own release ends it untrued.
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

/// A later decode that a decode call issues settles at that decode's end:
/// the word waits behind the call for the pair's next word. A call whose
/// issue is taken back leaves the decode chosen again, and the word with
/// it: the prefill's end then ends it untrued.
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

/// A later decode that its own dispatch sends, with no decode call, takes
/// the word with it: the dispatch names a decode that stood chosen, and
/// says that the side went. The prefill's end then leaves the word, and
/// the decode's good end trues the pair up.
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
    // A prompt of ten tokens and an answer of five: 25 under the charge.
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

/// A later decode's dispatch that names no target of the side's pick
/// sends nothing: the file leaves the side chosen, and waits on for a call
/// or for a word that names one. The limits read the file's own test, so
/// the word stays with the decode that stands chosen, and the prefill's
/// end takes it untrued: no word is left behind the lease.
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

/// A pair's pick that is filed no lease keeps no word of its charge. The
/// decision leaves the word with its thread, and the engine keeps none
/// under a key. The store refuses a lease under a term above its own: the
/// filing takes the word all the same, and the charge stands as the frame
/// stated it.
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
        // Behind the decision no word stands under a key: it waits with
        // this thread.
        let ahead = kept(store);
        (
            ahead,
            issue_pair(store, world, &taken, 9, &decision, booked),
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

/// The pair plan's spec of generation 1 whose admission holds every band
/// under zero on one load limit of one send a prefill, and states the rate
/// limit of [`sixty`].
fn holding_pairs() -> PolicySpec {
    let admission = json!({
        "load_limits": [{ "pool": "prefill", "used": { "sent.requests": 1.0 }, "capacity_per_worker": 1.0 }],
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": { "max": -1 }, "size": 8, "timeout_ms": 1000 }],
        },
        "rate_limits": sixty()
    });
    admitting(true, 1, &admission)
}

/// The frame of the pair `n` in the band -100, of `size` tokens, which
/// states `ticket` and says that its host holds requests.
fn held_pair(n: u8, size: u32, ticket: Option<u64>) -> proto::DecideRequest {
    let mut frame = pair_asking(n, size, false);
    frame.facts.as_mut().expect("the frame's facts").priority = -100;
    frame.ticket = ticket;
    frame.holds_requests = true;
    frame
}

/// A pair's `frame` decided and filed under term 1, as a deciding thread
/// does both under one load of the world: the decision, and for a pick the
/// prefill side's lease with the worker of its decode.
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
        let filed = issue_pair(store, world, &taken, 1, &decision, booked);
        let filed = filed.expect("the store's own term");
        let sides = filed.map(|(prefill, decode)| {
            let decode = decode.expect("issued with its prefill");
            (prefill, decode.booked)
        });
        (decision, sides)
    })
}

/// A held pair that takes a ticket was charged there, and its wait keeps
/// no word. The ticket's turn charges nothing and takes the word made
/// again, from the size the frame states at its turn. The turn's filing
/// keeps that word under the pair's lease, where the pair's booking stands
/// too, and the good end of the decode trues the limit up: the spec that
/// issued the ticket charged the pair.
#[test]
fn a_held_pairs_turn_keeps_the_word_made_again_under_its_lease() {
    let bed = pair_bed_of(&holding_pairs());
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    // Two pairs of no size fill the prefills' line, and a pair of forty
    // tokens takes a ticket.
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
    // Time is no event of a line: the controller's tick wakes the order.
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
    let (turn, sides) = asked_pair(&bed, held_pair(3, 40, Some(queue.ticket)));
    let (prefill, decode) = sides.unwrap_or_else(|| panic!("no pick at its turn: {turn:?}"));
    let (at_turn, at_filing) = stands(store);
    side_sent(store, &hand, &prefill, proto::Side::Prefill);
    side_sent(store, &hand, &prefill, proto::Side::Decode);
    // A prompt of ten tokens and an answer of five: 25 under the charge.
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

/// What the admission of the spec in force at `store` counted of band 0:
/// the requests that passed, then those it would hold.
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

/// A pair that a limit of tokens charges is judged as any pair is. The
/// road that keeps the word of its charge asks its admission's judge
/// behind the limits' step. The load limit here holds band 0 under
/// `count-only`: it counts the pair `passed`, and the pair is placed with
/// its word kept.
#[test]
fn a_charged_pair_is_judged_behind_its_charge() {
    let admission = json!({
        "load_limits": [{ "pool": "prefill", "used": { "sent.requests": 1.0 }, "capacity_per_worker": 4.0 }],
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": { "min": 0, "max": 0 }, "size": 8, "timeout_ms": 1000 }],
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

/// A ready member `name` of [`SECOND`] on `role`'s side, on the HTTP wire.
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

/// Two pairs that state one seed, of two models, are decided on two
/// threads ahead of either filing, and are filed in the other order. No
/// word stands under a key between the decisions and the filings: each
/// waits with its own thread. So each filing keeps its own pair's word
/// under its own lease, and the good end of each decode trues up its own
/// tenant's counter by its own request's counts.
#[test]
fn two_pairs_of_one_seed_filed_crossed_each_true_up_their_own_tenant() {
    let limits = json!([{ "tokens_per_minute": 60 }]);
    let bed = pair_bed(&limits);
    let (store, objects) = (&bed.0, &bed.1);
    for (name, role) in [("q0", Role::Prefill), ("e0", Role::Decode)] {
        second_member(store, objects, name, role);
    }
    // One deciding thread's turn with a pair's frame of the id and the
    // seed 7: its decision, `between`, then its filing. The answer is the
    // prefill side's lease and the worker of its decode.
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
            let filed = issue_pair(store, world, &taken, 1, &decision, booked);
            let (prefill, decode) = filed.expect("the store's own term").expect("a pick");
            (prefill, decode.expect("issued with its prefill").booked)
        })
    };
    // The first thread decides forty tokens of `acme` and waits. This
    // thread then decides and files twenty of `zeta`, of the same seed and
    // the second model, and the first files behind it.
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
    // The decode of `zeta` ends well, a prompt of five tokens and no
    // answer: fifteen under its charge, and nothing of the charge of
    // `acme`.
    let (lease, decode) = &theirs;
    side_ended(store, &hand, (lease, proto::Side::Decode), *decode, (5, 0));
    let one = kept(store);
    about(spent("zeta"), 5.0);
    about(spent("acme"), 40.0);
    // The decode of `acme` ends well, a prompt of ten tokens and an answer
    // of five: 25 under its charge.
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

/// The prefill's end leaves the output count alone. The decodes' ends
/// spend the budget, and the next request reads an output refusal.
#[test]
fn a_pairs_decode_charges_the_output_budget_at_its_end() {
    let bed = pair_bed(&output());
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    // The `n`th pair, of sixty tokens, decided and filed, and both its
    // sides said sent: its prefill side's lease and its decode's worker.
    let out = |n: u8| {
        let (decision, sides) = asked_pair(&bed, pair_asking(n, 60, false));
        let (prefill, decode) = sides.unwrap_or_else(|| panic!("no pick: {decision:?}"));
        side_sent(store, &hand, &prefill, proto::Side::Prefill);
        side_sent(store, &hand, &prefill, proto::Side::Decode);
        (prefill, decode)
    };
    // The amount that refuses the `n`th pair, of `size` tokens.
    let lacks = |n: u8, size: u32| lacking(&asked_pair(&bed, pair_asking(n, size, false)).0);
    let (first, decode) = out(1);
    let ended = (&first, proto::Side::Prefill);
    side_ended(store, &hand, ended, first.booked, (60, 100));
    told_once(store, 1, 0, 0);
    side_ended(store, &hand, (&first, proto::Side::Decode), decode, (60, 5));
    let (second, decode) = out(2);
    side_ended(
        store,
        &hand,
        (&second, proto::Side::Decode),
        decode,
        (60, 100),
    );
    assert_eq!(lacks(3, 1), Some(LimitAmount::OutputTokens));
    assert_eq!(kept(store), 0, "each decode's end took its pair's word");
    told_once(store, 2, 1, 105);
}
