//! What a later document hears of a pair the document before placed: a
//! decode asked again behind a new document tells no stage its issue, one
//! behind a document that kept its stages tells them, and an older send
//! is counted by the counts in force.

use super::*;

/// [`hearing`]'s document and the same text under the next generation,
/// both validated over one catalog: an engine keeps the stages of the
/// first under the second.
fn hearing_and_its_next() -> ([AppliedSpec; 2], Arc<Mutex<Vec<Word>>>) {
    let heard = Arc::new(Mutex::new(Vec::new()));
    let kept = Arc::clone(&heard);
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("hears", move || Box::new(Hears(Arc::clone(&kept))))
        .expect("a free picker name");
    let under = |number: u64| {
        let mut document =
            PolicySpec::pair_presets("round_robin", "round_robin").expect("the pair presets");
        document.generation = number;
        let decode = document.profiles.get_mut("decode");
        decode.expect("the decode profile").pick = "hears".into();
        let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
        spec.expect("a valid document")
    };
    ([under(3), under(4)], heard)
}

/// A pair's decode asked again behind a new document is decided under
/// that document, and its side is leased as the pair's first lease
/// states it. No stage hears the issue: the pair's lease is the first
/// document's, and no later word of it reaches a stage, so a stage
/// that heard the issue would never hear the side end.
#[test]
fn a_decode_asked_again_behind_a_new_document_tells_no_stage_its_issue() {
    let host = Host::of(1, 1);
    let classes = every(1, 1);
    let asks = host.asks(&classes, true);
    let first = leased(&host, &asks, Instant::now());
    let target = first_target(&first.decision);
    let lease = first.lease.expect("the prefill lease").lease;
    let held = HeldDecision {
        decision: &first.decision,
        lease: &lease,
        index: 0,
        target: &target,
        decode: HeldDecode {
            session: first.decode_session,
            tokens: lease.tokens,
            chars: lease.chars,
            bytes: lease.bytes,
            chosen: true,
        },
    };
    host.words();
    let (next, later) = hearing_under(4, None);
    let applied = host.engine.apply(next);
    applied.expect("a number above the standing one");

    let local = Default::default();
    let again = host
        .engine
        .decide_decode_under(local, &asks, &held, Instant::now());
    let again = again.expect("a decode decision");
    let side = again.lease.expect("the side's lease all the same").lease;
    assert_eq!((side.side, side.generation), (Side::Decode, 3));
    let decided_under = again.decision.trace().generation;
    assert_eq!(decided_under, 4, "the document in force decides");
    assert!(host.words().is_empty(), "the first document hears nothing");
    assert!(later.lock().is_empty(), "no stage is told the issue");
}

/// A pair's decode asked again behind a later document that kept the
/// first one's stages tells them the side's issue: they heard the
/// pair's lease issued, and they hear the side's dispatch. A lease's
/// issue is told where that lease's later words are told, and nowhere
/// else: each of them to the stages that name it.
#[test]
fn a_decode_asked_again_behind_a_document_that_kept_its_stages_tells_them_its_issue() {
    let ([first, next], heard) = hearing_and_its_next();
    let host = Host::under((first, heard), 1, 1);
    let classes = every(1, 1);
    let asks = host.asks(&classes, true);
    let first = leased(&host, &asks, Instant::now());
    let target = first_target(&first.decision);
    let lease = first.lease.expect("the prefill lease").lease;
    let held = HeldDecision {
        decision: &first.decision,
        lease: &lease,
        index: 0,
        target: &target,
        decode: HeldDecode {
            session: first.decode_session,
            tokens: lease.tokens,
            chars: lease.chars,
            bytes: lease.bytes,
            chosen: false,
        },
    };
    host.words();
    let applied = host.engine.apply(next);
    applied.expect("a number above the standing one");

    let local = Default::default();
    let now = Instant::now();
    let again = host.engine.decide_decode_under(local, &asks, &held, now);
    let again = again.expect("a decode decision");
    let side = again.lease.expect("the side's lease").lease;
    assert_eq!((side.side, side.generation), (Side::Decode, 3));
    let decided_under = again.decision.trace().generation;
    assert_eq!(decided_under, 4, "the document in force decides");
    host.engine
        .say(local, &held, dispatched(Side::Decode, 0), now);
    let told: Vec<_> = host.words().iter().map(|word| (word.0, word.1)).collect();
    let both = [("issued", Side::Decode), ("dispatched", Side::Decode)];
    assert_eq!(told, both, "the stages kept hear the side whole");
}

/// A pair's dispatch said behind a later document, for a pair the
/// document before placed, is counted by the counts of sends in force.
/// The later document built its counts new: a send is a fact of its
/// worker, whatever document decided it.
#[test]
fn a_pairs_older_send_is_counted_by_the_counts_in_force() {
    // The stock pair document whose sides count their sends. Under a
    // later number its profiles write a report delay: a count built new.
    let counting = |number: u64| {
        let document = PolicySpec::pair_presets("least_load", "least_load");
        let mut document = document.expect("the pair presets");
        document.generation = number;
        if number > 3 {
            for profile in document.profiles.values_mut() {
                profile.sent_report_delay_ms = Some(60_000);
            }
        }
        AppliedSpec::validate(&document).expect("a valid document")
    };
    let host = Host::under((counting(3), Arc::default()), 1, 1);
    let classes = every(1, 1);
    let asks = host.asks(&classes, false);
    let now = Instant::now();
    let first = leased(&host, &asks, now);
    let target = first_target(&first.decision);
    let lease = first.lease.expect("the prefill lease").lease;
    let held = HeldDecision {
        decision: &first.decision,
        lease: &lease,
        index: 0,
        target: &target,
        decode: HeldDecode {
            session: first.decode_session,
            tokens: lease.tokens,
            chars: lease.chars,
            bytes: lease.bytes,
            chosen: false,
        },
    };
    let applied = host.engine.apply(counting(4));
    applied.expect("a number above the standing one");

    // The prefill's sends, as each count in force reads them.
    let counted = || -> Vec<u32> {
        let row = Candidate {
            id: target.id,
            dp_rank: target.dp_rank,
            ..Default::default()
        };
        let facts = RequestFacts::default();
        let counts = &host.engine.standing_spec().engine().sent_credits;
        let counts = counts.iter();
        counts
            .map(|count| count.read(&facts, &row).requests)
            .collect()
    };
    assert_eq!(counted(), [0], "not said yet");
    let local = Default::default();
    host.engine
        .say(local, &held, dispatched(Side::Prefill, 0), now);
    assert_eq!(counted(), [1], "the count built new takes it");
}
