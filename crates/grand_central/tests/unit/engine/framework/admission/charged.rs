//! The cases of what an engine keeps of a request's charge until its lease
//! ends: the word stands under the request's key, the end of the side that
//! states the request's tokens takes it and trues the limits up, and a
//! word that gives that side up takes it untrued. A pair whose decode
//! stands chosen keeps its word apart until the side goes, and its
//! prefill's last word takes it there. A controller's filing keeps a
//! single request's word under the number of the lease that it files, and
//! that lease's words find it there. The cases of a charge
//! beside a booking stand with the hold's
//! (tests/unit/engine/in_process/hold), and the arithmetic's with the
//! counters' (tests/unit/engine/framework/limits).

use std::thread;

use super::Admitted;
use crate::{
    document::spec::RateLimitBy,
    engine::{
        decision::{Decision, Pick, Target, Targets, Trace},
        decision_engine::{HeldDecision, HeldDecode},
        framework::{
            admission::booked::{
                tests::{charged as kept, chosen},
                Key,
            },
            limits::{self, Charged, Limit},
        },
        sticky_sessions::SessionVerdict,
        view::{Session, WorkerId},
    },
    tracking::lease::{Lease, LeaseId, Outcome, Side, TransportClass},
};

/// A minute on the engine's clock, in microseconds.
const MINUTE: u64 = 60_000_000;

/// An engine's admissions with one limit on for its one binding: `tokens`
/// tokens a minute by admission, counted alone.
fn limited(tokens: u32) -> Admitted {
    let mut admitted = Admitted::new(1, u64::MAX);
    let limit = Limit::new(RateLimitBy::Admission, None, Some(tokens), 1.0);
    admitted.limit("budget", vec![limit], [0]);
    admitted
}

/// The word of a request of `tokens` tokens that the binding's limit
/// charges at its first decision, a minute on the clock.
fn charged(admitted: &Admitted, tokens: u32) -> Charged {
    let limits = admitted.limits_of(0);
    let passed = limits::judge_marking(limits, 0, tokens, MINUTE, |_| ());
    let passed = passed.expect("the limit refuses nothing");
    let place = admitted.limited_place_of(0).expect("a limit is on");
    Charged::first(limits, place, passed, 0, tokens)
}

/// The tokens the binding's limit has spent as it stands.
fn spent(admitted: &Admitted) -> Option<f64> {
    admitted.limits_of(0)[0].spent(0)
}

/// A lease of `side` under the id `id`: a single's, or a pair's, which its
/// prefill side holds.
fn leased(side: Side, id: u64) -> Lease {
    Lease {
        id: LeaseId(id),
        side,
        ..Lease::default()
    }
}

/// Hands `with` what a guard lends of a request that was decided under the
/// seed `seed` and holds `lease`.
fn lent<R>(seed: u64, lease: &Lease, with: impl FnOnce(&HeldDecision<'_>) -> R) -> R {
    let target = Target {
        id: WorkerId(1),
        ..Target::default()
    };
    let mut targets = Targets::new();
    targets.push(target);
    let decision = Decision::Pick(Pick {
        targets,
        trace: Trace {
            seed,
            ..Trace::default()
        },
        session_verdict: SessionVerdict::None,
    });
    with(&HeldDecision {
        decision: &decision,
        lease,
        index: 0,
        target: &target,
        decode: HeldDecode {
            session: Session::NONE,
            tokens: 0,
            chars: 0,
            bytes: 0,
            chosen: false,
        },
    })
}

/// A good end of `side` that states `tokens_in` tokens of its prompt and
/// `tokens_out` of its answer.
fn good(side: Side, tokens_in: u32, tokens_out: u32) -> Outcome {
    Outcome {
        side,
        tokens_in,
        tokens_out,
        ..Outcome::reported(200, TransportClass::Ok)
    }
}

/// A single request's word stands under its seed until its end takes it.
/// The good end trues the limit up by the counts it states, once: a second
/// end under the key finds nothing. A second request under the same seed
/// keeps no word of its own.
#[test]
fn a_charge_stands_under_its_requests_key_until_its_end_takes_it() {
    let admitted = limited(1_000);
    assert!(admitted.trues_up());
    admitted.charged(Key::Seed(7), charged(&admitted, 100));
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(100.0), 1));
    // The key keeps a word already: the second request's is not kept.
    admitted.charged(Key::Seed(7), charged(&admitted, 300));
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(400.0), 1));
    let single = leased(Side::Single, 1);
    // A prompt of 120 tokens and an answer of 30: fifty beyond the first
    // request's charge.
    let ended = good(Side::Single, 120, 30);
    lent(7, &single, |held| admitted.settled(held, &ended, || MINUTE));
    assert_eq!(
        (spent(&admitted), kept(&admitted)),
        (Some(450.0), 0),
        "the one word that was kept is trued up, and the key keeps none"
    );
    lent(7, &single, |held| admitted.settled(held, &ended, || MINUTE));
    assert_eq!(spent(&admitted), Some(450.0), "an end settles once");
}

/// An end that failed takes the word and keeps the charge, and so does a
/// release: neither trues the limit up, and no later word of the request
/// finds the word again.
#[test]
fn a_failed_end_and_a_release_take_the_word_untrued() {
    let admitted = limited(1_000);
    let single = leased(Side::Single, 1);
    admitted.charged(Key::Seed(7), charged(&admitted, 100));
    let failed = Outcome {
        tokens_in: 120,
        tokens_out: 30,
        ..Outcome::reported(500, TransportClass::ServerError)
    };
    lent(7, &single, |held| {
        admitted.settled(held, &failed, || MINUTE);
    });
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(100.0), 0));

    admitted.charged(Key::Seed(8), charged(&admitted, 100));
    lent(8, &single, |held| admitted.given_up(held, || MINUTE));
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(200.0), 0));
    let late = good(Side::Single, 120, 30);
    lent(8, &single, |held| admitted.settled(held, &late, || MINUTE));
    assert_eq!(spent(&admitted), Some(200.0), "the release took the word");
}

/// A pair's word stands under its lease, whatever seed its decision bears,
/// and its decode side states the request's tokens. The prefill's end and
/// the prefill's last word leave the word of a pair whose decode went
/// where it is. The decode's good end takes it and trues the limit up. A
/// release of the decode alone takes it untrued, and so does a release of
/// both sides in one word.
#[test]
fn a_pairs_charge_is_taken_by_its_decodes_end() {
    let admitted = limited(1_000);
    let pair = leased(Side::Prefill, 41);
    admitted.charged(Key::Lease(41), charged(&admitted, 100));
    let prefill = good(Side::Prefill, 120, 0);
    lent(7, &pair, |held| admitted.settled(held, &prefill, || MINUTE));
    lent(7, &pair, |held| admitted.never_went(held));
    assert_eq!(
        (spent(&admitted), kept(&admitted)),
        (Some(100.0), 1),
        "the word waits for the decode"
    );
    let decode = good(Side::Decode, 120, 30);
    lent(7, &pair, |held| admitted.settled(held, &decode, || MINUTE));
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(150.0), 0));

    let given_up = leased(Side::Prefill, 42);
    admitted.charged(Key::Lease(42), charged(&admitted, 100));
    lent(7, &given_up, |held| admitted.decode_given_up(held));
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(250.0), 0));
    lent(7, &given_up, |held| {
        admitted.settled(held, &decode, || MINUTE);
    });
    assert_eq!(spent(&admitted), Some(250.0), "the release took the word");

    let both = leased(Side::Prefill, 43);
    admitted.charged(Key::Lease(43), charged(&admitted, 100));
    lent(7, &both, |held| admitted.given_up(held, || MINUTE));
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(350.0), 0));
}

/// A pair whose decode stands chosen keeps its word apart. The prefill's
/// last word takes it there, untrued: the decode never went. Once the side
/// went the word stands with the others: the prefill's last word leaves
/// it, and the decode's good end trues the limit up. A release of both
/// sides takes a word that stands chosen too. A key that keeps no word
/// stands chosen for nothing.
#[test]
fn a_chosen_decodes_word_leaves_with_its_prefill_unless_the_side_went() {
    let admitted = limited(1_000);
    let decode = good(Side::Decode, 120, 30);
    let never = leased(Side::Prefill, 51);
    admitted.charged(Key::Lease(51), charged(&admitted, 100));
    admitted.stands_chosen(Key::Lease(51));
    assert_eq!((kept(&admitted), chosen(&admitted)), (1, 1));
    lent(7, &never, |held| admitted.never_went(held));
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(100.0), 0));
    lent(7, &never, |held| admitted.settled(held, &decode, || MINUTE));
    assert_eq!(spent(&admitted), Some(100.0), "no word is left to true up");

    let went = leased(Side::Prefill, 52);
    admitted.charged(Key::Lease(52), charged(&admitted, 100));
    admitted.stands_chosen(Key::Lease(52));
    admitted.went(Key::Lease(52));
    assert_eq!((kept(&admitted), chosen(&admitted)), (1, 0));
    lent(7, &went, |held| admitted.never_went(held));
    assert_eq!(kept(&admitted), 1, "the word waits for the decode");
    lent(7, &went, |held| admitted.settled(held, &decode, || MINUTE));
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(250.0), 0));

    let released = leased(Side::Prefill, 53);
    admitted.charged(Key::Lease(53), charged(&admitted, 100));
    admitted.stands_chosen(Key::Lease(53));
    lent(7, &released, |held| admitted.given_up(held, || MINUTE));
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(350.0), 0));

    admitted.stands_chosen(Key::Lease(54));
    admitted.went(Key::Lease(54));
    assert_eq!(kept(&admitted), 0);
}

/// A decode call issues the chosen decode of a pair, and the word waits
/// for the pair's next word. A call that takes no decode gives the side up
/// by name: the decode stands chosen again, and the word with it. The
/// first decision's decode, sent behind that call, is trued up at its end.
/// A second call's decode that ends ahead of its prefill is trued up where
/// its word waits. A decode that a call issued is out once its prefill has
/// said its last word: its release then ends the word, untrued.
#[test]
fn a_decode_call_that_takes_no_decode_leaves_the_word_chosen_again() {
    let admitted = limited(1_000);
    let decode = good(Side::Decode, 120, 30);
    let again = leased(Side::Prefill, 61);
    admitted.charged(Key::Lease(61), charged(&admitted, 100));
    admitted.stands_chosen(Key::Lease(61));
    admitted.asked(Key::Lease(61));
    assert_eq!((kept(&admitted), chosen(&admitted)), (1, 0));
    // The call's own release of the side it issued.
    lent(7, &again, |held| admitted.decode_given_up(held));
    assert_eq!(
        (kept(&admitted), chosen(&admitted)),
        (1, 1),
        "the word stands chosen again"
    );
    // The first decision's decode goes with no call, and ends well.
    admitted.went(Key::Lease(61));
    lent(7, &again, |held| admitted.never_went(held));
    lent(7, &again, |held| admitted.settled(held, &decode, || MINUTE));
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(150.0), 0));

    // A call's decode that ends ahead of its prefill.
    let ahead = leased(Side::Prefill, 62);
    admitted.charged(Key::Lease(62), charged(&admitted, 100));
    admitted.stands_chosen(Key::Lease(62));
    admitted.asked(Key::Lease(62));
    lent(7, &ahead, |held| admitted.settled(held, &decode, || MINUTE));
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(300.0), 0));
    lent(7, &ahead, |held| admitted.never_went(held));
    assert_eq!(kept(&admitted), 0);

    // A call's decode whose prefill ended: the side is out, and its
    // release ends the word.
    let out = leased(Side::Prefill, 63);
    admitted.charged(Key::Lease(63), charged(&admitted, 100));
    admitted.stands_chosen(Key::Lease(63));
    admitted.asked(Key::Lease(63));
    lent(7, &out, |held| admitted.never_went(held));
    assert_eq!((kept(&admitted), chosen(&admitted)), (1, 0));
    lent(7, &out, |held| admitted.decode_given_up(held));
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(400.0), 0));

    // A call that takes no decode, and a decode that never goes behind it:
    // the prefill's last word takes the word.
    let never = leased(Side::Prefill, 64);
    admitted.charged(Key::Lease(64), charged(&admitted, 100));
    admitted.stands_chosen(Key::Lease(64));
    admitted.asked(Key::Lease(64));
    lent(7, &never, |held| admitted.decode_given_up(held));
    lent(7, &never, |held| admitted.never_went(held));
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(500.0), 0));
}

/// A controller's filing keeps a single request's word under the number
/// of the lease that it files: the word waited with its deciding thread,
/// and no seed kept one. The file tells that lease's words under no seed:
/// an end told
/// by the seed finds no word, and the lease's good end trues the limit
/// up, once. A second request that states the same seed keeps its own
/// word under its own lease, whichever of the two is filed first, and its
/// lease's end trues it up.
#[cfg(feature = "controller")]
#[test]
fn a_filing_keeps_the_word_under_its_leases_number() {
    let admitted = limited(1_000);
    // Two requests of the seed 7, charged in turn: the second is filed
    // first, and each filing keeps its own request's word.
    let first = charged(&admitted, 100);
    let second = charged(&admitted, 300);
    admitted.charged(Key::Lease(42), second);
    admitted.charged(Key::Lease(41), first);
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(400.0), 2));
    // A prompt of 120 tokens and an answer of 30: fifty beyond the first
    // request's charge.
    let ended = good(Side::Single, 120, 30);
    let single = leased(Side::Single, 41);
    lent(7, &single, |held| admitted.settled(held, &ended, || MINUTE));
    assert_eq!(
        (spent(&admitted), kept(&admitted)),
        (Some(400.0), 2),
        "an end told by the seed finds no word"
    );
    admitted.settled_under(Key::Lease(41), &ended, || MINUTE);
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(450.0), 1));
    admitted.settled_under(Key::Lease(41), &ended, || MINUTE);
    assert_eq!(spent(&admitted), Some(450.0), "an end settles once");
    // A prompt of 100 tokens and an answer of 50: a hundred and fifty
    // under the second request's charge.
    let short = good(Side::Single, 100, 50);
    admitted.settled_under(Key::Lease(42), &short, || MINUTE);
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(300.0), 0));
}

/// A release ends a filed lease's word under the lease's number, untrued,
/// and so does an end that failed: each keeps the charge, and no later end
/// finds the word. A filing that moves a booking from its seed moves no
/// word with it: a word under a seed is a host's own request's, and the
/// words of a controller's lease never reach it. A lease whose own number
/// keeps a word already keeps that one.
#[cfg(feature = "controller")]
#[test]
fn a_word_ends_untrued_under_the_key_it_stands_under() {
    let admitted = limited(1_000);
    let late = good(Side::Single, 120, 30);
    admitted.charged(Key::Lease(42), charged(&admitted, 100));
    admitted.given_up_under(Key::Lease(42));
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(100.0), 0));
    admitted.settled_under(Key::Lease(42), &late, || MINUTE);
    assert_eq!(spent(&admitted), Some(100.0), "the release took the word");

    admitted.charged(Key::Lease(43), charged(&admitted, 100));
    let failed = Outcome {
        tokens_in: 120,
        tokens_out: 30,
        ..Outcome::reported(500, TransportClass::ServerError)
    };
    admitted.settled_under(Key::Lease(43), &failed, || MINUTE);
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(200.0), 0));

    // A word under the seed 10 stays there at a filing of that seed: the
    // end told by the lease's number finds none, and trues nothing up.
    admitted.charged(Key::Seed(10), charged(&admitted, 50));
    admitted.rekey(10, 44);
    admitted.settled_under(Key::Lease(44), &late, || MINUTE);
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(250.0), 1));
    admitted.given_up_under(Key::Seed(10));
    assert_eq!(kept(&admitted), 0);

    // The lease's number keeps a word of 100 tokens already: a word of 50
    // that is kept there behind it is dropped, and the end trues up the
    // one that stood, by the fifty its request used beyond it.
    admitted.charged(Key::Lease(45), charged(&admitted, 100));
    admitted.charged(Key::Lease(45), charged(&admitted, 50));
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(400.0), 1));
    admitted.settled_under(Key::Lease(45), &late, || MINUTE);
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(450.0), 0));
}

/// An engine none of whose limits counts tokens keeps no word: a request's
/// charge there is the word of no limit, which is kept nowhere.
#[test]
fn an_engine_with_no_limit_of_tokens_keeps_no_word() {
    let mut admitted = Admitted::new(1, u64::MAX);
    let requests = Limit::new(RateLimitBy::Admission, Some(10), None, 1.0);
    admitted.limit("budget", vec![requests], [0]);
    assert!(!admitted.trues_up());
    let word = charged(&admitted, 100);
    assert_eq!(word, Charged::NONE);
    admitted.charged(Key::Seed(7), word);
    assert_eq!(kept(&admitted), 0);
}

/// Many threads charge, keep and settle at once, each request under a key
/// of its own: no word is lost and none is settled twice. Each request is
/// charged one token and ends at a prompt of one and an answer of two.
#[test]
fn many_threads_keep_and_settle_each_request_once() {
    const THREADS: u64 = 8;
    const REQUESTS: u64 = 1_000;
    let admitted = limited(u32::MAX);
    thread::scope(|scope| {
        for runner in 0..THREADS {
            let admitted = &admitted;
            scope.spawn(move || {
                let single = leased(Side::Single, 1);
                let ended = good(Side::Single, 1, 2);
                for request in 0..REQUESTS {
                    let key = (runner << 32) | request;
                    admitted.charged(Key::Seed(key), charged(admitted, 1));
                    lent(key, &single, |held| {
                        admitted.settled(held, &ended, || MINUTE);
                    });
                }
            });
        }
    });
    assert_eq!(kept(&admitted), 0, "every word was taken");
    assert_eq!(
        spent(&admitted),
        Some(24_000.0),
        "three tokens a request: its charge of one, and two beyond it"
    );
}
