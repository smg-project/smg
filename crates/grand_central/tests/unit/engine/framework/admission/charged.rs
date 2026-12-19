//! A successful single or decode settles its recorded charge once against reported token counts.
//! Failure or release of the request consumes the record but keeps the charge in these tests.
//! If the charge key is already occupied, both requests pay but only the first record can settle.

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

/// The admission counts tokens per minute without enforcing the limit.
fn limited(tokens: u32) -> Admitted {
    let mut admitted = Admitted::new(1, u64::MAX);
    let limit = Limit::new(RateLimitBy::Admission, None, Some(tokens), 1.0);
    admitted.limit("budget", vec![limit], [0]);
    admitted
}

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

/// Prefill holds the lease for a pair.
fn leased(side: Side, id: u64) -> Lease {
    Lease {
        id: LeaseId(id),
        side,
        ..Lease::default()
    }
}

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

/// `tokens_in` counts prompt tokens and `tokens_out` counts answer tokens.
fn good(side: Side, tokens_in: u32, tokens_out: u32) -> Outcome {
    Outcome {
        side,
        tokens_in,
        tokens_out,
        ..Outcome::reported(200, TransportClass::Ok)
    }
}

/// A host keys a single request's charge by seed.
#[test]
fn a_charge_stands_under_its_requests_key_until_its_end_takes_it() {
    let admitted = limited(1_000);
    assert!(admitted.trues_up());
    admitted.charged(Key::Seed(7), charged(&admitted, 100));
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(100.0), 1));
    admitted.charged(Key::Seed(7), charged(&admitted, 300));
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(400.0), 1));
    let single = leased(Side::Single, 1);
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

/// Prefill leaves a dispatched decode's charge under the pair's lease regardless of seed.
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

    // No decode call is pending, so releasing decode drops the record.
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

/// Releasing both sides drops even a chosen decode's record without adjusting the charge.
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

/// If the next event releases only the issued decode, its charge returns from `asked` to `chosen`.
#[test]
fn a_decode_call_that_takes_no_decode_leaves_the_word_chosen_again() {
    let admitted = limited(1_000);
    let decode = good(Side::Decode, 120, 30);
    let again = leased(Side::Prefill, 61);
    admitted.charged(Key::Lease(61), charged(&admitted, 100));
    admitted.stands_chosen(Key::Lease(61));
    admitted.asked(Key::Lease(61));
    assert_eq!((kept(&admitted), chosen(&admitted)), (1, 0));
    lent(7, &again, |held| admitted.decode_given_up(held));
    assert_eq!(
        (kept(&admitted), chosen(&admitted)),
        (1, 1),
        "the word stands chosen again"
    );
    // The original choice can still go without another decode call.
    admitted.went(Key::Lease(61));
    lent(7, &again, |held| admitted.never_went(held));
    lent(7, &again, |held| admitted.settled(held, &decode, || MINUTE));
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(150.0), 0));

    // Decode can settle directly from `asked` before prefill ends.
    let ahead = leased(Side::Prefill, 62);
    admitted.charged(Key::Lease(62), charged(&admitted, 100));
    admitted.stands_chosen(Key::Lease(62));
    admitted.asked(Key::Lease(62));
    lent(7, &ahead, |held| admitted.settled(held, &decode, || MINUTE));
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(300.0), 0));
    lent(7, &ahead, |held| admitted.never_went(held));
    assert_eq!(kept(&admitted), 0);

    // After prefill's last word the issued decode is out, so release ends its charge record.
    let out = leased(Side::Prefill, 63);
    admitted.charged(Key::Lease(63), charged(&admitted, 100));
    admitted.stands_chosen(Key::Lease(63));
    admitted.asked(Key::Lease(63));
    lent(7, &out, |held| admitted.never_went(held));
    assert_eq!((kept(&admitted), chosen(&admitted)), (1, 0));
    lent(7, &out, |held| admitted.decode_given_up(held));
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(400.0), 0));

    let never = leased(Side::Prefill, 64);
    admitted.charged(Key::Lease(64), charged(&admitted, 100));
    admitted.stands_chosen(Key::Lease(64));
    admitted.asked(Key::Lease(64));
    lent(7, &never, |held| admitted.decode_given_up(held));
    lent(7, &never, |held| admitted.never_went(held));
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(500.0), 0));
}

/// Filing by lease keeps charges separate for singles with the same seed, in either filing order.
#[cfg(feature = "controller")]
#[test]
fn a_filing_keeps_the_word_under_its_leases_number() {
    let admitted = limited(1_000);
    // Each charge stays with the deciding thread until filing.
    let first = charged(&admitted, 100);
    let second = charged(&admitted, 300);
    admitted.charged(Key::Lease(42), second);
    admitted.charged(Key::Lease(41), first);
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(400.0), 2));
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
    let short = good(Side::Single, 100, 50);
    admitted.settled_under(Key::Lease(42), &short, || MINUTE);
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(300.0), 0));
}

/// Rekeying a booking leaves the host's seed charge out of reach of the controller's lease.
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

    admitted.charged(Key::Seed(10), charged(&admitted, 50));
    admitted.active().rekey(admitted.generation, 10, 44);
    admitted.settled_under(Key::Lease(44), &late, || MINUTE);
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(250.0), 1));
    admitted.given_up_under(Key::Seed(10));
    assert_eq!(kept(&admitted), 0);

    admitted.charged(Key::Lease(45), charged(&admitted, 100));
    admitted.charged(Key::Lease(45), charged(&admitted, 50));
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(400.0), 1));
    admitted.settled_under(Key::Lease(45), &late, || MINUTE);
    assert_eq!((spent(&admitted), kept(&admitted)), (Some(450.0), 0));
}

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

/// Distinct keys isolate concurrent settlement from the duplicate-key case.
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
