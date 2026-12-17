use std::{
    mem::{align_of, size_of, size_of_val},
    ptr, thread,
};

use super::{charged::Again, *};

mod amounts;
mod at_default;
mod bounded;
mod burst;
mod enforced;
mod estimated;
mod follows;
mod kinds;
mod over_share;
mod settled;
#[cfg(feature = "controller")]
mod spending;
mod trued;

/// A second on the engine's clock.
const SECOND: u64 = 1_000_000;

/// A minute on the engine's clock.
const MINUTE: u64 = 60 * SECOND;

/// The fingerprint of a request that states no tenant.
const NOBODY: u64 = 0;

/// The fingerprint of the cases' tenant `number`: mixed over every bit, as
/// a host's fingerprint is, so the tenants fall in every shard.
fn tenant(number: u64) -> u64 {
    number.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// The slots of a standard table that takes `capacity` entries at the
/// most: it fills seven slots of eight.
fn slots_of(capacity: usize) -> usize {
    assert_eq!(
        capacity % 7,
        0,
        "a table past its first slots fills seven of eight"
    );
    capacity / 7 * 8
}

impl Limit {
    /// What the limit counted by the series' five results, and the
    /// counters it holds.
    fn tally(&self) -> ([u64; 5], usize) {
        let counts = self.read();
        (counts.results, counts.counters)
    }

    /// What the limit counted under the series' word `result`.
    fn counted(&self, result: &str) -> u64 {
        let at = RESULTS.iter().position(|word| *word == result);
        self.read().results[at.expect("a word the series names")]
    }

    /// How many counters the limit holds.
    fn held(&self) -> usize {
        self.read().counters
    }

    /// How many of `asks` requests of no token the limit charges at `now`,
    /// asked one behind the other with no tenant stated.
    fn passes(&self, asks: usize, now: u64) -> usize {
        let passed = |_: &usize| self.charge(NOBODY, 0, now, |_| ()) == Answer::Passed;
        (0..asks).filter(passed).count()
    }

    /// The slots of the limit's table, over all its shards.
    fn slots(&self) -> usize {
        match self.state.get().map(|state| &state.counters) {
            Some(Slot::Plain(counters)) => counters.slots(),
            Some(Slot::ByKind(counters)) => counters.slots(),
            None => 0,
        }
    }

    /// The causes the limit hands the upkeep's pass now.
    fn says(&self) -> Vec<Answer> {
        let mut said = Vec::new();
        self.unsaid(|cause| said.push(cause));
        said
    }
}

impl<const N: usize> Counters<N> {
    /// The slots of a table by tenant, over all its shards: none for the
    /// one counter of a limit by admission.
    fn slots(&self) -> usize {
        let Self::Tenants(tenants) = self else {
            return 0;
        };
        let slots = |shard: &Shard<N>| slots_of(shard.0.lock().counters.capacity());
        tenants.shards.iter().map(slots).sum()
    }
}

#[test]
fn a_counter_starts_full_and_a_charge_takes_from_it() {
    let limit = Limit::new(RateLimitBy::Admission, Some(3), None, 1.0);
    for _ in 0..3 {
        assert_eq!(
            limit.charge(NOBODY, 10, 0, |_| ()),
            Answer::Passed,
            "the budget holds three requests"
        );
    }
    assert_eq!(
        limit.charge(NOBODY, 10, 0, |_| ()),
        Answer::WouldRefuse,
        "the fourth finds no room"
    );
    assert_eq!(
        limit.tally(),
        ([3, 0, 1, 0, 0], 1),
        "three passed, one would be refused, in one counter"
    );
}

#[test]
fn a_budget_fills_again_evenly_and_never_past_its_amount() {
    let limit = Limit::new(RateLimitBy::Admission, Some(600), None, 1.0);
    assert_eq!(limit.passes(1_000, MINUTE), 600, "a counter starts full");
    assert_eq!(
        limit.passes(1_000, MINUTE + SECOND),
        10,
        "a second gives a sixtieth of the amount back"
    );
    assert_eq!(
        limit.passes(1_000, MINUTE + 31 * SECOND),
        300,
        "thirty seconds give half of it back"
    );
    assert_eq!(
        limit.passes(1_000, 61 * MINUTE),
        600,
        "an hour gives the whole amount back and no more"
    );
}

#[test]
fn a_request_needs_room_in_both_amounts_and_one_with_none_takes_nothing() {
    let limit = Limit::new(RateLimitBy::Admission, Some(10), Some(100), 1.0);
    assert_eq!(limit.charge(NOBODY, 80, 0, |_| ()), Answer::Passed);
    assert_eq!(
        limit.charge(NOBODY, 80, 0, |_| ()),
        Answer::WouldRefuse,
        "the tokens have room for twenty"
    );
    assert_eq!(
        limit.charge(NOBODY, 20, 0, |_| ()),
        Answer::Passed,
        "the request with no room took none of it"
    );
    assert_eq!(
        limit.charge(NOBODY, 1, 0, |_| ()),
        Answer::WouldRefuse,
        "the tokens are spent"
    );
    assert_eq!(
        limit.charge(NOBODY, 0, 0, |_| ()),
        Answer::Passed,
        "and the requests are not"
    );
}

#[test]
fn an_amount_a_limit_does_not_state_has_no_budget() {
    let limit = Limit::new(RateLimitBy::Tenant, None, Some(100), 1.0);
    let one = tenant(1);
    for _ in 0..1_000 {
        assert_eq!(
            limit.charge(one, 0, MINUTE, |_| ()),
            Answer::Passed,
            "requests have no budget"
        );
    }
    assert_eq!(limit.charge(one, 100, MINUTE, |_| ()), Answer::Passed);
    assert_eq!(
        limit.charge(one, 1, MINUTE, |_| ()),
        Answer::WouldRefuse,
        "tokens have one"
    );
    limit.sweep(3 * MINUTE);
    assert_eq!(
        limit.held(),
        0,
        "the counter is dropped once the stated amount has filled again"
    );
}

#[test]
fn a_share_scales_both_amounts() {
    let limit = Limit::new(RateLimitBy::Admission, Some(10), Some(1_000), 0.5);
    let passed = |_: &usize| limit.charge(NOBODY, 100, 0, |_| ()) == Answer::Passed;
    assert_eq!(
        (0..100).filter(passed).count(),
        5,
        "half of ten requests, and of a thousand tokens"
    );
}

#[test]
fn a_clock_behind_the_last_refill_gives_nothing_back() {
    let limit = Limit::new(RateLimitBy::Admission, Some(60), None, 1.0);
    assert_eq!(limit.passes(100, 10 * MINUTE), 60);
    assert_eq!(
        limit.passes(100, 9 * MINUTE),
        0,
        "an earlier clock gives nothing back"
    );
    assert_eq!(
        limit.passes(100, 10 * MINUTE + SECOND),
        1,
        "and it moved no stamp back: a second gives one request"
    );
}

#[test]
fn each_tenant_has_a_counter_of_its_own() {
    let limit = Limit::new(RateLimitBy::Tenant, Some(1), None, 1.0);
    assert_eq!(limit.charge(tenant(1), 0, 0, |_| ()), Answer::Passed);
    assert_eq!(limit.charge(tenant(1), 0, 0, |_| ()), Answer::WouldRefuse);
    assert_eq!(
        limit.charge(tenant(2), 0, 0, |_| ()),
        Answer::Passed,
        "another tenant's budget is whole"
    );
    assert_eq!(limit.held(), 2);
}

#[test]
fn a_request_that_states_no_tenant_passes_a_limit_by_tenant_uncounted() {
    let by_tenant = Limit::new(RateLimitBy::Tenant, Some(1), None, 1.0);
    for _ in 0..3 {
        assert_eq!(by_tenant.charge(NOBODY, 0, 0, |_| ()), Answer::NoTenant);
    }
    assert_eq!(by_tenant.held(), 0, "no counter is kept for it");
    assert_eq!(by_tenant.counted("no-tenant"), 3);
    let by_admission = Limit::new(RateLimitBy::Admission, Some(1), None, 1.0);
    assert_eq!(
        by_admission.charge(NOBODY, 0, 0, |_| ()),
        Answer::Passed,
        "a limit by admission needs no tenant"
    );
    assert_eq!(
        by_admission.charge(tenant(1), 0, 0, |_| ()),
        Answer::WouldRefuse,
        "and charges every tenant in its one counter"
    );
}

#[test]
fn a_limit_counts_tenants_to_its_bound_and_a_new_one_past_it_passes_uncounted() {
    let limit = Limit::new(RateLimitBy::Tenant, Some(1), None, 1.0);
    for number in 0..TENANTS as u64 {
        assert_eq!(
            limit.charge(tenant(number), 0, MINUTE, |_| ()),
            Answer::Passed
        );
    }
    assert_eq!(limit.held(), TENANTS);
    let new = tenant(TENANTS as u64);
    assert_eq!(
        limit.charge(new, 0, MINUTE, |_| ()),
        Answer::PastBound,
        "the table is full"
    );
    assert_eq!(
        limit.held(),
        TENANTS,
        "and it takes no counter past its bound"
    );
    assert_eq!(
        limit.charge(tenant(0), 0, MINUTE, |_| ()),
        Answer::WouldRefuse,
        "a tenant it counts is still judged"
    );
    // Two minutes on every counter has filled again: the pass drops them
    // all, and the new tenant is counted.
    limit.sweep(3 * MINUTE);
    assert_eq!(limit.held(), 0);
    assert_eq!(limit.charge(new, 0, 3 * MINUTE, |_| ()), Answer::Passed);
    assert_eq!(limit.counted("past-bound"), 1);
}

#[test]
fn the_upkeeps_pass_drops_a_counter_that_has_filled_again_and_keeps_one_that_has_not() {
    let limit = Limit::new(RateLimitBy::Tenant, Some(60), None, 1.0);
    assert_eq!(limit.charge(tenant(1), 0, MINUTE, |_| ()), Answer::Passed);
    for _ in 0..60 {
        assert_eq!(limit.charge(tenant(2), 0, MINUTE, |_| ()), Answer::Passed);
    }
    limit.sweep(MINUTE + 2 * SECOND);
    assert_eq!(
        limit.held(),
        1,
        "two seconds give one request back, and not sixty"
    );
    assert_eq!(
        limit.charge(tenant(2), 0, MINUTE + 2 * SECOND, |_| ()),
        Answer::Passed,
        "the counter that stays keeps what it spent, less two seconds' refill"
    );
    limit.sweep(3 * MINUTE);
    assert_eq!(limit.held(), 0);
}

#[test]
fn a_table_gives_its_slots_back_once_its_counters_are_dropped() {
    let limit = Limit::new(RateLimitBy::Tenant, Some(1), None, 1.0);
    for number in 0..10_000 {
        limit.charge(tenant(number), 0, MINUTE, |_| ());
    }
    assert!(limit.slots() >= 10_000, "every counter has a slot");
    limit.sweep(3 * MINUTE);
    assert_eq!(
        (limit.held(), limit.slots()),
        (0, 0),
        "an empty table holds no slot"
    );
}

#[test]
fn a_slot_takes_thirty_two_bytes_and_a_full_limit_sixty_six_a_tenant() {
    assert_eq!(
        size_of::<(u64, Counter<PLAIN>)>(),
        32,
        "a slot holds a tenant's fingerprint and its counter"
    );
    let limit = Limit::new(RateLimitBy::Tenant, Some(1), None, 1.0);
    for number in 0..TENANTS as u64 {
        limit.charge(tenant(number), 0, MINUTE, |_| ());
    }
    // The standard table keeps one byte beside each slot, and sixteen more
    // a table.
    let bytes = limit.slots() * (32 + 1) + SHARDS * 16;
    assert_eq!(bytes, 4_325_632, "sixteen tables of 8,192 slots each");
    assert_eq!(bytes / TENANTS, 66);
}

/// Where `part` begins inside `whole`, in bytes.
fn begins_in<W, P>(whole: &W, part: &P) -> usize {
    ptr::from_ref(part) as usize - ptr::from_ref(whole) as usize
}

#[test]
fn a_charged_request_writes_one_cache_line_of_its_lock() {
    // The slot of a limit that states a kind lies in the state too: four
    // lines, where a state of the plain slot alone took two.
    assert_eq!(
        (size_of::<State>(), align_of::<State>()),
        (256, 128),
        "the state begins on a cache line of its own and fills its lines"
    );
    let state = State::new(RateLimitBy::Admission, false);
    let Slot::Plain(Counters::Admission(lock)) = &state.counters else {
        panic!("a limit by admission that states no kind keeps one lock");
    };
    let data = lock.lock();
    let (counter, judged, _) = &*data;
    let data_at = begins_in(&state, &*data);
    assert!(
        begins_in(&state, lock) < data_at,
        "the lock's byte lies ahead of its data"
    );
    let written = [
        data_at,
        begins_in(&state, counter) + size_of_val(counter),
        begins_in(&state, &judged.passed) + size_of_val(&judged.passed),
    ];
    assert!(
        written.iter().all(|&end| end <= 64),
        "the lock's byte, the counter and the pass count lie on the first line: {written:?}"
    );
    let shard = Shard::<2>::default();
    let counted = shard.0.lock();
    let passed = begins_in(&shard, &counted.judged.passed) + size_of_val(&counted.judged.passed);
    assert!(
        passed <= 64,
        "a shard's pass count lies on its first line: {passed}"
    );
}

#[test]
fn a_charged_request_of_a_kinds_limit_writes_two_cache_lines_at_the_most() {
    let state = State::new(RateLimitBy::Admission, true);
    let Slot::ByKind(Counters::Admission(lock)) = &state.counters else {
        panic!("a limit by admission that states a kind keeps one lock");
    };
    let data = lock.lock();
    let (counter, judged, _) = &*data;
    let written = [
        begins_in(&state, &*data),
        begins_in(&state, counter) + size_of_val(counter),
        begins_in(&state, &judged.passed) + size_of_val(&judged.passed),
    ];
    assert!(
        written.iter().all(|&end| end <= 128),
        "the lock's byte, the longer counter and the pass count lie on two lines: {written:?}"
    );
}

#[test]
fn many_threads_never_take_more_than_the_budget_of_a_limit_by_admission() {
    let limit = Limit::new(RateLimitBy::Admission, Some(500), None, 1.0);
    thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                for _ in 0..1_000 {
                    limit.charge(NOBODY, 0, MINUTE, |_| ());
                }
            });
        }
    });
    assert_eq!(limit.tally().0, [500, 0, 7_500, 0, 0]);
}

#[test]
fn tenants_that_race_for_the_last_places_never_take_a_table_past_its_bound() {
    let limit = Limit::new(RateLimitBy::Tenant, Some(1), None, 1.0);
    let each = TENANTS as u64 / 4;
    thread::scope(|scope| {
        for runner in 0..8 {
            let limit = &limit;
            scope.spawn(move || {
                for number in runner * each..(runner + 1) * each {
                    limit.charge(tenant(number), 0, MINUTE, |_| ());
                }
            });
        }
    });
    assert_eq!(
        limit.held(),
        TENANTS,
        "eight threads brought twice the bound of tenants"
    );
    assert_eq!(limit.counted("passed"), TENANTS as u64);
    assert_eq!(limit.counted("past-bound"), TENANTS as u64);
}

#[test]
fn a_limit_hands_each_cause_of_an_uncounted_request_once() {
    let limit = Limit::new(RateLimitBy::Tenant, Some(1), None, 1.0);
    assert!(limit.says().is_empty(), "nothing passed uncounted yet");
    limit.charge(NOBODY, 0, MINUTE, |_| ());
    limit.charge(NOBODY, 0, MINUTE, |_| ());
    assert_eq!(limit.says(), [Answer::NoTenant]);
    assert!(limit.says().is_empty(), "a cause is handed once");
    for number in 0..=TENANTS as u64 {
        limit.charge(tenant(number), 0, MINUTE, |_| ());
    }
    assert_eq!(limit.says(), [Answer::PastBound]);
    limit.charge(NOBODY, 0, MINUTE, |_| ());
    assert!(limit.says().is_empty(), "and not again for a later request");
    let next = Limit::new(RateLimitBy::Tenant, Some(1), None, 1.0);
    next.succeed(&limit);
    assert!(
        next.says().is_empty(),
        "the next document's limit has passed nothing uncounted yet"
    );
    next.charge(NOBODY, 0, MINUTE, |_| ());
    assert_eq!(
        next.says(),
        [Answer::NoTenant],
        "and it says the cause anew where it does"
    );
}

#[test]
fn a_limit_takes_over_what_its_place_spent_under_the_same_key_and_the_new_amount_at_once() {
    let standing = Limit::new(RateLimitBy::Admission, Some(10), None, 1.0);
    assert_eq!(standing.passes(100, MINUTE), 10);
    let next = Limit::new(RateLimitBy::Admission, Some(25), None, 1.0);
    next.succeed(&standing);
    assert_eq!(
        next.passes(100, MINUTE),
        15,
        "ten of the twenty-five were spent under the document before"
    );
    assert_eq!(
        standing.charge(NOBODY, 0, MINUTE, |_| ()),
        Answer::WouldRefuse,
        "a request still decided under that document is judged in the same counter"
    );
    assert_eq!(next.counted("passed"), 25, "the counts go on by the place");
    let other = Limit::new(RateLimitBy::Tenant, Some(10), None, 1.0);
    other.succeed(&next);
    assert_eq!(
        (other.by(), other.counted("passed")),
        (RateLimitBy::Tenant, 0),
        "a limit by another key starts with its own state"
    );
}

/// A settle pays a counter the time it idled by the amounts it was spent
/// under, so the limit that takes it over pays the time behind the settle
/// alone. Sixty requests spent of sixty a minute, two idle minutes, then
/// one a minute: the counter is full again at the push, and a tenant's is
/// dropped. Settled half a minute behind its charges, thirty stay spent,
/// and one a minute gives them back in thirty minutes.
#[test]
fn a_settled_limit_is_paid_its_idle_time_by_the_amounts_it_was_spent_under() {
    for by in [RateLimitBy::Admission, RateLimitBy::Tenant] {
        let charged = |limit: &Limit, now| limit.charge(tenant(1), 0, now, |_| ());
        let spent = || {
            let standing = Limit::new(by, Some(60), None, 1.0);
            for _ in 0..60 {
                assert_eq!(charged(&standing, MINUTE), Answer::Passed);
            }
            standing
        };
        let succeeding = |standing: &Limit| {
            let next = Limit::new(by, Some(1), None, 1.0);
            next.succeed(standing);
            next
        };

        let standing = spent();
        let pushed = 3 * MINUTE;
        standing.settle(pushed);
        let kept = usize::from(by == RateLimitBy::Admission);
        assert_eq!(standing.held(), kept, "{by:?}: a counter that filled");
        let next = succeeding(&standing);
        assert_eq!(charged(&next, pushed), Answer::Passed, "{by:?}");
        assert_eq!(
            charged(&next, pushed),
            Answer::WouldRefuse,
            "{by:?}: one a minute behind the push"
        );

        let standing = spent();
        let pushed = MINUTE + 30 * SECOND;
        standing.settle(pushed);
        assert_eq!(standing.held(), 1, "{by:?}: thirty are still spent");
        let next = succeeding(&standing);
        assert_eq!(
            charged(&next, pushed + 30 * MINUTE - SECOND),
            Answer::WouldRefuse,
            "{by:?}: the thirty a second short of thirty minutes"
        );
        assert_eq!(
            charged(&next, pushed + 30 * MINUTE + SECOND),
            Answer::Passed,
            "{by:?}"
        );
    }
}

#[test]
fn an_answer_stands_at_the_place_of_its_word_among_the_results() {
    let words = [
        (Answer::Passed, "passed"),
        (Answer::WouldRefuse, "would-refuse"),
        (Answer::NoTenant, "no-tenant"),
        (Answer::PastBound, "past-bound"),
    ];
    for (answer, word) in words {
        assert_eq!(RESULTS[answer as usize], word);
    }
    assert_eq!(RESULTS[1], "refused", "a refusal's word keeps its place");
}

/// A measurement for the Numbers table, not a check: run in release with
/// `--ignored measure --nocapture`. What one charge costs where many
/// threads charge at once. A limit by admission is one counter behind one
/// lock. A limit by tenant keeps its counters in sixteen tables, and each
/// thread here charges 256 tenants of its own. Each row is the middle of
/// five rounds, in nanoseconds a charge on one thread.
#[test]
#[ignore = "a measurement for the Numbers table; run in release with --nocapture"]
#[expect(
    clippy::print_stdout,
    reason = "the measurement reports its rows on stdout under --nocapture"
)]
fn measure_a_charge_under_many_threads() {
    use std::{hint::black_box, sync::Barrier, time::Instant};

    const CHARGES: u64 = 200_000;
    const ROUNDS: usize = 5;
    // An amount that never runs out: every charge takes its counter's lock
    // and takes from the counter.
    let amount = Some(u32::MAX);
    println!("threads\tby\tns_a_charge");
    for threads in [1_u64, 2, 8, 32, 64] {
        for (by, name) in [
            (RateLimitBy::Admission, "admission"),
            (RateLimitBy::Tenant, "tenant"),
        ] {
            let mut rounds = Vec::with_capacity(ROUNDS);
            for _ in 0..ROUNDS {
                let limit = Limit::new(by, amount, amount, 1.0);
                let barrier = Barrier::new(usize::try_from(threads).expect("a few threads"));
                let nanos: u128 = thread::scope(|scope| {
                    let runners: Vec<_> = (0..threads)
                        .map(|runner| {
                            let (limit, barrier) = (&limit, &barrier);
                            scope.spawn(move || {
                                barrier.wait();
                                let start = Instant::now();
                                for turn in 0..CHARGES {
                                    let who = tenant(runner * 256 + turn % 256);
                                    black_box(limit.charge(who, 1, MINUTE + turn, |_| ()));
                                }
                                start.elapsed().as_nanos()
                            })
                        })
                        .collect();
                    let joined = runners.into_iter().map(|runner| runner.join());
                    joined.map(|nanos| nanos.expect("a runner ends")).sum()
                });
                rounds.push(nanos / u128::from(threads * CHARGES));
            }
            rounds.sort_unstable();
            println!("{threads}\t{name}\t{}", rounds[ROUNDS / 2]);
        }
    }
}

/// A measurement for the Numbers table, not a check: run in release with
/// `--ignored measure --nocapture`. What the upkeep's pass costs over one
/// full limit by tenant: a pass that keeps every counter, as the middle
/// of nine, and the pass that drops them all. Each row is in microseconds
/// a pass and in nanoseconds a counter.
#[test]
#[ignore = "a measurement for the Numbers table; run in release with --nocapture"]
#[expect(
    clippy::print_stdout,
    reason = "the measurement reports its rows on stdout under --nocapture"
)]
fn measure_the_upkeeps_pass_over_a_full_limit() {
    use std::time::Instant;

    const PASSES: u64 = 9;
    // One request a minute: a counter that spent it fills again a minute
    // later, and not before.
    let limit = Limit::new(RateLimitBy::Tenant, Some(1), None, 1.0);
    for number in 0..TENANTS as u64 {
        limit.charge(tenant(number), 0, MINUTE, |_| ());
    }
    assert_eq!(limit.held(), TENANTS, "a full limit");
    let mut kept = Vec::new();
    for pass in 0..PASSES {
        let start = Instant::now();
        limit.sweep(MINUTE + SECOND + pass);
        kept.push(start.elapsed().as_nanos());
    }
    assert_eq!(limit.held(), TENANTS, "a pass within the minute drops none");
    kept.sort_unstable();
    let kept = kept[kept.len() / 2];
    let start = Instant::now();
    limit.sweep(3 * MINUTE);
    let dropped = start.elapsed().as_nanos();
    assert_eq!(
        limit.held(),
        0,
        "a pass behind the minute drops every counter"
    );
    let tenants = TENANTS as u128;
    println!("pass\tmicros\tns_a_counter");
    println!("keeps every counter\t{}\t{}", kept / 1_000, kept / tenants);
    println!(
        "drops every counter\t{}\t{}",
        dropped / 1_000,
        dropped / tenants
    );
}
