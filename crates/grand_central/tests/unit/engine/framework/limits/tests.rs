use std::{
    mem::{align_of, size_of, size_of_val},
    ptr, slice, thread,
};

use super::{charged::Again, *};

mod amounts;
mod at_default;
mod burst;
mod enforced;
mod entries;
mod follows;
mod over_share;
mod trued;

/// A second on the engine's clock.
const SECOND: u64 = 1_000_000;

/// A minute on the engine's clock.
const MINUTE: u64 = 60 * SECOND;

/// A budget that fills one token each microsecond.
const A_MICRO: u32 = 60_000_000;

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
    /// What the limit counted by result, and the counters it holds.
    fn tally(&self) -> ([u64; 3], usize) {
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
    pub(crate) fn passes(&self, asks: usize, now: u64) -> usize {
        let passed = |_: &usize| judge(slice::from_ref(self), NOBODY, 0, now).is_none();
        (0..asks).filter(passed).count()
    }

    /// The slots of the limit's table, over all its shards.
    fn slots(&self) -> usize {
        match self.state.get().map(AsRef::as_ref) {
            Some(State::Plain(counters)) => counters.slots(),
            Some(State::WithOutput(counters)) => counters.slots(),
            None => 0,
        }
    }

    /// The warning the upkeep's pass writes for this limit.
    fn says(&self) -> String {
        crate::engine::framework::admission::edges::tests::logged(|| self.say("batch", 0))
    }
}

impl<const N: usize> Counters<N> {
    /// The slots of the tenants' table, over all its shards.
    fn slots(&self) -> usize {
        let slots = |shard: &Shard<N>| slots_of(shard.0.lock().counters.capacity());
        self.tenants.shards.iter().map(slots).sum()
    }
}

/// The refusal of a request that `amount` keeps out for `secs` seconds.
const fn out_of(amount: LimitAmount, secs: u16) -> NoRoom {
    NoRoom {
        retry_after_secs: secs,
        amount: Some(amount),
    }
}

#[test]
fn a_counter_starts_full_and_a_charge_takes_from_it() {
    let limits = [Limit::new([Some(3), None, None], 1.0)];
    for _ in 0..3 {
        assert_eq!(
            judge(&limits, tenant(1), 10, 0),
            None,
            "the budget holds three requests"
        );
    }
    assert_eq!(
        judge(&limits, tenant(1), 10, 0),
        Some(out_of(LimitAmount::Requests, 20)),
        "the fourth finds no room"
    );
    assert_eq!(
        limits[0].tally(),
        ([3, 1, 0], 1),
        "three passed, one refused, in one counter"
    );
}

#[test]
fn a_budget_fills_again_evenly_and_never_past_its_amount() {
    let limit = Limit::new([Some(600), None, None], 1.0);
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
    let limits = [Limit::new([Some(10), Some(100), None], 1.0)];
    assert_eq!(judge(&limits, NOBODY, 80, 0), None);
    assert_eq!(
        judge(&limits, NOBODY, 80, 0),
        Some(out_of(LimitAmount::Tokens, 36)),
        "the tokens have room for twenty"
    );
    assert_eq!(
        judge(&limits, NOBODY, 20, 0),
        None,
        "the request with no room took none of it"
    );
    assert_eq!(
        judge(&limits, NOBODY, 1, 0),
        Some(out_of(LimitAmount::Tokens, 1)),
        "the tokens are spent"
    );
    assert_eq!(
        judge(&limits, NOBODY, 0, 0),
        None,
        "and the requests are not"
    );
}

#[test]
fn an_amount_a_limit_does_not_state_has_no_budget() {
    let limits = [Limit::new([None, Some(100), None], 1.0)];
    let one = tenant(1);
    for _ in 0..1_000 {
        assert_eq!(
            judge(&limits, one, 0, MINUTE),
            None,
            "requests have no budget"
        );
    }
    assert_eq!(judge(&limits, one, 100, MINUTE), None);
    assert_eq!(
        judge(&limits, one, 1, MINUTE),
        Some(out_of(LimitAmount::Tokens, 1)),
        "tokens have one"
    );
    limits[0].settle(3 * MINUTE);
    assert_eq!(
        limits[0].held(),
        0,
        "the counter is dropped once the stated amount has filled again"
    );
}

#[test]
fn a_share_scales_both_amounts() {
    let limits = [Limit::new([Some(10), Some(1_000), None], 0.5)];
    let passed = |_: &usize| judge(&limits, NOBODY, 100, 0).is_none();
    assert_eq!(
        (0..100).filter(passed).count(),
        5,
        "half of ten requests, and of a thousand tokens"
    );
}

#[test]
fn a_clock_behind_the_last_refill_gives_nothing_back() {
    let limit = Limit::new([Some(60), None, None], 1.0);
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
    let limits = [Limit::new([Some(1), None, None], 1.0)];
    assert_eq!(judge(&limits, tenant(1), 0, 0), None);
    assert_eq!(
        judge(&limits, tenant(1), 0, 0),
        Some(out_of(LimitAmount::Requests, 60))
    );
    assert_eq!(
        judge(&limits, tenant(2), 0, 0),
        None,
        "another tenant's budget is whole"
    );
    assert_eq!(limits[0].held(), 2);
}

#[test]
fn requests_that_state_no_tenant_share_one_budget() {
    let limits = [Limit::new([Some(1), None, None], 1.0)];
    assert_eq!(judge_marking(&limits, NOBODY, 0, 0), Ok(1));
    for _ in 0..2 {
        assert_eq!(
            judge(&limits, NOBODY, 0, 0),
            Some(out_of(LimitAmount::Requests, 60))
        );
    }
    assert_eq!(
        limits[0].tally(),
        ([1, 2, 0], 0),
        "the shared budget is none of the table's counters"
    );
    assert_eq!(judge(&limits, tenant(1), 0, 0), None);
    assert_eq!(limits[0].tally(), ([2, 2, 0], 1), "a tenant's own counter");
}

#[test]
fn a_limit_counts_tenants_to_its_bound_and_a_new_one_past_it_passes_uncounted() {
    let limits = [Limit::new([Some(1), None, None], 1.0)];
    for number in 0..TENANTS as u64 {
        assert_eq!(judge_marking(&limits, tenant(number), 0, MINUTE), Ok(1));
    }
    assert_eq!(limits[0].held(), TENANTS);
    let new = tenant(TENANTS as u64);
    assert_eq!(
        judge_marking(&limits, new, 0, MINUTE),
        Ok(0),
        "the table is full"
    );
    assert_eq!(
        limits[0].held(),
        TENANTS,
        "and it takes no counter past its bound"
    );
    assert_eq!(
        judge(&limits, tenant(0), 0, MINUTE),
        Some(out_of(LimitAmount::Requests, 60)),
        "a tenant it counts is still judged"
    );
    // Two minutes on every counter has filled again: the pass drops them
    // all, and the new tenant is counted.
    limits[0].settle(3 * MINUTE);
    assert_eq!(limits[0].held(), 0);
    assert_eq!(judge_marking(&limits, new, 0, 3 * MINUTE), Ok(1));
    assert_eq!(limits[0].counted("past-bound"), 1);
}

#[test]
fn the_upkeeps_pass_drops_a_counter_that_has_filled_again_and_keeps_one_that_has_not() {
    let limits = [Limit::new([Some(60), None, None], 1.0)];
    assert_eq!(judge(&limits, tenant(1), 0, MINUTE), None);
    for _ in 0..60 {
        assert_eq!(judge(&limits, tenant(2), 0, MINUTE), None);
    }
    limits[0].settle(MINUTE + 2 * SECOND);
    assert_eq!(
        limits[0].held(),
        1,
        "two seconds refill the first tenant's budget"
    );
    assert_eq!(
        judge(&limits, tenant(2), 0, MINUTE + 2 * SECOND),
        None,
        "the counter that stays keeps what it spent, less two seconds' refill"
    );
    limits[0].settle(3 * MINUTE);
    assert_eq!(limits[0].held(), 0);
}

#[test]
fn a_table_gives_its_slots_back_once_its_counters_are_dropped() {
    let limits = [Limit::new([Some(1), None, None], 1.0)];
    for number in 0..10_000 {
        let _ = judge(&limits, tenant(number), 0, MINUTE);
    }
    assert!(limits[0].slots() >= 10_000, "every counter has a slot");
    limits[0].settle(3 * MINUTE);
    assert_eq!(
        (limits[0].held(), limits[0].slots()),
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
    let limits = [Limit::new([Some(1), None, None], 1.0)];
    for number in 0..TENANTS as u64 {
        let _ = judge(&limits, tenant(number), 0, MINUTE);
    }
    // The standard table keeps one byte beside each slot, and sixteen more
    // a table.
    let bytes = limits[0].slots() * (32 + 1) + SHARDS * 16;
    assert_eq!(bytes, 4_325_632, "sixteen tables of 8,192 slots each");
    assert_eq!(bytes / TENANTS, 66);
}

/// A counter with an output budget keeps one more amount in each slot.
#[test]
fn a_slot_with_an_output_budget_takes_forty_bytes_and_one_without_thirty_two() {
    assert_eq!(size_of::<Counter<EVERY>>(), 32);
    assert_eq!(size_of::<(u64, Counter<EVERY>)>(), 40);
    assert_eq!(size_of::<(u64, Counter<PLAIN>)>(), 32);
    assert_eq!(size_of::<Shard<PLAIN>>(), 128);
    assert_eq!(size_of::<Shard<EVERY>>(), 128);
}

/// The output budget selects the counters and the tokens told by a limit.
/// A read makes no state.
#[test]
fn a_limit_keeps_the_slot_that_its_amounts_ask_for() {
    let plain = Limit::new([Some(1), Some(10), None], 1.0);
    let requests = Limit::new([Some(1), None, None], 1.0);
    for limit in [&plain, &requests] {
        assert!(!limit.counts_output());
        assert_eq!(limit.read().told, None);
        assert!(limit.state.get().is_none());
        assert!(matches!(&**limit.state(), State::Plain(_)));
    }
    assert!(plain.counts_tokens() && !requests.counts_tokens());

    let own = Limit::new([Some(1), None, Some(5)], 1.0);
    let named = Limit::new([Some(1), None, None], 1.0)
        .with_tenants([(tenant(1), [None, None, Some(5)])], 1.0);
    for limit in [own, named] {
        assert!(limit.counts_output() && limit.counts_tokens());
        assert_eq!(limit.read().told, Some(0));
        assert_eq!(limit.read().states, [true, false, true]);
        assert!(limit.state.get().is_none());
        assert!(matches!(&**limit.state(), State::WithOutput(_)));
    }
}

/// Where `part` begins inside `whole`, in bytes.
fn begins_in<W, P>(whole: &W, part: &P) -> usize {
    ptr::from_ref(part) as usize - ptr::from_ref(whole) as usize
}

#[test]
fn a_charged_request_writes_one_cache_line_of_its_lock() {
    assert_eq!(
        (size_of::<Shared<PLAIN>>(), align_of::<Shared<PLAIN>>()),
        (128, 128),
        "the shared lock begins on a line of its own"
    );
    let shared = Shared::<PLAIN>::default();
    let lock = &shared.0;
    let data = lock.lock();
    let (counter, judged, _) = &*data;
    let data_at = begins_in(&shared, &*data);
    assert!(
        begins_in(&shared, lock) < data_at,
        "the lock's byte lies ahead of its data"
    );
    let written = [
        data_at,
        begins_in(&shared, counter) + size_of_val(counter),
        begins_in(&shared, &judged.passed) + size_of_val(&judged.passed),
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
fn a_charge_under_an_output_budget_writes_two_cache_lines_at_the_most() {
    let shared = Shared::<EVERY>::default();
    let lock = &shared.0;
    let data = lock.lock();
    let (counter, judged, _) = &*data;
    let written = [
        begins_in(&shared, &*data),
        begins_in(&shared, counter) + size_of_val(counter),
        begins_in(&shared, &judged.passed) + size_of_val(&judged.passed),
    ];
    assert!(
        written.iter().all(|&end| end <= 128),
        "the lock's byte, the longer counter and the pass count lie on two lines: {written:?}"
    );
}

#[test]
fn many_threads_never_take_more_than_the_budget_of_requests_that_state_no_tenant() {
    let limits = [Limit::new([Some(500), None, None], 1.0)];
    thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                for _ in 0..1_000 {
                    let _ = judge(&limits, NOBODY, 0, MINUTE);
                }
            });
        }
    });
    assert_eq!(limits[0].tally().0, [500, 7_500, 0]);
}

#[test]
fn tenants_that_race_for_the_last_places_never_take_a_table_past_its_bound() {
    let limits = [Limit::new([Some(1), None, None], 1.0)];
    let each = TENANTS as u64 / 4;
    thread::scope(|scope| {
        for runner in 0..8 {
            let limits = &limits;
            scope.spawn(move || {
                for number in runner * each..(runner + 1) * each {
                    let _ = judge(limits, tenant(number), 0, MINUTE);
                }
            });
        }
    });
    assert_eq!(
        limits[0].held(),
        TENANTS,
        "eight threads brought twice the bound of tenants"
    );
    assert_eq!(limits[0].counted("passed"), TENANTS as u64);
    assert_eq!(limits[0].counted("past-bound"), TENANTS as u64);
}

#[test]
fn a_limit_warns_once_when_a_tenant_passes_its_bound() {
    let limits = [Limit::new([Some(1), None, None], 1.0)];
    assert_eq!(judge_marking(&limits, NOBODY, 0, MINUTE), Ok(1));
    assert!(limits[0].says().is_empty());
    let new = tenant(TENANTS as u64);
    for number in 0..TENANTS as u64 {
        assert_eq!(judge_marking(&limits, tenant(number), 0, MINUTE), Ok(1));
    }
    assert!(limits[0].says().is_empty());
    assert_eq!(judge_marking(&limits, new, 0, MINUTE), Ok(0));
    assert_eq!(judge_marking(&limits, new, 0, MINUTE), Ok(0));
    let warning = "a new tenant passes it uncounted";
    let said = limits[0].says();
    assert!(said.contains(warning), "{said}");
    assert_eq!(said.lines().count(), 1, "{said}");
    assert_eq!(judge_marking(&limits, new, 0, MINUTE), Ok(0));
    assert!(limits[0].says().is_empty(), "the warning is told once");

    let next = [Limit::new([Some(1), None, None], 1.0)];
    next[0].succeed(&limits[0]);
    assert!(next[0].says().is_empty());
    assert_eq!(judge_marking(&next, new, 0, MINUTE), Ok(0));
    assert_eq!(next[0].says().matches(warning).count(), 1);
}

#[test]
fn a_limit_takes_over_what_its_place_spent_and_the_new_amount_at_once() {
    let standing = Limit::new([Some(10), None, None], 1.0);
    assert_eq!(standing.passes(100, MINUTE), 10);
    let who = tenant(1);
    let next =
        Limit::new([Some(25), None, None], 1.0).with_tenants([(who, [Some(1), None, None])], 1.0);
    next.succeed(&standing);
    assert_eq!(
        next.passes(100, MINUTE),
        15,
        "ten of the twenty-five were spent under the document before"
    );
    assert_eq!(
        judge(slice::from_ref(&standing), NOBODY, 0, MINUTE),
        Some(out_of(LimitAmount::Requests, 96)),
        "a request still decided under that document is judged in the same counter"
    );
    assert_eq!(next.counted("passed"), 25, "the counts go on by the place");
    let limits = slice::from_ref(&next);
    assert_eq!(
        judge(limits, who, 0, MINUTE),
        None,
        "the tenant's own budget"
    );
    assert_eq!(
        judge(limits, who, 0, MINUTE),
        Some(out_of(LimitAmount::Requests, 60))
    );
    assert_eq!(next.held(), 1, "the tenant's counter alone is in the table");
}

/// A limit that gains or loses its output budget takes over what its place
/// spent of requests and tokens, as the push settled it. Its counts start
/// from zero. The output's budget starts full where it comes, and its debt
/// ends where it goes: a tenant with no other debt then takes no place.
#[test]
fn a_limit_keeps_what_was_spent_where_its_output_budget_comes_or_goes() {
    let limit = |output| Limit::new([Some(2), None, output], 1.0);
    let (who, other) = (tenant(1), tenant(2));
    // How many of five requests of `tenant` the limit charges at `now`.
    let passes = |limit: &Limit, tenant, now| {
        let passed = |_: &u8| judge(slice::from_ref(limit), tenant, 0, now).is_none();
        (0..5).filter(passed).count()
    };
    let output = |limit: &Limit, tenant| limit.spent_of(tenant, LimitAmount::OutputTokens);
    let standing = limit(None);
    for tenant in [NOBODY, who] {
        assert_eq!(passes(&standing, tenant, MINUTE), 2, "{tenant}");
        assert_eq!(
            output(&standing, tenant),
            None,
            "{tenant}: no output is kept"
        );
    }
    assert_eq!(standing.tally(), ([4, 6, 0], 1));

    // The engine settles the standing limit at a push, and the next one
    // takes over then.
    standing.settle(MINUTE);
    let gained = limit(Some(10));
    gained.succeed(&standing);
    assert_eq!(gained.tally(), ([0; 3], 1), "the counts start from zero");
    for tenant in [NOBODY, who] {
        assert_eq!(
            passes(&gained, tenant, MINUTE),
            0,
            "{tenant}: both are spent"
        );
        assert_eq!(
            output(&gained, tenant),
            Some(0.0),
            "{tenant}: a full budget"
        );
    }
    assert_eq!(gained.read().refused, [10, 0, 0]);
    assert_eq!(gained.read().told, Some(0));

    // A minute later another tenant's answer of forty tokens leaves its
    // output thirty in debt. The first tenant asks once, forty-five
    // seconds behind it.
    let later = 2 * MINUTE;
    let word = trued::charged(slice::from_ref(&gained), other, 0, later);
    trued::true_up(slice::from_ref(&gained), word, 0, 40, || later);
    assert_eq!(output(&gained, other), Some(40.0));
    assert_eq!(gained.read().told, Some(40));
    let asked = later + 45 * SECOND;
    assert_eq!(judge(slice::from_ref(&gained), who, 0, asked), None);

    // Five seconds on, the output's budget goes. The other tenant's
    // request has filled again and its debt ends: it takes no place.
    let pushed = asked + 5 * SECOND;
    gained.settle(pushed);
    assert_eq!(gained.held(), 2, "a debt of the output keeps a counter");
    let lost = limit(None);
    lost.succeed(&gained);
    assert_eq!(lost.tally(), ([0; 3], 1), "the first tenant's alone");
    assert_eq!(output(&lost, who), None);
    assert_eq!(lost.read().told, None);
    assert_eq!(passes(&lost, who, pushed), 1, "one request is still spent");
    assert_eq!(passes(&lost, other, pushed), 2, "a full budget");

    lost.settle(pushed);
    let again = limit(Some(10));
    again.succeed(&lost);
    for tenant in [who, other] {
        assert_eq!(
            output(&again, tenant),
            Some(0.0),
            "{tenant}: a full budget once more"
        );
    }
    assert_eq!(
        again.read().told,
        Some(0),
        "the output is told from nothing"
    );
    assert_eq!(passes(&again, who, pushed), 0);
}

/// A settle pays a counter the time it idled by the amounts it was spent
/// under, so the limit that takes it over pays the time behind the settle
/// alone. Sixty requests spent of sixty a minute, two idle minutes, then
/// one a minute: the counter is full again at the push, and a tenant's is
/// dropped. Settled half a minute behind its charges, thirty stay spent,
/// and one a minute gives them back in thirty minutes.
#[test]
fn a_settled_limit_is_paid_its_idle_time_by_the_amounts_it_was_spent_under() {
    for who in [NOBODY, tenant(1)] {
        let charged = |limit: &Limit, now| judge(slice::from_ref(limit), who, 0, now);
        let spent = || {
            let standing = Limit::new([Some(60), None, None], 1.0);
            for _ in 0..60 {
                assert_eq!(charged(&standing, MINUTE), None);
            }
            standing
        };
        let succeeding = |standing: &Limit| {
            let next = Limit::new([Some(1), None, None], 1.0);
            next.succeed(standing);
            next
        };

        let standing = spent();
        let pushed = 3 * MINUTE;
        standing.settle(pushed);
        assert_eq!(standing.held(), 0, "{who}: a counter that filled");
        let next = succeeding(&standing);
        assert_eq!(charged(&next, pushed), None, "{who}");
        assert_eq!(
            charged(&next, pushed),
            Some(out_of(LimitAmount::Requests, 60)),
            "{who}: one a minute behind the push"
        );

        let standing = spent();
        let pushed = MINUTE + 30 * SECOND;
        standing.settle(pushed);
        // The shared counter is none of the table's.
        let kept = usize::from(who != NOBODY);
        assert_eq!(standing.held(), kept, "{who}: thirty are still spent");
        let next = succeeding(&standing);
        assert_eq!(
            charged(&next, pushed + 30 * MINUTE - SECOND),
            Some(out_of(LimitAmount::Requests, 1)),
            "{who}: the thirty a second short of thirty minutes"
        );
        assert_eq!(charged(&next, pushed + 30 * MINUTE + SECOND), None, "{who}");
    }
}

#[test]
fn an_answer_stands_at_the_place_of_its_word_among_the_results() {
    assert_eq!(RESULTS, ["passed", "refused", "past-bound"]);
    assert_eq!(RESULTS[REFUSED], "refused");
}

/// A measurement for the Numbers table, not a check: run in release with
/// `--ignored measure --nocapture`. What one charge costs where many
/// threads charge at once. Requests that state no tenant share one lock.
/// Named tenants fall in sixteen tables. Each thread charges 256 of them.
/// Each row is the middle of five rounds, in nanoseconds a charge on one thread.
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
    println!("threads\ttenants\tns_a_charge");
    for threads in [1_u64, 2, 8, 32, 64] {
        for (named, name) in [(false, "none"), (true, "named")] {
            let mut rounds = Vec::with_capacity(ROUNDS);
            for _ in 0..ROUNDS {
                let limits = [Limit::new([amount, amount, None], 1.0)];
                let barrier = Barrier::new(usize::try_from(threads).expect("a few threads"));
                let nanos: u128 = thread::scope(|scope| {
                    let runners: Vec<_> = (0..threads)
                        .map(|runner| {
                            let (limits, barrier) = (&limits, &barrier);
                            scope.spawn(move || {
                                barrier.wait();
                                let start = Instant::now();
                                for turn in 0..CHARGES {
                                    let who = if named {
                                        tenant(runner * 256 + turn % 256)
                                    } else {
                                        NOBODY
                                    };
                                    let _ = black_box(judge(limits, who, 1, MINUTE + turn));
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
/// full table: a pass that keeps every counter, as the middle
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
    let limits = [Limit::new([Some(1), None, None], 1.0)];
    for number in 0..TENANTS as u64 {
        let _ = judge(&limits, tenant(number), 0, MINUTE);
    }
    assert_eq!(limits[0].held(), TENANTS, "a full limit");
    let mut kept = Vec::new();
    for pass in 0..PASSES {
        let start = Instant::now();
        limits[0].settle(MINUTE + SECOND + pass);
        kept.push(start.elapsed().as_nanos());
    }
    assert_eq!(
        limits[0].held(),
        TENANTS,
        "a pass within the minute drops none"
    );
    kept.sort_unstable();
    let kept = kept[kept.len() / 2];
    let start = Instant::now();
    limits[0].settle(3 * MINUTE);
    let dropped = start.elapsed().as_nanos();
    assert_eq!(
        limits[0].held(),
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
