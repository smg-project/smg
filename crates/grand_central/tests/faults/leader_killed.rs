//! The leader killed under a load above the fleet's room (#11396): the
//! takeover's times, the requests failed and decided alone, and each
//! worker's peak of requests under the spec's limit.

use std::{
    collections::HashMap,
    future::Future,
    io::Write,
    net::SocketAddr,
    ops::{Range, RangeInclusive},
    time::{Duration, Instant},
};

use smg_grand_central::{
    document::PolicySpec, service::elector::ElectionSettings, stages::StageRegistry,
};
use tokio::time;

use crate::{
    bed::{Controllers, Decisions, Fleet, Gateway, KillAt, Replication, Retries, PACE},
    load::{Load, REQUEST_WAIT},
    replicas::ROOM,
};

/// The standby first sees the last renewal up to one renew period after
/// the kill (#11743). Only a follower out of sync then waits two more (#11570).
fn leads_between(
    lease: ElectionSettings,
    took_unsynced: bool,
    renewal_age: Duration,
) -> Result<RangeInclusive<Duration>, &'static str> {
    let remaining = lease
        .duration
        .checked_sub(renewal_age)
        .filter(|left| !left.is_zero())
        .ok_or("the lease expired before the kill")?;
    let extra = if took_unsynced {
        lease.renew_period * UNSYNCED_EXTRA_PERIODS
    } else {
        Duration::ZERO
    };
    Ok(remaining + extra..=lease.duration + lease.renew_period + extra)
}

const UNSYNCED_EXTRA_PERIODS: u32 = 2;
const SYNC_ATTEMPTS: u32 = 3;

#[derive(Debug, Eq, PartialEq)]
enum Takeover {
    Confirmed,
    Retry,
}

/// Every take must meet its own bounds. A copying standby can lose sync under
/// load, so only a synced take completes that kill phase.
fn check_takeover(
    lease: ElectionSettings,
    replication: Replication,
    took_unsynced: bool,
    renewal_age: Duration,
    led_after: Duration,
    attempt: u32,
) -> Result<(Duration, Takeover), String> {
    let bounds = leads_between(lease, took_unsynced, renewal_age)?;
    if !bounds.contains(&led_after) {
        return Err(format!(
            "the standby must lead within {bounds:?} after the kill, saw {led_after:?}"
        ));
    }
    let outcome = match (replication, took_unsynced) {
        (Replication::Off, true) => {
            return Err("a replica with replication off waited for sync".to_owned());
        }
        (Replication::Refused, false) => {
            return Err("the refused follower did not wait for sync".to_owned());
        }
        (Replication::Copying, true) if attempt < SYNC_ATTEMPTS => Takeover::Retry,
        (Replication::Copying, true) => {
            return Err(format!("no synced takeover in {attempt} attempts"));
        }
        (Replication::Copying | Replication::Off, false) | (Replication::Refused, true) => {
            Takeover::Confirmed
        }
    };
    Ok((*bounds.end(), outcome))
}

/// A link's redial: a wait cut to 1 s, plus up to 1 s (`LinkKeeper::start`).
const REDIALS_WITHIN: Duration = Duration::from_secs(2);

/// A new leader with no copied list answers `Busy` until its rows stood
/// still 5 s, at a look once a second (`SETTLE` and `LOOK`,
/// `watch_workers.rs`); a gateway's watch then reads the list within a
/// redial.
const PROVEN_WITHIN: Duration = Duration::from_secs(5 + 1);

const FAILED_ALLOWED: usize = 0;

/// After the takeover: each gateway's requests past the 5 ms wait, and the
/// new leader's least share of them.
const ALONE_AFTER_ALLOWED: u64 = 10;
const LEADER_SHARE_AFTER: f64 = 0.95;

/// The queue and the picker share the admission's limit on each worker.
const LIMIT: usize = 4;
const WORKERS: usize = 4;
/// The fleet answers `LIMIT * WORKERS / HOLD`, 40 a second: the load sends
/// half that, then one and a half times it across the kill.
const HOLD: Duration = Duration::from_millis(400);
const STEADY_RATE: u32 = 20;
const OVER_RATE: u32 = 60;

const STEADY: usize = 2 * STEADY_RATE as usize;
/// Answers above the fleet's room: two seconds' worth before the kill, one after.
const OVER_BEFORE: usize = 80;
const OVER_AFTER: usize = 40;

/// A queue that holds every request of the gap and of its backlog.
const HELD: usize = 2000;

const CASE: Duration = Duration::from_secs(240);

fn spec_text() -> String {
    let timeout_ms = REQUEST_WAIT.as_millis();
    format!(
        r#"apiVersion: smg.policy/v1
explain: {{ sample: 1 }}
view:
  max_report_age_ms: 5000
profiles:
  default:
    filter: [healthy, has-capacity]
    score: [least-requests]
    pick: best
admissions:
  gate:
    load_limits:
      single:
        - limit: {LIMIT}
          metrics: [{{ name: load.running }}, {{ name: sent.requests }}]
    scheduler:
      mode: enforce
      retry_after_s: {{ min: 1, max: 5 }}
      queues:
        - size: {HELD}
          timeout_ms: {timeout_ms}
bindings:
  - match: {{ model: "*" }}
    profile: default
    admission: gate
"#
    )
}

#[test]
fn the_fault_policy_picks_a_worker_with_capacity_even_when_lease_counts_tie() {
    use smg_grand_central::engine::{
        Candidate, Constraints, PoolFacts, RequestFacts, Role, Scratch, WorkerId,
    };

    let spec = serde_yaml::from_str::<PolicySpec>(&spec_text()).expect("the fault policy parses");
    let engine = spec
        .validate_in(&StageRegistry::builtin().holding_requests(), &[])
        .expect("the controller can enforce the admission");
    assert_eq!(
        engine.explain_sample(),
        1,
        "each gateway keeps every local pick"
    );
    let mut pool = PoolFacts::default();
    pool.pool_size = 2;
    let mut facts = RequestFacts::default();
    facts.model = crate::load::MODEL;
    // A poll can see a free slot before the corresponding lease closes.
    for (full, expected) in [(0, WorkerId(2)), (1, WorkerId(1))] {
        let rows = [0, 1].map(|position| {
            let mut row =
                Candidate::ready(position, WorkerId(u64::from(position) + 1), Role::Single);
            row.in_flight = u32::try_from(LIMIT).expect("a small limit");
            row.health.overloaded = position == full;
            row
        });
        let decision = engine.decide(
            &facts,
            &pool,
            &rows,
            &Constraints::default(),
            &mut Scratch::new(),
        );
        let pick = decision.pick().expect("one worker has capacity");
        assert_eq!(pick.trace.survivors.get(), Some(1), "full row {full}");
        assert_eq!(pick.targets.first().expect("a worker").id, expected);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs the smg program: cargo build -p smg"]
async fn a_synced_standby_takes_over_a_leader_killed_just_after_a_renewal() {
    killed_under_load(Replication::Copying, KillAt::AfterRenewal).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs the smg program: cargo build -p smg"]
async fn a_synced_standby_takes_over_a_leader_killed_just_before_a_renewal() {
    killed_under_load(Replication::Copying, KillAt::BeforeRenewal).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs the smg program: cargo build -p smg"]
async fn a_standby_with_replication_off_takes_over_a_leader_killed_just_after_a_renewal() {
    killed_under_load(Replication::Off, KillAt::AfterRenewal).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs the smg program: cargo build -p smg"]
async fn a_standby_with_replication_off_takes_over_a_leader_killed_just_before_a_renewal() {
    killed_under_load(Replication::Off, KillAt::BeforeRenewal).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs the smg program: cargo build -p smg"]
async fn an_unsynced_follower_takes_over_a_leader_killed_just_after_a_renewal() {
    killed_under_load(Replication::Refused, KillAt::AfterRenewal).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs the smg program: cargo build -p smg"]
async fn an_unsynced_follower_takes_over_a_leader_killed_just_before_a_renewal() {
    killed_under_load(Replication::Refused, KillAt::BeforeRenewal).await;
}

/// A standby that copies nothing leads with no worker: the fleet registers again.
async fn killed_under_load(replication: Replication, at: KillAt) {
    let run = |attempt| async move {
        // Kept unless the case passes: a failure's logs stay to be read.
        let mut dir = tempfile::tempdir().expect("a temp dir");
        dir.disable_cleanup(true);
        writeln!(
            std::io::stdout().lock(),
            "LEADER_KILLED replication={replication:?} at={at:?} attempt={attempt} logs={}",
            dir.path().display()
        )
        .expect("stdout");
        let spec = dir.path().join("policy.yaml");
        std::fs::write(&spec, spec_text()).expect("the spec file");

        let mut controllers = Controllers::start(&spec, replication)
            .await
            .expect("the controllers start");
        let workers = Fleet::start(WORKERS, HOLD, dir.path())
            .await
            .expect("the mock workers");
        let fleet = workers.urls();
        let ids = controllers
            .register(&fleet)
            .await
            .expect("the registrations");
        let copies = replication == Replication::Copying;
        if copies {
            controllers
                .caught_up(&ids)
                .await
                .expect("the standby holds the fleet");
        }
        let start_gateway = async |n| {
            let at = controllers.standby_address();
            let log = dir.path().join(format!("gateway-{n}.log"));
            Gateway::start(at, &fleet, Retries::On, &log)
                .await
                .expect("a gateway")
        };
        let gateways = [start_gateway(0).await, start_gateway(1).await];
        let load = Load::start(gateways.iter().map(Gateway::address).collect(), STEADY_RATE);
        let started = Instant::now();
        while !decisions(&gateways)
            .await
            .iter()
            .all(|decided| decided.by_controller() > 0)
        {
            assert!(
                started.elapsed() < ROOM,
                "the leader decides for every gateway"
            );
            time::sleep(PACE).await;
        }
        load.until_answered(STEADY).await.expect("the steady load");
        let over_from = Instant::now();
        load.set_rate(OVER_RATE);
        load.until_answered(OVER_BEFORE)
            .await
            .expect("the load above the fleet's room");

        let (killed, killed_wall, renewal_age) =
            controllers.kill_leader(at).await.expect("the kill");
        let exited = Instant::now();
        let earliest = *leads_between(controllers.election(), false, renewal_age)
            .expect("the lease was live at the kill")
            .start();
        let promote = async {
            controllers.wait_for_leader().await?;
            if copies {
                return Ok(None);
            }
            controllers.register(&fleet).await?;
            Ok(Some(killed.elapsed()))
        };
        let (registered_after, answers) =
            Recovery::observe(killed, earliest, promote, |n| gateways[n].decisions())
                .await
                .expect("the standby leads and places requests for both gateways");
        let answered = killed + answers[0].elapsed.max(answers[1].elapsed);
        load.until_answered(OVER_AFTER)
            .await
            .expect("the load above the fleet's room");
        let outcomes = load.stop().await;
        let ended = Instant::now();
        let (led_after, took_unsynced) = controllers
            .promotion_after(killed_wall)
            .await
            .expect("the promotion log");
        let totals = decisions(&gateways).await;
        let after: Vec<Decisions> = totals
            .iter()
            .zip(&answers)
            .map(|(total, answer)| total.since(answer.first))
            .collect();
        let alone_during = answers.map(|answer| answer.first.since(answer.before).alone());
        let held: Vec<bool> = answers
            .iter()
            .zip(&totals)
            .map(|(answer, &total)| answer.before.held_until(answer.first, total, replication))
            .collect();
        let failed = outcomes.failed();
        let alone_after: Vec<u64> = after.iter().map(|decided| decided.alone()).collect();
        assert!(
            failed.len() == FAILED_ALLOWED,
            "{} requests failed: {:?}",
            failed.len(),
            &failed[..failed.len().min(5)]
        );
        // A local selection before the baseline can fall on either side of
        // SIGKILL. Check its time even if the later counts stayed flat.
        let local_sends = gateways
            .iter()
            .enumerate()
            .filter(|(n, _)| totals[*n].alone() > 0)
            .map(|(n, gateway)| (gateway.address(), alone_during[n] + alone_after[n]))
            .collect();
        let routes = outcomes.routes();
        let outage = exited..killed + led_after;
        check_traffic(
            gateways.each_ref().map(Gateway::address),
            outage.clone(),
            routes.values().map(|&(gateway, _, sent)| (gateway, sent)),
        )
        .expect("both gateways receive load above fleet capacity during failover");
        let usage = workers
            .usage(routes, killed, killed_wall, outage, local_sends)
            .await
            .expect("each placement matches a worker request");
        let (peak_before, fleet_before) = usage
            .peaks(over_from..killed, LIMIT)
            .expect("worker limits before the kill");
        let (peak_during, fleet_during) = usage
            .peaks(killed..answered, LIMIT)
            .expect("worker limits during the takeover");
        let (peak_after, fleet_after) = usage
            .peaks(answered..ended, LIMIT)
            .expect("worker limits after the takeover");
        let fleet_from_kill = fleet_during.max(fleet_after);
        writeln!(
            std::io::stdout().lock(),
            "LEADER_KILLED replication={replication:?} took_unsynced={took_unsynced} at={at:?} attempt={attempt} \
             led_ms={} answered_ms={:?} requests={} \
             failed={} held={held:?} alone_during={alone_during:?} \
             alone_after={alone_after:?} \
             peak_before={peak_before} peak_during={peak_during} peak_after={peak_after} \
             fleet_before={fleet_before} fleet_from_kill={fleet_from_kill}",
            led_after.as_millis(),
            answers.map(|answer| answer.elapsed.as_millis()),
            outcomes.len(),
            failed.len(),
        )
        .expect("stdout");

        let (deadline, takeover) = check_takeover(
            controllers.election(),
            replication,
            took_unsynced,
            renewal_age,
            led_after,
            attempt,
        )
        .expect("the takeover time and sync state");
        let answered_within =
            registered_after.map_or(deadline, |when| when + PROVEN_WITHIN) + REDIALS_WITHIN;
        for answer in answers {
            let answered = answer.elapsed;
            assert!(
                (led_after..=answered_within).contains(&answered),
                "first controller placement at {answered:?}, expected {led_after:?}..={answered_within:?}"
            );
        }
        assert!(
            held.iter().all(|kept| *kept),
            "a gateway placed a held request locally: {answers:?}, drained {totals:?}"
        );
        for decided in &after {
            #[expect(
                clippy::cast_precision_loss,
                reason = "counts of a few thousand requests"
            )]
            let share =
                decided.by_controller() as f64 / (decided.by_controller() + decided.alone()) as f64;
            assert!(
                decided.alone() <= ALONE_AFTER_ALLOWED && share >= LEADER_SHARE_AFTER,
                "the new leader decides each gateway's requests after the takeover: {decided:?}"
            );
        }
        assert!(
            peak_before == LIMIT && peak_after >= LIMIT,
            "a worker holds {LIMIT} requests before the kill and after the gap: \
             {peak_before} and {peak_after}"
        );
        controllers.check().expect("one leader at a time");
        dir.disable_cleanup(false);
        takeover
    };
    let case = async {
        let mut attempt = 1;
        while Box::pin(run(attempt)).await == Takeover::Retry {
            attempt += 1;
        }
    };
    time::timeout(CASE, case)
        .await
        .expect("the case ends inside its outer bound");
}

/// A stalled driver can catch up after promotion. Count only writes during
/// the outage, comparing their work with the time available on all slots.
fn check_traffic(
    gateways: [SocketAddr; 2],
    outage: Range<Instant>,
    writes: impl Iterator<Item = (SocketAddr, Instant)>,
) -> Result<(), String> {
    let mut counts = HashMap::new();
    for (gateway, sent) in writes {
        if outage.contains(&sent) {
            *counts.entry(gateway).or_insert(0_u32) += 1;
        }
    }
    let requests = gateways.map(|gateway| counts.get(&gateway).copied().unwrap_or(0));
    let elapsed = outage.end - outage.start;
    let slots = u32::try_from(WORKERS * LIMIT).expect("a small fleet");
    if requests.contains(&0) || HOLD * requests.iter().sum::<u32>() <= elapsed * slots {
        return Err(format!(
            "gateway writes {requests:?} in {elapsed:?} for {slots} slots"
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
struct Recovery {
    elapsed: Duration,
    before: Decisions,
    first: Decisions,
}

impl Recovery {
    /// Sample each gateway independently of the Leader RPC. Worker receipts
    /// check that early answers belong to requests sent before exit.
    async fn observe<F>(
        killed: Instant,
        earliest: Duration,
        promote: impl Future<Output = Result<Option<Duration>, String>>,
        sample: impl Fn(usize) -> F,
    ) -> Result<(Option<Duration>, [Self; 2]), String>
    where
        F: Future<Output = Result<Decisions, String>>,
    {
        let killed = time::Instant::from_std(killed);
        let observe = async |gateway| {
            let before = sample(gateway).await?;
            if killed.elapsed() >= earliest {
                return Err(format!(
                    "gateway {gateway} had no baseline before the earliest possible promotion"
                ));
            }
            let mut prior = before.by_controller();
            loop {
                time::sleep(PACE).await;
                let first = sample(gateway).await?;
                let elapsed = killed.elapsed();
                if elapsed < earliest {
                    prior = first.by_controller();
                } else if first.by_controller() > prior {
                    return Ok(Self {
                        elapsed,
                        before,
                        first,
                    });
                } else if elapsed >= ROOM {
                    return Err(format!(
                        "gateway {gateway} saw no controller placement in {ROOM:?}: {first:?}"
                    ));
                }
            }
        };
        let (registered, left, right) = tokio::try_join!(promote, observe(0), observe(1))?;
        Ok((registered, [left, right]))
    }
}

async fn decisions(gateways: &[Gateway]) -> Vec<Decisions> {
    let mut read = Vec::with_capacity(gateways.len());
    for gateway in gateways {
        read.push(gateway.decisions().await.expect("a gateway's metrics"));
    }
    read
}

#[tokio::test(start_paused = true)]
async fn both_gateways_must_receive_traffic_above_fleet_capacity_during_the_outage() {
    use std::iter::repeat_n;

    let gateways = [1, 2].map(|port| SocketAddr::from(([127, 0, 0, 1], port)));
    let killed = time::Instant::now().into_std();
    let exited = killed + PACE;
    let led = exited + Duration::from_secs(1);
    for (counts, expected) in [
        ([0, 0], false),
        ([60, 0], false),
        ([0, 60], false),
        ([20, 20], false),
        ([21, 20], true),
        ([30, 30], true),
    ] {
        let writes = gateways.into_iter().zip(counts).flat_map(|(gateway, n)| {
            repeat_n((gateway, exited), n).chain([(gateway, killed), (gateway, led)])
        });
        assert_eq!(
            check_traffic(gateways, exited..led, writes).is_ok(),
            expected,
            "{counts:?} writes in one second"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn each_gateway_dates_its_first_batch_independently_of_the_leader_rpc() {
    use std::future::ready;

    for (rpc, batches) in [(2, [4, 5]), (4, [4, 3]), (4, [3, 6]), (6, [3, 4])] {
        let killed = time::Instant::now();
        let promote = async {
            time::sleep(PACE * rpc).await;
            Ok(Some(killed.elapsed()))
        };
        let sample = |gateway: usize| {
            let elapsed = killed.elapsed();
            let batch = PACE * batches[gateway];
            // One old answer drains before the lease expires. Each new leader batch is the last.
            let old = 10 + u64::from(elapsed >= PACE);
            let count = old + u64::from(elapsed >= batch) * [1, 8][gateway];
            let local = u64::from(gateway == 1 && elapsed >= PACE);
            let later = u64::from(elapsed > batch);
            let busy = local * later;
            Decisions::from_metrics(&format!(
                "smg_worker_selection_total{{policy=\"controller\"}} {count}\n\
                 smg_worker_selection_total{{policy=\"default\"}} {}\n\
                 smg_policy_placed_without_controller_total{{reason=\"busy\"}} {busy}",
                5 + local + later
            ))
        };
        let (registered, answers) =
            Recovery::observe(killed.into_std(), PACE * 3, promote, |n| ready(sample(n)))
                .await
                .expect("each gateway observes its first placement");
        assert_eq!(registered, Some(PACE * rpc));
        assert_eq!(
            answers.map(|answer| answer.elapsed),
            batches.map(|step| PACE * step),
            "RPC at step {rpc}"
        );
        assert_eq!(answers.map(|answer| answer.first.by_controller()), [12, 19]);
        assert_eq!(
            answers.map(|answer| answer.first.since(answer.before).alone()),
            [0, 1]
        );
        time::advance(PACE).await;
        let held = [0, 1].map(|n| {
            let answer = answers[n];
            let drained = sample(n).expect("final counters");
            answer
                .before
                .held_until(answer.first, drained, Replication::Off)
        });
        assert_eq!(held, [true, false]);
    }
}

#[tokio::test(start_paused = true)]
async fn a_baseline_that_can_include_the_new_leader_is_rejected() {
    let killed = time::Instant::now();
    let late = |_| async {
        time::advance(PACE).await;
        Ok(Decisions::default())
    };
    let result = Recovery::observe(killed.into_std(), PACE, async { Ok(None) }, late).await;
    assert!(result.expect_err("late baseline").contains("baseline"));
}

#[test]
fn only_the_requested_takeover_finishes_each_kill_phase() {
    use Takeover::{Confirmed, Retry};

    let lease = ElectionSettings::default();
    let ms = Duration::from_millis;
    for age in [ms(1), ms(951)] {
        for (replication, unsynced, attempt, led, expected) in [
            (Replication::Copying, true, 1, 5_500, Some(Retry)),
            (Replication::Copying, true, 2, 6_000, Some(Retry)),
            (Replication::Copying, true, 3, 5_500, None),
            (Replication::Copying, true, 1, 4_000, None),
            (Replication::Copying, true, 1, 6_001, None),
            (Replication::Copying, false, 1, 3_998, Some(Confirmed)),
            (Replication::Copying, false, 3, 4_000, Some(Confirmed)),
            (Replication::Copying, false, 1, 4_001, None),
            (Replication::Off, false, 1, 4_000, Some(Confirmed)),
            (Replication::Off, false, 1, 4_001, None),
            (Replication::Off, true, 1, 5_500, None),
            (Replication::Refused, false, 1, 3_500, None),
            (Replication::Refused, true, 1, 4_000, None),
            (Replication::Refused, true, 1, 6_000, Some(Confirmed)),
            (Replication::Refused, true, 1, 6_001, None),
        ] {
            let outcome = check_takeover(lease, replication, unsynced, age, ms(led), attempt)
                .ok()
                .map(|(_, takeover)| takeover);
            assert_eq!(
                outcome, expected,
                "{replication:?}, unsynced={unsynced}, attempt {attempt}, age={age:?}, led={led} ms"
            );
        }
    }
}

#[test]
fn a_standby_leads_no_sooner_than_the_lease_left_at_the_kill() {
    let lease = ElectionSettings::default();
    let ms = Duration::from_millis;
    // The renewal's age at the kill, a takeover's time after it, and
    // whether that time is in bounds.
    let rows = [
        (ms(1), ms(2_800), false),
        (ms(1), ms(2_999), true),
        (ms(20), ms(2_979), false),
        (ms(20), ms(2_980), true),
        (ms(200), ms(2_800), true),
        (ms(200), ms(2_799), false),
        (ms(951), ms(2_049), true),
        (ms(951), ms(2_000), false),
        (ms(970), ms(2_029), false),
        (ms(970), ms(2_030), true),
        (ms(3_000), ms(0), false),
        (ms(3_500), ms(2_200), false),
    ];
    for (renewal_age, led, in_bounds) in rows {
        let allowed = leads_between(lease, false, renewal_age);
        assert_eq!(
            allowed.is_ok_and(|bounds| bounds.contains(&led)),
            in_bounds,
            "renewed {renewal_age:?} before the kill, led {led:?} after"
        );
    }
}

#[test]
fn only_a_follower_out_of_sync_waits_two_more_renew_periods() {
    let lease = ElectionSettings::default();
    let seconds = Duration::from_secs;
    for (took_unsynced, early, late) in [(false, 3, 4), (true, 5, 6)] {
        for age in [
            Duration::ZERO,
            Duration::from_millis(950),
            lease.renew_period,
        ] {
            assert_eq!(
                leads_between(lease, took_unsynced, age),
                Ok(seconds(early) - age..=seconds(late)),
                "took_unsynced={took_unsynced}, age={age:?}"
            );
        }
    }
}
