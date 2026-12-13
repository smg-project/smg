//! The leader killed under a load above the fleet's room (#11396): the
//! takeover's times, the requests failed and decided alone, and each
//! worker's peak of requests under the spec's limit.

use std::{
    io::Write,
    ops::RangeInclusive,
    path::PathBuf,
    time::{Duration, Instant, SystemTime},
};

use smg_grand_central::{
    document::PolicySpec, service::elector::ElectionSettings, stages::StageRegistry,
};

use crate::{
    bed::{
        Arrivals, Controllers, Decisions, Gateway, KillAt, MockWorker, Programs, Replication,
        Retries, PACE,
    },
    load::Load,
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
            return Err("a replica with replication off waited for sync".to_owned())
        }
        (Replication::Refused, false) => {
            return Err("the refused follower did not wait for sync".to_owned())
        }
        (Replication::Copying, true) if attempt < SYNC_ATTEMPTS => Takeover::Retry,
        (Replication::Copying, true) => {
            return Err(format!("no synced takeover in {attempt} attempts"))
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

/// The requests one worker may hold: its room in the spec's filter and in
/// its load limit, which holds the rest in a queue.
const LIMIT: usize = 4;
const WORKERS: usize = 4;
const GATEWAYS: usize = 2;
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
const HELD_WAIT_MS: u64 = 60_000;

const CASE: Duration = Duration::from_secs(240);

fn spec_text() -> String {
    format!(
        r#"apiVersion: smg.policy/v1
view:
  max_report_age_ms: 5000
profiles:
  default:
    filter:
      - healthy
      - has-room:
          used: {{ candidate.in_flight: 1 }}
          capacity_per_worker: {LIMIT}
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
          timeout_ms: {HELD_WAIT_MS}
bindings:
  - match: {{ model: "*" }}
    profile: default
    admission: gate
"#
    )
}

#[test]
fn the_fault_policy_runs_on_a_host_that_holds_requests() {
    let spec = serde_yaml::from_str::<PolicySpec>(&spec_text()).expect("the fault policy parses");
    spec.validate_in(&StageRegistry::builtin().holding_requests(), &[])
        .expect("the controller can enforce the admission");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs the smg and mock-worker programs: cargo build -p smg -p mock-worker"]
async fn a_synced_standby_takes_over_a_leader_killed_just_after_a_renewal() {
    killed_under_load(Replication::Copying, KillAt::AfterRenewal).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs the smg and mock-worker programs: cargo build -p smg -p mock-worker"]
async fn a_synced_standby_takes_over_a_leader_killed_just_before_a_renewal() {
    killed_under_load(Replication::Copying, KillAt::BeforeRenewal).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs the smg and mock-worker programs: cargo build -p smg -p mock-worker"]
async fn a_standby_with_replication_off_takes_over_a_leader_killed_just_after_a_renewal() {
    killed_under_load(Replication::Off, KillAt::AfterRenewal).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs the smg and mock-worker programs: cargo build -p smg -p mock-worker"]
async fn a_standby_with_replication_off_takes_over_a_leader_killed_just_before_a_renewal() {
    killed_under_load(Replication::Off, KillAt::BeforeRenewal).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs the smg and mock-worker programs: cargo build -p smg -p mock-worker"]
async fn an_unsynced_follower_takes_over_a_leader_killed_just_after_a_renewal() {
    killed_under_load(Replication::Refused, KillAt::AfterRenewal).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs the smg and mock-worker programs: cargo build -p smg -p mock-worker"]
async fn an_unsynced_follower_takes_over_a_leader_killed_just_before_a_renewal() {
    killed_under_load(Replication::Refused, KillAt::BeforeRenewal).await;
}

/// A standby that copies nothing leads with no worker: the fleet registers again.
async fn killed_under_load(replication: Replication, at: KillAt) {
    let run = |attempt| async move {
        let programs = Programs::find().expect("the programs");
        // Kept unless the case passes: a failure's logs stay to be read.
        let mut dir = tempfile::tempdir().expect("a temp dir");
        dir.disable_cleanup(true);
        writeln!(
            std::io::stdout().lock(),
            "LEADER_KILLED replication={replication:?} at={at:?} attempt={attempt} logs={}",
            dir.path().display()
        )
        .expect("stdout");
        let log = |name: String| -> PathBuf { dir.path().join(format!("{name}.log")) };
        let spec = dir.path().join("policy.yaml");
        std::fs::write(&spec, spec_text()).expect("the spec file");

        let mut controllers = Controllers::start(&spec, replication)
            .await
            .expect("the controllers start");
        let mut workers = Vec::with_capacity(WORKERS);
        for n in 0..WORKERS {
            let worker = MockWorker::start(&programs, HOLD, &log(format!("worker-{n}")))
                .await
                .expect("a mock worker");
            workers.push(worker);
        }
        let fleet: Vec<&str> = workers.iter().map(MockWorker::url).collect();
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
        let mut gateways = Vec::with_capacity(GATEWAYS);
        for n in 0..GATEWAYS {
            let at = controllers.standby_address();
            let gateway = Gateway::start(
                &programs,
                at,
                &fleet,
                Retries::On,
                &log(format!("gateway-{n}")),
            )
            .await
            .expect("a gateway");
            gateways.push(gateway);
        }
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
            tokio::time::sleep(PACE).await;
        }
        load.until_answered(STEADY).await.expect("the steady load");
        let over_from = SystemTime::now();
        load.set_rate(OVER_RATE);
        load.until_answered(OVER_BEFORE)
            .await
            .expect("the load above the fleet's room");

        let before = decisions(&gateways).await;
        let (killed, killed_wall, renewal_age) =
            controllers.kill_leader(at).await.expect("the kill");
        controllers
            .wait_for_leader()
            .await
            .expect("the standby leads");
        // The old leader is dead: the controller's placements are the new one's.
        let at_promotion = decisions(&gateways).await;
        let registered_after = if copies {
            None
        } else {
            controllers
                .register(&fleet)
                .await
                .expect("the registrations at the new leader");
            Some(killed.elapsed())
        };
        let waiting = Instant::now();
        let mut answered_after: Vec<Option<Duration>> = vec![None; GATEWAYS];
        let mut at_answer = before.clone();
        while answered_after.iter().any(Option::is_none) {
            let now = decisions(&gateways).await;
            for (n, now) in now.iter().enumerate() {
                if answered_after[n].is_none() && now.since(at_promotion[n]).by_controller() > 0 {
                    answered_after[n] = Some(killed.elapsed());
                    at_answer[n] = *now;
                }
            }
            assert!(
                waiting.elapsed() < ROOM,
                "the new leader decides for every gateway: {answered_after:?}"
            );
            tokio::time::sleep(PACE).await;
        }
        let answered_wall = SystemTime::now();
        load.until_answered(OVER_AFTER)
            .await
            .expect("the load above the fleet's room");
        let outcomes = load.stop().await;
        let ended_wall = SystemTime::now();
        let (led_after, took_unsynced) = controllers
            .promotion_after(killed_wall)
            .await
            .expect("the promotion log");
        // Each gateway's counts are cut only at its own samples, so every
        // placement from the kill on falls before or after its first answer.
        let to_answer: Vec<Decisions> = at_answer
            .iter()
            .zip(&before)
            .map(|(now, then)| now.since(*then))
            .collect();
        let after: Vec<Decisions> = decisions(&gateways)
            .await
            .iter()
            .zip(&at_answer)
            .map(|(now, then)| now.since(*then))
            .collect();
        let alone_during: Vec<u64> = to_answer.iter().map(|decided| decided.alone()).collect();
        let mut arrivals = Vec::with_capacity(WORKERS);
        for worker in &workers {
            arrivals.push(worker.arrivals().await.expect("a worker's arrivals"));
        }
        let peak = |from, to| {
            arrivals
                .iter()
                .map(|worker| worker.peak(from, to))
                .max()
                .unwrap_or(0)
        };
        let peak_before = peak(over_from, killed_wall);
        let peak_during = peak(killed_wall, answered_wall);
        let peak_after = peak(answered_wall, ended_wall);
        let every_worker = Arrivals::of_fleet(arrivals);
        let fleet_before = every_worker.peak(over_from, killed_wall);
        let fleet_from_kill = every_worker.peak(killed_wall, ended_wall);

        let held: Vec<bool> = before
            .iter()
            .zip(&at_promotion)
            .zip(&at_answer)
            .map(|((before, promoted), answer)| before.held_until(*promoted, *answer, replication))
            .collect();
        let failed = outcomes.failed();
        let alone_after: Vec<u64> = after.iter().map(|decided| decided.alone()).collect();
        writeln!(
            std::io::stdout().lock(),
            "LEADER_KILLED replication={replication:?} took_unsynced={took_unsynced} at={at:?} attempt={attempt} \
             led_ms={} answered_ms={:?} requests={} \
             failed={} held={held:?} alone_during={alone_during:?} \
             alone_after={alone_after:?} \
             peak_before={peak_before} peak_during={peak_during} peak_after={peak_after} \
             fleet_before={fleet_before} fleet_from_kill={fleet_from_kill}",
            led_after.as_millis(),
            answered_after
                .iter()
                .flatten()
                .map(Duration::as_millis)
                .collect::<Vec<_>>(),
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
        for answered in answered_after.iter().flatten() {
            assert!(
                *answered <= answered_within,
                "each gateway is answered by the new leader within {answered_within:?} of the kill: {answered:?}"
            );
        }
        assert!(
            failed.len() == FAILED_ALLOWED,
            "{} requests failed: {:?}",
            failed.len(),
            &failed[..failed.len().min(5)]
        );
        let unnamed = outcomes.unnamed(&fleet);
        assert!(
            unnamed.is_empty(),
            "every answer names a worker of the fleet: {:?}",
            &unnamed[..unnamed.len().min(5)]
        );
        assert!(
            held.iter().all(|kept| *kept),
            "a gateway placed a held request without a leader's pick: {to_answer:?}"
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
        // A request a gateway places by itself is outside the leader's count:
        // it adds one to a worker and to the fleet at the most.
        let placed_alone = alone_during.iter().chain(&alone_after).sum::<u64>();
        let placed_alone = usize::try_from(placed_alone).expect("a count of requests");
        let fleet_limit = WORKERS * LIMIT;
        assert!(
            peak_before <= LIMIT && fleet_before <= fleet_limit,
            "before the kill no worker holds more than {LIMIT} requests, nor the fleet more \
             than {fleet_limit}: {peak_before} and {fleet_before}"
        );
        assert!(
            peak_during.max(peak_after) <= LIMIT + placed_alone
                && fleet_from_kill <= fleet_limit + placed_alone,
            "from the kill no worker holds more than {LIMIT} requests, nor the fleet more than \
             {fleet_limit}, but for the {placed_alone} placed alone: {peak_during} in the gap, \
             {peak_after} after it, {fleet_from_kill} in the fleet"
        );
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
    tokio::time::timeout(CASE, case)
        .await
        .expect("the case ends inside its outer bound");
}

async fn decisions(gateways: &[Gateway]) -> Vec<Decisions> {
    let mut read = Vec::with_capacity(gateways.len());
    for gateway in gateways {
        read.push(gateway.decisions().await.expect("a gateway's metrics"));
    }
    read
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
