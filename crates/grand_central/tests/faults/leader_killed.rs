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
    bed::{
        load_poll, local_pick, Controllers, Decisions, Fleet, Gateway, KillAt, Recovery,
        Replication, OUTLASTS_SIGNAL, PACE,
    },
    load::{held_over_room, Load, WriteTimes, REQUEST_WAIT},
    net::http_get,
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
    acquisition_to_log: RangeInclusive<Duration>,
    attempt: u32,
) -> Result<(Duration, Takeover), String> {
    let bounds = leads_between(lease, took_unsynced, renewal_age)?;
    if acquisition_to_log.is_empty()
        || !bounds.contains(acquisition_to_log.start())
        || !bounds.contains(acquisition_to_log.end())
    {
        return Err(format!(
            "the standby must lead within {bounds:?} after the kill, acquisition to leading log {acquisition_to_log:?}"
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

/// First look 1 s after registration, 5 s unchanged, plus 1 s if the fifth look lands early (`SETTLE`, `LOOK`).
const PROVEN_WITHIN: Duration = Duration::from_secs(1 + 5 + 1);

/// Held requests answered `Busy` retry after 1 s (`ASK_PAUSE`, `place/asked.rs`).
const ASKS_AGAIN_WITHIN: Duration = Duration::from_secs(1);

const FAILED_ALLOWED: usize = 0;

/// Each gateway's allowance and the new leader's minimum share after recovery.
const ALONE_AFTER_ALLOWED: u64 = 10;
const LEADER_PERCENT_AFTER: u64 = 95;

fn meets_recovery_limits(controller: u64, local: u64) -> bool {
    controller > 0
        && local <= ALONE_AFTER_ALLOWED
        && controller * 100 >= (controller + local) * LEADER_PERCENT_AFTER
}

/// The queue and the picker share the admission's limit on each worker.
const LIMIT: usize = 4;
const WORKERS: usize = 4;
/// The fleet answers `LIMIT * WORKERS / HOLD`, 40 a second: the load sends
/// half that, then one and a half times it across the kill.
const HOLD: Duration = Duration::from_millis(400);
const STEADY_RATE: u32 = 20;
const OVER_RATE: u32 = 60;

const STEADY: usize = 2 * STEADY_RATE as usize;
/// One second of answers at capacity, counted twice before the kill and once after.
const ANSWERS_PER_BATCH: usize = 40;

/// A queue that holds every request of the gap and of its backlog.
const HELD: usize = 2000;

/// A loopback poll can beat a dispatched request to its worker.
const SEND_LAG_MS: u32 = 50;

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
    score: [least-load]
    pick: best
    sent_report_delay_ms: {SEND_LAG_MS}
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

#[tokio::test(start_paused = true)]
async fn the_load_limit_counts_a_send_until_a_poll_can_see_its_request() {
    use std::{
        pin::pin,
        sync::Arc,
        task::{Context, Waker},
    };

    use smg_grand_central::{
        document::AppliedSpec,
        engine::{InProcess, PlaceRequest, PublishedList, Target, WorkerLists},
        stages::Lifecycle,
        tracking::{Lease, Side},
    };
    use smg_worker::{
        load::state::{one_rank_load_reqs_only, LoadSnapshot},
        test_support::ready_worker,
    };
    use tokio::sync::watch;

    use crate::load::MODEL;

    let spec = serde_yaml::from_str::<PolicySpec>(&spec_text()).expect("the fault policy parses");
    let applied =
        AppliedSpec::validate_in(&spec, &StageRegistry::builtin().holding_requests(), &[])
            .expect("the controller can enforce the admission");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let url = "http://127.0.0.1:9010";
    let list = PublishedList::new(Arc::from([ready_worker(url, MODEL)]));
    let snapshot = |at, running| {
        let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
        report.sampled_at = Some(at);
        report.loads[0].num_running_reqs = running;
        LoadSnapshot::from_loads_for_test(vec![(url.to_owned(), report)])
    };
    let (polls, feed) = watch::channel(snapshot(time::Instant::now().into_std(), 3));
    engine.set_loads(feed);
    let mut task = pin!(engine.run());
    let mut tick = || {
        assert!(task
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
            .is_pending());
    };
    tick();
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    let mut target = Target::default();
    target.id = engine
        .place(&request)
        .expect("room for a fourth request")
        .id();
    // Date the dispatch and polls on the same paused clock.
    time::advance(Duration::from_millis(1)).await;
    let sent = time::Instant::now().into_std();
    let spec = engine.spec();
    let mut lease = Lease::default();
    lease.issued_micros = engine.clock().micros(sent);
    lease.generation = spec.generation();
    spec.engine()
        .on_dispatched(&lease, &target, Side::Single, 0);

    // The fourth request reaches the worker between the 49 ms and 50 ms samples.
    for (ms, running, used) in [(0, 3, 4.0), (49, 3, 4.0), (50, 4, 4.0), (450, 3, 3.0)] {
        let sampled = sent + Duration::from_millis(ms);
        time::advance(sampled - time::Instant::now().into_std()).await;
        polls.send_replace(snapshot(sampled, running));
        tick();
        let mut limit = None;
        engine.admission_load_limits(|row| limit = Some((row.used, row.ceiling)));
        assert_eq!(limit, Some((used, 4.0)), "poll at +{ms} ms");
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
            Gateway::start(at, &fleet, &log).await.expect("a gateway")
        };
        let gateways = [start_gateway(0).await, start_gateway(1).await];
        let addresses = gateways.each_ref().map(Gateway::address);
        let load = Load::start(addresses, STEADY_RATE);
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
        load.until_answered(ANSWERS_PER_BATCH)
            .await
            .expect("the first batch under overload");
        let under_load = decisions(&gateways).await;
        load.until_answered(ANSWERS_PER_BATCH)
            .await
            .expect("the next batch under overload");
        // Selections only rise, so the gateways' are read here, ahead of the kill's window.
        let served = decisions(&gateways).await;
        let overload = async |admin| {
            let (status, page) = http_get(admin, "/metrics").await?;
            if status != 200 {
                return Err(format!("the leader's metrics page answered {status}"));
            }
            check_overload(under_load, served, &page)
        };
        let in_flight = async || workers.busy_within(HOLD - OUTLASTS_SIGNAL).await;
        let ((signal, killed_wall, renewal_age), unused) = controllers
            .kill_leader(at, overload, in_flight)
            .await
            .expect("the kill under overload");
        let exited = Instant::now();
        let killed = *signal.start();
        let earliest = *leads_between(controllers.election(), false, renewal_age)
            .expect("the lease was live at the kill")
            .start();
        let before = baseline(killed + earliest, decisions(&gateways))
            .await
            .expect("both baselines precede any possible takeover");
        let acquired_after = controllers
            .wait_for_leader(killed_wall)
            .await
            .expect("the standby leads");
        let outage = exited..killed + acquired_after;
        let (registered_after, ids) = if copies {
            (None, ids)
        } else {
            let fresh = controllers
                .register(&fleet)
                .await
                .expect("new registrations");
            (Some(killed.elapsed()), fresh)
        };
        let picked = controllers
            .picks(ids)
            .await
            .expect("the new leader holds the registered workers and serves Explain");
        let (first, outcomes) = workers
            .observe(
                killed..outage.end,
                killed_wall,
                addresses,
                local_pick,
                picked,
                load.stop_after(ANSWERS_PER_BATCH),
            )
            .await
            .expect("the new leader places requests for both gateways through drain");
        let answered = first[0].max(first[1]);
        let ended = Instant::now();
        let totals = decisions(&gateways).await;
        let (led_after, took_unsynced) = controllers
            .promotion_after(killed_wall)
            .await
            .expect("the promotion log");
        let proven_after = controllers.proven_after(killed_wall);
        let mut recovery = [0, 1].map(|n| Recovery::new(first[n], before[n], totals[n]));
        let failed = outcomes.failed();
        let usage = if failed.len() == FAILED_ALLOWED {
            let routes = outcomes.routes();
            let traffic = check_traffic(
                addresses,
                killed,
                outage.clone(),
                routes
                    .values()
                    .map(|(gateway, _, write)| (*gateway, write.clone())),
                &totals,
            );
            let receipts = workers.usage(routes, killed, killed_wall, outage, &mut recovery);
            traffic.and(receipts)
        } else {
            Err(format!(
                "{} requests failed: {:?}",
                failed.len(),
                &failed[..failed.len().min(5)]
            ))
        };
        let held = recovery.each_ref().map(|result| result.held(replication));
        let alone_during = recovery.each_ref().map(Recovery::alone_during);
        let after = recovery.each_ref().map(Recovery::after);
        let alone_after = after.map(|(_, local)| local);
        // Keep the kill on the worker logs' clock even if a check fails.
        writeln!(
            std::io::stdout().lock(),
            "LEADER_KILLED replication={replication:?} took_unsynced={took_unsynced} at={at:?} attempt={attempt} \
             killed={killed:?} unused_renewals={unused:?} signal_us={} renewal_age_ms={} acquired_ms={} \
             led_ms={} registered_ms={:?} proven_ms={:?} answered_ms={:?} requests={} \
             failed={} matched={} held={held:?} alone_during={alone_during:?} alone_after={alone_after:?} totals={totals:?}",
            (*signal.end() - killed).as_micros(),
            renewal_age.as_millis(),
            acquired_after.as_millis(),
            led_after.as_millis(),
            registered_after.map(|at| at.as_millis()),
            proven_after.map(|at| at.as_millis()),
            first.map(|at| (at - killed).as_millis()),
            outcomes.len(),
            failed.len(),
            usage.is_ok(),
        )
        .expect("stdout");
        let usage = usage.expect("overload traffic and worker receipts");
        usage
            .busy_through(signal)
            .expect("a worker request in flight across SIGKILL");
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
            "LEADER_KILLED peak_before={peak_before} peak_during={peak_during} peak_after={peak_after} \
             fleet_before={fleet_before} fleet_from_kill={fleet_from_kill}",
        )
        .expect("stdout");

        let (deadline, takeover) = check_takeover(
            controllers.election(),
            replication,
            took_unsynced,
            renewal_age,
            acquired_after..=led_after,
            attempt,
        )
        .expect("the takeover time and sync state");
        let periods = registered_after.map_or(deadline + REDIALS_WITHIN, |when| {
            when + PROVEN_WITHIN + ASKS_AGAIN_WITHIN
        });
        // One worker stay plus load poll if the other gateway fills all slots; renew_deadline for host load.
        let place = HOLD + load_poll();
        let answered_within = periods + place + controllers.election().renew_deadline;
        for entry in first {
            let answered = entry - killed;
            assert!(
                (acquired_after..=answered_within).contains(&answered),
                "first controller placement at {answered:?}, expected {acquired_after:?}..={answered_within:?} \
                 (workers registered at {registered_after:?}, list proven at {proven_after:?})"
            );
        }
        assert!(
            held.iter().all(|kept| *kept),
            "a gateway placed a held request locally or lost a reason: {recovery:?}"
        );
        for (controller, local) in after {
            assert!(
                meets_recovery_limits(controller, local),
                "placements after recovery: {controller} by the new leader, {local} local"
            );
        }
        assert!(
            peak_before == LIMIT && peak_after >= LIMIT,
            "a worker holds {LIMIT} requests before the kill and after the gap: \
             {peak_before} and {peak_after}"
        );
        controllers
            .check()
            .await
            .expect("the same leader still leads after drain");
        drop(controllers);
        for n in 0..2 {
            let log = dir.path().join(format!("controller-{n}.log"));
            let lines = std::fs::read_to_string(&log).expect("saved controller log");
            assert!(lines.contains("\"leading\""), "no promotion in {log:?}");
        }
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

// One gateway can supply both batches alone. The leader must be serving both and holding work.
fn check_overload(
    before: [Decisions; 2],
    current: [Decisions; 2],
    page: &str,
) -> Result<(), String> {
    let before = before.map(Decisions::by_controller);
    let current = current.map(Decisions::by_controller);
    let advanced = before
        .into_iter()
        .zip(current)
        .all(|(old, new)| old > 0 && new > old);
    let held = held_over_room(page, "gate")?;
    if !advanced {
        return Err(format!(
            "controller selections {before:?} to {current:?}, leader held {held} requests"
        ));
    }
    Ok(())
}

/// Check gaps across SIGKILL so bursts cannot hide stalls. Extra picks make receipts ambiguous.
fn check_traffic(
    gateways: [SocketAddr; 2],
    killed: Instant,
    outage: Range<Instant>,
    writes: impl Iterator<Item = (SocketAddr, WriteTimes)>,
    totals: &[Decisions; 2],
) -> Result<(), String> {
    let span = killed - HOLD..outage.end;
    let windows = [
        ("before SIGKILL", span.start..killed),
        ("during the outage", outage),
    ];
    let mut traffic: HashMap<_, (u64, [u32; 2], Vec<Instant>)> = HashMap::new();
    for (gateway, write) in writes {
        let (total, requests, times) = traffic.entry(gateway).or_default();
        *total += 1;
        if span.contains(write.end()) {
            times.push(*write.end());
        }
        for ((_, window), count) in windows.iter().zip(requests) {
            if window.contains(write.start()) && window.contains(write.end()) {
                *count += 1;
            }
        }
    }
    let mut counts = [[0; 2]; 2];
    for (n, gateway) in gateways.into_iter().enumerate() {
        let (total, requests, mut times) = traffic.remove(&gateway).unwrap_or_default();
        counts[n] = requests;
        let selections = totals[n].by_controller() + totals[n].alone();
        if total != selections {
            return Err(format!(
                "{gateway} made {selections} selections for {total} requests"
            ));
        }
        times.extend([span.start, span.end]);
        times.sort_unstable();
        if let Some(gap) = times.windows(2).find(|pair| pair[1] - pair[0] >= HOLD) {
            return Err(format!(
                "{gateway} had no completed write for {:?} from {:?}",
                gap[1] - gap[0],
                gap[0]
            ));
        }
    }
    let slots = u32::try_from(WORKERS * LIMIT).expect("a small fleet");
    for (index, (phase, window)) in windows.into_iter().enumerate() {
        let requests = counts.map(|gateway| gateway[index]);
        let elapsed = window.end - window.start;
        if requests.contains(&0) || HOLD * requests.iter().sum::<u32>() <= elapsed * slots {
            return Err(format!(
                "{phase}: gateway writes {requests:?} in {elapsed:?} for {slots} slots"
            ));
        }
    }
    Ok(())
}

async fn baseline(
    earliest: Instant,
    read: impl Future<Output = [Decisions; 2]>,
) -> Result<[Decisions; 2], &'static str> {
    let before = read.await;
    if time::Instant::now().into_std() >= earliest {
        return Err("the baseline could include the new leader");
    }
    Ok(before)
}

async fn decisions(gateways: &[Gateway; 2]) -> [Decisions; 2] {
    let (left, right) = tokio::try_join!(gateways[0].decisions(), gateways[1].decisions())
        .expect("both gateways' metrics");
    [left, right]
}

fn controller_selections(count: u32) -> Decisions {
    Decisions::from_metrics(&format!(
        "smg_worker_selection_total{{policy=\"controller\"}} {count}"
    ))
    .expect("controller selections")
}

#[test]
fn the_leader_must_serve_both_gateways_and_still_hold_requests_at_the_kill() {
    use std::fmt::Write as _;

    let before = [11, 17].map(controller_selections);
    for (current, gauge, expected) in [
        ([51, 57], "1", true),
        ([12, 18], "42", true),
        ([91, 17], "1", false),
        ([11, 97], "1", false),
        ([10, 98], "1", false),
        ([51, 57], "0", false),
        ([51, 57], "-1", false),
        ([51, 57], "unknown", false),
        ([51, 57], "", false),
    ] {
        let mut page = String::from(
            "smg_policy_admission_held{admission=\"other\"} 4\n\
             smg_policy_admission_requests_total{admission=\"gate\",band=\"0\",result=\"held\"} 80\n",
        );
        if !gauge.is_empty() {
            writeln!(
                &mut page,
                "smg_policy_admission_held{{admission=\"gate\"}} {gauge}"
            )
            .expect("write the gauge");
        }
        let result = check_overload(before, current.map(controller_selections), &page);
        assert_eq!(result.is_ok(), expected, "{current:?}, {page}");
    }
}

fn paced_writes(
    gateway: SocketAddr,
    window: Range<Instant>,
    count: u32,
) -> impl Iterator<Item = (SocketAddr, WriteTimes)> {
    let step = (window.end - window.start) / (count + 1);
    (1..=count).map(move |n| {
        let at = window.start + step * n;
        (gateway, at..=at)
    })
}

#[tokio::test(start_paused = true)]
async fn both_gateways_must_receive_overload_just_before_the_kill_and_during_the_outage() {
    let gateways = [1, 2].map(|port| SocketAddr::from(([127, 0, 0, 1], port)));
    let start = time::Instant::now().into_std();
    let killed = start + HOLD;
    let exited = killed + PACE;
    let led = exited + Duration::from_secs(1);
    for (before, during, extra, expected) in [
        ([0, 0], [60, 60], start - PACE..=start - PACE, false),
        ([20, 0], [30, 30], exited..=exited, false),
        ([0, 20], [30, 30], exited..=exited, false),
        ([8, 8], [30, 30], start - PACE..=start, false),
        ([8, 8], [30, 30], start..=killed, false),
        ([8, 8], [30, 30], start..=killed - PACE, true),
        ([9, 8], [0, 0], exited..=exited, false),
        ([9, 8], [60, 0], exited..=exited, false),
        ([9, 8], [0, 60], led..=led, false),
        ([9, 8], [20, 20], killed..=exited, false),
        ([9, 8], [20, 20], exited..=led, false),
        ([9, 8], [20, 20], exited..=led + PACE, false),
        ([9, 8], [20, 20], exited..=led - PACE, true),
        ([9, 8], [20, 20], exited..=exited, true),
        ([9, 8], [30, 30], led..=led, true),
    ] {
        let writes = [0, 1]
            .into_iter()
            .flat_map(|i| {
                paced_writes(gateways[i], start..killed, before[i]).chain(paced_writes(
                    gateways[i],
                    exited..led,
                    during[i],
                ))
            })
            .chain([(gateways[0], extra.clone())]);
        let totals =
            [0, 1].map(|i| controller_selections(before[i] + during[i] + u32::from(i == 0)));
        assert_eq!(
            check_traffic(gateways, killed, exited..led, writes, &totals).is_ok(),
            expected,
            "{before:?} before the signal, {during:?} during the outage, plus {extra:?}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_full_service_interval_without_a_write_breaks_the_load_on_either_gateway() {
    let gateways = [1, 2].map(|port| SocketAddr::from(([127, 0, 0, 1], port)));
    let start = time::Instant::now().into_std();
    let killed = start + HOLD;
    let exited = killed + PACE;
    let led = exited + Duration::from_secs(1);
    // The last paced write is 40 ms before SIGKILL. Exit takes another 10 ms.
    for (times, crossing, expected) in [
        ([0, 0, 0], None, false),
        ([400, 650, 900], None, false),
        ([100, 500, 800], None, false),
        ([100, 300, 600], None, false),
        ([349, 748, 601], None, true),
        ([350, 748, 601], None, false),
        ([399, 798, 601], None, false),
        ([399, 798, 601], Some(killed..=exited), true),
        ([390, 789, 601], Some(killed..=killed + PACE / 2), true),
        ([395, 789, 601], Some(killed..=killed + PACE / 2), false),
    ] {
        for quiet in 0..2 {
            let before = gateways
                .into_iter()
                .flat_map(|gateway| paced_writes(gateway, start..killed, 9));
            let intermittent = times.into_iter().cycle().take(20).map(|ms| {
                let at = exited + Duration::from_millis(ms);
                (gateways[quiet], at..=at)
            });
            let steady = paced_writes(gateways[1 - quiet], exited..led, 21);
            let extra = crossing.clone().map(|write| (gateways[quiet], write));
            let writes = before.chain(intermittent).chain(steady).chain(extra);
            let mut totals = [controller_selections(30); 2];
            totals[quiet] = controller_selections(29 + u32::from(crossing.is_some()));
            let result = check_traffic(gateways, killed, exited..led, writes, &totals);
            assert_eq!(
                result.is_ok(),
                expected,
                "gateway {quiet}, {times:?}, crossing write {crossing:?}: {result:?}"
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn each_gateway_must_make_one_selection_per_completed_request() {
    let gateways = [1, 2].map(|port| SocketAddr::from(([127, 0, 0, 1], port)));
    let start = time::Instant::now().into_std();
    let killed = start + HOLD;
    for (controlled, local, expected) in [
        ([21, 20], 0, true),
        ([20, 20], 1, true),
        ([21, 20], 1, false),
        ([21, 19], 1, false),
    ] {
        let totals = [0, 1].map(|n| {
            Decisions::from_metrics(&format!(
                "smg_worker_selection_total{{policy=\"controller\"}} {}\n\
                 smg_worker_selection_total{{policy=\"default\"}} {}",
                controlled[n] + 9,
                if n == 0 { local } else { 0 }
            ))
            .expect("gateway selections")
        });
        let led = killed + Duration::from_secs(1);
        let writes = gateways.into_iter().zip([21, 20]).flat_map(|(gateway, n)| {
            paced_writes(gateway, start..killed, 9).chain(paced_writes(gateway, killed..led, n))
        });
        let result = check_traffic(gateways, killed, killed..led, writes, &totals);
        assert_eq!(result.is_ok(), expected, "{totals:?}");
    }
}

#[test]
fn each_gateway_needs_both_the_leader_share_and_the_local_limit_after_recovery() {
    for (controller, local, accepted) in [
        (0, 0, false),
        (1, 0, true),
        (18, 1, false),
        (19, 1, true),
        (189, 10, false),
        (190, 10, true),
        (200, 10, true),
        (200, 11, false),
        (209, 11, false),
    ] {
        assert_eq!(
            meets_recovery_limits(controller, local),
            accepted,
            "{controller} controller, {local} local"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_baseline_that_can_include_the_new_leader_is_rejected() {
    for (elapsed, allowed) in [(PACE / 2, true), (PACE, false), (PACE * 2, false)] {
        let earliest = time::Instant::now().into_std() + PACE;
        let read = async {
            time::advance(elapsed).await;
            [Decisions::default(); 2]
        };
        assert_eq!(
            baseline(earliest, read).await.is_ok(),
            allowed,
            "{elapsed:?}"
        );
    }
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
            let outcome = check_takeover(
                lease,
                replication,
                unsynced,
                age,
                ms(led)..=ms(led),
                attempt,
            )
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
fn the_lease_must_be_acquired_in_bounds_even_when_leading_is_logged_later() {
    let ms = Duration::from_millis;
    for (acquired, logged, valid) in [
        (2_989, 3_010, false),
        (2_990, 3_010, true),
        (3_998, 4_000, true),
        (3_998, 4_001, false),
        (3_200, 3_199, false),
    ] {
        for (mode, unsynced, extra) in [
            (Replication::Copying, false, 0),
            (Replication::Off, false, 0),
            (Replication::Refused, true, 2_000),
        ] {
            let span = ms(acquired + extra)..=ms(logged + extra);
            let result =
                check_takeover(ElectionSettings::default(), mode, unsynced, ms(10), span, 1);
            assert_eq!(
                result.is_ok(),
                valid,
                "{mode:?}, acquired {acquired}, logged {logged}"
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
