//! The generated client queries controller processes on ephemeral ports.
//! See `Record::check` for term ordering across replies. Promotion timeouts allow
//! for host delays. A pause past the renew deadline between a leader reply and
//! a readiness probe can make the probe say follower until the next renewal
//! in the same term. Sample the pair again.
//!
//! Run Numbers measurements by name with `--ignored`. The lease duration, renew period
//! and deadline default to 3 s, 1 s and 2 s unless `SMG_REPLICAS_TIMINGS_MS` overrides
//! them. Repeated measurements default to five rounds (`SMG_REPLICAS_ROUNDS`).
//! Lease loss, restart, duplicate identity and gateway startup measurements
//! do not assert election correctness. This allows timing even immediate takes
//! or restarts in the same term.
#![expect(
    clippy::expect_used,
    reason = "the case's helpers run inside the test; a failure there is the test's failure"
)]

#[expect(
    dead_code,
    reason = "this binary reads the admin pages alone; the other helpers are the listeners' tests'"
)]
#[path = "../common/net.rs"]
mod net;
#[expect(
    dead_code,
    reason = "the replicas over a Lease object are the Kubernetes cell's"
)]
#[path = "../common/replicas.rs"]
mod replicas;

use std::{
    collections::BTreeMap,
    io::Write,
    path::Path,
    time::{Duration, Instant},
};

use net::http_get;
use replicas::{Lease, Record, Replica, ROOM};
use smg_grand_central::service::{
    elector::{
        ConditionalWriteOutcome, ElectionSettings, FileLease, LeaseBackend, LeaseRecord,
        TERM_CEILING,
    },
    proto::{grand_central_client::GrandCentralClient, GetPolicySpecRequest, SnapshotRequest},
};
use tonic::Code;

/// One fifth of the default timings targets subsecond takeover after a kill on an idle host.
fn short() -> ElectionSettings {
    let mut settings = ElectionSettings::default();
    settings.duration = Duration::from_millis(600);
    settings.renew_period = Duration::from_millis(200);
    settings.renew_deadline = Duration::from_millis(400);
    settings
}

/// Keep listeners open so a stopped replica can answer `Leader` during handover.
const SETTLE_SECS: u64 = 1;

const GIVEN_UP: &str =
    "the election thread outlived the grace period; a lease it holds expires by its duration";

fn start(id: &str, lease: &Path, settings: ElectionSettings) -> Replica {
    Replica::start(id, Lease::File(lease), settings, SETTLE_SECS).expect("the replica starts")
}

/// The id and advertised address must match across restarts even if listeners move.
/// Dial each process at its bound address instead.
const ADVERTISED: &str = "127.0.0.1:9";

fn start_at(id: &str, lease: &Path, settings: ElectionSettings) -> Replica {
    Replica::start_at(id, ADVERTISED, Lease::File(lease), settings, SETTLE_SECS)
        .expect("the replica starts")
}

async fn led(record: &mut Record, replicas: &mut [Replica]) -> replicas::Answer {
    let started = Instant::now();
    loop {
        let answers = record.sample(replicas).await;
        if let Some(answer) = answers.into_iter().find(|answer| answer.info.is_leader) {
            return answer;
        }
        assert!(started.elapsed() < ROOM, "no replica led in {ROOM:?}");
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

async fn agreed(record: &mut Record, replicas: &mut [Replica]) -> (usize, u64) {
    record
        .agreed(replicas)
        .await
        .expect("the replicas agree on a leader")
}

async fn promoted(
    record: &mut Record,
    replicas: &mut [Replica],
    term: u64,
    within: Duration,
) -> replicas::Answer {
    record
        .promoted(replicas, term, within)
        .await
        .expect("a replica takes the lease")
}

async fn readiness(replica: &Replica) -> (u16, String) {
    http_get(replica.admin, "/readiness")
        .await
        .expect("the readiness probe answers")
}

fn stored(lease: &Path) -> LeaseRecord {
    FileLease::new(lease)
        .read()
        .expect("the lease file reads")
        .expect("the lease file holds a record")
}

fn millis(duration: Duration) -> u128 {
    duration.as_millis()
}

/// A restarted holder must wait out its own record and take a higher term, just like any successor.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_leader_restarted_under_its_identity_leads_under_the_term_above() {
    let dir = replicas::lease_dir();
    let lease = dir.path().join("lease");
    let settings = short();
    let mut record = Record::default();
    let mut replicas = vec![start_at("replica-a", &lease, settings)];
    let first = led(&mut record, &mut replicas).await;
    let identity = replicas[0].identity();
    let mut earlier = replicas.remove(0);
    earlier.kill().expect("SIGKILL");
    let killed = Instant::now();
    let last = stored(&lease);
    assert_eq!(
        (last.holder.as_str(), last.term),
        (identity.as_str(), first.info.term)
    );

    // Until its first lease read the restart answers term zero. Sharing a Record
    // across runs would count that as a term regression for the same identity.
    replicas.push(start_at("replica-a", &lease, settings));
    let mut restarted = Record::default();
    let again = led(&mut restarted, &mut replicas).await;
    assert!(
        again.info.term > first.info.term,
        "the restart must lead above its earlier term"
    );
    let waited = again.returned.duration_since(killed);
    assert!(
        waited >= settings.duration,
        "the restart led {waited:?} after the kill, inside the record's duration"
    );
    let taken = stored(&lease);
    assert_eq!(
        (taken.holder.as_str(), taken.term),
        (identity.as_str(), again.info.term)
    );
    assert!(
        taken.acquired_at_micros > last.renewed_at_micros,
        "a take in every field"
    );
    record.check().expect("the election's promise holds");
    restarted
        .check()
        .expect("the election's promise holds after the restart");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn three_replicas_elect_one_leader_and_hand_over_at_its_kill_and_at_its_stop() {
    let dir = replicas::lease_dir();
    let lease = dir.path().join("lease");
    let settings = short();
    let within = settings.duration + settings.renew_period + ROOM;
    let mut replicas: Vec<Replica> = ["replica-a", "replica-b", "replica-c"]
        .iter()
        .map(|id| start(id, &lease, settings))
        .collect();
    let mut record = Record::default();
    let mut out = std::io::stdout();

    // Check roles and the lease only across matching samples of the leader and term.
    let settled = Instant::now() + ROOM;
    let (first, term) = loop {
        let (first, term) = agreed(&mut record, &mut replicas).await;
        let mut probes = Vec::with_capacity(replicas.len());
        for replica in &replicas {
            probes.push(readiness(replica).await);
        }
        let held = stored(&lease);
        if agreed(&mut record, &mut replicas).await != (first, term) {
            // Bound the retries even if the lease keeps moving between samples.
            assert!(
                Instant::now() < settled,
                "the lease kept moving between two looks at it"
            );
            continue;
        }
        assert_eq!(held.holder, replicas[first].identity());
        assert_eq!(held.term, term);
        let roles: Vec<(u16, String)> = (0..replicas.len())
            .map(|place| {
                let role = if place == first { "leader" } else { "follower" };
                (200, format!(r#"{{"status":"ready","role":"{role}"}}"#))
            })
            .collect();
        if probes == roles {
            // On a new file the fence can open between ticks, before the next tick logs
            // leadership. Wait before killing. A delay past the lease duration can yield
            // a loss in place of that log entry, requiring a new sample.
            let leader = &replicas[first];
            assert!(
                leader
                    .logs(|leader| {
                        leader.takes().last() == Some(&term) || leader.losses().contains(&term)
                    })
                    .await,
                "the first leader logged no take of term {term} and no loss of it:\n{}",
                leader.log()
            );
            if leader.takes().last() == Some(&term) {
                break (first, term);
            }
            writeln!(out, "FIRST_LEADER_LOST_TERM {term}").expect("stdout");
        }
        assert!(
            Instant::now() < settled,
            "no leader settled with its roles and its line: {probes:?}"
        );
    };

    // An unmounted scope is denied. Even on the right listener these replicas
    // do not trust a caller's stated identity.
    let follower = &replicas[(first + 1) % replicas.len()];
    for (listener, read, snapshot) in [
        (
            follower.gateway,
            Code::PermissionDenied,
            Code::PermissionDenied,
        ),
        (
            follower.control,
            Code::Unauthenticated,
            Code::Unauthenticated,
        ),
        (
            follower.replication,
            Code::PermissionDenied,
            Code::PermissionDenied,
        ),
    ] {
        let mut client = GrandCentralClient::connect(format!("http://{listener}"))
            .await
            .expect("the listener accepts");
        let refused = client
            .get_policy_spec(GetPolicySpecRequest::default())
            .await
            .expect_err("no step serves the call");
        assert_eq!(refused.code(), read, "GetPolicySpec on {listener}");
        let refused = client
            .get_snapshot(SnapshotRequest::default())
            .await
            .expect_err("no step or no follower serves the call");
        assert_eq!(refused.code(), snapshot, "GetSnapshot on {listener}");
    }

    // SIGKILL leaves the lease held. The follower times the unchanged record on its own clock.
    let first_term = term;
    let mut killed = replicas.remove(first);
    killed.kill().expect("SIGKILL");
    let at = Instant::now();
    let successor = promoted(&mut record, &mut replicas, term, within).await;
    let after_kill = successor.returned.duration_since(at);
    writeln!(out, "PROMOTION_AFTER_KILL_MS {}", millis(after_kill)).expect("stdout");
    let (leader, term) = agreed(&mut record, &mut replicas).await;
    assert!(term > successor.info.term || replicas[leader].id == successor.replica);
    assert_eq!(readiness(&replicas[leader]).await.0, 200);

    // A leader delayed past the lease duration may lose it before handling SIGTERM
    // and log no release. With a live follower, check succession by term alone.
    let mut gone = vec![killed];
    let mut stopped = replicas.remove(leader);
    stopped.terminate().expect("SIGTERM");
    let after_stop = promoted(&mut record, &mut replicas, term, within).await;
    let status = stopped.exited().expect("the stopped leader exits");
    assert!(
        status.success(),
        "a stopped leader exits clean, read {status}:\n{}",
        stopped.log()
    );
    gone.push(stopped);

    // A lone leader must close its fence before releasing. Only its own release can
    // clear the lease. If it gives up at the grace period, repeat with its successor.
    let term = loop {
        let (alone, term) = agreed(&mut record, &mut replicas).await;
        let mut stopped = replicas.remove(alone);
        stopped.terminate().expect("SIGTERM");
        let status = stopped.exited().expect("the stopped leader exits");
        assert!(
            status.success(),
            "a stopped leader exits clean, read {status}:\n{}",
            stopped.log()
        );
        let released = stopped.logged("the lease is released");
        assert!(
            released || stopped.logged(GIVEN_UP),
            "the stopped leader released its lease:\n{}",
            stopped.log()
        );
        let left = stored(&lease);
        assert!(
            !released || (left.is_released() && left.term == term),
            "a release leaves the record released under term {term}, read {left:?}"
        );
        gone.push(stopped);
        assert!(
            released || gone.len() < 5,
            "three leaders in a row gave their release up at the grace period"
        );
        replicas.push(start(
            &format!("replica-{}", gone.len() + 1),
            &lease,
            settings,
        ));
        if released {
            break term;
        }
    };

    let settled = Instant::now() + ROOM;
    let (last, term) = loop {
        let (last, taken) = agreed(&mut record, &mut replicas).await;
        assert!(taken > term, "term {taken} after release at {term}");
        let probe = readiness(&replicas[last]).await;
        if probe == (200, r#"{"status":"ready","role":"leader"}"#.to_owned()) {
            break (last, taken);
        }
        assert!(
            Instant::now() < settled,
            "the last replica's probe never said leader: {probe:?}"
        );
    };
    assert_eq!(stored(&lease).holder, replicas[last].identity());
    assert_eq!(stored(&lease).term, term);

    record.check().expect("the election's promise holds");
    // A live leader may answer before logging its take.
    assert!(
        replicas[last]
            .logs(|leader| leader.takes().last() == Some(&term))
            .await,
        "the last leader logged no take of term {term}:\n{}",
        replicas[last].log()
    );
    let mut takes: Vec<u64> = gone
        .iter()
        .chain([&replicas[last]])
        .flat_map(Replica::takes)
        .collect();
    takes.sort_unstable();
    // A take is logged only at a step ending inside the fence. A delay past the
    // renew deadline can suppress the entry. Past the lease duration the holder
    // can lose the term without ever logging the take.
    writeln!(out, "TAKES_LOGGED {takes:?} OF_TERMS 1..={term}").expect("stdout");
    assert!(
        takes
            .iter()
            .zip(takes.iter().skip(1))
            .all(|(earlier, later)| earlier < later),
        "a term's take twice, by the replicas' logs: {takes:?}"
    );
    assert!(
        takes.first().is_some_and(|first| *first >= 1) && takes.last() == Some(&term),
        "the takes lie in the lease's terms and end at the last leader's: {takes:?} of 1 to {term}"
    );
    let terms = [first_term, successor.info.term, after_stop.info.term, term];
    assert!(
        terms.is_sorted_by(|earlier, later| earlier < later),
        "{terms:?}"
    );
    writeln!(out, "LEADER_ANSWERS_RECORDED {}", record.len()).expect("stdout");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_gateway_from_a_lone_controller_is_welcomed_over_an_old_lease_file() {
    let settings = ElectionSettings::default();
    let mut record = Record::default();
    let mut lone = [Replica::start("lone", Lease::Own, settings, 0).expect("the lone controller")];
    let (_, floor) = agreed(&mut record, &mut lone).await;
    assert_eq!(lone[0].hello_under("gateway-a", 0).await, Ok(floor));
    drop(lone);

    let dir = replicas::lease_dir();
    let lease = dir.path().join("lease");
    let mut released = LeaseRecord::default();
    released.term = 1;
    assert_eq!(
        FileLease::new(&lease)
            .write(None, &released)
            .expect("a release"),
        ConditionalWriteOutcome::Done
    );
    let mut shared = [start("shared", &lease, settings)];
    let (_, term) = agreed(&mut record, &mut shared).await;
    assert_eq!(shared[0].hello_under("gateway-a", floor).await, Ok(term));
    assert!(term > floor, "shared term {term}, lone term {floor}");
    record.check().expect("one leader per term");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_new_process_passes_the_last_take_after_a_release_is_restored() {
    let dir = replicas::lease_dir();
    let path = dir.path().join("lease");
    let mut file = FileLease::new(&path);
    let mut release = LeaseRecord::default();
    release.term = TERM_CEILING - 4;
    for expected in [release.term + 1, release.term + 2] {
        let prior = file.read().expect("the last record");
        assert_eq!(
            file.write(prior.as_ref(), &release)
                .expect("restore the release"),
            ConditionalWriteOutcome::Done
        );
        let mut replicas = [start("replica", &path, short())];
        let (_, term) = agreed(&mut Record::default(), &mut replicas).await;
        assert_eq!(term, expected);
        assert_eq!(replicas[0].hello("gateway-a").await, Ok(expected));
        replicas[0].kill().expect("SIGKILL");
        let _ = replicas[0].exited().expect("the controller stopped");
    }
}

#[test]
fn election_help_names_the_term_to_save_before_switching_to_one_controller() {
    use std::process::Command;

    let output = Command::new(env!("CARGO_BIN_EXE_smg-grand-central"))
        .arg("--help")
        .output()
        .expect("the controller runs");
    assert!(output.status.success());
    let help = String::from_utf8_lossy(&output.stdout);
    assert!(
        help.contains("SMG_GRAND_CENTRAL_LAST_SHARED_TERM"),
        "{help}"
    );
}

#[test]
fn a_lone_start_checks_the_final_shared_term_before_opening_its_spec() {
    use std::process::Command;

    const SETTING: &str = "SMG_GRAND_CENTRAL_LAST_SHARED_TERM";
    let dir = replicas::lease_dir();
    for (last, stage, expected) in [
        ("2147483646", "start refused", "last shared term 2147483646"),
        ("2147483647", "configuration refused", SETTING),
        ("2147483648", "configuration refused", SETTING),
        ("-1", "configuration refused", SETTING),
        ("", "configuration refused", SETTING),
        ("invalid", "configuration refused", SETTING),
        ("1", "start refused", "missing.yaml"),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_smg-grand-central"))
            .args(["--controller-id", "lone", "--runtime-worker-threads", "1"])
            .args([
                "--gateway-listen",
                "127.0.0.1:0",
                "--control-listen",
                "127.0.0.1:0",
            ])
            .args([
                "--replication-listen",
                "127.0.0.1:0",
                "--admin-listen",
                "127.0.0.1:0",
            ])
            .arg("--spec-file")
            .arg(dir.path().join("missing.yaml"))
            .env_remove("RUST_LOG")
            .env(SETTING, last)
            .output()
            .expect("the controller runs");
        let log = [output.stdout, output.stderr].concat();
        let log = String::from_utf8_lossy(&log);
        assert_eq!(output.status.code(), Some(1), "{log}");
        assert!(log.contains(stage), "last term {last} led to {log}");
        assert!(log.contains(expected), "last term {last} led to {log}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lone_leader_logs_the_retry_second_once_per_rising_floor() {
    let mut replicas = [Replica::start("lone", Lease::Own, short(), 0).expect("a controller")];
    let (_, term) = agreed(&mut Record::default(), &mut replicas).await;
    let [mut leader] = replicas;
    let high = term + 65_535;
    for floor in [high, high, high - 1, high + 1] {
        assert_eq!(
            leader.hello_under("gateway-b", floor).await,
            Err("FailedPrecondition".to_owned())
        );
    }
    assert_eq!(leader.hello("gateway-a").await, Ok(term));
    leader.terminate().expect("SIGTERM");
    assert!(leader.exited().expect("a clean stop").success());
    let log = leader.log();
    let retries: Vec<_> = log
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|line| line["level"] == "WARN" && line["fields"]["gateway"] == "gateway-b")
        .filter_map(|line| line["fields"]["retry_second"].as_u64())
        .collect();
    assert_eq!(retries, [high + 1, high + 2], "{log}");
}

/// A term must not go backwards while a gateway that saw it still lives.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_gateways_floor_above_the_leaders_term_moves_the_lease_above_it() {
    const GATEWAY: &str = "gateway-a";
    let dir = replicas::lease_dir();
    let lease = dir.path().join("lease");
    let settings = short();
    let mut record = Record::default();
    let mut replicas = vec![
        start("replica-a", &lease, settings),
        start("replica-b", &lease, settings),
    ];
    let (leader, term) = agreed(&mut record, &mut replicas).await;
    let floor = term + 7;

    assert_eq!(
        replicas[leader].hello_under(GATEWAY, floor).await,
        Err("FailedPrecondition".to_owned()),
        "a floor above the leader's term is refused"
    );

    // The leader releases at the floor. Whichever replica leads above it can welcome the gateway.
    let said = Instant::now();
    let welcomed = loop {
        let mut answers = Vec::with_capacity(replicas.len());
        for replica in &replicas {
            answers.push(replica.hello_under(GATEWAY, floor).await);
        }
        if let Some(term) = answers.iter().find_map(|answer| answer.as_ref().ok()) {
            break *term;
        }
        assert!(
            said.elapsed() < ROOM,
            "no Welcome under the floor in {ROOM:?}: {answers:?}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    assert!(
        welcomed > floor,
        "welcomed under term {welcomed}, not above the floor {floor}"
    );
    let (_, after) = agreed(&mut record, &mut replicas).await;
    assert!(after >= welcomed, "{after} after {welcomed}");
    record.check().expect("the election's promise holds");
}

/// Each group needs a sample even when its filter excludes whole rounds.
fn median_and_worst(name: &str, samples: &mut [u128]) -> (u128, u128) {
    assert!(
        !samples.is_empty(),
        "{name}: no sample; a summary needs one round at the least"
    );
    samples.sort_unstable();
    (
        samples[samples.len() / 2],
        samples.last().copied().unwrap_or_default(),
    )
}

/// Step 0.618 of a period per round, modulo the period (about the golden ratio's fractional
/// part), so kills, stops and starts spread evenly across the renewal cycle.
fn spread(round: u64, offset: u64, period: Duration) -> Duration {
    let thousandths = (round * 618 + offset) % 1000;
    period * u32::try_from(thousandths).unwrap_or_default() / 1000
}

/// A day in microseconds: a wall stamp's time of day, as a log line's.
const DAY_MICROS: u64 = 86_400_000_000;

fn summaries<const N: usize>(out: &mut impl Write, groups: [(&str, &mut Vec<u128>); N]) {
    for (name, samples) in groups {
        let n = samples.len();
        let (median, worst) = median_and_worst(name, samples);
        let best = samples.first().copied().unwrap_or_default();
        writeln!(
            out,
            "{name} n={n} best={best} median={median} worst={worst}"
        )
        .expect("stdout");
    }
}

fn rounds(variable: &str, default: u64) -> u64 {
    std::env::var(variable)
        .ok()
        .and_then(|rounds| rounds.parse().ok())
        .unwrap_or(default)
}

/// Time to the first leader reply includes polling delay. Lease and log timestamps exclude it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "a measurement for the Numbers table, run by name"]
async fn promotion_times_over_repeated_kills_and_stops() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let lease = dir.path().join("lease");
    let mut out = std::io::stdout();
    let settings = replicas::timings(ElectionSettings::default(), &mut out);
    let within = settings.duration + settings.renew_period + ROOM;
    let rounds = rounds("SMG_REPLICAS_ROUNDS", 5);
    let mut next = 0u64;
    let mut fresh = |lease: &Path| {
        next += 1;
        start(&format!("replica-{next}"), lease, settings)
    };
    let period = settings.renew_period;
    let mut replicas = Vec::new();
    for _ in 0..3 {
        replicas.push(fresh(&lease));
        tokio::time::sleep(period / 3).await;
    }
    let mut record = Record::default();

    let (mut from_kill, mut from_renewal, mut from_close) = (Vec::new(), Vec::new(), Vec::new());
    for round in 0..rounds {
        let (leader, term) = agreed(&mut record, &mut replicas).await;
        tokio::time::sleep(spread(round, 0, period)).await;
        let mut killed = replicas.remove(leader);
        killed.kill().expect("SIGKILL");
        let at = Instant::now();
        // The dead leader's last renewal stands in the file until the take.
        let last = stored(&lease);
        let successor = promoted(&mut record, &mut replicas, term, within).await;
        let taken = stored(&lease);
        let kill_ms = millis(successor.returned.duration_since(at));
        let renewal_ms = u128::from(
            taken
                .acquired_at_micros
                .saturating_sub(last.renewed_at_micros),
        ) / 1000;
        let close_ms = renewal_ms.saturating_sub(millis(settings.renew_deadline));
        writeln!(
            out,
            "KILL round={round} term={}->{} from_kill_ms={kill_ms} from_last_renewal_ms={renewal_ms} from_fence_close_ms={close_ms}",
            last.term, taken.term
        )
        .expect("stdout");
        if last.holder == killed.identity()
            && last.term == term
            && taken.term == successor.info.term
        {
            from_kill.push(kill_ms);
            from_renewal.push(renewal_ms);
            from_close.push(close_ms);
        }
        tokio::time::sleep(spread(round, 500, period)).await;
        replicas.push(fresh(&lease));
    }

    let (mut from_stop, mut to_release, mut to_take) = (Vec::new(), Vec::new(), Vec::new());
    for round in 0..rounds {
        let (leader, term) = agreed(&mut record, &mut replicas).await;
        tokio::time::sleep(spread(round, 0, period)).await;
        let mut stopped = replicas.remove(leader);
        stopped.terminate().expect("SIGTERM");
        let at = Instant::now();
        let successor = promoted(&mut record, &mut replicas, term, within).await;
        let stop_ms = millis(successor.returned.duration_since(at));
        let taken = stored(&lease);
        assert!(stopped
            .exited()
            .expect("the stopped leader exits")
            .success());
        let signal = stopped
            .logged_at_micros("SIGTERM received")
            .expect("the stopped leader logged its signal");
        let Some(released) = stopped.logged_at_micros("the lease is released") else {
            // A stall past expiry can leave the stopped leader with no lease to release.
            assert!(
                stopped.lost_its_lease(),
                "the stopped leader logged its release:\n{}",
                stopped.log()
            );
            writeln!(
                out,
                "STOP round={round} void: the leader lost the lease first"
            )
            .expect("stdout");
            tokio::time::sleep(spread(round, 500, period)).await;
            replicas.push(fresh(&lease));
            continue;
        };
        let release_us = u128::from(released.saturating_sub(signal));
        let take_ms =
            u128::from((taken.acquired_at_micros % DAY_MICROS).saturating_sub(signal)) / 1000;
        writeln!(
            out,
            "STOP round={round} term={term}->{} from_stop_ms={stop_ms} release_us={release_us} signal_to_take_ms={take_ms}",
            taken.term
        )
        .expect("stdout");
        from_stop.push(stop_ms);
        to_release.push(release_us);
        if taken.term == successor.info.term {
            to_take.push(take_ms);
        }
        tokio::time::sleep(spread(round, 500, period)).await;
        replicas.push(fresh(&lease));
    }

    summaries(
        &mut out,
        [
            ("KILL_TO_LEADER_ANSWER_MS", &mut from_kill),
            ("LAST_RENEWAL_TO_TAKE_MS", &mut from_renewal),
            ("FENCE_CLOSE_TO_TAKE_MS", &mut from_close),
            ("STOP_TO_LEADER_ANSWER_MS", &mut from_stop),
            ("STOP_TO_RELEASE_US", &mut to_release),
            ("STOP_SIGNAL_TO_TAKE_MS", &mut to_take),
        ],
    );
    record.check().expect("the election's promise holds");
    writeln!(out, "LEADER_ANSWERS_RECORDED {}", record.len()).expect("stdout");
}

/// No client traffic during the idle window (`SMG_REPLICAS_IDLE_SECS`, default 60 seconds).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "a measurement for the Numbers table, run by name"]
async fn cpu_and_resident_memory_of_an_idle_leader_and_an_idle_follower() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let lease = dir.path().join("lease");
    let mut out = std::io::stdout();
    let settings = replicas::timings(ElectionSettings::default(), &mut out);
    let secs = rounds("SMG_REPLICAS_IDLE_SECS", 60);
    let mut replicas = vec![
        start("replica-1", &lease, settings),
        start("replica-2", &lease, settings),
    ];
    let mut record = Record::default();
    let (leader, term) = agreed(&mut record, &mut replicas).await;
    // The starts' own work is out of the window.
    tokio::time::sleep(Duration::from_secs(2)).await;
    let before: Vec<u64> = replicas.iter().map(Replica::cpu_nanos).collect();
    tokio::time::sleep(Duration::from_secs(secs)).await;
    for (place, replica) in replicas.iter().enumerate() {
        let role = if place == leader {
            "LEADER"
        } else {
            "FOLLOWER"
        };
        let ran = replica.cpu_nanos().saturating_sub(before[place]);
        writeln!(
            out,
            "IDLE_{role} secs={secs} cpu_us={} cpu_us_per_wall_s={} rss_kib={}",
            ran / 1000,
            ran / 1000 / secs.max(1),
            replica.rss_kib()
        )
        .expect("stdout");
    }
    assert_eq!(
        agreed(&mut record, &mut replicas).await,
        (leader, term),
        "the idle leader kept its lease"
    );
    record.check().expect("the election's promise holds");
}

/// Longest consecutive run of matching samples, timed from first to last.
#[derive(Default)]
struct Stretch {
    since: Option<Instant>,
    longest: Duration,
}

impl Stretch {
    fn read(&mut self, met: bool, at: Instant) {
        if met {
            let since = *self.since.get_or_insert(at);
            self.longest = self.longest.max(at.duration_since(since));
        } else {
            self.since = None;
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "a measurement for the Numbers table, run by name"]
async fn a_lease_file_removed_under_a_live_leader_with_a_standby_looking() {
    lost_under_a_live_leader(Loss::Removed).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "a measurement for the Numbers table, run by name"]
async fn a_holder_cleared_in_place_under_a_live_leader_with_a_standby_looking() {
    lost_under_a_live_leader(Loss::Cleared).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "a measurement for the Numbers table, run by name"]
async fn a_replica_started_while_a_live_leaders_lease_file_is_gone() {
    lost_under_a_live_leader(Loss::Started).await;
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Loss {
    Removed,
    Cleared,
    Started,
}

impl Loss {
    fn label(self) -> &'static str {
        match self {
            Loss::Removed => "REMOVED",
            Loss::Cleared => "CLEARED",
            Loss::Started => "STARTED",
        }
    }
}

const CLEARINGS: u32 = 100;

/// After the first qualifying leader reply, sample for another renew deadline.
async fn lost_under_a_live_leader(loss: Loss) {
    let label = loss.label();
    let mut out = std::io::stdout();
    let settings = replicas::timings(ElectionSettings::default(), &mut out);
    let rounds = rounds("SMG_REPLICAS_ROUNDS", 5);
    let period = settings.renew_period;
    let within = settings.duration + 2 * period + ROOM;
    let (mut first, mut two_ms, mut nobody_ms, mut take_ms) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut with_two, mut broken) = (0u64, 0u64);
    for round in 0..rounds {
        let dir = tempfile::tempdir().expect("a temp dir");
        let lease = dir.path().join("lease");
        let mut record = Record::default();
        let started = Instant::now();
        let mut replicas = vec![start(&format!("replica-{round}-a"), &lease, settings)];
        agreed(&mut record, &mut replicas).await;
        let first_ms = millis(started.elapsed());
        tokio::time::sleep(spread(round, 333, period)).await;
        let second = format!("replica-{round}-b");
        if loss != Loss::Started {
            replicas.push(start(&second, &lease, settings));
            agreed(&mut record, &mut replicas).await;
            tokio::time::sleep(spread(round, 0, period)).await;
        }
        // Use the affected record's term. Leadership may have changed since agreement.
        let term = match loss {
            Loss::Cleared => {
                // Clear only the holder through the store so an in-flight renewal
                // cannot restore it. Retry if a renewal wins first.
                let mut store = FileLease::new(&lease);
                (0..CLEARINGS)
                    .find_map(|_| {
                        let held = store.read().expect("the lease file reads");
                        let held = held.expect("the lease file holds a record");
                        let mut cleared = held.clone();
                        cleared.holder = String::new();
                        let written = store.write(Some(&held), &cleared).expect("the clearing");
                        (written == ConditionalWriteOutcome::Done).then_some(held.term)
                    })
                    .expect("a clearing lands within its tries")
            }
            Loss::Removed | Loss::Started => {
                // Use the store's lock so an in-flight renewal cannot restore the file.
                let lock = std::fs::File::create(dir.path().join("lease.lock")).expect("the lock");
                lock.lock().expect("the store's lock");
                let term = stored(&lease).term;
                std::fs::remove_file(&lease).expect("the removal");
                term
            }
        };
        let removed = Instant::now();
        if loss == Loss::Started {
            replicas.push(start(&second, &lease, settings));
        }
        let (mut samples, mut both) = (0u64, 0u64);
        let (mut two, mut nobody) = (Stretch::default(), Stretch::default());
        let mut taken: Option<(Instant, u64)> = None;
        loop {
            let at = Instant::now();
            let answers = record.sample(&mut replicas).await;
            let leaders = answers.iter().filter(|a| a.info.is_leader).count();
            samples += 1;
            both += u64::from(leaders == 2);
            two.read(leaders == 2, at);
            nobody.read(leaders == 0, at);
            if taken.is_none() {
                // Match a newcomer by name. It never saw the held lease and can take at once
                // in its own first term. With a standby present at loss, require a higher term.
                taken = answers
                    .iter()
                    .find(|a| {
                        a.info.is_leader
                            && match loss {
                                Loss::Started => a.replica == second,
                                Loss::Removed | Loss::Cleared => a.info.term > term,
                            }
                    })
                    .map(|a| (a.returned, a.info.term));
            }
            match taken {
                Some((since, _)) if since.elapsed() >= settings.renew_deadline => break,
                None if removed.elapsed() > within => break,
                _ => tokio::time::sleep(Duration::from_millis(2)).await,
            }
        }
        let Some((at, next)) = taken else {
            writeln!(out, "{label} round={round} void: no take in {within:?}").expect("stdout");
            continue;
        };
        let promise = if record.check().is_ok() {
            "held"
        } else {
            broken += 1;
            "broken"
        };
        with_two += u64::from(both > 0);
        let (both_ms, none_ms, to_take_ms) = (
            millis(two.longest),
            millis(nobody.longest),
            millis(at.duration_since(removed)),
        );
        writeln!(
            out,
            "{label} round={round} term={term}->{next} first_start_ms={first_ms} samples={samples} both={both} both_ms={both_ms} nobody_ms={none_ms} to_take_ms={to_take_ms} promise={promise}"
        )
        .expect("stdout");
        first.push(first_ms);
        two_ms.push(both_ms);
        nobody_ms.push(none_ms);
        take_ms.push(to_take_ms);
    }
    let counted = take_ms.len();
    let names =
        ["TWO_LEADERS_MS", "NOBODY_LEADS_MS", "TO_TAKE_MS"].map(|name| format!("{label}_{name}"));
    summaries(
        &mut out,
        [
            ("FIRST_START_TO_LEADER_ANSWER_MS", &mut first),
            (names[0].as_str(), &mut two_ms),
            (names[1].as_str(), &mut nobody_ms),
            (names[2].as_str(), &mut take_ms),
        ],
    );
    writeln!(
        out,
        "{label}_ROUNDS n={counted} with_two_leaders={with_two} promise_broken={broken}"
    )
    .expect("stdout");
}

/// Time the kill to the restart's first leader reply on the test clock.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "a measurement for the Numbers table, run by name"]
async fn restart_times_of_a_leader_under_its_identity() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let lease = dir.path().join("lease");
    let mut out = std::io::stdout();
    let settings = replicas::timings(ElectionSettings::default(), &mut out);
    let rounds = rounds("SMG_REPLICAS_ROUNDS", 5);
    let period = settings.renew_period;
    let mut record = Record::default();
    let mut replicas = vec![start_at("replica-a", &lease, settings)];
    let (mut from_kill, mut same_term) = (Vec::new(), 0u64);
    for round in 0..rounds {
        let term = led(&mut record, &mut replicas).await.info.term;
        tokio::time::sleep(spread(round, 0, period)).await;
        let mut earlier = replicas.remove(0);
        earlier.kill().expect("SIGKILL");
        let at = Instant::now();
        replicas.push(start_at("replica-a", &lease, settings));
        let again = led(&mut record, &mut replicas).await;
        let kill_ms = millis(again.returned.duration_since(at));
        same_term += u64::from(again.info.term == term);
        writeln!(
            out,
            "RESTART round={round} term={term}->{} from_kill_ms={kill_ms}",
            again.info.term
        )
        .expect("stdout");
        from_kill.push(kill_ms);
    }
    summaries(
        &mut out,
        [("RESTART_KILL_TO_LEADER_ANSWER_MS", &mut from_kill)],
    );
    writeln!(
        out,
        "RESTART_ROUNDS n={rounds} under_the_earlier_term={same_term}"
    )
    .expect("stdout");
}

/// A restart must wait because a process with the same identity may still be leading.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "a measurement for the Numbers table, run by name"]
async fn a_second_process_started_under_a_live_leaders_identity() {
    let mut out = std::io::stdout();
    let settings = replicas::timings(ElectionSettings::default(), &mut out);
    let rounds = rounds("SMG_REPLICAS_ROUNDS", 5);
    let period = settings.renew_period;
    let (mut two_ms, mut second_led) = (Vec::new(), 0u64);
    for round in 0..rounds {
        let dir = tempfile::tempdir().expect("a temp dir");
        let lease = dir.path().join("lease");
        let mut record = Record::default();
        let mut replicas = vec![start_at("replica-a", &lease, settings)];
        led(&mut record, &mut replicas).await;
        tokio::time::sleep(spread(round, 0, period)).await;
        replicas.push(start_at("replica-a", &lease, settings));
        let started = Instant::now();
        let (mut samples, mut both, mut led_too) = (0u64, 0u64, false);
        let mut two = Stretch::default();
        while started.elapsed() < settings.duration + period {
            let at = Instant::now();
            let mut leaders = 0;
            for (place, replica) in replicas.iter_mut().enumerate() {
                let leads = replica.leader().await.is_some_and(|info| info.is_leader);
                leaders += usize::from(leads);
                led_too |= leads && place == 1;
            }
            samples += 1;
            both += u64::from(leaders == 2);
            two.read(leaders == 2, at);
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        second_led += u64::from(led_too);
        writeln!(
            out,
            "TWIN round={round} samples={samples} both={both} both_ms={} second_led={led_too}",
            millis(two.longest)
        )
        .expect("stdout");
        two_ms.push(millis(two.longest));
    }
    summaries(&mut out, [("TWIN_TWO_LEADERS_MS", &mut two_ms)]);
    writeln!(out, "TWIN_ROUNDS n={rounds} second_led={second_led}").expect("stdout");
}

async fn first_welcome(
    replicas: &[Replica],
    started: Instant,
    answers: &mut BTreeMap<String, u64>,
) -> Duration {
    loop {
        for replica in replicas {
            match replica.hello("gateway-a").await {
                Ok(_) => return started.elapsed(),
                Err(answer) => *answers.entry(answer).or_default() += 1,
            }
        }
        assert!(
            started.elapsed() < ROOM,
            "no Welcome in {ROOM:?}: {answers:?}"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

/// Compare the default in-process lease for one controller with a new shared file.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "a measurement for the Numbers table, run by name"]
async fn a_gateways_first_welcome_after_a_start() {
    let mut out = std::io::stdout();
    let settings = replicas::timings(ElectionSettings::default(), &mut out);
    let rounds = rounds("SMG_REPLICAS_ROUNDS", 5);
    let (mut alone_ms, mut shared_ms) = (Vec::new(), Vec::new());
    let mut answers = BTreeMap::new();
    for round in 0..rounds {
        let dir = tempfile::tempdir().expect("a temp dir");
        let lease = dir.path().join("lease");
        for (ids, place, samples) in [
            (&["a"][..], Lease::Own, &mut alone_ms),
            (&["b", "c", "d"][..], Lease::File(&lease), &mut shared_ms),
        ] {
            let started = Instant::now();
            let replicas: Vec<Replica> = ids
                .iter()
                .map(|id| {
                    Replica::start(
                        &format!("replica-{round}-{id}"),
                        place,
                        settings,
                        SETTLE_SECS,
                    )
                    .expect("the replica starts")
                })
                .collect();
            samples.push(millis(
                first_welcome(&replicas, started, &mut answers).await,
            ));
        }
    }
    summaries(
        &mut out,
        [
            ("ALONE_START_TO_WELCOME_MS", &mut alone_ms),
            ("SHARED_START_TO_WELCOME_MS", &mut shared_ms),
        ],
    );
    writeln!(out, "WELCOME_ROUNDS n={rounds} answers_before={answers:?}").expect("stdout");
}
