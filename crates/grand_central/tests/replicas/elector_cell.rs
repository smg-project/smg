//! Two processes share a lease file so locking and renaming cross process boundaries.
//! A higher term may lead only after all lower fences close. Once the record moves,
//! the old holder's next renewal must fail.
//! Delays of a lease duration can cause repeated handovers. Check transitions and
//! compare fences across both logs without assuming a fixed schedule.
#![expect(
    clippy::expect_used,
    reason = "the cell's helpers run inside the test and its child processes; a failure there is the test's failure"
)]

use std::{
    env, fs,
    path::Path,
    process::{Child, Command},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use smg_grand_central::service::elector::{
    ElectionSettings, Elector, FileLease, LeaseBackend, TickOutcome,
};

const ROLE: &str = "SMG_ELECTOR_CELL_ROLE";
const LEASE: &str = "SMG_ELECTOR_CELL_LEASE";
const TEST: &str = "two_processes_over_one_lease_file_hand_over_without_an_overlap";
const CHILD_START_LIMIT: Duration = Duration::from_secs(120);

/// Shorten the timings while preserving the order of period, deadline and duration.
fn settings() -> ElectionSettings {
    let mut settings = ElectionSettings::default();
    settings.duration = Duration::from_millis(400);
    settings.renew_period = Duration::from_millis(100);
    settings.renew_deadline = Duration::from_millis(250);
    settings
}

fn wall_micros() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since| u64::try_from(since.as_micros()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

fn word(tick: &TickOutcome) -> String {
    match tick {
        TickOutcome::Acquired { term } => format!("acquired:{term}"),
        TickOutcome::Renewed { term } => format!("renewed:{term}"),
        TickOutcome::Lost { term, .. } => format!("lost:{term}"),
        TickOutcome::Following { term, .. } => format!("following:{term}"),
        TickOutcome::Gone { term } => format!("gone:{term}"),
        TickOutcome::Waiting { term } => format!("waiting:{term}"),
        TickOutcome::Raced => "raced".to_string(),
    }
}

/// The fence deadline runs from `now`, sampled before the wall clock. If the fence
/// is open at that instant, it closes by `before` plus the renew deadline in wall-clock
/// microseconds, however long the tick takes.
fn step(elector: &mut Elector, lines: &mut Vec<String>) -> TickOutcome {
    let now = Instant::now();
    let before = wall_micros();
    let tick = elector.tick(now).expect("a tick over the file");
    let closes = elector
        .fence()
        .leader_term(now)
        .map(|_| before + deadline_micros());
    lines.push(format!(
        "{before} {} {}",
        word(&tick),
        closes.map_or_else(|| "-".to_string(), |at| at.to_string())
    ));
    tick
}

fn deadline_micros() -> u64 {
    u64::try_from(settings().renew_deadline.as_micros()).unwrap_or(u64::MAX)
}

/// The holder's stall ends when another holder is on the record, or when the taker has written
/// its log (its last write) and no take can follow.
fn stall_is_over(record_holder: Option<&str>, own: &str, taker_finished: bool) -> bool {
    taker_finished || record_holder.is_some_and(|holder| holder != own)
}

fn run_child(role: &str, path: &Path) -> Vec<String> {
    let mut elector = Elector::new(
        Box::new(FileLease::new(path)),
        format!("{role}@host:1"),
        settings(),
    )
    .expect("valid settings");
    let mut lines = Vec::new();
    let period = settings().renew_period;
    match role {
        "holder" => {
            for _ in 0..5 {
                step(&mut elector, &mut lines);
                thread::sleep(period);
            }
            // Suspend renewals until takeover, with a timeout so a failed handover cannot hang.
            let mut watch = FileLease::new(path);
            let taker_log = format!("{}.taker.log", path.display());
            let stalled = Instant::now();
            while stalled.elapsed() < CHILD_START_LIMIT {
                let record = watch.read().expect("read");
                let holder = record.as_ref().map(|record| record.holder.as_str());
                if stall_is_over(holder, elector.identity(), Path::new(&taker_log).exists()) {
                    break;
                }
                thread::sleep(Duration::from_millis(20));
            }
            for _ in 0..6 {
                step(&mut elector, &mut lines);
                thread::sleep(period);
            }
        }
        _ => {
            let mut renewals = 0;
            for _ in 0..100 {
                if let TickOutcome::Renewed { .. } = step(&mut elector, &mut lines) {
                    renewals += 1;
                    if renewals == 5 {
                        break;
                    }
                }
                thread::sleep(period);
            }
        }
    }
    lines
}

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        self.0.kill().ok();
        self.0.wait().ok();
    }
}

struct Line {
    before: u64,
    word: String,
    closes: Option<u64>,
}

impl Line {
    fn kind(&self) -> &str {
        self.word
            .split_once(':')
            .map_or(self.word.as_str(), |(kind, _)| kind)
    }

    fn term(&self) -> u64 {
        self.word
            .split_once(':')
            .and_then(|(_, term)| term.parse().ok())
            .expect("a word with its term")
    }

    fn holds(&self) -> bool {
        matches!(self.kind(), "acquired" | "renewed")
    }
}

fn parse(log: &str) -> Vec<Line> {
    log.lines()
        .map(|line| {
            let mut fields = line.split(' ');
            let before = fields
                .next()
                .and_then(|f| f.parse().ok())
                .expect("the wall time");
            let word = fields.next().expect("the word").to_string();
            let closes = fields.next().and_then(|f| f.parse().ok());
            Line {
                before,
                word,
                closes,
            }
        })
        .collect()
}

/// Only a lease holder can have an open fence. Once open, the fence must be
/// open at each subsequent renewal of that term.
fn walk(lines: &[Line], told: &str) {
    for (at, line) in lines.iter().enumerate() {
        let prior = at.checked_sub(1).and_then(|before| lines.get(before));
        let allowed = match (line.kind(), prior) {
            ("acquired" | "following", None) => true,
            ("acquired", Some(prior)) => !prior.holds() && line.term() > prior.term(),
            ("renewed" | "lost", Some(prior)) => prior.holds() && line.term() == prior.term(),
            ("following", Some(prior)) if prior.kind() == "lost" => line.term() > prior.term(),
            ("following", Some(prior)) => {
                prior.kind() == "following" && line.term() >= prior.term()
            }
            _ => false,
        };
        assert!(allowed, "line {at} is no step of an election: {told}");
        if line.holds() {
            let open = prior.is_some_and(|prior| prior.holds() && prior.closes.is_some());
            assert!(
                line.closes.is_some() || !open,
                "line {at} lets an open fence go at a renewal: {told}"
            );
        } else {
            assert!(
                line.closes.is_none(),
                "line {at} holds a fence without the lease: {told}"
            );
        }
    }
}

#[test]
fn two_processes_over_one_lease_file_hand_over_without_an_overlap() {
    if let Ok(role) = env::var(ROLE) {
        let path = env::var(LEASE).expect("the lease path");
        let lines = run_child(&role, Path::new(&path));
        fs::write(format!("{path}.{role}.log"), lines.join("\n")).expect("the child's log");
        return;
    }
    let dir = tempfile::tempdir().expect("a temp dir");
    let path = dir.path().join("lease");
    let spawn = |role: &str| {
        ChildGuard(
            Command::new(env::current_exe().expect("this test binary"))
                .args(["--exact", TEST, "--test-threads=1"])
                .env(ROLE, role)
                .env(LEASE, &path)
                .spawn()
                .expect("a child process"),
        )
    };
    let mut holder = spawn("holder");
    // Wait for the first write so the taker cannot race the initial acquisition.
    let started = Instant::now();
    while !path.exists() {
        if let Some(status) = holder.0.try_wait().expect("the holder's state") {
            panic!("the holder ended with {status} before it wrote the lease");
        }
        assert!(
            started.elapsed() < CHILD_START_LIMIT,
            "the holder wrote no lease in {CHILD_START_LIMIT:?}"
        );
        thread::sleep(Duration::from_millis(5));
    }
    let mut taker = spawn("taker");
    // The taker first: a failed taker ends the run at once, not after the holder's stall.
    assert!(
        taker.0.wait().expect("the taker").success(),
        "the taker's run"
    );
    assert!(
        holder.0.wait().expect("the holder").success(),
        "the holder's run"
    );

    // After a scheduling delay, a takeover can lose the compare-and-swap to a renewal.
    // A raced tick has no term to compare and must carry no fence.
    let settled = |log: &str| {
        let (raced, kept): (Vec<Line>, Vec<Line>) =
            parse(log).into_iter().partition(|l| l.word == "raced");
        assert!(
            raced.iter().all(|l| l.closes.is_none()),
            "a raced tick carries no fence: {:?}",
            raced
                .iter()
                .map(|l| (l.before, l.closes))
                .collect::<Vec<_>>()
        );
        kept
    };
    let holder = settled(&fs::read_to_string(dir.path().join("lease.holder.log")).expect("log"));
    let taker = settled(&fs::read_to_string(dir.path().join("lease.taker.log")).expect("log"));
    let words = |lines: &[Line]| lines.iter().map(|l| l.word.clone()).collect::<Vec<_>>();
    let (holder_words, taker_words) = (words(&holder), words(&taker));
    let told = format!("the holder {holder_words:?}, the taker {taker_words:?}");

    walk(&holder, &told);
    walk(&taker, &told);

    // A delay can cost the holder its lease before the planned stall.
    let lost = holder_words
        .iter()
        .position(|w| w == "lost:1")
        .expect("the holder read its loss");
    assert!(
        (1..=5).contains(&lost)
            && holder_words[0] == "acquired:1"
            && holder_words[1..lost].iter().all(|w| w == "renewed:1"),
        "the holder's run: {told}"
    );
    // The taker's five renewals can span terms if the holder retakes the lease.
    let took = taker_words
        .iter()
        .position(|w| w == "acquired:2")
        .expect("the taker took the lease");
    assert!(
        took >= 1 && taker_words[..took].iter().all(|w| w == "following:1"),
        "the taker followed first: {told}"
    );
    assert!(
        taker.last().is_some_and(|l| l.kind() == "renewed")
            && taker.iter().filter(|l| l.kind() == "renewed").count() == 5,
        "the taker's script ends at its fifth renewal: {told}"
    );
    for (own, other) in [(&holder, &taker), (&taker, &holder)] {
        for loss in own.iter().filter(|l| l.kind() == "lost") {
            assert!(
                other
                    .iter()
                    .any(|l| l.kind() == "acquired" && l.term() > loss.term()),
                "a loss of a lease the other process never took: {told}"
            );
        }
    }
    assert!(
        holder.iter().filter(|l| l.holds()).all(|held| taker
            .iter()
            .filter(|l| l.holds())
            .all(|other| other.term() != held.term())),
        "one term held by both: {told}"
    );
    for (own, other) in [(&holder, &taker), (&taker, &holder)] {
        for followed in own.iter().filter(|l| l.kind() == "following") {
            assert!(
                other
                    .iter()
                    .any(|l| l.kind() == "acquired" && l.term() == followed.term()),
                "a followed term the other process never took: {told}"
            );
        }
    }
    let mut takes: Vec<u64> = holder
        .iter()
        .chain(&taker)
        .filter(|l| l.kind() == "acquired")
        .map(Line::term)
        .collect();
    takes.sort_unstable();
    assert!(
        (1..).zip(&takes).all(|(term, took)| term == *took),
        "one take a term: {told}"
    );

    // With no record, the holder must wait a renew deadline after the write to lead.
    // Three periods suffice if it still holds the lease. Later takes lead immediately
    // because the taker has observed an unchanged record for a full lease duration.
    assert!(
        holder[0].closes.is_none(),
        "the take of an absent record opens no fence"
    );
    assert!(
        lost <= 3 || holder[3].closes.is_some(),
        "the fence opens at the first renewal a renew deadline after the take"
    );
    assert!(
        holder
            .iter()
            .chain(&taker)
            .filter(|l| l.holds() && l.term() > 1)
            .all(|l| l.closes.is_some()),
        "a take of a record that stood still leads from the take: {told}"
    );
    for (lower, higher) in [(&holder, &taker), (&taker, &holder)] {
        for early in lower {
            let Some(closed) = early.closes else {
                continue;
            };
            for late in higher
                .iter()
                .filter(|l| l.closes.is_some() && l.term() > early.term())
            {
                assert!(
                    late.before >= closed,
                    "term {} was fenced at {} while term {} was open until {closed}: {told}",
                    late.term(),
                    late.before,
                    early.term()
                );
            }
        }
    }
}

#[test]
fn the_holders_stall_ends_on_a_take_or_when_the_taker_is_finished() {
    let own = "holder@host:1";
    let cases = [
        (None, false, false),
        (Some(own), false, false),
        (Some("taker@host:1"), false, true),
        (Some(own), true, true),
        (None, true, true),
        (Some("taker@host:1"), true, true),
    ];
    for (record_holder, taker_finished, over) in cases {
        assert_eq!(
            stall_is_over(record_holder, own, taker_finished),
            over,
            "record {record_holder:?}, taker finished {taker_finished}"
        );
    }
}
