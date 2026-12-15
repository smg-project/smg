//! Loopback decision costs for a gateway on the controller host. Each row has a session and
//! warm `Decide` streams, each with its own client thread and connection.
//!
//! `--count <mode> --members <n> --decisions <n>`, or the same three as
//! `DECIDE_STREAM_COUNT=<mode>:<members>:<decisions>`, runs one allocator count cell
//! (see `Road` and `count`). With `READS_LOADS` false, the wire rows below are skipped.
//! `DECIDE_STREAM_ROWS` selects one of these `policy_decide_stream` measurements.
//!
//! - `round_trip` measures latency tails at fixed concurrency on one stream.
//! - `offered` includes client lag and counts local decisions at a fixed arrival rate.
//!   It omits CPU time because the open-loop client spins.
//! - `rate` measures sustained throughput with 128 decisions in flight.
//! - `gateway` adds dispatch and completion frames on the session to the 64-member rates.
//!
//! For rate and gateway, `DECIDE_STREAM_PASSES` defaults to one pass per cell.
//! `passes` shows clean passes over requested passes. Clean passes have no Busy replies
//! or overwritten timestamps (`overtaken`). Expect neither within the window and queue bounds.
//! Compare builds with matching `ties` tallies. Keep unpinned rates (`cores=none`)
//! separate from pinned ones. Unavailable CPU and memory readings print `n/a`.
//!
//! `DECIDE_STREAM_EXPLAIN_SAMPLE` sets sampling (default zero). For `Road::Single`,
//! `DECIDE_STREAM_SHADOW` names a twin profile on the binding, or on another model's
//! binding for `other`. Requests never ask for a shadow. See `served::regimes` for
//! `DECIDE_STREAM_REGIMES` comparisons.
#![expect(
    clippy::expect_used,
    reason = "a bench's setup has no caller to answer; a controller that fails to serve is a bug the tests catch"
)]
#![expect(
    unsafe_code,
    reason = "a counting global allocator is the only way to see what a decision allocated, and the allocator reads its settings from an exported symbol and answers for them through its control call; a thread's core and its counters are asked of the kernel through calls the standard library wraps none of"
)]

#[path = "decide_stream/allocator.rs"]
mod allocator;
#[path = "decide_stream/clients.rs"]
mod clients;
#[path = "../common/filled.rs"]
mod filled;
#[path = "decide_stream/served.rs"]
mod served;
#[path = "decide_stream/threads.rs"]
mod threads;

use std::{
    env,
    io::{self, Write},
    sync::Arc,
    thread,
    time::Duration,
};

use clients::{ask, current_thread, offer, session, Ends, Tally, REPORTS};
use served::{serve, HELD};
use threads::{controller_spent, cpu_ticks, rss_mib, Cores, Counters, Spent, GIVEN};

/// Deciders allocate lists that streams free, so rates depend on the allocator.
/// Where enabled, `shipped::stands` enforces the binary's settings and allocator.
/// Apple uses allocator defaults without a background thread. Its rows aren't representative.
#[cfg(all(
    not(target_env = "msvc"),
    not(target_env = "musl"),
    not(target_vendor = "apple")
))]
#[path = "decide_stream/shipped.rs"]
mod shipped;

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[path = "decide_stream/kernel.rs"]
mod kernel;

#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
mod kernel {
    pub(super) fn given() -> Vec<usize> {
        Vec::new()
    }

    pub(super) fn pin(_: i32, _: usize) -> bool {
        false
    }

    pub(super) enum Counter {}

    impl Counter {
        pub(super) fn open(_: i32, _: u64) -> Option<Self> {
            None
        }

        pub(super) fn count(&self) -> Option<u64> {
            match *self {}
        }
    }
}

/// Synthetic workers don't answer the monitor, so its snapshot lacks the fixed bands.
/// Leases can shift the pool. Skip wire rows but keep allocator counts.
const READS_LOADS: bool = false;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fleet {
    /// Every model shares the members. With the intended bands at 8 and 64 members,
    /// deciders book on the same least-loaded member.
    Shared,
    /// Each model has its own fleet of `members` workers, isolating bookings by decider.
    Own,
}

impl Fleet {
    fn name(self) -> &'static str {
        match self {
            Self::Shared => "shared",
            Self::Own => "own",
        }
    }
}

fn each(count: u64, decisions: u64) -> String {
    let hundredths = (count * 100).checked_div(decisions).unwrap_or(0);
    format!("{}.{:02}", hundredths / 100, hundredths % 100)
}

/// Count modes use `members` workers per role. Wire rows use `Single`.
/// Lease descriptions assume a build that issues leases. Only `Call` requires one
/// to ask for decode. See `clients::Ends::over` for how limits settle.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Road {
    Single,
    /// Enter at prefill. One answer names both workers under two leases with one ID.
    Pair,
    /// Like [`Self::Pair`], but the answer names the decode and issues only prefill.
    /// End the lease without dispatch or a decode call.
    Later,
    /// Subtract [`Self::Later`] to isolate prefill dispatch at the store and the decode
    /// exchange under the pair's lease. Both exchanges together count as one decision.
    Call,
    /// Score token block hashes by overlap with the controller's tree of sent prefixes.
    Hashed,
    /// Like [`Self::Hashed`] with 64-byte text windows.
    HashedText,
    /// Charge body tokens at admission and reconcile against worker counts on completion.
    Limited,
    /// Charge the pair at prefill under [`Self::Limited`]. Decode reconciles the charge.
    PairLimited,
    /// Enter at encode with one item, using least load on all sides as in `encode_least_load`.
    /// The answer names the item's encoder alongside the pair and leases of [`Self::Pair`].
    Encode,
    /// Charge [`Self::Encode`] like [`Self::PairLimited`].
    EncodeLimited,
    /// Like [`Self::Hashed`] with a per-worker load limit counting tokens from dispatch
    /// until successful completion.
    SentTokens,
    /// Like [`Self::SentTokens`], counting prompt tokens minus what the worker holds per
    /// the lease's pick record. Subtract the baseline to isolate this cost from filing to end.
    SentUncached,
}

impl Road {
    fn pair(self) -> bool {
        matches!(
            self,
            Self::Pair
                | Self::Later
                | Self::Call
                | Self::PairLimited
                | Self::Encode
                | Self::EncodeLimited
        )
    }

    fn encodes(self) -> bool {
        matches!(self, Self::Encode | Self::EncodeLimited)
    }

    fn hashed(self) -> bool {
        matches!(self, Self::Hashed | Self::HashedText) || self.sent().is_some()
    }

    fn sent(self) -> Option<&'static str> {
        match self {
            Self::SentTokens => Some("sent.tokens"),
            Self::SentUncached => Some("sent.uncached_tokens"),
            _ => None,
        }
    }

    fn limited(self) -> bool {
        matches!(
            self,
            Self::Limited | Self::PairLimited | Self::EncodeLimited
        )
    }

    fn later(self) -> bool {
        matches!(self, Self::Later | Self::Call)
    }
}

#[derive(Clone, Copy)]
struct Shape {
    members: u32,
    deciders: usize,
    models: u32,
    fleet: Fleet,
    streams: u32,
    in_flight: u32,
    /// The controller's runtime threads.
    threads: usize,
    /// Decisions per second per stream. Zero selects fixed concurrency (`in_flight`).
    offered: u64,
    /// Warmup and measured decisions per stream.
    warm: u64,
    measured: u64,
    counted: bool,
    /// Gateway rows report via the session. Others handle any lease at the store (see `Ends`).
    frames: bool,
    pinned: bool,
    cycles: bool,
    road: Road,
}

fn model(index: u32) -> String {
    format!("model-{index}")
}

/// What a wire row measured, over all its streams.
struct Row {
    /// Every measured round trip, sorted.
    nanos: Vec<u64>,
    busy: u64,
    per_second: u64,
    /// Process CPU includes both clients and controller.
    cpu_millis_per_million: Option<u64>,
    /// The process's user and system ticks over the row.
    ticks: Option<(u64, u64)>,
    /// Thread classes include deciders, controller runtime and gateway (clients plus session).
    deciders: Option<Spent>,
    runtime: Option<Spent>,
    gateway: Option<Spent>,
    cores: Option<String>,
    /// Decider user-space cycles and instructions.
    counted: Option<(u64, u64)>,
    /// The row's decisions, warm and measured, over all its streams.
    decisions: u64,
    rss_mib: Option<u64>,
    calls: u64,
    late: u64,
    local: u64,
    overtaken: u64,
    ties: [u64; 4],
    short: u64,
    /// The leases the streams' measured picks carried.
    leases: u64,
    frames: u64,
}

fn wire(shape: Shape) -> Row {
    // Counting even warmup bounds all leases, including those awaiting session frames.
    let decisions = u64::from(shape.streams) * (shape.warm + shape.measured);
    assert!(
        decisions < u64::from(HELD),
        "a row of {decisions} decisions reaches the {HELD} requests beneath a member's band"
    );
    let served = serve(shape);
    let addr = served.addr;
    let cores = if shape.pinned { Cores::of(shape) } else { None };
    let (reports, session) = session(addr, cores.as_ref().map(|cores| cores.session));
    let ends = if shape.frames {
        Ends::Session {
            reports: reports.clone(),
            held: Vec::with_capacity(REPORTS),
        }
    } else {
        Ends::Door(Arc::clone(&served.store), None)
    };
    if let Some(cores) = &cores {
        cores.controller();
    }
    let counters = if shape.cycles { Counters::open() } else { None };
    let before = (cpu_ticks(), controller_spent());
    let streams: Vec<_> = (0..shape.streams)
        .zip(0..)
        .map(|(index, place)| {
            let mut ends = ends.clone();
            let core = cores
                .as_ref()
                .and_then(|cores| cores.clients.get(place).copied());
            thread::Builder::new()
                .name(format!("client-{index}"))
                .spawn(move || {
                    if let Some(core) = core {
                        assert!(kernel::pin(0, core), "a client sits on core {core}");
                    }
                    let tally = current_thread().block_on(async move {
                        if shape.offered == 0 {
                            ask(addr, shape, &mut ends).await
                        } else {
                            offer(addr, shape, &mut ends).await
                        }
                    });
                    (tally, Spent::of("thread-self"))
                })
                .expect("a client's thread")
        })
        .collect();
    let (tallies, mut gateway): (Vec<Tally>, Vec<Option<Spent>>) = streams
        .into_iter()
        .map(|stream| stream.join().expect("a client's thread ends cleanly"))
        .unzip();
    // Keep a sender until all streams finish. After the grace period a disconnected gateway
    // loses its streams and leases. Drain the session before sampling CPU to include every frame.
    drop(ends);
    drop(reports);
    let (frames, told) = session.join().expect("the session's thread ends cleanly");
    gateway.push(told);
    let ticks = cpu_ticks().zip(before.0).map(|(after, before)| {
        (
            after.0.saturating_sub(before.0),
            after.1.saturating_sub(before.1),
        )
    });
    let controller = controller_spent()
        .zip(before.1)
        .map(|(after, before)| (after.0.since(before.0), after.1.since(before.1)));
    let counted = counters.and_then(|counters| counters.read());
    let rss_mib = rss_mib();
    served.stop();

    let mut row = Row {
        nanos: Vec::new(),
        busy: 0,
        per_second: 0,
        cpu_millis_per_million: ticks
            .and_then(|(user, system)| ((user + system) * 10 * 1_000_000).checked_div(decisions)),
        ticks,
        deciders: controller.map(|(deciders, _)| deciders),
        runtime: controller.map(|(_, runtime)| runtime),
        gateway: gateway
            .into_iter()
            .try_fold(Spent::default(), |sum, spent| Some(sum.with(spent?))),
        cores: cores.as_ref().map(Cores::print),
        counted,
        decisions,
        rss_mib,
        calls: 0,
        late: 0,
        local: 0,
        overtaken: 0,
        ties: [0; 4],
        short: 0,
        leases: 0,
        frames,
    };
    // Use the earliest measured receipt through the last stream's finish. Summing
    // individual rates hides idle time when streams finish at different times.
    let opened = tallies.iter().map(|tally| tally.opened).min();
    let closed = tallies.iter().map(|tally| tally.closed).max();
    let shared = opened
        .zip(closed)
        .map_or(Duration::ZERO, |(opened, closed)| {
            closed.saturating_duration_since(opened)
        });
    let shared = u64::try_from(shared.as_nanos()).expect("an interval under centuries");
    let answered: u64 = tallies.iter().map(|tally| tally.answered).sum();
    row.per_second = (answered * 1_000_000_000).checked_div(shared).unwrap_or(0);
    for tally in tallies {
        row.busy += tally.busy;
        row.calls += tally.calls;
        row.late += tally.late;
        row.local += tally.local;
        row.overtaken += tally.overtaken;
        for (sum, count) in row.ties.iter_mut().zip(tally.ties) {
            *sum += count;
        }
        row.short += tally.short;
        row.leases += tally.leases;
        row.nanos.extend(tally.nanos);
    }
    // Mixing leased and unleased picks would represent neither build.
    let picks: u64 = row.ties.iter().sum();
    assert!(
        row.leases == 0 || row.leases == picks,
        "{} of the row's {picks} measured picks carried a lease",
        row.leases
    );
    // Multiple tie patterns mean the pool moved. Leases or dispatch credits could
    // then make builds measure different pools.
    assert!(
        row.ties.iter().filter(|count| **count > 0).count() <= 1,
        "the row's pool moved: its decisions' three best rows scored {}",
        ties(row.ties)
    );
    // A missing trace looks like no tie. Fleets under three members lack a third score.
    assert!(
        row.short == 0 || shape.members < 3,
        "{} of the row's {picks} measured picks traced under three rows",
        row.short
    );
    row.nanos.sort_unstable();
    row
}

impl Row {
    fn clean(&self) -> bool {
        self.busy == 0 && self.overtaken == 0
    }
}

/// Run the one-decider baseline before each fleet size's eight-decider comparisons.
const RATE: [(u32, usize, Fleet); 7] = [
    (8, 1, Fleet::Shared),
    (64, 1, Fleet::Shared),
    (512, 1, Fleet::Shared),
    (8, 8, Fleet::Shared),
    (64, 8, Fleet::Shared),
    (64, 8, Fleet::Own),
    (512, 8, Fleet::Shared),
];
const TOLD: [(u32, usize, Fleet); 3] = [
    (64, 1, Fleet::Shared),
    (64, 8, Fleet::Shared),
    (64, 8, Fleet::Own),
];

impl Shape {
    /// Use as many streams and runtime threads as deciders in the eight-decider rows.
    /// Read their rate as decider throughput only above the one-decider baseline.
    /// Otherwise it measures the feed.
    fn bar(
        members: u32,
        deciders: usize,
        fleet: Fleet,
        frames: bool,
        warm: u64,
        measured: u64,
    ) -> Self {
        let (models, streams, threads) = if deciders == 1 { (1, 4, 2) } else { (64, 8, 8) };
        Self {
            members,
            deciders,
            models,
            fleet,
            streams,
            in_flight: 128 / streams,
            threads,
            offered: 0,
            warm,
            measured,
            counted: false,
            frames,
            pinned: true,
            cycles: false,
            road: Road::Single,
        }
    }
}

/// Rate or gateway passes, each with a fresh controller.
struct Cell {
    /// Lower median rate among clean passes, or among all passes if none are clean.
    middle: Row,
    /// Number of clean passes. The rate range uses the same selection as `middle`.
    clean: usize,
    least: u64,
    most: u64,
    /// User cycles and instructions per decision from the separate one-decider pass.
    counted: Option<(u64, u64)>,
}

/// Count one decider in a separate pass. Counters cost time at each context
/// switch, so exclude that pass from rates.
fn cell(shape: Shape, passes: usize) -> Cell {
    let mut rows: Vec<Row> = (0..passes.max(1)).map(|_| wire(shape)).collect();
    let clean = rows.iter().filter(|row| row.clean()).count();
    if clean > 0 {
        rows.retain(Row::clean);
    }
    rows.sort_unstable_by_key(|row| row.per_second);
    let least = rows.first().map_or(0, |row| row.per_second);
    let most = rows.last().map_or(0, |row| row.per_second);
    let middle = rows.len().saturating_sub(1) / 2;
    let middle = rows.into_iter().nth(middle).expect("a cell runs a pass");
    let counted = (shape.deciders == 1)
        .then(|| {
            wire(Shape {
                cycles: true,
                ..shape
            })
        })
        .and_then(|row| {
            let (cycles, instructions) = row.counted?;
            cycles
                .checked_div(row.decisions)
                .zip(instructions.checked_div(row.decisions))
        });
    Cell {
        middle,
        clean,
        least,
        most,
        counted,
    }
}

/// Nearest-rank latency in microseconds to one decimal place.
fn percentile(sorted: &[u64], numerator: usize, denominator: usize) -> String {
    let rank = (sorted.len() * numerator).div_ceil(denominator);
    micros(sorted.get(rank.saturating_sub(1)).copied().unwrap_or(0))
}

fn micros(nanos: u64) -> String {
    format!("{}.{}", nanos / 1_000, nanos % 1_000 / 100)
}

fn seconds(millis: u64) -> String {
    format!("{}.{:02}", millis / 1_000, millis % 1_000 / 10)
}

fn read<T>(reading: Option<T>, print: impl FnOnce(T) -> String) -> String {
    reading.map_or_else(|| "n/a".to_owned(), print)
}

fn ties(counts: [u64; 4]) -> String {
    let [apart, one_then_two, two_then_one, alike] = counts;
    format!("{apart}/{one_then_two}/{two_then_one}/{alike}")
}

const COUNT_CELL: &str = "a count cell is --count <mode> --members <n> --decisions <n>, or \
     DECIDE_STREAM_COUNT=<mode>:<members>:<decisions>, of one member or more and of one decision \
     or more that, with the warmup, stay under the held requests";

/// Decisions a count cell takes before it counts.
const COUNT_WARM: u64 = 2_000;

const COUNT_MODES: &str = "a count row's mode is stream, pair, later, call, hashed, hashed-text, \
     limited, pair-limited, encode, encode-limited, sent-tokens or sent-uncached";

/// Count allocator calls process-wide, including the client. One request at a time
/// keeps wakeups comparable across fleet sizes. For instructions, divide the difference
/// in `perf stat -e instructions:u` counts by the difference in decisions across two
/// run lengths. Single-run totals can vary by millions of instructions.
fn count(cell: CountCell, out: &mut impl Write) -> io::Result<()> {
    let CountCell {
        mode,
        members,
        decisions,
    } = cell;
    let road = match mode.as_str() {
        "stream" => Road::Single,
        "pair" => Road::Pair,
        "later" => Road::Later,
        "call" => Road::Call,
        "hashed" => Road::Hashed,
        "hashed-text" => Road::HashedText,
        "limited" => Road::Limited,
        "pair-limited" => Road::PairLimited,
        "encode" => Road::Encode,
        "encode-limited" => Road::EncodeLimited,
        "sent-tokens" => Road::SentTokens,
        "sent-uncached" => Road::SentUncached,
        _ => return Err(io::Error::new(io::ErrorKind::InvalidInput, COUNT_MODES)),
    };
    let shape = Shape {
        members,
        deciders: 1,
        models: 1,
        fleet: Fleet::Shared,
        streams: 1,
        in_flight: 1,
        threads: 2,
        offered: 0,
        warm: COUNT_WARM,
        measured: decisions,
        counted: true,
        frames: false,
        pinned: false,
        cycles: false,
        road,
    };
    let row = wire(shape);
    if row.busy > 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "{} asks were answered busy: a count cell counts decisions alone",
                row.busy
            ),
        ));
    }
    let calls = row.calls;
    writeln!(
        out,
        "policy_decide_stream/count/{mode}/{members} decisions={decisions} allocator_calls={calls} calls_per_decision={}.{:02} busy=0 allocations_per_decision={:.4}",
        calls / decisions,
        calls % decisions * 100 / decisions,
        calls as f64 / decisions as f64,
    )
}

/// One allocator count cell: the road's mode, the fleet and the decisions counted.
struct CountCell {
    mode: String,
    members: u32,
    decisions: u64,
}

impl CountCell {
    /// From `<mode>:<members>:<decisions>`, three fields and no more.
    fn stated(cell: &str) -> io::Result<Self> {
        let fields: Vec<&str> = cell.split(':').collect();
        let [mode, members, decisions] = fields[..] else {
            return Err(count_cell_refused());
        };
        Self::of(mode.to_owned(), members, decisions)
    }

    /// A cell of at least one member and one decision, whose warmup and decisions stay
    /// beneath the requests a member holds (`wire` asserts the same bound).
    fn of(mode: String, members: &str, decisions: &str) -> io::Result<Self> {
        let members = members
            .parse()
            .ok()
            .filter(|&members: &u32| members > 0)
            .ok_or_else(count_cell_refused)?;
        let decisions = decisions
            .parse()
            .ok()
            .filter(|&decisions: &u64| decisions > 0 && decisions < u64::from(HELD) - COUNT_WARM)
            .ok_or_else(count_cell_refused)?;
        Ok(Self {
            mode,
            members,
            decisions,
        })
    }
}

fn count_cell_refused() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, COUNT_CELL)
}

/// Whether the run is quick, and the count cell it asks: from its switches, all three or
/// none, else from `DECIDE_STREAM_COUNT`. Cargo passes `--bench` for benchmarks and
/// neither flag when testing all targets.
///
/// A count switch written `--name=value` is refused, not skipped as unknown.
fn asked() -> io::Result<(bool, Option<CountCell>)> {
    let (mut bench, mut test) = (false, false);
    let (mut mode, mut members, mut decisions) = (None, None, None);
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        let value = match arg.as_str() {
            "--bench" => {
                bench = true;
                continue;
            }
            "--test" => {
                test = true;
                continue;
            }
            "--count" => &mut mode,
            "--members" => &mut members,
            "--decisions" => &mut decisions,
            joined
                if ["--count=", "--members=", "--decisions="]
                    .iter()
                    .any(|switch| joined.starts_with(switch)) =>
            {
                return Err(count_cell_refused());
            }
            _ => continue,
        };
        *value = Some(args.next().ok_or_else(count_cell_refused)?);
    }
    let cell = match (mode, members, decisions) {
        (None, None, None) => env::var("DECIDE_STREAM_COUNT")
            .ok()
            .map(|cell| CountCell::stated(&cell))
            .transpose()?,
        (Some(mode), Some(members), Some(decisions)) => {
            Some(CountCell::of(mode, &members, &decisions)?)
        }
        _ => return Err(count_cell_refused()),
    };
    Ok((test || !bench, cell))
}

/// For eight deciders, compare rate and CPU per decision with one at the same member count.
/// Thread classes report user+system microseconds and voluntary switches per decision.
fn bar(
    out: &mut impl Write,
    kind: &str,
    shape: Shape,
    passes: usize,
    cell: &Cell,
    ones: &[(u32, u64, Option<u64>)],
) -> io::Result<()> {
    let row = &cell.middle;
    let own = if shape.fleet == Fleet::Own {
        "/own"
    } else {
        ""
    };
    let part = |ticks: Option<u64>| read(ticks, |ticks| each(ticks * 10_000, row.decisions));
    let class = |spent: Option<Spent>| read(spent, |spent| spent.apart(row.decisions));
    let asked = |spent: Option<Spent>| read(spent, |spent| each(spent.asked, row.decisions));
    write!(
        out,
        "policy_decide_stream/{kind}/{}/{}{own} models={} fleet={} streams={} in_flight={} threads={} cores={} passes={}/{passes} decisions={} per_s={} least_per_s={} most_per_s={} p50_us={} p99_us={} busy={} cpu_s_per_million={} user_us={} system_us={} deciders_us={} runtime_us={} clients_us={} switches={}/{}/{} rss_mib={} overtaken={} ties={} leases={}",
        shape.members,
        shape.deciders,
        shape.models,
        shape.fleet.name(),
        shape.streams,
        shape.in_flight,
        shape.threads,
        row.cores.as_deref().unwrap_or("none"),
        cell.clean,
        row.nanos.len(),
        row.per_second,
        cell.least,
        cell.most,
        percentile(&row.nanos, 1, 2),
        percentile(&row.nanos, 99, 100),
        row.busy,
        read(row.cpu_millis_per_million, seconds),
        part(row.ticks.map(|(user, _)| user)),
        part(row.ticks.map(|(_, system)| system)),
        class(row.deciders),
        class(row.runtime),
        class(row.gateway),
        asked(row.deciders),
        asked(row.runtime),
        asked(row.gateway),
        read(row.rss_mib, |mib| mib.to_string()),
        row.overtaken,
        ties(row.ties),
        row.leases,
    )?;
    if shape.frames {
        write!(out, " frames={}", row.frames)?;
    }
    if shape.deciders == 1 {
        writeln!(
            out,
            " decider_cycles={} decider_instructions={}",
            read(cell.counted, |(cycles, _)| cycles.to_string()),
            read(cell.counted, |(_, instructions)| instructions.to_string()),
        )?;
    } else {
        let one = ones
            .iter()
            .find(|(members, _, _)| *members == shape.members);
        writeln!(
            out,
            " rate_over_one={} cpu_over_one={}",
            read(one, |(_, rate, _)| each(row.per_second, *rate)),
            read(
                one.and_then(|(_, _, cpu)| cpu.zip(row.cpu_millis_per_million)),
                |(one, eight)| each(eight, one)
            ),
        )?;
    }
    out.flush()
}

fn main() -> io::Result<()> {
    #[cfg(all(
        not(target_env = "msvc"),
        not(target_env = "musl"),
        not(target_vendor = "apple")
    ))]
    shipped::stands()?;
    // Without a subscriber, transport spans take a log path absent in the binary.
    tracing::subscriber::set_global_default(tracing::subscriber::NoSubscriber::default())
        .expect("no subscriber stands before the bench's");
    let (quick, count_cell) = asked()?;
    if !quick {
        GIVEN.get_or_init(kernel::given);
    }
    let mut out = io::stdout().lock();
    if let Some(cell) = count_cell {
        return count(cell, &mut out);
    }
    let rows = env::var("DECIDE_STREAM_ROWS").unwrap_or_default();
    let (warm, measured) = if quick {
        (200, 2_000)
    } else {
        (20_000, 200_000)
    };
    let all = rows.is_empty();
    if quick && all {
        // Exercise short traces and modes absent from wire rows.
        let cells = [
            "stream:1:200",
            "stream:2:200",
            "pair:2:200",
            "later:2:200",
            "call:2:200",
            "hashed:2:200",
            "hashed-text:2:200",
            "limited:2:200",
            "pair-limited:2:200",
            "encode:2:200",
            "encode-limited:2:200",
            "sent-tokens:2:200",
            "sent-uncached:2:200",
        ];
        for cell in cells {
            count(CountCell::stated(cell)?, &mut out)?;
        }
    }
    if !READS_LOADS {
        let kinds = ["round_trip", "offered", "rate", "gateway"];
        for kind in kinds.into_iter().filter(|kind| all || rows == *kind) {
            writeln!(
                out,
                "policy_decide_stream/{kind} not run: a served decision reads no report of the bench's yet"
            )?;
        }
        return Ok(());
    }
    if all || rows == "round_trip" {
        for in_flight in [1, 8, 64] {
            let row = wire(Shape {
                members: 64,
                deciders: 2,
                models: 1,
                fleet: Fleet::Shared,
                streams: 1,
                in_flight,
                threads: 2,
                offered: 0,
                warm,
                measured,
                counted: false,
                frames: false,
                pinned: false,
                cycles: false,
                road: Road::Single,
            });
            writeln!(
                out,
                "policy_decide_stream/round_trip/{in_flight} members=64 deciders=2 decisions={} p50_us={} p99_us={} p999_us={} max_us={} per_s={} busy={} cpu_s_per_million={} rss_mib={} overtaken={} ties={} leases={}",
                row.nanos.len(),
                percentile(&row.nanos, 1, 2),
                percentile(&row.nanos, 99, 100),
                percentile(&row.nanos, 999, 1_000),
                percentile(&row.nanos, 1, 1),
                row.per_second,
                row.busy,
                read(row.cpu_millis_per_million, seconds),
                read(row.rss_mib, |mib| mib.to_string()),
                row.overtaken,
                ties(row.ties),
                row.leases,
            )?;
            out.flush()?;
        }
    }
    if all || rows == "offered" {
        // One model puts the full load on one decider. Compare one stream with the
        // rate rows' four-way split.
        for (offered, streams) in [(45_000, 1), (100_000, 1), (45_000, 4), (100_000, 4)] {
            let row = wire(Shape {
                members: 64,
                deciders: 2,
                models: 1,
                fleet: Fleet::Shared,
                streams,
                in_flight: 0,
                threads: 2,
                offered: offered / u64::from(streams),
                warm: warm / u64::from(streams),
                measured: measured / u64::from(streams),
                counted: false,
                frames: false,
                pinned: false,
                cycles: false,
                road: Road::Single,
            });
            writeln!(
                out,
                "policy_decide_stream/offered/{offered}/{streams} members=64 deciders=2 decisions={} p50_us={} p99_us={} p999_us={} max_us={} per_s={} busy={} local={} late={} rss_mib={} ties={} leases={}",
                row.nanos.len(),
                percentile(&row.nanos, 1, 2),
                percentile(&row.nanos, 99, 100),
                percentile(&row.nanos, 999, 1_000),
                percentile(&row.nanos, 1, 1),
                row.per_second,
                row.busy,
                row.local,
                row.late,
                read(row.rss_mib, |mib| mib.to_string()),
                ties(row.ties),
                row.leases,
            )?;
            out.flush()?;
        }
    }
    let passes = env::var("DECIDE_STREAM_PASSES")
        .ok()
        .and_then(|passes| passes.parse().ok())
        .unwrap_or(1);
    for (kind, frames, cells) in [("rate", false, &RATE[..]), ("gateway", true, &TOLD[..])] {
        if !all && rows != kind {
            continue;
        }
        let mut ones = Vec::new();
        for &(members, deciders, fleet) in cells {
            let shape = Shape::bar(members, deciders, fleet, frames, warm, measured);
            let cell = cell(shape, passes);
            bar(&mut out, kind, shape, passes, &cell, &ones)?;
            if deciders == 1 {
                let row = &cell.middle;
                ones.push((members, row.per_second, row.cpu_millis_per_million));
            }
        }
    }
    Ok(())
}
