//! Thread placement and CPU accounting. In process and thread `stat`, count fields
//! after the command's final `)` with state as field 1, user ticks as 12 and system ticks as 13.

use std::{fs, sync::OnceLock};

use super::{each, kernel, Shape};

/// Thread names must match those used for pinning and accounting.
pub(super) const RUNTIME: &str = "runtime";
const SERVING: &str = "controller";
pub(super) const SESSION: &str = "session";
/// Read affinity once at startup for measured runs. Tests leave it unset and pin no threads.
pub(super) static GIVEN: OnceLock<Vec<usize>> = OnceLock::new();

/// Cumulative CPU nanoseconds, user and system ticks, and voluntary context switches.
#[derive(Clone, Copy, Default)]
pub(super) struct Spent {
    nanos: u64,
    user: u64,
    system: u64,
    pub(super) asked: u64,
}

impl Spent {
    /// Use `thread-self` for the caller. Unavailable readings give `None`.
    pub(super) fn of(task: &str) -> Option<Self> {
        let read = |file: &str| fs::read_to_string(format!("/proc/{task}/{file}")).ok();
        let nanos = read("schedstat")?.split_whitespace().next()?.parse().ok()?;
        let stat = read("stat")?;
        let (_, fields) = stat.rsplit_once(')')?;
        let mut times = fields.split_whitespace().skip(11).map(str::parse::<u64>);
        let (Some(Ok(user)), Some(Ok(system))) = (times.next(), times.next()) else {
            return None;
        };
        let asked = read("status")?
            .lines()
            .find_map(|line| line.strip_prefix("voluntary_ctxt_switches:"))
            .and_then(|count| count.trim().parse().ok())?;
        Some(Self {
            nanos,
            user,
            system,
            asked,
        })
    }

    pub(super) fn with(self, other: Self) -> Self {
        Self {
            nanos: self.nanos + other.nanos,
            user: self.user + other.user,
            system: self.system + other.system,
            asked: self.asked + other.asked,
        }
    }

    pub(super) fn since(self, earlier: Self) -> Self {
        Self {
            nanos: self.nanos.saturating_sub(earlier.nanos),
            user: self.user.saturating_sub(earlier.user),
            system: self.system.saturating_sub(earlier.system),
            asked: self.asked.saturating_sub(earlier.asked),
        }
    }

    /// Split CPU microseconds per decision by the user and system tick ratio.
    /// With zero total ticks the split is unavailable.
    pub(super) fn apart(self, decisions: u64) -> String {
        let micros = self.nanos / 1_000;
        match (micros * self.user).checked_div(self.user + self.system) {
            Some(user) => format!(
                "{}+{}",
                each(user, decisions),
                each(micros.saturating_sub(user), decisions)
            ),
            None => "n/a".to_owned(),
        }
    }
}

/// Readable threads in ID order. An unreadable task directory yields an empty list.
fn threads() -> Vec<(i32, String)> {
    let Ok(tasks) = fs::read_dir("/proc/self/task") else {
        return Vec::new();
    };
    let mut threads: Vec<(i32, String)> = tasks
        .filter_map(|task| {
            let id = task.ok()?.file_name().to_str()?.parse().ok()?;
            let name = fs::read_to_string(format!("/proc/self/task/{id}/comm")).ok()?;
            Some((id, name.trim().to_owned()))
        })
        .collect();
    threads.sort_unstable();
    threads
}

/// Totals by name for deciders and runtime threads. An empty list or unreadable
/// counters for a selected thread give `None`.
pub(super) fn controller_spent() -> Option<(Spent, Spent)> {
    let (mut deciders, mut runtime) = (Spent::default(), Spent::default());
    let threads = threads();
    if threads.is_empty() {
        return None;
    }
    for (id, name) in threads {
        let class = if name.starts_with("decide-") {
            &mut deciders
        } else if name == RUNTIME {
            &mut runtime
        } else {
            continue;
        };
        *class = class.with(Spent::of(&format!("self/task/{id}"))?);
    }
    Some((deciders, runtime))
}

/// The cores a row's busy threads sit on, each alone.
pub(super) struct Cores {
    deciders: Vec<usize>,
    runtime: Vec<usize>,
    pub(super) clients: Vec<usize>,
    pub(super) session: usize,
    serving: usize,
    /// The allocator's background thread and the election's share one.
    rest: usize,
}

impl Cores {
    /// Allocate in affinity order, matching `print`. Skip pinning if affinity is unavailable
    /// or too few cores are available (10 for a one-decider bar, 27 for eight).
    pub(super) fn of(shape: Shape) -> Option<Self> {
        let mut cores = GIVEN.get()?.iter().copied();
        let mut take = |count: usize| {
            let taken: Vec<usize> = cores.by_ref().take(count).collect();
            (taken.len() == count).then_some(taken)
        };
        let deciders = take(shape.deciders)?;
        let runtime = take(shape.threads)?;
        let clients = take(usize::try_from(shape.streams).ok()?)?;
        let [session, serving, rest] = take(3)?.try_into().ok()?;
        Some(Self {
            deciders,
            runtime,
            clients,
            session,
            serving,
            rest,
        })
    }

    /// Match deciders by number and runtime threads by thread ID order. Missing deciders
    /// or runtime threads invalidate the run. When pinning, clients and the session
    /// pin themselves at startup.
    pub(super) fn controller(&self) {
        let mut runtime = self.runtime.iter();
        let (mut deciders, mut workers) = (0, 0);
        for (id, name) in threads() {
            let core = if let Some(number) = name.strip_prefix("decide-") {
                deciders += 1;
                number
                    .parse::<usize>()
                    .ok()
                    .and_then(|number| self.deciders.get(number))
            } else if name == RUNTIME {
                runtime.next().inspect(|_| workers += 1)
            } else if name == SERVING {
                Some(&self.serving)
            } else if name == "election" || name.starts_with("jemalloc") {
                Some(&self.rest)
            } else {
                None
            };
            if let Some(core) = core {
                assert!(kernel::pin(id, *core), "{name} sits on core {core}");
            }
        }
        assert_eq!(
            (deciders, workers),
            (self.deciders.len(), self.runtime.len()),
            "every decider and every runtime thread of the row is pinned"
        );
    }

    pub(super) fn print(&self) -> String {
        [
            runs(&self.deciders),
            runs(&self.runtime),
            runs(&self.clients),
            self.session.to_string(),
            self.serving.to_string(),
            self.rest.to_string(),
        ]
        .join("/")
    }
}

fn runs(cores: &[usize]) -> String {
    let mut runs = Vec::new();
    let mut cores = cores.iter().copied().peekable();
    while let Some(first) = cores.next() {
        let mut last = first;
        while let Some(next) = cores.next_if_eq(&(last + 1)) {
            last = next;
        }
        runs.push(if last == first {
            first.to_string()
        } else {
            format!("{first}-{last}")
        });
    }
    runs.join(",")
}

/// The cycles and the instructions of one thread of a row, in user space.
pub(super) struct Counters {
    cycles: kernel::Counter,
    instructions: kernel::Counter,
}

impl Counters {
    /// Start counting on the first decider if the kernel provides and permits both counters.
    pub(super) fn open() -> Option<Self> {
        let (decider, _) = threads().into_iter().find(|(_, name)| name == "decide-0")?;
        Self::over(decider)
    }

    /// Thread zero means the caller.
    fn over(thread: i32) -> Option<Self> {
        Some(Self {
            cycles: kernel::Counter::open(thread, 0)?,
            instructions: kernel::Counter::open(thread, 1)?,
        })
    }

    pub(super) fn read(&self) -> Option<(u64, u64)> {
        self.cycles.count().zip(self.instructions.count())
    }
}

/// Process user and system ticks, assumed to be 10 ms each. Unreadable data gives `None`.
pub(super) fn cpu_ticks() -> Option<(u64, u64)> {
    let stat = fs::read_to_string("/proc/self/stat").ok()?;
    let (_, fields) = stat.rsplit_once(')')?;
    let mut times = fields.split_whitespace().skip(11).map(str::parse::<u64>);
    let (Some(Ok(user)), Some(Ok(system))) = (times.next(), times.next()) else {
        return None;
    };
    Some((user, system))
}

pub(super) fn rss_mib() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    status
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:"))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|kib| kib.parse::<u64>().ok())
        .map(|kib| kib / 1_024)
}
