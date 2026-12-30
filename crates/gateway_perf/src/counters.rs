use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::OnceLock,
    thread,
    time::{Duration, Instant},
};

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{bed::Bed, http, loadavg, now_seconds};

fn clk_tck() -> f64 {
    static TCK: OnceLock<f64> = OnceLock::new();
    *TCK.get_or_init(|| {
        Command::new("getconf")
            .arg("CLK_TCK")
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.trim().parse::<f64>().ok())
            .filter(|v| *v > 0.0)
            .unwrap_or(100.0)
    })
}

const PROC: &str = "/proc";

fn proc_cpu_seconds(proc: &Path, pid: u32) -> Result<f64> {
    let text = fs::read_to_string(proc.join(pid.to_string()).join("stat"))?;
    cpu_seconds_of_stat(&text, clk_tck())
}

fn cpu_seconds_of_stat(text: &str, tck: f64) -> Result<f64> {
    // The command name sits in parentheses and may hold spaces: the fields are read
    // after the last ')'.
    let rest = &text[text
        .rfind(')')
        .ok_or_else(|| anyhow!("no comm in the stat line"))?
        + 2..];
    let fields: Vec<&str> = rest.split_whitespace().collect();
    let utime: f64 = fields
        .get(11)
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| anyhow!("no utime"))?;
    let stime: f64 = fields
        .get(12)
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| anyhow!("no stime"))?;
    Ok((utime + stime) / tck)
}

fn proc_status(proc: &Path, pid: u32) -> Result<BTreeMap<String, u64>> {
    let text = fs::read_to_string(proc.join(pid.to_string()).join("status"))?;
    Ok(status_fields(&text))
}

fn status_fields(text: &str) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    for line in text.lines() {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if matches!(name, "VmRSS" | "VmHWM" | "RssAnon" | "RssFile" | "Threads") {
            if let Some(v) = value.split_whitespace().next().and_then(|v| v.parse().ok()) {
                out.insert(name.to_string(), v);
            }
        }
    }
    out
}

pub const GAUGES: [&str; 3] = [
    "smg_allocator_allocated_bytes",
    "smg_allocator_resident_bytes",
    "smg_allocator_active_bytes",
];

pub fn metrics_gauges(text: &str) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    for line in text.lines() {
        for name in GAUGES {
            if line.starts_with(&format!("{name} ")) || line.starts_with(&format!("{name}{{")) {
                if let Some(value) = line.rsplit(' ').next().and_then(|v| v.parse().ok()) {
                    out.insert(name.to_string(), value);
                }
            }
        }
    }
    out
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Snapshot {
    pub t: f64,
    pub cpu_s: f64,
    pub status: BTreeMap<String, u64>,
    pub gauges: BTreeMap<String, f64>,
    pub loadavg: f64,
}

/// The scrape, the first allocating work after an idle second, starts the allocator's purge, which
/// steps the anonymous set down for up to half a second.
pub const STATUS_SETTLE: Duration = Duration::from_secs(1);

pub fn snapshot(bed: &Bed) -> Result<Snapshot> {
    snapshot_with(Path::new(PROC), bed, || ())
}

pub fn settled_snapshot(bed: &Bed) -> Result<Snapshot> {
    settled_snapshot_with(bed, thread::sleep)
}

pub(crate) fn settled_snapshot_with(bed: &Bed, wait: impl FnOnce(Duration)) -> Result<Snapshot> {
    snapshot_with(Path::new(PROC), bed, || wait(STATUS_SETTLE))
}

/// Order: the scrape, the clock and the CPU time, `settle`, the memory.
fn snapshot_with(proc: &Path, bed: &Bed, settle: impl FnOnce()) -> Result<Snapshot> {
    let pid = bed.pid()?;
    let gauges = http::get(bed.metrics_url()?, Duration::from_secs(10))
        .map(|text| metrics_gauges(&text))
        .unwrap_or_default();
    let t = now_seconds();
    let cpu_s = proc_cpu_seconds(proc, pid)?;
    settle();
    Ok(Snapshot {
        t,
        cpu_s,
        status: proc_status(proc, pid)?,
        gauges,
        loadavg: loadavg(),
    })
}

pub const PERF_EVENTS: &str =
    "instructions,instructions:u,cycles,cycles:u,task-clock,context-switches";

pub fn perf_available() -> (bool, String) {
    let output = match Command::new("perf")
        .args(["stat", "-x,", "-e", "instructions:u", "--", "true"])
        .stdin(Stdio::null())
        .output()
    {
        Ok(output) => output,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return (false, "perf not installed".to_string())
        }
        Err(err) => return (false, format!("perf stat failed: {err}")),
    };
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    if !output.status.success() {
        return (
            false,
            format!(
                "perf stat exited with {}: {}",
                output.status.code().unwrap_or(-1),
                text.trim().chars().take(200).collect::<String>()
            ),
        );
    }
    for line in text.lines() {
        if line.contains("instructions") && !line.starts_with('#') {
            let value = line.split(',').next().unwrap_or_default();
            if value == "<not supported>" || value == "<not counted>" {
                return (false, format!("instructions {value}"));
            }
            return (true, "perf stat counts instructions".to_string());
        }
    }
    (false, "perf stat printed no instructions line".to_string())
}

pub struct PerfStat {
    child: Child,
    out: PathBuf,
}

impl PerfStat {
    pub fn start(pid: u32, out: &Path) -> Result<Self> {
        let child = Command::new("perf")
            .args([
                "stat",
                "-e",
                PERF_EVENTS,
                "-x,",
                "-p",
                &pid.to_string(),
                "-o",
            ])
            .arg(out)
            .env("DEBUGINFOD_URLS", "")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .context("starting perf stat")?;
        Ok(Self {
            child,
            out: out.to_path_buf(),
        })
    }

    pub fn stop(mut self) -> BTreeMap<String, f64> {
        let _ = Command::new("kill")
            .args(["-INT", &self.child.id().to_string()])
            .status();
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(50)),
                _ => {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    break;
                }
            }
        }
        parse_perf_csv(&fs::read_to_string(&self.out).unwrap_or_default())
    }
}

pub fn parse_perf_csv(text: &str) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split(',').collect();
        if fields.len() >= 3 && fields[0] != "<not counted>" && fields[0] != "<not supported>" {
            if let Ok(value) = fields[0].parse::<f64>() {
                out.insert(fields[2].to_string(), value);
            }
        }
    }
    out
}

const JEMALLOC_BEGIN: &str = "___ Begin jemalloc statistics ___";

const JEMALLOC_END: &str = "--- End jemalloc statistics ---";

struct ClassRow {
    size: u64,
    nmalloc: u64,
    nrequests: u64,
}

/// The text form is used because the JSON form carries no request count for a large size class; a
/// print without its end line or with rows not summing to the summary row reads low, so it is an
/// error.
pub fn parse_jemalloc(log: &str) -> Value {
    let Some((_, stats)) = log.rsplit_once(JEMALLOC_BEGIN) else {
        return json!({"error": "no jemalloc statistics in the gateway log"});
    };
    let Some((stats, _)) = stats.split_once(JEMALLOC_END) else {
        return json!({"error": "jemalloc statistics unreadable: the print has no end line"});
    };
    let (Some(small), Some(large)) = (class_rows(stats, "bins:"), class_rows(stats, "large:"))
    else {
        return json!({"error": "jemalloc statistics unreadable: no table of size classes"});
    };
    let requests = |rows: &[ClassRow]| rows.iter().map(|r| r.nrequests).sum::<u64>();
    let calls = |rows: &[ClassRow]| rows.iter().map(|r| r.nmalloc).sum::<u64>();
    let bytes = |rows: &[ClassRow]| rows.iter().map(|r| r.size * r.nrequests).sum::<u64>();
    let whole = |name: &str, rows: &[ClassRow]| {
        class_totals(stats, name) == Some((calls(rows), requests(rows)))
    };
    if !whole("small:", &small) || !whole("large:", &large) {
        return json!({
            "error": "jemalloc statistics unreadable: a table does not sum to its summary row"
        });
    }
    json!({
        "nrequests": requests(&small) + requests(&large),
        "small_nrequests": requests(&small),
        "large_nrequests": requests(&large),
        "nmalloc": calls(&small) + calls(&large),
        "bytes_requested": bytes(&small) + bytes(&large),
        "allocated": summary(stats, "Allocated: "),
        "resident": summary(stats, "resident: "),
    })
}

fn class_rows(stats: &str, name: &str) -> Option<Vec<ClassRow>> {
    let mut lines = stats.lines();
    let header: Vec<&str> = lines
        .by_ref()
        .map(|line| line.split_whitespace().collect::<Vec<_>>())
        .find(|cells| cells.first() == Some(&name) && cells.contains(&"size"))?;
    let column = |key: &str| header.iter().skip(1).position(|cell| *cell == key);
    let (size, nmalloc, nrequests) = (column("size")?, column("nmalloc")?, column("nrequests")?);
    let mut rows = Vec::new();
    for line in lines {
        let cells: Vec<&str> = line.split_whitespace().collect();
        if cells == ["---"] {
            continue;
        }
        let number = |k: usize| cells.get(k).and_then(|cell| cell.parse::<u64>().ok());
        let (Some(size), Some(nmalloc), Some(nrequests)) =
            (number(size), number(nmalloc), number(nrequests))
        else {
            break;
        };
        rows.push(ClassRow {
            size,
            nmalloc,
            nrequests,
        });
    }
    Some(rows)
}

fn class_totals(stats: &str, name: &str) -> Option<(u64, u64)> {
    let mut lines = stats
        .lines()
        .map(|line| line.split_whitespace().collect::<Vec<_>>());
    let header = lines
        .by_ref()
        .find(|cells| cells.first() == Some(&"allocated"))?;
    let row = lines.find(|cells| cells.first() == Some(&name))?;
    let number = |key: &str| {
        let column = header.iter().position(|cell| *cell == key)?;
        row.get(column + 1)?.parse::<u64>().ok()
    };
    Some((number("nmalloc")?, number("nrequests")?))
}

fn summary(stats: &str, key: &str) -> Value {
    stats
        .lines()
        .find(|line| line.starts_with("Allocated: "))
        .and_then(|line| line.split(key).nth(1))
        .and_then(|rest| rest.split(|c: char| !c.is_ascii_digit()).next())
        .and_then(|digits| digits.parse::<u64>().ok())
        .map_or(Value::Null, Value::from)
}

#[cfg(test)]
#[path = "../tests/unit/counters/tests.rs"]
mod tests;
