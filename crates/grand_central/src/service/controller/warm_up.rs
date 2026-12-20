//! Reads the executable's mapped segments into the page cache before election or readiness.

use std::{
    fs::File,
    io::{self, Read as _, Seek as _, SeekFrom},
    sync::{
        atomic::{AtomicBool, Ordering::Relaxed},
        Arc,
    },
    time::Duration,
};

use tokio::time::timeout;
use tracing::warn;

/// Matches the deployment readiness probe's initial delay (`deploy/helm/smg/values.yaml`).
pub(super) const BUDGET: Duration = Duration::from_secs(2);
const CHUNK: usize = 256 * 1024;

struct Cancel(Arc<AtomicBool>);
impl Drop for Cancel {
    fn drop(&mut self) {
        self.0.store(true, Relaxed);
    }
}

pub(super) async fn executable(controller_id: String) {
    let _ = run(controller_id, BUDGET, warm_executable).await;
}

pub(super) async fn run(
    controller_id: String,
    budget: Duration,
    work: impl FnOnce(&AtomicBool) -> io::Result<u64> + Send + 'static,
) -> Option<u64> {
    let stop = Arc::new(AtomicBool::new(false));
    let _cancel = Cancel(Arc::clone(&stop));
    let task = tokio::task::spawn_blocking(move || work(&stop));
    match timeout(budget, task).await {
        Ok(Ok(Ok(bytes))) => return Some(bytes),
        Err(_) => warn!(controller_id, ?budget, "warm-up timed out; reporting ready"),
        Ok(Ok(Err(error))) => warn!(controller_id, %error, "warm-up failed; reporting ready"),
        Ok(Err(error)) => warn!(controller_id, %error, "warm-up failed; reporting ready"),
    }
    None
}

fn warm_executable(stop: &AtomicBool) -> io::Result<u64> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::MetadataExt as _;
        let mut exe = File::open("/proc/self/exe")?;
        let m = exe.metadata()?;
        let (maj, min) = (rustix::fs::major(m.dev()), rustix::fs::minor(m.dev()));
        let (dev, ino) = (format!("{maj:02x}:{min:02x}"), m.ino().to_string());
        let maps = std::fs::read_to_string("/proc/self/maps")?;
        let ranges = maps.lines().filter_map(|l| parse_map_line(l, &dev, &ino));
        match read_ranges(&mut exe, ranges, stop)? {
            0 if !stop.load(Relaxed) => Err(io::Error::other("no mapped executable segments")),
            bytes => Ok(bytes),
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let mut exe = File::open(std::env::current_exe()?)?;
        read_ranges(&mut exe, [(0, exe.metadata()?.len())], stop)
    }
}

#[cfg(any(target_os = "linux", test))]
fn parse_map_line(line: &str, want_dev: &str, want_ino: &str) -> Option<(u64, u64)> {
    let mut c = line.split_whitespace();
    let (addrs, perms, off, dev, ino) = (c.next()?, c.next()?, c.next()?, c.next()?, c.next()?);
    let (s, e) = addrs.split_once('-')?;
    let hex = |v| u64::from_str_radix(v, 16).ok();
    let (s, e, off) = (hex(s)?, hex(e)?, hex(off)?);
    (perms.starts_with('r') && want_ino != "0" && dev == want_dev && ino == want_ino && e > s)
        .then_some((off, e - s))
}

fn read_ranges(
    file: &mut File,
    ranges: impl IntoIterator<Item = (u64, u64)>,
    stop: &AtomicBool,
) -> io::Result<u64> {
    let (mut buf, mut total) = (vec![0u8; CHUNK], 0u64);
    for (offset, mut left) in ranges {
        file.seek(SeekFrom::Start(offset))?;
        while left > 0 && !stop.load(Relaxed) {
            let want = usize::try_from(left.min(CHUNK as u64)).unwrap_or(CHUNK);
            match file.read(&mut buf[..want]) {
                Ok(0) => break,
                Ok(n) => (left, total) = (left - n as u64, total + n as u64),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
    }
    Ok(total)
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/warm_up/tests.rs"]
mod tests;
