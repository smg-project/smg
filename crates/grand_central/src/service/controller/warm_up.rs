//! Reads the executable's loadable segments into the page cache before election or readiness.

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
    let error = match timeout(budget, task).await {
        Ok(Ok(Ok(bytes))) => return Some(bytes),
        Err(_) => {
            warn!(
                controller_id,
                ?budget,
                "warm-up timed out; starting without it"
            );
            return None;
        }
        Ok(Ok(Err(e))) => e.to_string(),
        Ok(Err(e)) => e.to_string(),
    };
    warn!(controller_id, %error, "warm-up failed; starting without it");
    None
}

fn step(what: &str, err: io::Error) -> io::Error {
    io::Error::new(err.kind(), format!("{what}: {err}"))
}

fn warm_executable(stop: &AtomicBool) -> io::Result<u64> {
    #[cfg(target_os = "linux")]
    let mut exe = File::open("/proc/self/exe").map_err(|e| step("open /proc/self/exe", e))?;
    #[cfg(not(target_os = "linux"))]
    let mut exe = {
        use std::env;
        let path = env::current_exe().map_err(|e| step("locate current executable", e))?;
        File::open(&path).map_err(|e| step(&format!("open {}", path.display()), e))?
    };
    let len = exe
        .metadata()
        .map_err(|e| step("stat executable", e))?
        .len();
    let ranges = elf_load_ranges(&mut exe, len)?.unwrap_or_else(|| vec![(0, len)]);
    read_ranges(&mut exe, ranges, stop)
}

/// Returns `(p_offset, p_filesz)` for ELF64 `PT_LOAD` segments so unmapped debug info is skipped.
/// Returns `None` for non-ELF or unrecognized headers so callers fall back to reading the whole file.
fn elf_load_ranges(file: &mut File, file_len: u64) -> io::Result<Option<Vec<(u64, u64)>>> {
    if file_len < 64 {
        return Ok(None);
    }
    let mut ehdr = [0u8; 64];
    file.seek(SeekFrom::Start(0))
        .map_err(|e| step("seek executable header", e))?;
    file.read_exact(&mut ehdr)
        .map_err(|e| step("read executable header", e))?;
    if &ehdr[0..4] != b"\x7fELF" || ehdr[4] != 2 || !matches!(ehdr[5], 1 | 2) {
        return Ok(None);
    }
    let le = ehdr[5] == 1;
    let uint = |b: &[u8]| -> u64 {
        let fold = |a, &x| (a << 8) | u64::from(x);
        if le {
            b.iter().rev().fold(0, fold)
        } else {
            b.iter().fold(0, fold)
        }
    };

    let (phoff, phentsize, phnum) = (
        uint(&ehdr[32..40]),
        uint(&ehdr[54..56]),
        uint(&ehdr[56..58]),
    );
    let table_len = phentsize.saturating_mul(phnum);
    if phentsize < 56
        || phnum == 0
        || phnum == u64::from(u16::MAX)
        || table_len > 64 * 1024
        || phoff.checked_add(table_len).is_none_or(|e| e > file_len)
    {
        return Ok(None);
    }
    let (Ok(phentsize), Ok(table_len)) = (usize::try_from(phentsize), usize::try_from(table_len))
    else {
        return Ok(None);
    };
    let mut table = vec![0u8; table_len];
    file.seek(SeekFrom::Start(phoff))
        .map_err(|e| step("seek program headers", e))?;
    file.read_exact(&mut table)
        .map_err(|e| step("read program headers", e))?;
    let ranges: Vec<_> = table
        .chunks_exact(phentsize)
        .filter(|ph| uint(&ph[0..4]) == 1)
        .filter_map(|ph| {
            let (off, sz) = (uint(&ph[8..16]), uint(&ph[32..40]));
            (sz > 0 && off < file_len).then_some((off, sz.min(file_len - off)))
        })
        .collect();
    Ok((!ranges.is_empty()).then_some(ranges))
}

fn read_ranges(
    file: &mut File,
    ranges: impl IntoIterator<Item = (u64, u64)>,
    stop: &AtomicBool,
) -> io::Result<u64> {
    let (mut buf, mut total) = (vec![0u8; CHUNK], 0u64);
    for (offset, mut left) in ranges {
        if stop.load(Relaxed) {
            break;
        }
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| step("seek executable", e))?;
        while left > 0 && !stop.load(Relaxed) {
            let want = usize::try_from(left.min(CHUNK as u64)).unwrap_or(CHUNK);
            match file.read(&mut buf[..want]) {
                Ok(0) => break,
                Ok(n) => (left, total) = (left - n as u64, total + n as u64),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(step("read executable", e)),
            }
        }
    }
    Ok(total)
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/warm_up/tests.rs"]
mod tests;
