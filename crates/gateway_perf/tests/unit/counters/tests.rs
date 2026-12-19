use std::{
    io::{self, Read, Write},
    net::TcpListener,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

use super::*;
use crate::bed::{BedConfig, BedScript};

/// A bed script that only writes the record `Bed::up` reads back.
struct WritesRecord {
    dir: PathBuf,
    record: Value,
}

impl BedScript for WritesRecord {
    fn run(&self, action: &str, _env: &[(String, String)], _log: &Path) -> io::Result<i32> {
        if action == "up" {
            fs::create_dir_all(&self.dir)?;
            fs::write(self.dir.join("bed.json"), self.record.to_string())?;
        }
        Ok(0)
    }
}

/// A bed that is up on paper: a gateway process `pid`, its metrics at `metrics_url`.
fn bed_of(run_dir: &Path, pid: u32, metrics_url: &str) -> Bed {
    let cfg = BedConfig::new(Path::new("/bed.sh"), Path::new("/m"), Path::new("/l"), "/t");
    let script = WritesRecord {
        dir: run_dir.join("bed"),
        record: json!({
            "gateway_pid": pid,
            "gateway_url": "http://127.0.0.1:1",
            "metrics_url": metrics_url,
            "admin_url": "http://127.0.0.1:1",
        }),
    };
    let mut bed = Bed::with_script(&cfg, Path::new("/g"), run_dir, false, Box::new(script));
    bed.up().unwrap();
    bed
}

/// A metrics endpoint that answers `scrapes` requests and counts them.
fn metrics_endpoint(scrapes: usize) -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/metrics", listener.local_addr().unwrap());
    let seen = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&seen);
    thread::spawn(move || {
        for _ in 0..scrapes {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let mut head = Vec::new();
            let mut chunk = [0u8; 512];
            while !head.windows(4).any(|end| end == b"\r\n\r\n") {
                match stream.read(&mut chunk) {
                    Ok(n) if n > 0 => head.extend_from_slice(&chunk[..n]),
                    _ => break,
                }
            }
            counted.fetch_add(1, Ordering::SeqCst);
            let body = "smg_allocator_allocated_bytes 1000\n";
            let answer = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(answer.as_bytes());
        }
    });
    (url, seen)
}

/// The order a snapshot keeps. What the scrape starts ends during the wait: the purge
/// steps the anonymous set down and the process runs on. The memory is the value
/// after it; the clock and the CPU time are the values before it.
#[test]
fn a_snapshot_reads_the_memory_after_its_wait_and_the_clock_and_the_cpu_time_before() {
    let dir = tempfile::tempdir().unwrap();
    let proc = dir.path().join("proc");
    let files = proc.join("4242");
    fs::create_dir_all(&files).unwrap();
    let stat = |utime: u32| {
        format!("4242 (smg) S 1 2 3 4 5 6 7 8 9 10 {utime} 50 0 0 20 0 9 0 100 1 2 3\n")
    };
    fs::write(files.join("stat"), stat(250)).unwrap();
    fs::write(files.join("status"), "RssAnon:\t   24432 kB\n").unwrap();
    let (url, scrapes) = metrics_endpoint(1);
    let bed = bed_of(dir.path(), 4242, &url);

    let mut waited_at = 0.0;
    let snap = snapshot_with(&proc, &bed, || {
        waited_at = now_seconds();
        assert_eq!(
            scrapes.load(Ordering::SeqCst),
            1,
            "the wait follows the scrape"
        );
        fs::write(files.join("status"), "RssAnon:\t   22648 kB\n").unwrap();
        fs::write(files.join("stat"), stat(900)).unwrap();
    })
    .unwrap();

    assert_eq!(
        snap.status["RssAnon"], 22648,
        "the memory is read after the wait"
    );
    assert_eq!(
        snap.cpu_s,
        300.0 / clk_tck(),
        "the CPU time is read before the wait"
    );
    assert!(snap.t <= waited_at, "the clock is read before the wait");
    assert_eq!(snap.gauges["smg_allocator_allocated_bytes"], 1000.0);
}

/// The read after a window waits `STATUS_SETTLE` between its scrape and its memory
/// read, on the process's own `/proc` entry.
#[cfg(target_os = "linux")]
#[test]
fn a_settled_snapshot_waits_out_the_purge_its_scrape_starts() {
    let dir = tempfile::tempdir().unwrap();
    let (url, scrapes) = metrics_endpoint(1);
    let bed = bed_of(dir.path(), std::process::id(), &url);

    let start = Instant::now();
    let snap = settled_snapshot(&bed).unwrap();

    assert!(start.elapsed() >= STATUS_SETTLE);
    assert_eq!(scrapes.load(Ordering::SeqCst), 1);
    assert!(snap.status["VmRSS"] > 0);
    assert!(snap.cpu_s >= 0.0);
}

#[test]
fn perf_csv_skips_unsupported_and_comments() {
    let text = "# started\n123,,instructions:u,1000,100.00,,\n<not supported>,,cycles,0,100.00,,\n4.5,msec,task-clock,1,100.00,,\n";
    let parsed = parse_perf_csv(text);
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed["instructions:u"], 123.0);
    assert_eq!(parsed["task-clock"], 4.5);
}

/// A real exit print of a gateway (jemalloc 5.3.0, `stats_print_opts:axe`) cut short: the
/// first rows of the two size-class tables, a `---` gap in the large one, under summary
/// rows whose `nmalloc` and `nrequests` count the kept rows alone, as jemalloc sums them.
const JEMALLOC_LOG: &str = r"gateway lines
___ Begin jemalloc statistics ___
Allocated: 6248384, active: 7962624, metadata: 4166720 (n_thp 0), resident: 26451968, mapped: 55984128, retained: 33669120
Merged arenas stats:
                            allocated         nmalloc   (#/sec)         ndalloc   (#/sec)       nrequests   (#/sec)           nfill   (#/sec)          nflush   (#/sec)
small:                        1398720           41568      1612          138463      1538         1417446     51148           47063       522           14877       165
large:                        4849664            1483       172           15538       172           16070       334           15557       172            2318        25
total:                        6248384           43051      1785          154001      1711         1433516     51483           62620       695           17195       191
bins:           size ind    allocated      nmalloc (#/sec)      ndalloc (#/sec)    nrequests   (#/sec)  nshards      curregs     curslabs  nonfull_slabs regs pgs   util       nfills (#/sec)     nflushes (#/sec)       nslabs     nreslabs (#/sec)
                   8   0         2912        25324     281        24960     277       111545      1239        1          364            8              3  512   1  0.088         1779      19          898       9           47            6       0
                  16   1         5936        16244     180        15873     176      1305901     14510        1          371           13              6  256   1  0.111         5059      56          755       8           28           18       0
large:          size ind    allocated      nmalloc (#/sec)      ndalloc (#/sec)    nrequests (#/sec)  curlextents
               16384  36        16384         1391      15         1390      15        14046     156            1
               20480  37       102400           88       0           83       0         2020      22            5
                     ---
              262144  52            0            4       0            4       0            4       0            0
--- End jemalloc statistics ---
trailer
";

#[test]
fn jemalloc_exit_statistics_count_requests_and_bytes_by_size_class() {
    let je = parse_jemalloc(JEMALLOC_LOG);
    let (small, large): (u64, u64) = (111_545 + 1_305_901, 14_046 + 2_020 + 4);
    assert_eq!(je["nrequests"], small + large);
    assert_eq!(je["small_nrequests"], small);
    assert_eq!(je["large_nrequests"], large);
    // every printed class counts, the large ones as well
    let small_bytes: u64 = 8 * 111_545 + 16 * 1_305_901;
    let large_bytes: u64 = 16_384 * 14_046 + 20_480 * 2_020 + 262_144 * 4;
    assert_eq!(je["bytes_requested"], small_bytes + large_bytes);
    let calls: u64 = 25_324 + 16_244 + 1_391 + 88 + 4;
    assert_eq!(je["nmalloc"], calls);
    assert_eq!(je["allocated"], 6_248_384_u64);
    assert_eq!(je["resident"], 26_451_968_u64);
    assert!(parse_jemalloc("no statistics here").get("error").is_some());
    let no_tables = "___ Begin jemalloc statistics ___\n--- End jemalloc statistics ---";
    assert!(parse_jemalloc(no_tables).get("error").is_some());
    // a print cut before its end line (a gateway killed while it printed) is no measurement
    let cut = JEMALLOC_LOG.replace("--- End jemalloc statistics ---", "");
    assert!(parse_jemalloc(&cut).get("error").is_some());
}

#[test]
fn a_size_class_table_read_short_of_its_summary_row_is_an_error() {
    let unreadable = |log: &str| parse_jemalloc(log).get("error").is_some();
    assert!(!unreadable(JEMALLOC_LOG));
    // a row that does not parse ends its table: the rows behind it would be missing unseen
    assert!(unreadable(&JEMALLOC_LOG.replace("16244", "16244?")));
    assert!(unreadable(&JEMALLOC_LOG.replace("20480", "20480?")));
    // two columns that ran together shift the cells behind them: the row parses, wrongly
    assert!(unreadable(
        &JEMALLOC_LOG.replace("1305901     14510", "130590114510")
    ));
    // without the summary row nothing says the table was read whole
    assert!(unreadable(&JEMALLOC_LOG.replace("small:", "other:")));
}

#[test]
fn proc_stat_and_status_lines_are_read() {
    let stat = "123 (smg worker) S 1 2 3 4 5 6 7 8 9 10 250 50 0 0 20 0 9 0 100 1 2 3\n";
    assert_eq!(cpu_seconds_of_stat(stat, 100.0).unwrap(), 3.0);
    let status = "Name:\tsmg\nVmRSS:\t   61440 kB\nVmHWM:\t   70000 kB\nThreads:\t9\nOther:\t1\n";
    let fields = status_fields(status);
    assert_eq!(fields["VmRSS"], 61440);
    assert_eq!(fields["VmHWM"], 70000);
    assert_eq!(fields["Threads"], 9);
    assert!(!fields.contains_key("Other"));
    assert!(clk_tck() > 0.0);
}

#[test]
fn gauges_are_read_with_or_without_labels() {
    let text = "# HELP x\nsmg_allocator_allocated_bytes 19100000\nsmg_allocator_resident_bytes{a=\"b\"} 2e7\nother 1\n";
    let gauges = metrics_gauges(text);
    assert_eq!(gauges["smg_allocator_allocated_bytes"], 19_100_000.0);
    assert_eq!(gauges["smg_allocator_resident_bytes"], 2e7);
    assert_eq!(gauges.len(), 2);
}
