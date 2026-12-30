//! Churn bench: hours of a soak's block-LRU churn on shared chains, compressed to the index's
//! own speed, with the figures that tell fragmentation from everything else.
//!
//! The generator (`kv_index::churn`) runs workers with block-LRU caches over a shared chain
//! pool: every request is a lookup over a random prefix of a random chain, routed to the worker
//! with the longest prefix, which stores what it lacks and evicts past its capacity in the
//! configured order (the mock's tail-first order frees suffixes; hash order frees middle
//! stretches). One thread drives it: fragmentation is a property of the event sequence, not of
//! concurrency, and the lookups' service time is what is measured.
//!
//! Every `--sample-every-requests` requests a row is recorded: lookup p50/p99/p999, runs walked
//! per lookup (mean and p99), runs live, blocks live, mean run length, split counters by cause,
//! mergeable adjacent pairs, arena/slab/header bytes, `/proc/self/status` `VmRSS`/`VmHWM`, and
//! events applied; unless `--no-reference` is set, queries are checked against the reference
//! indexer. `--json` streams the series and post-warmup `VmRSS` slope; `--no-reference` emits
//! `RESULT` for `vm_hwm_mib` when readable.

#![expect(clippy::print_stdout)]

use std::{
    fs::File,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use clap::{Parser, ValueEnum};
use kv_index::{
    churn::{Churn, ChurnConfig, FreeOrder, StepReport},
    ReferenceIndexer, ShardedChainIndex,
};
use serde::Serialize;
use serde_json::json;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum FreeOrderArg {
    /// The mock's order: equal-age blocks freed from the chain's tail (suffix evictions).
    TailFirst,
    /// Equal-age blocks freed by hash: stretches anywhere, holes included.
    Hash,
}

#[derive(Parser, Debug)]
#[command(
    about = "Block-LRU churn on shared chains against the chain index, with the fragmentation series"
)]
struct Args {
    #[arg(long, default_value = "128")]
    workers: usize,
    #[arg(long, default_value = "4000")]
    chains: usize,
    #[arg(long, default_value = "16")]
    min_chain_len: usize,
    #[arg(long, default_value = "256")]
    max_chain_len: usize,
    /// Probability that a chain shares a prefix with an earlier one (where runs branch).
    #[arg(long, default_value = "0.7")]
    share: f64,
    /// Blocks a worker keeps before evicting.
    #[arg(long, default_value = "20000")]
    cache_blocks: usize,
    #[arg(long, value_enum, default_value = "tail-first")]
    free_order: FreeOrderArg,
    /// Blocks a request decodes after its prompt (private tails stored block by block).
    #[arg(long, default_value = "4")]
    decode_blocks: usize,
    /// Probability that a request decodes at all.
    #[arg(long, default_value = "1.0")]
    decode_probability: f64,
    /// Restart (clear) one worker every this many requests and refill it cold; 0 = never.
    #[arg(long, default_value = "0")]
    restart_every: u64,
    /// Requests routed to a restarted worker whatever the holders.
    #[arg(long, default_value = "2000")]
    refill_requests: u64,
    #[arg(long, default_value = "1")]
    shards: usize,
    /// Worker slots per shard.
    #[arg(long, default_value = "256")]
    max_workers: usize,
    #[arg(long, default_value = "2000000")]
    requests: u64,
    /// Stretch the run over this many minutes of wall time (sleeping between requests) instead
    /// of running at the index's speed.
    #[arg(long)]
    minutes: Option<f64>,
    #[arg(long, default_value = "100000", value_parser = clap::value_parser!(u64).range(1..))]
    sample_every_requests: u64,
    /// Queries checked against the reference indexer at every sample.
    #[arg(long, default_value = "200")]
    exact_samples: usize,
    /// Queries checked against the reference indexer at the end.
    #[arg(long, default_value = "5000")]
    final_exact_samples: usize,
    #[arg(long, default_value = "20261006")]
    seed: u64,
    /// Skip allocating and checking the reference indexer so process RSS excludes it.
    #[arg(long)]
    no_reference: bool,
    /// Write the sample series and the run's figures to this file; without it nothing is
    /// written (the bench also runs under `cargo test --all-targets`, in the crate directory).
    #[arg(long)]
    json: Option<PathBuf>,
    /// Passed by `cargo bench`; ignored.
    #[arg(long, hide = true)]
    bench: bool,
}

const KIB_PER_MIB: f64 = 1024.0;
const BYTES_PER_MIB: f64 = 1024.0 * 1024.0;

#[derive(Clone, Copy, Debug)]
struct ProcMemory {
    vm_rss_kib: u64,
    vm_hwm_kib: u64,
}

impl ProcMemory {
    fn vm_rss_mib(self) -> f64 {
        self.vm_rss_kib as f64 / KIB_PER_MIB
    }

    fn vm_hwm_mib(self) -> f64 {
        self.vm_hwm_kib as f64 / KIB_PER_MIB
    }
}

fn parse_status_kib(contents: &str, key: &str) -> Option<u64> {
    let line = contents.lines().find(|line| line.starts_with(key))?;
    let rest = line.strip_prefix(key)?;
    let mut parts = rest.split_whitespace();
    let value = parts.next()?.parse::<u64>().ok()?;
    match parts.next() {
        Some("kB") => Some(value),
        _ => None,
    }
}

fn read_proc_memory() -> Result<ProcMemory, String> {
    let contents = std::fs::read_to_string("/proc/self/status")
        .map_err(|err| format!("failed to read /proc/self/status: {err}"))?;
    let vm_rss_kib = parse_status_kib(&contents, "VmRSS:")
        .ok_or_else(|| "VmRSS missing from /proc/self/status".to_owned())?;
    let vm_hwm_kib = parse_status_kib(&contents, "VmHWM:")
        .ok_or_else(|| "VmHWM missing from /proc/self/status".to_owned())?;
    Ok(ProcMemory {
        vm_rss_kib,
        vm_hwm_kib,
    })
}

/// Incremental OLS slope of `VmRSS` (KiB per million requests) over second-half checkpoints.
struct PostWarmupSlope {
    warmup_checkpoints: u64,
    seen: u64,
    count: u64,
    x_mean: f64,
    y_mean: f64,
    sxx: f64,
    sxy: f64,
}

impl PostWarmupSlope {
    fn new(total_checkpoints: u64) -> Self {
        Self {
            warmup_checkpoints: total_checkpoints / 2,
            seen: 0,
            count: 0,
            x_mean: 0.0,
            y_mean: 0.0,
            sxx: 0.0,
            sxy: 0.0,
        }
    }

    fn record(&mut self, request: u64, rss_kib: Option<u64>) {
        let idx = self.seen;
        self.seen += 1;
        if idx < self.warmup_checkpoints {
            return;
        }
        let Some(rss_kib) = rss_kib else {
            return;
        };
        self.count += 1;
        let x = request as f64 / 1e6;
        let y = rss_kib as f64;
        let dx = x - self.x_mean;
        let dy = y - self.y_mean;
        let n = self.count as f64;
        self.x_mean += dx / n;
        self.y_mean += dy / n;
        self.sxx += dx * (x - self.x_mean);
        self.sxy += dx * (y - self.y_mean);
    }

    fn finish(&self) -> Option<f64> {
        (self.count >= 2 && self.sxx > 0.0).then_some(self.sxy / self.sxx)
    }
}

#[derive(Serialize)]
struct SampleRow {
    requests: u64,
    elapsed_s: f64,
    lookup_p50_us: f64,
    lookup_p99_us: f64,
    lookup_p999_us: f64,
    lookup_mean_us: f64,
    runs_walked_mean: f64,
    runs_walked_p99: u64,
    holders_mean: f64,
    runs_live: usize,
    runs_allocated: usize,
    runs_free: usize,
    blocks_live: usize,
    mean_run_len: f64,
    memberships: usize,
    distinct_blocks: usize,
    splits_by_branch: usize,
    splits_by_hole: usize,
    splits_by_mid_run_store: usize,
    splits_by_prefix_holders: usize,
    runs_died: usize,
    mergeable_pairs: usize,
    mergeable_blocks: usize,
    partial_entries: usize,
    max_partials: usize,
    child_entries: usize,
    child_tombstones: usize,
    arena_bytes: usize,
    arena_free_bytes: usize,
    arena_chunk_bytes: usize,
    header_bytes: usize,
    slab_bytes: usize,
    vm_rss_kib: Option<u64>,
    vm_hwm_kib: Option<u64>,
    vm_rss_mib: Option<f64>,
    vm_hwm_mib: Option<f64>,
    stored_blocks: u64,
    removed_blocks: u64,
    healed_blocks: u64,
    decoded_blocks: u64,
    refused_blocks: u64,
    cap_refusals: usize,
    restarts: u64,
    exact: Option<bool>,
}

struct ReportSummary<'a> {
    vm_rss_kib: Option<u64>,
    vm_hwm_kib: Option<u64>,
    vm_rss_mib: Option<f64>,
    vm_hwm_mib: Option<f64>,
    vm_rss_slope_kib_per_mreq: Option<f64>,
    exact_failures: &'a [String],
    final_exact: Option<bool>,
    elapsed_s: f64,
}

struct JsonReportWriter {
    writer: BufWriter<File>,
    wrote_row: bool,
}

impl JsonReportWriter {
    fn create(path: &Path, config: &serde_json::Value) -> anyhow::Result<Self> {
        let mut writer = BufWriter::new(File::create(path)?);
        write!(writer, "{{\n  \"harness\": \"smg-churn\",\n  \"config\": ")?;
        serde_json::to_writer_pretty(&mut writer, config)?;
        write!(writer, ",\n  \"series\": [")?;
        Ok(Self {
            writer,
            wrote_row: false,
        })
    }

    fn write_row(&mut self, row: &SampleRow) -> anyhow::Result<()> {
        if self.wrote_row {
            write!(self.writer, ",\n    ")?;
        } else {
            write!(self.writer, "\n    ")?;
            self.wrote_row = true;
        }
        serde_json::to_writer(&mut self.writer, row)?;
        Ok(())
    }

    fn finish(mut self, summary: &ReportSummary<'_>) -> anyhow::Result<()> {
        write!(
            self.writer,
            "{}",
            if self.wrote_row { "\n  ]" } else { "]" }
        )?;
        write!(self.writer, ",\n  \"vm_rss_kib\": ")?;
        serde_json::to_writer(&mut self.writer, &summary.vm_rss_kib)?;
        write!(self.writer, ",\n  \"vm_hwm_kib\": ")?;
        serde_json::to_writer(&mut self.writer, &summary.vm_hwm_kib)?;
        write!(self.writer, ",\n  \"vm_rss_mib\": ")?;
        serde_json::to_writer(&mut self.writer, &summary.vm_rss_mib)?;
        write!(self.writer, ",\n  \"vm_hwm_mib\": ")?;
        serde_json::to_writer(&mut self.writer, &summary.vm_hwm_mib)?;
        write!(self.writer, ",\n  \"vm_rss_slope_kib_per_mreq\": ")?;
        serde_json::to_writer(&mut self.writer, &summary.vm_rss_slope_kib_per_mreq)?;
        write!(self.writer, ",\n  \"exact_failures\": ")?;
        serde_json::to_writer(&mut self.writer, summary.exact_failures)?;
        write!(self.writer, ",\n  \"final_exact\": ")?;
        serde_json::to_writer(&mut self.writer, &summary.final_exact)?;
        write!(self.writer, ",\n  \"elapsed_s\": ")?;
        serde_json::to_writer(&mut self.writer, &summary.elapsed_s)?;
        writeln!(self.writer, "\n}}")?;
        self.writer.flush()?;
        Ok(())
    }
}

fn percentile(sorted: &[u64], num: usize, den: usize) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let rank = sorted.len().saturating_mul(num).div_ceil(den).max(1);
    sorted[rank.saturating_sub(1).min(sorted.len() - 1)]
}

#[derive(Default)]
struct Window {
    lookup_ns: Vec<u64>,
    walked: Vec<u64>,
    stored: u64,
    removed: u64,
    healed: u64,
    holders: u64,
    decoded: u64,
    refused: u64,
}

impl Window {
    fn add(&mut self, r: &StepReport) {
        self.lookup_ns.push(r.lookup_ns);
        self.walked.push(r.runs_walked as u64);
        self.stored += r.stored_blocks as u64;
        self.removed += r.removed_blocks as u64;
        self.healed += r.healed_blocks as u64;
        self.decoded += r.decoded_blocks as u64;
        self.refused += r.refused_blocks as u64;
        self.holders += r.holders as u64;
    }
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let cfg = ChurnConfig {
        workers: args.workers,
        chains: args.chains,
        min_chain_len: args.min_chain_len,
        max_chain_len: args.max_chain_len,
        share: args.share,
        cache_blocks: args.cache_blocks,
        free_order: match args.free_order {
            FreeOrderArg::TailFirst => FreeOrder::TailFirst,
            FreeOrderArg::Hash => FreeOrder::Hash,
        },
        decode_blocks: args.decode_blocks,
        decode_probability: args.decode_probability,
        restart_every: args.restart_every,
        refill_requests: args.refill_requests,
        seed: args.seed,
    };
    let index = ShardedChainIndex::new(args.shards.max(1), args.max_workers);
    let mut reference = (!args.no_reference).then(ReferenceIndexer::new);
    let mut churn = Churn::new(cfg.clone(), &index);
    let divergence_points = churn.pool.divergence_points();
    let pool_blocks: usize = churn.pool.chains.iter().map(|c| c.contents.len()).sum();
    let mode_label = if args.no_reference {
        ", no reference"
    } else {
        ""
    };
    println!(
        "churn: {} workers, {} chains ({} blocks, {} divergence points), cache {} blocks per worker, free order {:?}, {} shards, {} requests{}{}",
        args.workers,
        args.chains,
        pool_blocks,
        divergence_points,
        args.cache_blocks,
        cfg.free_order,
        args.shards.max(1),
        args.requests,
        args.minutes.map_or(String::new(), |m| format!(" over {m} minutes")),
        mode_label,
    );
    let pace = args
        .minutes
        .map(|m| Duration::from_secs_f64(m * 60.0 / args.requests.max(1) as f64));
    let sample_every = args.sample_every_requests;
    let total_checkpoints = args.requests.div_ceil(sample_every);
    let mut json_writer = args
        .json
        .as_deref()
        .map(|out| {
            let config = json!({
                "workers": args.workers,
                "chains": args.chains,
                "min_chain_len": args.min_chain_len,
                "max_chain_len": args.max_chain_len,
                "share": args.share,
                "cache_blocks": args.cache_blocks,
                "free_order": format!("{:?}", cfg.free_order).to_lowercase(),
                "decode_blocks": args.decode_blocks,
                "decode_probability": args.decode_probability,
                "restart_every": args.restart_every,
                "refill_requests": args.refill_requests,
                "shards": args.shards.max(1),
                "requests": args.requests,
                "minutes": args.minutes,
                "seed": args.seed,
                "no_reference": args.no_reference,
                "pool_blocks": pool_blocks,
                "divergence_points": divergence_points,
            });
            JsonReportWriter::create(out, &config)
        })
        .transpose()?;
    let started = Instant::now();
    let mut window = Window::default();
    let mut exact_failures = Vec::new();
    let mut slope = PostWarmupSlope::new(total_checkpoints);
    let mut last_proc_mem: Option<ProcMemory> = None;
    let mut proc_status_noticed = false;
    let mut record_proc_mem = |res: Result<ProcMemory, String>| -> Option<ProcMemory> {
        match res {
            Ok(mem) => Some(mem),
            Err(err) => {
                if !proc_status_noticed {
                    println!("churn: notice: {err}; reporting '-' for RSS/HWM and omitting RESULT");
                    proc_status_noticed = true;
                }
                None
            }
        }
    };
    for request in 1..=args.requests {
        let report = churn.step(&index, reference.as_mut());
        window.add(&report);
        if let Some(pace) = pace {
            if request % 1000 == 0 {
                let due = started + pace * request as u32;
                let now = Instant::now();
                if due > now {
                    std::thread::sleep(due - now);
                }
            }
        }
        if request % sample_every == 0 || request == args.requests {
            let stats = index.stats();
            let proc_mem = record_proc_mem(read_proc_memory());
            slope.record(request, proc_mem.map(|m| m.vm_rss_kib));
            last_proc_mem = proc_mem;
            let (mergeable_pairs, mergeable_blocks) = index.debug_mergeable();
            let exact = reference
                .as_ref()
                .map(|reference| churn.check_exact(&index, reference, args.exact_samples));
            if let Some(Err(message)) = &exact {
                exact_failures.push(format!("request {request}: {message}"));
            }
            let mut lookups = std::mem::take(&mut window.lookup_ns);
            lookups.sort_unstable();
            let mut walked = std::mem::take(&mut window.walked);
            walked.sort_unstable();
            let n = lookups.len().max(1) as f64;
            let row = SampleRow {
                requests: request,
                elapsed_s: started.elapsed().as_secs_f64(),
                lookup_p50_us: percentile(&lookups, 50, 100) as f64 / 1e3,
                lookup_p99_us: percentile(&lookups, 99, 100) as f64 / 1e3,
                lookup_p999_us: percentile(&lookups, 999, 1000) as f64 / 1e3,
                lookup_mean_us: lookups.iter().sum::<u64>() as f64 / n / 1e3,
                runs_walked_mean: walked.iter().sum::<u64>() as f64 / n,
                runs_walked_p99: percentile(&walked, 99, 100),
                holders_mean: window.holders as f64 / n,
                runs_live: stats.runs_live,
                runs_allocated: stats.runs_allocated,
                runs_free: stats.runs_free,
                blocks_live: stats.blocks_live,
                mean_run_len: stats.blocks_live as f64 / stats.runs_live.max(1) as f64,
                memberships: index.current_size(),
                distinct_blocks: index.entry_count(),
                splits_by_branch: stats.splits_by_branch,
                splits_by_hole: stats.splits_by_hole,
                splits_by_mid_run_store: stats.splits_by_mid_run_store,
                splits_by_prefix_holders: stats.splits_by_prefix_holders,
                runs_died: stats.runs_died,
                mergeable_pairs,
                mergeable_blocks,
                partial_entries: stats.partial_entries,
                max_partials: stats.max_partials,
                child_entries: stats.child_entries,
                child_tombstones: stats.child_tombstones,
                arena_bytes: stats.arena_bytes,
                arena_free_bytes: stats.arena_free_bytes,
                arena_chunk_bytes: stats.arena_chunk_bytes,
                header_bytes: stats.header_bytes,
                slab_bytes: stats.slab_bytes,
                vm_rss_kib: proc_mem.map(|m| m.vm_rss_kib),
                vm_hwm_kib: proc_mem.map(|m| m.vm_hwm_kib),
                vm_rss_mib: proc_mem.map(ProcMemory::vm_rss_mib),
                vm_hwm_mib: proc_mem.map(ProcMemory::vm_hwm_mib),
                stored_blocks: window.stored,
                removed_blocks: window.removed,
                healed_blocks: window.healed,
                decoded_blocks: window.decoded,
                refused_blocks: window.refused,
                cap_refusals: stats.cap_refusals,
                restarts: churn.restarts,
                exact: exact.as_ref().map(Result::is_ok),
            };
            let rss_col =
                proc_mem.map_or_else(|| "-".to_owned(), |m| format!("{:.2}", m.vm_rss_mib()));
            let hwm_col =
                proc_mem.map_or_else(|| "-".to_owned(), |m| format!("{:.2}", m.vm_hwm_mib()));
            let exact_col = match &exact {
                Some(Ok(())) => "true",
                Some(Err(_)) => "false",
                None => "-",
            };
            println!(
                "{:>9} req {:7.1}s lookup p50 {:6.2} p99 {:7.2} us walked mean {:5.2} p99 {:3} | runs live {:7} (alloc {} free {}) blocks live {:9} mean len {:6.1} | arena {:.2} chunk {:.2} free {:.2} slab {:.2} MiB | rss {} hwm {} MiB | splits branch {} hole {} mid-run {} holders {} died {} mergeable {} ({} blocks) | stored {} removed {} healed {} refused {} | exact {}",
                row.requests,
                row.elapsed_s,
                row.lookup_p50_us,
                row.lookup_p99_us,
                row.runs_walked_mean,
                row.runs_walked_p99,
                row.runs_live,
                row.runs_allocated,
                row.runs_free,
                row.blocks_live,
                row.mean_run_len,
                row.arena_bytes as f64 / BYTES_PER_MIB,
                row.arena_chunk_bytes as f64 / BYTES_PER_MIB,
                row.arena_free_bytes as f64 / BYTES_PER_MIB,
                row.slab_bytes as f64 / BYTES_PER_MIB,
                rss_col,
                hwm_col,
                row.splits_by_branch,
                row.splits_by_hole,
                row.splits_by_mid_run_store,
                row.splits_by_prefix_holders,
                row.runs_died,
                row.mergeable_pairs,
                row.mergeable_blocks,
                row.stored_blocks,
                row.removed_blocks,
                row.healed_blocks,
                row.refused_blocks,
                exact_col,
            );
            std::io::stdout().flush().ok();
            if let Some(writer) = &mut json_writer {
                writer.write_row(&row)?;
            }
            window = Window::default();
        }
    }
    debug_assert_eq!(slope.seen, total_checkpoints);
    let final_proc_mem = if slope.seen == 0 {
        record_proc_mem(read_proc_memory())
    } else {
        last_proc_mem
    };
    let vm_rss_slope = slope.finish();
    let final_exact = reference
        .as_ref()
        .map(|reference| churn.check_exact(&index, reference, args.final_exact_samples));
    if let Some(Err(message)) = &final_exact {
        exact_failures.push(format!("final: {message}"));
    }
    if let Some(writer) = json_writer {
        writer.finish(&ReportSummary {
            vm_rss_kib: final_proc_mem.map(|m| m.vm_rss_kib),
            vm_hwm_kib: final_proc_mem.map(|m| m.vm_hwm_kib),
            vm_rss_mib: final_proc_mem.map(ProcMemory::vm_rss_mib),
            vm_hwm_mib: final_proc_mem.map(ProcMemory::vm_hwm_mib),
            vm_rss_slope_kib_per_mreq: vm_rss_slope,
            exact_failures: &exact_failures,
            final_exact: final_exact.as_ref().map(Result::is_ok),
            elapsed_s: started.elapsed().as_secs_f64(),
        })?;
    }
    let final_rss_col =
        final_proc_mem.map_or_else(|| "-".to_owned(), |m| format!("{:.2}", m.vm_rss_mib()));
    let final_hwm_col =
        final_proc_mem.map_or_else(|| "-".to_owned(), |m| format!("{:.2}", m.vm_hwm_mib()));
    let slope_col = vm_rss_slope.map_or_else(|| "-".to_owned(), |s| format!("{s:+.2}"));
    let final_exact_col = match &final_exact {
        Some(Ok(())) => "ok",
        Some(Err(_)) => "FAILED",
        None => "skipped",
    };
    println!(
        "churn done in {:.1} s; vm_rss {final_rss_col} MiB, vm_hwm {final_hwm_col} MiB, vm_rss_slope {slope_col} KiB/Mreq; final exactness {final_exact_col}{}",
        started.elapsed().as_secs_f64(),
        if exact_failures.is_empty() {
            String::new()
        } else {
            format!(
                "; {} checkpoint failures, first: {}",
                exact_failures.len(),
                exact_failures[0]
            )
        }
    );
    anyhow::ensure!(
        exact_failures.is_empty(),
        "{} exactness failures, first: {}",
        exact_failures.len(),
        exact_failures[0]
    );
    if args.no_reference {
        if let Some(mem) = final_proc_mem {
            println!(
                "RESULT metric=vm_hwm_mib value={:.4} unit=MiB",
                mem.vm_hwm_mib()
            );
        }
    }
    Ok(())
}
