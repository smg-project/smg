//! Command-line arguments and their parse self-test.

use std::path::PathBuf;

use anyhow::{ensure, Context, Result};
use clap::{builder::RangedU64ValueParser, Parser, ValueEnum};

use super::numa::Placement;

pub(super) const MAX_SHARDS: usize = 64;
pub(super) const MAX_LANES: usize = 1024;

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(super) enum QueryMode {
    /// Score every shard on each lookup.
    AllShards,
    /// Score every shard on each lookup, starting with the lane's own shard.
    LocalFirst,
    /// Score only the lane's own shard (partial answers; misses workers on other shards).
    ShardLocal,
}

impl QueryMode {
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::AllShards => "all-shards",
            Self::LocalFirst => "local-first",
            Self::ShardLocal => "shard-local",
        }
    }
}

#[derive(Parser)]
#[command(about = "NUMA-aware open-loop Mooncake replay on ShardedChainIndex")]
pub(super) struct Args {
    /// Path to an SMGMCK01 v1 corpus (overrides SMG_MOONCAKE_TRACE; synthetic if unset).
    #[arg(long)]
    pub(super) trace: Option<PathBuf>,
    /// NUMA placement mode (refused under --bench if single-node pinning cannot be satisfied).
    #[arg(long, value_enum, default_value = "numa-local")]
    pub(super) placement: Placement,
    /// Lookup traversal across shards.
    #[arg(long, value_enum, default_value = "all-shards")]
    pub(super) query_mode: QueryMode,
    /// Number of index shards (1..=64).
    #[arg(long, default_value_t = 1, value_parser = RangedU64ValueParser::<usize>::new().range(1..=MAX_SHARDS as u64))]
    pub(super) shards: usize,
    /// Total worker lanes (1..=1024; rounded down to a multiple of --shards; min --shards).
    #[arg(long, value_parser = RangedU64ValueParser::<usize>::new().range(1..=MAX_LANES as u64))]
    pub(super) lanes: Option<usize>,
    /// Offered rate in block ops/s (<= 0 runs uncapped; default paces --bench to corpus window).
    #[arg(long, allow_hyphen_values = true)]
    pub(super) offered_rate: Option<f64>,
    /// Limit replay to the first N corpus ops after validating the full corpus.
    #[arg(long, value_parser = RangedU64ValueParser::<usize>::new().range(1..))]
    pub(super) max_ops: Option<usize>,
    /// Force full ReferenceIndexer block and lookup parity check (auto-enabled up to 100,000 ops).
    #[arg(long)]
    pub(super) exactness: bool,
    /// Run built-in self-tests and the synthetic smoke replay, ignoring SMG_MOONCAKE_TRACE.
    #[arg(long, conflicts_with_all = ["bench", "trace"])]
    pub(super) self_test: bool,
    /// Passed by cargo bench; without it runs self-tests and a short smoke pass with no RESULT.
    #[arg(long, hide = true)]
    pub(super) bench: bool,
}

pub(super) fn self_test_cli() -> Result<()> {
    let parsed_st = Args::try_parse_from([
        "mooncake_numa_replay",
        "--placement",
        "unpinned",
        "--self-test",
    ])
    .context("--self-test CLI parsing failed")?;
    ensure!(
        parsed_st.self_test && parsed_st.placement == Placement::Unpinned,
        "unexpected --self-test parsed args"
    );
    ensure!(
        Args::try_parse_from(["mooncake_numa_replay", "--self-test", "--bench"]).is_err()
            && Args::try_parse_from(["mooncake_numa_replay", "--self-test", "--trace", "x"])
                .is_err(),
        "--self-test must conflict with --bench and --trace"
    );
    let lanes_arg = |n: &str| Args::try_parse_from(["mooncake_numa_replay", "--lanes", n]);
    ensure!(
        lanes_arg("1024").is_ok_and(|a| a.lanes == Some(1024))
            && lanes_arg("1025").is_err()
            && lanes_arg("18446744073709551615").is_err(),
        "--lanes must accept 1024 and reject larger values"
    );
    Ok(())
}
