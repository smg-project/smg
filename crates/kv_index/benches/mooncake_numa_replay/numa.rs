//! Zero-`unsafe` Linux NUMA topology discovery, CPU pinning, `VmHWM`, and shard construction.

use std::{
    collections::{BTreeMap, HashSet},
    fs,
    process::Command,
    thread,
};

use anyhow::{anyhow, ensure, Result};
use clap::ValueEnum;
use kv_index::{ChainBlockMap, ContentHash, SequenceHash, ShardedChainIndex, StoredBlock};

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(super) enum Placement {
    /// Do not pin builder or lane threads.
    Unpinned,
    /// Build one index on shard 0's node; pin each shard's lanes to one NUMA node.
    NumaLocal,
    /// Build each shard and pin its lanes on its own single NUMA node.
    NumaLocalAlloc,
}

impl Placement {
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::Unpinned => "unpinned",
            Self::NumaLocal => "numa-local",
            Self::NumaLocalAlloc => "numa-local-alloc",
        }
    }
}

pub(super) struct CpuPlan {
    pub(super) shard_cpus: Vec<Option<usize>>,
    pub(super) lane_cpus: Vec<Option<usize>>,
}

impl CpuPlan {
    pub(super) fn unpinned(shards: usize, lanes: usize) -> Self {
        Self {
            shard_cpus: vec![None; shards],
            lane_cpus: vec![None; lanes],
        }
    }
}

pub(super) struct NumaTopology {
    pub(super) nodes: Vec<Vec<usize>>,
    pub(super) ok: bool,
    pub(super) quota: Option<usize>,
}

fn proc_status_field(prefix: &str) -> Option<String> {
    let st = fs::read_to_string("/proc/self/status").ok()?;
    st.lines()
        .find_map(|l| l.strip_prefix(prefix))
        .map(|v| v.trim().to_owned())
}

pub(super) fn read_vm_hwm_mib() -> Option<f64> {
    let raw = proc_status_field("VmHWM:")?;
    let kib: f64 = raw.split_whitespace().next()?.parse().ok()?;
    kib.is_finite().then_some(kib / 1024.0)
}

fn parse_cpulist(list: &str) -> Option<Vec<usize>> {
    let trimmed = list.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        let p = part.trim();
        let (a, b) = p.split_once('-').unwrap_or((p, p));
        let (lo, hi) = (a.parse::<usize>().ok()?, b.parse::<usize>().ok()?);
        if lo > hi {
            return None;
        }
        out.extend(lo..=hi);
    }
    Some(out)
}

fn read_cpu_to_node() -> Option<BTreeMap<usize, usize>> {
    let mut map = BTreeMap::new();
    for entry in fs::read_dir("/sys/devices/system/node").ok()? {
        let entry = entry.ok()?;
        let name = entry.file_name();
        let Some(num) = name.to_str().and_then(|n| n.strip_prefix("node")) else {
            continue;
        };
        let Ok(node) = num.parse::<usize>() else {
            continue;
        };
        let text = fs::read_to_string(entry.path().join("cpulist")).ok()?;
        if text.trim().is_empty() {
            continue;
        }
        for cpu in parse_cpulist(&text)? {
            map.insert(cpu, node);
        }
    }
    (!map.is_empty()).then_some(map)
}

pub(super) fn discover_numa_nodes() -> NumaTopology {
    let quota = thread::available_parallelism().ok().map(usize::from);
    let Some(allowed) = proc_status_field("Cpus_allowed_list:").and_then(|s| parse_cpulist(&s))
    else {
        return NumaTopology {
            nodes: Vec::new(),
            ok: false,
            quota,
        };
    };
    let Some(cpu_to_node) = read_cpu_to_node() else {
        return NumaTopology {
            nodes: Vec::new(),
            ok: false,
            quota,
        };
    };
    let mut nodes = BTreeMap::<usize, Vec<usize>>::new();
    let mut seen_cores = HashSet::new();
    let mut ok = true;
    for cpu in allowed {
        let rd = |f| {
            fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/topology/{f}"))
                .ok()?
                .trim()
                .parse::<usize>()
                .ok()
        };
        match (
            rd("physical_package_id"),
            rd("core_id"),
            cpu_to_node.get(&cpu),
        ) {
            (Some(pkg), Some(core), Some(&node)) => {
                if seen_cores.insert((pkg, core)) {
                    nodes.entry(node).or_default().push(cpu);
                }
            }
            _ => ok = false,
        }
    }
    let nodes: Vec<Vec<usize>> = nodes.into_values().collect();
    let valid = ok && !nodes.is_empty();
    NumaTopology {
        nodes,
        ok: valid,
        quota,
    }
}

pub(super) fn pin(cpu: usize) -> bool {
    let link = fs::read_link("/proc/thread-self").ok();
    let tid = link.and_then(|p| p.file_name()?.to_str().map(str::to_owned));
    let a = cpu.to_string();
    let run = |id: String| Command::new("taskset").args(["-cp", &a, &id]).output();
    tid.is_some_and(|id| run(id).is_ok_and(|o| o.status.success()))
}

pub(super) fn max_local_lps(nodes: &[Vec<usize>], shards: usize, usable: usize) -> usize {
    let upper = usable / shards;
    (1..=upper)
        .rev()
        .find(|&lps| nodes.iter().map(|n| n.len() / lps).sum::<usize>() >= shards)
        .unwrap_or(0)
}

pub(super) fn plan_numa_cpus(nodes: &[Vec<usize>], shards: usize, lanes: usize) -> Result<CpuPlan> {
    ensure!(
        !nodes.is_empty(),
        "no NUMA nodes with physical cores available"
    );
    let lps = lanes / shards;
    let ns = nodes.len();
    let mut cur = vec![0usize; ns];
    let mut shard_cpus = Vec::with_capacity(shards);
    let mut lane_cpus = Vec::with_capacity(lanes);
    for s in 0..shards {
        let node = (0..ns)
            .map(|d| (s + d) % ns)
            .find(|&k| nodes[k].len() - cur[k] >= lps)
            .ok_or_else(|| {
                let caps: Vec<usize> = nodes.iter().map(Vec::len).collect();
                anyhow!(
                    "cannot place {shards} shard(s) x {lps} lane(s) on single NUMA nodes \
                     (node physical-core capacities: {caps:?})"
                )
            })?;
        let slice = &nodes[node][cur[node]..cur[node] + lps];
        cur[node] += lps;
        shard_cpus.push(Some(slice[0]));
        lane_cpus.extend(slice.iter().copied().map(Some));
    }
    Ok(CpuPlan {
        shard_cpus,
        lane_cpus,
    })
}

pub(super) fn build_index(
    shards: usize,
    max_w: usize,
    pm: Placement,
    shard_cpus: &[Option<usize>],
    strict_pin: bool,
) -> Result<(Vec<ShardedChainIndex>, bool)> {
    let mk = |n: usize, cpu: Option<usize>| -> Result<(ShardedChainIndex, bool)> {
        let pinned = match cpu {
            Some(c) => {
                let ok = pin(c);
                ensure!(ok || !strict_pin, "failed to pin index builder to cpu {c}");
                ok
            }
            None => {
                ensure!(!strict_pin, "missing CPU assignment for index builder");
                false
            }
        };
        let idx = ShardedChainIndex::new(n, max_w);
        let b = [StoredBlock {
            seq_hash: SequenceHash(1),
            content_hash: ContentHash(1),
        }];
        for s in 0..n {
            let w = idx.intern_worker_in(s, &format!("warm-{s}"))?;
            let mut m = ChainBlockMap::default();
            idx.apply_stored(w, &b, None, &mut m)?;
            idx.remove_worker(w, m);
        }
        Ok((idx, pinned))
    };
    let jobs: Vec<_> = match pm {
        Placement::Unpinned => vec![(shards, None)],
        Placement::NumaLocal => vec![(shards, shard_cpus.first().copied().flatten())],
        Placement::NumaLocalAlloc => (0..shards)
            .map(|s| (1, shard_cpus.get(s).copied().flatten()))
            .collect(),
    };
    // Scoped threads keep main's affinity. numa-local builds one ShardedChainIndex on shard 0's
    // first CPU, so other shards' initial slabs fault on that node; numa-local-alloc builds each
    // shard on its own NUMA node's CPU.
    thread::scope(|sc| {
        let hs: Vec<_> = jobs
            .into_iter()
            .map(|(n, x)| sc.spawn(move || mk(n, x)))
            .collect();
        hs.into_iter()
            .try_fold((Vec::with_capacity(shards), true), |(mut out, ok), h| {
                let (idx, p) = h
                    .join()
                    .map_err(|_| anyhow!("index builder thread panicked"))??;
                out.push(idx);
                Ok((out, ok && p))
            })
    })
}

pub(super) fn self_test_numa_plan() -> Result<()> {
    let asym = vec![vec![0, 1, 2], vec![3]];
    ensure!(
        plan_numa_cpus(&asym, 2, 4).is_err(),
        "asymmetric [3,1] must reject 2 shards x 2 lanes"
    );
    let ok_asym = plan_numa_cpus(&asym, 2, 2)?;
    ensure!(
        ok_asym.shard_cpus == vec![Some(0), Some(3)] && ok_asym.lane_cpus == vec![Some(0), Some(3)],
        "unexpected asymmetric 2x1 plan"
    );

    let sym3 = vec![vec![0, 1, 2], vec![3, 4, 5]];
    ensure!(
        plan_numa_cpus(&sym3, 3, 6).is_err(),
        "symmetric [3,3] must reject 3 shards x 2 lanes"
    );
    let ok_sym3 = plan_numa_cpus(&sym3, 3, 3)?;
    ensure!(
        ok_sym3.shard_cpus == vec![Some(0), Some(3), Some(1)],
        "unexpected symmetric 3x1 plan"
    );

    let partial = vec![(0..32).collect::<Vec<_>>(), (32..48).collect::<Vec<_>>()];
    ensure!(
        plan_numa_cpus(&partial, 2, 48).is_err(),
        "[32,16] must reject 2 shards x 24 lanes"
    );
    ensure!(
        max_local_lps(&partial, 2, 48) == 16,
        "expected max_local_lps=16 on [32,16] with 2 shards"
    );
    let ok_part = plan_numa_cpus(&partial, 2, 32)?;
    ensure!(
        ok_part.lane_cpus[..16]
            .iter()
            .all(|c| c.is_some_and(|x| x < 32))
            && ok_part.lane_cpus[16..]
                .iter()
                .all(|c| c.is_some_and(|x| x >= 32)),
        "expected each shard pinned to one NUMA node"
    );

    let two_sock = vec![(0..32).collect::<Vec<_>>(), (32..64).collect::<Vec<_>>()];
    ensure!(
        max_local_lps(&two_sock, 1, 64) == 32,
        "1 shard fits 32 local lanes"
    );
    ensure!(
        plan_numa_cpus(&two_sock, 1, 64).is_err(),
        "1 shard x 64 lanes must not span 2 NUMA nodes"
    );
    Ok(())
}
