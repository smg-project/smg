//! Zero-`unsafe` Linux NUMA topology discovery, CPU pinning, `VmHWM`, and shard construction.

use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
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
    pub(super) issuer_cpu: Option<usize>,
}

impl CpuPlan {
    pub(super) fn unpinned(shards: usize, lanes: usize) -> Self {
        Self {
            shard_cpus: vec![None; shards],
            lane_cpus: vec![None; lanes],
            issuer_cpu: None,
        }
    }
}

pub(super) struct NumaNode {
    pub(super) id: usize,
    pub(super) cpus: Vec<usize>,
    pub(super) mem_allowed: bool,
}

pub(super) struct NumaTopology {
    pub(super) nodes: Vec<NumaNode>,
    pub(super) ok: bool,
    pub(super) mems_ok: bool,
    pub(super) quota: Option<usize>,
}

impl NumaTopology {
    pub(super) fn check_timed(&self, placement: Placement) -> Result<()> {
        if placement == Placement::Unpinned {
            return Ok(());
        }
        ensure!(
            self.ok,
            "cannot satisfy --placement {} under --bench: Linux NUMA/CPU topology unavailable",
            placement.as_str()
        );
        if placement == Placement::NumaLocalAlloc {
            ensure!(
                self.mems_ok,
                "cannot satisfy --placement {} under --bench: Linux NUMA memory policy/eligibility unavailable or unrecognized",
                placement.as_str()
            );
        }
        Ok(())
    }
}

fn status_field(status: &str, prefix: &str) -> Option<String> {
    status
        .lines()
        .find_map(|l| l.strip_prefix(prefix))
        .map(|v| v.trim().to_owned())
}

pub(super) fn read_vm_hwm_mib() -> Option<f64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    let raw = status_field(&status, "VmHWM:")?;
    let kib: f64 = raw.split_whitespace().next()?.parse().ok()?;
    kib.is_finite().then_some(kib / 1024.0)
}

fn parse_id_list(list: &str) -> Option<Vec<usize>> {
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

fn narrow_mems_by_policy(numa_maps: &str, allowed: &BTreeSet<usize>) -> Option<BTreeSet<usize>> {
    let line = numa_maps
        .lines()
        .find(|l| l.split_whitespace().any(|t| t == "stack"))
        .or_else(|| {
            numa_maps
                .lines()
                .find(|l| l.split_whitespace().any(|t| t == "heap"))
        })
        .or_else(|| numa_maps.lines().next())?;
    let (_, rest) = line.split_once(' ')?;
    let rest = rest.trim_start();
    let is_word = |kw: &str| {
        rest.strip_prefix(kw)
            .is_some_and(|t| t.is_empty() || t.starts_with(char::is_whitespace))
    };
    if is_word("default") || is_word("local") {
        return Some(allowed.clone());
    }
    let (is_interleave, tail) = [
        ("weighted interleave", true),
        ("interleave", true),
        ("prefer (many)", false),
        ("bind", false),
        ("prefer", false),
    ]
    .into_iter()
    .find_map(|(prefix, interleave)| rest.strip_prefix(prefix).map(|t| (interleave, t)))?;
    if !(tail.starts_with(':') || tail.starts_with('=')) {
        return None;
    }
    let token = tail.split_whitespace().next()?;
    let (flags, nodes_str) = token.split_once(':')?;
    if !flags.is_empty() {
        let flag_str = flags.strip_prefix('=')?;
        if flag_str.is_empty()
            || !flag_str
                .split('|')
                .all(|f| matches!(f, "static" | "balancing"))
        {
            return None;
        }
    }
    let pol_set: BTreeSet<usize> = parse_id_list(nodes_str)?.into_iter().collect();
    let eff: BTreeSet<usize> = allowed.intersection(&pol_set).copied().collect();
    Some(if is_interleave && eff.len() != 1 {
        BTreeSet::new()
    } else {
        eff
    })
}

fn resolve_allowed_mems(
    mems_list: Option<&str>,
    has_memory: Option<&str>,
    numa_maps: Option<&str>,
) -> Option<BTreeSet<usize>> {
    let mems: BTreeSet<usize> = parse_id_list(mems_list?)?.into_iter().collect();
    let hm: BTreeSet<usize> = parse_id_list(has_memory?)?.into_iter().collect();
    let allowed: BTreeSet<usize> = mems.intersection(&hm).copied().collect();
    narrow_mems_by_policy(numa_maps?, &allowed)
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
        for cpu in parse_id_list(&text)? {
            map.insert(cpu, node);
        }
    }
    (!map.is_empty()).then_some(map)
}

pub(super) fn discover_numa_nodes() -> NumaTopology {
    let quota = thread::available_parallelism().ok().map(usize::from);
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return NumaTopology {
            nodes: Vec::new(),
            ok: false,
            mems_ok: false,
            quota,
        };
    };
    let Some(allowed) = status_field(&status, "Cpus_allowed_list:").and_then(|s| parse_id_list(&s))
    else {
        return NumaTopology {
            nodes: Vec::new(),
            ok: false,
            mems_ok: false,
            quota,
        };
    };
    let mems_list = status_field(&status, "Mems_allowed_list:");
    let has_mem = fs::read_to_string("/sys/devices/system/node/has_memory").ok();
    let numa_maps = fs::read_to_string("/proc/self/numa_maps").ok();
    let allowed_mems = resolve_allowed_mems(
        mems_list.as_deref(),
        has_mem.as_deref(),
        numa_maps.as_deref(),
    );
    let mems_ok = allowed_mems.is_some();
    let Some(cpu_to_node) = read_cpu_to_node() else {
        return NumaTopology {
            nodes: Vec::new(),
            ok: false,
            mems_ok,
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
    let nodes: Vec<NumaNode> = nodes
        .into_iter()
        .map(|(id, cpus)| NumaNode {
            id,
            cpus,
            mem_allowed: allowed_mems.as_ref().is_some_and(|m| m.contains(&id)),
        })
        .collect();
    let valid = ok && !nodes.is_empty();
    NumaTopology {
        nodes,
        ok: valid,
        mems_ok,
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

pub(super) fn max_local_lps(
    nodes: &[NumaNode],
    shards: usize,
    usable: usize,
    require_local_mem: bool,
) -> usize {
    let lane_budget = usable.saturating_sub(1);
    let upper = lane_budget / shards;
    (1..=upper)
        .rev()
        .find(|&lps| {
            nodes
                .iter()
                .filter(|n| !require_local_mem || n.mem_allowed)
                .map(|n| n.cpus.len() / lps)
                .sum::<usize>()
                >= shards
        })
        .unwrap_or(0)
}

pub(super) fn plan_numa_cpus(
    nodes: &[NumaNode],
    shards: usize,
    lanes: usize,
    require_local_mem: bool,
) -> Result<CpuPlan> {
    ensure!(
        shards > 0 && lanes >= shards && lanes.is_multiple_of(shards),
        "invalid lane/shard layout: lanes={lanes}, shards={shards}"
    );
    let eligible: Vec<usize> = (0..nodes.len())
        .filter(|&k| !require_local_mem || nodes[k].mem_allowed)
        .collect();
    ensure!(
        !eligible.is_empty(),
        "no{} NUMA nodes with physical cores available",
        if require_local_mem {
            " memory-eligible"
        } else {
            ""
        }
    );
    let lps = lanes / shards;
    let ne = eligible.len();
    let mut cur = vec![0usize; nodes.len()];
    let mut shard_cpus = Vec::with_capacity(shards);
    let mut lane_cpus = Vec::with_capacity(lanes);
    for s in 0..shards {
        let node_idx = (0..ne)
            .map(|d| eligible[(s + d) % ne])
            .find(|&k| nodes[k].cpus.len() - cur[k] >= lps)
            .ok_or_else(|| {
                let caps: Vec<(usize, usize)> = eligible
                    .iter()
                    .map(|&k| (nodes[k].id, nodes[k].cpus.len()))
                    .collect();
                anyhow!(
                    "cannot place {shards} shard(s) x {lps} lane(s) on single{} NUMA nodes \
                     (eligible node (id, cores): {caps:?})",
                    if require_local_mem {
                        " memory-eligible"
                    } else {
                        ""
                    }
                )
            })?;
        let slice = &nodes[node_idx].cpus[cur[node_idx]..cur[node_idx] + lps];
        cur[node_idx] += lps;
        shard_cpus.push(Some(slice[0]));
        lane_cpus.extend(slice.iter().copied().map(Some));
    }
    let issuer_node = (0..nodes.len())
        .filter(|&k| nodes[k].cpus.len() > cur[k])
        .max_by_key(|&k| (nodes[k].cpus.len() - cur[k], k))
        .ok_or_else(|| {
            let total: usize = nodes.iter().map(|n| n.cpus.len()).sum();
            anyhow!(
                "cannot reserve a dedicated issuer physical core outside {lanes} lane(s) \
                 (total physical cores: {total})"
            )
        })?;
    let issuer_cpu = Some(nodes[issuer_node].cpus[cur[issuer_node]]);
    Ok(CpuPlan {
        shard_cpus,
        lane_cpus,
        issuer_cpu,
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
    let mk = |id, cpus: Vec<usize>, mem_allowed| NumaNode {
        id,
        cpus,
        mem_allowed,
    };
    let asym = vec![mk(0, vec![0, 1, 2], true), mk(1, vec![3], true)];
    ensure!(
        plan_numa_cpus(&asym, 2, 4, false).is_err(),
        "asymmetric [3,1] must reject 2 shards x 2 lanes"
    );
    let ok_asym = plan_numa_cpus(&asym, 2, 2, false)?;
    ensure!(
        ok_asym.shard_cpus == vec![Some(0), Some(3)]
            && ok_asym.lane_cpus == vec![Some(0), Some(3)]
            && ok_asym.issuer_cpu.is_some()
            && !ok_asym.lane_cpus.contains(&ok_asym.issuer_cpu),
        "unexpected asymmetric 2x1 plan"
    );

    let sym3 = vec![mk(0, vec![0, 1, 2], true), mk(1, vec![3, 4, 5], true)];
    ensure!(
        plan_numa_cpus(&sym3, 3, 6, false).is_err(),
        "symmetric [3,3] must reject 3 shards x 2 lanes"
    );
    let ok_sym3 = plan_numa_cpus(&sym3, 3, 3, false)?;
    ensure!(
        ok_sym3.shard_cpus == vec![Some(0), Some(3), Some(1)]
            && ok_sym3.issuer_cpu.is_some()
            && !ok_sym3.lane_cpus.contains(&ok_sym3.issuer_cpu),
        "unexpected symmetric 3x1 plan"
    );

    let partial = vec![
        mk(0, (0..32).collect(), true),
        mk(1, (32..48).collect(), true),
    ];
    ensure!(
        plan_numa_cpus(&partial, 2, 48, false).is_err(),
        "[32,16] must reject 2 shards x 24 lanes"
    );
    ensure!(
        max_local_lps(&partial, 2, 48, false) == 16,
        "expected max_local_lps=16 on [32,16] with 2 shards"
    );
    let ok_part = plan_numa_cpus(&partial, 2, 32, false)?;
    ensure!(
        ok_part.lane_cpus[..16]
            .iter()
            .all(|c| c.is_some_and(|x| x < 32))
            && ok_part.lane_cpus[16..]
                .iter()
                .all(|c| c.is_some_and(|x| x >= 32))
            && ok_part.issuer_cpu.is_some()
            && !ok_part.lane_cpus.contains(&ok_part.issuer_cpu),
        "expected each shard pinned to one NUMA node with distinct issuer"
    );

    let two_sock = vec![
        mk(0, (0..32).collect(), true),
        mk(1, (32..64).collect(), true),
    ];
    ensure!(
        max_local_lps(&two_sock, 1, 64, false) == 32,
        "1 shard fits 32 local lanes plus issuer on node 1"
    );
    ensure!(
        max_local_lps(&two_sock, 2, 64, false) == 31,
        "2 shards on 64 cores must leave a core for issuer"
    );
    let span_err = plan_numa_cpus(&two_sock, 1, 33, false)
        .err()
        .ok_or_else(|| anyhow!("1 shard x 33 lanes must not span 2 NUMA nodes"))?;
    ensure!(
        format!("{span_err:#}").contains("single NUMA nodes"),
        "expected single-node locality error, got: {span_err:#}"
    );
    let iss_err = plan_numa_cpus(&two_sock, 2, 64, false)
        .err()
        .ok_or_else(|| anyhow!("2 shards x 32 lanes on 64 cores leaves no issuer core"))?;
    ensure!(
        format!("{iss_err:#}").contains("dedicated issuer"),
        "expected issuer exhaustion error, got: {iss_err:#}"
    );
    let ok_2x31 = plan_numa_cpus(&two_sock, 2, 62, false)?;
    ensure!(
        ok_2x31.issuer_cpu.is_some() && !ok_2x31.lane_cpus.contains(&ok_2x31.issuer_cpu),
        "2x31 plan must reserve distinct issuer core"
    );

    let two_cores = vec![mk(0, vec![0, 1], true)];
    ensure!(
        max_local_lps(&two_cores, 1, 2, false) == 1
            && plan_numa_cpus(&two_cores, 1, 2, false).is_err(),
        "2 cores with 1 shard x 2 lanes leaves no issuer core"
    );
    let ok_1x1 = plan_numa_cpus(&two_cores, 1, 1, false)?;
    ensure!(
        ok_1x1.lane_cpus == vec![Some(0)] && ok_1x1.issuer_cpu == Some(1),
        "1 shard x 1 lane on 2 cores must pin issuer to core 1"
    );
    let four_cores = vec![mk(0, vec![0, 1, 2, 3], true)];
    ensure!(
        max_local_lps(&four_cores, 1, 4, false) == 3
            && plan_numa_cpus(&four_cores, 1, 4, false).is_err(),
        "4 single-node cores must reserve 1 core for issuer"
    );

    // CPUs restricted to node 1 while memory is restricted to node 0.
    let remote_mem = vec![mk(1, vec![32, 33, 34, 35], false)];
    ensure!(
        max_local_lps(&remote_mem, 1, 4, true) == 0
            && plan_numa_cpus(&remote_mem, 1, 3, true).is_err(),
        "numa-local-alloc must reject nodes without local memory eligibility"
    );
    ensure!(
        plan_numa_cpus(&remote_mem, 1, 3, false).is_ok(),
        "numa-local should still place on CPU-only-eligible node"
    );
    let mixed_mem = vec![mk(0, vec![0, 1], true), mk(1, vec![2, 3, 4], false)];
    let ok_mixed_cpu = plan_numa_cpus(&mixed_mem, 2, 4, false)?;
    ensure!(
        ok_mixed_cpu.shard_cpus == vec![Some(0), Some(2)]
            && ok_mixed_cpu.lane_cpus == vec![Some(0), Some(1), Some(2), Some(3)]
            && ok_mixed_cpu.issuer_cpu == Some(4),
        "numa-local must succeed on [2,3] when memory filtering is disabled"
    );
    let mixed_err = plan_numa_cpus(&mixed_mem, 2, 4, true)
        .err()
        .ok_or_else(|| anyhow!("numa-local-alloc must exclude memory-ineligible node 1"))?;
    ensure!(
        format!("{mixed_err:#}").contains("single memory-eligible NUMA nodes"),
        "expected memory-eligibility error, got: {mixed_err:#}"
    );
    let ok_mixed_2x1 = plan_numa_cpus(&mixed_mem, 2, 2, true)?;
    ensure!(
        ok_mixed_2x1.shard_cpus == vec![Some(0), Some(1)]
            && ok_mixed_2x1.lane_cpus == vec![Some(0), Some(1)]
            && ok_mixed_2x1.issuer_cpu == Some(2),
        "numa-local-alloc must skip ineligible node 1 and keep both shards on node 0"
    );
    let ok_mixed = plan_numa_cpus(&mixed_mem, 1, 2, true)?;
    ensure!(
        ok_mixed.lane_cpus == vec![Some(0), Some(1)] && ok_mixed.issuer_cpu == Some(2),
        "numa-local-alloc must place shard on memory-eligible node 0"
    );

    let both = BTreeSet::from([0usize, 1]);
    ensure!(
        narrow_mems_by_policy("7fff0000 default stack anon=1", &both) == Some(both.clone())
            && narrow_mems_by_policy("7fff0000 local stack anon=1", &both) == Some(both.clone())
            && narrow_mems_by_policy("7fff0000 bind:0 stack anon=1", &both)
                == Some(BTreeSet::from([0]))
            && narrow_mems_by_policy("7fff0000 bind=static:0 stack anon=1", &both)
                == Some(BTreeSet::from([0]))
            && narrow_mems_by_policy("7fff0000 prefer:1 stack anon=1", &both)
                == Some(BTreeSet::from([1]))
            && narrow_mems_by_policy("7fff0000 prefer (many):0-1 stack anon=1", &both)
                == Some(both.clone())
            && narrow_mems_by_policy("7fff0000 interleave:0-1 stack anon=1", &both)
                == Some(BTreeSet::new())
            && narrow_mems_by_policy("7fff0000 interleave:0 stack anon=1", &both)
                == Some(BTreeSet::from([0]))
            && narrow_mems_by_policy("7fff0000 weighted interleave:0-1 stack anon=1", &both)
                == Some(BTreeSet::new()),
        "unexpected mempolicy filtering result"
    );
    ensure!(
        narrow_mems_by_policy("", &both).is_none()
            && narrow_mems_by_policy("7fff0000 unknown:0 stack anon=1", &both).is_none()
            && narrow_mems_by_policy("7fff0000 bind stack anon=1", &both).is_none()
            && narrow_mems_by_policy("7fff0000 bind:bad stack anon=1", &both).is_none()
            && narrow_mems_by_policy("7fff0000 bind=relative:0 stack anon=1", &both).is_none()
            && narrow_mems_by_policy("7fff0000 default2 stack anon=1", &both).is_none()
            && narrow_mems_by_policy("7fff0000 bindfoo:0 stack anon=1", &both).is_none(),
        "unrecognized or malformed mempolicy must return None"
    );
    ensure!(
        resolve_allowed_mems(Some("0-1"), Some("0-1"), None).is_none()
            && resolve_allowed_mems(Some("0-1"), None, Some("7fff0000 default stack")).is_none()
            && resolve_allowed_mems(Some("0-1"), Some("0-1"), Some("7fff0000 mystery:0 stack"))
                .is_none()
            && resolve_allowed_mems(Some("0-1"), Some("0-1"), Some("7fff0000 bind:0 stack"))
                == Some(BTreeSet::from([0])),
        "resolve_allowed_mems failed to require readable, recognized policy"
    );
    let unreadable_policy_topo = NumaTopology {
        nodes: vec![mk(1, vec![32, 33, 34, 35], false)],
        ok: true,
        mems_ok: false,
        quota: Some(4),
    };
    ensure!(
        unreadable_policy_topo
            .check_timed(Placement::NumaLocalAlloc)
            .is_err()
            && unreadable_policy_topo
                .check_timed(Placement::NumaLocal)
                .is_ok()
            && unreadable_policy_topo
                .check_timed(Placement::Unpinned)
                .is_ok(),
        "timed numa-local-alloc must reject unreadable/unrecognized memory policy"
    );
    Ok(())
}
