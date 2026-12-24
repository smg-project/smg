//! Zero-`unsafe` Linux NUMA topology discovery, CPU pinning, `VmHWM`, and shard construction.

use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    fmt, fs, io,
    path::Path,
    process::Command,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    thread,
};

use anyhow::{anyhow, bail, ensure, Context, Result};
use clap::{Parser, ValueEnum};
use kv_index::{ChainBlockMap, ContentHash, SequenceHash, ShardedChainIndex, StoredBlock};

use super::cli::{Args, MAX_LANES, MAX_SHARDS};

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
    pub(super) fn check_placement(&self, placement: Placement) -> Result<()> {
        if placement == Placement::Unpinned {
            return Ok(());
        }
        ensure!(
            self.ok,
            "Linux NUMA/CPU topology unavailable for --placement {}",
            placement.as_str()
        );
        if placement == Placement::NumaLocalAlloc {
            ensure!(
                self.mems_ok,
                "Linux NUMA memory policy/eligibility unavailable or unrecognized for --placement {}",
                placement.as_str()
            );
        }
        Ok(())
    }

    pub(super) fn check_timed(&self, placement: Placement) -> Result<()> {
        self.check_placement(placement).with_context(|| {
            format!(
                "cannot satisfy --placement {} under --bench",
                placement.as_str()
            )
        })
    }

    pub(super) fn resolve_lanes(
        &self,
        placement: Placement,
        shards: usize,
        explicit_lanes: Option<usize>,
        bench: bool,
    ) -> Result<usize> {
        ensure!(
            (1..=MAX_SHARDS).contains(&shards),
            "shard count {shards} outside 1..={MAX_SHARDS}"
        );
        if let Some(requested) = explicit_lanes {
            ensure!(
                (1..=MAX_LANES).contains(&requested),
                "requested lanes {requested} outside 1..={MAX_LANES}"
            );
        }
        let phys: usize = self.nodes.iter().map(|n| n.cpus.len()).sum();
        let usable = phys.min(self.quota.unwrap_or(usize::MAX));
        let is_local = placement != Placement::Unpinned;
        let require_local_mem = placement == Placement::NumaLocalAlloc;
        let def_l = if bench {
            if is_local {
                max_local_lps(&self.nodes, shards, usable, require_local_mem).saturating_mul(shards)
            } else {
                let cap = if self.ok {
                    usable
                } else {
                    self.quota.unwrap_or(shards + 1)
                };
                (cap.saturating_sub(1).min(MAX_LANES) / shards) * shards
            }
        } else if is_local && self.ok && (!require_local_mem || self.mems_ok) {
            let cap = usable.min(4.max(shards).saturating_add(1));
            let lps = max_local_lps(&self.nodes, shards, cap, require_local_mem);
            if lps > 0 {
                lps * shards
            } else {
                shards
            }
        } else {
            let cap = self.quota.unwrap_or(4).min(4);
            (cap.max(shards) / shards) * shards
        };
        if bench && is_local && explicit_lanes.is_none() {
            let node_caps: Vec<(usize, usize, bool)> = self
                .nodes
                .iter()
                .map(|n| (n.id, n.cpus.len(), n.mem_allowed))
                .collect();
            ensure!(
                def_l >= shards,
                "cannot place {shards} shard(s) + 1 issuer NUMA-locally under --bench \
                 (placement={}, nodes(id,cores,mem)={node_caps:?}, quota={:?})",
                placement.as_str(),
                self.quota
            );
        }
        let lanes = (explicit_lanes.unwrap_or(def_l).max(shards) / shards) * shards;
        if bench {
            if let Some(q) = self.quota {
                ensure!(
                    lanes < q,
                    "requested {lanes} lane(s) + 1 issuer exceeds available CPU parallelism {q}"
                );
            }
        }
        Ok(lanes)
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

fn collapse_output(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes)
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("; ")
}

fn read_tid_from(path: &Path) -> Result<String> {
    let link = fs::read_link(path).with_context(|| format!("failed to read {}", path.display()))?;
    link.file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| anyhow!("invalid {} target {}", path.display(), link.display()))
}

fn check_pin_output(
    program: &str,
    cpu: usize,
    tid: &str,
    success: bool,
    status: &dyn fmt::Display,
    stderr: &[u8],
    stdout: &[u8],
) -> Result<()> {
    if success {
        return Ok(());
    }
    let detail = collapse_output(stderr);
    let detail = if detail.is_empty() {
        collapse_output(stdout)
    } else {
        detail
    };
    if detail.is_empty() {
        bail!("`{program} -cp {cpu} {tid}` exited with {status}");
    }
    bail!("`{program} -cp {cpu} {tid}` failed ({status}): {detail}");
}

fn run_taskset(program: &str, cpu: usize, tid: &str) -> Result<()> {
    let cpu_arg = cpu.to_string();
    let out = Command::new(program)
        .args(["-cp", &cpu_arg, tid])
        .output()
        .with_context(|| format!("failed to launch `{program} -cp {cpu} {tid}`"))?;
    check_pin_output(
        program,
        cpu,
        tid,
        out.status.success(),
        &out.status,
        &out.stderr,
        &out.stdout,
    )
}

fn pin(cpu: usize) -> Result<()> {
    let tid = read_tid_from(Path::new("/proc/thread-self"))?;
    run_taskset("taskset", cpu, &tid)
}

fn apply_pin_with(
    role: &str,
    cpu: Option<usize>,
    strict_pin: bool,
    pin_fn: impl FnOnce(usize) -> Result<()>,
) -> Result<(bool, Option<String>)> {
    match cpu {
        Some(c) => match pin_fn(c) {
            Ok(()) => Ok((true, None)),
            Err(err) => {
                let err = err.context(format!("failed to pin {role} to cpu {c}"));
                if strict_pin {
                    Err(err)
                } else {
                    Ok((false, Some(format!("{err:#}"))))
                }
            }
        },
        None => {
            ensure!(!strict_pin, "missing CPU assignment for {role}");
            Ok((false, None))
        }
    }
}

pub(super) fn apply_pin(
    role: &str,
    cpu: Option<usize>,
    strict_pin: bool,
) -> Result<(bool, Option<String>)> {
    apply_pin_with(role, cpu, strict_pin, pin)
}

fn max_local_lps(
    nodes: &[NumaNode],
    shards: usize,
    usable: usize,
    require_local_mem: bool,
) -> usize {
    if shards == 0 {
        return 0;
    }
    let lane_budget = usable.saturating_sub(1).min(MAX_LANES);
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

type BuildJobOut = Result<(ShardedChainIndex, bool, Option<String>)>;

fn build_shard_group(n: usize, max_w: usize, cpu: Option<usize>, strict_pin: bool) -> BuildJobOut {
    let (pinned, pin_err) = apply_pin("index builder", cpu, strict_pin)?;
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
    Ok((idx, pinned, pin_err))
}

fn build_index_with(
    shards: usize,
    max_w: usize,
    pm: Placement,
    shard_cpus: &[Option<usize>],
    strict_pin: bool,
    mut spawn: impl for<'s, 'e> FnMut(
        &'s thread::Scope<'s, 'e>,
        usize,
        Box<dyn FnOnce() -> BuildJobOut + Send>,
    ) -> io::Result<thread::ScopedJoinHandle<'s, BuildJobOut>>,
) -> Result<(Vec<ShardedChainIndex>, bool, Option<String>)> {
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
        let mut hs = Vec::with_capacity(jobs.len());
        for (i, (n, x)) in jobs.into_iter().enumerate() {
            let task: Box<dyn FnOnce() -> BuildJobOut + Send> =
                Box::new(move || build_shard_group(n, max_w, x, strict_pin));
            match spawn(sc, i, task) {
                Ok(h) => hs.push(h),
                Err(e) => {
                    for h in hs {
                        let _ = h.join();
                    }
                    return Err(e)
                        .with_context(|| format!("failed to spawn index builder thread {i}"));
                }
            }
        }
        let mut out = Vec::with_capacity(hs.len());
        let mut ok = true;
        let mut first_pin_err = None::<String>;
        let mut first_err = None;
        for h in hs {
            match h.join() {
                Ok(Ok((idx, p, perr))) => {
                    out.push(idx);
                    ok &= p;
                    if first_pin_err.is_none() {
                        first_pin_err = perr;
                    }
                }
                Ok(Err(e)) => _ = first_err.get_or_insert(e),
                Err(_) => {
                    _ = first_err.get_or_insert_with(|| anyhow!("index builder thread panicked"));
                }
            }
        }
        if let Some(e) = first_err {
            return Err(e);
        }
        Ok((out, ok, first_pin_err))
    })
}

pub(super) fn build_index(
    shards: usize,
    max_w: usize,
    pm: Placement,
    shard_cpus: &[Option<usize>],
    strict_pin: bool,
) -> Result<(Vec<ShardedChainIndex>, bool, Option<String>)> {
    build_index_with(shards, max_w, pm, shard_cpus, strict_pin, |sc, _, task| {
        thread::Builder::new().spawn_scoped(sc, task)
    })
}

fn self_test_pin_diagnostics() -> Result<()> {
    let tid_err = read_tid_from(Path::new("/proc/smg-nonexistent-thread-self"))
        .err()
        .ok_or_else(|| anyhow!("missing /proc/thread-self must fail"))?;
    let tid_msg = format!("{tid_err:#}");
    ensure!(
        tid_msg.contains("failed to read /proc/smg-nonexistent-thread-self"),
        "missing thread-self context: {tid_msg}"
    );
    let launch_err = run_taskset("smg-nonexistent-taskset-bin", 3, "42")
        .err()
        .ok_or_else(|| anyhow!("missing taskset binary must fail"))?;
    let launch_msg = format!("{launch_err:#}");
    ensure!(
        launch_msg.contains("failed to launch `smg-nonexistent-taskset-bin -cp 3 42`"),
        "missing taskset launch context: {launch_msg}"
    );
    let stderr_err = check_pin_output(
        "taskset",
        7,
        "1234",
        false,
        &"exit status: 1",
        b"taskset: failed to set pid 1234's affinity: Invalid argument\n",
        b"pid 1234's current affinity list: 0-3\n",
    )
    .err()
    .ok_or_else(|| anyhow!("non-zero taskset must fail"))?;
    let stderr_msg = format!("{stderr_err:#}");
    ensure!(
        stderr_msg.contains("exit status: 1")
            && stderr_msg.contains("failed to set pid 1234's affinity: Invalid argument"),
        "missing taskset stderr context: {stderr_msg}"
    );
    let stdout_err = check_pin_output(
        "taskset",
        7,
        "1234",
        false,
        &"exit status: 1",
        b"",
        b"affinity denied\n",
    )
    .err()
    .ok_or_else(|| anyhow!("non-zero taskset with stdout must fail"))?;
    ensure!(
        format!("{stdout_err:#}").contains("affinity denied"),
        "missing stdout fallback: {stdout_err:#}"
    );
    let bare_err = check_pin_output("taskset", 7, "1234", false, &"exit status: 1", b"", b"")
        .err()
        .ok_or_else(|| anyhow!("non-zero taskset without output must fail"))?;
    ensure!(
        format!("{bare_err:#}").contains("exited with exit status: 1"),
        "missing exit status fallback: {bare_err:#}"
    );
    check_pin_output("taskset", 7, "1234", true, &"exit status: 0", b"", b"")?;

    let strict_err = apply_pin_with("index builder", Some(5), true, |_| Err(anyhow!("denied")))
        .err()
        .ok_or_else(|| anyhow!("strict apply_pin must propagate error"))?;
    let strict_msg = format!("{strict_err:#}");
    ensure!(
        strict_msg.contains("failed to pin index builder to cpu 5")
            && strict_msg.contains("denied"),
        "strict apply_pin dropped cause: {strict_msg}"
    );
    let (smoke_ok, smoke_reason) = apply_pin_with("lane 2", Some(5), false, |_| {
        Err(anyhow!("missing taskset"))
    })?;
    ensure!(
        !smoke_ok
            && smoke_reason
                .as_deref()
                .is_some_and(|m| m.contains("failed to pin lane 2 to cpu 5")
                    && m.contains("missing taskset")),
        "smoke apply_pin dropped fallback cause: ok={smoke_ok}, reason={smoke_reason:?}"
    );
    ensure!(
        apply_pin_with("lane 0", Some(5), true, |_| Ok(()))? == (true, None)
            && apply_pin_with("lane 0", None, false, |_| Ok(()))? == (false, None)
            && apply_pin_with("lane 0", None, true, |_| Ok(()))
                .err()
                .is_some_and(|e| format!("{e:#}").contains("missing CPU assignment for lane 0")),
        "unexpected apply_pin_with boundary behavior"
    );
    Ok(())
}

fn self_test_auto_lane_cap() -> Result<()> {
    let mk = |id, cpus: Vec<usize>, mem_allowed| NumaNode {
        id,
        cpus,
        mem_allowed,
    };
    let big_2node = NumaTopology {
        nodes: vec![
            mk(0, (0..1024).collect(), true),
            mk(1, (1024..2048).collect(), true),
        ],
        ok: true,
        mems_ok: true,
        quota: Some(2048),
    };
    let big_1node = NumaTopology {
        nodes: vec![mk(0, (0..2048).collect(), true)],
        ok: true,
        mems_ok: true,
        quota: Some(2048),
    };
    let no_topo_big = NumaTopology {
        nodes: Vec::new(),
        ok: false,
        mems_ok: false,
        quota: Some(2048),
    };

    let unpinned_1 = big_2node.resolve_lanes(Placement::Unpinned, 1, None, true)?;
    let unpinned_3 = big_2node.resolve_lanes(Placement::Unpinned, 3, None, true)?;
    let no_topo_1 = no_topo_big.resolve_lanes(Placement::Unpinned, 1, None, true)?;
    let local_1 = big_1node.resolve_lanes(Placement::NumaLocal, 1, None, true)?;
    let local_3 = big_2node.resolve_lanes(Placement::NumaLocalAlloc, 3, None, true)?;
    ensure!(
        unpinned_1 == MAX_LANES
            && unpinned_3 == (MAX_LANES / 3) * 3
            && no_topo_1 == MAX_LANES
            && local_1 == MAX_LANES
            && local_3 == (MAX_LANES / 3) * 3,
        "automatic lane sizing must cap at {MAX_LANES} before shard rounding \
         (got unpinned_1={unpinned_1}, unpinned_3={unpinned_3}, no_topo_1={no_topo_1}, \
         local_1={local_1}, local_3={local_3})"
    );
    ensure!(
        max_local_lps(&big_1node.nodes, 1, 2048, false) == MAX_LANES
            && max_local_lps(&big_2node.nodes, 3, 2048, true) == MAX_LANES / 3,
        "max_local_lps must respect MAX_LANES"
    );
    for lanes in [unpinned_1, unpinned_3, local_1, local_3] {
        let s = lanes.to_string();
        ensure!(
            Args::try_parse_from(["mooncake_numa_replay", "--lanes", &s])
                .is_ok_and(|a| a.lanes == Some(lanes)),
            "auto-selected lanes={lanes} must be accepted by --lanes"
        );
    }
    plan_numa_cpus(&big_1node.nodes, 1, local_1, false)?;
    plan_numa_cpus(&big_2node.nodes, 3, local_3, true)?;

    let normal = NumaTopology {
        nodes: vec![
            mk(0, (0..32).collect(), true),
            mk(1, (32..64).collect(), true),
        ],
        ok: true,
        mems_ok: true,
        quota: Some(64),
    };
    ensure!(
        normal.resolve_lanes(Placement::Unpinned, 1, None, true)? == 63
            && normal.resolve_lanes(Placement::NumaLocal, 2, None, true)? == 62
            && big_2node
                .resolve_lanes(Placement::Unpinned, 0, None, true)
                .is_err()
            && big_2node
                .resolve_lanes(Placement::Unpinned, MAX_SHARDS + 1, None, true)
                .is_err()
            && big_2node
                .resolve_lanes(Placement::Unpinned, 1, Some(MAX_LANES + 1), true)
                .is_err(),
        "normal core counts must remain uncapped below MAX_LANES and out-of-range inputs must fail"
    );
    Ok(())
}

fn self_test_build_index_spawn_error() -> Result<()> {
    let err0 = build_index_with(1, 8, Placement::Unpinned, &[None], false, |_, _, _| {
        Err(io::Error::new(
            io::ErrorKind::WouldBlock,
            "pids.max reached",
        ))
    })
    .err()
    .ok_or_else(|| anyhow!("refused builder thread 0 must return Err"))?;
    let msg0 = format!("{err0:#}");
    ensure!(
        msg0.contains("failed to spawn index builder thread 0")
            && msg0.contains("pids.max reached"),
        "builder spawn error dropped context: {msg0}"
    );

    let first_done = Arc::new(AtomicBool::new(false));
    let mut attempts = 0usize;
    let err1 = build_index_with(
        3,
        8,
        Placement::NumaLocalAlloc,
        &[None, None, None],
        false,
        |sc, idx, task| {
            attempts += 1;
            if idx == 1 {
                return Err(io::Error::new(io::ErrorKind::WouldBlock, "EAGAIN"));
            }
            let done = Arc::clone(&first_done);
            thread::Builder::new().spawn_scoped(sc, move || {
                let out = task();
                done.store(true, Ordering::SeqCst);
                out
            })
        },
    )
    .err()
    .ok_or_else(|| anyhow!("refused builder thread 1 must return Err"))?;
    let msg1 = format!("{err1:#}");
    ensure!(
        msg1.contains("failed to spawn index builder thread 1")
            && msg1.contains("EAGAIN")
            && attempts == 2
            && first_done.load(Ordering::SeqCst),
        "partial builder spawn failure mishandled (attempts={attempts}, first_done={}, msg={msg1})",
        first_done.load(Ordering::SeqCst)
    );

    let (idxs, _, _) = build_index(2, 8, Placement::NumaLocalAlloc, &[None, None], false)?;
    ensure!(
        idxs.len() == 2,
        "expected 2 built shards, got {}",
        idxs.len()
    );
    Ok(())
}

pub(super) fn self_test_numa_plan() -> Result<()> {
    let mk = |id, cpus: Vec<usize>, mem_allowed| NumaNode {
        id,
        cpus,
        mem_allowed,
    };
    let asym = vec![mk(0, vec![0, 1, 2, 3, 4], true), mk(1, vec![5, 6], true)];
    let asym_err = plan_numa_cpus(&asym, 2, 6, false)
        .err()
        .ok_or_else(|| anyhow!("asymmetric [5,2] must reject 2 shards x 3 lanes"))?;
    ensure!(
        format!("{asym_err:#}").contains("single NUMA nodes"),
        "expected single-node locality error on [5,2], got: {asym_err:#}"
    );
    let ok_asym = plan_numa_cpus(&asym, 2, 2, false)?;
    ensure!(
        ok_asym.shard_cpus == vec![Some(0), Some(5)]
            && ok_asym.lane_cpus == vec![Some(0), Some(5)]
            && ok_asym.issuer_cpu.is_some()
            && !ok_asym.lane_cpus.contains(&ok_asym.issuer_cpu),
        "unexpected asymmetric 2x1 plan"
    );

    let sym3 = vec![
        mk(0, vec![0, 1, 2, 3, 4], true),
        mk(1, vec![5, 6, 7, 8, 9], true),
    ];
    let sym3_err = plan_numa_cpus(&sym3, 3, 9, false)
        .err()
        .ok_or_else(|| anyhow!("symmetric [5,5] must reject 3 shards x 3 lanes"))?;
    ensure!(
        format!("{sym3_err:#}").contains("single NUMA nodes"),
        "expected single-node locality error on [5,5], got: {sym3_err:#}"
    );
    let ok_sym3 = plan_numa_cpus(&sym3, 3, 3, false)?;
    ensure!(
        ok_sym3.shard_cpus == vec![Some(0), Some(5), Some(1)]
            && ok_sym3.issuer_cpu.is_some()
            && !ok_sym3.lane_cpus.contains(&ok_sym3.issuer_cpu),
        "unexpected symmetric 3x1 plan"
    );

    let partial = vec![
        mk(0, (0..32).collect(), true),
        mk(1, (32..48).collect(), true),
    ];
    let part_err = plan_numa_cpus(&partial, 2, 34, false)
        .err()
        .ok_or_else(|| anyhow!("[32,16] must reject 2 shards x 17 lanes"))?;
    ensure!(
        format!("{part_err:#}").contains("single NUMA nodes"),
        "expected single-node locality error on [32,16], got: {part_err:#}"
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
    self_test_pin_diagnostics()?;
    self_test_auto_lane_cap()?;
    self_test_build_index_spawn_error()?;
    Ok(())
}
