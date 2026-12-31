# kv_index: the KV-event index behind cache-aware routing

Cache-aware routing tracks which worker holds which prefix of every prompt by indexing block-hash
events from vLLM and SGLang. The engine servicer relays those ZMQ events over gRPC
`SubscribeKvEvents` into `ChainIndex`, which scores each worker's leading-block overlap for routing.

This document covers the index in this crate, the servicer relay that feeds it, and the gateway
routing and recovery layer around it. For benchmark suites and flags, see `benches/README.md`.

```text
Engines (vLLM / SGLang ZMQ)
    |  stored / evicted / cleared block hashes per scheduler step
    v
Engine Servicer Relay (gRPC SubscribeKvEvents)
    |  normalize, hash-check, history, snapshots, replay, pushed loads
    v
Worker / Gateway KvIndex (ChainIndex)
    |  lock-free prefix-overlap scoring per worker
    v
Cache-Aware Policy / Grand Central
```

## At-a-glance highlights

- **Pure reads:** `18.99M score_into/s` (`p50 = 0.48 µs`, `p99 = 0.58 µs`) on 10 physical cores
  (1 shard, all-512-worker shared 32-block prefix).
- **Reads beside writers:** `0.585 µs p99` (`14.6M R/s` + `126.9M W blk/s`) under `5R+4W`
  concurrent write load on 1 shard.
- **Sharded write ingest:** `1.27B blk/s` (`14.40M bat/s`, `p99 = 1.59 µs`) across 10 shards on
  88-block shared batches (`92%–98%` linear scaling).
- **20 GiB RSS capacity:** up to `370M` live distinct blocks (`373M` fleet memberships; `1,779` /
  `7,118 TiB` equivalent 70B HBM) on long runs.
- **Lock-free readers:** lookups take no locks, write no shared memory, and allocate
  nothing via `score_into` using seqlock-validated, bounds-checked arena reads.

## Contents

- [Why a chain index](#why-a-chain-index)
- [ChainIndex architecture](#chainindex-architecture)
- [Performance and memory](#performance-and-memory)
- [The servicer relay](#the-servicer-relay)
- [Gateway routing and recovery](#gateway-routing-and-recovery)
- [Flags, settings, and metrics](#flags-settings-and-metrics)
- [Routing evidence per request](#routing-evidence-per-request)
- [Testing without engines](#testing-without-engines)

## Why a chain index

Until 1.7, this crate shipped `PositionalIndexer` (removed in 2.0), mapping `(position, content hash)`
to holding workers and probing once per block. Early commits fixed its non-exact jump search against
the reference indexer to verify every position, exposing three bottlenecks:

- **Per-block pointer chasing:** every lookup paid one dependent memory access per request block.
- **Growing holder sets:** each entry's per-position worker set grew with every worker holding it.
- **Per-block locked writes:** every store or removal wrote a hash map once per block under a shard
  lock.

In a fleet sharing long prefixes—where many workers store the same chain, requests span hundreds of
blocks, and engines evict and re-store at serving rate—all three bottlenecks compound at once.

## ChainIndex architecture

`ChainIndex` (`src/chain_index.rs`) stores engine block-hash chains run-length compressed inside an
integer-indexed arena.

### Chains, runs, and coverage

Every stored block names its parent, so each worker's blocks form chains and a fleet's chains form
a trie keyed by block hash. `ChainIndex` compresses that trie into **runs**: maximal consecutive
stretches on one chain whose set of holding workers is identical at every position.

- **Shared hashes:** each position stores one content hash and one engine hash, shared by every
  worker that holds it.
- **Coverage bitset + partial table:** each run holds a coverage bitset (one bit per worker slot)
  plus a table of partial holders—`(worker, cutoff)` entries for workers holding a prefix of the
  run. A worker is in the bitset or in the partial table, never both.
- **Split-free state transitions:** a tail eviction lowers a cutoff or moves a full holder to the
  partial table; a prefix join adds a partial entry; a decode extending to the end of the run
  promotes the worker back to the bitset.
- **Partial-table bound:** past `16` partial holders, the run splits at their median cutoff (where
  the arena and run slab have room), promoting holders at or past the cut to full coverage bits.
  The partial table stays small, and a fleet-shared prompt head becomes its own bitset-covered run.

### Children at any offset and exact holes

Diverging chains attach without fragmenting hot prompt runs, keeping trie shape stable under churn.

- **Offset-keyed children:** a diverging chain becomes a child keyed by `(offset, next block hash)`
  in the run's open-addressing child table in the arena, so even a root with tens of thousands of
  children inserts in constant time.
- **Churn without boundaries:** private decode blocks diverge at the prompt's last block and vanish
  on eviction without leaving split boundaries in the prompt chain.
- **Only three cases split a run:**
  1. A **hole** (a worker evicted a middle block of a chain it otherwise keeps, genuinely changing
     coverage at that position).
  2. A **stale parent** (a store whose parent sits inside a run).
  3. A run exceeding **`16` partial holders**.
- **Exact holes:** because coverage is uniform within a run, evicting a middle block removes
  coverage only for the piece holding it. Lookups stop at the hole for that worker—matching what
  the engine would serve—and a later store from the hole onward heals it.

### Lock-free reads

Lookups walk from the root, compare request content hashes against each run (one compare loop per
run, not one probe per block), and AND the alive set with run coverage. Each worker scores the
position where it drops out, applying its partial cutoff when present.

- **Zero locks and zero shared writes:** readers take no locks, store to no shared memory, and
  allocate only the result map (or nothing at all through `score_into`).
- **Seqlock-validated arena reads:** run headers, hash arrays, and child tables live in an arena
  addressed by integer IDs. Readers load a run's window (hash array, base, length, coverage,
  partial table, child entry) under a seqlock version re-checked after the reads, so a split,
  growth, unlink, or reuse of the run is atomic to a reader.
- **Safe stale reads:** values observed before the version check are clamped and probed with bounds
  checks, never raw-indexed.

### Per-run locking for writers

Store walks descend through runs under their versions and lock one run at a time only when mutating
it (join, promotion, split, in-place append to a worker's own leaf with one lock and no allocation,
or new child).

- **Lock-free child publication:** a new child is claimed in the child table by compare-and-swap
  and published with a release store, so a new chain takes no lock on the root.
- **Retry on split:** a walk whose plan is invalidated by a concurrent split gives up and restarts
  from the parent block.
- **Matching by content:** a store shares a run's blocks up to the first whose content hash differs
  and continues in a child run from there, whatever engine hashes the blocks carry. A wrong content
  under a known engine hash therefore changes only its sender's scores.
- **Lock-free recycling and size classes:** dead run headers, reference-counted hash arrays (shared
  across runs left by a split), and child tables return to lock-free free lists. Run IDs carry a
  generation so stale pointers to reused IDs are recognized. Hash arrays use size classes a quarter
  of an octave apart with best-fit search, wasting at most a quarter of their words to their class.

### Event lanes and work stealing

Events of one worker must apply in engine order, so the worker is the unit of scheduling.

- **Lane map (`src/lane_map.rs`):** each lane keeps an open-addressing table from engine hash to
  `(run, offset)` for its owned workers, storing parallel `u64` mixed keys and packed `u32` values
  (`12 B/slot` compact, widening to `BlockRef` at `16 B/slot` when needed).
- **Probing and prefetching:** uses no tag array, keyed home slots, linear probing, backward-shift
  deletion (no tombstones under steady churn), and home-slot prefetching a few keys ahead so one
  event's cache misses overlap.
- **Lane pool (`src/lane_pool.rs`):** gives every worker a bounded FIFO queue and puts workers with
  queued events on exactly one lane's ready list. Any lane can steal a whole ready worker from a
  busy lane, or from a stopped lane once a worker's backlog behind it is `steal_after` deep.
- **Non-blocking backpressure:** `enqueue` never blocks and never drops; at the cap, the event
  returns to the producer, which holds its cursor. Lanes are the caller's threads, so a harness
  keeps its pinning and accounting.

### Multi-shard scaling (`ShardedChainIndex`)

`ShardedChainIndex` (`src/sharded.rs`) holds one complete `ChainIndex` per shard, written only by
the lanes assigned to it.

- **Disjoint ownership:** each worker ID encodes its shard, so stores and removals go directly to
  that worker's shard.
- **Exact union on reads:** lookups probe every shard's root, walk the shards holding the request's
  first block, and report each worker once. Disjoint worker sets guarantee the union matches a
  single index's answer regardless of shard assignment.
- **Single-shard parity and NUMA isolation:** one shard is `ChainIndex` behind one indirection,
  byte for byte. On multi-socket machines, one shard per memory node eliminates every cache line
  that event lanes on different nodes would otherwise write in common.

### Memory layout and lifecycle

- **Block hashes:** `16 B` per distinct block on a chain (content hash + engine hash, rounded to an
  arena size class with an 8-word minimum), shared by every worker holding it.
- **Run slab:** `48 B` slab slot (`32 B` reader-hot `Run` header + `16 B` writer-side `RunWriter`
  in parallel arrays) plus coverage words (`1` word while `<= 64` workers are interned, expanding
  new and touched slab chunks to `max_workers.div_ceil(64)` words from worker 65).
- **Child tables:** one open-addressing table per branching run, allocated in the word arena.
- **Removal map:** `12 B` compact (`16 B` wide) `ChainBlockMap` slot kept by each lane per held
  block.
- **Retention:** the index holds exactly what engines report—nothing ages or is pruned. Removals
  drop live entries and return freed runs, hash arrays, and child tables to lock-free free lists. A
  worker's lane-map buffers stay at their high-water mark until its clear or removal; `8 MiB` arena
  chunks and slab chunks stay allocated until the index is dropped.

### Reference exactness and guardrails

- **Literal reference (`src/reference.rs`):** a single-threaded reference indexer tracks each
  worker's blocks by engine hash and `(position, content hash)` with reaching prefix hashes, places
  stores after their parent, forgets on removal or clear, and scores longest prefixes position by
  position.
- **Replay equivalence:** every indexer in this crate is a function of the event stream and must
  equal `ReferenceIndexer` on content and every score after any replay. `tests/` and `benches/`
  check this on seeded hole corpora, concurrent lanes with worker replacement, and churn; the
  gateway's tests (`model_gateway`) replay generated engine streams through its own apply path.
- **Guardrail tests:** confirm that a burst of lookups leaves counters and content unchanged, and
  that a clear and removal return every arena word except the root's child table to a free list.

## Performance and memory

All figures below were measured on 10 pinned physical cores and sized against a 20 GiB RSS budget.

### Test environment and pinning

- **Hardware and pinning:** 2 × AMD EPYC 7B13 (32 physical cores/socket), pinned to **10 distinct
  physical cores on Socket 1 (NUMA node 1), zero SMT siblings** (`taskset -c 50-59`; 100% local
  anonymous pages, `N0=0` verified via `/proc/self/numa_maps`).
- **Build and measurement:** Linux, glibc allocator, bench profile (`opt-level = 3`, `lto = "thin"`,
  `codegen-units = 1`; the shipped release profile uses `lto = "fat"`). Two-clock `Instant::now()`
  overhead (`p50 = 30 ns`, `p99 = 31 ns`) is kept inside all reported latencies.
- **Revisions:** the 10-core / 20 GiB throughput and memory sweep ran on SMG `main` `2a8743669`
  (`2a8743669abd9c5e1cc27d5fabc6b9c54f9b10e4`). `read_tail` was re-measured on `316751731`
  (`3167517311af29e2848602ee9233c4819542a324`, after `#13660` split `Run` and `RunWriter` into
  parallel arrays with identical `48 B/run` slab size).
- **Production defaults:** `model_gateway` and `smg-grand-central` currently use **1 shard,
  `max_workers = 1024`**.

### Throughput and tail latency

All runs use 10 pinned physical cores (`max_workers = 1024`; `read_tail` reserves 1 core for its
driver thread). Each `apply_stored` or `apply_removed` call counts as one batch.

#### Pure reads

| Workload | 1-Shard Ops/s | 1-Shard p50 / p99 | 10-Shard Ops/s | 10-Shard p50 / p99 |
| --- | --- | --- | --- | --- |
| Stock `reads` (`10T`, 88-blk, 20 holders)* | `15.1M/s` (`~100%` linear) | — | — | — |
| Localized (`10R`, 256-blk, 512w, 8 holders/chain) | `17.79M/s` (`4.55B blk/s`) | `0.51 / 0.72 µs` | `15.24M/s` (`3.90B blk/s`) | `0.58 / 0.95 µs` |
| All-512w shared, 32-blk (`10R`, `score_into`) | **`18.99M/s`** | **`0.48 / 0.58 µs`** | `8.52M/s` | `1.12 / 1.60 µs` |
| All-512w shared, 32-blk (`10R`, `find_matches`) | `1.31M/s` | `7.45 / 10.80 µs` | `0.93M/s` | `10.40 / 14.59 µs` |
| All-512w shared, 256-blk (`10R`, `score_into`) | **`16.42M/s`** | **`0.56 / 0.69 µs`** | `4.50M/s` | `2.11 / 3.61 µs` |
| All-512w shared, 256-blk (`10R`, `find_matches`) | `1.28M/s` | `7.55 / 11.28 µs` | `0.85M/s` | `11.52 / 15.61 µs` |

*\*Stock `reads` 10-thread linear scaling: `~100%` vs `token_tree` (`5.1%`) and `string_tree` (`11.4%`).*

#### Mixed reads + writes and read tail

| Workload | 1-Shard Read | 1-Shard Write | 8–10-Shard Read | 8–10-Shard Write |
| --- | --- | --- | --- | --- |
| Stock `read_tail` (`5R+4W`, 88-blk shared, `316751731`)* | `14.6M/s` (`p50 0.23`, **`p99 0.585 µs`**) | `126.9M blk/s` | — | — |
| `8R + 2W`, shared hot chain (512w, 88-blk) | `7.80M/s` (`p99 1.37 µs`) | `993k bat/s` (`87.4M blk/s`, `p99 6.11 µs`) | `4.22M/s` (`p99 2.67 µs`, `10S`) | `1.86M bat/s` (`163.4M blk/s`, `p99 1.86 µs`, `10S`) |
| `2R + 8W`, shared hot chain (512w, 88-blk) | `1.96M/s` (`p99 1.36 µs`) | `1.14M bat/s` (`100.3M blk/s`, `p99 42.09 µs`) | `0.66M/s` (`p99 3.89 µs`, `8S`) | **`9.71M bat/s`** (`854.7M blk/s`, `p99 1.55 µs`, `8S`) |
| `8R + 2W`, divergent chains (512w, 88-blk) | `22.45M/s` (`p99 0.67 µs`) | `1.06M bat/s` (`93.6M blk/s`, `p99 3.62 µs`) | `18.13M/s` (`p99 0.84 µs`, `10S`) | `1.45M bat/s` (`127.7M blk/s`, `p99 2.46 µs`, `10S`) |
| `2R + 8W`, divergent chains (512w, 88-blk) | `4.38M/s` (`p99 0.97 µs`) | `2.26M bat/s` (`199.3M blk/s`, `p99 13.56 µs`) | `2.35M/s` (`p99 2.02 µs`, `10S`) | `7.15M bat/s` (`629.4M blk/s`, `p99 2.31 µs`, `10S`) |

*\*Additional `read_tail` points on 1 shard (`316751731`): `5R+4W` `p99.9 = 0.80–0.87 µs`; `8R+1W` `p99 = 0.510 µs`; `7R+2W` `p99 = 0.520 µs`.*

#### Pure writes

| Workload (`10W`) | 1-Shard Throughput / p99 | 10-Shard Throughput / p99 | Speedup |
| --- | --- | --- | --- |
| 88-blk batches, shared chain | `1.26M bat/s` (`110.7M blk/s`), `p99 50.88 µs` | **`14.40M bat/s` (`1.267B blk/s`), `p99 1.59 µs`** | `11.4×` ops, `32×` lower p99 |
| 88-blk batches, disjoint chains | `2.35M bat/s` (`206.6M blk/s`), `p99 28.11 µs` | **`12.38M bat/s` (`1.089B blk/s`), `p99 1.52 µs`** | `5.3×` ops, `18×` lower p99 |
| 32-blk batches, shared chain | `1.55M bat/s` (`49.5M blk/s`), `p99 44.52 µs` | **`28.99M bat/s` (`927.6M blk/s`), `p99 0.57 µs`** | `18.7×` ops, `78×` lower p99 |
| 32-blk batches, disjoint chains | `2.57M bat/s` (`82.2M blk/s`), `p99 39.19 µs` | **`22.52M bat/s` (`720.8M blk/s`), `p99 0.77 µs`** | `8.8×` ops, `51×` lower p99 |

#### Key takeaways

- **Trie walks vs. map allocation:** on prefixes held by all 512–1,024 workers, **92–93% of
  `find_matches` time** goes to allocating and inserting into `OverlapScores`
  (`FxHashMap<u32, u32>`), not walking `ChainIndex` (`score_into` runs `13–15×` faster at
  `0.48–0.56 µs` p50 on 1 shard).
- **Lock-free reads under writer load:** splitting writer state (`RunWriter`) away from reader-hot
  fields (`Run`) in `#13660` cut `read_tail` `5R+4W` lookup `p99` on 1 shard from `0.815 µs` down
  to **`0.585 µs`**. On divergent chains (`8R+2W` through `2R+8W`), lookup `p99` stays
  `0.67–0.97 µs` on 1 shard and `0.84–2.02 µs` on 10 shards.
- **Sharding trade-off:** 10 shards scale 10-writer ingest to `92%–98%` linear (`1.27B blk/s` on
  88-blk batches, `28.99M bat/s` on 32-blk batches—`11.4×–18.7×` higher throughput and `32×–78×`
  lower write `p99` on the shared chain, `5.3×–8.8×` and `18×–51×` on disjoint chains), while
  localized lookups add `70 ns` at p50 (`230 ns` at p99) for empty-shard root probes.

### Memory footprint and 20 GiB RSS capacity

Per-block footprint varies ~5× by workload shape across three components:

1. **`WordArena` (`8 MiB` chunks):** two `AtomicU64` arrays per run (`content` + `engine` hashes)
   behind 1 shared header word (2 single-header arrays if a pair outgrows a chunk), minimum class
   8 words each (`1 + 2 × 8 = 17` words = `136 B/run` floor even on 4-block runs), plus
   open-addressing child tables (`>= 48 B`) on branching runs.
2. **`RunSlab` (`1,024`-run chunks):** `32 B Run + 16 B RunWriter = 48 B/run` plus coverage
   words—`1` word (`56 B/run` total) while `<= 64` workers are interned, expanding new chunks (and
   lazily extending touched existing chunks) to `16` words (`176 B/run` total at
   `max_workers = 1024`) from the 65th worker.
3. **Per-worker `ChainBlockMap`:** parallel `keys` + `vals` doubling at 3/4 load—**`12 B/slot`
   compact** while `run_id < 2^20` (`1,048,576`) and `offset < 4096`, permanently widening to
   **`16 B/slot` wide** (`21.3–42.7 B` per held block at 37.5%–75% load) past those bounds.

Net RSS (`VmRSS` minus harness generator overhead, `cap_refusals = 0`) scales linearly across
4×–20× pushes and stays flat under saturated LRU churn:

- **Linear pushes:** `long-unique` `21.2 B/blk` arena+slab up to `207.8M` live blocks (`11.26 GiB`
  RSS); `multiturn-branch` `128.9 B/live` at `42.8M` live blocks; `short-4blk-branch` `214.0 B/live`
  at `28.0M` live blocks.
- **Saturated churn (`benches/churn`):** `+0 MiB` arena chunk growth across 2M–2.4M requests in
  both tail-first and hash/hole eviction modes.

Each row below reports the ceiling set by its **first binding limit** (`20 GiB` RSS, the compact
lane-map transition at `2^20` runs/shard, or—in the earlier 64-root measurement—the `12,582,912`
root-child cap):

| Workload (`max_workers = 1024`, 1S unless noted) | Workers | Measured Net RSS (`B/live` / `B/mem`) | First Binding Limit | Reachable Distinct `blocks_live` | Reachable Fleet Memberships | Fleet HBM (`5` / `20 MiB/blk`, 70B 16t / 64t) |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| **Long runs** (`128–256b`, 5% share, compact lmap) | 64–1024 | `43.6` / `42.3` | Compact lmap (`< 2^20` runs, `~8.0 GiB`; widens to next row) | `~198M` | `~204M` | `~972` / `~3,887 TiB` |
| **Long runs** (`128–256b`, wide lmap, `208M` push) | 512 | `58.1` / `57.5` | `20 GiB` RSS | **`370M`** | **`373M`** | `1,779` / `7,118 TiB` |
| **Long runs** (worst sawtooth, wide lmap @ 37.5% load) | 512 | `~74` / `~73` | `20 GiB` RSS | **`~290M`** | **`~294M`** | `~1,402` / `~5,608 TiB` |
| **Multi-turn branching** (`4–16b + 4 dec`, 1.42× share) | 64 | `105.4` / `74.3` | `20 GiB` RSS | **`204M`** | **`289M`** | `1,378` / `5,510 TiB` |
| **Multi-turn branching** (`4–16b + 4 dec`, 1.54×–1.62× share) | 512–1024 | `128.7–128.9` / `79.5–83.6` | `20 GiB` RSS | **`167M`** | **`257M–270M`** | `1,225–1,288` / `4,901–5,150 TiB` |
| **Multi-turn branching, 10 shards** (`<= 64w/shard`, `-21%` RSS at `17.3M` mem) | 512 | `68.2`† / **`66.3`** | Compact lmap (`< 2^20` runs/shard, `~5.4 GiB`; widens past this) | `~84M`† | `~87M` | `~414` / `~1,656 TiB` |
| **Adversarial unique 4-block** (`4–4b`, 0% share) | 512–1024 | `136.8–139.2` / `136.8–139.2` | Measured at 64 roots (`12.58M` cap, `~6.4–6.5 GiB`); needs re-measure at 512 roots‡ | **`50.3M`** | **`50.3M`** | `240` / `960 TiB` |
| **Adversarial 4-block + holes** (`4–4b`, 50% share, `28M` push) | 512 | `214.0` / `87.6` | Measured at 64 roots (`12.58M` cap, `~14.5 GiB`); needs re-measure at 512 roots‡ | **`~73M`** | **`~178M`** | `~848` / `~3,393 TiB` |

Capacity notes:

- **† 10-shard RSS savings (`<= 64` workers/shard):** at 10 shards and 512 workers (`17.28M` fleet
  memberships, `~209k` runs/shard), each shard holds 51–52 workers (`56 B/run` 1-word slab instead
  of `176 B/run`, cutting slab RAM `3.27×`) and `< 2^20` runs (`12 B/slot` compact lane maps),
  cutting total `VmRSS` by **21%** (`1,134.5` vs `1,437.9 MiB`).
- **† 10-shard widening past `2^20` runs/shard:** past `~84M` summed `blocks_live` / `~87M`
  memberships (at the measured `8.05`-block mean run length, `~5.4 GiB` RSS), lane maps widen to
  `16 B/slot`, so `66.3 B/mem` does not carry linearly to 20 GiB (the 1-word slab saving persists).
  `blocks_live` sums per-shard distinct blocks, so cross-shard shared prefixes count once per shard.
- **‡ Adversarial 4-block rows:** those two rows were measured under the prior 64-root layout
  (`12,582,912` root-child cap). With 512 dedicated root shards (`512 × 196,608 = 100,663,296`
  aggregate root-table capacity, bounded earlier by the `67,108,863` usable run-slab slots), the
  root-child cap no longer binds first; those rows need re-measuring against `20 GiB` RSS and
  the slab limit (at `214.0` / `87.6 B`, `20 GiB` RSS holds up to `100M` distinct blocks / `245M`
  memberships, `1,169` / `4,677 TiB` HBM).

### Caveats and operational limits

- **Monotonic HWM on `apply_removed`:** `WordArena` `8 MiB` chunks, `RunSlab` chunks, and
  per-worker `ChainBlockMap` buffers never shrink on `apply_removed`. Freed runs, hash arrays, and
  child tables return to lock-free `SegQueue` free lists (`98.5%–100%` of `arena_bytes` free after
  full eviction, with `~3–7%` transient RSS for free-list blocks).
- **Releasing buffers:** only `apply_cleared` or `remove_worker` drops `ChainBlockMap` buffers
  (glibc `munmap`s maps `>= 4–16 MiB` immediately; smaller maps stay in the glibc heap until reused
  or `malloc_trim`), and arena/slab chunks stay allocated until the index is dropped. Size memory
  budgets for **peak burst HWM plus lane-map doubling headroom**, not steady-state average.
- **65th-worker slab step:** interning the 65th worker (`id = 64`) on a shard switches new
  `RunChunk`s (and lazily extends existing 1-word chunks on writes from workers `>= 64`) from `1`
  coverage word (`56 B/run`) to `max_workers.div_ceil(64)` words (`176 B/run` at
  `max_workers = 1024`), a `3.14×` slab step on short runs.
- **Wide lane-map step (`2^20` runs or `4096` offset):** reaching `run_id = 1,048,576` (`2^20`) or
  `offset >= 4096` permanently widens affected workers' `ChainBlockMap` from `12` to `16 B/slot`
  (`+33%` lane-map RAM).
- **Per-shard hard caps:** stores past any limit below are declined with
  `ApplyError::ArenaCapReached` and increment `cap_refusals`:
  - **Per-run child cap:** `196,608` live children (`2^18` table slots at 3/4 load), giving
    `512 × 196,608 = 100,663,296` aggregate root-child capacity across 512 root shards (bounded
    earlier by the `67,108,863` usable run-slab slots below) and `196,608` distinct live
    continuations off any single hot shared prefix (such as a system prompt) on one shard.
  - **Run slab cap:** `RUN_DIR × RUN_CHUNK = 2^26 = 67,108,864` run slots per shard (`1` reserved
    at slot `0`, leaving `67,108,863` usable non-root run IDs; the 512 root shards live in
    dedicated slots outside the slab), which can bind before the arena on hole-heavy short-run
    workloads.
  - **Arena and single-run caps:** `WordArena` caps at `32 GiB` (`4,096 × 8 MiB` chunks) per shard,
    and a single run caps at `815,559` blocks.
- **1-shard shared-prefix write ceiling:** concurrent writers on one hot chain saturate at
  `~1.0–1.87M batches/s` (`~87–165M blk/s`, write `p99` `30–51 µs` at 5–10 writers). Sharding
  lifts this ceiling at the cost of `~2–3×` slower globally hot lookups (`2.67–3.89 µs p99`) and
  cross-shard hash duplication under heavy fleet-wide sharing.
- **Not covered here:** end-to-end gateway costs (ZMQ/gRPC decode, normalization, copy-counting,
  request hashing, policy scoring), cross-NUMA penalties (all runs pinned to one socket), and
  non-glibc allocators (`jemalloc` / `mimalloc`).

### Reproducing the stock benchmarks

Pin to 10 distinct idle physical cores on one NUMA socket (no SMT siblings):

```bash
CPUS=50-59  # replace with 10 physical cores on one socket of your host

taskset -c "$CPUS" cargo bench -p kv-index --bench reads -- --threads 10 --millis 1000
taskset -c "$CPUS" cargo bench -p kv-index --bench read_tail -- --readers 5 --writers 0,1,4 --millis 1000
taskset -c "$CPUS" cargo bench -p kv-index --bench read_tail -- --readers 8 --writers 0,1 --millis 1000
taskset -c "$CPUS" cargo bench -p kv-index --bench read_tail -- --readers 7 --writers 2 --millis 1000
taskset -c "$CPUS" cargo bench -p kv-index --bench applies -- --threads 10 --millis 500
taskset -c "$CPUS" cargo bench -p kv-index --bench churn -- \
  --workers 512 --max-workers 1024 --shards 1 --chains 120000 \
  --min-chain-len 4 --max-chain-len 16 --share 0.75 --cache-blocks 4096 \
  --decode-blocks 4 --free-order tail-first --requests 4000000 \
  --sample-every-requests 400000 --no-reference
```

See `benches/README.md` for `mooncake_replay`, Criterion micro-benchmarks (`throughput_bench`,
`match_insert`), and all churn flags.

## The servicer relay

Each servicer relays one engine's ZMQ publisher into `SubscribeKvEvents`
(`crates/engine_servicer/src/kv_events.rs`, `kv_wire.rs`, `kv_history.rs`, `kv_state.rs`,
`engine_hash.rs`, `load_tracker.rs`; the Python servicers mirror the decoding and normalization in
`smg_grpc_servicer/kv_relay.py`, without the history or state snapshot).

### Wire decoding, normalization, and hash checking

- **Wire layouts:** decodes both engine layouts (tagged maps and older tag-first arrays) into one
  model; an unreadable field drops only that event, not the batch.
- **Filtering and tiers:** per stream, keeps only local, engine-managed blocks of the
  main-attention cache group, maps medium to a tier (`device`, `host`, `disk`, `external`), and
  drops placeholders, unaligned stores, and self-referencing stores (counting every drop by reason).
- **Bigram folding and namespaces:** folds speculative-decoding bigram pages to their tokens and
  carries the cache namespace (LoRA name, cache salt) on every store and down the parent chain.
- **Physical copy counting:** forwards stores and removals one-for-one. The gateway counts physical
  copies per worker, rank, and tier so vLLM duplicate copies and SGLang host copies evict a block
  only when no copy remains.
- **Hash check (`SMG_KV_EVENT_HASH_CHECK`):** optionally rehashes every admitted store using the
  engine's own algorithm (vLLM's `sha256_cbor` chain or SGLang's per-page SHA-256 chain) and counts
  matches, mismatches, and unverifiable blocks so algorithm, seed, or page-size drift appears as a
  rate rather than silent misses.

### History, resume, and publisher restarts

- **Subscription lifetime:** subscribes once at servicer start for its lifetime
  (`SMG_KV_EVENT_RELAY_START=lazy` defers subscribing until the first gateway connects).
- **Replay window:** keeps the last `SMG_KV_EVENT_HISTORY_BATCHES` batches within
  `SMG_KV_EVENT_HISTORY_BYTES` under the publisher's own sequence numbers, serves subscriber cursors
  from it, and asks the engine's replay socket for sequences its own socket missed.
- **Out-of-range cursors:** a cursor below the window, beyond the newest sequence, or before relay
  start receives `OUT_OF_RANGE`, causing the gateway to clear and resubscribe from zero.
- **Publisher restarts:** detected by rules that hold on every wire—(1) sequence moves backwards on
  the socket, (2) the engine's startup clear arrives under a passed sequence, or (3) the counter is
  back at `0` or `1` under a larger cursor. Each ends live streams with `DATA_LOSS` and starts a
  new incarnation.

### State snapshots

The relay folds the engine's live blocks per rank, tier, and hash from the stream it relays. When a
subscription from zero arrives and history no longer starts at the publisher's first batch, the
relay streams a state snapshot so a fresh gateway starts with the engine's full resident cache.

- **Chunk format and handoff:** chunks are marked `KvSnapshotChunk`; chunk 0 begins with a clear,
  followed by parent-first stores with original fields and consecutive sequence numbers ending at
  the relay's cursor, cut atomically under the batch-admission lock. Live events continue from the
  next sequence with no gap and no duplicate.
- **Off-thread copy:** only the cut runs in the subscribe call. The copy executes on the blocking
  pool in steps of `16k` slots (each a short hold of that lock), copying any slot changed before
  its step as it stood at the cut.
- **Snapshot sharing:** subscribers from zero arriving while a snapshot is built or served share it
  and receive each rank's window since its cut after the chunks.
- **Invalidation:** a subscriber starts its own snapshot if a restart happened since the cut, the
  window no longer reaches back to it, a rank's unknown count changed since it (making the chunks'
  `unknown_before` stale), or the build failed.

### Slow joiner and paged replay

Because a ZMQ subscriber misses events published before joining, the relay replays from zero at
start, after a detected publisher restart, and when a zero-cursor subscription finds it empty. Any
prefix missing from replay is marked in the snapshot, keeping that rank degraded until resync.

- **Paged replay:** a vLLM replay ROUTER on ZMQ's default 1,000-message send high-water mark (vLLM
  before v0.33) drops what exceeds the mark in its single-burst answer, end marker included. The
  relay therefore requests one page at a time—each starting after the last batch earlier pages
  brought—and relays each page as it arrives.
- **Termination and budget:** an end marker on a page under the mark ends replay. One replay (all
  page waits included) takes at most `4` replay timeouts and `64` pages, and a gap's replay stops
  at the gap's end.
- **Cut-short start replay:** if a page fails or goes silent, the budget runs out, or a page starts
  past where the previous page stopped (because the engine's buffer rolled between them), replay is
  not resumed—a later page could come from a restarted engine. The remainder is filled as the gap
  before the next live batch.
- **Buffer roll handling:** a roll is not marked lost immediately since the live socket may still
  hold skipped batches. The page that showed the roll is dropped and requested again during that
  gap fill, so blocks evicted in between become holes.
- **Idle engine after cut-short replay:** until the next live batch, the missing tail is not
  marked:
  - If replay reached back to the publisher's first batch, the window reads as whole and a
    subscriber from zero receives that prefix from history without the tail and without a degraded
    mark.
  - Otherwise, the subscriber receives a snapshot marking what lies before the replay's start as
    unknown, but not the tail.
- **Duplicate vs. restart:** a live batch already brought by replay is a duplicate only if its
  payload matches byte for byte. Any other payload under that sequence—including a counter back at
  `0` or `1` and the sequence the replay ended on—is a restart.

### Pushed loads

- **Load-bearing stream:** each servicer installs a load source over its own `GetLoads` figures and
  attaches load to every batch a subscriber receives. While the publisher is quiet, the stream
  sends load-only batches on change and as a heartbeat (`1 s`, backing off to `5 s`).
- **vLLM derived fields:** vLLM servicers derive queued uncached token-work, generation throughput,
  and hit rate from forwarded requests—the fields drained by the gateway's expected-wait score.

## Gateway routing and recovery

### Index integration and per-rank admission

- **One index, one type:** `KvIndex` (`model_gateway/src/kv_events/index_backend.rs`) holds
  `ChainIndex` while keeping the operations the monitor and policy used before. An in-gateway
  exactness test replays generated engine streams and a synthetic hole corpus through the monitor's
  own apply path into both the index and `ReferenceIndexer`.
- **Per-rank admission:** keeps one cursor per `(worker, dp_rank)`:
  - Contiguous batches apply; duplicates skip.
  - A gap triggers one replay request and is otherwise settled: a small gap keeps blocks and a
    large gap clears the worker; either way the rank stays degraded until a publisher restart, a
    complete snapshot, a reset, or an indexed effective cache clear on a shared-DP row or a
    standalone row where no other counted rank is live or degraded. A rank counts if the row
    indexes its batches; on a row pinned to another rank, rank 0 counts from its first unranked
    batch until a complete snapshot, a reset or a publisher restart starts the row over (unranked
    batches of that snapshot or of the new life count). On a standalone row where another counted
    rank is live or degraded, a large gap in batches the row indexes also marks each such rank
    degraded, and a cache clear lifts none of them.
  - Publisher restarts clear worker state and leave a standalone row's other ranks clean, except
    counted ranks already heard in the new incarnation, which are degraded; on a row pinned to
    another rank, rank 0 is one only if it sent an unranked batch in that incarnation. A restart
    seen on a ranked batch the row does not index keeps its blocks; if it is rank 0's and rank 0
    counts, rank 0 is degraded where the row holds any and stops counting where it holds none.
  - `OUT_OF_RANGE` and `DATA_LOSS` reset everything; snapshot chunks apply as a resync. An abandoned
    snapshot leaves its blocks in place: once live batches resume with no new snapshot, each counted
    rank that was live or degraded before it, or that it had a chunk of, is degraded.

### Liveness beside the health check

A dead or restarted worker fails every stream on its connection immediately. A silent worker fails
at the keepalive timeout (pings every `30 s`, answered within `10 s`—faster pings draw a
`too_many_pings` GOAWAY from engines' grpc-core servers) or at the next poll deadline.

- **`unreachable` veto:** sets an `unreachable` veto after a connection failure on the KV stream or
  load poll once the worker has gone `--worker-stall-secs` without any contact, or after
  `--worker-stale-secs` without any contact from a worker whose KV stream pushes load records.
- **`wedged` veto:** vetoes a worker holding requests and a growing queue without producing a token
  for `--worker-wedge-secs` (the clock starts at first dispatch; the bound stretches to the
  in-flight prefill).
- **New-shape kernel grace:** while a worker handles a prompt longer than any it has answered, the
  wedge bound widens outright to the `120 s` cap (engines meeting a new shape may compile a kernel
  first; this grace arms no veto and lifts none).
- **Re-admission and health:** re-admits a worker on its first contact with a closed circuit
  breaker and never touches health status.
- **Steering, never refusing:** when every candidate is vetoed, the request routes to the
  least-loaded ready worker among them.

### Warm-up, overload protection, and selection layer

- **Warm-up slice (classic default; opt-in under `--grand-central on`):** a worker that just became routable, or whose index is thin against the fleet's
  (`--worker-warmup-thin-ratio`), receives a share of cache-miss traffic (plus one cache hit in
  `--worker-warmup-divert-every` while thin) until its index grows, keeping an empty index from
  starving while other workers hold prompts.
- **Protection by default:** classic routing and prefill/decode pairs have overload steering by
  default (8 waiting requests, 0.8 KV usage); plain workers under `--grand-central on` omit both
  unless `--worker-overload-protection` or a threshold flag is given. A worker at or above
  `--worker-overload-waiting-requests` or `--worker-overload-token-usage` is skipped while another
  worker is under them; a fleet uniformly over them routes to its least-loaded worker. Shedding
  stays opt-in (`--worker-overload-shed`).
- **Overload steering exceptions:** a cache-aware prefill pool of a prefill/decode pair is balanced
  by its spill gate instead, and a regular request placed by `consistent_hashing` via its routing
  key stays on its ring owner—neither is steered by overload thresholds unless
  `--worker-overload-shed` is set.
- **Selection layer:** worker selection runs through the cost-function selection layer
  (`model_gateway/src/policies/cost/`), whose default reproduces the existing cache-aware decision;
  event-driven requests hash under their cache namespace.
- **Completion reporting:** while a policy books dispatches (`--selection-accounting-ttl-ms > 0`),
  every request's end reaches the placing policy via the worker's load guard on every path and
  booked state reconciles with live in-flight counts each poll (until a policy acting on completion
  is registered, completions are reported to none).

## Flags, settings, and metrics

### Gateway flags

| Flag | Default | Purpose |
| --- | --- | --- |
| `--worker-stall-secs` | `2` | Seconds without any contact (load poll, probe, KV event, response) after which a connection failure on the KV stream or load poll sets an `unreachable` veto |
| `--worker-wedge-secs` | `3` | Duration holding requests with a growing queue and no tokens produced before a `wedged` veto |
| `--worker-stale-secs` | `15` | Seconds without any contact from a worker whose KV stream pushes load records before an `unreachable` veto (`0` disables) |
| `--worker-warmup-secs` | `60` (off under GC unless set to a positive off-default value) | Warm-up window after a worker becomes routable |
| `--worker-warmup-share` | `0.25` | Share of cache-miss traffic directed to warming or thin workers |
| `--worker-warmup-blocks` | `1024` | Block growth threshold to exit warm-up |
| `--worker-warmup-thin-ratio` | `0.5` | Index size ratio vs. fleet below which a worker receives the warm-up slice |
| `--worker-warmup-divert-every` | `8` | One cache hit in this many is diverted to a thin worker (`0` disables) |
| `--worker-overload-protection` | `on` (unset on GC plain) | Enable overload steering on both thresholds |
| `--disable-worker-overload-protection` | `off` | Disable worker overload protection |
| `--worker-overload-waiting-requests` | `8` (unset on GC plain) | Waiting-request threshold for overload steering |
| `--worker-overload-token-usage` | `0.8` (unset on GC plain) | Token-usage threshold for overload steering |
| `--worker-overload-shed` | `off` | Opt-in shedding on overload (also subjects a cache-aware PD prefill pool and keyed `consistent_hashing` requests to overload thresholds) |
| `--selection-policy` | `cache-aware-default` | Cost-function selection policy (`model_gateway/src/policies/cost/`) |
| `--selection-accounting-ttl-ms` | `0` | Dispatch-booking TTL; `> 0` enables completion reporting and per-poll in-flight reconciliation |
| `--load-monitor-interval` | `10` | Fallback `GetLoads` poll interval (seconds); polls only workers whose KV stream pushed no load within the interval |

### Servicer environment variables

| Env Var | Default | Purpose |
| --- | --- | --- |
| `SMG_KV_EVENT_HISTORY_BATCHES` | `10,000` | Maximum relayed batches retained in replay history |
| `SMG_KV_EVENT_HISTORY_BYTES` | `256 MiB` | Maximum bytes retained in replay history |
| `SMG_KV_EVENT_RELAY_START` | eager (servicer start) | Set to `lazy` to defer subscribing to the engine until the first gateway connects |
| `SMG_KV_EVENT_HASH_CHECK` | off | Set to `sglang` or `vllm-sha256-cbor` to rehash admitted stores and count matches, mismatches, and unverifiable blocks |

### Metrics

#### Index size and memory

| Metric | Description |
| --- | --- |
| `smg_kv_index_lookup_seconds{index}` | Prefix-lookup latency per index |
| `smg_kv_index_blocks{worker}` | Indexed blocks held per worker |
| `smg_kv_index_memberships` | Total worker-block memberships per model |
| `smg_kv_index_entries` | Distinct entries (blocks on a chain) per model |
| `smg_kv_index_runs_live` | Live runs in `ChainIndex` |
| `smg_kv_index_blocks_live` | Distinct live blocks in `ChainIndex` |
| `smg_kv_index_arena_bytes` | Bytes `WordArena` has handed out (hash arrays, child tables, and free lists included) |
| `smg_kv_index_arena_free_bytes` | Freed `WordArena` bytes sitting on free lists |
| `smg_kv_index_arena_chunk_bytes` | Whole `8 MiB` chunks held from the allocator (retained once taken) |
| `smg_kv_index_slab_bytes` | Bytes `RunSlab` holds from the allocator |
| `smg_kv_index_moved_hashes` | Cumulative stores that moved a held engine hash to another place in `ChainIndex` |
| `smg_kv_index_engine_conflicts` | Cumulative stored blocks whose engine hash differed from the one `ChainIndex` held for that block (can overcount when a concurrent walk restarts) |
| `smg_kv_index_cap_refusals` | Stores declined because a run's child table or hash array would outgrow an arena chunk, or the arena or run slab is at its end |

#### Event stream and liveness

| Metric | Description |
| --- | --- |
| `smg_kv_event_apply_seconds{worker}` | Time to apply one KV-event batch to the index, per worker |
| `smg_kv_event_blocks_total{worker,op}` | Blocks named by applied KV events, by worker and operation |
| `smg_kv_event_parentless_stores_total{worker}` | Stores whose parent block was not held for the worker (placed from root) |
| `smg_kv_event_sub_block_stores_total{worker}` | Stores narrower than the worker's block of record (a hybrid engine's prefix entries at its hash granularity), left out of the index |
| `smg_kv_event_cap_refused_stores_total{worker}` | Store events the index declined at an arena cap |
| `smg_kv_event_cap_refused_blocks_total{worker}` | Blocks left out by cap-refused stores |
| `smg_kv_event_batches_total{disposition}` | KV-event batches by disposition |
| `smg_kv_event_gaps_total{outcome}` | Sequence gaps by settlement outcome |
| `smg_kv_event_resyncs_total{reason}` | Stream rank resyncs by trigger reason |
| `smg_kv_event_lag_seconds` | Event batch age when applied (omits relay snapshot chunks and replayed batches) |
| `smg_kv_event_degraded_ranks` | Ranks currently marked degraded: their indexed blocks may be incomplete or stale |
| `smg_kv_event_subscriptions_total` | Total KV-event stream subscriptions |
| `smg_worker_stalled{reason}` | Active liveness veto on a worker (`unreachable`, `wedged`); not a transport cooldown, which `smg_worker_state` counts as `unreachable` |
| `smg_worker_stall_transitions_total` | Times a liveness veto was set on a worker |
| `smg_worker_overload_fallback_total` | Requests routed via overload fallback when all candidates exceed thresholds |

#### Selection and TTFT

| Metric | Description |
| --- | --- |
| `smg_policy_inflight_reconciled_total{policy}` | Bookings released at the per-poll in-flight reconciliation because their completion never arrived |
| `smg_cache_aware_policy_branch_total{selection,branch}` | Cache-aware decision branches (`selection` is `cache-aware-default`, or `engine` for a policy-engine placement) |
| `smg_cache_aware_match_ratio{selection}` | Matched prefix ratio (`selection` as above) |
| `smg_selection_decisions_total{selection,outcome}` | Prefill or single-worker picks of a tree or event decision against the deepest prefix held by any candidate read in the tree/index (excluding what accounting only predicts): `miss`, `deepest_holder`, `shallower_holder`, `non_holder`, or `not_deepest` (when only deepest holders or a sample were gathered, so the pick's own prefix is unknown). Counts picks, including a pick replaced by a later pass of the same request |
| `smg_selection_time_to_first_token_seconds{model,selection,outcome}` | On the gRPC router, streamed answer's first token under the outcome class of the prompt's pick (single worker or pair's prefill; decode picks record neither this nor decision counts; `model` matches `smg_router_ttft_seconds`) |

## Routing evidence per request

Two independent opt-in switches on the gateway expose dispatch evidence, and a per-request header
enables capture on a single request without a restart.

### Structured trace logs

- **`SMG_CACHE_TRACE=1`:** logs full dispatch evidence as one `INFO` line (target
  `smg::cache_trace`, field `evidence`) containing IDs, candidates with load and health, scores,
  gates, and the policy's prediction (several KB per request on a large fleet). Failed requests log
  a `Cache routing failure` line the same way.
- **Sampling and size bound:** `SMG_CACHE_TRACE_SAMPLE=N` keeps one line in `N`;
  `SMG_CACHE_TRACE_MAX_BYTES=B` drops per-candidate lists from lines longer than `B` bytes while
  keeping the decision record.
- **Address redaction:** every row names workers by address with userinfo masked and query cut.

### Response header (`x-smg-cache-trace`)

`SMG_CACHE_TRACE_HEADER=1` returns the decision record of the dispatch that produced the response
in `x-smg-cache-trace` on every response (with no log line), letting clients compare predicted
overlap against the engine's `usage.prompt_tokens_details.cached_tokens`.

The header is a single JSON object of at most `2048` ASCII bytes (omitted when larger) with one
`selections` entry per worker selection of that dispatch:

```json
{"schema": 1, "root_id": "<x-request-id>", "dispatch_id": "<uuid>", "attempt": 0,
 "engine_ids": ["<request id the engine saw>"], "engine_ids_complete": true, "truncated": false,
 "selections": [{"policy": "cache_aware", "origin": "policy", "worker": "grpc://10.0.0.7:50051",
   "prediction": {"source": "event_index_overlap", "branch": "event_hit",
                  "overlap_blocks": 4, "request_blocks": 6, "block_size": 128}}]}
```

- **`attempt`:** counts the request's dispatches from `0`.
- **`origin`:** `policy` or the routing-key branch that placed the request.
- **`worker`:** URL of the chosen worker (the last entry is the response's
  `x-smg-routed-worker-id`, sent when started with `--debug-headers`).
- **`prediction`:** policy estimate for that worker—`overlap_blocks` of `request_blocks` on the
  event index, or `matched_units` of `input_units` with `credited_units` expected cached on the
  approximate tree.

### Behavior under Grand Central (`--grand-central on`)

When Grand Central places the request, each candidate list it picked from becomes one entry, with
four differences:

- **`origin`** is `engine`, regardless of which engine rule placed the request.
- **`prediction`** is `null`.
- **`policy`** is the profile that picked:
  - Under the gateway's own routing settings, entries read like classic ones (a pair's side uses
    that side's policy, and an entry whose profile the engine does not name—such as one with no
    worker—uses the policy from settings).
  - Under a supplied policy document, `policy` is the profile's own name, or empty where the engine
    names none (settings name nothing that runs there).
  - Custom profile names beyond `1,024` distinct names per process or longer than `256` bytes
    collapse to `other`, sharing that label with a profile literally named `other`.
- **Last entry vs. `x-smg-routed-worker-id`:** under a document that picks a pair's decode behind
  its prefill, that decode may be decided again after the record is written, leaving only the
  prefill entry in the record; a decode booked by the engine with its prefill has its own entry too.

### Per-request opt-in

Sending `x-smg-cache-trace: 1` returns `x-smg-cache-trace` on that response regardless of both
gateway switches, without a restart. The header writes no log line; `SMG_CACHE_TRACE=1` still logs
every dispatch (opted-in ones included), and other requests keep both switches' behavior.

## Testing without engines

- **Realistic mock engine (`crates/mock_worker --engine realistic`):** vLLM-style simulator with a
  token-budgeted pass scheduler, reference-counted block KV pool, LRU and LIFO preemption,
  whole-prompt admission, tail-first frees, and calibration-file timing.
- **Native wires and fault injection:** emits per-pass KV events over gRPC and engine ZMQ wires
  (`--kv-events-zmq-base-port`, `--kv-events-wire vllm|sglang`), and exposes an admin API with
  fault hooks (`drop`, `delay`, `restart-publisher`, `pause`) and engine truth.
- **Trace replay (`replay`):** replays a Mooncake-style trace through the gateway and scores every
  decision against the fleet's arrival-time oracle and the engines' own cached-token counts. See
  the mock worker's README for both binaries' flags.
