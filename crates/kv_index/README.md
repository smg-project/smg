# kv_index: the KV-event index behind cache-aware routing

The gateway's cache-aware routing keeps an index of which worker holds which prefix of which
prompt. The engines publish it: every scheduler step, vLLM and SGLang emit the block hashes they
stored, the hashes they evicted and the occasional full clear, over a ZMQ publisher that the
servicer relays into a gRPC stream the gateway subscribes to. A request is hashed into the same
per-block chain, the index answers how many leading blocks of that chain each worker holds, and
the policy credits the overlap when it picks a worker.

This document describes the index this crate provides, the relay that feeds it and the routing
changes around it. Benchmarks and how to run them: `benches/README.md`.

## The problem with one entry per block

The positional indexer this crate shipped until 1.7 (`PositionalIndexer`, removed in 2.0) keyed
one entry per (position, content hash) with the set of holding workers, and a lookup probed one
entry per request block. It was exact (its jump search was not: the first commits of this series
fixed it against the reference indexer and made it verify every position), but exactness cost it
one dependent memory access per block per lookup, the per-entry worker set grew with every holder,
and every store or removal was a hash-map write per block under a shard lock. A fleet of engines
sharing long prefixes makes all three worse at once: the same chain is stored by many workers,
requests are hundreds of blocks long, and the engines evict and re-store at the rate they serve.

## The chain index

`ChainIndex` (`src/chain_index.rs`) stores the engines' block-hash chains run-length compressed.

**Chains and runs.** Every stored block names its parent, so each worker's blocks form chains and
the chains of a fleet form a trie keyed by block hash. The index stores that trie as runs: a run is
a maximal stretch of consecutive positions on one chain whose set of holding workers is the same at
every position. It stores one content hash and one engine hash per position (shared by every
worker that holds it) and, per run, a coverage bitset with one bit per worker slot plus a table of
partial holders, `(worker, cutoff)` entries for workers that hold a prefix of the run. A worker is
in the bitset or in the table, never both. A tail eviction lowers a cutoff or turns a full holder
into a partial one; a prefix join adds a partial entry; a decode that extends a prefix to the end
of the run promotes the worker back to the bitset. None of those splits the run by itself. Past
16 partial holders a run is split at their median cutoff (where the arena and the run slab have
room for the split), and the holders at or past the cut hold the prefix whole. So the table a
lookup reads stays small, and a prompt head a whole fleet shares becomes a run of its own, whose
holders are coverage bits.

**Children at any offset.** A chain that diverges from a run becomes a child keyed by the offset
and the next block hash in the run's child table (an open-addressing table in the arena, so the
root with tens of thousands of children inserts in constant time). The run itself is not split by
the divergence. This is what keeps the index's shape stable under the engines' churn: a request's
decode blocks are private content stored under the prompt's last block, they diverge from the
prompt chain at the prompt's end, and they die when the engine evicts them; as children they come
and go without leaving a boundary in the prompt chain. Splits remain for the three cases that need
one: a hole (a worker evicted a block in the middle of a chain it otherwise keeps, so the coverage
genuinely changes at that position), a store whose parent sits inside a run (a stale parent), and
a run past 16 partial holders (above).

**Holes are exact.** Because coverage is uniform within a run, a worker that evicts a middle block
stops covering the piece that holds it and nothing else; a lookup stops there for that worker and
the chain matches up to the hole and no further, which is what the engine would serve. A later
store from the hole on heals it.

**Lookups take no locks.** A lookup walks from the root, compares the request's content hashes
against each run on the path (one compare loop per run, not one probe per block) and ANDs the alive
set with the run's coverage; a worker scores the position where it drops out, and its partial
cutoff is applied when it has one. Readers take no locks, allocate nothing but the result map (or
nothing at all through `score_into`) and mutate no index structure (at most a one-time relaxed hint
flag on a newly promoted hot run so writers switch it to contiguous coverage): every run header,
hash array and child table lives in an arena addressed by integer ids, and a run's window (hash array, base,
length, coverage, partial table, child entry) is read under a seqlock version that is checked
again after the reads, so a split, a growth, an unlink or a reuse of the run is atomic to a
reader. Stale reads before the version check are clamped and probed with bounds checks, never
indexed.

**Writers lock one run at a time.** A store walk descends through runs under their versions and
locks a run only when it has to change it: a join, a promotion, a split, an in-place append of the
worker's own leaf (one lock, no allocation) or a new child, which is claimed in the child table by
compare-and-swap and published with a release store, so a new chain costs the root no lock. On a
hot run (`src/chain_index/hot.rs`), whole-run joins and non-witness leaves skip `meta`, so `meta`
alone does not freeze coverage: a version step (or witness gate) followed by `drain_hot` does. A
walk whose plan is invalidated by a concurrent split gives up and restarts from the parent block.
A run is matched by the engine hash at the end of a window, with a bisection to the first
differing position on a mismatch; the content hash at the landing is checked, and a store that
fails it is placed by content, block by block. Dead run headers, hash arrays (reference-counted
across the runs a split leaves sharing one) and child tables return to lock-free free lists; a run
id carries a generation so a stale pointer to a reused id is recognised. Hash arrays come in
size classes a quarter of an octave apart with a best-fit search, so an array wastes at most a
quarter of its words to its class.

**Lanes.** Events of one worker apply in the order the engine sent them, so the unit of
scheduling is the worker. Each event lane keeps, for the workers it owns, a lane map
(`src/lane_map.rs`): an open-addressing table from engine hash to (run, offset) storing parallel
`u64` mixed keys and packed `u32` values (12 bytes per slot in compact mode, widening to `BlockRef`
at 16 bytes per slot when needed) with no tag array, a keyed home slot, linear probing over the
keys, backward-shift deletion so steady churn never accumulates tombstones, and the home slots of
the next keys prefetched a few keys ahead so one event's cache misses overlap. The lane pool (`src/lane_pool.rs`) gives every
worker a bounded FIFO queue, puts a worker with queued events on exactly one lane's ready list, and
lets any lane steal a whole ready worker from a lane busy with another one, or from a lane that has
stopped running once a worker's backlog behind it is `steal_after` deep; `enqueue` never blocks
and never drops (at the cap the event comes back to the producer, which holds its cursor). The
lanes are the caller's threads, so a harness keeps its pinning and accounting.

**Shards.** `ShardedChainIndex` (`src/sharded.rs`) holds one complete chain index per shard, each
written only by the lanes assigned to it; a worker id carries its shard, stores and removals go to
the worker's shard, and a lookup probes every shard's root and walks the shards that hold the
request's first block, reporting each worker once. The worker sets are disjoint, so the union of
the shards' scores is the single index's answer whatever the assignment. One shard is the chain
index behind one indirection, byte for byte. On a machine with several memory nodes, one shard per
node removes every cache line the event lanes of different nodes would otherwise write in common.

**Memory.** 16 bytes per distinct block on a chain (its content hash and its engine hash, rounded
to an arena size class with an 8-word minimum), shared by every worker that holds it, plus a
48-byte slab slot (`32 B` reader-hot `Run` header and `16 B` writer-side `RunWriter` in parallel
arrays), coverage words (`1` word while `<= 64` workers are interned, expanding new and touched
slab chunks to `max_workers.div_ceil(64)` words from worker 65), and a child table per branching
run — against a 12-byte compact (16-byte wide) `ChainBlockMap` slot each lane keeps per held block
for removals. A lazily allocated hot-run pool adds ~8.6 KiB per promoted slot (up to ~550 KiB
per index at the 64-slot cap, counted in `stats().slab_bytes`). The index holds exactly what the
engines report and nothing in it ages or is pruned;
removals drop live entries and return freed runs, hash arrays and child tables to lock-free free
lists for reuse. A worker's lane-map buffers stay at their high-water mark until its clear or
removal; 8 MiB arena chunks and slab chunks stay allocated until the index is dropped.

**Exactness.** `src/reference.rs` is a single-threaded reference indexer kept as literal as
possible: per worker, blocks by engine hash and by (position, content hash) with the prefix hashes
that reach them, stores placed after the parent, removals and clears by forgetting, a lookup that
scores the longest prefix matched position by position. Every indexer in this crate is a function
of the event stream and must equal it after any replay, on content and on every score; the tests
and benches in `tests/` and `benches/` check that on seeded corpora with holes, under concurrent
lanes with worker replacement, under churn, and, in the gateway, on recorded engine streams through
the gateway's own apply path. Guardrail tests also check that a burst of lookups leaves the index's
counters and content as they were and that a clear and a removal return every arena word but the
root's child table to a free list.

## Performance & Memory (10 Physical Cores / 20 GiB RSS)

### Test environment and pinning

- **Hardware & pinning:** 2 × AMD EPYC 7B13 (32 physical cores/socket), pinned to **10 distinct
  physical cores on Socket 1 (NUMA node 1), zero SMT siblings** (`taskset -c 50-59`; 100% local
  anonymous pages, `N0=0` verified via `/proc/self/numa_maps`).
- **Build & measurement:** Linux, glibc allocator, bench profile (`opt-level = 3`, `lto = "thin"`,
  `codegen-units = 1`; the shipped release profile uses `lto = "fat"`). Two-clock `Instant::now()`
  overhead (`p50 = 30 ns`, `p99 = 31 ns`) is kept inside all reported latencies.
- **Revisions:** The 10-core / 20 GiB throughput and memory sweep ran on SMG `main` `2a8743669`
  (`2a8743669abd9c5e1cc27d5fabc6b9c54f9b10e4`). `read_tail` was re-measured on `316751731`
  (`3167517311af29e2848602ee9233c4819542a324`, after `#13660` split `Run` and `RunWriter` into
  parallel arrays with identical 48 B/run slab size). Production gateway defaults (`model_gateway`
  and `smg-grand-central`) currently use **1 shard, `max_workers = 1024`**.

### Throughput & tail latency

All runs use 10 pinned physical cores (`max_workers = 1024`; `read_tail` reserves 1 core for its
driver thread). Each `apply_stored` or `apply_removed` call counts as one batch.

| Workload | 1 Shard (Default) | 8–10 Shards (`ShardedChainIndex`) |
| --- | --- | --- |
| **Pure reads — stock `reads`** (`10T`, 88-blk, 20 holders) | `15.1M ops/s` (`~100%` linear vs `token_tree` `5.1%`, `string_tree` `11.4%`) | — |
| **Pure reads — localized** (`10R`, 256-blk, 512w, 8 holders/chain) | `17.79M ops/s` (`4.55B blk/s`), `p50 = 0.51 µs`, `p99 = 0.72 µs` | `15.24M ops/s` (`3.90B blk/s`), `p50 = 0.58 µs`, `p99 = 0.95 µs` (`10S`) |
| **Pure reads — all-512w shared** (`10R`, 32-blk, `find_matches` vs `score_into`) | `1.31M find_matches/s` (`p50 = 7.45 µs`, `p99 = 10.80 µs`) · **`18.99M score_into/s`** (`p50 = 0.48 µs`, `p99 = 0.58 µs`) | `0.93M find_matches/s` (`p50 = 10.40 µs`, `p99 = 14.59 µs`) · `8.52M score_into/s` (`p50 = 1.12 µs`, `p99 = 1.60 µs`) (`10S`) |
| **Pure reads — all-512w shared** (`10R`, 256-blk, `find_matches` vs `score_into`) | `1.28M find_matches/s` (`p50 = 7.55 µs`, `p99 = 11.28 µs`) · **`16.42M score_into/s`** (`p50 = 0.56 µs`, `p99 = 0.69 µs`) | `0.85M find_matches/s` (`p50 = 11.52 µs`, `p99 = 15.61 µs`) · `4.50M score_into/s` (`p50 = 2.11 µs`, `p99 = 3.61 µs`) (`10S`) |
| **Read tail beside writers — stock `read_tail`** (`5R+4W`, 88-blk shared, `316751731`) | `14.6M R/s` + `126.9M W blk/s`, `p50 = 0.23 µs`, **`p99 = 0.585 µs`** (`p99.9 = 0.80–0.87 µs`; `8R+1W` `p99 = 0.510 µs`, `7R+2W` `p99 = 0.520 µs`) | — |
| **Mixed `8R + 2W`** (512w, 88-blk shared hot chain) | `7.80M R/s` (`p99 = 1.37 µs`) + `993k W bat/s` (`87.4M blk/s`, `p99 = 6.11 µs`) | `4.22M R/s` (`p99 = 2.67 µs`) + `1.86M W bat/s` (`163.4M blk/s`, `p99 = 1.86 µs`) (`10S`) |
| **Mixed `2R + 8W`** (512w, 88-blk shared hot chain) | `1.96M R/s` (`p99 = 1.36 µs`) + `1.14M W bat/s` (`100.3M blk/s`, `p99 = 42.09 µs`) | `0.66M R/s` (`p99 = 3.89 µs`) + **`9.71M W bat/s` (`854.7M blk/s`, `p99 = 1.55 µs`)** (`8S`) |
| **Mixed `8R + 2W`** (512w, 88-blk divergent chains) | `22.45M R/s` (`p99 = 0.67 µs`) + `1.06M W bat/s` (`93.6M blk/s`, `p99 = 3.62 µs`) | `18.13M R/s` (`p99 = 0.84 µs`) + `1.45M W bat/s` (`127.7M blk/s`, `p99 = 2.46 µs`) (`10S`) |
| **Mixed `2R + 8W`** (512w, 88-blk divergent chains) | `4.38M R/s` (`p99 = 0.97 µs`) + `2.26M W bat/s` (`199.3M blk/s`, `p99 = 13.56 µs`) | `2.35M R/s` (`p99 = 2.02 µs`) + `7.15M W bat/s` (`629.4M blk/s`, `p99 = 2.31 µs`) (`10S`) |
| **Pure writes (`10W`, 88-blk batches)** | Shared: `1.26M bat/s` (`110.7M blk/s`, `p99 = 50.88 µs`) · Disjoint: `2.35M bat/s` (`206.6M blk/s`, `p99 = 28.11 µs`) | Shared: **`14.40M bat/s` (`1.267B blk/s`, `p99 = 1.59 µs`)** · Disjoint: **`12.38M bat/s` (`1.089B blk/s`, `p99 = 1.52 µs`)** (`10S`) |
| **Pure writes (`10W`, 32-blk batches)** | Shared: `1.55M bat/s` (`49.5M blk/s`, `p99 = 44.52 µs`) · Disjoint: `2.57M bat/s` (`82.2M blk/s`, `p99 = 39.19 µs`) | Shared: **`28.99M bat/s` (`927.6M blk/s`, `p99 = 0.57 µs`)** · Disjoint: **`22.52M bat/s` (`720.8M blk/s`, `p99 = 0.77 µs`)** (`10S`) |

Key takeaways:

- **Trie walks vs. map allocation:** On prefixes held by all 512–1,024 workers, **92–93% of
  `find_matches` time** goes to allocating and inserting into `OverlapScores` (`FxHashMap<u32, u32>`),
  not walking `ChainIndex` (`score_into` runs `13–15×` faster at `0.48–0.56 µs` p50 on 1 shard).
- **Lock-free reads under writer load:** Splitting writer state (`RunWriter`) away from reader-hot
  fields (`Run`) in `#13660` cut `read_tail` `5R+4W` lookup `p99` on 1 shard from `0.815 µs` down to
  **`0.585 µs`**. On divergent chains (`8R+2W` through `2R+8W`), lookup `p99` stays `0.67–0.97 µs`
  on 1 shard and `0.84–2.02 µs` on 10 shards.
- **Sharding trades global-fanout read cost for linear write ingest:** 10 shards scale 10-writer
  ingest to `92%–98%` linear (`1.27B blk/s` on 88-blk batches, `28.99M bat/s` on 32-blk batches —
  `11.4×–18.7×` higher throughput and `32×–78×` lower write `p99` on the shared chain, `5.3×–8.8×`
  and `18×–51×` on disjoint chains), while localized lookups add `70 ns` at p50 (`230 ns` at p99)
  for empty-shard root probes.

### Memory / RSS & 20 GiB capacity

Per-block footprint varies ~5× by workload shape across three components:

1. **`WordArena` (8 MiB chunks):** two `AtomicU64` arrays per run (`content` + `engine` hashes),
   minimum class 8 words + 2 header words = `80 B/array` (`160 B/run` floor even on 4-block runs),
   plus open-addressing child tables (`>= 48 B`) on branching runs.
2. **`RunSlab` (1,024-run chunks):** `32 B Run + 16 B RunWriter = 48 B/run` plus coverage words —
   `1` word (`56 B/run` total) while `<= 64` workers are interned, expanding new chunks (and lazily
   extending touched existing chunks) to `16` words (`176 B/run` total at `max_workers = 1024`)
   from the 65th worker.
3. **Per-worker `ChainBlockMap`:** parallel `keys` + `vals` doubling at 3/4 load — **`12 B/slot`
   compact** while `run_id < 2^20 (1,048,576)` and `offset < 4096`, permanently widening to
   **`16 B/slot` wide** (`21.3–42.7 B` per held block at 37.5%–75% load) past those bounds.

Net RSS (`VmRSS` minus harness generator overhead, `cap_refusals = 0`) scales linearly across
4×–20× pushes (`long-unique` `21.2 B/blk` arena+slab up to `207.8M` live blocks / `11.26 GiB` RSS;
`multiturn-branch` `128.9 B/live` at `42.8M` live blocks; `short-4blk-branch` `214.0 B/live` at
`28.0M` live blocks) and holds steady under saturated LRU churn (`benches/churn`: `+0 MiB` arena
chunk growth across 2M–2.4M requests in both tail-first and hash/hole eviction modes).

Each row below reports the ceiling set by its **first binding limit** (20 GiB RSS, the compact
lane-map transition at `2^20` runs/shard, or the per-shard root child cap of `12,582,912` distinct
first blocks):

| Workload Shape (`max_workers = 1024`, 1-shard unless noted) | Workers | Measured Net RSS (`B/live` · `B/mem`) | First Binding Limit | Reachable Distinct `blocks_live` | Reachable Fleet Memberships | Fleet HBM @ `5` / `20 MiB/blk` (70B 16t / 64t) |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| **Long runs (`128–256b`, 5% share, compact lmap)** | 64–1024 | `43.6` · `42.3` | Compact lmap (`< 2^20` runs, `~8.0 GiB`; widens to next row) | `~198M` | `~204M` | `~972` / `~3,887 TiB` |
| **Long runs (`128–256b`, wide lmap, `208M` live push)** | 512 | `58.1` · `57.5` | `20 GiB` RSS | **`370M`** | **`373M`** | `1,779` / `7,118 TiB` |
| **Long runs (worst sawtooth peak, wide lmap @ 37.5% load)** | 512 | `~74` · `~73` | `20 GiB` RSS | **`~290M`** | **`~294M`** | `~1,402` / `~5,608 TiB` |
| **Multi-turn branching (`4–16b + 4 dec`, 1.42× share)** | 64 | `105.4` · `74.3` | `20 GiB` RSS | **`204M`** | **`289M`** | `1,378` / `5,510 TiB` |
| **Multi-turn branching (`4–16b + 4 dec`, 1.54×–1.62× share)** | 512–1024 | `128.7–128.9` · `79.5–83.6` | `20 GiB` RSS | **`167M`** | **`257M–270M`** | `1,225–1,288` / `4,901–5,150 TiB` |
| **Multi-turn branching — 10 shards (`<= 64w/shard`, `-21%` RSS at `17.3M` mem)** | 512 | `68.2`† · **`66.3`** | Compact lmap (`< 2^20` runs/shard, `~5.4 GiB`; widens past this) | `~84M`† | `~87M` | `~414` / `~1,656 TiB` |
| **Adversarial unique 4-block (`4–4b`, 0% share)** | 512–1024 | `136.8–139.2` · `136.8–139.2` | Root cap (`12.58M` roots, `~6.4–6.5 GiB`) | **`50.3M`** | **`50.3M`** | `240` / `960 TiB` |
| **Adversarial 4-block + holes (`4–4b`, 50% share, `28M` push)** | 512 | `214.0` · `87.6` | Root cap (`12.58M` roots, `~14.5 GiB` on 1 shard)‡ | **`~73M`** | **`~178M`** | `~848` / `~3,393 TiB` |

*†At 10 shards and 512 workers (`17.28M` fleet memberships, `~209k` runs/shard), each shard holds
51–52 workers (`<= 64`, keeping 1-word `56 B/run` slab coverage instead of `176 B/run` and cutting
slab RAM 3.27×) and `< 2^20` runs (keeping compact `12 B/slot` lane maps), reducing total `VmRSS`
by **21%** (`1,134.5` vs `1,437.9 MiB`). Past `2^20` runs/shard (`~84M` summed `blocks_live` /
`~87M` memberships at the measured `8.05`-block mean run length, `~5.4 GiB` RSS), lane maps widen
to `16 B/slot`, so `66.3 B/mem` does not carry linearly to 20 GiB (the `<= 64w/shard` 1-word slab
saving persists). `blocks_live` sums per-shard distinct blocks, so cross-shard shared prefixes
count once per shard.*

*‡In the 1-shard `4–4b` 50%-share benchmark (`28.0M` live blocks, `4.84M` live root children), the
per-shard root cap (`12,582,912`) binds at `~73M` distinct / `~178M` memberships (`~14.5 GiB` RSS).
With fewer distinct root first blocks on 1 shard, `20 GiB` RSS at `214.0` / `87.6 B` holds up to
`100M` distinct blocks / `245M` memberships (`1,169` / `4,677 TiB` HBM); sharding also multiplies
the root cap by `S`.*

### Caveats and operational limits

- **Monotonic HWM on `apply_removed`:** `WordArena` 8 MiB chunks, `RunSlab` chunks and per-worker
  `ChainBlockMap` buffers never shrink on `apply_removed`. Freed runs, hash arrays and child tables
  return to lock-free `SegQueue` free lists for reuse (`98.5%–100%` of `arena_bytes` free after full
  eviction, with `~3–7%` transient RSS for free-list blocks). Only `apply_cleared` / `remove_worker`
  drops `ChainBlockMap` buffers (which glibc `munmap`s immediately for large maps `>= 4–16 MiB`,
  while smaller per-worker maps stay in the glibc heap until reused or `malloc_trim`), and arena /
  slab chunks stay allocated until the index is dropped. Size memory budgets for **peak burst HWM
  plus lane-map doubling headroom**, not steady-state average.
- **65th-worker slab step:** Interning the 65th worker (`id = 64`) on a shard switches new
  `RunChunk`s (and lazily extends existing 1-word chunks on writes from workers `>= 64`) from 1
  coverage word (`56 B/run`) to `max_workers.div_ceil(64)` words (`176 B/run` at
  `max_workers = 1024`), a `3.14×` slab step on short runs.
- **`2^20` wide lane-map step & per-shard caps:** Reaching `run_id = 1,048,576` (`2^20`) or
  `offset >= 4096` permanently widens affected workers' `ChainBlockMap` from `12` to `16 B/slot`
  (`+33%` lane-map RAM). Each shard enforces hard limits (declining stores past them with
  `ApplyError::ArenaCapReached` and incrementing `cap_refusals`):
  - **Per-run child cap:** any run holds at most `196,608` live children (`2^18` table slots at
    3/4 load) — capping distinct root first blocks across the 64 root shards at
    `64 × 196,608 = 12,582,912` and distinct live continuations off any single hot shared prefix
    (such as a system prompt) at `196,608` on one shard.
  - **Run slab cap:** `RUN_DIR × RUN_CHUNK = 2^26 = 67,108,864` run slots per shard (64 reserved
    for root shards), which can bind before the arena on hole-heavy short-run workloads.
  - **Arena & single-run caps:** `WordArena` caps at `32 GiB` (`4,096 × 8 MiB` chunks) per shard,
    and a single run caps at `815,559` blocks.
- **1-shard shared-prefix write ceiling:** On 1 shard, concurrent writers on a hot chain saturate at
  `~1.0–1.87M batches/s` (`~87–165M blk/s`) with write `p99` reaching `30–51 µs` at 5–10 writers;
  sharding eliminates the ceiling at the cost of `~2–3×` slower lookups on globally-hot prefixes
  (`2.67–3.89 µs p99` in the shared mixed rows above) and cross-shard hash duplication under heavy
  fleet-wide sharing.
- **Not covered here:** End-to-end gateway costs (ZMQ/gRPC decode, normalization, copy-counting,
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

## The relay

The servicer relays the engine's publisher into `SubscribeKvEvents` through one relay per engine
(`crates/engine_servicer/src/kv_events.rs`, `kv_wire.rs`, `kv_history.rs`, `kv_state.rs`,
`engine_hash.rs`, `load_tracker.rs`; the Python servicers mirror the decoding and normalization in
`smg_grpc_servicer/kv_relay.py`).

- **Wire and normalization.** Both engines' layouts (tagged maps and the older tag-first arrays)
  decode into one model; a field that cannot be read costs that event, not the batch. Per stream,
  the normalizer keeps only local, engine-managed blocks of the main-attention cache group, maps
  the medium to a tier (device, host, disk, external), drops placeholders, unaligned and
  self-referencing stores, folds speculative-decoding bigram pages to their tokens, carries the
  cache namespace (LoRA name, cache salt) on every store and down the parent chain, and counts
  every drop by reason. Stores and removals are forwarded one for one; the gateway counts physical
  copies per worker, rank and tier, so vLLM's duplicate copies and SGLang's host copies evict a
  block only when no copy remains.
- **Hash check.** The relay can rehash every admitted store the engine's own way (vLLM's
  `sha256_cbor` chain and SGLang's per-page SHA-256 chain are reproduced) and count matches,
  mismatches and unverifiable blocks, so a worker with another algorithm, seed or page size shows
  as a rate instead of silent misses (`SMG_KV_EVENT_HASH_CHECK`).
- **History and resume.** The relay subscribes once, at the servicer's start, for the servicer's
  lifetime (`SMG_KV_EVENT_RELAY_START=lazy` defers it), keeps the last `SMG_KV_EVENT_HISTORY_BATCHES`
  batches within `SMG_KV_EVENT_HISTORY_BYTES` under the publisher's own sequence numbers, serves a
  subscriber's cursor from it, asks the engine's replay socket for sequences its own socket missed,
  and answers a cursor below the window, beyond the newest sequence or before its own start with
  `OUT_OF_RANGE`, which makes the gateway clear and resubscribe from zero.
- **Snapshot.** The relay keeps the engine's live blocks per rank, tier and hash, folded from the
  stream it relays. A subscription from zero whose history no longer starts at the publisher's
  first batch receives a state snapshot: chunks marked `KvSnapshotChunk`, chunk 0 beginning with
  a clear, stores parent-first with the original fields, consecutive sequence numbers ending at
  the relay's cursor, cut atomically under the lock that admits batches; live events continue from
  the next sequence with no gap and no duplicate. A fresh gateway in front of warm engines starts
  with their whole resident cache. Only the cut is taken in the subscribe call: the copy runs on
  the blocking pool in steps of 16k slots, each a short hold of that lock, and a slot changed before
  its step is copied as it stood at the cut. Subscribers from zero that come while a snapshot is
  built or served share it, and get each rank's window since its cut after its chunks; a restart
  since the cut, a window that no longer reaches back to it, a rank whose unknown count changed
  since it (the chunks' `unknown_before` would be stale) or a failed build starts a snapshot of
  their own.
- **Slow joiner.** A ZMQ subscriber sees nothing published before it joined, so the relay asks the
  engine's replay for everything from zero at start, after a detected publisher restart, and when
  a subscription from zero finds it holding nothing; what the replay no longer has is marked in the
  snapshot and the gateway keeps the rank degraded until the next resync. The replay is asked a
  page at a time, each page from after the last batch the pages before brought, and each page is
  relayed as it comes: a vLLM replay ROUTER on ZMQ's default 1,000-message send high-water mark
  (vLLM before v0.33) drops what the mark does not hold of its one-burst answer, end marker
  included. An end marker on a page under the mark ends the replay; one replay, every page's waits
  included, takes at most four replay timeouts and 64 pages, and a gap's replay stops at the gap's
  end. A start replay cut short (a page failed or went silent, the budget ran out, or a page
  started past where the one before stopped because the engine's buffer rolled between them) is
  not resumed, since a later page could come from a restarted engine: the rest is filled as the
  gap before the next live batch. A roll is not marked lost at once, since the live socket may
  still hold the batches it skipped; the page that showed the roll is dropped and asked again by
  that gap's fill, so what the engine evicts in between becomes holes. Until the next live batch,
  an engine that went idle shows a window whose missing tail is not marked. When the replay
  reached back to the publisher's first batch, the window reads as whole from it, and a subscriber
  from zero gets that prefix from the history, without the tail and without a degraded mark; when
  it did not, the subscriber gets a snapshot that marks what lies before the replay's start as
  unknown, but not the tail. A live batch the replay already brought is a duplicate only if its
  payload matches the replayed one byte for byte; any other payload under that sequence, the
  counter back at 0 or 1 and the sequence the replay ended on included, is a restart.
- **Publisher restarts** are read by rules that hold on every wire (the sequence goes backwards on
  the socket, the engine's startup clear arrives under a passed sequence, the counter is back at 0
  or 1 under a larger cursor); each ends live streams with `DATA_LOSS` and starts a new incarnation.
- **Pushed loads.** Each servicer installs a load source over its own `GetLoads` figures; every
  batch a subscriber receives carries the engine's load, and while the publisher is quiet the
  stream sends load-only batches on change and as a heartbeat (1 s, backing off to 5 s). The vLLM
  servicers derive queued uncached token-work, generation throughput and hit rate from the requests
  they forward, the fields the gateway's expected-wait score drains.

## Routing and recovery in the gateway

- **One index, one type.** `KvIndex` (`model_gateway/src/policies/kv_index/index_backend.rs`) holds the
  chain index; the monitor and the policy see the operations they used before. An in-gateway
  exactness test replays generated engine streams and a synthetic hole corpus through the
  monitor's own apply path into the index and the reference indexer.
- **Per-rank admission.** One cursor per (worker, dp_rank): contiguous batches apply, duplicates
  skip, a gap gets one replay request and is otherwise settled (a small one keeps the blocks and
  marks the rank degraded, a large one clears the worker), a publisher restart clears the worker's
  state, `OUT_OF_RANGE` and `DATA_LOSS` reset everything, a snapshot chunk applies as a resync.
- **Liveness beside the health check.** A worker that dies or restarts fails every stream on its
  connection at once, and one that falls silent fails them at the keepalive timeout (the channel
  profile pings every 30 s, answered within 10 s: faster pings draw a `too_many_pings` GOAWAY from
  the engines' grpc-core servers) or at the next poll's deadline; a liveness tracker turns a
  connection failure on the KV stream or the load poll into an `unreachable` veto after
  `--worker-stall-secs`, vetoes a worker that holds requests and a growing queue without producing a
  token for `--worker-wedge-secs` as `wedged` (the clock starts at the first dispatch; the bound
  stretches to the prefill still in flight, and is the 120 s cap outright while the worker is on a
  prompt longer than any it has answered, as an engine meeting a new shape may build a kernel for
  it first: that grace arms no veto and lifts none), re-admits a worker on its first contact with a closed
  circuit breaker, and never touches the health status. A veto steers, it never refuses: when every
  candidate is vetoed, the request goes to the least-loaded ready worker among them (a cache-aware
  prefill pool of a prefill/decode pair, or a regular request that `consistent_hashing` places by
  its routing key, is not steered by the overload thresholds unless `--worker-overload-shed` is set).
- **Warm-up slice.** A worker that just became routable, or whose index is thin against the
  fleet's (`--worker-warmup-thin-ratio`), receives a share of cache-miss traffic until its index has
  grown, so an empty index does not starve it while every prompt has a holder elsewhere.
- **Completion reporting and the selection layer.** Every request's end reaches the policy that
  placed it through the worker's load guard, on every path, while that policy books dispatches
  (`--selection-accounting-ttl-ms` above 0), and booked state is reconciled with the live
  in-flight count each poll; until a policy that acts on a request's end is registered, the end
  is reported to none. Worker selection runs through a cost-function selection layer
  (`model_gateway/src/policies/cost/`) whose default reproduces the existing cache-aware decision;
  event-driven requests are hashed under their cache namespace.
- **Protection by default.** Worker overload protection is on as steering: a worker at or above
  `--worker-overload-waiting-requests` or `--worker-overload-token-usage` is left out of selection
  while another is under them, and a fleet uniformly over them is routed to its least-loaded worker
  (a cache-aware prefill pool of a prefill/decode pair is balanced by its spill gate instead,
  and a regular request that `consistent_hashing` places by its routing key stays on its ring
  owner, unless `--worker-overload-shed` is set);
  shedding stays opt-in (`--worker-overload-shed`).

## Flags and settings

Gateway: `--worker-stall-secs` (2), `--worker-wedge-secs` (3); `--worker-warmup-secs` (60),
`--worker-warmup-share` (0.25), `--worker-warmup-blocks` (1024), `--worker-warmup-thin-ratio`
(0.5); `--worker-overload-protection` (on), `--disable-worker-overload-protection`,
`--worker-overload-waiting-requests` (8), `--worker-overload-token-usage` (0.8),
`--worker-overload-shed` (off); `--selection-policy` (`cache-aware-default`),
`--selection-accounting-ttl-ms` (0);
`--load-monitor-interval` (10; a `GetLoads` poll goes only to a worker whose KV-event stream pushed no load
record within the interval, the poll being the fallback for servicers that do not push).

Servicers: `SMG_KV_EVENT_HISTORY_BATCHES` (10,000), `SMG_KV_EVENT_HISTORY_BYTES` (256 MiB),
`SMG_KV_EVENT_RELAY_START` (`lazy` to subscribe at the first gateway),
`SMG_KV_EVENT_HASH_CHECK` (`sglang` or `vllm-sha256-cbor`).

Metrics added: `smg_kv_index_lookup_seconds{index}`, `smg_kv_event_apply_seconds{worker}`,
`smg_kv_event_blocks_total{worker,op}`, `smg_kv_event_parentless_stores_total{worker}`,
`smg_kv_event_sub_block_stores_total{worker}` (stores narrower than the worker's block of record,
a hybrid engine's prefix entries at its hash granularity, left out of the index),
`smg_kv_event_cap_refused_stores_total{worker}` and `smg_kv_event_cap_refused_blocks_total{worker}`
(stores the index declined at an arena cap and the blocks they left out),
`smg_kv_index_blocks{worker}`, `smg_kv_index_memberships` and `smg_kv_index_entries` per model,
`smg_kv_index_runs_live`, `smg_kv_index_blocks_live`, `smg_kv_index_arena_bytes`,
`smg_kv_index_arena_free_bytes`, `smg_kv_index_arena_chunk_bytes` (what the arena holds from the
allocator: whole 8 MiB chunks, kept once taken), `smg_kv_index_slab_bytes`, `smg_kv_index_moved_hashes`,
`smg_kv_index_engine_conflicts`, `smg_kv_index_cap_refusals` (stores declined because a run's
child table or hash array would outgrow an arena chunk, or the arena or the run slab is at its
end);
`smg_kv_event_batches_total{disposition}`, `smg_kv_event_gaps_total{outcome}`,
`smg_kv_event_resyncs_total{reason}`, `smg_kv_event_lag_seconds` (omitting relay snapshot chunks), `smg_kv_event_degraded_ranks`,
`smg_kv_event_subscriptions_total`; `smg_worker_stalled{reason}`,
`smg_worker_stall_transitions_total`, `smg_worker_overload_fallback_total`,
`smg_policy_inflight_reconciled_total{policy}`, `smg_cache_aware_policy_branch_total{selection,branch}`
and `smg_cache_aware_match_ratio{selection}` (`selection` is the selection policy that decided,
`cache-aware-default`, or `engine` for a placement of the policy engine);
`smg_selection_decisions_total{selection,outcome}` (each prefill or single-worker pick of a
tree or event decision, by its outcome against the deepest prefix a worker the decision read holds,
as the tree or the index held it, not counting what the selection's accounting only predicts:
`miss`, `deepest_holder`, `shallower_holder`, `non_holder`, or `not_deepest` where the decision
gathered only the deepest holders, or a sample of them, so the pick's own prefix is unknown; it
counts picks, a pick a later pass of the same request replaces included) and, on the gRPC router,
`smg_selection_time_to_first_token_seconds{model,selection,outcome}` (the streamed answer's first
token under the class of the pick its prompt went to: a single worker's, or a pair's prefill's; a
decode pick records neither; `model` as `smg_router_ttft_seconds` labels the answer).

## Routing evidence per request

Two opt-in switches on the gateway expose the evidence behind each dispatch; either one turns the
capture on, and they are independent of each other. A request header asks for it on one request.

- `SMG_CACHE_TRACE=1` logs the full evidence of every dispatch as one INFO line (target
  `smg::cache_trace`, field `evidence`): ids, the candidates with their load and health, the scores,
  the gates and the policy's prediction, several KB per request on a large fleet.
  `SMG_CACHE_TRACE_SAMPLE=N` keeps one line in N, `SMG_CACHE_TRACE_MAX_BYTES=B` drops the
  per-candidate lists from a line longer than B bytes and keeps the decision record, and a failed
  request logs a `Cache routing failure` line the same way. Every row names a worker by its
  address with the userinfo masked and the query cut.
- `SMG_CACHE_TRACE_HEADER=1` returns the decision record of the dispatch that produced the
  response in the `x-smg-cache-trace` header, on every response and without any log line, so a
  client can compare the predicted overlap with the engine's
  `usage.prompt_tokens_details.cached_tokens`. The header is one JSON object of at most 2048 ASCII
  bytes (left out when larger), with one `selections` entry per worker selection of that dispatch:

  ```json
  {"schema": 1, "root_id": "<x-request-id>", "dispatch_id": "<uuid>", "attempt": 0,
   "engine_ids": ["<request id the engine saw>"], "engine_ids_complete": true, "truncated": false,
   "selections": [{"policy": "cache_aware", "origin": "policy", "worker": "grpc://10.0.0.7:50051",
     "prediction": {"source": "event_index_overlap", "branch": "event_hit",
                    "overlap_blocks": 4, "request_blocks": 6, "block_size": 128}}]}
  ```

  `attempt` counts the request's dispatches from 0, `origin` is `policy` or the routing-key branch
  that placed the request, `worker` is the URL of the worker that selection chose (the last one is
  the response's `x-smg-routed-worker-id`, which a gateway started with `--debug-headers` sends),
  and `prediction` is the policy's estimate for that
  worker: on the event index `overlap_blocks` of `request_blocks`, on the approximate tree
  `matched_units` of `input_units` with the `credited_units` the chosen worker is expected to have
  cached.

  With `--grand-central on` Grand Central places the request, each list it picked from is
  one entry, and four of these read differently:
  - `origin` is `engine`, whichever rule of the engine placed the request.
  - `prediction` is `null`.
  - `policy` is the profile that picked. Under the gateway's own routing settings an entry reads
    as a classic one: a pair's side is under that side's policy, and an entry whose profile the
    engine does not name, as one with no worker, is under the policy the settings name. Under a
    supplied policy document `policy` is the profile's own name, and empty where the engine names
    none: the settings name nothing that runs there. Custom profile names beyond 1,024 distinct
    names per process or longer than 256 bytes collapse to `other`, sharing that label with a
    profile literally named `other`.
  - The last entry is not always the response's `x-smg-routed-worker-id`. Under a document that
    picks a pair's decode behind its prefill, that decode may be decided again after the record is
    written: the record holds the prefill's entry alone. A decode the engine booked with its
    prefill has its entry too.
- A request that carries the header `x-smg-cache-trace: 1` gets the same response header whatever
  the two switches say: one request's evidence on a running gateway, without a restart. The header
  alone writes no log line; `SMG_CACHE_TRACE=1` keeps logging every dispatch, the opted-in ones
  included, and both switches keep their meaning for every other request.

## Testing without engines

`crates/mock_worker --engine realistic` is a vLLM-style engine: a pass scheduler with a token
budget, a block-level KV pool with reference counts, LRU and LIFO preemption, admission only when
the whole prompt fits, tail-first frees, KV events per pass on the gRPC stream and on the engines'
own ZMQ wires (`--kv-events-zmq-base-port`, `--kv-events-wire vllm|sglang`), an admin API with
fault hooks (drop, delay, publisher restart, pause) and engine truth, and timing from a
calibration file. The mock worker's replay binary (`replay`) replays a Mooncake-style trace through the
gateway and scores every decision against the fleet's arrival-time oracle and the engines' own
cached-token counts. The mock worker's README describes both binaries' flags.
