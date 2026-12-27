"""Golden scheduler-stats messages for the cached-tokens-by-source decode.

Regenerates the hex payloads and the expected counts in the tests of
`crates/engine_zmq_client/src/protocol/cache_hits.rs` from vLLM's own
`MsgpackEncoder`, and the counts from vLLM's own logger logic
(`PrometheusStatLogger.record`, `vllm/v1/metrics/loggers.py` L1191-L1207 at
v0.35.0), which the tests expect exactly. Needs only CPU: a Python with
vLLM's source and its Python dependencies, no engine. Run it with vLLM 0.35.0
for the messages that carry `hits_by_source` (0.32 on) and with 0.31.0 for
the message before it:

    python crates/engine_zmq_client/scripts/generate_cache_hits_golden.py
"""

import json
import sys

from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.metrics.stats import PrefixCacheStats, SchedulerStats
from vllm.v1.serial_utils import MsgpackEncoder

try:
    from vllm.v1.metrics.cache_hit_source import CacheHitSource
except ImportError:  # vLLM before 0.32: no split by tier
    CacheHitSource = None


def message(stats: SchedulerStats, engine_index: int = 0) -> str:
    frames = MsgpackEncoder().encode(
        EngineCoreOutputs(engine_index=engine_index, scheduler_stats=stats, timestamp=1.5)
    )
    assert len(frames) == 1, "a stats-only message has no aux frames"
    return bytes(frames[0]).hex()


def counted(stats: SchedulerStats) -> dict[str, int]:
    """What `PrometheusStatLogger.record` adds to
    `vllm:prompt_tokens_cached_by_source` for one step (0.32 on)."""
    counts = {source.value: 0 for source in CacheHitSource}
    counts[CacheHitSource.DEVICE.value] += stats.prefix_cache_stats.hits
    connector = stats.connector_prefix_cache_stats
    if connector is not None:
        for tier, tokens in connector.hits_by_source.items():
            # A plain string is a tier this release does not know. vLLM's
            # own frontend refuses such a message when it decodes it; this
            # client counts it as external_unspecified.
            label = tier.value if isinstance(tier, CacheHitSource) else tier
            label = label if label in counts else "external_unspecified"
            counts[label] += tokens
    return counts


def local(admissions: list[tuple[int, int]]) -> PrefixCacheStats:
    stats = PrefixCacheStats()
    for queries, hits in admissions:
        stats.record(num_tokens=queries, num_hits=hits, preempted=False)
    return stats


def split_cases():
    S = CacheHitSource
    # Local hits only, no connector; a preempted request's re-admission is
    # not counted.
    s = SchedulerStats(num_running_reqs=2, num_waiting_reqs=1, kv_cache_usage=0.5)
    s.prefix_cache_stats = local([(300, 128), (200, 64)])
    s.prefix_cache_stats.record(num_tokens=100, num_hits=96, preempted=True)
    yield "LOCAL_ONLY", s, 0

    # A connector with a host and a disk tier and a P2P hit; one admission
    # whose split does not sum to its hits (vLLM records it as
    # external_unspecified) and one preempted re-admission (not counted).
    s = SchedulerStats(num_running_reqs=3, kv_cache_usage=0.25)
    s.prefix_cache_stats = local([(512, 256)])
    c = PrefixCacheStats()
    c.record(256, 160, False, hits_by_source={S.HOST: 128, S.DISK: 32})
    c.record(64, 48, False, hits_by_source={S.P2P: 48})
    c.record(32, 16, False, hits_by_source={S.HOST: 8})
    c.record(64, 64, True)
    s.connector_prefix_cache_stats = c
    yield "CONNECTOR_TIERS", s, 0

    # A tier this client does not know, as a newer engine would send it.
    s = SchedulerStats(num_running_reqs=1, kv_cache_usage=0.125)
    s.prefix_cache_stats = local([(64, 0)])
    c = PrefixCacheStats(requests=1, queries=128, hits=80)
    c.hits_by_source = {S.HOST: 16, "cxl": 64}
    s.connector_prefix_cache_stats = c
    yield "UNKNOWN_TIER", s, 0

    # A decode step with a connector: nothing admitted, nothing cached.
    s = SchedulerStats(num_running_reqs=4, kv_cache_usage=0.75)
    s.connector_prefix_cache_stats = PrefixCacheStats()
    yield "NO_HITS", s, 0


def before_split_cases():
    # vLLM before 0.32 sends the connector's hits without a split; its
    # frontend serves them as vllm:external_prefix_cache_hits only.
    s = SchedulerStats(num_running_reqs=2, kv_cache_usage=0.5)
    s.prefix_cache_stats = local([(256, 64)])
    c = PrefixCacheStats()
    c.record(num_tokens=192, num_hits=96, preempted=False)
    c.record(num_tokens=64, num_hits=64, preempted=True)
    s.connector_prefix_cache_stats = c
    yield "BEFORE_SPLIT", s, 0


out = {}
if CacheHitSource is None:
    for name, stats, index in before_split_cases():
        out[name] = {
            "engine_index": index,
            "hex": message(stats, index),
            "prefix_cache_hits": stats.prefix_cache_stats.hits,
            "external_prefix_cache_hits": stats.connector_prefix_cache_stats.hits,
        }
else:
    for name, stats, index in split_cases():
        out[name] = {
            "engine_index": index,
            "hex": message(stats, index),
            "counted": counted(stats),
        }
json.dump(out, sys.stdout, indent=1)
print()
