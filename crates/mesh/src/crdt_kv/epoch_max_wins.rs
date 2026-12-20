//! Rate-limit shard merge: `rl:` values are stored as shard states carrying a live-point frontier
//! and the newest tombstone boundary, so compaction cannot resurrect a pre-tombstone insert.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

use super::{operation::Operation, replica::ReplicaId};
use crate::transport::limits::MAX_STREAM_CHUNK_BYTES;

/// Fixed application payload size: 8-byte epoch + 8-byte count.
pub const EPOCH_MAX_WINS_ENCODED_LEN: usize = 16;

/// The epoch and count decoded from an epoch-max-wins payload, owned apart from the source bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpochCount {
    pub epoch: u64,
    pub count: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub(super) struct RateLimitVersion {
    pub timestamp: u64,
    pub replica_id: ReplicaId,
}

impl RateLimitVersion {
    pub(super) fn new(timestamp: u64, replica_id: ReplicaId) -> Self {
        Self {
            timestamp,
            replica_id,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct LivePoint {
    value: EpochCount,
    version: RateLimitVersion,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct RateLimitShard {
    live_points: Vec<LivePoint>,
    tombstone_version: Option<RateLimitVersion>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum RateLimitState {
    Live(RateLimitShard),
    Tombstone(RateLimitVersion),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ValueWinner {
    Local,
    Remote,
    Equal,
}

/// Payload is a big-endian u64 epoch followed by a big-endian i64 count; `rl:` inserts normalize it
/// into a `RateLimitShard` before storing.
#[must_use]
pub fn encode(epoch: u64, count: i64) -> [u8; EPOCH_MAX_WINS_ENCODED_LEN] {
    let mut buf = [0u8; EPOCH_MAX_WINS_ENCODED_LEN];
    buf[0..8].copy_from_slice(&epoch.to_be_bytes());
    buf[8..16].copy_from_slice(&count.to_be_bytes());
    buf
}

/// Accepts a normalized shard state or a raw payload; `None` means malformed.
#[must_use]
pub fn decode(bytes: &[u8]) -> Option<EpochCount> {
    decode_shard(bytes)
        .and_then(|shard| shard.current_value())
        .or_else(|| decode_raw_epoch_count(bytes))
}

fn decode_raw_epoch_count(bytes: &[u8]) -> Option<EpochCount> {
    if bytes.len() != EPOCH_MAX_WINS_ENCODED_LEN {
        return None;
    }
    let epoch = u64::from_be_bytes(bytes[0..8].try_into().ok()?);
    let count = i64::from_be_bytes(bytes[8..16].try_into().ok()?);
    Some(EpochCount { epoch, count })
}

/// Caps a decoded shard so a hostile peer cannot force a multi-MB allocation via a forged
/// `live_points` length prefix.
const MAX_SHARD_BYTES: u64 = 64 * 1024;

/// Fixed prefix for relayed tombstone markers. A 40-byte marker can't decode as a non-empty
/// shard (one `LivePoint` alone takes 48 bytes) or as a 16-byte raw payload, so pre-upgrade
/// peers drop the marker while applying its paired `Remove`.
const TOMBSTONE_MARKER_MAGIC: [u8; 16] = *b"\xffSMG_EMW_TOMB_V1";
const TOMBSTONE_MARKER_LEN: usize = 16 + 8 + 16;

/// Caps `EpochMaxWins` keys so a relayed tombstone marker and its companion `Remove` fit in one
/// `MAX_STREAM_CHUNK_BYTES` `CrdtBatch` (160 B non-key estimated overhead across both `CrdtOp`s).
pub(crate) const MAX_EPOCH_MAX_WINS_KEY_BYTES: usize =
    (MAX_STREAM_CHUNK_BYTES - (TOMBSTONE_MARKER_LEN + 2 * (36 + 24))) / 2;

fn encode_tombstone_marker(version: RateLimitVersion) -> Vec<u8> {
    let mut buf = Vec::with_capacity(TOMBSTONE_MARKER_LEN);
    buf.extend_from_slice(&TOMBSTONE_MARKER_MAGIC);
    buf.extend_from_slice(&version.timestamp.to_be_bytes());
    buf.extend_from_slice(&version.replica_id.to_bytes());
    buf
}

fn decode_tombstone_marker(bytes: &[u8]) -> Option<RateLimitVersion> {
    if bytes.len() != TOMBSTONE_MARKER_LEN || !bytes.starts_with(&TOMBSTONE_MARKER_MAGIC) {
        return None;
    }
    let timestamp = u64::from_be_bytes(bytes[16..24].try_into().ok()?);
    let replica_bytes: [u8; 16] = bytes[24..40].try_into().ok()?;
    Some(RateLimitVersion::new(
        timestamp,
        ReplicaId::from_bytes(replica_bytes),
    ))
}

fn encode_shard(shard: &RateLimitShard) -> Option<Vec<u8>> {
    bincode::serialize(shard).ok()
}

fn decode_shard(bytes: &[u8]) -> Option<RateLimitShard> {
    use bincode::Options;
    let shard: RateLimitShard = bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .allow_trailing_bytes()
        .with_limit(MAX_SHARD_BYTES)
        .deserialize(bytes)
        .ok()?;
    (!shard.live_points.is_empty()).then_some(shard)
}

fn compare_epoch_count(local: EpochCount, remote: EpochCount) -> ValueWinner {
    match local.epoch.cmp(&remote.epoch) {
        Ordering::Greater => ValueWinner::Local,
        Ordering::Less => ValueWinner::Remote,
        Ordering::Equal => match local.count.cmp(&remote.count) {
            Ordering::Greater => ValueWinner::Local,
            Ordering::Less => ValueWinner::Remote,
            Ordering::Equal => ValueWinner::Equal,
        },
    }
}

impl RateLimitShard {
    fn from_live_point(point: LivePoint) -> Self {
        Self {
            live_points: vec![point],
            tombstone_version: None,
        }
    }

    fn current_value(&self) -> Option<EpochCount> {
        self.live_points
            .iter()
            .map(|point| point.value)
            .reduce(
                |current, candidate| match compare_epoch_count(current, candidate) {
                    ValueWinner::Remote => candidate,
                    ValueWinner::Local | ValueWinner::Equal => current,
                },
            )
    }

    fn newest_live_version(&self) -> Option<RateLimitVersion> {
        self.live_points.iter().map(|point| point.version).max()
    }

    fn merged(
        mut points: Vec<LivePoint>,
        tombstone_version: Option<RateLimitVersion>,
    ) -> Option<Self> {
        points.retain(|point| tombstone_version.is_none_or(|tombstone| point.version > tombstone));
        if points.is_empty() {
            return None;
        }

        points.sort_by_key(|point| std::cmp::Reverse(point.version));
        let mut suffix_best: Option<EpochCount> = None;
        let mut frontier = Vec::new();
        for point in points {
            let keep = suffix_best.is_none_or(|best| {
                matches!(compare_epoch_count(point.value, best), ValueWinner::Local)
            });
            if keep {
                suffix_best = Some(match suffix_best {
                    Some(best) => match compare_epoch_count(best, point.value) {
                        ValueWinner::Remote => point.value,
                        ValueWinner::Local | ValueWinner::Equal => best,
                    },
                    None => point.value,
                });
                frontier.push(point);
            }
        }
        frontier.sort_by_key(|point| point.version);

        Some(Self {
            live_points: frontier,
            tombstone_version,
        })
    }

    fn live_points_after_tombstone(
        &self,
        tombstone_version: Option<RateLimitVersion>,
    ) -> Vec<LivePoint> {
        self.live_points
            .iter()
            .filter(|point| tombstone_version.is_none_or(|tombstone| point.version > tombstone))
            .cloned()
            .collect()
    }
}

impl RateLimitState {
    fn tombstone_version(&self) -> Option<RateLimitVersion> {
        match self {
            Self::Live(shard) => shard.tombstone_version,
            Self::Tombstone(version) => Some(*version),
        }
    }

    fn live_points_after_tombstone(
        &self,
        tombstone_version: Option<RateLimitVersion>,
    ) -> Vec<LivePoint> {
        match self {
            Self::Live(shard) => shard.live_points_after_tombstone(tombstone_version),
            Self::Tombstone(_) => Vec::new(),
        }
    }

    pub(super) fn merge(self, other: Self) -> Option<Self> {
        let tombstone_version = self.tombstone_version().max(other.tombstone_version());
        let mut live_points = self.live_points_after_tombstone(tombstone_version);
        live_points.extend(other.live_points_after_tombstone(tombstone_version));

        match RateLimitShard::merged(live_points, tombstone_version) {
            Some(shard) => Some(Self::Live(shard)),
            None => tombstone_version.map(Self::Tombstone),
        }
    }

    pub(super) fn encode_live(&self) -> Option<Vec<u8>> {
        match self {
            Self::Live(shard) => encode_shard(shard),
            Self::Tombstone(_) => None,
        }
    }

    fn newest_version(&self) -> Option<RateLimitVersion> {
        match self {
            Self::Live(shard) => shard.newest_live_version(),
            Self::Tombstone(version) => Some(*version),
        }
    }

    pub(super) fn into_operation(
        self,
        key: String,
        relay_version: Option<RateLimitVersion>,
    ) -> Option<Operation> {
        match self {
            Self::Live(shard) => {
                let mut live_version = shard.newest_live_version()?;
                if let Some(relay_version) = relay_version {
                    live_version = live_version.max(relay_version);
                }
                Some(Operation::insert(
                    key,
                    encode_shard(&shard)?,
                    live_version.timestamp,
                    live_version.replica_id,
                ))
            }
            Self::Tombstone(version) => {
                if let Some(wire_version) = relay_version.filter(|relay| *relay > version) {
                    return Some(Operation::insert(
                        key,
                        encode_tombstone_marker(version),
                        wire_version.timestamp,
                        wire_version.replica_id,
                    ));
                }
                Some(Operation::remove(
                    key,
                    version.timestamp,
                    version.replica_id,
                ))
            }
        }
    }
}

pub(super) fn state_from_insert_value(
    value: &[u8],
    version: RateLimitVersion,
) -> Option<RateLimitState> {
    if let Some(tombstone) = decode_tombstone_marker(value) {
        return (tombstone < version).then_some(RateLimitState::Tombstone(tombstone));
    }
    if let Some(shard) = decode_shard(value) {
        return Some(RateLimitState::Live(shard));
    }
    decode_raw_epoch_count(value).map(|value| {
        RateLimitState::Live(RateLimitShard::from_live_point(LivePoint {
            value,
            version,
        }))
    })
}

pub(crate) fn relayed_tombstone_remove(op: &Operation) -> Option<Operation> {
    let Operation::Insert {
        key,
        value,
        timestamp,
        replica_id,
    } = op
    else {
        return None;
    };
    let logical = decode_tombstone_marker(value)?;
    let wire = RateLimitVersion::new(*timestamp, *replica_id);
    (key.len() <= MAX_EPOCH_MAX_WINS_KEY_BYTES && logical < wire)
        .then(|| Operation::remove(key.clone(), logical.timestamp, logical.replica_id))
}

pub(super) fn op_exceeds_tombstone(op: &Operation, tombstone: RateLimitVersion) -> bool {
    let version = RateLimitVersion::new(op.timestamp(), op.replica_id());
    match op {
        Operation::Remove { .. } => version > tombstone,
        Operation::Insert { value, .. } => state_from_insert_value(value, version)
            .and_then(|state| state.newest_version())
            .is_some_and(|newest| newest > tombstone),
    }
}

pub(super) fn compact_state<'a>(
    operations: impl IntoIterator<Item = &'a Operation>,
) -> Option<(RateLimitState, RateLimitVersion)> {
    let mut state: Option<RateLimitState> = None;
    let mut max_wire_version: Option<RateLimitVersion> = None;

    for operation in operations {
        let version = RateLimitVersion::new(operation.timestamp(), operation.replica_id());
        let operation_state = match operation {
            Operation::Insert { value, .. } => match state_from_insert_value(value, version) {
                Some(state) => state,
                None => continue,
            },
            Operation::Remove { .. } => RateLimitState::Tombstone(version),
        };
        max_wire_version = Some(max_wire_version.map_or(version, |cur| cur.max(version)));
        state = Some(match state {
            Some(current) => current.merge(operation_state)?,
            None => operation_state,
        });
    }

    let state = state?;
    let mut wire_version = max_wire_version?;
    if let Some(newest) = state.newest_version() {
        wire_version = wire_version.max(newest);
    }
    Some((state, wire_version))
}

pub(super) fn compact_operations<'a>(
    operations: impl IntoIterator<Item = &'a Operation>,
) -> Option<Operation> {
    let mut key = None;
    let (state, wire_version) = compact_state(operations.into_iter().inspect(|op| {
        key.get_or_insert_with(|| op.key().to_string());
    }))?;
    state.into_operation(key?, Some(wire_version))
}

#[cfg(test)]
#[must_use]
fn merge(local: &[u8], remote: &[u8]) -> Vec<u8> {
    match (decode_shard(local), decode_shard(remote)) {
        (Some(local_shard), Some(remote_shard)) => {
            let Some(RateLimitState::Live(shard)) =
                RateLimitState::Live(local_shard).merge(RateLimitState::Live(remote_shard))
            else {
                panic!("test helper expected a live shard result");
            };
            encode_shard(&shard).unwrap_or_else(|| local.to_vec())
        }
        (Some(_), None) | (None, None) => local.to_vec(),
        (None, Some(_)) => remote.to_vec(),
    }
}

#[cfg(test)]
#[path = "../../tests/unit/crdt_kv/epoch_max_wins/tests.rs"]
mod tests;
