use std::time::Duration;

pub const MAX_MESSAGE_SIZE: usize = 10 * 1024 * 1024;

pub const STREAM_CHUNK_OVERHEAD_MARGIN: usize = 64 * 1024;

/// Senders MUST split values larger than this into multiple chunks via `chunk_value` in the
/// transport's chunking module.
pub const MAX_STREAM_CHUNK_BYTES: usize = MAX_MESSAGE_SIZE - STREAM_CHUNK_OVERHEAD_MARGIN;

pub const DEFAULT_MAX_CHUNKS_PER_BATCH: usize = 5;

pub const STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(60);

/// Must stay well inside [`STREAM_IDLE_TIMEOUT`] so a stream with nothing to sync stays open.
pub const STREAM_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(15);

pub const TLS_HANDSHAKE_TIMEOUT: Duration = STREAM_IDLE_TIMEOUT;
