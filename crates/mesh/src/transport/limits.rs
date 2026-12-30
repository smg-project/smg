use std::time::Duration;

/// Maximum gRPC message size (encode and decode caps applied on every tonic channel/builder in this
/// crate).
pub const MAX_MESSAGE_SIZE: usize = 10 * 1024 * 1024;

/// Headroom reserved below [`MAX_MESSAGE_SIZE`] for protobuf envelope overhead (field tags,
/// lengths, repeated wrappers).
pub const STREAM_CHUNK_OVERHEAD_MARGIN: usize = 64 * 1024;

/// Senders MUST split values larger than this into multiple chunks via `chunk_value` in the
/// transport's chunking module.
pub const MAX_STREAM_CHUNK_BYTES: usize = MAX_MESSAGE_SIZE - STREAM_CHUNK_OVERHEAD_MARGIN;

/// Default cap on how many chunk entries a single `StreamBatch` frame may carry.
pub const DEFAULT_MAX_CHUNKS_PER_BATCH: usize = 5;

/// How long an inbound or outbound `sync_stream` receive loop waits for a frame before it closes
/// the stream.
pub const STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(60);

/// Must stay well inside [`STREAM_IDLE_TIMEOUT`] so a stream with nothing to sync stays open.
pub const STREAM_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(15);

/// How long the mesh listener gives a connection to finish its TLS handshake: past it the
/// connection is closed and the peer dials again.
pub const TLS_HANDSHAKE_TIMEOUT: Duration = STREAM_IDLE_TIMEOUT;
