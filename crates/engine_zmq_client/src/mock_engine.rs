// Test-only mock engine, adapted from the Apache-2.0 reference
// `vllm-engine-core-client` (vllm-project/vllm): mock_engine.rs + test_utils.rs.
//
// Plays the Python `EngineCoreProc` role over ZMQ so the transport and
// connector can be loopback-tested without a GPU: a DEALER completes the
// HELLO/INIT/READY handshake, a DEALER registers on the input socket and
// receives requests, and a PUSH sends outputs back.

//! A mock engine for tests and test tooling: it plays the engine process's role over ZMQ, for the
//! crate's loopback tests and, behind `mock-engine`, for `mock-worker` and other crates' tests.

use std::time::Duration;

use bytes::Bytes;
use tokio::time::{sleep, timeout};
use zeromq::{
    prelude::{Socket, SocketRecv, SocketSend},
    util::PeerIdentity,
    DealerSocket, PushSocket, SocketOptions, ZmqMessage,
};

use crate::{
    codec::{decode_msgpack, dtype::ModelDtype, encode_msgpack, OpaqueValue},
    protocol::{
        handshake::{EngineCoreReadyResponse, HandshakeInitMessage, ReadyMessage},
        sglang::request::{ENCODER_DISPATCH_ERROR_REQ_TAG, ENCODER_DISPATCH_ERROR_WIRE_FIELDS},
        tokenspeed::request::TokenizedGenerateReqInput,
        vllm::{
            output::{EngineCoreOutputs, UtilityCallOutput, UtilityOutput},
            request::{EngineCoreRequest, EngineCoreRequestType, UtilityCall},
        },
    },
    transport::EngineId,
    Error, Result,
};

/// Every wait of the mock engine, the handshake's stages and each receive,
/// ends in `Error::HandshakeTimeout` naming the step after this long: a
/// servicer that never answers (or answers another test's engine) costs a
/// test thirty seconds and a message instead of a hung gate.
pub const MOCK_DEADLINE: Duration = Duration::from_secs(30);
const CONNECT_TIMEOUT: Duration = MOCK_DEADLINE;

/// Per-test IPC endpoint namespace backed by a unique temporary directory, so
/// concurrent tests never collide on socket paths.
#[cfg(test)]
pub struct IpcNamespace {
    dir: tempfile::TempDir,
}

#[cfg(test)]
impl IpcNamespace {
    pub fn new() -> std::io::Result<Self> {
        Ok(Self {
            dir: tempfile::TempDir::new()?,
        })
    }

    fn endpoint(&self, name: impl AsRef<std::path::Path>) -> String {
        format!("ipc://{}", self.dir.path().join(name).to_string_lossy())
    }

    pub fn handshake_endpoint(&self) -> String {
        self.endpoint("handshake.sock")
    }

    pub fn input_endpoint(&self) -> String {
        self.endpoint("input.sock")
    }

    pub fn output_endpoint(&self) -> String {
        self.endpoint("output.sock")
    }
}

/// A default post-init ready response for mock engines.
pub fn default_ready_response() -> EngineCoreReadyResponse {
    EngineCoreReadyResponse {
        sglang_managed: None,
        max_model_len: 1024 * 1024,
        num_gpu_blocks: 0,
        block_size: 16,
        dp_stats_address: None,
        dtype: ModelDtype::Float32,
        multimodal_encoder_dtype: None,
        vllm_version: "test-vllm-version".to_string(),
        world_size: 1,
        data_parallel_size: 1,
        tensor_parallel_size: 1,
        pipeline_parallel_size: 1,
        decode_context_parallel_size: 1,
        data_parallel_rank: 0,
        max_num_seqs: 256,
        max_num_batched_tokens: 8192,
        instance_id: "test-instance".to_string(),
        kv_cache_size_tokens: None,
        kv_cache_max_concurrency: None,
        kv_events_config: None,
        cache_trace_epochs: Vec::new(),
        positional_layouts: std::collections::BTreeMap::new(),
        tensor_aux_frames: false,
        request_types: Vec::new(),
        disaggregation_mode: None,
        bootstrap_host: None,
        bootstrap_port: None,
        model_type: None,
        architectures: Vec::new(),
        mrope_positions: None,
        spatial_merge_size: None,
        image_token_id: None,
        video_token_id: None,
        vision_patch_size: None,
        vision_downsample_ratio: None,
    }
}

/// [`default_ready_response`] as an SGLang plugin reports it: with its release
/// and the encode dispatch's failure notice among its declared structs.
pub fn sglang_ready_response() -> EngineCoreReadyResponse {
    EngineCoreReadyResponse {
        vllm_version: "sglang-0.5.21".to_string(),
        // The plugin of 0.5.20 and later declares the encode dispatch's
        // failure notice; the scheduler is then sent media to encode.
        positional_layouts: std::collections::BTreeMap::from([(
            ENCODER_DISPATCH_ERROR_REQ_TAG.to_string(),
            ENCODER_DISPATCH_ERROR_WIRE_FIELDS
                .map(str::to_string)
                .to_vec(),
        )]),
        ..default_ready_response()
    }
}

/// A direct worker with the request and output layouts for prompt logprobs.
pub fn tokenspeed_ready_response() -> EngineCoreReadyResponse {
    use crate::protocol::tokenspeed::{
        output::{BASE_COLUMN_NAMES, BATCH_TOKEN_ID_OUT_SLIM_TAG},
        request::TOKENIZED_GENERATE_REQ_INPUT_TAG,
    };

    let mut ready = default_ready_response();
    let fields = "rid http_worker_ipc input_text input_ids sampling_params return_logprob \
        logprob_start_len top_logprobs_num token_ids_logprob stream input_embeds session_params \
        custom_logit_processor return_hidden_states created_time bootstrap_host bootstrap_port \
        bootstrap_room input_multi_ids input_extra_infos input_ids_unpadded multimodal_inputs \
        validation_error data_parallel_rank cache_session_id cache_group_id shared_prefix_tokens \
        peer_holder peer_expected_tokens return_full_vocab_topk token_ids_logprob_rows";
    ready.positional_layouts.insert(
        TOKENIZED_GENERATE_REQ_INPUT_TAG.into(),
        fields.split_whitespace().map(str::to_owned).collect(),
    );
    let columns = "finish_reason_details spec_verify_ct accept_draft_tokens input_token_logprobs_val \
        input_token_logprobs_idx input_top_logprobs_val input_top_logprobs_idx \
        output_top_logprobs_val output_top_logprobs_idx kv_used_pages output_token_cumulative_probs_val \
        reasoning_tokens num_resident_tokens num_waiting_uncached_tokens request_timing \
        output_full_vocab_topk estimated_running_prefill_tokens estimated_prefill_token_rate \
        input_token_ids_logprobs_val";
    ready.positional_layouts.insert(
        BATCH_TOKEN_ID_OUT_SLIM_TAG.into(),
        BASE_COLUMN_NAMES
            .into_iter()
            .chain(columns.split_whitespace())
            .map(str::to_owned)
            .collect(),
    );
    ready
}

/// A zero-token completion with prompt logprobs in the declared columns.
pub fn tokenspeed_prompt_logprobs(
    request: &TokenizedGenerateReqInput,
    scalars: &serde_json::Value,
    rows: &serde_json::Value,
) -> serde_json::Value {
    use crate::protocol::tokenspeed::output::BATCH_TOKEN_ID_OUT_SLIM_TAG;

    let ids = &request.input_ids[request.logprob_start_len as usize..];
    serde_json::json!([
        BATCH_TOKEN_ID_OUT_SLIM_TAG,
        [request.rid],
        [[]],
        ["length"],
        [request.input_ids.len()],
        [0],
        [0],
        [[]],
        [[]],
        0,
        0,
        0,
        4,
        100,
        [null],
        [],
        [],
        [scalars],
        [ids],
        [],
        [],
        [],
        [],
        4,
        [],
        [],
        null,
        null,
        [],
        [],
        null,
        null,
        [rows]
    ])
}

/// A typed request received by a mock engine from the frontend.
#[derive(Debug)]
pub enum EngineInbound {
    /// An add-request (`EngineCoreRequestType::Add`). Boxed to keep the enum small.
    Add(Box<EngineCoreRequest>),
    /// An abort for the given request ids (`EngineCoreRequestType::Abort`).
    Abort(Vec<String>),
    /// A lockstep-group wake (`EngineCoreRequestType::StartDpWave`): start this
    /// wave unless this engine is the excluded one (`None` excludes no rank).
    StartDpWave {
        wave: u64,
        exclude_engine_index: Option<u32>,
    },
    /// A utility RPC (`EngineCoreRequestType::Utility`); answer it with
    /// [`MockEngineOutput::send_utility_reply`].
    Utility(UtilityCall),
}

/// The request-receiving half of a mock engine (frontend -> engine).
pub struct MockEngineInput {
    socket: DealerSocket,
}

impl MockEngineInput {
    /// Receive one request's raw frames (`[request_type, payload, aux..]`); the
    /// DEALER identity is already stripped.
    pub async fn recv_frames(&mut self) -> Result<Vec<Bytes>> {
        let message = within(
            "mock engine: a request from the servicer",
            self.socket.recv(),
        )
        .await?;
        Ok(message?.into_vec())
    }

    /// Receive and classify the next request.
    pub async fn recv(&mut self) -> Result<EngineInbound> {
        let frames = self.recv_frames().await?;
        let Some((type_frame, payload)) = frames.first().zip(frames.get(1)) else {
            return Err(Error::UnexpectedHandshakeMessage {
                message: format!("expected >=2 request frames, got {}", frames.len()),
            });
        };
        match EngineCoreRequestType::from_frame(type_frame) {
            Some(EngineCoreRequestType::Add) => {
                Ok(EngineInbound::Add(Box::new(decode_msgpack(payload)?)))
            }
            Some(EngineCoreRequestType::Abort) => {
                Ok(EngineInbound::Abort(decode_msgpack(payload)?))
            }
            Some(EngineCoreRequestType::StartDpWave) => {
                let (wave, exclude_engine_index) = decode_msgpack(payload)?;
                Ok(EngineInbound::StartDpWave {
                    wave,
                    exclude_engine_index,
                })
            }
            Some(EngineCoreRequestType::Utility) => {
                Ok(EngineInbound::Utility(decode_msgpack(payload)?))
            }
            None => Err(Error::UnexpectedHandshakeMessage {
                message: format!("unknown request type frame {:?}", type_frame.as_ref()),
            }),
        }
    }
}

/// The output-sending half of a mock engine (engine -> frontend).
pub struct MockEngineOutput {
    socket: PushSocket,
}

impl MockEngineOutput {
    /// Push a raw multi-frame output message (frame 0 plus any aux frames).
    pub async fn send_frames(&mut self, frames: Vec<Bytes>) -> Result<()> {
        let mut iter = frames.into_iter();
        let Some(first) = iter.next() else {
            return Err(Error::UnexpectedHandshakeMessage {
                message: "mock engine output needs at least one frame".to_string(),
            });
        };
        let mut message = ZmqMessage::from(first);
        for frame in iter {
            message.push_back(frame);
        }
        self.socket.send(message).await?;
        Ok(())
    }

    /// Encode and push one [`EngineCoreOutputs`] message (text path: single frame).
    pub async fn send_outputs(&mut self, outputs: &EngineCoreOutputs) -> Result<()> {
        self.send_frames(vec![Bytes::from(encode_msgpack(outputs)?)])
            .await
    }

    /// Answer a utility call as `EngineCoreProc` does: the method's return
    /// value, or the failure message of the exception it raised.
    pub async fn send_utility_reply(
        &mut self,
        engine_index: u32,
        call_id: i64,
        outcome: std::result::Result<OpaqueValue, String>,
    ) -> Result<()> {
        self.send_outputs(&EngineCoreOutputs::Utility(UtilityCallOutput {
            engine_index,
            timestamp: 0.0,
            output: UtilityOutput::from_outcome(call_id, outcome),
        }))
        .await
    }
}

/// One mock engine's frontend-facing sockets after a completed handshake.
pub struct MockEngine {
    /// The INIT message the frontend sent during handshake.
    pub init: HandshakeInitMessage,
    input: MockEngineInput,
    output: MockEngineOutput,
}

impl MockEngine {
    /// Split into independently-owned request and output halves (for concurrent
    /// recv/send, e.g. a request loop plus an output writer task).
    pub fn split(self) -> (MockEngineInput, MockEngineOutput) {
        (self.input, self.output)
    }

    /// Receive one request's raw frames. Convenience for sequential test drivers.
    pub async fn recv_request(&mut self) -> Result<Vec<Bytes>> {
        self.input.recv_frames().await
    }

    /// Receive and classify the next request. Convenience for sequential test
    /// drivers that care about the request type rather than the raw frames.
    pub async fn recv(&mut self) -> Result<EngineInbound> {
        self.input.recv().await
    }

    /// Push a raw multi-frame output. Convenience for sequential test drivers.
    pub async fn send_output(&mut self, frames: Vec<Bytes>) -> Result<()> {
        self.output.send_frames(frames).await
    }

    /// Answer a utility call. Convenience for sequential test drivers.
    pub async fn send_utility_reply(
        &mut self,
        engine_index: u32,
        call_id: i64,
        outcome: std::result::Result<OpaqueValue, String>,
    ) -> Result<()> {
        self.output
            .send_utility_reply(engine_index, call_id, outcome)
            .await
    }
}

fn ready_message(status: &str, engine_count: Option<usize>) -> ReadyMessage {
    ReadyMessage {
        status: Some(status.to_string()),
        local: Some(true),
        headless: Some(true),
        parallel_config_hash: None,
        engine_count,
    }
}

fn peer_identity(engine_id: &EngineId) -> Result<PeerIdentity> {
    PeerIdentity::try_from(engine_id.clone()).map_err(|error| Error::UnexpectedHandshakeMessage {
        message: format!(
            "invalid mock engine identity {:?}: {error}",
            engine_id.to_vec()
        ),
    })
}

/// `step` under the mock's deadline; the error names the step that hung.
async fn within<T>(step: &'static str, future: impl std::future::Future<Output = T>) -> Result<T> {
    timeout(MOCK_DEADLINE, future)
        .await
        .map_err(|_| Error::HandshakeTimeout {
            stage: step,
            timeout: MOCK_DEADLINE,
        })
}

/// Wait for a ZMQ endpoint to become connectable before dialing it, for up
/// to the mock's deadline: the frontend's bind of its socket file or its TCP
/// port. `connect_to_frontend` waits once; a mock engine process whose dial
/// should outlive the frontend's start waits in rounds of this first.
pub async fn wait_for_endpoint(endpoint: &str) -> Result<()> {
    // A dial to an endpoint nothing listens on yet fails at once, so wait
    // for the frontend's bind: its socket file, or its TCP port.
    timeout(CONNECT_TIMEOUT, async {
        if let Some(socket_path) = endpoint.strip_prefix("ipc://") {
            while tokio::net::UnixStream::connect(socket_path).await.is_err() {
                sleep(Duration::from_millis(20)).await;
            }
        } else if let Some(address) = endpoint.strip_prefix("tcp://") {
            while tokio::net::TcpStream::connect(address).await.is_err() {
                sleep(Duration::from_millis(20)).await;
            }
        }
    })
    .await
    .map_err(|_| Error::HandshakeTimeout {
        stage: "mock engine IPC endpoint",
        timeout: CONNECT_TIMEOUT,
    })
}

/// A mock engine between HELLO and READY: the frontend has answered its HELLO
/// with INIT, and the engine has not announced itself ready. A real engine
/// loads its model here, for as long as that takes.
pub struct MockEngineHandshake {
    handshake: DealerSocket,
    identity: PeerIdentity,
    /// The INIT message the frontend sent in response to HELLO.
    pub init: HandshakeInitMessage,
}

/// Dial a frontend-owned handshake endpoint and complete HELLO → INIT,
/// stopping short of READY.
pub async fn hello(
    handshake_address: &str,
    engine_id: impl Into<EngineId>,
) -> Result<MockEngineHandshake> {
    hello_in_group(handshake_address, engine_id, None).await
}

/// [`hello`] from an engine whose HELLO declares the size of the group it
/// dials with (`engine_count`, none when `None`).
pub async fn hello_in_group(
    handshake_address: &str,
    engine_id: impl Into<EngineId>,
    engine_count: Option<usize>,
) -> Result<MockEngineHandshake> {
    let engine_id = engine_id.into();
    let identity = peer_identity(&engine_id)?;

    wait_for_endpoint(handshake_address).await?;
    let mut handshake_options = SocketOptions::default();
    handshake_options.peer_identity(identity.clone());
    let mut handshake = DealerSocket::with_options(handshake_options);
    within(
        "mock engine: connecting to the handshake endpoint",
        handshake.connect(handshake_address),
    )
    .await??;

    handshake
        .send(ZmqMessage::from(encode_msgpack(&ready_message(
            "HELLO",
            engine_count,
        ))?))
        .await?;
    let init_frames = within("mock engine: INIT from the servicer", handshake.recv())
        .await??
        .into_vec();
    let [init_frame] = init_frames.as_slice() else {
        return Err(Error::UnexpectedHandshakeMessage {
            message: format!("expected one INIT frame, got {}", init_frames.len()),
        });
    };
    let init: HandshakeInitMessage = decode_msgpack(init_frame.as_ref())?;
    Ok(MockEngineHandshake {
        handshake,
        identity,
        init,
    })
}

/// Connect a mock engine to a frontend-owned handshake endpoint: HELLO → INIT →
/// READY, then register on the input socket with `ready_response` and open the
/// output PUSH socket.
pub async fn connect_to_frontend(
    handshake_address: &str,
    engine_id: impl Into<EngineId>,
    ready_response: EngineCoreReadyResponse,
) -> Result<MockEngine> {
    hello(handshake_address, engine_id)
        .await?
        .ready(ready_response)
        .await
}

impl MockEngineHandshake {
    /// Dial the handshake endpoint again on a fresh socket with the same
    /// identity, keeping the INIT already held: what a real engine's handshake
    /// socket does by itself when the frontend binds again while the engine is
    /// loading (libzmq reconnects a dialing socket transparently; this crate's
    /// pure-Rust sockets do not, so the mock dials anew).
    pub async fn redial(self, handshake_address: &str) -> Result<Self> {
        let Self { identity, init, .. } = self;
        wait_for_endpoint(handshake_address).await?;
        let mut handshake_options = SocketOptions::default();
        handshake_options.peer_identity(identity.clone());
        let mut handshake = DealerSocket::with_options(handshake_options);
        within(
            "mock engine: dialing the handshake endpoint again",
            handshake.connect(handshake_address),
        )
        .await??;
        Ok(Self {
            handshake,
            identity,
            init,
        })
    }

    /// Announce READY, then register on the input socket with `ready_response`
    /// and open the output PUSH socket.
    pub async fn ready(self, ready_response: EngineCoreReadyResponse) -> Result<MockEngine> {
        self.announce_ready().await?.register(ready_response).await
    }

    /// Announce READY and stop there, the data sockets not yet dialed: the
    /// instant between a real engine's READY and its input connection, held
    /// for as long as a test needs the frontend to act first (it turns to
    /// its input socket once the last READY is in).
    pub async fn announce_ready(self) -> Result<MockEngineReady> {
        let Self {
            mut handshake,
            identity,
            init,
        } = self;
        handshake
            .send(ZmqMessage::from(encode_msgpack(&ready_message(
                "READY", None,
            ))?))
            .await?;
        Ok(MockEngineReady { identity, init })
    }

    async fn register(
        identity: PeerIdentity,
        init: HandshakeInitMessage,
        ready_response: EngineCoreReadyResponse,
    ) -> Result<MockEngine> {
        let [input_address] = init.addresses.inputs.as_slice() else {
            return Err(Error::UnexpectedHandshakeMessage {
                message: format!(
                    "expected one input address, got {}",
                    init.addresses.inputs.len()
                ),
            });
        };
        let [output_address] = init.addresses.outputs.as_slice() else {
            return Err(Error::UnexpectedHandshakeMessage {
                message: format!(
                    "expected one output address, got {}",
                    init.addresses.outputs.len()
                ),
            });
        };

        // Register on the input socket: [ready_response] with the engine identity.
        wait_for_endpoint(input_address).await?;
        let mut input_options = SocketOptions::default();
        input_options.peer_identity(identity);
        let mut input = DealerSocket::with_options(input_options);
        within(
            "mock engine: connecting to the input endpoint",
            input.connect(input_address),
        )
        .await??;
        input
            .send(ZmqMessage::from(encode_msgpack(&ready_response)?))
            .await?;

        wait_for_endpoint(output_address).await?;
        let mut output = PushSocket::new();
        within(
            "mock engine: connecting to the output endpoint",
            output.connect(output_address),
        )
        .await??;

        Ok(MockEngine {
            init,
            input: MockEngineInput { socket: input },
            output: MockEngineOutput { socket: output },
        })
    }
}

/// A mock engine that has announced READY and not yet registered on the
/// input socket.
pub struct MockEngineReady {
    identity: PeerIdentity,
    init: HandshakeInitMessage,
}

impl MockEngineReady {
    /// Register on the input socket with `ready_response` and open the
    /// output PUSH socket.
    pub async fn register(self, ready_response: EngineCoreReadyResponse) -> Result<MockEngine> {
        let Self { identity, init } = self;
        MockEngineHandshake::register(identity, init, ready_response).await
    }
}

/// An engine generation's input DEALER dialing the frontend's input endpoint
/// anew, as libzmq's does by itself when the frontend binds again under a
/// connected engine: no handshake and no registration, which an engine says
/// once at its start. Dropping the half is that generation's exit.
pub async fn redial_input(
    input_address: &str,
    engine_id: impl Into<EngineId>,
) -> Result<MockEngineInput> {
    let identity = peer_identity(&engine_id.into())?;
    wait_for_endpoint(input_address).await?;
    let mut input_options = SocketOptions::default();
    input_options.peer_identity(identity);
    let mut socket = DealerSocket::with_options(input_options);
    within(
        "mock engine: dialing the input endpoint again",
        socket.connect(input_address),
    )
    .await??;
    Ok(MockEngineInput { socket })
}
