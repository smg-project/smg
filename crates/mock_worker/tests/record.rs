//! A recorded engine replays without it: the recorder (`--record-upstream`
//! with `--record`) between a caller and a worker that stands for the engine,
//! then the record file alone under `--script`. A test binary of its own: a
//! recorded line in the process's store changes what a miss reads on every
//! gRPC worker of the process.

use std::{
    io,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use anyhow::Context as _;
use futures::StreamExt as _;
use mock_worker::{
    config::{Config, ReplayConfig, SchedulerWire},
    grpc, script,
};
use serde_json::json;
use smg_grpc_client::{
    sglang_proto as sg, tokenspeed_proto as ts, SglangSchedulerClient, TokenSpeedSchedulerClient,
};
use tokio::net::TcpListener;

mod common;
use common::generate;

/// A canned worker with no tokenizer files: a text answer cannot be encoded.
fn config(replay: ReplayConfig) -> Config {
    Config {
        model_id: "record-test".to_string(),
        tokenizer_path: "/nonexistent/tokenizer-dir".to_string(),
        output_tokens: 3,
        replay,
        ..Config::default()
    }
}

/// Serve `cfg` as a gRPC worker on a free port: the caller's client and the
/// port.
async fn start(cfg: Config) -> anyhow::Result<(TokenSpeedSchedulerClient, u16)> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .context("bind a free port")?;
    let port = listener.local_addr().context("listener address")?.port();
    #[expect(
        clippy::disallowed_methods,
        reason = "the server serves until the test process exits"
    )]
    let _server = tokio::spawn(grpc::serve_with_listener(Arc::new(cfg), listener));
    let client = TokenSpeedSchedulerClient::connect(&format!("http://127.0.0.1:{port}"))
        .await
        .map_err(anyhow::Error::from_boxed)
        .context("connect to the worker")?;
    Ok((client, port))
}

fn request(
    id: &str,
    input_ids: &[u32],
    stream: bool,
    logprobs: bool,
    n: u32,
) -> ts::GenerateRequest {
    ts::GenerateRequest {
        request_id: id.to_string(),
        tokenized: Some(ts::TokenizedInput {
            input_ids: input_ids.to_vec(),
            original_text: String::new(),
        }),
        sampling_params: Some(ts::SamplingParams {
            n,
            ..Default::default()
        }),
        stream,
        return_logprob: logprobs,
        ..Default::default()
    }
}

/// What the workers of a test log while a guard of [`Logged::capture`]
/// stands: the test's runtime drives them on its own thread, whose
/// subscriber the guard is.
#[derive(Clone, Default)]
struct Logged(Arc<Mutex<Vec<u8>>>);

impl Logged {
    /// Capture this thread's events until the guard drops.
    fn capture(&self) -> tracing::subscriber::DefaultGuard {
        let writer = self.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(move || writer.clone())
            .finish();
        tracing::subscriber::set_default(subscriber)
    }

    /// The captured lines that contain `needle`, oldest first.
    fn lines_containing(&self, needle: &str) -> Vec<String> {
        let bytes = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        String::from_utf8_lossy(&bytes)
            .lines()
            .filter(|line| line.contains(needle))
            .map(str::to_string)
            .collect()
    }
}

impl io::Write for Logged {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// What a call read: the frames it delivered, and the status it ended with
/// where it failed.
type Told = (Vec<ts::GenerateResponse>, Option<(tonic::Code, String)>);

/// Send `req` and read the response to its end.
async fn delivered(client: &TokenSpeedSchedulerClient, req: ts::GenerateRequest) -> Told {
    let ended = |status: tonic::Status| Some((status.code(), status.message().to_string()));
    let mut stream = match client.generate(req).await {
        Ok(stream) => stream,
        Err(status) => return (Vec::new(), ended(status)),
    };
    let mut frames = Vec::new();
    while let Some(frame) = stream.next().await {
        match frame {
            Ok(frame) => frames.push(*frame),
            Err(status) => return (frames, ended(status)),
        }
    }
    stream.mark_completed();
    (frames, None)
}

/// The logprobs of each completion the SGLang worker on `port` answers `req`
/// with.
async fn scored(
    port: u16,
    req: sg::GenerateRequest,
) -> anyhow::Result<Vec<Option<sg::OutputLogProbs>>> {
    let client = SglangSchedulerClient::connect(&format!("http://127.0.0.1:{port}"))
        .await
        .map_err(anyhow::Error::from_boxed)
        .context("connect to the worker")?;
    let mut stream = client.generate(req).await.context("an answer")?;
    let mut completions = Vec::new();
    while let Some(frame) = stream.next().await {
        let frame = frame.context("a response frame")?;
        if let Some(sg::generate_response::Response::Complete(complete)) = &frame.response {
            completions.push(complete.output_logprobs.clone());
        }
    }
    stream.mark_completed();
    Ok(completions)
}

/// One recording and its replay: the engine at `engine` says `answers` to
/// `asks` through a recorder that writes `lines` lines, and a replay of the
/// file alone is asked in `order`. Every call reads at the replay what it read
/// at the recording, which is returned.
async fn round(
    record: std::path::PathBuf,
    engine: u16,
    answers: Vec<serde_json::Value>,
    asks: &[ts::GenerateRequest],
    lines: usize,
    order: &[usize],
) -> anyhow::Result<Vec<Told>> {
    let answers = answers
        .iter()
        .map(script::Answer::parse)
        .collect::<Result<Vec<_>, String>>()
        .map_err(anyhow::Error::msg)
        .context("an answer")?;
    script::enqueue(&format!("grpc:{engine}"), answers).context("a started worker")?;
    let (recorder, _) = start(config(ReplayConfig {
        record_upstream: Some(format!("grpc://127.0.0.1:{engine}")),
        record: Some(record.clone()),
        ..ReplayConfig::default()
    }))
    .await
    .context("the recorder starts")?;
    let mut recorded = Vec::new();
    for ask in asks {
        recorded.push(delivered(&recorder, ask.clone()).await);
    }
    let written = || {
        let text = std::fs::read_to_string(&record).unwrap_or_default();
        text.lines().count()
    };
    for _ in 0..500 {
        if written() == lines {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(written(), lines, "a line for each choice a call asked");
    let (replay, _) = start(config(ReplayConfig {
        script: Some(record),
        ..ReplayConfig::default()
    }))
    .await
    .context("the replay starts")?;
    for &at in order {
        let replayed = delivered(&replay, asks[at].clone()).await;
        assert_eq!(replayed, recorded[at], "{}", asks[at].request_id);
    }
    Ok(recorded)
}

#[tokio::test]
async fn a_recorded_engine_replays_frame_for_frame_without_it() {
    let dir = tempfile::tempdir().expect("temp dir");
    let record = dir.path().join("session.jsonl");

    // The engine: a worker whose queue holds what it says, in the order asked.
    let (_, engine) = start(config(ReplayConfig::default()))
        .await
        .expect("the engine starts");

    // A session of info calls alone, ahead of any recorded line in the
    // process: its replay answers the engine's model info, not its own.
    let info_only = dir.path().join("info-only.jsonl");
    let (recorder, _) = start(config(ReplayConfig {
        record_upstream: Some(format!("grpc://127.0.0.1:{engine}")),
        record: Some(info_only.clone()),
        ..ReplayConfig::default()
    }))
    .await
    .expect("the recorder starts");
    let recorded = recorder
        .get_model_info()
        .await
        .expect("the engine's model info through the recorder");
    let (replay, _) = start(Config {
        model_id: "another-model".to_string(),
        // The start flag seeds the entry the admin API patches: the
        // recorded answer stands over it as well.
        supports_vision: Some(true),
        ..config(ReplayConfig {
            script: Some(info_only),
            ..ReplayConfig::default()
        })
    })
    .await
    .expect("the replay starts");
    let replayed = replay.get_model_info().await.expect("the replay answers");
    assert_eq!(replayed.served_model_name, recorded.served_model_name);
    assert_eq!(replayed.served_model_name, "record-test");
    assert!(!recorded.supports_vision, "the engine's own answer");
    assert!(!replayed.supports_vision, "the recorded answer stands");
    // The session left a record file with no line. It is a recording all the
    // same: a request finds nothing in it and fails, where it would read the
    // worker's own answer under the engine's model info.
    let missed = match replay
        .generate(request("unrecorded", &[8, 8], false, false, 1))
        .await
    {
        Err(error) => error,
        Ok(_) => panic!("a recording with no line answers no request"),
    };
    assert_eq!(missed.code(), tonic::Code::Internal, "{missed}");
    assert!(
        missed.message().contains("not in the record file"),
        "{missed}"
    );

    let said = |answer: serde_json::Value| script::Answer::parse(&answer).expect("an answer");
    script::enqueue(
        &format!("grpc:{engine}"),
        vec![
            said(json!({
                "output_ids": [10, 11, 12], "matched_stop": "</s>", "cached_tokens": 2,
                "prompt_tokens": 7, "logprobs": [-0.5, -1.0, -1.5], "chunk_tokens": 2,
            })),
            said(json!({"output_ids": [20, 21], "finish_reason": "length"})),
            said(json!({"output_ids": [30]})),
            said(json!({"output_ids": [31, 32]})),
            said(json!({"output_text": "no tokenizer here"})),
            said(json!({"output_text": "", "status": {
                "code": 3, "message": "the picture does not decode",
                "trailers": {"smg-media-code": "invalid_multimodal_request", "smg-media-fault": "client"},
            }})),
        ],
    )
    .expect("a started worker");

    let (recorder, _) = start(config(ReplayConfig {
        record_upstream: Some(format!("grpc://127.0.0.1:{engine}")),
        record: Some(record.clone()),
        ..ReplayConfig::default()
    }))
    .await
    .expect("the recorder starts");
    // One prompt asked two ways, a request for two choices, and a refusal.
    let asks = [
        request("streamed", &[1, 2, 3], true, true, 1),
        request("whole", &[1, 2, 3], false, false, 1),
        request("two", &[4, 5], false, false, 2),
    ];
    let refused = request("refused", &[6], false, false, 1);
    let mut recorded = Vec::new();
    for ask in &asks {
        recorded.push(
            generate(&recorder, ask.clone())
                .await
                .expect("the engine answers through the recorder"),
        );
    }
    let refusal = match recorder.generate(refused.clone()).await {
        Err(error) => error,
        Ok(_) => panic!("the engine refuses a text it cannot encode"),
    };
    assert_eq!(refusal.code(), tonic::Code::FailedPrecondition, "{refusal}");
    // A refusal whose trailers say what kind of failure it is: a gateway
    // answers its client by them.
    let undecodable = request("undecodable", &[7], false, false, 1);
    let said_why = |status: &tonic::Status| {
        ["smg-media-code", "smg-media-fault"].map(|name| {
            let value = status.metadata().get(name);
            value
                .and_then(|value| value.to_str().ok())
                .map(str::to_string)
        })
    };
    let fault = match recorder.generate(undecodable.clone()).await {
        Err(error) => error,
        Ok(_) => panic!("the engine refuses the picture"),
    };
    assert_eq!(
        said_why(&fault),
        [
            Some("invalid_multimodal_request".to_string()),
            Some("client".to_string())
        ],
        "{fault}"
    );

    // A line is written when its call is over on the recorder's side, which
    // the caller's end of the stream does not wait for.
    let lines = || {
        std::fs::read_to_string(&record)
            .unwrap_or_default()
            .lines()
            .count()
    };
    for _ in 0..500 {
        if lines() == 6 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(lines(), 6, "one line a choice, the refusals' among them");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        for file in [record.clone(), record.with_extension("info.jsonl")] {
            let mode = std::fs::metadata(&file)
                .expect("a file of the recorder")
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o600, "a recording is its owner's alone");
        }
    }

    // The replay: the record file alone, no engine behind it.
    let (replay, _) = start(config(ReplayConfig {
        script: Some(record.clone()),
        ..ReplayConfig::default()
    }))
    .await
    .expect("the replay starts");
    for (ask, recorded) in asks.iter().zip(&recorded) {
        let replayed = generate(&replay, ask.clone())
            .await
            .expect("the replay answers");
        assert_eq!(&replayed, recorded, "{}", ask.request_id);
    }
    let replayed = match replay.generate(refused).await {
        Err(error) => error,
        Ok(_) => panic!("a recorded refusal is answered as the engine answered it"),
    };
    assert_eq!(
        (replayed.code(), replayed.message()),
        (refusal.code(), refusal.message())
    );
    let replayed = match replay.generate(undecodable).await {
        Err(error) => error,
        Ok(_) => panic!("a recorded refusal keeps its trailers"),
    };
    assert_eq!(
        (replayed.code(), replayed.message(), said_why(&replayed)),
        (fault.code(), fault.message(), said_why(&fault))
    );

    // Two requests of one prompt that differ in one field that shapes the
    // answer (the stop is trimmed, or kept) are two keys: the one recorded
    // second reads its own answer when it is asked first.
    let trimmed = request("trimmed", &[8, 8], false, false, 1);
    let mut kept = request("kept", &[8, 8], false, false, 1);
    kept.sampling_params = Some(ts::SamplingParams {
        n: 1,
        no_stop_trim: true,
        ..Default::default()
    });
    round(
        dir.path().join("shaped.jsonl"),
        engine,
        vec![
            json!({"output_ids": [4], "matched_stop": 9}),
            json!({"output_ids": [4, 9], "matched_stop": 9}),
        ],
        &[trimmed, kept],
        2,
        &[1, 0],
    )
    .await
    .expect("a recording of the two stops");

    // A stream whose one token was the stop the engine trimmed: an empty
    // chunk opens the choice and the completion counts the token.
    let opened = round(
        dir.path().join("opened.jsonl"),
        engine,
        vec![json!({"output_text": "", "chunks": [0], "completion_tokens": 1, "matched_stop": 9})],
        &[request("stop-alone", &[8, 9], true, false, 1)],
        1,
        &[0],
    )
    .await
    .expect("a recording of the empty chunk");
    let counts: Vec<Option<u32>> = opened[0]
        .0
        .iter()
        .map(|frame| match &frame.response {
            Some(ts::generate_response::Response::Chunk(chunk)) => {
                chunk.token_ids.is_empty().then_some(0)
            }
            Some(ts::generate_response::Response::Complete(complete)) => {
                Some(complete.completion_tokens)
            }
            None => None,
        })
        .collect();
    assert_eq!(counts, [Some(0), Some(1)], "an empty chunk, then the count");

    // Two equal calls for two choices; the engine fails the first after one
    // frame of its first choice. The failed call keeps a line for each choice
    // it asked, so the second call reads its own two; and the failed call
    // replays the frame it delivered ahead of its status, with the prompt and
    // the cached tokens that frame stated: no completion came to state them.
    let failed = json!({"code": 13, "message": "the engine failed"});
    let pair = request("pair", &[8, 10], true, false, 2);
    let pairs = round(
        dir.path().join("failed.jsonl"),
        engine,
        vec![
            json!({
                "output_ids": [40], "finish_reason": "error", "status": failed,
                "prompt_tokens": 7, "cached_tokens": 1,
            }),
            json!({"output_text": "", "finish_reason": "error", "status": failed}),
            json!({"output_ids": [41]}),
            json!({"output_ids": [42]}),
        ],
        &[pair.clone(), pair],
        4,
        &[0, 1],
    )
    .await
    .expect("a recording of the failed call");
    assert_eq!(pairs[0].0.len(), 1, "one frame, then the status");
    let stated = match &pairs[0].0[0].response {
        Some(ts::generate_response::Response::Chunk(chunk)) => {
            Some((chunk.prompt_tokens, chunk.cached_tokens))
        }
        _ => None,
    };
    assert_eq!(stated, Some((7, 1)), "the counts of the one frame");
    assert_eq!(
        pairs[0].1,
        Some((tonic::Code::Internal, "the engine failed".to_string()))
    );
    assert_eq!((pairs[1].0.len(), &pairs[1].1), (4, &None));

    // A prefill-only scoring request on the SGLang wire: the scores of the
    // token ids it asked are its answer, and the replay hands them back.
    let sglang = |replay: ReplayConfig| Config {
        grpc_wire: SchedulerWire::Sglang,
        ..config(replay)
    };
    let (_, scorer) = start(sglang(ReplayConfig::default()))
        .await
        .expect("the scoring engine starts");
    script::enqueue(
        &format!("grpc:{scorer}"),
        vec![said(
            json!({"output_text": "", "token_id_logprobs": [-0.1, -2.3]}),
        )],
    )
    .expect("a started worker");
    let scores = dir.path().join("scores.jsonl");
    let (_, recorder) = start(sglang(ReplayConfig {
        record_upstream: Some(format!("grpc://127.0.0.1:{scorer}")),
        record: Some(scores.clone()),
        ..ReplayConfig::default()
    }))
    .await
    .expect("the recorder starts");
    let score = sg::GenerateRequest {
        request_id: "score".to_string(),
        tokenized: Some(sg::TokenizedInput {
            input_ids: vec![1, 2, 3, 4],
            original_text: String::new(),
        }),
        sampling_params: Some(sg::SamplingParams {
            max_new_tokens: Some(0),
            ..Default::default()
        }),
        return_logprob: true,
        token_ids_logprob: vec![42, 5],
        ..Default::default()
    };
    let row = sg::OutputLogProbs {
        token_ids_logprobs: vec![sg::TopLogProbs {
            values: vec![-0.1, -2.3],
            token_ids: vec![42, 5],
        }],
        ..Default::default()
    };
    assert_eq!(
        scored(recorder, score.clone())
            .await
            .expect("the engine scores through the recorder"),
        [Some(row.clone())]
    );
    for _ in 0..500 {
        if std::fs::read_to_string(&scores).is_ok_and(|text| text.ends_with('\n')) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let (_, replay_scores) = start(sglang(ReplayConfig {
        script: Some(scores),
        ..ReplayConfig::default()
    }))
    .await
    .expect("the replay starts");
    assert_eq!(
        scored(replay_scores, score)
            .await
            .expect("the replay scores"),
        [Some(row)]
    );

    // A request the recording does not hold fails with the key it missed.
    let log = Logged::default();
    let logging = log.capture();
    let missed = match replay
        .generate(request("new", &[9, 9], false, false, 1))
        .await
    {
        Err(error) => error,
        Ok(_) => panic!("a request that was not recorded has no answer"),
    };
    drop(logging);
    assert_eq!(missed.code(), tonic::Code::Internal, "{missed}");
    assert!(
        missed.message().contains("not in the record file"),
        "{missed}"
    );
    // With no line of the prompt to read an ask beside, the worker's error
    // log line ends at the status's words.
    let lines = log.lines_containing(missed.message());
    let [line] = lines.as_slice() else {
        panic!("one log line of the miss: {lines:?}");
    };
    assert!(
        line.ends_with(missed.message()),
        "a prompt the file does not hold logs no ask: {line}"
    );
    // A recorded prompt asked another way fails too, and the status says
    // that the file holds the prompt: the caller compares what it asks with
    // `recorded.asked` of those lines.
    let mut otherwise = request("otherwise", &[1, 2, 3], false, false, 1);
    otherwise.sampling_params = Some(ts::SamplingParams {
        n: 1,
        no_stop_trim: true,
        ..Default::default()
    });
    let log = Logged::default();
    let logging = log.capture();
    let missed = match replay.generate(otherwise).await {
        Err(error) => error,
        Ok(_) => panic!("a prompt recorded under another ask has no answer"),
    };
    drop(logging);
    assert_eq!(missed.code(), tonic::Code::Internal, "{missed}");
    assert!(
        missed
            .message()
            .contains("this prompt is recorded, asked otherwise"),
        "{missed}"
    );
    // The worker's error log says the status's words and, behind them, what
    // the request asked, as a record file states it: beside `recorded.asked`
    // of the prompt's line asked whole it holds one name more, the one this
    // request set.
    let lines = log.lines_containing(missed.message());
    let [line] = lines.as_slice() else {
        panic!("one log line of the miss: {lines:?}");
    };
    assert!(line.contains(" ERROR "), "an error event: {line}");
    let Some((_, asked)) = line.split_once("recorded.asked); this request asked ") else {
        panic!("the log line says what the request asked: {line}");
    };
    let mut asked: serde_json::Value = serde_json::from_str(asked).expect("the ask's text");
    // The status names the key that ask folds to, and says no ask.
    let keyed = script::Answer::parse(
        &json!({"input_ids": [1, 2, 3], "output_ids": [1], "recorded": {"asked": asked}}),
    )
    .expect("a recorded line");
    assert_eq!(
        missed.message(),
        format!(
            "mock-worker: no recorded answer under the key {}: this prompt is recorded, asked \
             otherwise (the lines of the record file with these input_ids say how under \
             recorded.asked)",
            keyed.key.expect("the line's key")
        )
    );
    let set = asked.as_object_mut().and_then(|a| a.remove("no_stop_trim"));
    assert_eq!(set, Some(json!(true)), "{asked}");
    let file = std::fs::read_to_string(&record).expect("the record file");
    let whole = file
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).expect("a recorded line"))
        .find(|line| {
            line["input_ids"] == json!([1, 2, 3])
                && line["recorded"]["asked"]["stream"] == json!(false)
        })
        .expect("the prompt's line asked whole");
    assert_eq!(asked, whole["recorded"]["asked"]);

    // The line holds the ask up to a bound: behind a longer one it says how
    // many bytes it leaves out.
    let mut long = request("long", &[1, 2, 3], false, false, 1);
    long.sampling_params = Some(ts::SamplingParams {
        n: 1,
        stop: vec!["s".repeat(4096)],
        ..Default::default()
    });
    let log = Logged::default();
    let logging = log.capture();
    let missed = match replay.generate(long).await {
        Err(error) => error,
        Ok(_) => panic!("a prompt recorded under another ask has no answer"),
    };
    drop(logging);
    let lines = log.lines_containing(missed.message());
    let [line] = lines.as_slice() else {
        panic!("one log line of the long miss: {} lines", lines.len());
    };
    let cut = line
        .split_once("recorded.asked); this request asked ")
        .and_then(|(_, asked)| asked.rsplit_once(" (and "))
        .and_then(|(shown, more)| {
            let more = more.strip_suffix(" bytes more)")?.parse::<usize>().ok()?;
            Some((shown.len(), more))
        });
    let Some((shown, more)) = cut else {
        panic!(
            "the log line cuts a long ask and counts the rest: {} bytes",
            line.len()
        );
    };
    assert_eq!(shown, 2048, "the bound of the line");
    assert!(
        more >= 2048,
        "{more} bytes left out of a stop string of 4,096"
    );
}

/// One streamed call of `prompt` through a recording and its replay, where
/// the engine holds the output (ids 7, 8 and 9) in its completion alone,
/// behind the chunks of no tokens `cuts` states: what the caller read at
/// both, as whether each frame is a chunk and the ids it holds.
async fn completion_alone(
    id: &str,
    prompt: &[u32],
    cuts: serde_json::Value,
) -> anyhow::Result<Vec<(bool, Vec<u32>)>> {
    use ts::generate_response::Response as Piece;
    let dir = tempfile::tempdir().context("temp dir")?;
    let (_, engine) = start(config(ReplayConfig::default()))
        .await
        .context("the engine starts")?;
    let told = round(
        dir.path().join("session.jsonl"),
        engine,
        vec![json!({"output_ids": [7, 8, 9], "chunks": cuts})],
        &[request(id, prompt, true, false, 1)],
        1,
        &[0],
    )
    .await?;
    let (frames, ended) = &told[0];
    anyhow::ensure!(ended.is_none(), "the call ended well: {ended:?}");
    frames
        .iter()
        .map(|frame| match &frame.response {
            Some(Piece::Chunk(chunk)) => Ok((true, chunk.token_ids.clone())),
            Some(Piece::Complete(complete)) => Ok((false, complete.output_ids.clone())),
            None => Err(anyhow::anyhow!("a chunk or a completion: {frame:?}")),
        })
        .collect()
}

/// An engine that answered a streamed call with its completion alone: the
/// replay streams no chunk ahead of the completion either.
#[tokio::test]
async fn a_streamed_call_answered_by_the_completion_alone_replays_with_no_chunk(
) -> anyhow::Result<()> {
    let read = completion_alone("alone", &[11, 12], json!([])).await?;
    assert_eq!(read, [(false, vec![7, 8, 9])], "the completion alone");
    Ok(())
}

/// A chunk of no tokens ahead of a completion that holds the output: the
/// replay sends the empty chunk, then the completion with the ids.
#[tokio::test]
async fn a_chunk_of_no_tokens_ahead_of_the_output_replays_as_the_engine_sent_it(
) -> anyhow::Result<()> {
    let read = completion_alone("opened", &[11, 13], json!([0])).await?;
    assert_eq!(read, [(true, vec![]), (false, vec![7, 8, 9])]);
    Ok(())
}

/// A call of two choices that the engine failed behind the completion of the
/// first, where that completion states the reason `error` itself, with ids
/// or with none: the replay sends that completion ahead of the status, to a
/// call that streams and to one that does not, and none for the choice the
/// engine left open.
#[tokio::test]
async fn a_completion_that_states_error_replays_ahead_of_the_status() -> anyhow::Result<()> {
    use ts::generate_response::Response as Piece;
    let failed = json!({"code": 14, "message": "the engine went away"});
    let open = json!({"output_text": "", "finish_reason": "error", "status": failed});
    for (ids, completed) in [
        (
            vec![40, 41],
            json!({"output_ids": [40, 41], "finish_reason": "error"}),
        ),
        (vec![], json!({"output_text": "", "finish_reason": "error"})),
    ] {
        let dir = tempfile::tempdir().context("temp dir")?;
        let (_, engine) = start(config(ReplayConfig::default()))
            .await
            .context("the engine starts")?;
        let told = round(
            dir.path().join("stated.jsonl"),
            engine,
            vec![completed.clone(), open.clone(), completed, open.clone()],
            &[
                request("stated-whole", &[12, 14], false, false, 2),
                request("stated-streamed", &[12, 14], true, false, 2),
            ],
            4,
            &[0, 1],
        )
        .await?;
        for (frames, ended) in &told {
            let completions: Vec<(u32, &str, &[u32])> = frames
                .iter()
                .filter_map(|frame| match &frame.response {
                    Some(Piece::Complete(complete)) => Some((
                        complete.index,
                        complete.finish_reason.as_str(),
                        complete.output_ids.as_slice(),
                    )),
                    _ => None,
                })
                .collect();
            assert_eq!(
                completions,
                [(0, "error", ids.as_slice())],
                "the first choice alone"
            );
            assert_eq!(
                ended,
                &Some((tonic::Code::Unavailable, "the engine went away".to_string()))
            );
        }
    }
    Ok(())
}
