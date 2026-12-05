use std::{
    collections::HashMap,
    ffi::OsString,
    io::{PipeReader, PipeWriter},
    process::Command,
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc, Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};

use serde_json::{json, Value};

use super::{
    blocking,
    child::{child_env, interpreter_on, PythonLaunch},
    frame::{read_frame, write_frame, MAX_FRAME_BYTES},
    Channel, Launch, PythonChatRenderer, Timing, Waiters,
};
use crate::chat_template::{ChatTemplateParams, TemplateFailure};

const TIMING: Timing = Timing {
    startup: Duration::from_secs(30),
    restart_backoff: Duration::ZERO,
    exchange: Duration::from_secs(30),
};

/// What the fake child answers to each request in turn; `None` holds the request unanswered
/// until its owner ends it. Past the list it answers the request's own messages back.
#[derive(Clone, Default)]
struct Script(Vec<Option<Value>>);

/// A child of the test itself: a thread on two pipes that speaks the frames of the worker script.
struct FakeLaunch {
    parameters: Vec<&'static str>,
    /// Whether the method also takes any other keyword (`**kwargs`).
    any_keyword: bool,
    script: Script,
    launches: Arc<AtomicUsize>,
    /// A token a reply waits for, where the case holds the child.
    gate: Option<Arc<Mutex<mpsc::Receiver<()>>>>,
    /// Told when the thread of a process lets its writer go.
    closed: Option<mpsc::Sender<()>>,
    /// The reason the first process answers in place of its ready frame, where the case fails it.
    refusal: Option<&'static str>,
    /// How long a later process takes before its ready frame.
    ready_delay: Duration,
}

impl FakeLaunch {
    fn new(script: Script) -> Self {
        Self {
            parameters: vec!["enable_thinking"],
            any_keyword: false,
            script,
            launches: Arc::default(),
            gate: None,
            closed: None,
            refusal: None,
            ready_delay: Duration::ZERO,
        }
    }
}

/// The writer of the renderer's side; it tells the case when it is dropped.
struct Writer(PipeWriter, Option<mpsc::Sender<()>>);

impl std::io::Write for Writer {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.write(bytes)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.0.flush()
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        if let Some(closed) = &self.1 {
            let _ = closed.send(());
        }
    }
}

impl Launch for FakeLaunch {
    fn launch(&self) -> std::io::Result<Channel> {
        // The script is the first process's; a later one answers every request back.
        let first = self.launches.fetch_add(1, Ordering::SeqCst) == 0;
        let (requests, request_writer) = std::io::pipe()?;
        let (reply_reader, replies) = std::io::pipe()?;
        let (ended, end) = mpsc::channel::<()>();
        let ready = match self.refusal.filter(|_| first) {
            Some(reason) => json!({"status": "error", "message": reason}),
            None => json!({
                "status": "ready",
                "parameters": self.parameters,
                "any_keyword": self.any_keyword,
            }),
        };
        let script = if first {
            self.script.clone()
        } else {
            Script::default()
        };
        let gate = self.gate.clone();
        let delay = if first {
            Duration::ZERO
        } else {
            self.ready_delay
        };
        thread::spawn(move || {
            thread::sleep(delay);
            fake_child(&ready, script, gate, requests, replies, &end);
        });
        Ok(Channel {
            writer: Box::new(Writer(request_writer, self.closed.clone())),
            reader: Box::new(reply_reader),
            guard: Box::new(ended),
        })
    }
}

fn fake_child(
    ready: &Value,
    script: Script,
    gate: Option<Arc<Mutex<mpsc::Receiver<()>>>>,
    mut requests: PipeReader,
    mut replies: PipeWriter,
    end: &mpsc::Receiver<()>,
) {
    let frame = |value: &Value| serde_json::to_vec(value).unwrap();
    if write_frame(&mut replies, &frame(ready)).is_err() {
        return;
    }
    for turn in 0.. {
        let Ok(request) = read_frame(&mut requests, MAX_FRAME_BYTES) else {
            return;
        };
        if let Some(gate) = &gate {
            let _ = gate.lock().unwrap().recv();
        }
        let request: Value = serde_json::from_slice(&request).unwrap();
        let reply = match script.0.get(turn) {
            Some(Some(reply)) => reply.clone(),
            Some(None) => {
                // Held: the owner's end of the process ends it.
                let _ = end.recv();
                return;
            }
            None => json!({"status": "rendered", "prompt": request.to_string()}),
        };
        if write_frame(&mut replies, &frame(&reply)).is_err() {
            return;
        }
    }
}

fn renderer(launch: FakeLaunch, waiters: &'static Waiters) -> PythonChatRenderer {
    PythonChatRenderer::start(Box::new(launch), TIMING, waiters).unwrap()
}

static WIDE: Waiters = Waiters::new(64);

fn user(text: &str) -> Vec<Value> {
    vec![json!({"role": "user", "content": text})]
}

#[test]
fn a_render_sends_the_declared_keys_and_appends_the_prefix() {
    let renderer = renderer(FakeLaunch::new(Script::default()), &WIDE);
    let kwargs = HashMap::from([
        ("enable_thinking".to_string(), json!(true)),
        ("undeclared".to_string(), json!(1)),
    ]);
    let params = ChatTemplateParams {
        template_kwargs: Some(&kwargs),
        ..Default::default()
    };
    let output = renderer.render(&user("hi"), params, Some("{")).unwrap();
    let (sent, prefix) = output.text.split_at(output.text.len() - 1);
    let sent: Value = serde_json::from_str(sent).unwrap();
    assert_eq!(prefix, "{");
    assert_eq!(sent["kwargs"], json!({"enable_thinking": true}));
    assert_eq!(sent["messages"], json!(user("hi")));
}

/// A method that takes `**kwargs` is sent every key of the request, as main handed them on.
#[test]
fn a_method_that_takes_any_keyword_is_sent_every_key() {
    let mut launch = FakeLaunch::new(Script::default());
    launch.any_keyword = true;
    let renderer = renderer(launch, &WIDE);
    let kwargs = HashMap::from([
        ("enable_thinking".to_string(), json!(false)),
        ("marker".to_string(), json!("explicit")),
    ]);
    let params = ChatTemplateParams {
        template_kwargs: Some(&kwargs),
        ..Default::default()
    };
    let output = renderer.render(&user("hi"), params, None).unwrap();
    let sent: Value = serde_json::from_str(&output.text).unwrap();
    assert_eq!(
        sent["kwargs"],
        json!({"enable_thinking": false, "marker": "explicit"})
    );
}

/// The chat stage reads the declared names (the native continuation, the thinking key, the
/// template reads) before it renders: behind a failed start, its first query past the wait
/// takes the start, so the request is prepared by the names of the process that renders it.
#[test]
fn a_query_of_the_names_behind_a_failed_start_takes_the_start() {
    let mut launch = FakeLaunch::new(Script::default());
    launch.parameters = vec!["continue_final_message"];
    launch.refusal = Some("ValueError: the code is in another repository");
    let launches = Arc::clone(&launch.launches);
    // The restart wait of the case is zero: the query comes past it.
    let renderer = renderer(launch, &WIDE);
    assert_eq!(launches.load(Ordering::SeqCst), 1);
    assert!(
        !renderer.started(),
        "a failed first start leaves no process"
    );
    assert!(renderer.declares("continue_final_message"));
    assert_eq!(launches.load(Ordering::SeqCst), 2);
    assert!(renderer.started());
    assert!(renderer
        .render(&user("a"), ChatTemplateParams::default(), None)
        .is_ok());
    assert_eq!(
        launches.load(Ordering::SeqCst),
        2,
        "the render takes the process the query started"
    );
}

/// The names a request is prepared by come from ONE read with the start's bound: a read behind
/// a start slower than the exchange bound waits for it and reads the names of that process.
#[test]
fn a_read_of_the_names_behind_a_slow_start_waits_for_it() {
    let mut launch = FakeLaunch::new(Script::default());
    launch.parameters = vec!["continue_final_message", "enable_thinking"];
    launch.refusal = Some("ValueError: the code is in another repository");
    launch.ready_delay = Duration::from_millis(300);
    let launches = Arc::clone(&launch.launches);
    let timing = Timing {
        exchange: Duration::from_millis(50),
        ..TIMING
    };
    let renderer = PythonChatRenderer::start(Box::new(launch), timing, &WIDE).unwrap();
    thread::scope(|scope| {
        let starter = scope.spawn(|| renderer.declares("continue_final_message"));
        while launches.load(Ordering::SeqCst) < 2 {
            thread::yield_now();
        }
        assert!(
            renderer.declares("continue_final_message"),
            "behind the start that runs"
        );
        assert!(renderer.thinking_key().is_some());
        assert!(starter.join().unwrap());
    });
    assert_eq!(launches.load(Ordering::SeqCst), 2);
}

/// Every template call of a tokenizer whose checkpoint loaded a Python method renders through
/// it, for both tokenizer kinds that load one: the fake child answers the conversation it got.
#[test]
fn every_template_call_of_a_tokenizer_renders_through_its_python_method() {
    let definition = json!({
        "version": "1.0", "added_tokens": [],
        "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": {"[UNK]": 0}}
    });
    let native = tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&definition).unwrap());
    let huggingface = crate::HuggingFaceTokenizer::from_tokenizer(native.unwrap());
    let tiktoken = crate::TiktokenTokenizer::new(crate::TiktokenModel::Cl100kBase).unwrap();
    let kinds: [(&str, &dyn crate::TokenizerTrait, _); 2] = [
        (
            "huggingface",
            &huggingface,
            huggingface.missing_chat_renderer(),
        ),
        ("tiktoken", &tiktoken, tiktoken.missing_chat_renderer()),
    ];
    for (kind, tokenizer, state) in kinds {
        let launch = FakeLaunch::new(Script::default());
        state
            .unwrap()
            .set_python_fallback(Ok(renderer(launch, &WIDE)));
        let params = ChatTemplateParams::default;
        let texts = [
            tokenizer.apply_chat_template(&user("a"), params()),
            tokenizer
                .apply_chat_template_with_encoding(&user("a"), params(), None)
                .map(|output| output.text),
            tokenizer
                .apply_chat_template_with_encoding_owned(user("a"), params(), None)
                .map(|output| output.text),
        ];
        for text in texts {
            let sent: Value = serde_json::from_str(&text.unwrap()).unwrap();
            assert_eq!(sent["messages"], json!(user("a")), "{kind}");
        }
    }
}

#[test]
fn a_request_past_the_frame_bound_is_the_requests_error() {
    let renderer = renderer(FakeLaunch::new(Script::default()), &WIDE);
    let long = "x".repeat(MAX_FRAME_BYTES);
    let error = renderer
        .render(&user(&long), ChatTemplateParams::default(), None)
        .unwrap_err();
    assert!(!TemplateFailure::is(&error), "{error}");
    // One at the bound's side still renders on the same process.
    assert!(renderer
        .render(&user("short"), ChatTemplateParams::default(), None)
        .is_ok());
}

#[test]
fn a_refusal_of_the_method_is_the_requests_and_a_bad_output_the_templates() {
    let script = Script(vec![
        Some(json!({"status": "error", "message": "no system role"})),
        Some(json!({"status": "invalid_output", "message": "not str"})),
    ]);
    let renderer = renderer(FakeLaunch::new(script), &WIDE);
    let refused = renderer
        .render(&user("a"), ChatTemplateParams::default(), None)
        .unwrap_err();
    assert!(!TemplateFailure::is(&refused));
    assert_eq!(refused.to_string(), "no system role");
    let invalid = renderer
        .render(&user("b"), ChatTemplateParams::default(), None)
        .unwrap_err();
    assert!(TemplateFailure::is(&invalid) && !TemplateFailure::is_transient(&invalid));
}

#[test]
fn a_broken_process_is_started_again_by_the_next_render_past_the_wait() {
    let script = Script(vec![Some(json!({"status": "nonsense"}))]);
    let launch = FakeLaunch::new(script);
    let launches = Arc::clone(&launch.launches);
    let renderer = renderer(launch, &WIDE);
    let broken = renderer
        .render(&user("a"), ChatTemplateParams::default(), None)
        .unwrap_err();
    assert!(TemplateFailure::is_transient(&broken));
    assert_eq!(launches.load(Ordering::SeqCst), 1, "no thread restarts it");
    // The restart wait of the case is zero: the next render starts the next process.
    assert!(renderer
        .render(&user("b"), ChatTemplateParams::default(), None)
        .is_ok());
    assert_eq!(launches.load(Ordering::SeqCst), 2);
}

#[test]
fn a_render_inside_the_restart_wait_answers_at_once() {
    let script = Script(vec![Some(json!({"status": "nonsense"}))]);
    let launch = FakeLaunch::new(script);
    let launches = Arc::clone(&launch.launches);
    let timing = Timing {
        restart_backoff: Duration::from_secs(3600),
        ..TIMING
    };
    let renderer = PythonChatRenderer::start(Box::new(launch), timing, &WIDE).unwrap();
    assert!(renderer
        .render(&user("a"), ChatTemplateParams::default(), None)
        .is_err());
    let unavailable = renderer
        .render(&user("b"), ChatTemplateParams::default(), None)
        .unwrap_err();
    assert!(TemplateFailure::is_transient(&unavailable));
    assert_eq!(launches.load(Ordering::SeqCst), 1);
}

#[test]
fn a_failed_start_is_tried_again_by_the_first_render_past_the_wait() {
    // A tokenizer whose first start failed stays held: its renderer starts again by itself.
    let mut launch = FakeLaunch::new(Script::default());
    launch.refusal = Some("ValueError: the code is in another repository");
    let launches = Arc::clone(&launch.launches);
    let timing = Timing {
        restart_backoff: Duration::from_secs(3600),
        ..TIMING
    };
    let renderer = PythonChatRenderer::start(Box::new(launch), timing, &WIDE).unwrap();
    assert!(!renderer.declares("enable_thinking"));
    let inside = renderer
        .render(&user("a"), ChatTemplateParams::default(), None)
        .unwrap_err();
    assert!(TemplateFailure::is_transient(&inside));
    assert_eq!(
        inside.to_string(),
        "could not start the Python chat renderer: ValueError: the code is in another repository"
    );
    assert_eq!(
        launches.load(Ordering::SeqCst),
        1,
        "no start inside the wait"
    );

    // Past the wait, the render starts the process, which names what the method declares.
    renderer.shared.state().retry_at = Instant::now();
    let kwargs = HashMap::from([("enable_thinking".to_string(), json!(true))]);
    let params = ChatTemplateParams {
        template_kwargs: Some(&kwargs),
        ..Default::default()
    };
    let output = renderer.render(&user("b"), params, None).unwrap();
    let sent: Value = serde_json::from_str(&output.text).unwrap();
    assert_eq!(sent["kwargs"], json!({"enable_thinking": true}));
    assert_eq!(launches.load(Ordering::SeqCst), 2);
    assert!(renderer.declares("enable_thinking"));
}

#[test]
fn waiters_keep_their_order_and_one_past_the_bound_answers_at_once() {
    static TWO: Waiters = Waiters::new(2);
    let (open, gate) = mpsc::channel();
    let mut launch = FakeLaunch::new(Script::default());
    launch.gate = Some(Arc::new(Mutex::new(gate)));
    let renderer = Arc::new(renderer(launch, &TWO));
    let (done, finished) = mpsc::channel();
    let render = |text: &'static str| {
        let (renderer, done) = (Arc::clone(&renderer), done.clone());
        thread::spawn(move || {
            let output = renderer.render(&user(text), ChatTemplateParams::default(), None);
            done.send((text, output.is_ok())).unwrap();
        })
    };
    let holder = render("first");
    let queued = |count: usize| {
        let state = renderer.shared.state();
        state.busy && state.queue.len() == count
    };
    while !queued(0) {
        thread::yield_now();
    }
    let second = render("second");
    while !queued(1) {
        thread::yield_now();
    }
    let third = render("third");
    while !queued(2) {
        thread::yield_now();
    }
    let refused = renderer
        .render(&user("fourth"), ChatTemplateParams::default(), None)
        .unwrap_err();
    assert!(TemplateFailure::is_transient(&refused));
    assert_eq!(
        refused.to_string(),
        "the Python chat renderer has no free process"
    );
    // One reply at a time: each render finishes before the next one is answered.
    let order: Vec<_> = (0..3)
        .map(|_| {
            open.send(()).unwrap();
            finished.recv().unwrap()
        })
        .collect();
    assert_eq!(order, [("first", true), ("second", true), ("third", true)]);
    for handle in [holder, second, third] {
        handle.join().unwrap();
    }
    assert_eq!(TWO.count.load(Ordering::SeqCst), 0);
}

#[test]
fn a_waiter_past_its_deadline_leaves_its_place() {
    static ONE: Waiters = Waiters::new(1);
    let (open, gate) = mpsc::channel();
    let mut launch = FakeLaunch::new(Script::default());
    launch.gate = Some(Arc::new(Mutex::new(gate)));
    let renderer = Arc::new(renderer(launch, &ONE));
    let holder = {
        let renderer = Arc::clone(&renderer);
        thread::spawn(move || renderer.render(&user("a"), ChatTemplateParams::default(), None))
    };
    while !renderer.shared.state().busy {
        thread::yield_now();
    }
    let missed = renderer.shared.take(Instant::now());
    assert!(matches!(missed, Err(super::RenderError::Busy)));
    assert!(renderer.shared.state().queue.is_empty());
    assert_eq!(ONE.count.load(Ordering::SeqCst), 0);
    open.send(()).unwrap();
    assert!(holder.join().unwrap().is_ok());
}

#[test]
fn the_thread_of_a_process_ends_with_its_owner_also_mid_reply() {
    let (closed, told) = mpsc::channel();
    let mut launch = FakeLaunch::new(Script(vec![None]));
    launch.closed = Some(closed);
    let timing = Timing {
        exchange: Duration::ZERO,
        restart_backoff: Duration::from_secs(3600),
        ..TIMING
    };
    let renderer = PythonChatRenderer::start(Box::new(launch), timing, &WIDE).unwrap();
    // The held reply passes its bound: the process is ended and its thread with it.
    let timed_out = renderer
        .render(&user("a"), ChatTemplateParams::default(), None)
        .unwrap_err();
    assert!(TemplateFailure::is_transient(&timed_out));
    told.recv().unwrap();
    drop(renderer);
}

#[cfg(unix)]
#[test]
fn a_process_the_child_started_does_not_hold_the_pipe_open_behind_its_end() {
    use std::{io::Read as _, os::unix::process::CommandExt as _};

    let mut child = Command::new("sh")
        .args(["-c", "sleep 600 & wait"])
        .stdout(std::process::Stdio::piped())
        .process_group(0)
        .spawn()
        .unwrap();
    let mut reader = child.stdout.take().unwrap();
    drop(super::child::ProcessGuard {
        child,
        _workdir: tempfile::tempdir().unwrap(),
    });
    let (read, done) = mpsc::channel();
    thread::spawn(move || read.send(reader.read_to_end(&mut Vec::new()).is_ok()));
    assert_eq!(done.recv_timeout(Duration::from_secs(20)), Ok(true));
}

#[cfg(unix)]
#[test]
fn the_child_is_ended_and_reaped_when_its_owner_lets_it_go() {
    let workdir = tempfile::tempdir().unwrap();
    let child = Command::new("sh")
        .args(["-c", "sleep 600"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let pid = rustix::process::Pid::from_child(&child);
    drop(super::child::ProcessGuard {
        child,
        _workdir: workdir,
    });
    assert_eq!(
        rustix::process::test_kill_process(pid),
        Err(rustix::io::Errno::SRCH)
    );
}

#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "the case needs two tasks on one worker thread; the runtime ends with the case"
)]
fn blocking_on_a_worker_hands_its_other_tasks_to_another_thread() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .build()
        .unwrap();
    let answer = runtime.block_on(async {
        tokio::spawn(async {
            let (sent, received) = mpsc::channel();
            // Spawned on the one worker, the sender runs during the wait below only where the
            // worker hands its other tasks to another thread; a plain wait times out.
            drop(tokio::spawn(async move { sent.send(1) }));
            blocking(|| received.recv_timeout(Duration::from_secs(10)))
        })
        .await
    });
    assert_eq!(answer.unwrap(), Ok(1));
}

#[test]
fn blocking_runs_on_a_thread_of_the_blocking_pool() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .build()
        .unwrap();
    let answer = runtime.block_on(async { tokio::task::spawn_blocking(|| blocking(|| 2)).await });
    assert_eq!(answer.unwrap(), 2);
}

#[test]
fn blocking_runs_plainly_on_a_current_thread_runtime() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    // `block_in_place` would panic here.
    assert_eq!(runtime.block_on(async { blocking(|| 3) }), 3);
}

/// An empty `python3` file in `dir`, with `mode` on unix.
fn interpreter_file(dir: &std::path::Path, mode: u32) {
    let file = dir.join("python3");
    std::fs::write(&file, "").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(mode)).unwrap();
    }
    #[cfg(not(unix))]
    let _ = mode;
}

#[cfg(unix)]
#[test]
fn the_interpreter_is_the_first_python3_that_may_run() {
    let unrunnable = tempfile::tempdir().unwrap();
    let runnable = tempfile::tempdir().unwrap();
    interpreter_file(unrunnable.path(), 0o644);
    interpreter_file(runnable.path(), 0o755);
    let path = std::env::join_paths([unrunnable.path(), runnable.path()]).unwrap();
    assert_eq!(
        interpreter_on(Some(&path)).unwrap(),
        runnable.path().join("python3")
    );
}

#[test]
fn a_relative_path_entry_names_the_interpreter_absolutely() {
    let dir = tempfile::tempdir().unwrap();
    interpreter_file(dir.path(), 0o755);
    let cwd = std::env::current_dir().unwrap();
    let relative = pathdiff(dir.path(), &cwd);
    let found = interpreter_on(Some(relative.as_os_str())).unwrap();
    // Made absolute, not resolved: a link of a virtual environment keeps its own path.
    assert!(found.is_absolute(), "{}", found.display());
    assert!(found.starts_with(&cwd), "{}", found.display());
    assert_eq!(
        std::fs::canonicalize(&found).unwrap(),
        std::fs::canonicalize(dir.path().join("python3")).unwrap()
    );
}

/// `target` named from `base` by `..` steps.
fn pathdiff(target: &std::path::Path, base: &std::path::Path) -> std::path::PathBuf {
    let mut relative = std::path::PathBuf::new();
    for _ in base.components().skip(1) {
        relative.push("..");
    }
    relative.join(target.strip_prefix("/").unwrap())
}

#[test]
fn the_child_keeps_only_the_listed_variables() {
    let caller: Vec<(OsString, OsString)> = [
        ("PATH", "/bin"),
        ("LC_ALL", "C"),
        ("HF_TOKEN", "secret"),
        ("AWS_SECRET_ACCESS_KEY", "secret"),
    ]
    .into_iter()
    .map(|(name, value)| (name.into(), value.into()))
    .collect();
    let workdir = std::path::Path::new("/work");
    let names: Vec<_> = child_env(caller, workdir)
        .into_iter()
        .map(|(name, _)| name.into_string().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "PATH",
            "LC_ALL",
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "HF_MODULES_CACHE"
        ]
    );
}

/// The worker script of the repository under python3 over an empty directory: no checkpoint, no
/// network. It answers its first frame and the start refuses; skipped where python3 is absent.
#[test]
fn the_worker_script_answers_its_first_frame() {
    let Ok(_) = interpreter_on(std::env::var_os("PATH").as_deref()) else {
        return;
    };
    let empty = tempfile::tempdir().unwrap();
    let launch = PythonLaunch::new(empty.path());
    // The wait keeps the reason of the failed start for the render: no second process starts.
    let timing = Timing {
        restart_backoff: Duration::from_secs(3600),
        ..TIMING
    };
    let renderer = PythonChatRenderer::start(Box::new(launch), timing, &WIDE).unwrap();
    let Err(error) = renderer.render(&user("a"), ChatTemplateParams::default(), None) else {
        panic!("an empty directory has no tokenizer to render with");
    };
    let message = format!("{error:#}");
    assert!(TemplateFailure::is(&error), "{message}");
    assert!(
        message.starts_with("could not start the Python chat renderer: "),
        "{message}"
    );
    assert!(!message.contains("ready frame"), "{message}");
}

/// The keyword mapping of the worker script of the repository under python3, by callables of the
/// case and the standard library alone; skipped where python3 is absent.
#[test]
fn the_worker_script_maps_the_keys_of_a_request() {
    let Ok(python) = interpreter_on(std::env::var_os("PATH").as_deref()) else {
        return;
    };
    let worker = concat!(env!("CARGO_MANIFEST_DIR"), "/src/python_chat_worker.py");
    let output = Command::new(python)
        .args(["-I", "-B", "-c", KEY_MAPPING, worker])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

const KEY_MAPPING: &str = r#"
import json, runpy, sys

render_chat = runpy.run_path(sys.argv[1])["render_chat"]
messages = [{"role": "assistant", "content": "unfinished"}]
tools = [{"name": "weather"}]
own = ["conversation", "messages", "chat_template", "tokenize", "add_generation_prompt",
       "tools", "documents", "continue_final_message"]
request = {
    "messages": messages, "tools": tools, "documents": None, "add_generation_prompt": False,
    "continue_final_message": True, "thinking": True,
    "kwargs": {**{name: "client" for name in own}, "enable_thinking": False, "marker": "kept"},
}

def capture(conversation, **kwargs):
    assert conversation == messages
    return json.dumps(kwargs, sort_keys=True)

def mapped(declared, has_kwargs):
    return json.loads(render_chat(capture, declared, has_kwargs, request))

declared = {"continue_final_message", "enable_thinking", "documents"}
# Under **kwargs every client key passes but the gateway's own names; the explicit thinking key
# wins over the request's switch.
assert mapped(declared, True) == {
    "tokenize": False, "add_generation_prompt": False, "tools": tools, "documents": None,
    "continue_final_message": True, "enable_thinking": False, "marker": "kept",
}, mapped(declared, True)
# Without it a client key passes only where declared, and add_generation_prompt only where
# declared.
assert mapped(declared, False) == {
    "tokenize": False, "tools": tools, "documents": None, "continue_final_message": True,
    "enable_thinking": False,
}, mapped(declared, False)
# The declared thinking key carries the request's switch.
request.update(kwargs=None, tools=None)
assert mapped({"thinking"}, False) == {"tokenize": False, "thinking": True}, mapped({"thinking"}, False)
"#;
