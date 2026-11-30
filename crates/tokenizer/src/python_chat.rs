//! One Python tokenizer process per checkpoint that needs its Python renderer.

use std::{
    collections::{HashMap, HashSet},
    path::Path,
    process::Stdio,
    time::Duration,
};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tempfile::TempDir;
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::{mpsc, oneshot},
    time::timeout,
};

use crate::{
    chat_template::{ChatTemplateParams, TemplateFailure, ThinkingKeyName},
    traits::{ChatTemplateOutput, PromptEncoding},
};

const STARTUP_TIMEOUT: Duration = Duration::from_secs(60);
const RENDER_TIMEOUT: Duration = Duration::from_secs(30);

/// A loaded AutoTokenizer with a custom `apply_chat_template`. The process
/// runs one render at a time. Its owner finishes reading each reply even if
/// the HTTP caller disconnects, so the next request cannot read that reply.
pub struct PythonChatRenderer {
    requests: mpsc::Sender<Render>,
    parameters: HashSet<String>,
}

struct Render {
    request: Vec<u8>,
    reply: oneshot::Sender<Result<String>>,
}

#[derive(Serialize)]
struct RenderRequest<'a> {
    messages: &'a [Value],
    tools: Option<&'a [Value]>,
    documents: Option<&'a [Value]>,
    add_generation_prompt: bool,
    continue_final_message: bool,
    thinking: Option<bool>,
    kwargs: Option<&'a HashMap<String, Value>>,
}

#[derive(Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
enum Reply {
    Ready { parameters: HashSet<String> },
    Rendered { prompt: String },
    Error { message: String },
    InvalidOutput { message: String },
}

struct Process {
    _child: Child,
    _staging: TempDir,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Process {
    fn start(checkpoint: &Path) -> Result<Self> {
        let staging =
            tempfile::tempdir().context("could not prepare the Python tokenizer directory")?;
        let mut child = Command::new("python3")
            .args(["-u", "-c", include_str!("python_chat_worker.py")])
            .arg(checkpoint)
            .arg(staging.path())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn()
            .context("could not start python3 for chat rendering")?;
        let stdin = child
            .stdin
            .take()
            .context("missing Python renderer stdin")?;
        let stdout = child
            .stdout
            .take()
            .context("missing Python renderer stdout")?;
        Ok(Self {
            _child: child,
            _staging: staging,
            stdin,
            stdout: BufReader::new(stdout),
        })
    }

    async fn read(&mut self) -> Result<Reply> {
        let mut line = String::new();
        if self.stdout.read_line(&mut line).await? == 0 {
            bail!("Python chat renderer exited");
        }
        serde_json::from_str(&line).context("invalid reply from Python chat renderer")
    }

    async fn exchange(&mut self, request: &[u8]) -> Result<Reply> {
        self.stdin.write_all(request).await?;
        self.read().await
    }

    async fn serve(mut self, mut requests: mpsc::Receiver<Render>) {
        while let Some(Render { request, reply }) = requests.recv().await {
            if reply.is_closed() {
                continue;
            }
            let response = timeout(RENDER_TIMEOUT, self.exchange(&request))
                .await
                .map_err(|_| anyhow!("Python chat renderer timed out"))
                .and_then(|result| result);
            let rendered = match response {
                Ok(Reply::Rendered { prompt }) => Ok(prompt),
                Ok(Reply::Error { message }) => Err(anyhow!(message)),
                Ok(Reply::InvalidOutput { message }) => Err(TemplateFailure::new(message).into()),
                broken => {
                    let message = broken.err().map_or_else(
                        || "unexpected reply from Python chat renderer".to_string(),
                        |error| format!("{error:#}"),
                    );
                    let _ = reply.send(Err(TemplateFailure::new(message).into()));
                    break;
                }
            };
            let _ = reply.send(rendered);
        }
        // Dropping the pipes and child also stops a timed-out renderer.
    }
}

impl PythonChatRenderer {
    #[expect(
        clippy::disallowed_methods,
        reason = "the renderer task owns the child and stops when its tokenizer drops the sender or the runtime shuts down"
    )]
    pub(crate) async fn load(checkpoint: &Path) -> Result<Self> {
        let mut process = Process::start(checkpoint)?;
        let parameters = match timeout(STARTUP_TIMEOUT, process.read())
            .await
            .context("timed out loading the Python chat renderer")??
        {
            Reply::Ready { parameters } => parameters,
            Reply::Error { message } => bail!(message),
            _ => bail!("unexpected startup reply from Python chat renderer"),
        };
        let (requests, receiver) = mpsc::channel(1);
        tokio::spawn(process.serve(receiver));
        Ok(Self {
            requests,
            parameters,
        })
    }

    /// Whether the Python method declares a keyword. `**kwargs` alone is
    /// insufficient for synthesized controls: some tokenizers reject unknown keys.
    pub fn declares(&self, name: &str) -> bool {
        self.parameters.contains(name)
    }

    pub(crate) fn thinking_key(&self) -> Option<ThinkingKeyName> {
        [ThinkingKeyName::Thinking, ThinkingKeyName::EnableThinking]
            .into_iter()
            .find(|key| self.declares(key.as_kwarg()))
    }

    /// Render a single text conversation using the loaded Python tokenizer.
    pub async fn render(
        &self,
        messages: &[Value],
        params: ChatTemplateParams<'_>,
        assistant_prefix: Option<&str>,
    ) -> Result<ChatTemplateOutput> {
        let permit = self.requests.reserve().await.map_err(|_| unavailable())?;
        let mut request = serde_json::to_vec(&RenderRequest {
            messages,
            tools: params.tools,
            documents: params.documents,
            add_generation_prompt: params.add_generation_prompt,
            continue_final_message: params.continue_final_message,
            thinking: params.thinking,
            kwargs: params.template_kwargs,
        })?;
        request.push(b'\n');
        let (reply, result) = oneshot::channel();
        permit.send(Render { request, reply });
        let mut text = result.await.map_err(|_| unavailable())??;
        if let Some(prefix) = assistant_prefix {
            text.push_str(prefix);
        }
        Ok(ChatTemplateOutput {
            text,
            encoding: PromptEncoding::FromText,
            unbilled_prompt_tokens: 0,
            continued_final_message: params.continue_final_message,
            generation_prompt: params.add_generation_prompt && !params.continue_final_message,
        })
    }
}

fn unavailable() -> TemplateFailure {
    TemplateFailure::new("Python chat renderer is unavailable; register the tokenizer again")
}
