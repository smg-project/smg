//! One Python tokenizer process per checkpoint that needs its Python renderer.

use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    process::Stdio,
    sync::Arc,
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
    time::{sleep_until, timeout, timeout_at, Instant},
};

use crate::{
    chat_template::{ChatTemplateParams, TemplateFailure, ThinkingKeyName},
    traits::{ChatTemplateOutput, PromptEncoding},
};

#[derive(Clone, Copy)]
struct Timing {
    startup: Duration,
    request: Duration,
    restart_backoff: Duration,
}

const DEFAULT_TIMING: Timing = Timing {
    startup: Duration::from_secs(60),
    request: Duration::from_secs(30),
    restart_backoff: Duration::from_secs(1),
};

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub(crate) struct NoCustomRenderer(pub(crate) String);

/// A loaded AutoTokenizer with a custom `apply_chat_template`. The process
/// runs one render at a time. Its owner finishes reading each reply even if
/// the HTTP caller disconnects, so the next request cannot read that reply.
pub struct PythonChatRenderer {
    requests: mpsc::Sender<Render>,
    parameters: Arc<HashSet<String>>,
    request_timeout: Duration,
}

struct Render {
    request: Vec<u8>,
    reply: oneshot::Sender<Result<String>>,
    deadline: Instant,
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
    Unsupported { message: String },
}

struct Process {
    _child: Child,
    _staging: TempDir,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Process {
    async fn launch(
        checkpoint: &Path,
        script: &str,
        timeout_duration: Duration,
    ) -> Result<(Self, HashSet<String>)> {
        let staging =
            tempfile::tempdir().context("could not prepare the Python tokenizer directory")?;
        let mut child = Command::new("python3")
            .args(["-u", "-c", script])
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
        let mut process = Self {
            _child: child,
            _staging: staging,
            stdin,
            stdout: BufReader::new(stdout),
        };
        match timeout(timeout_duration, process.read())
            .await
            .context("timed out loading the Python chat renderer")??
        {
            Reply::Ready { parameters } => Ok((process, parameters)),
            Reply::Error { message } => bail!(message),
            Reply::Unsupported { message } => Err(NoCustomRenderer(message).into()),
            _ => bail!("unexpected startup reply from Python chat renderer"),
        }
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
}

async fn serve(
    checkpoint: PathBuf,
    script: &'static str,
    timing: Timing,
    parameters: Arc<HashSet<String>>,
    process: Process,
    mut requests: mpsc::Receiver<Render>,
) {
    let mut process = Some(process);
    let mut retry_at = Instant::now();
    while let Some(Render {
        request,
        reply,
        deadline,
    }) = requests.recv().await
    {
        if reply.is_closed() || Instant::now() >= deadline {
            continue;
        }
        let child = match process {
            Some(ref mut child) => child,
            None => {
                sleep_until(retry_at).await;
                if reply.is_closed() || Instant::now() >= deadline {
                    continue;
                }
                let next = match Process::launch(&checkpoint, script, timing.startup).await {
                    Ok((next, names)) if names == *parameters => Ok(next),
                    Ok(_) => Err(anyhow!("Python chat renderer signature changed")),
                    Err(error) => Err(error),
                };
                match next {
                    Ok(next) => process.insert(next),
                    Err(error) => {
                        tracing::warn!(source = %checkpoint.display(), %error, "could not restart Python chat renderer");
                        retry_at = Instant::now() + timing.restart_backoff;
                        let _ = reply.send(Err(unavailable().into()));
                        continue;
                    }
                }
            }
        };

        if reply.is_closed() || Instant::now() >= deadline {
            continue;
        }
        // Give each exchange its full budget and drain the reply even if the
        // caller's deadline expires while the child is working.
        let response = timeout(timing.request, child.exchange(&request))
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
                // Keep the receiver alive for every name sharing this
                // tokenizer. The next render starts a new child.
                drop(process.take());
                retry_at = Instant::now() + timing.restart_backoff;
                Err(TemplateFailure::new(message).into())
            }
        };
        let _ = reply.send(rendered);
    }
}

impl PythonChatRenderer {
    pub(crate) async fn load(checkpoint: &Path) -> Result<Self> {
        Self::load_with_script(
            checkpoint,
            include_str!("python_chat_worker.py"),
            DEFAULT_TIMING,
        )
        .await
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "the renderer task owns the child and stops when its tokenizer drops the sender or the runtime shuts down"
    )]
    async fn load_with_script(
        checkpoint: &Path,
        script: &'static str,
        timing: Timing,
    ) -> Result<Self> {
        let (process, parameters) = Process::launch(checkpoint, script, timing.startup).await?;
        let parameters = Arc::new(parameters);
        let (requests, receiver) = mpsc::channel(1);
        tokio::spawn(serve(
            checkpoint.to_path_buf(),
            script,
            timing,
            Arc::clone(&parameters),
            process,
            receiver,
        ));
        Ok(Self {
            requests,
            parameters,
            request_timeout: timing.request,
        })
    }

    /// Whether the task that owns the worker has stopped and cannot restart it.
    pub fn is_closed(&self) -> bool {
        self.requests.is_closed()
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
        let deadline = Instant::now() + self.request_timeout;
        let mut text = timeout_at(deadline, async {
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
            permit.send(Render {
                request,
                reply,
                deadline,
            });
            result.await.map_err(|_| unavailable())?
        })
        .await
        .map_err(|_| {
            TemplateFailure::new("Python chat renderer timed out waiting for a reply")
        })??;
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
    TemplateFailure::new("Python chat renderer is unavailable")
}

#[cfg(test)]
mod tests;
