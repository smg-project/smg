use std::{collections::VecDeque, sync::Arc};

use llm_tokenizer::traits::Tokenizer;
use openai_protocol::chat::ChatStreamChoiceRef;
use serde::Serialize;
use symphony::{DropReason, Event};

use crate::routers::grpc::proto_wrapper::ProtoGenerateStreamChunk;

const CALL_OPEN: &str = "<|open|>call tool=\"";
const MISSING_SCORE: f32 = -9999.0;

#[derive(Default, Serialize)]
pub(super) struct InternalContent {
    token_ids: Vec<u32>,
    logprobs: Vec<f32>,
}

#[derive(Serialize)]
pub(super) struct ChoiceWithInternalContent<'a> {
    #[serde(flatten)]
    pub(super) choice: ChatStreamChoiceRef<'a>,
    pub(super) internal_content: [InternalContent; 1],
}

struct Sample {
    id: u32,
    score: f32,
    remaining: usize,
    published: bool,
}

pub(super) struct Provenance {
    raw: VecDeque<u8>,
    samples: VecDeque<Sample>,
    assistant_prefix: Option<Arc<[u32]>>,
    call_open: bool,
    failed: bool,
}

impl Provenance {
    pub(super) fn new(assistant_prefix: Option<Arc<[u32]>>) -> Self {
        Self {
            raw: VecDeque::new(),
            samples: VecDeque::new(),
            // Kimi reports the prompt's assistant stub once per choice.
            assistant_prefix,
            call_open: false,
            failed: false,
        }
    }

    pub(super) fn record(
        &mut self,
        tokenizer: &dyn Tokenizer,
        skip_special_tokens: bool,
        chunk: &ProtoGenerateStreamChunk,
    ) {
        if self.failed {
            return;
        }
        let ids = chunk.token_ids();
        // A compacted score column does not identify which occurrences it omitted.
        let scores = chunk
            .output_logprobs()
            .filter(|scores| scores.len() == ids.len());
        for (i, &id) in ids.iter().enumerate() {
            let Some(bytes) = tokenizer.decoded_token_bytes(id, skip_special_tokens) else {
                self.disable();
                return;
            };
            if bytes.is_empty() {
                continue;
            }
            let score = scores
                .and_then(|scores| scores.position(i))
                .filter(|p| p.token_id == id && p.logprob.is_finite() && p.logprob <= 0.0)
                .map_or(MISSING_SCORE, |position| position.logprob);
            self.samples.push_back(Sample {
                id,
                score,
                remaining: bytes.len(),
                published: false,
            });
            self.raw.extend(bytes);
        }
    }

    fn disable(&mut self) {
        self.failed = true;
        self.raw.clear();
        self.samples.clear();
    }

    pub(super) fn observe(
        &mut self,
        event: &Event<'_>,
        pending: &mut std::vec::Drain<'_, Event<'_>>,
    ) -> Option<InternalContent> {
        if self.failed {
            return None;
        }
        let (source, publish) = match event {
            Event::Content(text) | Event::Reasoning(text) | Event::Malformed { text, .. } => {
                (!text.text.is_empty()).then_some((text, true))?
            }
            Event::ToolCallStart { source, .. } | Event::ToolCallArguments { source, .. } => {
                (source, true)
            }
            Event::Dropped { text, .. } if text.text == CALL_OPEN && !self.call_open => {
                // Symphony gives the call's leading marker its own event.
                self.call_open = true;
                return None;
            }
            Event::Dropped { text, .. } | Event::ToolCallEnd { source: text, .. } => (text, false),
            _ => return None,
        };
        let opening = if std::mem::take(&mut self.call_open) {
            CALL_OPEN
        } else {
            ""
        };
        // Recovery can drop a partial tag between the closing JSON fragment
        // and the end of this call. Align the intervening bytes in wire order.
        let closing = if let Event::ToolCallArguments { index, .. } = event {
            let following = pending.as_slice();
            let wrappers = following
                .iter()
                .take_while(|event| {
                    matches!(
                        event,
                        Event::Dropped {
                            why: DropReason::Wrapper,
                            ..
                        }
                    )
                })
                .count();
            match following.get(wrappers) {
                Some(Event::ToolCallEnd { index: end, .. }) if index == end => {
                    &following[..=wrappers]
                }
                _ => &[],
            }
        } else {
            &[]
        };
        let parts = [opening, source.text.as_ref()]
            .into_iter()
            .chain(closing.iter().filter_map(|event| match event {
                Event::Dropped { text, .. } | Event::ToolCallEnd { source: text, .. } => {
                    Some(text.text.as_ref())
                }
                _ => None,
            }));
        let mut rest: &[u8] = self.raw.make_contiguous();
        let mut remaining = 0;
        for part in parts {
            let Some(next) = rest.strip_prefix(part.as_bytes()) else {
                self.disable();
                return None;
            };
            rest = next;
            remaining += part.len();
        }
        if !closing.is_empty() {
            let _ = pending.nth(closing.len() - 1);
        }
        self.raw.drain(..remaining);
        let mut content = InternalContent::default();
        while remaining > 0 {
            let sample = self.samples.front_mut()?;
            let used = remaining.min(sample.remaining);
            remaining -= used;
            sample.remaining -= used;
            // Stop lookahead can release one sample in more than one event.
            if publish && !sample.published {
                sample.published = true;
                content.token_ids.push(sample.id);
                content.logprobs.push(sample.score);
            }
            if sample.remaining == 0 {
                self.samples.pop_front();
            }
        }
        if content.token_ids.is_empty() {
            return None;
        }
        if let Some(prefix) = self.assistant_prefix.take() {
            content.token_ids.splice(..0, prefix.iter().copied());
            content
                .logprobs
                .splice(..0, std::iter::repeat_n(MISSING_SCORE, prefix.len()));
        }
        Some(content)
    }
}
