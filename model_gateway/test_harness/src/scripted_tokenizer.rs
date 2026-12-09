use std::sync::atomic::{AtomicBool, Ordering};

use llm_tokenizer::{
    chat_template::ChatTemplateParams,
    traits::{MediaHandling, RendererCapabilities, Tokenizer},
    Decoder, Encoder, Encoding, MockTokenizer, SpecialTokens,
};

/// Decode the canned worker's generated tokens starting at 100 as chosen chunks.
pub struct ScriptedTokenizer {
    base: MockTokenizer,
    chunks: Vec<String>,
    final_answer: Option<(usize, String)>,
    use_final_answer: AtomicBool,
    /// Chunk ids that decoding with `skip_special` drops.
    special_ids: Vec<u32>,
    eos_ids: Vec<u32>,
    response_template: Option<serde_json::Value>,
    /// Where every prompt the template renders is kept, for a test that reads what the
    /// template was handed.
    rendered: Option<std::sync::Arc<std::sync::Mutex<Vec<String>>>>,
    /// Appended to the rendered prompt.
    prompt_tail: String,
    /// The rendered prompt ends inside a `<think>` block the model closes, as the gateway reads
    /// it from a tokenizer ([`Tokenizer::think_in_prefill`]).
    think_in_prefill: bool,
    /// A text that is one chunk encodes to that chunk's id ([`Self::encoding_chunks`]).
    encodes_chunks: bool,
    /// The template writes media as text ([`Self::rendering_media_as_text`]).
    media_as_text: bool,
}

impl ScriptedTokenizer {
    pub fn new(output: &str) -> Self {
        Self::from_chunks(vec![output.to_string()])
    }

    /// Keep model chunks separate so a streamed batch exercises every tool call.
    pub fn from_chunks(chunks: Vec<String>) -> Self {
        Self {
            base: MockTokenizer::new(),
            chunks,
            final_answer: None,
            use_final_answer: AtomicBool::new(false),
            special_ids: Vec::new(),
            eos_ids: Vec::new(),
            response_template: None,
            rendered: None,
            prompt_tail: String::new(),
            think_in_prefill: false,
            encodes_chunks: false,
            media_as_text: false,
        }
    }

    /// The canned worker reuses token ids on each request. Select its decoded
    /// answer from the actual tool-result history sent back by the router.
    pub fn with_final_answer(mut self, tool_results: usize, answer: &str) -> Self {
        self.final_answer = Some((tool_results, answer.to_string()));
        self
    }

    /// Treat chunks that look like `<|...|>` as special tokens, and the
    /// chunks equal to `eos` as EOS tokens.
    pub fn with_special_tokens(mut self, eos: &str) -> Self {
        self.special_ids = self.ids_where(|chunk| chunk.starts_with("<|") && chunk.ends_with("|>"));
        self.eos_ids = self.ids_where(|chunk| chunk == eos);
        self
    }

    /// Treat the chunks equal to one of `stops` as EOS tokens and no chunk as special: a
    /// vocabulary whose markers stay in the decoded text while its stop tokens end a turn.
    pub fn with_eos_tokens(mut self, stops: &[&str]) -> Self {
        self.eos_ids = self.ids_where(|chunk| stops.contains(&chunk));
        self
    }

    /// Encode a text that is one chunk as that chunk's id, the id `token_to_id` answers for
    /// it: a vocabulary whose markers are one token each for a caller that encodes them. Any
    /// other text encodes as before.
    pub fn encoding_chunks(mut self) -> Self {
        self.encodes_chunks = true;
        self
    }

    /// Report `template` from `response_template()`.
    pub fn with_response_template(mut self, template: serde_json::Value) -> Self {
        self.response_template = Some(template);
        self
    }

    /// Keep every prompt the template renders in `log`, in order.
    pub fn recording_prompts(mut self, log: std::sync::Arc<std::sync::Mutex<Vec<String>>>) -> Self {
        self.rendered = Some(log);
        self
    }

    /// Render prompts with the Jinja `template`, as a checkpoint's tokenizer would.
    pub fn with_chat_template(mut self, template: &str) -> anyhow::Result<Self> {
        self.base = std::mem::take(&mut self.base).with_chat_template(template)?;
        Ok(self)
    }

    /// End every rendered prompt with `tail`.
    pub fn with_prompt_tail(mut self, tail: &str) -> Self {
        self.prompt_tail = tail.to_string();
        self
    }

    /// Report the rendered prompt as ending inside a `<think>` block the model closes, as the
    /// gateway reads it from a tokenizer whose template opens one.
    pub fn with_think_in_prefill(mut self) -> Self {
        self.think_in_prefill = true;
        self
    }

    /// Report a template that writes media as plain text: the gateway hands a request's media
    /// parts to the template as authored and preprocesses none of them, which a scripted model,
    /// with no vision configuration, could not take.
    pub fn rendering_media_as_text(mut self) -> Self {
        self.media_as_text = true;
        self
    }

    fn ids_where(&self, pick: impl Fn(&str) -> bool) -> Vec<u32> {
        (0..self.chunks.len())
            .filter(|&index| pick(&self.chunks[index]))
            .map(|index| 100 + index as u32)
            .collect()
    }
}

impl Encoder for ScriptedTokenizer {
    fn encode(&self, text: &str, add_special: bool) -> anyhow::Result<Encoding> {
        let chunk = self
            .chunks
            .iter()
            .position(|chunk| self.encodes_chunks && chunk == text);
        if let Some(index) = chunk {
            return Ok(Encoding::Plain(vec![100 + index as u32]));
        }
        self.base.encode(text, add_special)
    }

    fn encode_batch(&self, texts: &[&str], add_special: bool) -> anyhow::Result<Vec<Encoding>> {
        self.base.encode_batch(texts, add_special)
    }
}

impl Decoder for ScriptedTokenizer {
    fn decode(&self, ids: &[u32], skip_special: bool) -> anyhow::Result<String> {
        if self.use_final_answer.load(Ordering::Relaxed) {
            return Ok(self
                .final_answer
                .as_ref()
                .filter(|_| ids.contains(&100))
                .map(|(_, answer)| answer.clone())
                .unwrap_or_default());
        }
        Ok(ids
            .iter()
            .filter(|id| !(skip_special && self.special_ids.contains(id)))
            .filter_map(|id| {
                id.checked_sub(100)
                    .and_then(|index| self.chunks.get(index as usize))
            })
            .cloned()
            .collect())
    }
}

impl Tokenizer for ScriptedTokenizer {
    fn think_in_prefill(&self) -> bool {
        self.think_in_prefill
    }

    fn renderer_capabilities(&self) -> RendererCapabilities {
        let mut capabilities = RendererCapabilities::default();
        if self.media_as_text {
            capabilities.media_handling = MediaHandling::TemplateText;
        }
        capabilities
    }

    fn vocab_size(&self) -> usize {
        self.base.vocab_size() + self.chunks.len()
    }

    fn get_special_tokens(&self) -> &SpecialTokens {
        self.base.get_special_tokens()
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.chunks
            .iter()
            .position(|chunk| chunk == token)
            .map(|index| 100 + index as u32)
            .or_else(|| self.base.token_to_id(token))
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        id.checked_sub(100)
            .and_then(|index| self.chunks.get(index as usize))
            .cloned()
            .or_else(|| self.base.id_to_token(id))
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.eos_ids
    }

    fn response_template(&self) -> Option<&serde_json::Value> {
        self.response_template.as_ref()
    }

    fn apply_chat_template(
        &self,
        messages: &[serde_json::Value],
        params: ChatTemplateParams,
    ) -> anyhow::Result<String> {
        if let Some((limit, _)) = &self.final_answer {
            let results = messages
                .iter()
                .filter(|message| message["role"] == "tool")
                .count();
            self.use_final_answer
                .store(results >= *limit, Ordering::Relaxed);
        }
        let prompt = self.base.apply_chat_template(messages, params)? + &self.prompt_tail;
        if let Some(log) = &self.rendered {
            log.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(prompt.clone());
        }
        Ok(prompt)
    }
}
