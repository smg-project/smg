//! Mock tokenizer implementation for testing

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

use anyhow::Result;

use crate::{
    chat_template::{
        ChatTemplateContentFormat, ChatTemplateParams, ChatTemplateProcessor, TemplateFailure,
        ThinkingKeyName, ThinkingToggle,
    },
    traits::{
        ChatTemplateOutput, Decoder, EncodeJob, Encoder, Encoding, PromptEncoding,
        RendererCapabilities, SpecialTokens, Tokenizer as TokenizerTrait,
    },
};

/// Mock tokenizer for testing purposes
pub struct MockTokenizer {
    vocab: HashMap<String, u32>,
    reverse_vocab: HashMap<u32, String>,
    special_tokens: SpecialTokens,
    /// When set, `apply_chat_template_with_encoding` hands back these ids as
    /// a deferred encode, standing in for a renderer that encodes itself.
    deferred_chat_ids: Option<Vec<u32>>,
    /// Runs inside the deferred job, on whatever thread the caller runs it.
    deferred_chat_probe: Option<Arc<dyn Fn() + Send + Sync>>,
    /// Reported as the rendering's `unbilled_prompt_tokens`.
    unbilled_prompt_tokens: u32,
    /// The renderer-shaped trait hooks, so a test can stand in for a native
    /// renderer (thinking toggle, effort names, capabilities) without a
    /// checkpoint.
    thinking_toggle: ThinkingToggle,
    thinking_key_name: Option<ThinkingKeyName>,
    native_reasoning_effort_values: &'static [&'static str],
    native_reasoning_effort_off_values: &'static [&'static str],
    renderer_capabilities: RendererCapabilities,
    content_format: ChatTemplateContentFormat,
    /// Reported for a request that declares tools; `None` reports
    /// `content_format`, as a tokenizer with one template does.
    tool_content_format: Option<ChatTemplateContentFormat>,
    /// Reported from `think_in_prefill`: the generation prompt opens the
    /// think block.
    think_in_prefill: bool,
    /// Reported from `prefill_opens_think_block`; `None` mirrors
    /// `think_in_prefill`, as the trait's default does.
    prefill_opens_think_block: Option<bool>,
    /// When set, `apply_chat_template` renders the message list and the
    /// generation-prompt flag as JSON, so a test can assert exactly what
    /// reached the template.
    json_chat_template: bool,
    response_template: Option<serde_json::Value>,
    /// When set, `apply_chat_template` renders with this template, as a checkpoint's would.
    chat_template: Option<ChatTemplateProcessor>,
    /// The template calls left that fail as a renderer with no free process does.
    transient_template_failures: AtomicUsize,
}

impl Default for MockTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl MockTokenizer {
    pub fn new() -> Self {
        let mut vocab = HashMap::new();
        let mut reverse_vocab = HashMap::new();

        // Add some basic tokens
        let tokens = vec![
            ("Hello", 1),
            ("world", 2),
            ("test", 3),
            ("token", 4),
            (" ", 5),
            (".", 6),
            ("<eos>", 999),
            ("<bos>", 1000),
            ("<|im_start|>", 1001),
            ("<|im_end|>", 1002),
            ("<|eot_id|>", 1003),
            ("system", 7),
            ("user", 8),
            ("assistant", 9),
        ];

        for (token, id) in tokens {
            vocab.insert(token.to_string(), id);
            reverse_vocab.insert(id, token.to_string());
        }

        let special_tokens = SpecialTokens {
            bos_token: Some("<bos>".to_string()),
            eos_token: Some("<eos>".to_string()),
            unk_token: Some("<unk>".to_string()),
            sep_token: None,
            pad_token: None,
            cls_token: None,
            mask_token: None,
            additional_special_tokens: vec![],
        };

        Self {
            vocab,
            reverse_vocab,
            special_tokens,
            deferred_chat_ids: None,
            deferred_chat_probe: None,
            unbilled_prompt_tokens: 0,
            thinking_toggle: ThinkingToggle::None,
            thinking_key_name: None,
            native_reasoning_effort_values: &[],
            native_reasoning_effort_off_values: &[],
            think_in_prefill: false,
            prefill_opens_think_block: None,
            renderer_capabilities: RendererCapabilities::default(),
            content_format: ChatTemplateContentFormat::default(),
            tool_content_format: None,
            json_chat_template: false,
            response_template: None,
            chat_template: None,
            transient_template_failures: AtomicUsize::new(0),
        }
    }

    /// Make the first `n` template calls fail as a renderer with no free process does (a
    /// transient [`TemplateFailure`]); every later one renders.
    pub fn with_transient_template_failures(self, n: usize) -> Self {
        self.transient_template_failures.store(n, Ordering::Relaxed);
        self
    }

    /// Make `apply_chat_template_with_encoding` return `ids` as a deferred
    /// encode, the way a renderer whose ids are not a function of its text
    /// does. The rendered text is unchanged.
    pub fn with_deferred_chat_ids(mut self, ids: Vec<u32>) -> Self {
        self.deferred_chat_ids = Some(ids);
        self
    }

    /// Run `probe` inside the deferred job, so a test can observe where the
    /// caller ran it.
    pub fn with_deferred_chat_probe(mut self, probe: impl Fn() + Send + Sync + 'static) -> Self {
        self.deferred_chat_probe = Some(Arc::new(probe));
        self
    }

    /// Report `n` unbilled prompt tokens on every rendering.
    pub fn with_unbilled_prompt_tokens(mut self, n: u32) -> Self {
        self.unbilled_prompt_tokens = n;
        self
    }

    /// Report `value` from `think_in_prefill()`.
    pub fn with_think_in_prefill(mut self, value: bool) -> Self {
        self.think_in_prefill = value;
        self
    }

    /// Report `value` from `prefill_opens_think_block()` instead of
    /// mirroring `think_in_prefill()`.
    pub fn with_prefill_opens_think_block(mut self, value: bool) -> Self {
        self.prefill_opens_think_block = Some(value);
        self
    }

    /// Report `toggle` from `thinking_toggle()`.
    pub fn with_thinking_toggle(mut self, toggle: ThinkingToggle) -> Self {
        self.thinking_toggle = toggle;
        self
    }

    /// Report `name` from `thinking_key_name()`.
    pub fn with_thinking_key_name(mut self, name: ThinkingKeyName) -> Self {
        self.thinking_key_name = Some(name);
        self
    }

    /// Report `values` from `native_reasoning_effort_values()`.
    pub fn with_native_reasoning_effort_values(mut self, values: &'static [&'static str]) -> Self {
        self.native_reasoning_effort_values = values;
        self
    }

    /// Report `values` from `native_reasoning_effort_off_values()`.
    pub fn with_native_reasoning_effort_off_values(
        mut self,
        values: &'static [&'static str],
    ) -> Self {
        self.native_reasoning_effort_off_values = values;
        self
    }

    /// Declare `capabilities` from `renderer_capabilities()`.
    pub fn with_renderer_capabilities(mut self, capabilities: RendererCapabilities) -> Self {
        self.renderer_capabilities = capabilities;
        self
    }

    /// Report `format` from `chat_template_content_format()`.
    pub fn with_content_format(mut self, format: ChatTemplateContentFormat) -> Self {
        self.content_format = format;
        self
    }

    /// Report `format` for a request that declares tools, as a checkpoint
    /// whose tools template differs from its default one does.
    pub fn with_tool_content_format(mut self, format: ChatTemplateContentFormat) -> Self {
        self.tool_content_format = Some(format);
        self
    }

    /// Render `{"messages": [...], "add_generation_prompt": bool}`, plus
    /// `"tools": [...]` when the call carries tools and `"template_kwargs":
    /// {...}` when it carries kwargs, instead of the `role: content` lines, so
    /// a test can assert on the exact message list, tool list and kwargs the
    /// template received.
    pub fn with_json_chat_template(mut self) -> Self {
        self.json_chat_template = true;
        self
    }

    /// Add `(token, id)` pairs to the vocabulary.
    pub fn with_tokens(mut self, tokens: &[(&str, u32)]) -> Self {
        for &(token, id) in tokens {
            self.vocab.insert(token.to_string(), id);
            self.reverse_vocab.insert(id, token.to_string());
        }
        self
    }

    /// Name `text` as the end-of-sequence token: the one `eos_token_ids` reports, in the
    /// vocabulary under the `<eos>` id.
    pub fn with_eos_token(mut self, text: &str) -> Self {
        self.vocab.insert(text.to_string(), 999);
        self.reverse_vocab.insert(999, text.to_string());
        self.special_tokens.eos_token = Some(text.to_string());
        self
    }

    /// Report `template` from `response_template()`.
    pub fn with_response_template(mut self, template: serde_json::Value) -> Self {
        self.response_template = Some(template);
        self
    }

    /// Render `apply_chat_template` with the Jinja `template`, as a checkpoint's tokenizer would.
    pub fn with_chat_template(mut self, template: &str) -> Result<Self> {
        self.chat_template = Some(ChatTemplateProcessor::new(template.to_string())?);
        Ok(self)
    }
}

impl Encoder for MockTokenizer {
    fn encode(&self, input: &str, _add_special_tokens: bool) -> Result<Encoding> {
        // Simple word-based tokenization using the vocab
        // Split by whitespace and look up each word (decoder adds spaces back)
        let tokens: Vec<u32> = input
            .split_whitespace()
            .filter_map(|word| self.vocab.get(word).copied())
            .collect();

        Ok(Encoding::Plain(tokens))
    }

    fn encode_batch(&self, inputs: &[&str], add_special_tokens: bool) -> Result<Vec<Encoding>> {
        inputs
            .iter()
            .map(|input| self.encode(input, add_special_tokens))
            .collect()
    }
}

impl Decoder for MockTokenizer {
    fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        let tokens: Vec<String> = token_ids
            .iter()
            .filter_map(|id| {
                self.reverse_vocab.get(id).and_then(|token| {
                    if skip_special_tokens && (token == "<eos>" || token == "<bos>") {
                        None
                    } else {
                        Some(token.clone())
                    }
                })
            })
            .collect();

        Ok(tokens.join(" "))
    }
}

impl TokenizerTrait for MockTokenizer {
    fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    fn get_special_tokens(&self) -> &SpecialTokens {
        &self.special_tokens
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        self.reverse_vocab.get(&id).cloned()
    }

    fn eos_token_ids(&self) -> &[u32] {
        // `<eos>` in the mock vocab.
        &[999]
    }

    fn thinking_toggle(&self) -> ThinkingToggle {
        self.thinking_toggle
    }

    fn think_in_prefill(&self) -> bool {
        self.think_in_prefill
    }

    fn prefill_opens_think_block(&self) -> bool {
        self.prefill_opens_think_block
            .unwrap_or(self.think_in_prefill)
    }

    fn thinking_key_name(&self) -> Option<ThinkingKeyName> {
        self.thinking_key_name
    }

    fn native_reasoning_effort_values(&self) -> &'static [&'static str] {
        self.native_reasoning_effort_values
    }

    fn native_reasoning_effort_off_values(&self) -> &'static [&'static str] {
        self.native_reasoning_effort_off_values
    }

    fn renderer_capabilities(&self) -> RendererCapabilities {
        self.renderer_capabilities
    }

    fn chat_template_content_format(&self) -> ChatTemplateContentFormat {
        self.content_format
    }

    fn chat_template_content_format_for_request(
        &self,
        has_tools: bool,
    ) -> ChatTemplateContentFormat {
        self.tool_content_format
            .filter(|_| has_tools)
            .unwrap_or(self.content_format)
    }

    /// One `role: content` line per message, plus an `assistant:` tail when a
    /// generation prompt is requested.
    fn apply_chat_template(
        &self,
        messages: &[serde_json::Value],
        params: ChatTemplateParams,
    ) -> Result<String> {
        if self
            .transient_template_failures
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |left| {
                left.checked_sub(1)
            })
            .is_ok()
        {
            return Err(TemplateFailure::transient("the renderer has no free process").into());
        }
        if let Some(processor) = &self.chat_template {
            return processor.apply_chat_template(messages, params);
        }
        if self.json_chat_template {
            let mut rendered = serde_json::json!({
                "messages": messages,
                "add_generation_prompt": params.add_generation_prompt,
            });
            if let Some(tools) = params.tools {
                rendered["tools"] = serde_json::Value::from(tools.to_vec());
            }
            if let Some(kwargs) = params.template_kwargs.filter(|kwargs| !kwargs.is_empty()) {
                rendered["template_kwargs"] = serde_json::to_value(kwargs)?;
            }
            return Ok(rendered.to_string());
        }
        let mut text = String::new();
        for message in messages {
            let role = message.get("role").and_then(|v| v.as_str()).unwrap_or("");
            let content = message
                .get("content")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            text.push_str(role);
            text.push_str(": ");
            text.push_str(content);
            text.push('\n');
        }
        if params.add_generation_prompt {
            text.push_str("assistant: ");
        }
        Ok(text)
    }

    fn apply_chat_template_with_encoding(
        &self,
        messages: &[serde_json::Value],
        params: ChatTemplateParams,
        assistant_prefix: Option<&str>,
    ) -> Result<ChatTemplateOutput> {
        let continued_final_message = params.continue_final_message;
        let generation_prompt_unless_continued = params.generation_prompt_unless_continued();
        let mut text = self.apply_chat_template(messages, params)?;
        if let Some(prefix) = assistant_prefix {
            text.push_str(prefix);
        }
        let encoding = match &self.deferred_chat_ids {
            Some(ids) => {
                let ids = ids.clone();
                let probe = self.deferred_chat_probe.clone();
                PromptEncoding::Deferred(EncodeJob::new(move || {
                    if let Some(probe) = &probe {
                        probe();
                    }
                    Ok(Encoding::Plain(ids))
                }))
            }
            None => PromptEncoding::FromText,
        };
        Ok(ChatTemplateOutput {
            text,
            encoding,
            unbilled_prompt_tokens: self.unbilled_prompt_tokens,
            continued_final_message,
            generation_prompt: generation_prompt_unless_continued && !continued_final_message,
        })
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn response_template(&self) -> Option<&serde_json::Value> {
        self.response_template.as_ref()
    }
}
