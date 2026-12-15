//! Follow the reader's thought boundaries before applying string stops.

use std::sync::Arc;

use llm_tokenizer::stop::{StopContext, StopSequenceDecoder};
use openai_protocol::common::Tool;
use symphony::{Declared, Engine, Event, Events, Format, Input, Parser as _};

use super::{asked, PromptReplay, Reading};

/// The table before presentation options fold reasoning into content.
#[derive(Debug)]
pub(crate) struct StopRest {
    format: Arc<Format>,
    prompt: Arc<str>,
    open: Arc<str>,
    close: Arc<str>,
    inside: bool,
}

impl StopRest {
    /// Unary replies arrive too late to abort. A constraint may skip the thought.
    pub(crate) fn prepare(
        reading: Option<&Reading>,
        prompt_thought: PromptReplay,
        thinking_off: impl FnOnce() -> bool,
        streamed: bool,
        prompt: &str,
        constrained: bool,
        decoder: &StopSequenceDecoder,
    ) -> Option<Arc<Self>> {
        if !streamed
            || constrained
            || !decoder.has_string_stops()
            || prompt_thought.is_some_and(|thought| thought.closed || thought.answer_opened)
        {
            return None;
        }
        let Reading(format, _) = reading?;
        let (open, close) = format.thought_opener_and_close()?;
        if thinking_off() {
            return None;
        }
        let stops = decoder.preserved_string_stops(&[open, close])?;
        if stops
            .iter()
            .any(|stop| stop.contains(open) || stop.contains(close))
        {
            return None;
        }
        Some(Arc::new(Self {
            format: Arc::clone(format),
            prompt: format.replay(prompt).into(),
            open: open.into(),
            close: close.into(),
            inside: prompt_thought.is_some_and(|thought| thought.open),
        }))
    }

    pub(crate) fn apply(
        &self,
        decoder: &mut StopSequenceDecoder,
        tools: Option<Arc<[Tool]>>,
        min_tokens: u32,
    ) {
        let context = ThoughtContext {
            format: asked(Arc::clone(&self.format), tools.is_none(), false),
            prompt: Arc::clone(&self.prompt),
            declared: Declared::shared(tools.unwrap_or_default()),
            engine: None,
            events: Events::new(),
        };
        decoder.rest_string_stops_in(
            Arc::clone(&self.open),
            Arc::clone(&self.close),
            self.inside,
            min_tokens,
            Some(Box::new(context)),
        );
    }
}

// The response reader sees only bytes the decoder releases. Run the same
// table ahead of it so a marker inside a call stays part of the argument.
struct ThoughtContext {
    format: Arc<Format>,
    prompt: Arc<str>,
    declared: Declared,
    engine: Option<Engine>,
    events: Events<'static>,
}

impl StopContext for ThoughtContext {
    fn advance(&mut self, text: &str) -> anyhow::Result<Option<bool>> {
        let mut events: Events<'_> = std::mem::take(&mut self.events);
        let engine = match &mut self.engine {
            Some(engine) => engine,
            None => {
                let mut engine = Engine::shared(Arc::clone(&self.format), self.declared.clone());
                engine.feed(
                    Input::Prompt {
                        token_ids: &[],
                        text: &self.prompt,
                    },
                    &mut events,
                )?;
                events = events.recycle();
                self.engine.insert(engine)
            }
        };
        engine.feed(
            Input::Delta {
                token_ids: &[],
                text,
                spans: &[],
            },
            &mut events,
        )?;
        let state = events.iter().rev().find_map(|event| match event {
            Event::ReasoningStart => Some(true),
            Event::ReasoningEnd => Some(false),
            _ => None,
        });
        self.events = events.recycle();
        Ok(state)
    }

    fn reset(&mut self) {
        self.engine = None;
    }
}
