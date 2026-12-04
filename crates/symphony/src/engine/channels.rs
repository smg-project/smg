//! A pair of independently selected formats. The first reads only the thought;
//! the second reads calls from the text the thought format hands on.
use super::*;

#[derive(Debug)]
pub(super) struct Channels {
    thought: Engine,
    tokens: Ledger,
    scratch: Events<'static>,
    in_call: bool,
}

impl Channels {
    pub(super) fn new(format: &Arc<Format>, ids: CallIds) -> Box<Self> {
        Box::new(Self {
            thought: Engine::with_call_ids(Arc::clone(format), Declared::default(), ids),
            tokens: Ledger::default(),
            scratch: Events::new(),
            in_call: false,
        })
    }

    /// A thought splits the call parser's input. A possible call marker at the
    /// end of the preceding content is literal there; it cannot join a marker
    /// after the thought. Release it before emitting the thought's first byte.
    fn finish_before_boundary(calls: &mut Engine, out: &mut Events) {
        if !calls.tokens.has_unreported_bytes() {
            return;
        }
        let scanned = calls.scanner.finish();
        calls.run(&scanned, None, out);
        calls.scanner.reclaim(scanned);
        calls.release_stay(out);
        if calls.tokens.has_unreported_bytes() {
            let mut tail = Events::new();
            calls.end(EngineFinish::Length, &mut tail);
            for event in tail.consume() {
                if !matches!(event, Event::Finish { .. }) {
                    out.push(event.into_owned());
                }
            }
            calls.seed("", out);
        }
    }

    pub(super) fn feed<'d>(
        &mut self,
        calls: &mut Engine,
        input: Input<'d>,
        out: &mut Events<'d>,
    ) -> Result<(), ParseError> {
        let mut read = std::mem::take(&mut self.scratch).recycle();
        match input {
            Input::Delta { text, spans, .. } => {
                if self.thought.stage == Stage::Ended {
                    return Err(ParseError::Lifecycle("delta after end".into()));
                }
                self.thought.stage = Stage::Streaming;
                self.thought.tokens.note(text, spans);
                self.tokens.note(text, spans);
                let scanned = self.thought.scanner.feed(text);
                self.pieces(calls, &scanned, None, &mut read, out)?;
                self.thought.scanner.reclaim(scanned);
            }
            Input::Prompt { .. } => {
                self.thought.feed_table(input.clone(), &mut read)?;
                calls.feed_table(input, out)?;
                self.project(calls, &mut read, None, out)?;
            }
            Input::End { finish } => {
                let closed = if finish == EngineFinish::Stop {
                    Closed::Stop
                } else {
                    Closed::Cut
                };
                let scanned = self.thought.scanner.finish();
                self.pieces(calls, &scanned, Some(closed), &mut read, out)?;
                self.thought.scanner.reclaim(scanned);
                self.thought.feed_table(
                    Input::End {
                        finish: finish.clone(),
                    },
                    &mut read,
                )?;
                self.project(calls, &mut read, Some(&finish), out)?;
            }
        }
        self.scratch = read.recycle();
        Ok(())
    }

    /// Hand text to the call parser before classifying the next possible
    /// thought marker. A marker in a call belongs to the call's own syntax.
    fn pieces<'d>(
        &mut self,
        calls: &mut Engine,
        scanned: &Scanned<'d>,
        end: Option<Closed>,
        read: &mut Events<'d>,
        out: &mut Events<'d>,
    ) -> Result<(), ParseError> {
        for piece in scanned.pieces_of_delta() {
            let protected = self.in_call
                || calls
                    .call
                    .as_ref()
                    .is_some_and(|call| call.in_argument_literal());
            if self.thought.emits() == Emits::Content && protected {
                match piece {
                    Piece::Text(text) => self.thought.place_text(text, read),
                    Piece::Marker(on) => {
                        let text = self.thought.format.terminal_text(on).to_owned();
                        self.thought.place_text(Cow::Owned(text), read);
                    }
                }
            } else {
                // The thought format hands each call on as written and never
                // creates a pending call header to scan again.
                let retry = self.thought.step(piece, end, read);
                debug_assert!(retry.is_none());
            }
            self.project(calls, read, None, out)?;
        }
        Ok(())
    }

    fn project<'d>(
        &mut self,
        calls: &mut Engine,
        read: &mut Events<'d>,
        finish: Option<&EngineFinish>,
        out: &mut Events<'d>,
    ) -> Result<(), ParseError> {
        for event in read.consume() {
            match event {
                Event::Content(text) | Event::Malformed { text, .. } => {
                    self.tokens.forward(text.text.len(), &mut calls.tokens);
                    calls.stage = Stage::Streaming;
                    let before = out.len();
                    match text.text {
                        Cow::Borrowed(text) => calls.feed_text(text, out),
                        Cow::Owned(text) => {
                            let mut events = Events::new();
                            calls.feed_text(&text, &mut events);
                            for event in events.consume() {
                                out.push(event.into_owned());
                            }
                        }
                    }
                    for event in &out.as_slice()[before..] {
                        match event {
                            Event::ToolCallStart { .. } => self.in_call = true,
                            Event::ToolCallEnd { .. } => self.in_call = false,
                            _ => {}
                        }
                    }
                }
                Event::Finish {
                    reasoning_tokens, ..
                } => {
                    calls.reasoning_tokens = reasoning_tokens;
                    if let Some(finish) = finish {
                        calls.feed_table(
                            Input::End {
                                finish: finish.clone(),
                            },
                            out,
                        )?;
                    }
                }
                Event::Reasoning(ref text) | Event::Dropped { ref text, .. } => {
                    Self::finish_before_boundary(calls, out);
                    self.tokens.text(text.text.as_ref());
                    out.push(event);
                }
                other => {
                    Self::finish_before_boundary(calls, out);
                    out.push(other);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        formats::Table,
        testing::{arguments_of, bytes, calls, content, drive, reasoning, weather_declared},
    };

    #[test]
    fn independently_selected_reasoning_and_calls_work_at_every_chunk_boundary() {
        let raw = "private</think>[get_weather(city='Paris')]";
        let format = Arc::new(
            Table::Pythonic
                .format()
                .with_reasoning_from(&Table::DeepSeekR1.format()),
        );
        for cut in 0..=raw.len() {
            let mut engine = Engine::shared(Arc::clone(&format), weather_declared());
            let out = drive(&mut engine, "", &[&raw[..cut], &raw[cut..]]);
            assert_eq!(bytes(&out), raw, "{cut}");
            assert_eq!(reasoning(&out), "private", "{cut}");
            assert_eq!(content(&out), "", "{cut}");
            assert_eq!(calls(&out).len(), 1, "{cut}: {out:?}");
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&arguments_of(&out, 0)).unwrap(),
                serde_json::json!({"city":"Paris"})
            );
        }
    }

    #[test]
    fn a_forced_json_reader_replays_the_implicit_thought() {
        let original = Table::Pythonic
            .format()
            .with_reasoning_from(&Table::DeepSeekR1.format());
        assert!(original.reasoning_open(""));
        let prompt = original
            .implicit_thought_opener("")
            .expect("implicit thought")
            .to_owned();
        let forced = original.with_forced_call(crate::ForcedCall::List);
        let raw = r#"why</think>[{"name":"get_weather","parameters":{"city":"Paris"}}]"#;
        let out = drive(
            &mut Engine::new(forced, weather_declared()),
            &prompt,
            &[raw],
        );
        assert_eq!(bytes(&out), raw);
        assert_eq!(reasoning(&out), "why");
        assert_eq!(calls(&out).len(), 1);
    }

    #[test]
    fn a_quoted_call_argument_cannot_open_a_thought() {
        let tagged = r#"<tool_call>{"name":"get_weather","arguments":{"city":"say \"◁think▷kept◁/think▷\""}}</tool_call>"#;
        let python = r"[get_weather(city='say \'◁think▷kept◁/think▷\'')]";
        for (table, raw, expected) in [
            (Table::Qwen3, tagged, "say \"◁think▷kept◁/think▷\""),
            (Table::Pythonic, python, "say '◁think▷kept◁/think▷'"),
        ] {
            let format = Arc::new(table.format().with_reasoning_from(&Table::Kimi.format()));
            for cut in raw.char_indices().map(|(i, _)| i).chain([raw.len()]) {
                let events = drive(
                    &mut Engine::shared(Arc::clone(&format), weather_declared()),
                    "",
                    &[&raw[..cut], &raw[cut..]],
                );
                assert_eq!(bytes(&events), raw, "{table:?} {cut}");
                assert_eq!(reasoning(&events), "", "{table:?} {cut}");
                assert_eq!(
                    serde_json::from_str::<serde_json::Value>(&arguments_of(&events, 0)).unwrap()
                        ["city"],
                    expected,
                    "{table:?} {cut}"
                );
            }
        }
    }

    #[test]
    fn argument_literals_are_protected_before_the_function_name_arrives() {
        let args = r#"{"arguments":{"city":"◁think▷kept◁/think▷"}"#;
        let whole = format!(r#"{args},"name":"get_weather"}}"#);
        for (table, frame, end) in [
            (Table::Qwen3, "<tool_call>", "</tool_call>"),
            (Table::Json, "", ""),
        ] {
            for (object, complete) in [(whole.as_str(), true), (args, false)] {
                let raw = format!("{frame}{object}{}", if complete { end } else { "" });
                let format = Arc::new(table.format().with_reasoning_from(&Table::Kimi.format()));
                for at in raw.char_indices().map(|(i, _)| i).chain([raw.len()]) {
                    let events = drive(
                        &mut Engine::shared(Arc::clone(&format), weather_declared()),
                        "",
                        &[&raw[..at], &raw[at..]],
                    );
                    assert_eq!(reasoning(&events), "", "{table:?}, {at}");
                    assert_eq!(bytes(&events), raw);
                    if complete {
                        assert_eq!(
                            serde_json::from_str::<serde_json::Value>(&arguments_of(&events, 0))
                                .unwrap()["city"],
                            "◁think▷kept◁/think▷"
                        );
                    } else {
                        assert!(calls(&events).is_empty());
                    }
                }
            }
        }
    }

    #[test]
    fn a_marker_shared_with_the_calls_format_is_literal_inside_json_arguments() {
        let raw = r#"why</think><tool_call>{"name":"get_weather","arguments":{"city":"<think>still literal</think>"}}</tool_call>"#;
        let format = Arc::new(
            Table::Qwen3
                .format()
                .with_reasoning_from(&Table::DeepSeekR1.format()),
        );
        for cut in 0..=raw.len() {
            let out = drive(
                &mut Engine::shared(Arc::clone(&format), weather_declared()),
                "",
                &[&raw[..cut], &raw[cut..]],
            );
            assert_eq!(reasoning(&out), "why", "{cut}");
            assert_eq!(bytes(&out), raw, "{cut}");
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&arguments_of(&out, 0)).unwrap()["city"],
                "<think>still literal</think>"
            );
        }
    }

    #[test]
    fn an_unmatched_quote_in_prose_does_not_hide_a_thought() {
        let raw = "I can't \"quote◁think▷private◁/think▷after";
        let format = Table::Pythonic
            .format()
            .with_reasoning_from(&Table::Kimi.format());
        let out = drive(&mut Engine::new(format, weather_declared()), "", &[raw]);
        assert_eq!(reasoning(&out), "private");
        assert_eq!(bytes(&out), raw);
    }

    #[test]
    fn a_partial_call_marker_before_a_thought_keeps_its_position() {
        let raw = "before<tool_◁think▷private◁/think▷after";
        let pieces: Vec<_> = raw
            .char_indices()
            .map(|(i, c)| &raw[i..i + c.len_utf8()])
            .collect();
        let format = Table::Qwen3
            .format()
            .with_reasoning_from(&Table::Kimi.format());
        let out = drive(&mut Engine::new(format, weather_declared()), "", &pieces);
        assert_eq!(bytes(&out), raw);
        assert_eq!(reasoning(&out), "private");
    }

    #[test]
    fn different_tool_and_reasoning_markers_keep_their_own_meaning() {
        let raw = "◁think▷private◁/think▷answer<tool_call>{\"name\":\"get_weather\",\"arguments\":{}}</tool_call>";
        let format = Table::Qwen3
            .format()
            .with_reasoning_from(&Table::Kimi.format());
        let out = drive(&mut Engine::new(format, weather_declared()), "", &[raw]);
        assert_eq!(bytes(&out), raw);
        assert_eq!(reasoning(&out), "private");
        assert_eq!(content(&out), "answer");
        assert_eq!(calls(&out).len(), 1);
    }
}
