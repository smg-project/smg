use super::{CallSyntax, Emits, Format};

impl Format {
    /// Every reasoning transition must be known when its marker ends. A turn
    /// end or stop token spelled in decoded text can still precede more text.
    pub fn thought_opener_and_close(&self) -> Option<(&str, &str)> {
        // A start row can open a thought on plain text. A failed header
        // returns its bytes to the scanner, possibly as late as EOF.
        if self
            .start()
            .is_some_and(|state| self.emits(state) == Emits::Reasoning)
            || matches!(self.call_syntax(), Some(CallSyntax::Shaped(shape)) if !shape.header.0.is_empty())
        {
            return None;
        }
        let (open, closes) = self.thought_markers(self.state_emitting(Emits::Reasoning)?)?;
        let &[close] = closes.as_slice() else {
            return None;
        };
        for (on, marker) in self.terminal_texts().enumerate() {
            if (marker != open && marker.contains(open))
                || (marker != close && marker.contains(close))
            {
                return None;
            }
            for from in 0..self.states() {
                let Some(to) = self.next_after_text(from, on, false) else {
                    continue;
                };
                let covered = match (self.emits(from), self.emits(to)) {
                    (Emits::Reasoning, Emits::Reasoning) => true,
                    (Emits::Reasoning, _) => {
                        marker == close
                            || (self.is_call_state(to) && !self.ends_inside_another(marker))
                    }
                    (_, Emits::Reasoning) => marker == open,
                    _ => true,
                };
                if !covered {
                    return None;
                }
            }
        }
        Some((open, close))
    }

    fn ends_inside_another(&self, marker: &str) -> bool {
        self.terminal_texts().any(|other| {
            other
                .match_indices(marker)
                .any(|(at, _)| at + marker.len() < other.len())
        })
    }

    /// The markers that end a thought: its close, and the opening of a call.
    pub fn thought_ends(&self) -> impl Iterator<Item = &str> {
        self.terminal_texts()
            .enumerate()
            .filter_map(|(on, marker)| {
                (0..self.states())
                    .any(|from| {
                        self.emits(from) == Emits::Reasoning
                            && self
                                .next_after_text(from, on, false)
                                .is_some_and(|to| self.emits(to) != Emits::Reasoning)
                    })
                    .then_some(marker)
            })
    }

    pub(super) fn thought_from_the_turn_start(&self) -> Option<(&str, &str)> {
        let reasoning = self.state_emitting(Emits::Reasoning)?;
        let opens_from_start = self
            .transitions()
            .any(|(source, _, target)| source == 0 && target == reasoning);
        let (open, closes) = opens_from_start
            .then(|| self.thought_markers(reasoning))
            .flatten()?;
        Some((open, *closes.first()?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        formats::Table,
        shape::{intern, Arguments, Atom, CallShape, Class, Dialect, NameSource, Pattern, Slot},
    };

    #[test]
    fn the_parser_must_decide_each_transition_at_the_end_of_its_marker() {
        let thought = |close| {
            Format::new("thought")
                .terminal("open", "<think>")
                .terminal("close", close)
                .state("content", Emits::Content)
                .state("reasoning", Emits::Reasoning)
                .transition("content", "open", "reasoning")
                .transition("reasoning", "close", "content")
        };
        let pair = Some(("<think>", "</think>"));
        let plain = thought("</think>");
        let alternate =
            plain
                .clone()
                .terminal("end", "?")
                .transition("reasoning", "end", "content");
        let shaped = |header, name| {
            let shape = CallShape {
                header,
                name,
                arguments: Arguments::Json(Dialect::default()),
                trailer: Pattern::default(),
                word: Class::any(),
                hold_cap: 64,
            };
            plain
                .clone()
                .terminal("call", "<c>")
                .terminal("done", "</c>")
                .state("arguments", Emits::Arguments)
                .transition("content", "call", "arguments")
                .transition("arguments", "done", "content")
                .calls(CallSyntax::Shaped(intern(shape)))
        };
        let name = Atom::Run {
            class: Class::new([('!', '!')], true),
            min: 1,
            max: None,
            greedy: true,
            capture: Some(Slot::Name),
        };
        let header = Pattern([name, Atom::Lit("!".into())].into());
        for (table, expected) in [
            (plain.clone(), pair),
            (
                alternate.clone().transition("content", "end", "content"),
                None,
            ),
            (alternate.stop_tokens(["?"]), None),
            (plain.clone().starts_in("reasoning"), None),
            (thought("<think>!"), None),
            (shaped(header, NameSource::Header), None),
            (
                shaped(Pattern::default(), NameSource::Literal("f".into())),
                pair,
            ),
        ] {
            table.validate().expect("valid parser table");
            assert_eq!(table.thought_opener_and_close(), expected, "{table:?}");
        }
    }

    #[test]
    fn a_single_pair_must_cover_every_way_into_and_out_of_a_thought() {
        let qwen = Table::Qwen3Tagged.format();
        let pair = Some(("<think>", "</think>"));
        assert_eq!(qwen.thought_opener_and_close(), pair);
        for table in [
            qwen.clone()
                .transition("content", "call_close", "reasoning"),
            qwen.clone().terminal("answer_open", "<think>A").transition(
                "content",
                "answer_open",
                "content",
            ),
            qwen.clone()
                .terminal("spaced_close", "</think>\n")
                .transition("reasoning", "spaced_close", "reasoning"),
            qwen.recovery_transition("reasoning", "call_close", "content"),
            Table::Json.format(),
            Table::KimiK2.format(),
            Table::Ripple
                .format()
                .terminal("spaced_call", "\n<tool_call>\n")
                .transition("calls", "spaced_call", "calls"),
        ] {
            assert_eq!(table.thought_opener_and_close(), None, "{}", table.name());
        }
    }

    #[test]
    fn a_call_may_end_a_thought_without_its_close() {
        let think = ("<think>", "</think>");
        for (table, pair) in [
            (Table::DeepSeekV3_1, think),
            (Table::DeepSeekV3_2, think),
            (Table::DeepSeekV4, think),
            (Table::DeepSeekV4_1, think),
            (Table::Dots3, think),
            (Table::Gemma4, ("<|channel>thought\n", "<channel|>")),
            (Table::MiniCpm5, think),
            (Table::MinimaxM2, think),
            (Table::MinimaxM3, ("<mm:think>", "</mm:think>")),
            (Table::Ripple, think),
            (Table::Step5, think),
            (Table::Steptml, think),
        ] {
            let table = table.format();
            assert_eq!(
                table.thought_opener_and_close(),
                Some(pair),
                "{}",
                table.name()
            );
        }
    }
}
