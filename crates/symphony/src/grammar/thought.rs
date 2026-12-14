//! The marker pair that bounds a thought in the output or at the start of a turn.

use super::{Emits, Format};

impl Format {
    /// One pair must cover the parser's transitions, including recovery rows.
    /// Exits that end the output need no close. No other terminal may contain
    /// either marker, so the parser classifies each marker where it ends.
    pub fn thought_opener_and_close(&self) -> Option<(&str, &str)> {
        let (open, closes) = self.thought_markers(self.state_emitting(Emits::Reasoning)?)?;
        let &[close] = closes.as_slice() else {
            return None;
        };
        let turn_close = self.turn_close();
        for (on, marker) in self.terminal_texts().enumerate() {
            if marker != open
                && marker != close
                && (marker.contains(open) || marker.contains(close))
            {
                return None;
            }
            let ends_output = Some(on) == turn_close || self.stops(on);
            for from in 0..self.states() {
                let Some(to) = self.next_after_text(from, on, false) else {
                    continue;
                };
                let covered = match (self.emits(from), self.emits(to)) {
                    (Emits::Reasoning, Emits::Reasoning) => true,
                    (Emits::Reasoning, _) => marker == close || ends_output,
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

    /// The opener and preferred close if the model can start its turn with a thought.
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
    use crate::formats::Table;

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
            Table::MinimaxM3.format(),
            Table::DeepSeekV4_1.format(),
        ] {
            assert_eq!(table.thought_opener_and_close(), None, "{}", table.name());
        }
    }
}
