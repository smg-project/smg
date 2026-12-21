//! Plain: a table for templates with no thought, no calls and no marker; every byte of the output
//! is content.

use crate::format::{Emits, Format};

pub fn plain() -> Format {
    Format::new("plain").state("content", Emits::Content)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        engine::Engine,
        event::{Event, Text},
        testing::{content, drive},
        Declared,
    };

    fn run(prompt: &str, pieces: &[&str]) -> Vec<Event<'static>> {
        drive(
            &mut Engine::new(plain(), Declared::default()),
            prompt,
            pieces,
        )
    }

    #[test]
    fn the_output_is_the_content_byte_for_byte() {
        let output = "Janet sells 16 - 3 - 4 = <<16-3-4=9>>9 duck eggs a day.\n#### 18";
        let events = run("<|assistant|>\n", &[output]);
        assert_eq!(events[0], Event::Content(Text::uncounted(output)));
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 0, .. })
        ));
        assert_eq!(events.len(), 2);
    }

    #[test]
    fn another_formats_markers_are_text_here() {
        let output = "<think>a plan</think>Sure.<tool_call>{\"name\": \"f\"}</tool_call>";
        let events = run("", &[output]);
        assert_eq!(content(&events), output);
        assert!(events
            .iter()
            .all(|event| matches!(event, Event::Content(_) | Event::Finish { .. })));
    }

    #[test]
    fn every_chunking_says_the_same() {
        let output = "You're welcome! Let me know if there's anything else.";
        let whole = content(&run("", &[output]));
        for cut in 1..output.len() {
            let events = run("", &[&output[..cut], &output[cut..]]);
            assert_eq!(content(&events), whole, "cut at {cut}");
        }
        let by_char: Vec<String> = output.chars().map(String::from).collect();
        let pieces: Vec<&str> = by_char.iter().map(String::as_str).collect();
        assert_eq!(content(&run("", &pieces)), whole);
    }

    #[test]
    fn an_empty_output_is_no_content_and_a_stop() {
        let events = run("<|assistant|>\n", &[]);
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], Event::Finish { tool_calls: 0, .. }));
    }

    #[test]
    fn an_earlier_turn_in_the_prompt_moves_nothing() {
        let prompt = concat!(
            "<|user|>\nIs 97 prime?</s>\n<|assistant|>\nYes.</s>\n",
            "<|user|>\nAnd 91?</s>\n<|assistant|>\n"
        );
        let events = run(prompt, &["No: 7 × 13."]);
        assert_eq!(events[0], Event::Content(Text::uncounted("No: 7 × 13.")));
    }
}
