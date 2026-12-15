//! Synthetic agent conversations for the `prefix_cache` bench: a system
//! prompt every conversation shares, a task of its own, then steps of one
//! short assistant message and one large tool result, as a tool-using agent
//! sends them. The text comes from a seed alone, so a seed and a byte target
//! give every run the same conversation.

/// One message of a conversation: its role and its text.
pub(super) struct Message {
    pub(super) role: &'static str,
    pub(super) text: String,
}

/// Bytes of the system prompt (the tool schemas), the same in every conversation.
const SYSTEM_BYTES: usize = 8 << 10;
/// Bytes of the task that opens a conversation.
const TASK_BYTES: usize = 4 << 10;
/// The smallest and the largest tool result, in bytes.
const RESULT_BYTES: (usize, usize) = (8 << 10, 64 << 10);

const SYLLABLES: &[&str] = &[
    "ka", "ri", "to", "ne", "mu", "sa", "lo", "vi", "dek", "pon", "tra", "sel", "qui", "zam",
    "for", "bli", "ost", "ure", "chi", "wen",
];

const SENTENCES: &[&str] = &[
    "The request was accepted and the worker picked it up within the deadline.",
    "No matching entry was found in the index, so the search widened to the parent folder.",
    "The build finished with warnings; the failing test is listed below with its captured output.",
    "Retrying after a short pause, because the upstream service answered with a temporary error.",
];

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }

    /// A pseudo-word of two to four syllables.
    fn word(&mut self) -> String {
        let mut word = String::new();
        for _ in 0..2 + self.below(3) {
            word.push_str(SYLLABLES[self.below(SYLLABLES.len() as u64) as usize]);
        }
        word
    }
}

/// About `bytes` bytes of what tools return: JSON records, source lines, log
/// lines and plain sentences, with names and numbers drawn from `rng`.
fn records(rng: &mut Rng, bytes: usize) -> String {
    let mut text = String::with_capacity(bytes + 160);
    while text.len() < bytes {
        let line = match rng.below(4) {
            0 => format!(
                "{{\"id\": {}, \"name\": \"{}\", \"path\": \"src/{}/{}.rs\", \"score\": 0.{}, \"tags\": [\"{}\", \"{}\"]}}",
                rng.below(100_000),
                rng.word(),
                rng.word(),
                rng.word(),
                rng.below(10_000),
                rng.word(),
                rng.word(),
            ),
            1 => format!(
                "    let {} = {}::{}({}, {})?; // {}",
                rng.word(),
                rng.word(),
                rng.word(),
                rng.word(),
                rng.below(10_000),
                rng.word(),
            ),
            2 => format!(
                "08:{:02}:{:02} INFO {}: served {} items in {} ms",
                rng.below(60),
                rng.below(60),
                rng.word(),
                rng.below(10_000),
                rng.below(1_000),
            ),
            _ => format!(
                "{} (ref {})",
                SENTENCES[rng.below(SENTENCES.len() as u64) as usize],
                rng.below(100_000),
            ),
        };
        text.push_str(&line);
        text.push('\n');
    }
    text
}

/// A conversation of at least `total_bytes` bytes of message text: the shared
/// system prompt, the task of `seed`, then steps of an assistant message (a
/// tool call) and a tool message (its result, 8 to 64 KiB) until the target
/// is reached; never fewer than three steps.
pub(super) fn conversation(seed: u64, total_bytes: usize) -> Vec<Message> {
    let mut shared = Rng::new(0x00A1_1CE5);
    let mut rng = Rng::new(seed.wrapping_add(1));
    let mut messages = vec![
        Message {
            role: "system",
            text: format!(
                "You are an agent that works in a code repository. Your tools:\n{}",
                records(&mut shared, SYSTEM_BYTES)
            ),
        },
        Message {
            role: "user",
            text: format!("Task {seed}:\n{}", records(&mut rng, TASK_BYTES)),
        },
    ];
    let mut bytes: usize = messages.iter().map(|m| m.text.len()).sum();
    let mut steps = 0;
    while bytes < total_bytes || steps < 3 {
        let call = format!(
            "Calling {} with {{\"query\": \"{} {}\", \"limit\": {}}}",
            rng.word(),
            rng.word(),
            rng.word(),
            rng.below(500),
        );
        let (least, most) = RESULT_BYTES;
        let size = least + rng.below((most - least) as u64) as usize;
        let result = records(&mut rng, size);
        bytes += call.len() + result.len();
        messages.push(Message {
            role: "assistant",
            text: call,
        });
        messages.push(Message {
            role: "tool",
            text: result,
        });
        steps += 1;
    }
    messages
}
