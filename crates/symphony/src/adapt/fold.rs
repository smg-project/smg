use std::collections::BTreeMap;

use crate::event::{Event, FinishReason};

#[cfg(test)]
thread_local! {
    pub(super) static COMPARED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[derive(Clone, Debug, Default)]
pub(super) struct Folded {
    /// Content and malformed text, and the argument fragments of a call that never started, which
    /// cannot occur under the `Event` contract and join the content so that no byte is lost.
    pub content: String,
    pub reasoning: String,
    /// Whether the reasoning was over when the sequence ended: `ReasoningEnd` came, or content, a
    /// call or an orphan argument fragment followed the last reasoning text.
    pub reasoning_ended: bool,
    pub calls: Vec<Call>,
    pub finish: Option<Finish>,
}

#[derive(Clone, Debug)]
pub(super) struct Call {
    pub index: u32,
    pub id: String,
    pub name: String,
    pub arguments: String,
    pub ended: bool,
}

#[derive(Clone, Debug)]
pub(super) struct Finish {
    pub reason: FinishReason,
    pub tool_calls: u32,
}

pub(super) fn fold<'a, 'd: 'a>(events: impl IntoIterator<Item = &'a Event<'d>>) -> Folded {
    let mut folded = Folded::default();
    // The place of the first call of each index, among the calls that started at another place
    // than their index names: empty while the calls are numbered in the order they start.
    let mut apart = BTreeMap::new();
    for event in events {
        match event {
            Event::Content(text) | Event::Malformed { text, .. } => {
                folded.content.push_str(&text.text);
                if !text.text.trim().is_empty() {
                    folded.reasoning_ended = true;
                }
            }
            Event::Reasoning(text) => {
                folded.reasoning.push_str(&text.text);
                folded.reasoning_ended = false;
            }
            Event::ReasoningEnd => folded.reasoning_ended = true,
            Event::ToolCallStart {
                index, id, name, ..
            } => {
                folded.reasoning_ended = true;
                let place = folded.calls.len();
                if usize::try_from(*index).ok() != Some(place) {
                    apart.entry(*index).or_insert(place);
                }
                folded.calls.push(Call {
                    index: *index,
                    id: id.clone(),
                    name: name.clone(),
                    arguments: String::new(),
                    ended: false,
                });
            }
            Event::ToolCallArguments { index, json, .. } => {
                match first_call(&mut folded.calls, &apart, *index) {
                    Some(call) => call.arguments.push_str(json),
                    None => {
                        folded.content.push_str(json);
                        if !json.trim().is_empty() {
                            folded.reasoning_ended = true;
                        }
                    }
                }
            }
            Event::ToolCallEnd { index, .. } => {
                if let Some(call) = first_call(&mut folded.calls, &apart, *index) {
                    call.ended = true;
                }
            }
            Event::Finish {
                reason, tool_calls, ..
            } => {
                folded.finish = Some(Finish {
                    reason: reason.clone(),
                    tool_calls: *tool_calls,
                });
            }
            Event::ReasoningStart | Event::Dropped { .. } => {}
        }
    }
    folded
}

fn first_call<'c>(
    calls: &'c mut [Call],
    apart: &BTreeMap<u32, usize>,
    index: u32,
) -> Option<&'c mut Call> {
    let named = usize::try_from(index).ok().filter(|&place| {
        calls.get(place).is_some_and(|call| {
            #[cfg(test)]
            COMPARED.with(|compared| compared.set(compared.get() + 1));
            call.index == index
        })
    });
    let place = match apart.get(&index) {
        Some(&kept) if named.is_none_or(|named| kept < named) => kept,
        _ => named?,
    };
    calls.get_mut(place)
}
