//! One fold of a whole event sequence, shared by the three adapters' whole-response shapes: the
//! content, the reasoning, the calls in the order they started, and the finish. What each event
//! means for a whole response is decided here once; each adapter renders the fold in its API's
//! shape.

use std::collections::BTreeMap;

use crate::event::{Event, FinishReason};

#[cfg(test)]
thread_local! {
    /// The calls whose index was compared to find the call of an argument fragment or of an end,
    /// in the fold and in the Responses stream, for a test to count.
    pub(super) static COMPARED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// What a whole event sequence said.
#[derive(Clone, Debug, Default)]
pub(super) struct Folded {
    /// Every content and malformed text in order, and the argument fragments of a call that never
    /// started, which cannot occur under the `Event` contract and join the content so that no byte
    /// is lost.
    pub content: String,
    /// Every reasoning text in order.
    pub reasoning: String,
    /// Whether the reasoning was over when the sequence ended: `ReasoningEnd` came, or content, a
    /// call or an orphan argument fragment followed the last reasoning text.
    pub reasoning_ended: bool,
    /// The calls in the order they started.
    pub calls: Vec<Call>,
    /// The `Finish` event's reason and tool-call count, when the sequence has one.
    pub finish: Option<Finish>,
}

/// One started call and what its events said.
#[derive(Clone, Debug)]
pub(super) struct Call {
    pub index: u32,
    pub id: String,
    pub name: String,
    /// Its argument fragments joined.
    pub arguments: String,
    /// Whether `ToolCallEnd` came for it.
    pub ended: bool,
}

/// The `Finish` event.
#[derive(Clone, Debug)]
pub(super) struct Finish {
    pub reason: FinishReason,
    pub tool_calls: u32,
}

/// The fold of `events`.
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

/// The first call of `index` in `calls`: the call at the place the index names where it has
/// that index, or the call at the place `apart` keeps for the index, whichever stands first.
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
