//! Prompt and output logprobs stay in the engine's layout without copying until client conversion.
//! TRT-LLM uses an empty list for absent logprobs where other wires omit the field.

use std::borrow::Cow;

use smg_grpc_client::{
    mlx_proto as mlx, sglang_proto as sglang, tokenspeed_proto as tokenspeed,
    trtllm_proto as trtllm, vllm_proto as vllm,
};

use super::ProtoStream;

impl ProtoStream {
    pub(crate) fn has_unverified_vllm_ranks(&self) -> bool {
        match self {
            Self::Vllm(stream) => !stream.has_ranked_output_logprobs(),
            Self::Reported(stream) => stream.inner.has_unverified_vllm_ranks(),
            Self::Tracked(stream) => stream.inner.has_unverified_vllm_ranks(),
            Self::DecodeSide(stream) => stream.inner.has_unverified_vllm_ranks(),
            Self::Ahead(stream) => stream.inner.has_unverified_vllm_ranks(),
            Self::Watched(stream) => stream
                .inner
                .as_ref()
                .is_some_and(Self::has_unverified_vllm_ranks),
            Self::Sglang(_)
            | Self::Trtllm(_)
            | Self::Mlx(_)
            | Self::TokenSpeed(_)
            | Self::Zmq(_)
            | Self::Fanout(_) => false,
        }
    }
}

/// [`Self::positions`] visits each scored position of a chunk or completion once, in order,
/// pairing the sampled token and its logprob with that position's ranked candidates.
#[derive(Clone, Copy, Debug)]
pub enum ProtoOutputLogProbs<'a> {
    Sglang(&'a sglang::OutputLogProbs),
    Vllm(&'a vllm::OutputLogProbs),
    Mlx(&'a mlx::OutputLogProbs),
    TokenSpeed(&'a tokenspeed::OutputLogProbs),
    /// One record per position, its candidates inside it.
    Trtllm(&'a [trtllm::TokenLogprob]),
}

#[derive(Clone, Copy, Debug)]
pub struct LogProbPosition<'a> {
    pub token_id: u32,
    pub logprob: f32,
    pub top_logprobs: TopLogProbsRef<'a>,
}

#[derive(Clone, Copy, Debug)]
pub enum TopLogProbsRef<'a> {
    /// Two columns, read as far as both reach.
    Columns {
        values: &'a [f32],
        token_ids: &'a [u32],
    },
    /// One record per candidate.
    Records(&'a [trtllm::TopLogprob]),
}

impl<'a> TopLogProbsRef<'a> {
    const NONE: Self = Self::Columns {
        values: &[],
        token_ids: &[],
    };

    /// The candidates in the engine's order, `(token id, logprob)`.
    pub fn iter(&self) -> TopLogProbsIter<'a> {
        match *self {
            Self::Columns { values, token_ids } => TopLogProbsIter::Columns {
                values: values.iter(),
                token_ids: token_ids.iter(),
            },
            Self::Records(records) => TopLogProbsIter::Records(records.iter()),
        }
    }

    pub fn len(&self) -> usize {
        match *self {
            Self::Columns { values, token_ids } => values.len().min(token_ids.len()),
            Self::Records(records) => records.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

pub enum TopLogProbsIter<'a> {
    Columns {
        values: std::slice::Iter<'a, f32>,
        token_ids: std::slice::Iter<'a, u32>,
    },
    Records(std::slice::Iter<'a, trtllm::TopLogprob>),
}

impl Iterator for TopLogProbsIter<'_> {
    type Item = (u32, f32);

    fn next(&mut self) -> Option<(u32, f32)> {
        match self {
            Self::Columns { values, token_ids } => Some((*token_ids.next()?, *values.next()?)),
            Self::Records(records) => records.next().map(|r| (r.token_id, r.logprob)),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = match self {
            Self::Columns { values, token_ids } => values.len().min(token_ids.len()),
            Self::Records(records) => records.len(),
        };
        (len, Some(len))
    }
}

macro_rules! columns {
    ($lp:expr, $index:expr) => {{
        let lp = $lp;
        let (&logprob, &token_id) = (lp.token_logprobs.get($index)?, lp.token_ids.get($index)?);
        Some(LogProbPosition {
            token_id,
            logprob,
            top_logprobs: lp
                .top_logprobs
                .get($index)
                .map_or(TopLogProbsRef::NONE, |row| TopLogProbsRef::Columns {
                    values: &row.values,
                    token_ids: &row.token_ids,
                }),
        })
    }};
}

impl<'a> ProtoOutputLogProbs<'a> {
    /// An empty list yields `None` for both stream chunks and complete answers.
    pub fn trtllm(records: &'a [trtllm::TokenLogprob]) -> Option<Self> {
        (!records.is_empty()).then_some(Self::Trtllm(records))
    }

    /// Counts records or stops at the shorter of the sampled ID and logprob columns.
    pub fn len(&self) -> usize {
        match *self {
            Self::Sglang(lp) => lp.token_logprobs.len().min(lp.token_ids.len()),
            Self::Vllm(lp) => lp.token_logprobs.len().min(lp.token_ids.len()),
            Self::Mlx(lp) => lp.token_logprobs.len().min(lp.token_ids.len()),
            Self::TokenSpeed(lp) => lp.token_logprobs.len().min(lp.token_ids.len()),
            Self::Trtllm(records) => records.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `None` past the end. A missing ranked row means no candidates.
    pub fn position(&self, index: usize) -> Option<LogProbPosition<'a>> {
        match *self {
            Self::Sglang(lp) => columns!(lp, index),
            Self::Vllm(lp) => columns!(lp, index),
            Self::Mlx(lp) => columns!(lp, index),
            Self::TokenSpeed(lp) => columns!(lp, index),
            Self::Trtllm(records) => records.get(index).map(|record| LogProbPosition {
                token_id: record.token_id,
                logprob: record.logprob,
                top_logprobs: TopLogProbsRef::Records(&record.top_logprobs),
            }),
        }
    }

    pub fn positions(&self) -> impl Iterator<Item = LogProbPosition<'a>> + 'a {
        let this = *self;
        (0..this.len()).filter_map(move |index| this.position(index))
    }
}

/// Borrow prompt logprobs from a complete answer or move them out if they must outlive it.
#[derive(Clone, Debug)]
pub enum ProtoInputLogProbs<'a> {
    Sglang(Cow<'a, sglang::InputLogProbs>),
    Vllm(Cow<'a, vllm::InputLogProbs>),
    /// One record per prompt position; the first position has no logprob.
    Trtllm(Cow<'a, [trtllm::TokenLogprob]>),
}

impl<'a> ProtoInputLogProbs<'a> {
    /// An empty prompt logprob list yields `None`.
    pub fn trtllm(records: Cow<'a, [trtllm::TokenLogprob]>) -> Option<Self> {
        (!records.is_empty()).then_some(Self::Trtllm(records))
    }
}
