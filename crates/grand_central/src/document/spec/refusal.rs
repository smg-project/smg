//! How a spec answers a request that it refuses: the `refusal` block.
//!
//! Two places of an admission refuse a request, and each may write the
//! block: a rate limit, for a request over a budget, and the scheduler,
//! for a request that a full queue refuses or that waited its queue's
//! longest wait. The block states the answer's status and the headers
//! added to it. A place that writes none answers by its own status
//! ([`RefusalSpec::RATE_LIMIT_STATUS`], [`RefusalSpec::SCHEDULER_STATUS`])
//! and adds no header.
//!
//! The retry hint of a refusal is no part of the block: the engine counts
//! it at the refusal, and a block that names its header is refused.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::{MAX_KEY_BYTES, MAX_LABELS};

/// The `refusal` block of a rate limit or of a scheduler: the status of
/// the answer to a request that the place refuses, and the headers added
/// to that answer. The validator holds its shape.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct RefusalSpec {
    /// The answer's status: a client's error or a server's, from 400 to
    /// 599. Left out, it is the place's own: 429 for a rate limit, and
    /// 503 for a scheduler.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("minimum" = RefusalSpec::LEAST_STATUS, "maximum" = RefusalSpec::MOST_STATUS))]
    pub status: Option<u16>,
    /// The headers added to the answer, each a name and its text as
    /// written: none is counted from a budget. A name is a lowercase
    /// header name, and none that the answer's host writes itself: the
    /// retry hint, the headers of the answer's body, and those of its
    /// connection. A text is printable ASCII, with no space at its start
    /// or its end. At most 64 headers, whose names and texts together hold
    /// at most 8192 bytes. A name written twice is refused where the
    /// document is read, in whatever form it came.
    #[serde(
        default,
        deserialize_with = "super::keyed_once",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    #[schemars(extend(
        "maxProperties" = RefusalSpec::MOST_HEADERS,
        "additionalProperties" = {
            "type": "string",
            "pattern": RefusalSpec::HEADER_TEXT_PATTERN
        }
    ))]
    pub headers: BTreeMap<String, String>,
}

impl RefusalSpec {
    /// A header's text, as the schema states it: printable ASCII with no
    /// space at its start or its end. A text of no character and a space
    /// inside a text stand, as the validator takes them.
    const HEADER_TEXT_PATTERN: &'static str = "^([!-~]([ -~]*[!-~])?)?$";

    /// The least status a block states: the first of a client's errors.
    pub(crate) const LEAST_STATUS: u16 = 400;

    /// The most status a block states: the last of a server's errors.
    pub(crate) const MOST_STATUS: u16 = 599;

    /// The most headers a block states: as many as a spec states labels.
    pub(crate) const MOST_HEADERS: usize = MAX_LABELS;

    /// The most bytes the names and the texts of a block's headers hold
    /// together: as many as the longest header value a spec reads.
    pub(crate) const MOST_BYTES: usize = MAX_KEY_BYTES as usize;

    /// The status of a rate limit's refusal whose block states none: the
    /// caller sent too much.
    pub(crate) const RATE_LIMIT_STATUS: u16 = 429;

    /// The status of a scheduler's refusal whose block states none: the
    /// workers cannot take the request now.
    pub(crate) const SCHEDULER_STATUS: u16 = 503;

    /// The header names that no block states, because the answer's host
    /// writes each itself: the retry hint, which the engine counts at the
    /// refusal, the headers of the answer's own body, and those of its
    /// connection, which no answer carries past one hop.
    pub(crate) const KEPT_HEADERS: &'static [&'static str] = &[
        "retry-after",
        "content-length",
        "content-type",
        "content-encoding",
        "transfer-encoding",
        "connection",
        "keep-alive",
        "proxy-connection",
        "te",
        "trailer",
        "upgrade",
    ];

    /// The status the block answers by at a place whose own is `unstated`.
    pub(crate) fn status_or(&self, unstated: u16) -> u16 {
        self.status.unwrap_or(unstated)
    }
}
