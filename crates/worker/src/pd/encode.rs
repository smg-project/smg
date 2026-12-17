//! A worker's end of the encode handoff: what its runtime, labels and prepared-input capability
//! state of how an encoder's output reaches a prefill worker.
//!
//! - The form of the handoff is the runtime's ([`encode_handoff`]).
//! - Under a push, a worker states a role on an EC connector by three labels ([`ec_role`]).
//! - Under a prepared input, an encoder and a prefill worker each state a contract, the words
//!   the two must hold alike ([`prepared_contract`]).
//!
//! Each rule reads a worker's runtime, labels and type, not a worker object, so a host can
//! apply it to a registration that has no worker object yet.

use std::{collections::HashMap, fmt::Write as _};

use super::prepared_input::PreparedInputCapability;
use crate::worker::{RuntimeType, WorkerType};

/// The label that says whether a worker's engine moves an encoder's output
/// over an EC connector: `true` where it does.
const EC_TRANSFER_LABEL: &str = "supports_ec_transfer";

/// The label of the role a worker takes on its EC connector: `ec_producer`
/// for an encoder, `ec_consumer` for a prefill worker, or [`EC_BOTH`].
const EC_ROLE_LABEL: &str = "ec_role";

/// The label that names a worker's EC connector.
const EC_CONNECTOR_LABEL: &str = "ec_connector";

/// The [`EC_ROLE_LABEL`] value of a worker that takes both roles.
const EC_BOTH: &str = "ec_both";

/// How an encode worker's output reaches the prefill side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncodeHandoff {
    /// The encoder processes the media itself and transfers its output
    /// natively, and the prefill worker exports the prepared layout.
    PreparedInput,
    /// The host mints one bootstrap room per encode item and carries it in the prefill
    /// request; the prefill side pulls the embedding at the room.
    Rendezvous,
    /// The encoder answers first, with the transfer handles of its output,
    /// and pushes that output to the prefill worker over an EC connector.
    Push,
}

/// The encode handoff of `runtime`: `None` for a runtime that serves no
/// encode role beside a prefill and decode pair.
///
/// The match names every runtime, so a new runtime does not build until
/// its row is decided here.
pub const fn encode_handoff(runtime: RuntimeType) -> Option<EncodeHandoff> {
    match runtime {
        RuntimeType::Sglang => Some(EncodeHandoff::PreparedInput),
        RuntimeType::Vllm => Some(EncodeHandoff::Push),
        RuntimeType::TokenSpeed => Some(EncodeHandoff::Rendezvous),
        RuntimeType::Trtllm
        | RuntimeType::Mlx
        | RuntimeType::Generic
        | RuntimeType::External
        | RuntimeType::Unspecified => None,
    }
}

impl RuntimeType {
    /// Whether a decode worker of this runtime is held to its `supports_vision` label by a
    /// request that forwards an image to its decode. Only the runtime whose encoders push their
    /// output ([`EncodeHandoff::Push`]) is held; a decode of any other runtime takes such a
    /// request, whatever its label says.
    ///
    /// Read from this runtime's row of [`encode_handoff`], so this rule follows that row. A
    /// decode that states no runtime is held to no label by this rule; what a host says of it is
    /// the host's own word.
    pub const fn decode_held_to_vision(self) -> bool {
        matches!(encode_handoff(self), Some(EncodeHandoff::Push))
    }
}

/// Whether a worker under `labels` states `role` on an EC connector, where
/// `role` is `ec_producer` or `ec_consumer`. Three labels say so together:
/// `supports_ec_transfer` says `true`, `ec_role` names the role or
/// `ec_both`, and `ec_connector` names a connector. A worker that leaves
/// one out states neither role.
pub fn ec_role(labels: &HashMap<String, String>, role: &str) -> bool {
    let says = |name: &str| labels.get(name);
    says(EC_TRANSFER_LABEL).is_some_and(|value| value == "true")
        && says(EC_ROLE_LABEL).is_some_and(|value| value == role || value == EC_BOTH)
        && says(EC_CONNECTOR_LABEL).is_some_and(|value| !value.is_empty())
}

/// The contract a worker of type `kind` states under a prepared input, of the capability
/// `stated` that it carries: the four words the pair rule holds equal between an encoder and a
/// prefill worker, as one text. `None` for a capability that rule takes on neither side, and
/// for a worker that is neither an encoder nor a prefill worker.
///
/// Which capability the rule takes is [`PreparedInputCapability::serves`]'s answer, asked of
/// the worker against the other side stating the worker's own words. So an encoder and a
/// prefill worker of one runtime state one contract exactly where that rule finds the encoder
/// to serve the prefill worker.
///
/// Each word is written behind its length, so two workers state one text only where their four
/// words are the same, word for word.
pub fn prepared_contract(stated: &PreparedInputCapability, kind: WorkerType) -> Option<String> {
    let mut other = stated.clone();
    let taken = match kind {
        WorkerType::Encode => {
            "prefill".clone_into(&mut other.role);
            stated.serves(&other, "prefill")
        }
        WorkerType::Prefill => {
            "encoder".clone_into(&mut other.role);
            other.serves(stated, "prefill")
        }
        WorkerType::Regular | WorkerType::Decode => false,
    };
    taken.then(|| {
        let words = [
            &stated.model_revision,
            &stated.processor_contract,
            &stated.embedding_dtype,
            &stated.embedding_backend,
        ];
        let mut text = String::new();
        for word in words {
            // Writing to a `String` cannot fail.
            let _ = write!(text, "{}:{word};", word.len());
        }
        text
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pd::prepared_input::{LAYOUT, VERSION};

    /// Each runtime's row: three state a form, the other five none.
    #[test]
    fn a_runtime_states_its_form_of_the_encode_handoff() {
        use RuntimeType::{External, Generic, Mlx, Sglang, TokenSpeed, Trtllm, Unspecified, Vllm};
        let rows = [
            (Sglang, Some(EncodeHandoff::PreparedInput)),
            (Vllm, Some(EncodeHandoff::Push)),
            (TokenSpeed, Some(EncodeHandoff::Rendezvous)),
            (Trtllm, None),
            (Mlx, None),
            (Generic, None),
            (External, None),
            (Unspecified, None),
        ];
        for (runtime, form) in rows {
            assert_eq!(encode_handoff(runtime), form, "{runtime:?}");
        }
    }

    /// Only the runtime whose encoders push is held to its vision label. Each answer is pinned
    /// by name, so a row of `encode_handoff` that moves into or out of `Push` fails here.
    #[test]
    fn one_runtimes_decode_is_held_to_its_vision_label() {
        use RuntimeType::{External, Generic, Mlx, Sglang, TokenSpeed, Trtllm, Unspecified, Vllm};
        let rows = [
            (Sglang, false),
            (Vllm, true),
            (TokenSpeed, false),
            (Trtllm, false),
            (Mlx, false),
            (Generic, false),
            (External, false),
            (Unspecified, false),
        ];
        for (runtime, held) in rows {
            assert_eq!(runtime.decode_held_to_vision(), held, "{runtime:?}");
        }
    }

    /// The transfer label is read as written, a role label names its role or both, and an empty
    /// connector names none. Rows spell labels and roles as words, which pins the constants.
    #[test]
    fn a_worker_states_a_role_by_its_three_labels() {
        let rows = [
            (Some("true"), Some("ec_producer"), Some("c"), true, false),
            (Some("true"), Some("ec_consumer"), Some("c"), false, true),
            (Some("true"), Some("ec_both"), Some("c"), true, true),
            (Some("true"), Some("ec_producer"), Some(" "), true, false),
            (Some("true"), Some("ec_producer"), Some(""), false, false),
            (Some("true"), Some("ec_producer"), None, false, false),
            (Some("true"), Some("producer"), Some("c"), false, false),
            (Some("true"), None, Some("c"), false, false),
            (Some("True"), Some("ec_both"), Some("c"), false, false),
            (Some("false"), Some("ec_both"), Some("c"), false, false),
            (None, Some("ec_both"), Some("c"), false, false),
            (None, None, None, false, false),
        ];
        for (transfer, role, connector, produces, consumes) in rows {
            let said = [
                ("supports_ec_transfer", transfer),
                ("ec_role", role),
                ("ec_connector", connector),
            ];
            let labels: HashMap<String, String> = said
                .into_iter()
                .filter_map(|(name, value)| Some((name.to_owned(), value?.to_owned())))
                .collect();
            let read = (
                ec_role(&labels, "ec_producer"),
                ec_role(&labels, "ec_consumer"),
            );
            assert_eq!(read, (produces, consumes), "{said:?}");
        }
    }

    /// A capability the pair rule takes on the side `role` names.
    fn capability(role: &str) -> PreparedInputCapability {
        PreparedInputCapability {
            version: VERSION,
            role: role.into(),
            model_revision: "revision-a".into(),
            processor_contract: "processor-a".into(),
            layout_contract: LAYOUT.into(),
            embedding_dtype: "float16".into(),
            embedding_backend: "embeddings-a".into(),
            topology_contract: "single-host-tp1".into(),
            tp_size: 1,
            ..Default::default()
        }
    }

    /// Workers the pair rule takes state one text; other types, a capability naming another
    /// side, and one the rule takes on no side state none. A changed word, or a letter moved
    /// between words, changes the text.
    #[test]
    fn an_encoder_and_a_prefill_state_one_contract_where_the_rule_takes_them() {
        let text = "10:revision-a;11:processor-a;7:float16;12:embeddings-a;";
        let (encoder, prefill) = (capability("encoder"), capability("prefill"));
        let stated = prepared_contract(&encoder, WorkerType::Encode);
        assert_eq!(stated.as_deref(), Some(text));
        assert_eq!(prepared_contract(&prefill, WorkerType::Prefill), stated);

        for kind in [WorkerType::Regular, WorkerType::Decode] {
            assert_eq!(prepared_contract(&encoder, kind), None, "{kind:?}");
            assert_eq!(prepared_contract(&prefill, kind), None, "{kind:?}");
        }
        assert_eq!(prepared_contract(&prefill, WorkerType::Encode), None);
        assert_eq!(prepared_contract(&encoder, WorkerType::Prefill), None);
        let decode = capability("decode");
        assert_eq!(prepared_contract(&decode, WorkerType::Prefill), None);

        let later = PreparedInputCapability {
            version: VERSION + 1,
            ..encoder.clone()
        };
        assert_eq!(prepared_contract(&later, WorkerType::Encode), None);
        let laid = PreparedInputCapability {
            layout_contract: "another".into(),
            ..prefill.clone()
        };
        assert_eq!(prepared_contract(&laid, WorkerType::Prefill), None);

        let moved = PreparedInputCapability {
            embedding_backend: "embeddings-b".into(),
            ..encoder.clone()
        };
        let other = prepared_contract(&moved, WorkerType::Encode);
        assert_eq!(
            other.as_deref(),
            Some("10:revision-a;11:processor-a;7:float16;12:embeddings-b;")
        );
        let shifted = PreparedInputCapability {
            model_revision: "revision-ap".into(),
            processor_contract: "rocessor-a".into(),
            ..encoder
        };
        let run = prepared_contract(&shifted, WorkerType::Encode);
        assert_eq!(
            run.as_deref(),
            Some("11:revision-ap;10:rocessor-a;7:float16;12:embeddings-a;")
        );
    }
}
