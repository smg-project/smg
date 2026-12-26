use super::Cut;
use crate::{
    engine::{EncodeClasses, EncoderFacts},
    store::EncodeHandoff,
};

/// Each column holds one entry per worker of its list, in its order as lent.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EncodeColumns {
    facts: Box<[EncoderFacts]>,
    prefill_classes: Box<[u32]>,
    classes: EncodeClasses,
    prepared_input: bool,
}

impl EncodeColumns {
    pub(in crate::worker_host) fn new(
        facts: Box<[EncoderFacts]>,
        prefill_classes: Box<[u32]>,
        classes: EncodeClasses,
    ) -> Self {
        debug_assert!(
            classes.classes() == 0
                || (classes.encoders().len() == facts.len()
                    && classes
                        .encoders()
                        .iter()
                        .zip(facts.iter())
                        .all(|(&c, of)| c == of.class)
                    && classes.prefills() == &*prefill_classes),
            "EncodeColumns::new requires facts and prefill_classes from the same EncodeClasses"
        );
        let prepared_input = facts
            .iter()
            .any(|of| of.handoff == EncodeHandoff::PreparedInput);
        Self {
            facts,
            prefill_classes,
            classes,
            prepared_input,
        }
    }

    /// What the encode side reads of each encoder beside its record: its encode class, the form its
    /// registration states and whether it takes an item's references.
    #[must_use]
    pub fn facts(&self) -> &[EncoderFacts] {
        &self.facts
    }

    /// The encode class each prefill names: `0` for a prefill no encoder hands to.
    #[must_use]
    pub fn prefill_classes(&self) -> &[u32] {
        &self.prefill_classes
    }

    /// The generation's encode class derivation, holding the ascending encoder list per class.
    #[must_use]
    pub fn classes(&self) -> &EncodeClasses {
        &self.classes
    }

    /// Whether any encoder of the list states [`EncodeHandoff::PreparedInput`]
    /// ([`EncodeLists::prepared_input`](crate::engine::EncodeLists::prepared_input)).
    #[must_use]
    pub fn prepared_input(&self) -> bool {
        self.prepared_input
    }
}

impl Cut {
    pub(in crate::worker_host) fn encode_columns(
        &self,
        derive: impl FnOnce() -> EncodeColumns,
    ) -> &EncodeColumns {
        self.encode.get_or_init(|| Box::new(derive()))
    }
}
