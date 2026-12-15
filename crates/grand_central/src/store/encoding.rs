//! The engine derives [`EncodeClasses`](crate::engine::EncodeClasses) from offers
//! registered in [`WorkerFacts::encode`](super::WorkerFacts::encode).

use super::pairing::normalize;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum EncodeHandoff {
    /// No form is stated: the worker has no end of an encode handoff.
    #[default]
    None,
    /// The encoder pushes an encoded item to the prefill over a connector.
    Push,
    /// The encoder and the prefill meet at a rendezvous.
    Rendezvous,
    /// The encoder sends prepared input to a prefill with the same [`EncodeOffer::contract`].
    PreparedInput,
}

/// A worker's end of an encode handoff. The default states nothing.
/// Outside the crate, assign known fields on the default and match with `..`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct EncodeOffer {
    pub handoff: EncodeHandoff,
    /// The worker states the producer role: an encoder's, under a push.
    pub producer: bool,
    /// The worker states the consumer role: a prefill's, under a push.
    pub consumer: bool,
    /// The connector the role is stated on.
    pub connector: Option<String>,
    /// The worker, an encoder, processes an item's references itself.
    pub references: bool,
    /// Only prepared input uses this host-defined text. Compare it whole, without parsing.
    /// A worker without a contract offers no end of a prepared-input handoff.
    pub contract: Option<String>,
}

impl EncodeOffer {
    /// Connector and contract are free text. Once per write the store trims both
    /// and drops blank values with the pairing descriptor normalizer.
    #[must_use]
    pub fn normalized(mut self) -> Self {
        normalize(&mut self.connector);
        normalize(&mut self.contract);
        self
    }
}
