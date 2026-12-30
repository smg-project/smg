use super::pairing::normalize;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum EncodeHandoff {
    #[default]
    None,
    Push,
    Rendezvous,
    PreparedInput,
}

/// A worker's end of an encode handoff.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct EncodeOffer {
    pub handoff: EncodeHandoff,
    pub producer: bool,
    pub consumer: bool,
    pub connector: Option<String>,
    pub references: bool,
    /// Only prepared input uses this host-defined text. Compare it whole, without parsing.
    /// A worker without a contract offers no end of a prepared-input handoff.
    pub contract: Option<String>,
}

impl EncodeOffer {
    /// The offer with its connector and contract trimmed, a blank one read as none.
    #[must_use]
    pub fn normalized(mut self) -> Self {
        normalize(&mut self.connector);
        normalize(&mut self.contract);
        self
    }
}
