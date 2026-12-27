use crate::{event::Events, input::Input};

/// One instance per generated choice; never shared. A rejected step emits nothing and leaves the
/// parser as it was; output bytes it cannot read come back as `Malformed` events, never as an
/// error.
pub trait Parser: Send {
    /// Feed one lifecycle step and append the resulting events to `out`.
    fn feed<'d>(&mut self, input: Input<'d>, out: &mut Events<'d>) -> Result<(), ParseError>;
}

/// Why a parser refused a step: the caller's order of steps, never the output's bytes.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ParseError {
    #[error("lifecycle misuse: {0}")]
    Lifecycle(String),
}
