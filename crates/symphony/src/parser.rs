use crate::{event::Events, input::Input};

/// One instance per generated choice; never shared. A rejected step emits nothing and leaves the
/// parser as it was; output bytes it cannot read come back as `Malformed` events, never as an
/// error.
pub trait Parser: Send {
    fn feed<'d>(&mut self, input: Input<'d>, out: &mut Events<'d>) -> Result<(), ParseError>;
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ParseError {
    #[error("lifecycle misuse: {0}")]
    Lifecycle(String),
}
