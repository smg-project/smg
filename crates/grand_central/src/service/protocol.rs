//! What both sides of the controller's protocol write by hand over the
//! generated contract ([`proto`](super::proto)). That module is the contract
//! as the build script writes it. This one holds the words a controller and
//! its caller must hold alike: the versions a build speaks and the metadata
//! entry a caller states its name in, the ranges of a `Decide` frame
//! (`frame_ranges`) and the reading of a worker's row (`told_rows`).

// The protocol's two sides read these two files, and nothing else does: a
// build that names `protocol` and neither side holds neither.
#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) mod frame_ranges;
#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) mod told_rows;

/// The newest protocol version this build speaks: the top of the range its
/// `Hello` offers and its `Leader` answers, and the newest its `Welcome`
/// picks (design 5.2). A change a peer must know its controller reads
/// raises it, and every other additive change within the package keeps
/// it. The rule binds from the first shipped release that carries the
/// contract, as the contract's header says. Version 2 is the first whose
/// frames state a request's hard demands (`DecideRequest.demands`).
pub const PROTOCOL_VERSION: u32 = 2;

/// The oldest protocol version this build speaks, the bottom of the same
/// two ranges: a controller speaks its own version and the one before it,
/// and upgrades first.
pub const PROTOCOL_FLOOR: u32 = PROTOCOL_VERSION - 1;

/// The metadata entry a caller states its name in, on a listener that takes
/// identities as told.
pub const PRINCIPAL_ENTRY: &str = "x-smg-principal";
