//! The peer rule: the checks a peer's certificate chain passes, and what is
//! read from the certificate.
//!
//! A peer passes when all of these hold. The first that fails is the reason.
//!
//! 1. Its chain ends at one of the trust roots, for the use of its side of
//!    the connection, and every certificate of the chain is in date
//!    (`not_chained`, `not_in_date`).
//! 2. Its serial number is not on the deny list (`denied`).
//! 3. Where an allow list is set, its serial number is on it
//!    (`not_allowed`). An empty allow list admits nobody.
//! 4. Where names are set, its one URI name passes one of them
//!    (`wrong_name`).

use std::{collections::HashSet, fmt, path::Path, time::Duration};

use rustls::pki_types::{
    pem::PemObject, CertificateDer, SignatureVerificationAlgorithm, TrustAnchor, UnixTime,
};
use webpki::{anchor_from_trusted_cert, EndEntityCert, KeyUsage};

/// How far ahead of this reader's clock a certificate may start. A peer
/// whose certificate was issued a moment ago, by an issuer whose clock runs
/// a little ahead, is not refused for it.
pub const START_AHEAD_ALLOWANCE: Duration = Duration::from_secs(60);

/// The side of the connection the peer is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeerSide {
    /// The peer dialed: its certificate is checked for client use.
    Client,
    /// The peer was dialed: its certificate is checked for server use.
    Server,
}

/// Why a peer does not pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Refusal {
    /// The files of the rules do not read, so nobody is admitted.
    Unreadable,
    /// The chain does not end at a trust root, or is no chain at all.
    NotChained,
    /// A certificate of the chain has ended or has not started.
    NotInDate,
    /// The serial number is on the deny list.
    Denied,
    /// An allow list is set and the serial number is not on it.
    NotAllowed,
    /// The certificate's URI name is none of the names set, or it has no
    /// URI name, or more than one.
    WrongName,
}

impl Refusal {
    /// The reason as one word, for a log line, a metric label and an error.
    pub const fn code(self) -> &'static str {
        match self {
            Self::Unreadable => "unreadable",
            Self::NotChained => "not_chained",
            Self::NotInDate => "not_in_date",
            Self::Denied => "denied",
            Self::NotAllowed => "not_allowed",
            Self::WrongName => "wrong_name",
        }
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "the peer is refused: {}", self.code())
    }
}

impl std::error::Error for Refusal {}

/// A peer that passed, as its certificate names it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Peer {
    /// The serial number of its certificate, in lowercase hexadecimal,
    /// without the zero bytes at its front.
    pub serial: String,
    /// The URI name of its certificate, where it has exactly one.
    pub uri_name: Option<String>,
    /// The model its name holds, where the name passed a `{model}` pattern.
    pub model: Option<String>,
}

/// What the first three checks read from a certificate that passed them.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Facts {
    pub(crate) serial: String,
    pub(crate) uri_names: Vec<String>,
}

/// The trust roots and the two lists of one set of files.
pub(crate) struct Checks {
    anchors: Vec<TrustAnchor<'static>>,
    deny: HashSet<String>,
    allow: Option<HashSet<String>>,
}

impl Checks {
    /// The checks of these file contents. `Err` is why they do not read: a
    /// roots file with no certificate, or a line of a list that is no serial
    /// number. A list is never read in part: a line that a human wrote in
    /// another form would otherwise deny, or allow, nobody without a word.
    pub(crate) fn parse(
        roots: &[(&Path, &[u8])],
        deny: Option<(&Path, &[u8])>,
        allow: Option<(&Path, &[u8])>,
    ) -> Result<Self, String> {
        let mut anchors = Vec::new();
        for (path, pem) in roots {
            let before = anchors.len();
            for certificate in CertificateDer::pem_slice_iter(pem) {
                let certificate = certificate
                    .map_err(|e| format!("{}: not a PEM certificate: {e}", path.display()))?;
                let anchor = anchor_from_trusted_cert(&certificate)
                    .map_err(|e| format!("{}: not a trust root: {e}", path.display()))?;
                anchors.push(anchor.to_owned());
            }
            if anchors.len() == before {
                return Err(format!("{}: holds no certificate", path.display()));
            }
        }
        if anchors.is_empty() {
            return Err("no trust root is set".to_owned());
        }
        Ok(Self {
            anchors,
            deny: deny.map(serials).transpose()?.unwrap_or_default(),
            allow: allow.map(serials).transpose()?,
        })
    }

    /// The first three checks of the rule for a peer on `side` at `now`:
    /// the chain and its dates, the deny list, the allow list.
    pub(crate) fn check(
        &self,
        leaf: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        side: PeerSide,
        now: UnixTime,
        algorithms: &[&dyn SignatureVerificationAlgorithm],
    ) -> Result<Facts, Refusal> {
        let end = EndEntityCert::try_from(leaf).map_err(|_| Refusal::NotChained)?;
        let chained_at = |time: UnixTime| {
            let usage = match side {
                PeerSide::Client => KeyUsage::client_auth(),
                PeerSide::Server => KeyUsage::server_auth(),
            };
            end.verify_for_usage(
                algorithms,
                &self.anchors,
                intermediates,
                time,
                usage,
                None,
                None,
            )
            .map(drop)
        };
        // A certificate that has not started is asked again at the far end
        // of the allowance. The second ask checks the whole chain at that
        // time, so a chain that ends inside the allowance is refused too.
        let ahead = UnixTime::since_unix_epoch(Duration::from_secs(
            now.as_secs()
                .saturating_add(START_AHEAD_ALLOWANCE.as_secs()),
        ));
        chained_at(now)
            .or_else(|error| match error {
                webpki::Error::CertNotValidYet { .. } => chained_at(ahead),
                other => Err(other),
            })
            .map_err(|error| match error {
                webpki::Error::CertExpired { .. } | webpki::Error::CertNotValidYet { .. } => {
                    Refusal::NotInDate
                }
                _ => Refusal::NotChained,
            })?;

        let serial = shown_serial(end.serial());
        self.listed(&serial)?;
        Ok(Facts {
            serial,
            uri_names: end.valid_uri_names().map(str::to_owned).collect(),
        })
    }

    /// The second and third checks alone, the deny list and the allow
    /// list, of a certificate whose chain and dates are not asked here.
    pub(crate) fn lists(&self, leaf: &CertificateDer<'_>) -> Result<(), Refusal> {
        let end = EndEntityCert::try_from(leaf).map_err(|_| Refusal::NotChained)?;
        self.listed(&shown_serial(end.serial()))
    }

    fn listed(&self, serial: &str) -> Result<(), Refusal> {
        let number = without_leading_zeros(serial);
        if self.deny.contains(number) {
            return Err(Refusal::Denied);
        }
        if self
            .allow
            .as_ref()
            .is_some_and(|allow| !allow.contains(number))
        {
            return Err(Refusal::NotAllowed);
        }
        Ok(())
    }
}

/// The last moment `certificate` is in date, as the certificate says it.
/// `None` for one that does not read as a certificate, or whose dates do
/// not.
///
/// webpki reads a certificate's dates ahead of everything about its issuer,
/// and names the end it read when asked at a time past it. It hands out no
/// other reading of the dates. So the question is put at the end of time,
/// with no trust root and no algorithm: the answer is the dates' alone.
pub(crate) fn in_date_until(certificate: &CertificateDer<'_>) -> Option<UnixTime> {
    let end = EndEntityCert::try_from(certificate).ok()?;
    let end_of_time = UnixTime::since_unix_epoch(Duration::from_secs(u64::MAX));
    let asked = end.verify_for_usage(
        &[],
        &[],
        &[],
        end_of_time,
        KeyUsage::client_auth(),
        None,
        None,
    );
    match asked {
        Err(webpki::Error::CertExpired { not_after, .. }) => Some(not_after),
        _ => None,
    }
}

/// The serial numbers of a list file: one a line, in lowercase hexadecimal.
/// A line is kept as the number it writes ([`without_leading_zeros`]), so
/// it may hold any count of digits. An empty line is skipped.
fn serials((path, text): (&Path, &[u8])) -> Result<HashSet<String>, String> {
    let text =
        std::str::from_utf8(text).map_err(|_| format!("{}: not a text file", path.display()))?;
    let mut serials = HashSet::new();
    for (index, line) in text.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        let is_serial = line
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
        if !is_serial {
            return Err(format!(
                "{}: line {} is no serial number in lowercase hexadecimal",
                path.display(),
                index + 1
            ));
        }
        serials.insert(without_leading_zeros(line).to_owned());
    }
    Ok(serials)
}

/// The serial `bytes`, in lowercase hexadecimal of whole bytes, without
/// the zero bytes at its front: the form a peer's serial is shown in
/// ([`Peer::serial`]). A certificate holds a zero byte in front of a serial
/// whose first bit is set, and the tools that print a serial leave that
/// byte out.
pub(crate) fn shown_serial(mut bytes: &[u8]) -> String {
    while let [0, rest @ ..] = bytes {
        if rest.is_empty() {
            break;
        }
        bytes = rest;
    }
    hexadecimal(bytes)
}

/// `serial`, in hexadecimal, without the zeros at its front: the one form
/// a certificate's serial and a list's line are compared in, which is the
/// number itself. Some tools print a serial in whole bytes, and some as a
/// number, with no zero at its front: for one serial in sixteen the two
/// differ by a digit. A line names a certificate either way.
fn without_leading_zeros(serial: &str) -> &str {
    match serial.trim_start_matches('0') {
        "" if !serial.is_empty() => "0",
        number => number,
    }
}

/// `bytes` in lowercase hexadecimal.
fn hexadecimal(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        text.push(char::from(DIGITS[usize::from(byte >> 4)]));
        text.push(char::from(DIGITS[usize::from(byte & 0x0f)]));
    }
    text
}

#[cfg(test)]
#[path = "../tests/unit/rule/tests.rs"]
mod tests;
