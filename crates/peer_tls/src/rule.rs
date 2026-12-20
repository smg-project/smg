//! A peer passes when all of these hold, and the first that fails is the reason: its chain ends at
//! a trust root for its side's use and is in date, its serial is not on the deny list, it is on the
//! allow list where one is set, and its one URI name passes one of the names set.

use std::{collections::HashSet, fmt, path::Path, time::Duration};

use rustls::pki_types::{
    pem::PemObject, CertificateDer, SignatureVerificationAlgorithm, TrustAnchor, UnixTime,
};
use webpki::{anchor_from_trusted_cert, EndEntityCert, KeyUsage};

/// How far ahead of this reader's clock a certificate may start: an issuer's clock may run a little
/// ahead.
pub const START_AHEAD_ALLOWANCE: Duration = Duration::from_secs(60);

/// The side the peer is on: `Client` dialed and is checked for client use, `Server` was dialed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeerSide {
    Client,
    Server,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Refusal {
    /// The files of the rules do not read, so nobody is admitted.
    Unreadable,
    NotChained,
    NotInDate,
    Denied,
    NotAllowed,
    /// The URI name is none of the names set, or the certificate has none, or more than one.
    WrongName,
}

impl Refusal {
    /// One word, for a log line, a metric label and an error.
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Peer {
    /// In lowercase hexadecimal, without the zero bytes at its front.
    pub serial: String,
    /// Set where the certificate has exactly one.
    pub uri_name: Option<String>,
    /// Set where the name passed a `{model}` pattern.
    pub model: Option<String>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Facts {
    pub(crate) serial: String,
    pub(crate) uri_names: Vec<String>,
}

pub(crate) struct Checks {
    anchors: Vec<TrustAnchor<'static>>,
    deny: HashSet<String>,
    allow: Option<HashSet<String>>,
}

impl Checks {
    /// `Err` is why the contents do not read. A list is never read in part: a line in another form
    /// would otherwise deny, or allow, nobody without a word.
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
        // A certificate that has not started is asked again at the far end of the allowance, with
        // its whole chain: one that ends inside the allowance is refused too.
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

    /// The two lists alone: the chain and the dates are not asked here.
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

/// The last moment `certificate` is in date; `None` for one that does not read. webpki hands out no
/// reading of the dates, but names the end it read when asked at a time past it, ahead of
/// everything about the issuer. So the question is put at the end of time, with no trust root.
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

/// One serial a line; an empty line is skipped.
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

/// Without the zero bytes at the front: a certificate holds one in front of a serial whose first
/// bit is set, and tools that print a serial leave it out.
pub(crate) fn shown_serial(mut bytes: &[u8]) -> String {
    while let [0, rest @ ..] = bytes {
        if rest.is_empty() {
            break;
        }
        bytes = rest;
    }
    hexadecimal(bytes)
}

/// The one form a certificate's serial and a list's line are compared in. Some tools print a serial
/// in whole bytes and some as a number: for one serial in sixteen the two differ by a digit.
fn without_leading_zeros(serial: &str) -> &str {
    match serial.trim_start_matches('0') {
        "" if !serial.is_empty() => "0",
        number => number,
    }
}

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
