use std::path::Path;

use rcgen::{SanType, SerialNumber};
use rustls::pki_types::{pem::PemObject, CertificateDer, UnixTime};
use serde::Deserialize;
use time::{Duration as Span, OffsetDateTime};

use super::*;
use crate::testing::{lines, Authority, ROUTER};

/// The cases of the rule, shared with the writer of the files: each gives
/// the three files, a peer's chain and side, a time, and the result.
const CASES: &str = include_str!("../../fixtures/trust-files.json");

#[derive(Deserialize)]
struct CaseFile {
    v: u32,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    files: CaseFiles,
    peer: CasePeer,
    time: u64,
    passes: bool,
    reason: Option<String>,
}

#[derive(Deserialize)]
struct CaseFiles {
    #[serde(rename = "roots.pem")]
    roots: String,
    #[serde(rename = "deny.txt")]
    deny: String,
    #[serde(rename = "allow.txt")]
    allow: String,
}

#[derive(Deserialize)]
struct CasePeer {
    #[serde(rename = "chain.pem")]
    chain: String,
    #[serde(rename = "use")]
    side: String,
}

fn chain_of(pem: &str) -> Vec<CertificateDer<'static>> {
    CertificateDer::pem_slice_iter(pem.as_bytes())
        .collect::<Result<_, _>>()
        .expect("certificates in PEM")
}

fn checks(roots: &str, deny: &str, allow: Option<&str>) -> Result<Checks, String> {
    Checks::parse(
        &[(Path::new("roots.pem"), roots.as_bytes())],
        Some((Path::new("deny.txt"), deny.as_bytes())),
        allow.map(|allow| (Path::new("allow.txt"), allow.as_bytes())),
    )
}

fn check_at(checks: &Checks, chain_pem: &str, side: PeerSide, time: u64) -> Result<Facts, Refusal> {
    let chain = chain_of(chain_pem);
    let (leaf, intermediates) = chain.split_first().expect("a certificate");
    checks.check(
        leaf,
        intermediates,
        side,
        UnixTime::since_unix_epoch(Duration::from_secs(time)),
        crate::provider().signature_verification_algorithms.all,
    )
}

fn now() -> u64 {
    UnixTime::now().as_secs()
}

#[test]
fn every_case_of_the_trust_files_gives_its_result_and_reason() {
    let file: CaseFile = serde_json::from_str(CASES).expect("the case file");
    assert_eq!(file.v, 1);
    assert_eq!(file.cases.len(), 10, "a case was added or removed");
    let mut sides = Vec::new();
    for case in file.cases {
        let checks = checks(&case.files.roots, &case.files.deny, Some(&case.files.allow))
            .expect("files that read");
        let side = match case.peer.side.as_str() {
            "client" => PeerSide::Client,
            "server" => PeerSide::Server,
            other => panic!("{}: an unknown side {other}", case.name),
        };
        let result = check_at(&checks, &case.peer.chain, side, case.time);
        assert_eq!(result.is_ok(), case.passes, "{}", case.name);
        assert_eq!(
            result.err().map(Refusal::code),
            case.reason.as_deref(),
            "{}",
            case.name
        );
        sides.push(side);
    }
    assert!(sides.contains(&PeerSide::Client) && sides.contains(&PeerSide::Server));
}

#[test]
fn a_peer_that_passes_is_read_by_its_serial_and_uri_names() {
    let authority = Authority::new();
    let router = authority.issue(ROUTER);
    let checks = checks(&authority.root_pem, "", None).expect("files that read");
    assert_eq!(
        check_at(&checks, &router.chain_pem, PeerSide::Client, now()),
        Ok(Facts {
            serial: router.serial.clone(),
            uri_names: vec![ROUTER.to_owned()],
        })
    );
    assert_eq!(router.serial.len(), 32);
}

#[test]
fn without_an_allow_list_every_chained_peer_passes_and_an_empty_one_admits_nobody() {
    let authority = Authority::new();
    let router = authority.issue(ROUTER);
    let open = checks(&authority.root_pem, "", None).expect("files that read");
    assert!(check_at(&open, &router.chain_pem, PeerSide::Client, now()).is_ok());

    let empty = checks(&authority.root_pem, "", Some("")).expect("files that read");
    assert_eq!(
        check_at(&empty, &router.chain_pem, PeerSide::Client, now()),
        Err(Refusal::NotAllowed)
    );

    let listed =
        checks(&authority.root_pem, "", Some(&lines(&[&router.serial]))).expect("files that read");
    assert!(check_at(&listed, &router.chain_pem, PeerSide::Client, now()).is_ok());
}

#[test]
fn the_deny_list_is_asked_before_the_allow_list() {
    let authority = Authority::new();
    let router = authority.issue(ROUTER);
    let serial = lines(&[&router.serial]);
    let both = checks(&authority.root_pem, &serial, Some(&serial)).expect("files that read");
    assert_eq!(
        check_at(&both, &router.chain_pem, PeerSide::Client, now()),
        Err(Refusal::Denied)
    );
}

#[test]
fn a_certificate_may_start_up_to_the_allowance_ahead() {
    let authority = Authority::new();
    let checks = checks(&authority.root_pem, "", None).expect("files that read");
    let starting_in = |seconds: i64| {
        authority.issue_with(|params| {
            params.not_before = OffsetDateTime::now_utc() + Span::seconds(seconds);
        })
    };
    let soon = starting_in(30);
    assert!(check_at(&checks, &soon.chain_pem, PeerSide::Client, now()).is_ok());
    let later = starting_in(600);
    assert_eq!(
        check_at(&checks, &later.chain_pem, PeerSide::Client, now()),
        Err(Refusal::NotInDate)
    );
    assert_eq!(START_AHEAD_ALLOWANCE, Duration::from_secs(60));
}

#[test]
fn a_certificate_that_has_ended_is_not_in_date() {
    let authority = Authority::new();
    let checks = checks(&authority.root_pem, "", None).expect("files that read");
    let ended = authority.issue_with(|params| {
        params.not_after = OffsetDateTime::now_utc() - Span::seconds(5);
    });
    assert_eq!(
        check_at(&checks, &ended.chain_pem, PeerSide::Client, now()),
        Err(Refusal::NotInDate)
    );
}

#[test]
fn a_chain_without_its_intermediate_or_under_another_root_is_not_chained() {
    let authority = Authority::new();
    let router = authority.issue(ROUTER);
    let checks = checks(&authority.root_pem, "", None).expect("files that read");

    let leaf_alone = chain_of(&router.chain_pem).remove(0);
    assert_eq!(
        checks.check(
            &leaf_alone,
            &[],
            PeerSide::Client,
            UnixTime::now(),
            crate::provider().signature_verification_algorithms.all,
        ),
        Err(Refusal::NotChained)
    );

    let stranger = Authority::new().issue(ROUTER);
    assert_eq!(
        check_at(&checks, &stranger.chain_pem, PeerSide::Client, now()),
        Err(Refusal::NotChained)
    );
}

/// A certificate may carry an extension this reader does not know, as long
/// as it is not marked critical: a critical one is the issuer's word that a
/// reader who does not know it must not go on.
#[test]
fn an_unknown_extension_passes_unless_it_is_marked_critical() {
    let authority = Authority::new();
    let checks = checks(&authority.root_pem, "", None).expect("files that read");
    let plain = authority.issue(ROUTER);
    assert!(check_at(&checks, &plain.chain_pem, PeerSide::Client, now()).is_ok());

    let critical = authority.issue_with(|params| {
        for extension in &mut params.custom_extensions {
            extension.set_criticality(true);
        }
    });
    assert_eq!(
        check_at(&checks, &critical.chain_pem, PeerSide::Client, now()),
        Err(Refusal::NotChained)
    );
}

/// A certificate holds a zero byte in front of a serial whose first bit is
/// set, and the tools that print a serial leave that byte out. Some leave
/// out a zero digit too. A line names the certificate by its number, with
/// the zeros at its front or without them.
#[test]
fn a_serial_is_listed_with_or_without_the_zeros_at_its_front() {
    let authority = Authority::new();
    let numbered = |serial: &[u8]| {
        authority.issue_with(|params| {
            params.subject_alt_names = vec![SanType::URI(ROUTER.try_into().expect("a name"))];
            params.serial_number = Some(SerialNumber::from_slice(serial));
        })
    };
    let first_bit_set = numbered(&[0x8a; 16]);
    let printed = "8a".repeat(16);
    assert_eq!(first_bit_set.serial, printed);
    let held = format!("00{printed}");
    let padded = format!("0000{printed}");
    for line in [&printed, &held, &padded] {
        let list = lines(&[line]);
        let deny = checks(&authority.root_pem, &list, None).expect("a list that reads");
        assert_eq!(
            check_at(&deny, &first_bit_set.chain_pem, PeerSide::Client, now()),
            Err(Refusal::Denied),
            "{line}"
        );
        let allow = checks(&authority.root_pem, "", Some(&list)).expect("a list that reads");
        let facts = check_at(&allow, &first_bit_set.chain_pem, PeerSide::Client, now())
            .unwrap_or_else(|refusal| panic!("{line}: {refusal}"));
        assert_eq!(facts.serial, printed, "{line}");
    }

    // A zero digit that is half of a byte is part of the serial.
    let small_first_byte = numbered(&[0x0a; 16]);
    let own = "0a".repeat(16);
    assert_eq!(small_first_byte.serial, own);
    let allow = checks(&authority.root_pem, "", Some(&lines(&[&own]))).expect("a list that reads");
    let facts = check_at(&allow, &small_first_byte.chain_pem, PeerSide::Client, now())
        .expect("a listed serial");
    assert_eq!(facts.serial, own);
    let other =
        checks(&authority.root_pem, &lines(&[&"a0".repeat(16)]), None).expect("a list that reads");
    assert!(check_at(&other, &small_first_byte.chain_pem, PeerSide::Client, now()).is_ok());

    // A tool that prints the serial as a number leaves that zero digit out,
    // and its line has an odd count of digits. It names the same
    // certificate, and so does a line with more zeros at its front.
    for line in [&own[1..], &format!("000{own}")] {
        let deny = checks(&authority.root_pem, &lines(&[line]), None).expect("a list that reads");
        assert_eq!(
            check_at(&deny, &small_first_byte.chain_pem, PeerSide::Client, now()),
            Err(Refusal::Denied),
            "{line}"
        );
    }
    // The serial zero is the line `0`, and any count of zeros.
    let zero = numbered(&[0x00]);
    for line in ["0", "00", "000"] {
        let deny = checks(&authority.root_pem, &lines(&[line]), None).expect("a list that reads");
        assert_eq!(
            check_at(&deny, &zero.chain_pem, PeerSide::Client, now()),
            Err(Refusal::Denied),
            "{line}"
        );
    }
}

#[test]
fn a_list_with_a_line_in_another_form_does_not_read() {
    let authority = Authority::new();
    for (list, line) in [
        ("4E4E4E4E4E4E4E4E4E4E4E4E00000001\n", 1),
        ("4e4e\n4e4e4e4e4e4e4e4e4e4e4e4e0000000 \n", 2),
        ("# the routers\n", 1),
        ("0x4e4e\n", 1),
    ] {
        let Err(denied) = checks(&authority.root_pem, list, None) else {
            panic!("{list:?} was read as a list");
        };
        assert_eq!(
            denied,
            format!("deny.txt: line {line} is no serial number in lowercase hexadecimal")
        );
        let allowed = checks(&authority.root_pem, "", Some(list))
            .err()
            .expect(list);
        assert!(allowed.starts_with("allow.txt: line "), "{allowed}");
    }
    assert!(checks(&authority.root_pem, "\n4e4e\r\n\n", None).is_ok());
}

#[test]
fn roots_that_hold_no_certificate_do_not_read() {
    assert_eq!(
        checks("", "", None).err().as_deref(),
        Some("roots.pem: holds no certificate")
    );
    assert_eq!(
        Checks::parse(&[], None, None).err().as_deref(),
        Some("no trust root is set")
    );
}

#[test]
fn each_reason_has_one_word() {
    let codes: Vec<_> = [
        Refusal::Unreadable,
        Refusal::NotChained,
        Refusal::NotInDate,
        Refusal::Denied,
        Refusal::NotAllowed,
        Refusal::WrongName,
    ]
    .map(Refusal::code)
    .into();
    assert_eq!(
        codes,
        [
            "unreadable",
            "not_chained",
            "not_in_date",
            "denied",
            "not_allowed",
            "wrong_name"
        ]
    );
    assert_eq!(Refusal::Denied.to_string(), "the peer is refused: denied");
}
