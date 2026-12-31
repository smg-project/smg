//! Allocation pins for `Endpoint` rendering, redaction, and `Display` formatting.

#[path = "common/counting_alloc.rs"]
mod counting_alloc;

use std::fmt::Write as _;

use counting_alloc::calls_of;
use smg_worker::identity::endpoint::Endpoint;

const SAMPLES: &[&str] = &[
    "http://user:pass@worker-1.ns.svc:8080/v1?token=secret#frag",
    "https://tok@10.0.0.1:443/api/?x=1",
    "http://255.255.255.255:65535",
    "grpc://user:pass@[fd00::1]:9000/v1?q=1",
    "http://[ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff]:65535",
    "ipc:///tmp/worker.sock",
    "worker:8080",
];

#[test]
fn display_writes_zero_allocations_and_redacted_render_key_use_one_allocation() {
    let mut buf = String::with_capacity(256);
    for &input in SAMPLES {
        let ep = Endpoint::parse(input).expect(input);

        buf.clear();
        assert_eq!(
            calls_of(|| {
                write!(&mut buf, "{ep}").unwrap();
            }),
            0,
            "Display must not allocate for {input}"
        );
        assert_eq!(buf, ep.redacted(), "{input}");

        assert_eq!(
            calls_of(|| ep.redacted()),
            1,
            "redacted() must allocate once for {input}"
        );
        assert_eq!(
            calls_of(|| ep.render()),
            1,
            "render() must allocate once for {input}"
        );
        assert_eq!(
            calls_of(|| ep.key()),
            1,
            "key() must allocate once for {input}"
        );
    }
}

#[test]
fn redacted_str_adds_only_one_output_allocation_beyond_parsing() {
    for &input in SAMPLES {
        for ranked in [
            input.to_string(),
            format!("{input}@0"),
            format!("{input}@18446744073709551615"),
        ] {
            let parse_calls = calls_of(|| Endpoint::parse_with_rank(&ranked).unwrap());
            let total_calls = calls_of(|| Endpoint::redacted_str(&ranked));
            assert_eq!(
                total_calls,
                parse_calls + 1,
                "redacted_str must make exactly one output allocation for {ranked}"
            );
        }
    }
}
