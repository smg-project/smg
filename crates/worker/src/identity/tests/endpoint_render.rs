use super::*;

#[test]
fn rendered_forms_match_reference_and_presize_exact_capacity() {
    let cases = [
        (
            "http://user:pass@worker:8080/v1?token=secret#frag",
            "user:pass@worker:8080/v1?token=secret#frag",
            "http://user:pass@worker:8080/v1?token=secret#frag",
            "http://***@worker:8080/v1",
        ),
        (
            "https://@worker:443/v1/?x=1",
            "@worker:443/v1/?x=1",
            "https://@worker:443/v1/?x=1",
            "https://***@worker:443/v1/",
        ),
        (
            "grpc://[fd00::1]:9000/?x=1",
            "[fd00::1]:9000/?x=1",
            "grpc://[fd00::1]:9000/?x=1",
            "grpc://[fd00::1]:9000",
        ),
        (
            "grpcs://[::1]/#frag",
            "[::1]/#frag",
            "grpcs://[::1]/#frag",
            "grpcs://[::1]",
        ),
        (
            "tcp://10.0.0.5:31000//?x=1",
            "10.0.0.5:31000//?x=1",
            "tcp://10.0.0.5:31000//?x=1",
            "tcp://10.0.0.5:31000//",
        ),
        (
            "worker:8080?k=v",
            "worker:8080?k=v",
            "worker:8080?k=v",
            "worker:8080",
        ),
        ("worker#frag", "worker#frag", "worker#frag", "worker"),
        (
            "ipc:///tmp/w.sock",
            "/tmp/w.sock",
            "ipc:///tmp/w.sock",
            "ipc:///tmp/w.sock",
        ),
        (
            "http://255.255.255.255:65535",
            "255.255.255.255:65535",
            "http://255.255.255.255:65535",
            "http://255.255.255.255:65535",
        ),
        (
            "http://[ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff]:65535",
            "[ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff]:65535",
            "http://[ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff]:65535",
            "http://[ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff]:65535",
        ),
    ];

    for (input, exp_key, exp_render, exp_redacted) in cases {
        let ep = Endpoint::parse(input).expect(input);
        assert_eq!(ep.key().as_str(), exp_key, "{input}");
        assert_eq!(ep.render(), exp_render, "{input}");
        assert_eq!(ep.redacted(), exp_redacted, "{input}");
        assert_eq!(format!("{ep}"), exp_redacted, "{input}");
        assert_eq!(
            format!("{ep:?}"),
            format!("Endpoint({exp_redacted:?})"),
            "{input}"
        );
        assert_eq!(Endpoint::redacted_str(input), exp_redacted, "{input}");
        let ranked = format!("{input}@18446744073709551615");
        assert_eq!(
            Endpoint::redacted_str(&ranked),
            format!("{exp_redacted}@18446744073709551615"),
            "{ranked}"
        );
    }

    let full = Endpoint::parse("http://user:pass@worker:8080/v1?q=1").unwrap();
    assert_eq!(full.redacted().capacity(), 7 + 4 + 6 + 6 + 3);
    assert_eq!(full.render().capacity(), 7 + 10 + 6 + 6 + 7);
    assert_eq!(full.key().0.capacity(), 10 + 6 + 6 + 7);
    assert_eq!(
        Endpoint::redacted_str("http://user:pass@worker:8080/v1?q=1@7").capacity(),
        7 + 4 + 6 + 6 + 3 + 21
    );

    let ipc = Endpoint::parse("ipc:///tmp/w.sock").unwrap();
    assert_eq!(ipc.redacted().capacity(), 17);
    assert_eq!(ipc.render().capacity(), 17);
    assert_eq!(ipc.key().0.capacity(), 11);

    let v4 = Endpoint::parse("http://255.255.255.255:65535").unwrap();
    assert_eq!(v4.redacted().capacity(), 7 + 15 + 6);
    let v6 = Endpoint::parse("http://[ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff]:65535").unwrap();
    assert_eq!(v6.redacted().capacity(), 7 + 41 + 6);
    assert_eq!(
        Endpoint::redacted_str(
            "http://[ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff]:65535@18446744073709551615"
        )
        .capacity(),
        7 + 41 + 6 + 21
    );
}
