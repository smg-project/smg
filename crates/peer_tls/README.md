# smg-peer-tls

Mutual TLS between the parts of a deployment, where each side decides by its
own files which peers it talks to.

A peer passes when its certificate

1. chains to a trust root and is in date,
2. has a serial number that is not on the deny list,
3. has a serial number that is on the allow list, where one is set,

and carries exactly one URI name that the caller asked for: an exact name
(`spiffe://cluster/router`), every name with a start (`spiffe://cluster/*`),
or a pattern that reads the peer's model out of the name
(`spiffe://cluster/engine/{model}`). The first check that fails is the reason
of the refusal. No host name is checked.

The connections are TLS 1.3 only. No session is resumed and no ticket is
sent, so every connection proves its certificate again.

## The files

| File | Holds |
|---|---|
| certificate chain | this side's certificate first, then its intermediates (PEM) |
| private key | the key of that certificate (PEM) |
| trust roots | one file or several (PEM) |
| deny list, optional | serial numbers, one per line, lowercase hexadecimal; zeros at the front do not count |
| allow list, optional | the same form; an empty file admits nobody |

The files are read again when they change, by file events and by a read
every 5 seconds under them. The next handshake uses the new files. Each live
connection is checked against them too, and one whose peer no longer passes
is closed.

Files that stop reading leave the set in use for 10 seconds: a writer that
replaces the files one by one leaves, between two of its writes, a key that is
not its certificate's. Files that still do not read after that admit nobody,
and every live connection is closed, until they read again.

A certificate runs out of date with no file changed. So every live connection
is also checked once a minute. A peer that renews its certificate in time
holds a new one by then, which only a new handshake can show. So a connection
whose peer's certificate ran out of date is not closed at once. It is retired:
its owner gives it no new work where it can open another connection, and what
is in flight goes on. A retired connection still open 180 seconds later is
closed. A new handshake with a certificate out of date is refused, as before.

A side that takes a new certificate of its own retires the connections it
dialled with the old one in the same way, at the read of its files: the peer
would retire them when the old certificate runs out of date.

A directory in the form of a Kubernetes mounted volume is read as one set:
the link `..data` is followed once, and every file is then read from the
directory it named, so a key always belongs to its certificate. The same
holds for a volume that projects its files under directories.

## Use

```rust,no_run
use smg_peer_tls::{Names, PeerTlsFiles, PeerTrust};

# async fn dial(socket: tokio::net::TcpStream) -> Result<(), Box<dyn std::error::Error>> {
let trust = PeerTrust::load(PeerTlsFiles {
    cert_chain: "/run/tls/chain.pem".into(),
    private_key: "/run/tls/key.pem".into(),
    roots: vec!["/run/trust/roots.pem".into()],
    deny_list: Some("/run/trust/deny.txt".into()),
    allow_list: Some("/run/trust/allow.txt".into()),
})?;
let _watch = trust.watch();

let engines = Names::one_of(["spiffe://cluster/engine/{model}"])?;
let (stream, live) = trust.connector(engines, &[b"h2"])?.connect(socket).await?;
println!("serving {:?}", live.peer().model);
// `live.refused()` completes when the peer no longer passes: close then.
# drop(stream);
# Ok(())
# }
```

`PeerTrust::acceptor` is the same for the side that accepts.

## Features

- `post-quantum`: the configurations are built on aws-lc-rs and offer the
  hybrid key exchange `X25519MLKEM768` first, X25519 second. Without it they
  are built on ring and nothing new is linked.
- `test-util`: an authority that issues test certificates and the files of
  each side, for the tests of a crate that dials or accepts under the rules.
