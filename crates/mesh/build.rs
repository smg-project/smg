fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed=src/proto/gossip.proto");

    // Emit StreamEntry.data as bytes::Bytes so the sender can split values into zero-copy chunks
    // and the receiver keeps them without an extra copy.
    tonic_prost_build::configure()
        .build_server(true)
        .build_client(true)
        .bytes(".mesh.gossip.StreamEntry.data")
        .compile_protos(&["src/proto/gossip.proto"], &["src/proto"])?;

    Ok(())
}
