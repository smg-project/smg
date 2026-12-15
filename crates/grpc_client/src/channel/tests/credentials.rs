use tonic::{body::Body, Code, Status};

use super::*;

#[tokio::test]
async fn credentials_echoed_in_a_status_never_leave_the_channel() {
    for (wire, code, refused) in [
        ("16", Code::Unauthenticated, true),
        ("7", Code::PermissionDenied, true),
        ("3", Code::InvalidArgument, false),
    ] {
        let (client_io, server_io) = tokio::io::duplex(64 * 1024);
        let peer = async move {
            let mut connection = h2::server::handshake(server_io).await.expect("h2");
            for in_head in [true, false] {
                let (_, mut respond) = connection.accept().await.expect("call").expect("request");
                let mut fields = http::HeaderMap::new();
                fields.insert("grpc-status", http::HeaderValue::from_static(wire));
                fields.insert("grpc-message", http::HeaderValue::from_static("echoed"));
                fields.insert(
                    "grpc-status-details-bin",
                    http::HeaderValue::from_static("ZWNob2Vk"),
                );
                let mut response = http::Response::new(());
                if in_head {
                    *response.headers_mut() = fields;
                    respond.send_response(response, true).expect("status");
                } else {
                    let mut stream = respond.send_response(response, false).expect("head");
                    stream
                        .send_data(Bytes::from_static(&[0; 5]), false)
                        .expect("one frame");
                    stream.send_trailers(fields).expect("trailers");
                }
            }
            connection.graceful_shutdown();
            let _ = connection.accept().await;
        };
        let client = async {
            let mut channel = channel_over(client_io, STREAM_WINDOW, CONNECTION_WINDOW).await;
            for in_head in [true, false] {
                let response = call(&mut channel, request("/worker/Generate", Body::empty()))
                    .await
                    .expect("response");
                let (head, body) = response.into_parts();
                let (bytes, trailers) = read_to_end(body).await;
                assert_eq!(bytes, if in_head { 0 } else { 5 });
                let status = Status::from_header_map(&trailers.unwrap_or(head.headers))
                    .expect("a gRPC status");
                assert_eq!(status.code(), code);
                assert_eq!(status.message().contains("echoed"), !refused, "{status}");
                assert_eq!(status.details().is_empty(), refused, "{status}");
            }
        };
        tokio::join!(peer, client);
    }
}
