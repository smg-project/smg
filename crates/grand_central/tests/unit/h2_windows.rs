use std::time::Duration;

use tokio::{io::AsyncReadExt, net::TcpStream, time::timeout};

use crate::service::protocol::{
    HTTP2_CONNECTION_WINDOW, HTTP2_MAX_FRAME_SIZE, HTTP2_STREAM_WINDOW,
};

/// A client's preface: the 24 bytes every HTTP/2 connection opens with, then an empty SETTINGS.
pub(crate) const PREFACE: [u8; 33] = *b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n\0\0\0\x04\0\0\0\0\0";

/// The stream window, the connection window and the frame size both sides of the protocol set.
pub(crate) const SIZES: [u32; 3] = [
    HTTP2_STREAM_WINDOW,
    HTTP2_CONNECTION_WINDOW,
    HTTP2_MAX_FRAME_SIZE,
];

/// Reads `SIZES` off a peer's opening HTTP/2 frames: SETTINGS (type 4) for stream window (4) and
/// max frame size (5), and stream-zero WINDOW_UPDATE (type 8) added to the 65,535 initial window.
pub(crate) async fn announced(socket: &mut TcpStream, patience: Duration) -> [u32; 3] {
    let number = |bytes: &[u8]| {
        bytes
            .iter()
            .fold(0_u32, |read, byte| read << 8 | u32::from(*byte))
    };
    let opening = async {
        let mut sizes = [None; 3];
        while sizes.contains(&None) {
            let mut head = [0; 9];
            socket.read_exact(&mut head).await.expect("a frame's head");
            let mut payload = vec![0; number(&head[..3]) as usize];
            socket
                .read_exact(&mut payload)
                .await
                .expect("a frame's payload");
            match head[3..] {
                [4, flags, ..] if flags & 1 == 0 => {
                    for setting in payload.as_chunks::<6>().0 {
                        match number(&setting[..2]) {
                            4 => sizes[0] = Some(number(&setting[2..])),
                            5 => sizes[2] = Some(number(&setting[2..])),
                            _ => {}
                        }
                    }
                    sizes[0].get_or_insert(65_535);
                    sizes[2].get_or_insert(16_384);
                }
                [8, _, 0, 0, 0, 0] => sizes[1] = Some(65_535 + number(&payload)),
                _ => {}
            }
        }
        sizes.map(|size| size.expect("each is read"))
    };
    timeout(patience, opening)
        .await
        .expect("a peer's opening frames within the case's patience")
}
