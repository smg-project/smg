//! A TCP relay in front of a store that can hold bytes, delay chunks, or drop a connection after
//! the store took a request and before its answer arrives.

#![allow(dead_code)]

use std::{
    io::{Read, Write},
    net::{Shutdown, TcpListener, TcpStream, ToSocketAddrs},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, PoisonError,
    },
    thread,
    time::Duration,
};

pub struct Relay {
    local: String,
    hold: Arc<AtomicBool>,
    delay_ms: Arc<AtomicU64>,
    cut_after: Arc<Mutex<Option<Vec<u8>>>>,
}

impl Relay {
    pub fn in_front_of(url: &str, default_port: u16) -> Result<(Relay, String), String> {
        let (before, host_port, after) = split_authority(url)?;
        let upstream = if host_port.contains(':') {
            host_port.to_string()
        } else {
            format!("{host_port}:{default_port}")
        };
        let upstream_addr = upstream
            .to_socket_addrs()
            .map_err(|e| format!("resolve {upstream}: {e}"))?
            .next()
            .ok_or_else(|| format!("{upstream} resolves to nothing"))?;
        let listener =
            TcpListener::bind("127.0.0.1:0").map_err(|e| format!("bind the relay: {e}"))?;
        let local = listener
            .local_addr()
            .map_err(|e| format!("the relay's address: {e}"))?
            .to_string();
        let hold = Arc::new(AtomicBool::new(false));
        let delay_ms = Arc::new(AtomicU64::new(0));
        let cut_after: Arc<Mutex<Option<Vec<u8>>>> = Arc::new(Mutex::new(None));
        let (hold_flag, delay, watched) = (hold.clone(), delay_ms.clone(), cut_after.clone());
        thread::spawn(move || {
            for client in listener.incoming() {
                let Ok(client) = client else { break };
                let Ok(server) = TcpStream::connect(upstream_addr) else {
                    break;
                };
                let (Ok(client_rx), Ok(server_rx)) = (client.try_clone(), server.try_clone())
                else {
                    break;
                };
                let cut = Arc::new(AtomicBool::new(false));
                let (h, d) = (hold_flag.clone(), delay.clone());
                let to_store = Direction::ToStore {
                    watched: watched.clone(),
                    arm: cut.clone(),
                };
                thread::spawn(move || pump(client_rx, server, h, d, to_store));
                let (h, d) = (hold_flag.clone(), delay.clone());
                thread::spawn(move || pump(server_rx, client, h, d, Direction::ToClient { cut }));
            }
        });
        let relayed_url = format!("{before}{local}{after}");
        Ok((
            Relay {
                local,
                hold,
                delay_ms,
                cut_after,
            },
            relayed_url,
        ))
    }

    pub fn addr(&self) -> &str {
        &self.local
    }

    pub fn hold(&self) {
        self.hold.store(true, Ordering::SeqCst);
    }

    pub fn release(&self) {
        self.hold.store(false, Ordering::SeqCst);
    }

    pub fn delay(&self, delay: Duration) {
        self.delay_ms.store(
            u64::try_from(delay.as_millis()).unwrap_or(u64::MAX),
            Ordering::SeqCst,
        );
    }

    pub fn cut_after(&self, command: &str) {
        *self
            .cut_after
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(command.as_bytes().to_vec());
    }
}

enum Direction {
    ToStore {
        watched: Arc<Mutex<Option<Vec<u8>>>>,
        arm: Arc<AtomicBool>,
    },
    /// Store to client: an armed cut drops the next chunk with the connection.
    ToClient { cut: Arc<AtomicBool> },
}

fn split_authority(url: &str) -> Result<(&str, &str, &str), String> {
    let scheme_end = url
        .find("://")
        .ok_or_else(|| format!("no scheme in the url {url}"))?
        + 3;
    let rest = &url[scheme_end..];
    let authority_end = rest.find(['/', '?']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    let host_start = authority.rfind('@').map_or(0, |i| i + 1);
    Ok((
        &url[..scheme_end + host_start],
        &authority[host_start..],
        &rest[authority_end..],
    ))
}

fn pump(
    mut from: TcpStream,
    mut to: TcpStream,
    hold: Arc<AtomicBool>,
    delay_ms: Arc<AtomicU64>,
    direction: Direction,
) {
    let mut chunk = [0u8; 65536];
    loop {
        let n = match from.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        match &direction {
            Direction::ToStore { watched, arm } => {
                let mut watched = watched.lock().unwrap_or_else(PoisonError::into_inner);
                if watched
                    .as_deref()
                    .is_some_and(|command| contains(&chunk[..n], command))
                {
                    *watched = None;
                    arm.store(true, Ordering::SeqCst);
                }
            }
            Direction::ToClient { cut } => {
                if cut.swap(false, Ordering::SeqCst) {
                    let _ = to.shutdown(Shutdown::Both);
                    let _ = from.shutdown(Shutdown::Both);
                    break;
                }
            }
        }
        while hold.load(Ordering::SeqCst) {
            thread::sleep(Duration::from_millis(20));
        }
        let delay = delay_ms.load(Ordering::SeqCst);
        if delay > 0 {
            thread::sleep(Duration::from_millis(delay));
        }
        if to.write_all(&chunk[..n]).is_err() {
            break;
        }
    }
    let _ = to.shutdown(Shutdown::Write);
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty()
        && haystack
            .windows(needle.len())
            .any(|window| window == needle)
}
