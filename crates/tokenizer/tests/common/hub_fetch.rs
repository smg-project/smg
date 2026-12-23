//! The tokenizer crate's tests and the gateway's `routers::grpc::tokenizer_cache` carry the same
//! file.

use std::{
    fs,
    path::Path,
    sync::{Mutex, MutexGuard},
    time::Duration,
};

/// Tries at a GET the hub rate-limits (HTTP 429) before [`fetch`] gives back the 429 answer.
pub const RATE_LIMITED_TRIES: u32 = 6;
/// The hub's rate-limit window (`w=300`): the longest wait between two tries.
pub const RATE_LIMIT_WINDOW: Duration = Duration::from_secs(300);
/// Retries of a GET that broke below HTTP: no connection, a timeout, or the request or body cut
/// short.
pub const TRANSPORT_ERROR_RETRIES: u32 = 6;
/// The wait before the first retry, doubled each time up to [`TRANSPORT_ERROR_LONGEST_WAIT`] (1, 2,
/// 4, 8, 8, 8 s: 31 seconds in all).
pub const TRANSPORT_ERROR_WAIT: Duration = Duration::from_secs(1);
/// The longest wait before a GET that broke below HTTP is sent again.
pub const TRANSPORT_ERROR_LONGEST_WAIT: Duration = Duration::from_secs(8);

/// Tests run in parallel and share the cache directory: one download at a time.
static DOWNLOAD_LOCK: Mutex<()> = Mutex::new(());

/// The download lock, taken back from a test that panicked while holding it: the lock guards
/// no state, and an unfinished download left no file behind ([`cached_download`]).
pub fn download_lock() -> MutexGuard<'static, ()> {
    DOWNLOAD_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The hub's answer to a GET, read whole: its status and its body.
#[derive(Debug)]
pub struct Answer {
    pub status: reqwest::StatusCode,
    pub body: Vec<u8>,
}

enum Attempt {
    Limited(reqwest::header::HeaderMap),
    Answered(Answer),
}

fn attempt(client: &reqwest::blocking::Client, url: &str) -> reqwest::Result<Attempt> {
    let response = client.get(url).send()?;
    let status = response.status();
    if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
        return Ok(Attempt::Limited(response.headers().clone()));
    }
    let body = response.bytes()?.into();
    Ok(Attempt::Answered(Answer { status, body }))
}

fn is_transport_error(error: &reqwest::Error) -> bool {
    error.is_connect()
        || error.is_timeout()
        || error.is_request()
        || error.is_body()
        || error.is_decode()
}

/// Whether the hub answered the GET and the body broke under the read, as opposed to no answer at
/// all (no connection, a timeout, the request cut short).
pub fn answered(error: &reqwest::Error) -> bool {
    error.is_decode() || error.is_body()
}

/// GETs `url` and reads the answer whole, waiting out rate limits and retrying transport errors;
/// after the last rate-limited try the answer is the 429.
#[expect(
    clippy::print_stdout,
    reason = "test helper — a GET sent again is said in the log"
)]
pub fn fetch(client: &reqwest::blocking::Client, url: &str) -> reqwest::Result<Answer> {
    let mut limited = 0;
    let mut broken = 0;
    let mut wait = TRANSPORT_ERROR_WAIT;
    let mut answered_error: Option<reqwest::Error> = None;
    loop {
        match attempt(client, url) {
            Ok(Attempt::Answered(answer)) => return Ok(answer),
            Ok(Attempt::Limited(headers)) => {
                limited += 1;
                if limited == RATE_LIMITED_TRIES {
                    return Ok(Answer {
                        status: reqwest::StatusCode::TOO_MANY_REQUESTS,
                        body: Vec::new(),
                    });
                }
                std::thread::sleep(rate_limit_wait(&headers));
            }
            Err(error) if is_transport_error(&error) && broken < TRANSPORT_ERROR_RETRIES => {
                broken += 1;
                println!(
                    "GET {url}: {error}; sent again in {wait:?} ({broken} of {TRANSPORT_ERROR_RETRIES})"
                );
                if answered_error.is_none() && answered(&error) {
                    answered_error = Some(error);
                }
                std::thread::sleep(wait);
                wait = (wait * 2).min(TRANSPORT_ERROR_LONGEST_WAIT);
            }
            Err(error) => return Err(answered_error.unwrap_or(error)),
        }
    }
}

/// `t=` is whole seconds and a try at the boundary is limited again with `t=0`, hence the plus one.
pub fn rate_limit_wait(headers: &reqwest::header::HeaderMap) -> Duration {
    let seconds = |value: &reqwest::header::HeaderValue| -> Option<u64> {
        value.to_str().ok()?.trim().parse().ok()
    };
    let retry_after = headers.get(reqwest::header::RETRY_AFTER).and_then(seconds);
    let window_left = headers
        .get("ratelimit")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| {
            value
                .split(';')
                .map(str::trim)
                .find_map(|part| part.strip_prefix("t="))
                .and_then(|left| left.parse::<u64>().ok())
                .map(|left| left + 1)
        });
    Duration::from_secs(retry_after.or(window_left).unwrap_or(10)).min(RATE_LIMIT_WINDOW)
}

/// Downloads `url` to `path` unless the file is there, panicking on a failure or fewer than
/// `min_bytes`; a failed download leaves no file at `path`.
#[expect(clippy::panic, reason = "test helper — loud failures are intentional")]
pub fn cached_download(
    client: &reqwest::blocking::Client,
    url: &str,
    path: &Path,
    min_bytes: usize,
) {
    cached_download_if_answered(client, url, path, min_bytes)
        .unwrap_or_else(|error| panic!("GET {url}: {error}"));
}

/// [`cached_download`], handing back the error when the hub gave no answer ([`answered`]).
#[expect(
    clippy::panic,
    clippy::print_stdout,
    reason = "test helper — diagnostics and loud failures are intentional"
)]
pub fn cached_download_if_answered(
    client: &reqwest::blocking::Client,
    url: &str,
    path: &Path,
    min_bytes: usize,
) -> reqwest::Result<()> {
    let _guard = download_lock();
    if path.is_file() {
        return Ok(());
    }
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)
            .unwrap_or_else(|error| panic!("cannot create {}: {error}", dir.display()));
    }
    println!("Downloading {url}...");
    let answer = match fetch(client, url) {
        Err(error) if is_transport_error(&error) && !answered(&error) => return Err(error),
        answer => answer.unwrap_or_else(|error| panic!("GET {url}: {error}")),
    };
    assert!(
        answer.status.is_success(),
        "GET {url}: HTTP {}",
        answer.status
    );
    let content = answer.body;
    assert!(
        content.len() >= min_bytes,
        "GET {url}: {} bytes, expected at least {min_bytes}",
        content.len()
    );
    // Named for this process: a second process fetching the same file renames its own whole file.
    let mut part = path.as_os_str().to_owned();
    part.push(format!(".{}.part", std::process::id()));
    let part = Path::new(&part);
    fs::write(part, &content)
        .unwrap_or_else(|error| panic!("cannot write {}: {error}", part.display()));
    fs::rename(part, path)
        .unwrap_or_else(|error| panic!("cannot rename {} into place: {error}", part.display()));
    println!("Cached {} ({} bytes)", path.display(), content.len());
    Ok(())
}
