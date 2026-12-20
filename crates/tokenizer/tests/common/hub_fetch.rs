use std::{
    fs,
    path::Path,
    sync::{Mutex, MutexGuard},
    time::Duration,
};

pub const RATE_LIMITED_TRIES: u32 = 6;
pub const RATE_LIMIT_WINDOW: Duration = Duration::from_secs(300);
pub const TRANSPORT_ERROR_RETRIES: u32 = 6;
pub const TRANSPORT_ERROR_WAIT: Duration = Duration::from_secs(1);
pub const TRANSPORT_ERROR_LONGEST_WAIT: Duration = Duration::from_secs(8);

static DOWNLOAD_LOCK: Mutex<()> = Mutex::new(());

pub fn download_lock() -> MutexGuard<'static, ()> {
    DOWNLOAD_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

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

pub fn answered(error: &reqwest::Error) -> bool {
    error.is_decode() || error.is_body()
}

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

/// Waits `Retry-After` seconds, else the seconds left in the window plus one (`t=` is whole
/// seconds), else ten; at most one window.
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

#[expect(
    clippy::panic,
    clippy::print_stdout,
    reason = "test helper — diagnostics and loud failures are intentional"
)]
pub fn cached_download(
    client: &reqwest::blocking::Client,
    url: &str,
    path: &Path,
    min_bytes: usize,
) {
    let _guard = download_lock();
    if path.is_file() {
        return;
    }
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)
            .unwrap_or_else(|error| panic!("cannot create {}: {error}", dir.display()));
    }
    println!("Downloading {url}...");
    let answer = fetch(client, url).unwrap_or_else(|error| panic!("GET {url}: {error}"));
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
}
