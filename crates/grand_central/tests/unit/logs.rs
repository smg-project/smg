#[cfg(feature = "operator")]
use std::{env, process::Command, thread};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::OnceLock,
};

use tracing::{
    subscriber::{self, DefaultGuard, NoSubscriber},
    Dispatch, Subscriber,
};

#[cfg(feature = "operator")]
use crate::document::operator::test_support::Logged;

#[must_use = "the subscriber is this thread's default only while the value lives"]
pub(crate) struct ThreadSubscriber {
    _default: DefaultGuard,
}

/// Registered ahead of the first subscriber and never dropped. With one dispatcher alone, tracing
/// takes a callsite's interest from the first thread to reach it, which may be a parallel test's
/// with no subscriber; the first of a pair to register would be alone for a moment.
static BESIDE: OnceLock<Dispatch> = OnceLock::new();

pub(crate) fn subscribe(subscriber: impl Subscriber + Send + Sync + 'static) -> ThreadSubscriber {
    BESIDE.get_or_init(|| Dispatch::new(NoSubscriber::default()));
    ThreadSubscriber {
        _default: subscriber::set_default(subscriber),
    }
}

#[cfg(feature = "operator")]
pub(crate) struct CapturedLogs {
    written: Logged,
    _subscribed: ThreadSubscriber,
}

#[cfg(feature = "operator")]
impl CapturedLogs {
    pub(crate) fn start() -> Self {
        let written = Logged::default();
        let writer = written.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(move || writer.clone())
            .finish();
        Self {
            written,
            _subscribed: subscribe(subscriber),
        }
    }

    pub(crate) fn text(&self) -> String {
        String::from_utf8(self.written.0.lock().clone()).expect("the lines are text")
    }
}

#[cfg(feature = "operator")]
#[test]
fn a_line_is_kept_though_another_thread_with_no_subscriber_met_it_first() {
    const NAME: &str =
        "tests::logs::a_line_is_kept_though_another_thread_with_no_subscriber_met_it_first";
    const ALONE: &str = "SMG_POLICY_LOGS_ALONE";
    const LINE: &str = "a line another thread met first";
    fn say() {
        tracing::info!("{LINE}");
    }

    // Runs alone in a child: another test's live dispatcher would hide a lost second dispatcher.
    if env::var_os(ALONE).is_none() {
        let this = env::current_exe().expect("this executable");
        let child = Command::new(this)
            .args(["--exact", NAME, "--nocapture", "--test-threads=1"])
            .env(ALONE, "1")
            .output()
            .expect("the case's own process");
        let mut said = String::from_utf8_lossy(&child.stdout).into_owned();
        said.push_str(&String::from_utf8_lossy(&child.stderr));
        assert!(
            child.status.success() && said.contains("1 passed"),
            "{said}"
        );
        return;
    }

    let logs = CapturedLogs::start();
    thread::spawn(say).join().expect("the other thread ends");
    say();
    assert_eq!(logs.text().matches(LINE).count(), 1);
}

fn sources_under(dir: &Path, found: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("a directory of the package") {
        let path = entry.expect("an entry").path();
        if path.is_dir() {
            sources_under(&path, found);
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            found.push(path);
        }
    }
}

/// A subscriber that a unit test installs in another way has no second dispatcher beside it, and
/// can lose a line that a parallel test meets first.
#[test]
fn every_unit_test_installs_its_subscriber_through_this_module() {
    const INSTALLS: [&str; 7] = [
        "set_default(",
        "set_global_default(",
        "with_default(",
        "with_subscriber(",
        "try_init(",
        ".init()",
        "fmt::init()",
    ];
    let installs = |line: &str| {
        // A comment starts the line or follows a space; the slashes of a URL do neither.
        let code = line.trim_start().split(" //").next().unwrap_or_default();
        if code.starts_with("//") {
            return false;
        }
        INSTALLS.iter().any(|install| {
            code.match_indices(install).any(|(at, _)| {
                let before = code[..at].chars().next_back();
                install.starts_with('.') || !before.is_some_and(|c| c.is_alphanumeric() || c == '_')
            })
        })
    };
    for (line, expected) in [
        ("    tracing_subscriber::fmt::init();", true),
        (
            r#"probe("http://worker").with_subscriber(subscriber)"#,
            true,
        ),
        ("    // by `set_default(subscriber)`", false),
        ("let kept = 1; // not `try_init()`", false),
    ] {
        assert_eq!(installs(line), expected, "{line}");
    }
    let package = Path::new(env!("CARGO_MANIFEST_DIR"));
    let this_file = package.join("tests/unit/logs.rs");
    let mut sources = Vec::new();
    sources_under(&package.join("tests/unit"), &mut sources);
    sources.push(package.join("tests/common/shutdown.rs"));
    assert!(sources.contains(&this_file), "the walk missed tests/unit");
    sources.retain(|source| *source != this_file);
    sources.sort();

    let mut others = Vec::new();
    for source in sources {
        let text = fs::read_to_string(&source).expect("a source file");
        let name = source.strip_prefix(package).expect("under the package");
        for (at, line) in text.lines().enumerate() {
            if installs(line) {
                others.push(format!("{}:{}: {}", name.display(), at + 1, line.trim()));
            }
        }
    }
    assert!(
        others.is_empty(),
        "install it with `tests::logs::subscribe`:\n{}",
        others.join("\n")
    );
}
