//! Reload shared, tenant and control-plane key files with the startup readers and parsers
//! in `crate::config::secrets`. [`SecretReloader::reload`] validates before swapping any set.

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    ffi::OsString,
    path::{Component, Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use parking_lot::{Mutex, RwLock};
use serde::Serialize;
use smg_auth::ApiKeySet;
use smg_service_discovery::fs_watch::{directory_of, notify, settle, DirectoryWatch};
use tokio::{sync::mpsc, task, time};
use tracing::{error, info, warn};

use crate::{
    config::{
        redacted::KeysInForce,
        secrets::{
            parse_control_plane_api_key, parse_tenant_api_key, API_KEY_FILE,
            CONTROL_PLANE_API_KEYS_FILE, TENANT_API_KEYS_FILE,
        },
        validation::ConfigValidator,
        ConfigError, TenantApiKeyEntry,
    },
    middleware::AuthConfig,
    server::posture::{SecretSource, SecretSources},
};

/// Retry interval for lost directory watches.
const REWATCH: Duration = Duration::from_secs(1);

/// Startup key files. `None` for absent keys or values supplied by CLI or environment.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SecretFiles {
    pub api_key: Option<PathBuf>,
    pub tenant_api_keys: Option<PathBuf>,
    pub control_plane_api_keys: Option<PathBuf>,
}

impl SecretFiles {
    pub fn any(&self) -> bool {
        self.count() > 0
    }

    pub fn count(&self) -> usize {
        self.paths().count()
    }

    /// File-backed setting names in reload order.
    pub fn names(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.by_setting()
            .into_iter()
            .filter_map(|(path, name)| path.as_ref().map(|_| name))
    }

    fn paths(&self) -> impl Iterator<Item = &PathBuf> {
        self.by_setting()
            .into_iter()
            .filter_map(|(path, _)| path.as_ref())
    }

    fn by_setting(&self) -> [(&Option<PathBuf>, &'static str); 3] {
        [
            (&self.api_key, API_KEY_FILE.field),
            (&self.tenant_api_keys, TENANT_API_KEYS_FILE.field),
            (
                &self.control_plane_api_keys,
                CONTROL_PLANE_API_KEYS_FILE.field,
            ),
        ]
    }
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct FileRead {
    /// The setting the file serves, by the name its refusals use.
    pub setting: &'static str,
    pub path: String,
    /// The entries the file holds; one for the serving key's.
    pub entries: usize,
}

#[derive(Debug, Clone, Default, Serialize, PartialEq, Eq)]
pub struct ReloadReport {
    /// The files read, in the order of the sets.
    pub files: Vec<FileRead>,
    /// A key was added, removed or reassigned to another tenant.
    pub serving_changed: bool,
    pub control_plane_changed: bool,
}

/// Report the field and path without exposing the file contents.
#[derive(Debug)]
pub struct BadFile(pub ConfigError);

/// File errors and language bindings use the same reason. Parsers name the field and redact
/// the entry value. Keep only the reason for invalid values and validation failures.
pub fn entry_refusal(error: ConfigError) -> String {
    match error {
        ConfigError::InvalidValue { reason, .. } | ConfigError::ValidationFailed { reason } => {
            reason
        }
        other => other.to_string(),
    }
}

/// Live authentication handles. Each swap reaches subsequent requests.
pub struct KeySets {
    /// The serving set: the shared key and the tenant keys.
    pub serving: AuthConfig,
    /// Present when control-plane authentication is enabled.
    pub control_plane: Option<ApiKeySet>,
    /// Without control-plane keys, admin and worker-management routes fall back to the shared
    /// key alone, never a tenant key.
    pub admin_fallback: Option<AuthConfig>,
}

impl KeySets {
    pub fn serving_alone(serving: AuthConfig) -> Self {
        Self {
            serving,
            control_plane: None,
            admin_fallback: None,
        }
    }
}

pub struct SecretReloader {
    files: SecretFiles,
    serving: AuthConfig,
    admin_fallback: Option<AuthConfig>,
    fixed_api_key: Option<String>,
    fixed_tenants: Vec<TenantApiKeyEntry>,
    control_plane: Option<ApiKeySet>,
    in_force: RwLock<KeysInForce>,
    /// Serialize reads and swaps across reloads.
    turn: Mutex<()>,
}

impl SecretReloader {
    /// Pass the serving values and live [`KeySets`] from startup. A path qualifies only if the
    /// file supplied the value at startup. Control-plane files also require `sets.control_plane`.
    /// Returns `None` if no files qualify. Non-file serving values stay fixed across reloads.
    /// Reload [`KeySets::admin_fallback`] only when the shared key came from a file.
    pub fn new(
        files: SecretFiles,
        sources: &SecretSources,
        api_key: Option<&str>,
        tenant_api_keys: &[TenantApiKeyEntry],
        sets: KeySets,
    ) -> Option<Self> {
        let KeySets {
            serving,
            control_plane,
            admin_fallback,
        } = sets;
        let from_file = |source: Option<SecretSource>| source == Some(SecretSource::File);
        let files = SecretFiles {
            api_key: files.api_key.filter(|_| from_file(sources.api_key)),
            tenant_api_keys: files
                .tenant_api_keys
                .filter(|_| from_file(sources.tenant_api_keys.map(|(source, _)| source))),
            control_plane_api_keys: files.control_plane_api_keys.filter(|_| {
                control_plane.is_some()
                    && from_file(sources.control_plane_api_keys.map(|(source, _)| source))
            }),
        };
        if !files.any() {
            return None;
        }
        let fixed_api_key = api_key
            .filter(|_| files.api_key.is_none())
            .map(str::to_string);
        let fixed_tenants: &[TenantApiKeyEntry] = if files.tenant_api_keys.is_none() {
            tenant_api_keys
        } else {
            &[]
        };
        let control_plane = control_plane.filter(|_| files.control_plane_api_keys.is_some());
        let admin_fallback = admin_fallback.filter(|_| files.api_key.is_some());
        let in_force = KeysInForce::of(
            api_key,
            tenant_api_keys,
            control_plane.as_ref().map(ApiKeySet::len),
        );
        Some(Self {
            files,
            serving,
            admin_fallback,
            fixed_api_key,
            fixed_tenants: fixed_tenants.to_vec(),
            control_plane,
            in_force: RwLock::new(in_force),
            turn: Mutex::new(()),
        })
    }

    /// The setting names of the key files this reloader watches, in reload order.
    pub fn watched_names(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.files.names()
    }

    #[deprecated(note = "use `SecretReloader::watched_names`")]
    pub fn files(&self) -> &SecretFiles {
        &self.files
    }

    /// Configuration view at startup or after the last accepted reload. Rejections leave it intact.
    pub(crate) fn keys_in_force(&self) -> KeysInForce {
        self.in_force.read().clone()
    }

    /// Read and parse all files before swapping any set. Check file and fixed serving keys
    /// together under startup rules, including duplicates across sources. Any read, parse or
    /// validation error leaves every set unchanged. Each set swaps separately. Requests in
    /// flight finish under the set they took.
    ///
    /// Reload can change the keys the gateway accepts. Restart the gateway to rotate the shared
    /// key it sends upstream to workers.
    pub fn reload(&self) -> Result<ReloadReport, BadFile> {
        let _turn = self.turn.lock();
        let mut report = ReloadReport::default();
        let api_key = match &self.files.api_key {
            Some(path) => {
                let value = API_KEY_FILE.value(path).map_err(BadFile)?;
                report.files.push(FileRead {
                    setting: API_KEY_FILE.field,
                    path: path.display().to_string(),
                    entries: 1,
                });
                Some(value)
            }
            None => None,
        };
        let tenants = match &self.files.tenant_api_keys {
            Some(path) => {
                let entries = TENANT_API_KEYS_FILE
                    .entries(path)
                    .map_err(BadFile)?
                    .iter()
                    .map(|entry| parse_tenant_api_key(entry))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|error| {
                        BadFile(TENANT_API_KEYS_FILE.bad_file(path, &entry_refusal(error)))
                    })?;
                report.files.push(FileRead {
                    setting: TENANT_API_KEYS_FILE.field,
                    path: path.display().to_string(),
                    entries: entries.len(),
                });
                Some(entries)
            }
            None => None,
        };
        let control_plane = match (&self.files.control_plane_api_keys, &self.control_plane) {
            (Some(path), Some(set)) => {
                let entries = CONTROL_PLANE_API_KEYS_FILE
                    .entries(path)
                    .map_err(BadFile)?
                    .iter()
                    .map(|entry| parse_control_plane_api_key(entry))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|error| {
                        BadFile(CONTROL_PLANE_API_KEYS_FILE.bad_file(path, &entry_refusal(error)))
                    })?;
                report.files.push(FileRead {
                    setting: CONTROL_PLANE_API_KEYS_FILE.field,
                    path: path.display().to_string(),
                    entries: entries.len(),
                });
                Some((set, entries))
            }
            _ => None,
        };

        let mut served = None;
        if api_key.is_some() || tenants.is_some() {
            let api_key = api_key.or_else(|| self.fixed_api_key.clone());
            let tenants = tenants.as_deref().unwrap_or(&self.fixed_tenants);
            if let Err(error) = ConfigValidator::tenant_credentials(api_key.as_deref(), tenants) {
                let (file, path) = match (&self.files.tenant_api_keys, &self.files.api_key) {
                    (Some(path), _) => (&TENANT_API_KEYS_FILE, path),
                    (None, Some(path)) => (&API_KEY_FILE, path),
                    (None, None) => return Err(BadFile(error)),
                };
                return Err(BadFile(file.bad_file(path, &entry_refusal(error))));
            }
            served = Some(KeysInForce::of(api_key.as_deref(), tenants, None));
            // When present, swap the shared-key fallback after the serving set.
            let fallback = self
                .admin_fallback
                .as_ref()
                .map(|fallback| (fallback, api_key.clone()));
            let keys = AuthConfig::key_map(api_key, tenants);
            let previous = self.serving.replace(keys.clone());
            report.serving_changed = *previous != keys;
            if let Some((fallback, api_key)) = fallback {
                fallback.replace(AuthConfig::key_map(api_key, &[]));
            }
        }
        if let Some((set, entries)) = control_plane {
            report.control_plane_changed = set.load().as_slice() != entries.as_slice();
            set.replace(entries);
        }
        // Update the configuration view after its corresponding sets.
        let mut in_force = self.in_force.write();
        if let Some(served) = served {
            in_force.api_key = served.api_key;
            in_force.tenant_api_keys = served.tenant_api_keys;
        }
        if let Some(set) = &self.control_plane {
            in_force.control_plane_entries = Some(set.len());
        }
        Ok(report)
    }

    /// A mount can stall, so reload off the runtime threads. The task logs the result under the
    /// caller's span and `trigger` (`route` or `watch`) even if the client leaves mid-reload.
    /// Dropping this future leaves the task running. If the task fails to complete, `reload_logged`
    /// logs an error and returns `None`.
    pub async fn reload_logged(
        self: Arc<Self>,
        trigger: &'static str,
    ) -> Option<Result<ReloadReport, BadFile>> {
        let span = tracing::Span::current();
        let reloaded = task::spawn_blocking(move || {
            span.in_scope(|| {
                let outcome = self.reload();
                match &outcome {
                    Ok(report) => info!(
                        trigger,
                        files = report.files.len(),
                        serving_changed = report.serving_changed,
                        control_plane_changed = report.control_plane_changed,
                        "the keys were reloaded from their files"
                    ),
                    Err(BadFile(error)) => {
                        warn!(
                            trigger,
                            %error,
                            "the keys were not reloaded; the keys in force stand"
                        );
                    }
                }
                outcome
            })
        })
        .await;
        match reloaded {
            Ok(outcome) => Some(outcome),
            Err(error) => {
                error!(trigger, %error, "the keys' reload did not complete");
                None
            }
        }
    }

    /// `--secrets-auto-reload` runs the route's reload after key file changes settle and on watch
    /// attachment or recovery. Non-transient watch errors on any directory and missing stable
    /// parents stop startup. Vanished targets may be retried. The task runs until aborted or
    /// server shutdown.
    pub fn start_watching(self: Arc<Self>) -> notify::Result<task::JoinHandle<()>> {
        let paths: Vec<PathBuf> = self.files.paths().cloned().collect();
        spawn_file_watch_loop(paths, "key files", move || {
            let reloader = Arc::clone(&self);
            async move {
                let _ = reloader.reload_logged("watch").await;
            }
        })
    }
}

#[deprecated(note = "use `SecretReloader::reload_logged`")]
pub async fn reload_logged(
    reloader: Arc<SecretReloader>,
    trigger: &'static str,
) -> Option<Result<ReloadReport, BadFile>> {
    reloader.reload_logged(trigger).await
}

#[deprecated(note = "use `SecretReloader::start_watching`")]
pub fn start_auto_reload(reloader: Arc<SecretReloader>) -> notify::Result<task::JoinHandle<()>> {
    reloader.start_watching()
}

/// Match Linux `MAXSYMLINKS` so loops cannot stall the watcher.
const MAX_SYMLINK_DEPTH: usize = 40;

enum PathStep {
    Prefix(OsString),
    Root,
    Parent,
    Normal(OsString),
}

fn push_components_front(queue: &mut VecDeque<PathStep>, path: &Path) {
    let steps: Vec<PathStep> = path
        .components()
        .filter_map(|component| match component {
            Component::Prefix(prefix) => Some(PathStep::Prefix(prefix.as_os_str().to_os_string())),
            Component::RootDir => Some(PathStep::Root),
            Component::CurDir => None,
            Component::ParentDir => Some(PathStep::Parent),
            Component::Normal(segment) => Some(PathStep::Normal(segment.to_os_string())),
        })
        .collect();
    for step in steps.into_iter().rev() {
        queue.push_front(step);
    }
}

/// Return `(chain_paths, fully_resolved)` for intermediate and leaf symlinks and the final
/// target. Include a missing segment if its parent exists. Watching each resolved parent and
/// entry name catches in-place writes, atomic renames, Kubernetes `..data` swaps and directory
/// symlink changes without duplicate inode watches.
fn walk_symlink_chain(path: &Path) -> (Vec<PathBuf>, bool) {
    let start = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let mut remaining = VecDeque::new();
    push_components_front(&mut remaining, &start);

    let mut cur = PathBuf::new();
    let mut chain = Vec::new();
    let mut symlinks_followed = 0usize;

    while let Some(step) = remaining.pop_front() {
        match step {
            PathStep::Prefix(prefix) => cur.push(prefix),
            PathStep::Root => cur.push(Component::RootDir.as_os_str()),
            PathStep::Parent => {
                cur.pop();
            }
            PathStep::Normal(segment) => {
                cur.push(segment);
                match std::fs::symlink_metadata(&cur) {
                    Ok(meta) if meta.file_type().is_symlink() => {
                        chain.push(cur.clone());
                        if symlinks_followed >= MAX_SYMLINK_DEPTH {
                            return (chain, false);
                        }
                        symlinks_followed += 1;
                        match std::fs::read_link(&cur) {
                            Ok(target) => {
                                if target.is_absolute() {
                                    cur.clear();
                                } else {
                                    cur.pop();
                                }
                                push_components_front(&mut remaining, &target);
                            }
                            Err(_) => return (chain, false),
                        }
                    }
                    Ok(_) => {
                        if remaining.is_empty() {
                            chain.push(cur.clone());
                        }
                    }
                    Err(_) => {
                        if cur.parent().is_some_and(Path::exists) {
                            chain.push(cur.clone());
                        }
                        return (chain, false);
                    }
                }
            }
        }
    }

    let resolved = !chain.is_empty();
    (chain, resolved)
}

/// Bound startup attempts if a target vanishes while watches attach during rotation.
const STARTUP_WATCH_ATTEMPTS: usize = 4;

/// Share a watch across relative and absolute paths to the same existing directory. Resolve
/// symlinks before `..` and preserve `..` when canonicalization fails.
fn normalize_dir_key(dir: &Path) -> PathBuf {
    if let Ok(canon) = std::fs::canonicalize(dir) {
        return canon;
    }
    std::path::absolute(dir).unwrap_or_else(|_| dir.to_path_buf())
}

fn configured_parent_dirs(paths: &[PathBuf]) -> BTreeSet<PathBuf> {
    paths
        .iter()
        .filter_map(|path| {
            let parent = directory_of(path);
            // A symlink parent can rotate at startup. Treat its target as transient.
            if std::fs::symlink_metadata(parent).is_ok_and(|meta| meta.file_type().is_symlink()) {
                return None;
            }
            Some(normalize_dir_key(parent))
        })
        .collect()
}

/// Watch each entry from `walk_symlink_chain` by directory and name. During a resolution gap,
/// keep the last complete chain as well so a temporary unlink does not drop target watches.
fn watch_targets_for_paths_with_history(
    paths: &[PathBuf],
    last_resolved: &mut BTreeMap<PathBuf, Vec<PathBuf>>,
    update_history: bool,
) -> BTreeMap<PathBuf, Vec<OsString>> {
    let mut dirs: BTreeMap<PathBuf, Vec<OsString>> = BTreeMap::new();
    let mut add = |path: &Path| {
        if let Some(name) = path.file_name() {
            let entry = dirs
                .entry(normalize_dir_key(directory_of(path)))
                .or_default();
            let os_name = name.to_os_string();
            if !entry.contains(&os_name) {
                entry.push(os_name);
            }
        }
    };
    for path in paths {
        let (chain, fully_resolved) = walk_symlink_chain(path);
        if !fully_resolved {
            // Keep watching dangling links and let missing configured directories fail startup.
            add(path);
            if let Some(prev_chain) = last_resolved.get(path) {
                for prev in prev_chain {
                    add(prev);
                }
            }
        }
        for entry in &chain {
            add(entry);
        }
        if fully_resolved && update_history {
            last_resolved.insert(path.clone(), chain);
        }
    }
    dirs
}

fn start_initial_watches_with(
    paths: &[PathBuf],
    wake: &mpsc::Sender<()>,
    last_resolved: &mut BTreeMap<PathBuf, Vec<PathBuf>>,
    mut start_watch: impl FnMut(
        &Path,
        Vec<OsString>,
        mpsc::Sender<()>,
    ) -> notify::Result<DirectoryWatch>,
) -> notify::Result<BTreeMap<PathBuf, Watched>> {
    let mut watches: BTreeMap<PathBuf, Watched> = BTreeMap::new();

    for attempt in 0..STARTUP_WATCH_ATTEMPTS {
        let primary_dirs = configured_parent_dirs(paths);
        let targets = watch_targets_for_paths_with_history(paths, last_resolved, true);
        watches.retain(|dir, _| targets.contains_key(dir));

        // Attach stable parents first to fail fast and retain mount watches across retries.
        let ordered: Vec<(PathBuf, Vec<OsString>)> = targets
            .iter()
            .filter(|(dir, _)| primary_dirs.contains(*dir))
            .chain(
                targets
                    .iter()
                    .filter(|(dir, _)| !primary_dirs.contains(*dir)),
            )
            .map(|(dir, names)| (dir.clone(), names.clone()))
            .collect();

        let mut retry_needed = false;
        for (dir, names) in ordered {
            let already_current = watches
                .get(&dir)
                .is_some_and(|existing| existing.watch.is_some() && existing.names == names);
            if already_current {
                continue;
            }
            match start_watch(&dir, names.clone(), wake.clone()) {
                Ok(watch) => {
                    watches.insert(
                        dir.clone(),
                        Watched {
                            dir,
                            names,
                            watch: Some(watch),
                        },
                    );
                }
                Err(error) => {
                    // Fail fast on non-transient errors even on symlink targets.
                    let vanished = matches!(
                        &error.kind,
                        notify::ErrorKind::Io(io_err)
                            if io_err.kind() == std::io::ErrorKind::NotFound
                    ) || matches!(&error.kind, notify::ErrorKind::PathNotFound)
                        || !dir.exists();
                    if !vanished {
                        return Err(watch_refused(&dir, error));
                    }

                    // Ignore history here. A link above the immediate parent can rotate away
                    // an old revision even if `dir` was classified as a configured parent.
                    let fresh_targets =
                        watch_targets_for_paths_with_history(paths, &mut BTreeMap::new(), false);
                    let rotated_away = !fresh_targets.contains_key(&dir);
                    if primary_dirs.contains(&dir) && !rotated_away {
                        return Err(watch_refused(&dir, error));
                    }

                    if attempt + 1 < STARTUP_WATCH_ATTEMPTS {
                        retry_needed = true;
                        break;
                    }
                    if primary_dirs.contains(&dir) {
                        return Err(watch_refused(&dir, error));
                    }
                    warn!(
                        directory = %dir.display(),
                        %error,
                        "resolved symlink target directory vanished during watch startup; keeping stable mount watch and retrying in background"
                    );
                    watches.insert(
                        dir.clone(),
                        Watched {
                            dir,
                            names,
                            watch: None,
                        },
                    );
                }
            }
        }
        if !retry_needed {
            return Ok(watches);
        }
    }
    Ok(watches)
}

/// Keys and TLS share this loop. At startup, fail on non-transient errors and missing stable
/// parents. Retry vanished targets, deferring only non-primary paths to background retries.
/// Settle bursts and re-resolve targets after reload. Retry lost watches and warn once per
/// loss only for directories still targeted.
/// Queue a reload on initial, updated or restored watch attachment to catch missed changes.
pub(crate) fn spawn_file_watch_loop<F, Fut>(
    paths: Vec<PathBuf>,
    label: &'static str,
    mut on_wake: F,
) -> notify::Result<task::JoinHandle<()>>
where
    F: FnMut() -> Fut + Send + 'static,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    let (wake, mut woken) = mpsc::channel(1);
    let mut last_resolved: BTreeMap<PathBuf, Vec<PathBuf>> = BTreeMap::new();
    let mut watches =
        start_initial_watches_with(&paths, &wake, &mut last_resolved, |dir, names, wake| {
            DirectoryWatch::start(dir, names, wake)
        })?;
    info!(
        files = paths.len(),
        directories = watches.len(),
        "watching {label}; a change triggers reload"
    );
    let _ = wake.try_send(());
    #[expect(
        clippy::disallowed_methods,
        reason = "the file-watch auto-reload task runs until aborted by its owner or server shutdown"
    )]
    let handle = task::spawn(async move {
        let mut rewatch = time::interval(REWATCH);
        rewatch.set_missed_tick_behavior(time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                Some(()) = woken.recv() => {
                    settle(&mut woken).await;
                    let fresh_targets = watch_targets_for_paths_with_history(
                        &paths,
                        &mut last_resolved,
                        false,
                    );
                    for watched in watches.values_mut() {
                        if watched.watch.as_ref().is_some_and(DirectoryWatch::is_lost) {
                            // Kubernetes may remove the old revision after a `..data` swap.
                            if fresh_targets.contains_key(&watched.dir) {
                                warn!(
                                    directory = %watched.dir.display(),
                                    "watched directory for {label} was removed or moved; watching it again once it exists"
                                );
                            }
                            watched.watch = None;
                        }
                    }
                    on_wake().await;
                    let post_targets = watch_targets_for_paths_with_history(
                        &paths,
                        &mut last_resolved,
                        true,
                    );
                    watches.retain(|dir, _| post_targets.contains_key(dir));
                    for (dir, names) in post_targets {
                        let needs_start = match watches.get(&dir) {
                            Some(existing) => existing.names != names,
                            None => true,
                        };
                        if needs_start {
                            let watch = DirectoryWatch::start(&dir, names.clone(), wake.clone()).ok();
                            if watch.is_some() {
                                let _ = wake.try_send(());
                            }
                            watches.insert(dir.clone(), Watched { dir, names, watch });
                        }
                    }
                }
                _ = rewatch.tick(), if watches.values().any(|watched| watched.watch.is_none()) => {
                    for watched in watches.values_mut() {
                        if watched.watch.is_some() {
                            continue;
                        }
                        if let Ok(watch) = DirectoryWatch::start(&watched.dir, watched.names.clone(), wake.clone()) {
                            info!(directory = %watched.dir.display(), "watching directory for {label} again");
                            watched.watch = Some(watch);
                            let _ = wake.try_send(());
                        }
                    }
                }
            }
        }
    });
    Ok(handle)
}

/// Add the flag, directory (absolute when possible) and any known inotify limit to the cause.
pub(crate) fn watch_refused(dir: &Path, error: notify::Error) -> notify::Error {
    let limit = inotify_limit(&error.kind);
    // The kind alone: a path the error carries is the directory itself.
    let cause = notify::Error::new(error.kind);
    let shown = std::path::absolute(dir).unwrap_or_else(|_| dir.to_path_buf());
    notify::Error::generic(&format!(
        "--secrets-auto-reload: cannot watch {}: {cause}{limit}",
        shown.display()
    ))
}

/// Linux only. `notify` maps `add_watch`'s `ENOSPC` to `MaxFilesWatch` with the directory
/// attached. `EMFILE` on inotify creation has no path and can mean either the instance limit
/// or the process's open-file limit, so name both.
fn inotify_limit(kind: &notify::ErrorKind) -> &'static str {
    #[cfg(target_os = "linux")]
    {
        const EMFILE: i32 = 24;
        match kind {
            notify::ErrorKind::MaxFilesWatch => " (raise fs.inotify.max_user_watches)",
            notify::ErrorKind::Io(error) if error.raw_os_error() == Some(EMFILE) => {
                " (raise fs.inotify.max_user_instances, or the process's open-file limit)"
            }
            _ => "",
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = kind;
        ""
    }
}

/// A missing `watch` means the directory awaits reattachment.
struct Watched {
    dir: PathBuf,
    names: Vec<OsString>,
    watch: Option<DirectoryWatch>,
}

#[cfg(test)]
#[path = "../tests/unit/secrets/tests.rs"]
mod tests;
