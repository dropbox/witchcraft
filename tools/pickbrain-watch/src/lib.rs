use std::collections::BTreeMap;
use std::env;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};

mod registration;
pub use registration::register;

struct Options {
    pickbrain: OsString,
    delay: Duration,
    max_delay: Duration,
    service_config: Option<PathBuf>,
}

fn options(mut args: impl Iterator<Item = OsString>) -> Result<Option<Options>> {
    let mut delay = Duration::from_secs(30);
    let mut max_delay = Duration::from_secs(300);
    let mut service_config = None;
    while let Some(arg) = args.next() {
        if arg == "--watch" || arg == "--register" {
            continue;
        } else if arg == "--help" || arg == "-h" {
            println!("Usage: pickbrain --watch [--delay SECONDS] [--max-delay SECONDS]\n\
                      \x20      pickbrain --register [--delay SECONDS] [--max-delay SECONDS]\n\
                      Watch local sessions and spawn pickbrain --ingest-only --quiet.\n\
                      Register or update the current user's background watcher with --register.\n\
                      Defaults: 30 seconds quiet, 300 seconds maximum delay.");
            return Ok(None);
        } else if arg == "--service-config" {
            service_config = Some(PathBuf::from(args.next().context("missing service configuration path")?));
        } else if arg == "--delay" || arg == "--max-delay" {
            let seconds = args.next().context("missing delay in seconds")?;
            let seconds = seconds.to_str().context("delay must be a positive integer")?
                .parse::<u64>().context("delay must be a positive integer")?;
            anyhow::ensure!(seconds > 0, "delay must be positive");
            let duration = Duration::from_secs(seconds);
            Instant::now().checked_add(duration).context("delay is too large")?;
            if arg == "--delay" { delay = duration; } else { max_delay = duration; }
        } else {
            bail!("unexpected watch argument: {}", arg.to_string_lossy());
        }
    }
    anyhow::ensure!(max_delay >= delay, "maximum delay must be at least the quiet delay");
    let pickbrain = env::current_exe().context("locate the running Pickbrain executable")?.into_os_string();
    Ok(Some(Options { pickbrain, delay, max_delay, service_config }))
}

fn normalize(path: &Path) -> PathBuf {
    let absolute = if path.is_absolute() { path.to_path_buf() } else {
        env::current_dir().expect("read current directory").join(path)
    };
    // Resolve existing ancestors so paths remain comparable across /tmp symlinks and missing directories.
    for ancestor in absolute.ancestors() {
        if let Ok(resolved) = ancestor.canonicalize() {
            return resolved.join(absolute.strip_prefix(ancestor).unwrap());
        }
    }
    absolute
}

struct Sources {
    roots: Vec<PathBuf>,
    state: PathBuf,
    slack: Option<PathBuf>,
    browsers: Vec<(Browser, PathBuf)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Browser {
    Firefox,
    Chromium(&'static str),
}

impl Browser {
    pub fn name(self) -> &'static str {
        match self {
            Self::Firefox => "Firefox",
            Self::Chromium(name) => name,
        }
    }

    pub fn files(self) -> &'static [&'static str] {
        match self {
            Self::Firefox => &["places.sqlite", "places.sqlite-wal"],
            Self::Chromium(_) => &["Bookmarks", "AccountBookmarks"],
        }
    }

    pub fn profiles(self, root: &Path) -> impl Iterator<Item = PathBuf> {
        std::fs::read_dir(root).into_iter().flatten().flatten()
            // A new profile can be empty when its creation event arrives. Watch
            // immediate directories only, never their cache subtrees.
            .map(|entry| entry.path())
            .filter(|dir| dir.is_dir())
    }
}

/// Keep ingestion and native watches on the same set of profile directories.
pub fn browser_roots(home: &Path) -> Vec<(Browser, PathBuf)> {
    let (firefox, base) = if cfg!(target_os = "macos") {
        let base = home.join("Library/Application Support");
        (base.join("Firefox/Profiles"), base)
    } else if cfg!(windows) {
        let roaming = env::var_os("APPDATA").map(PathBuf::from).unwrap_or_else(|| home.join("AppData/Roaming"));
        let local = env::var_os("LOCALAPPDATA").map(PathBuf::from).unwrap_or_else(|| home.join("AppData/Local"));
        (roaming.join("Mozilla/Firefox/Profiles"), local)
    } else {
        let config = env::var_os("XDG_CONFIG_HOME").map(PathBuf::from)
            .filter(|p| p.is_absolute()).unwrap_or_else(|| home.join(".config"));
        (home.join(".mozilla/firefox"), config)
    };
    let mut roots = vec![(Browser::Firefox, firefox)];
    for (name, mac, windows, linux) in [
        ("Chrome", "Google/Chrome", "Google/Chrome", "google-chrome"),
        ("Chromium", "Chromium", "Chromium", "chromium"),
        ("Brave", "BraveSoftware/Brave-Browser", "BraveSoftware/Brave-Browser", "BraveSoftware/Brave-Browser"),
        ("Edge", "Microsoft Edge", "Microsoft/Edge", "microsoft-edge"),
        ("Vivaldi", "Vivaldi", "Vivaldi", "vivaldi"),
    ] {
        let root = if cfg!(target_os = "macos") {
            base.join(mac)
        } else if cfg!(windows) {
            base.join(windows).join("User Data")
        } else {
            base.join(linux)
        };
        roots.push((Browser::Chromium(name), root));
    }
    roots
}

impl Sources {
    #[cfg(target_os = "macos")]
    fn snapshot(&self) -> BTreeMap<PathBuf, (u64, i64, i64)> {
        use std::os::unix::fs::MetadataExt;
        let mut files = BTreeMap::new();
        // Firefox keeps the WAL open, so a change may not produce a close event.
        for (browser, root) in &self.browsers {
            for profile in browser.profiles(root) {
                for name in browser.files() {
                    let path = profile.join(name);
                    if let Ok(metadata) = path.metadata() {
                        files.insert(path, (metadata.len(), metadata.ctime(), metadata.ctime_nsec()));
                    }
                }
            }
        }
        // Restrict the fallback to session trees, avoiding plugin caches and other
        // unrelated files under the agent directories.
        let mut directories: Vec<_> = self.roots.iter()
            .flat_map(|root| [root.join("sessions"), root.join("projects")]).collect();
        while let Some(directory) = directories.pop() {
            let Ok(entries) = std::fs::read_dir(directory) else { continue; };
            for entry in entries.flatten() {
                let path = entry.path();
                let Ok(kind) = entry.file_type() else { continue; };
                if kind.is_dir() {
                    directories.push(path);
                } else if kind.is_file() && (path.extension().is_some_and(|ext| ext == "jsonl" || ext == "md")
                    || path.file_name().is_some_and(|name| name == "session.json")) {
                    if let Ok(metadata) = entry.metadata() {
                        files.insert(path, (metadata.len(), metadata.ctime(), metadata.ctime_nsec()));
                    }
                }
            }
        }
        files
    }

    fn from_env() -> Result<Self> {
        let home = env::var_os("HOME").filter(|home| !home.is_empty())
            .or_else(|| env::var_os("USERPROFILE"))
            .context("HOME or USERPROFILE must be set")?;
        let home = PathBuf::from(home);
        anyhow::ensure!(home.is_dir(), "home directory does not exist: {}", home.display());
        let mut roots = Vec::new();
        for (default, extra) in [(".claude", "EXTRA_CLAUDE_DIRS"),
            (".codex", "EXTRA_CODEX_DIRS"), (".freehand", "EXTRA_FREEHAND_DIRS"), (".pi/agent", "EXTRA_PI_DIRS"),
            (".gemini/antigravity/brain", "EXTRA_GEMINI_DIRS")] {
            roots.push(normalize(&home.join(default)));
            if let Some(extra) = env::var_os(extra) {
                roots.extend(env::split_paths(&extra).filter(|path| !path.as_os_str().is_empty())
                    .map(|path| normalize(&path)));
            }
        }
        let slack = if cfg!(target_os = "macos") {
            Some(normalize(&home.join("Library/Application Support/Slack/IndexedDB")))
        } else { None };
        roots.extend(slack.iter().cloned());
        let browsers = browser_roots(&home).into_iter().map(|(b, root)| (b, normalize(&root))).collect();
        roots.sort();
        roots.dedup();
        let state = env::var_os("PICKBRAIN_DIR").filter(|path| !path.is_empty())
            .map(PathBuf::from).unwrap_or_else(|| home.join(".pickbrain"));
        Ok(Self { roots, state: normalize(&state), slack, browsers })
    }

    fn relevant(&self, event: &Event) -> bool {
        if matches!(event.kind, EventKind::Access(_)) { return false; }
        event.paths.iter().any(|path| self.relevant_path(&normalize(path)))
    }

    fn relevant_path(&self, path: &Path) -> bool {
        // Explicit remote source directories may live under ~/.pickbrain; do not exclude those.
        if path.starts_with(&self.state) && !self.roots.iter().any(|root|
            root != &self.state && root.starts_with(&self.state) && path.starts_with(root)) {
            return false;
        }
        if path.file_name().is_some_and(|name| name == "pickbrain.watermark") {
            return false;
        }
        for (browser, root) in &self.browsers {
            if root.starts_with(path) { return true; }
            if let Ok(relative) = path.strip_prefix(root) {
                // Removed profile directories no longer satisfy is_dir().
                return relative.components().count() == 1 && !path.is_file()
                    || relative.components().count() == 2 && path.file_name().is_some_and(|name|
                        browser.files().iter().any(|file| name == *file));
            }
        }
        if self.roots.iter().any(|root| root.starts_with(path)) { return true; }
        if !self.roots.iter().any(|root| path.starts_with(root)) { return false; }
        if self.slack.as_ref().is_some_and(|root| path.starts_with(root)) {
            return path.components().any(|part| part.as_os_str().to_string_lossy().ends_with(".indexeddb.blob"));
        }
        path.is_dir() || path.extension().is_some_and(|ext| ext == "jsonl" || ext == "md")
            || path.file_name().is_some_and(|name| name == "pickbrain.remote" || name == "session.json")
            || path.extension().is_none()
    }

    fn watches(&self) -> BTreeMap<PathBuf, bool> {
        let mut paths = BTreeMap::new();
        for root in &self.roots {
            // FSEvents can coalesce parent creation into descendant events, so missing
            // sources need a recursive ancestor stream on macOS (no per-file handles).
            if let Some(path) = root.ancestors().find(|path| path.is_dir()) {
                let recursive = path == root || cfg!(target_os = "macos");
                paths.entry(path.to_path_buf()).and_modify(|old| *old |= recursive).or_insert(recursive);
            }
        }
        // Watch parent directories for atomic replacements, not entire browser cache trees.
        for (browser, root) in &self.browsers {
            if let Some(parent) = root.ancestors().find(|path| path.is_dir()) {
                paths.entry(parent.to_path_buf()).or_insert(false);
            }
            for profile in browser.profiles(root) {
                paths.entry(profile).or_insert(false);
            }
        }
        paths
    }
}

fn refresh_watches(watcher: &mut RecommendedWatcher, sources: &Sources,
    current: &mut BTreeMap<PathBuf, bool>, reset: bool) -> Result<()> {
    let desired = sources.watches();
    for (path, recursive) in current.iter() {
        if reset || desired.get(path) != Some(recursive) {
            let _ = watcher.unwatch(path);
        }
    }
    for (path, recursive) in &desired {
        if reset || current.get(path) != Some(recursive) {
            watcher.watch(path, if *recursive { RecursiveMode::Recursive } else { RecursiveMode::NonRecursive })
                .with_context(|| format!("watch {}", path.display()))?;
        }
    }
    *current = desired;
    Ok(())
}

fn is_places_file(path: &Path) -> bool {
    path.file_name().is_some_and(|name| Browser::Firefox.files().iter().any(|file| name == *file))
}

#[derive(Default)]
struct Pending {
    first: Option<Instant>,
    last: Option<Instant>,
    places: Option<Instant>,
}

impl Pending {
    fn mark(&mut self, now: Instant) {
        self.first.get_or_insert(now);
        self.last = Some(now);
    }

    // Firefox writes browsing history to the same WAL as bookmarks. Waiting for
    // quiet can postpone every bookmark until max_delay during normal browsing.
    fn mark_places(&mut self, now: Instant) {
        self.places.get_or_insert(now);
        self.first.get_or_insert(now);
    }

    fn deadline(&self, options: &Options) -> Option<Instant> {
        let start = self.last.into_iter().chain(self.places).min()?;
        Some((start + options.delay).min(self.first? + options.max_delay))
    }
}

enum Wake {
    Changed,
    Finished(std::io::Result<ExitStatus>),
}

fn spawn_ingest(options: &Options, tx: mpsc::SyncSender<Wake>) -> Result<()> {
    let mut command = Command::new(&options.pickbrain);
    command.args(["--ingest-only", "--quiet"]).stdin(Stdio::null()).stdout(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    let mut child = command.spawn().with_context(|| format!("start {}", options.pickbrain.to_string_lossy()))?;
    std::thread::spawn(move || { let _ = tx.send(Wake::Finished(child.wait())); });
    Ok(())
}

fn run(options: Options, sources: Sources) -> Result<()> {
    let sources = Arc::new(sources);
    let dirty = Arc::new(AtomicBool::new(false));
    let places_dirty = Arc::new(AtomicBool::new(false));
    let reset = Arc::new(AtomicBool::new(false));
    // A burst of filesystem events occupies one slot; dirty also preserves events when the slot is full.
    let (tx, rx) = mpsc::sync_channel(1);
    let callback_tx = tx.clone();
    let callback_sources = sources.clone();
    let callback_dirty = dirty.clone();
    let callback_places = places_dirty.clone();
    let callback_reset = reset.clone();
    let mut watcher = notify::recommended_watcher(move |event: notify::Result<Event>| {
        let relevant = match event {
            Ok(event) => {
                if event.need_rescan() { callback_reset.store(true, Ordering::SeqCst); }
                let relevant = event.need_rescan() || callback_sources.relevant(&event);
                if relevant && event.paths.iter().any(|path| is_places_file(path)) {
                    callback_places.store(true, Ordering::SeqCst);
                }
                relevant
            },
            Err(error) => {
                eprintln!("filesystem watcher: {error}; rescanning");
                callback_reset.store(true, Ordering::SeqCst);
                true
            },
        };
        if relevant {
            callback_dirty.store(true, Ordering::SeqCst);
            let _ = callback_tx.try_send(Wake::Changed);
        }
    })?;
    let mut watches = BTreeMap::new();
    refresh_watches(&mut watcher, &sources, &mut watches, false)?;
    // FSEvents may defer writes to a file until its writer closes it. Codex keeps
    // rollout files open, so metadata checks cover updates absent from that stream.
    #[cfg(target_os = "macos")]
    let (mut snapshot, mut check_at) = (sources.snapshot(), Instant::now() + options.delay);
    let mut pending = Pending::default();
    pending.mark(Instant::now()); // Catch up on files changed while the supervisor was stopped.
    let mut running = false;
    loop {
        #[cfg(target_os = "macos")]
        if Instant::now() >= check_at {
            let next = sources.snapshot();
            if next != snapshot {
                let now = Instant::now();
                if next.keys().chain(snapshot.keys()).any(|path| {
                    is_places_file(path) && next.get(path) != snapshot.get(path)
                }) {
                    pending.mark_places(now);
                } else {
                    pending.mark(now);
                }
                refresh_watches(&mut watcher, &sources, &mut watches, false)?;
                snapshot = next;
            }
            check_at = Instant::now() + options.delay;
        }
        if dirty.swap(false, Ordering::SeqCst) {
            if places_dirty.swap(false, Ordering::SeqCst) {
                pending.mark_places(Instant::now());
            } else {
                pending.mark(Instant::now());
            }
            refresh_watches(&mut watcher, &sources, &mut watches, reset.swap(false, Ordering::SeqCst))?;
        }
        let deadline = if running { None } else { pending.deadline(&options) };
        if deadline.is_some_and(|deadline| deadline <= Instant::now()) {
            match spawn_ingest(&options, tx.clone()) {
                Ok(()) => { running = true; pending = Pending::default(); },
                Err(error) => {
                    eprintln!("{error:#}; retrying after the quiet delay");
                    pending = Pending::default();
                    pending.mark(Instant::now());
                },
            }
            continue;
        }
        #[cfg(target_os = "macos")]
        let deadline = Some(deadline.map_or(check_at, |deadline| deadline.min(check_at)));
        let wake = match deadline {
            Some(deadline) => match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
                Ok(wake) => wake,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => bail!("watcher disconnected"),
            },
            None => rx.recv().context("watcher disconnected")?,
        };
        if let Wake::Finished(status) = wake {
            running = false;
            match status {
                Ok(status) if status.success() => {},
                status => {
                    eprintln!("ingestion failed ({status:?}); retrying after the quiet delay");
                    pending = Pending::default();
                    pending.mark(Instant::now());
                },
            }
        }
    }
}

pub fn watch(args: impl Iterator<Item = OsString>) -> Result<()> {
    let Some(options) = options(args)? else { return Ok(()); };
    if let Some(path) = &options.service_config {
        registration::restore(path)?;
    }
    run(options, Sources::from_env()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watch_mode_uses_current_executable_and_rejects_external_binary_paths() {
        let options = options(["--watch", "--delay", "1", "--max-delay", "3"]
            .into_iter().map(OsString::from)).unwrap().unwrap();
        assert_eq!(PathBuf::from(options.pickbrain), env::current_exe().unwrap());
        assert!(super::options(["--watch", "/other/pickbrain"].into_iter().map(OsString::from)).is_err());
    }

    #[test]
    fn debounce_extends_quiet_time_but_bounds_continuous_writes() {
        let options = Options { pickbrain: "unused".into(), delay: Duration::from_secs(30), max_delay: Duration::from_secs(300), service_config: None };
        let start = Instant::now();
        let mut pending = Pending::default();
        assert!(pending.deadline(&options).is_none());
        pending.mark(start);
        assert_eq!(pending.deadline(&options), Some(start + options.delay));
        pending.mark(start + Duration::from_secs(290));
        assert_eq!(pending.deadline(&options), Some(start + options.max_delay));
        pending = Pending::default();
        pending.mark(start + Duration::from_secs(310));
        assert_eq!(pending.deadline(&options), Some(start + Duration::from_secs(340)));
    }

    #[test]
    fn firefox_history_cannot_postpone_bookmark_ingest() {
        let options = Options { pickbrain: "unused".into(), delay: Duration::from_secs(30), max_delay: Duration::from_secs(300), service_config: None };
        let start = Instant::now();
        let mut pending = Pending::default();
        pending.mark_places(start);
        pending.mark(start + Duration::from_secs(20));
        pending.mark_places(start + options.delay);
        assert_eq!(pending.deadline(&options), Some(start + options.delay));
        assert!(is_places_file(Path::new("profile/places.sqlite-wal")));
        assert!(!is_places_file(Path::new("profile/places.sqlite-shm")));
    }

    #[test]
    fn source_events_exclude_state_watermarks_and_reads_but_allow_remote_sources() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let state = root.join(".pickbrain");
        let remote = state.join("remote-codex");
        let sources = Sources { roots: vec![root.join(".codex"), root.join(".freehand"), remote.clone()], state: state.clone(), slack: None,
            browsers: vec![(Browser::Firefox, root.join("firefox")), (Browser::Chromium("Chrome"), root.join("chrome"))] };
        let chrome = root.join("chrome/Profile 1");
        std::fs::create_dir_all(&chrome).unwrap();
        assert_eq!(sources.watches().get(&chrome), Some(&false));
        assert!(sources.relevant_path(&chrome.join("AccountBookmarks")));
        std::fs::remove_dir(&chrome).unwrap();
        assert!(sources.relevant_path(&chrome));
        assert!(sources.relevant_path(&chrome.join("Bookmarks")));
        assert!(!sources.relevant_path(&chrome.join("Bookmarks.bak")));
        assert!(sources.relevant_path(&root.join("firefox/default/places.sqlite-wal")));
        assert!(!sources.relevant_path(&root.join("firefox/default/cookies.sqlite")));
        assert!(sources.relevant_path(&root.join(".codex/sessions/new.jsonl")));
        assert!(sources.relevant_path(&remote.join("sessions/new.jsonl")));
        assert!(sources.relevant_path(&root.join(".freehand/sessions/id/log/journal.jsonl")));
        assert!(sources.relevant_path(&root.join(".freehand/sessions/id/session.json")));
        assert!(!sources.relevant_path(&root.join(".freehand/sessions/id/transcript.json")));
        assert!(!sources.relevant_path(&root.join(".freehand/auth.json")));
        assert!(!sources.relevant_path(&root.join(".freehand/pickbrain.watermark")));
        assert!(!sources.relevant_path(&state.join("pickbrain.db")));
        assert!(!sources.relevant_path(&root.join(".codex/pickbrain.watermark")));
        assert!(!sources.relevant_path(&root.join(".codex/auth.json")));
        assert!(!sources.relevant(&Event::new(EventKind::Access(notify::event::AccessKind::Any))
            .add_path(root.join(".codex/sessions/new.jsonl"))));
    }

    #[test]
    fn missing_browser_root_then_empty_profile() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().canonicalize().unwrap();
        let root = home.join("config/chrome");
        let sources = Sources { roots: vec![], state: home.join("state"), slack: None,
            browsers: vec![(Browser::Chromium("Chrome"), root.clone())] };
        assert_eq!(sources.watches().get(&home), Some(&false));
        assert!(sources.relevant_path(&home.join("config")));
        std::fs::create_dir_all(&root).unwrap();
        assert!(sources.relevant_path(&root));
        assert_eq!(sources.watches(), BTreeMap::from([(root.clone(), false)]));
        let profile = root.join("Default");
        std::fs::create_dir(&profile).unwrap();
        assert!(sources.relevant_path(&profile));
        assert_eq!(sources.watches().get(&profile), Some(&false));
    }

    #[test]
    fn missing_sources_watch_ancestors_then_switch_to_the_source() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let source = root.join("missing/sessions");
        let sources = Sources { roots: vec![source.clone()], state: root.join("state"), slack: None, browsers: vec![] };
        assert_eq!(sources.watches(), BTreeMap::from([(root.clone(), cfg!(target_os = "macos"))]));
        assert!(sources.relevant_path(&root.join("missing")));
        std::fs::create_dir_all(&source).unwrap();
        assert_eq!(sources.watches(), BTreeMap::from([(source.clone(), true)]));
        std::fs::remove_dir_all(&root.join("missing")).unwrap();
        assert_eq!(sources.watches(), BTreeMap::from([(root, cfg!(target_os = "macos"))]));
    }
}

#[cfg(all(test, unix))]
mod supervisor_tests;
