use anyhow::{Context, Result};
use log::{LevelFilter, Metadata, Record};
use std::env;
use std::io::Write;
use std::path::PathBuf;

mod bookmarks;
mod claude_code;
mod codex;
mod freehand;
mod gemini;
mod install;
pub mod mcp;
mod pi;
mod slack;
mod watermark;

use witchcraft::{DB, Embedder};

struct SimpleLogger;
impl log::Log for SimpleLogger {
    fn enabled(&self, metadata: &Metadata) -> bool {
        metadata.level() <= log::max_level()
    }

    fn log(&self, record: &Record) {
        if self.enabled(record.metadata()) {
            eprintln!("[{}] {}", record.level(), record.args());
        }
    }

    fn flush(&self) {}
}

static LOGGER: SimpleLogger = SimpleLogger;
const PICKBRAIN_DIR_ENV: &str = "PICKBRAIN_DIR";

pub(crate) fn home_dir() -> PathBuf {
    env::var_os("HOME").filter(|home| !home.is_empty())
        .or_else(|| env::var_os("USERPROFILE"))
        .map(PathBuf::from).unwrap_or_default()
}

fn pickbrain_dir_overridden() -> bool {
    env::var(PICKBRAIN_DIR_ENV)
        .map(|dir| !dir.trim().is_empty())
        .unwrap_or(false)
}

static PRINTED_INGEST_NOTICE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

pub(crate) fn print_ingest_path(path: &std::path::Path, quiet: bool) {
    if !quiet {
        if log::max_level() >= LevelFilter::Debug {
            eprintln!("{}", path.display());
        } else if log::max_level() == LevelFilter::Info
            && !PRINTED_INGEST_NOTICE.swap(true, std::sync::atomic::Ordering::Relaxed)
        {
            eprintln!("Ingesting... (run with '--log-level debug' to see messages)");
        }
    }
}

pub(crate) fn pickbrain_dir() -> PathBuf {
    if let Ok(dir) = env::var(PICKBRAIN_DIR_ENV) {
        if !dir.trim().is_empty() {
            let dir = PathBuf::from(dir);
            std::fs::create_dir_all(&dir).ok();
            return dir;
        }
    }
    let dir = home_dir().join(".pickbrain");
    std::fs::create_dir_all(&dir).ok();
    dir
}

fn db_path() -> PathBuf {
    let dir = pickbrain_dir();
    dir.join("pickbrain.db")
}

fn assets_path() -> PathBuf {
    PathBuf::from(env::var("WARP_ASSETS").unwrap_or_else(|_| "assets".into()))
}

struct IngestLock {
    db: DB,
}

impl IngestLock {
    fn try_acquire(db_name: &PathBuf) -> Result<Option<Self>> {
        let db = DB::new(db_name.clone())?;
        if db.was_recreated() {
            reset_ingest_watermarks();
        }

        Self::ensure_table(&db)?;
        if Self::insert_lock(&db)? {
            return Ok(Some(Self { db }));
        }

        if let Some(pid) = Self::locked_by(&db)? {
            if !process_is_running(pid) {
                Self::clear_lock(&db, pid)?;
                if Self::insert_lock(&db)? {
                    return Ok(Some(Self { db }));
                }
            }
        }

        Ok(None)
    }

    fn ensure_table(db: &DB) -> Result<()> {
        db.execute(
            "CREATE TABLE IF NOT EXISTS pickbrain_ingest_lock(
                id INTEGER PRIMARY KEY CHECK(id = 1),
                pid INTEGER NOT NULL,
                created_ms INTEGER NOT NULL)",
        )?;
        Ok(())
    }

    fn insert_lock(db: &DB) -> Result<bool> {
        let pid = std::process::id() as i64;
        let created_ms = now_ms();
        let mut stmt = db.query(
            "INSERT OR IGNORE INTO pickbrain_ingest_lock(id, pid, created_ms)
             VALUES(1, ?1, ?2)",
        )?;
        Ok(stmt.execute((pid, created_ms))? == 1)
    }

    fn locked_by(db: &DB) -> Result<Option<u32>> {
        let mut stmt = db.query("SELECT pid FROM pickbrain_ingest_lock WHERE id = 1")?;
        let mut rows = stmt.query(())?;
        if let Some(row) = rows.next()? {
            let pid: i64 = row.get(0)?;
            if pid > 0 && pid <= u32::MAX as i64 {
                return Ok(Some(pid as u32));
            }
        }
        Ok(None)
    }

    fn clear_lock(db: &DB, pid: u32) -> Result<()> {
        let mut stmt = db.query("DELETE FROM pickbrain_ingest_lock WHERE id = 1 AND pid = ?1")?;
        stmt.execute((pid as i64,))?;
        Ok(())
    }
}

impl Drop for IngestLock {
    fn drop(&mut self) {
        let pid = std::process::id() as i64;
        if let Ok(mut stmt) =
            self.db
                .query("DELETE FROM pickbrain_ingest_lock WHERE id = 1 AND pid = ?1")
        {
            let _ = stmt.execute((pid,));
        }
    }
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as i64
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn process_is_running(pid: u32) -> bool {
    unsafe { libc::kill(pid as libc::pid_t, 0) == 0 }
}

#[cfg(windows)]
fn process_is_running(pid: u32) -> bool {
    use windows::Win32::Foundation::{CloseHandle, ERROR_INVALID_PARAMETER, WAIT_OBJECT_0};
    use windows::Win32::System::Threading::{OpenProcess, WaitForSingleObject, PROCESS_SYNCHRONIZE};
    unsafe {
        match OpenProcess(PROCESS_SYNCHRONIZE, false, pid) {
            Ok(handle) => {
                let exited = WaitForSingleObject(handle, 0) == WAIT_OBJECT_0;
                let _ = CloseHandle(handle);
                !exited
            },
            Err(error) => error.code() != windows::core::HRESULT::from_win32(ERROR_INVALID_PARAMETER.0),
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
fn process_is_running(_pid: u32) -> bool {
    true
}

const VALID_SOURCES: &[&str] = &["claude", "codex", "freehand", "gemini", "pi", "slack", "bookmarks"];

fn parse_type_filter(value: Option<&str>) -> Result<Vec<String>> {
    let value = value.filter(|v| !v.starts_with('-')).with_context(|| {
        format!("--type requires a source (choose from {})", VALID_SOURCES.join(", "))
    })?;
    value.split(',').map(|part| {
        let source = part.trim();
        anyhow::ensure!(
            VALID_SOURCES.contains(&source),
            "invalid --type value '{source}': expected one of {}",
            VALID_SOURCES.join(", ")
        );
        Ok(source.to_owned())
    }).collect()
}

fn wants_source(types: &[String], source: &str) -> bool {
    types.is_empty() || types.iter().any(|t| t == source)
}

fn run_pre_ingest_command() -> Result<()> {
    let Ok(command) = env::var("PRE_INGEST_COMMAND") else { return Ok(()); };
    if command.trim().is_empty() { return Ok(()); }
    #[cfg(windows)]
    let status = std::process::Command::new("cmd").args(["/C", &command]).status()?;
    #[cfg(not(windows))]
    let status = std::process::Command::new("sh").args(["-c", &command]).status()?;
    anyhow::ensure!(status.success(), "PRE_INGEST_COMMAND exited with {status}");
    Ok(())
}

fn needs_ingest(
    db_name: &PathBuf,
    skip_session: Option<&str>,
    stale_ms: i64,
    types: &[String],
) -> Result<bool> {
    if !db_name.exists() {
        return Ok(true);
    }

    if wants_source(types, "claude") {
        let claude_skip = skip_session
            .filter(|_| watermark::is_fresh(&watermark::claude_path(), stale_ms));
        if claude_code::has_work(claude_skip)? {
            return Ok(true);
        }
    }

    if wants_source(types, "codex") && codex::has_work() {
        return Ok(true);
    }

    if wants_source(types, "pi") {
        let pi_skip = skip_session.filter(|_| watermark::is_fresh(&watermark::pi_path(), stale_ms));
        if pi::has_work(pi_skip) {
            return Ok(true);
        }
    }

    if wants_source(types, "freehand") {
        let skip = skip_session.filter(|_| watermark::is_fresh(&watermark::freehand_path(), stale_ms));
        if freehand::has_work(skip) {
            return Ok(true);
        }
    }

    if wants_source(types, "bookmarks") && bookmarks::has_work() {
        return Ok(true);
    }

    if wants_source(types, "slack") && slack::has_work() {
        return Ok(true);
    }

    if wants_source(types, "gemini") {
        let gemini_skip = skip_session.filter(|_| watermark::is_fresh(&watermark::gemini_path(), stale_ms));
        if gemini::has_work(gemini_skip)? {
            return Ok(true);
        }
    }

    Ok(false)
}

fn warn_lookup_only(reason: impl std::fmt::Display) {
    eprintln!("warning: ingest needed but {reason}; using lookup-only mode");
}

fn reset_ingest_watermarks() {
    watermark::remove(&bookmarks::watermark_path());
    watermark::remove(&watermark::claude_path());
    watermark::remove(&watermark::codex_path());
    watermark::remove(&watermark::pi_path());
    watermark::remove(&watermark::gemini_path());
    watermark::remove(&watermark::freehand_path());
    slack::remove_watermark();
}

fn active_session_id_from_env(mut get_var: impl FnMut(&str) -> Option<String>) -> Option<String> {
    // Keep the explicit Pickbrain override first. Codex exports both names in
    // current releases, while older releases may only export one of them.
    for key in [
        "PICKBRAIN_ACTIVE_SESSION_ID",
        "CODEX_SESSION_ID",
        "CODEX_THREAD_ID",
        "PI_SESSION_ID",
        "GEMINI_SESSION_ID",
        "ANTIGRAVITY_CONVERSATION_ID",
    ] {
        if let Some(value) = get_var(key) {
            let value = value.trim();
            if !value.is_empty() {
                return Some(value.to_string());
            }
        }
    }
    get_var("FREEHAND_SESSION").filter(|s| !s.trim().is_empty())
        .map(|s| freehand::session_id_from_path(std::path::Path::new(s.trim())))
}

/// Detect the calling agent's session ID.
fn detect_active_session() -> Option<String> {
    if let Some(session_id) = active_session_id_from_env(|key| env::var(key).ok()) {
        return Some(session_id);
    }
    for key in ["PICKBRAIN_ACTIVE_SESSION_FILE", "PI_SESSION_FILE"] {
        if let Ok(value) = env::var(key) {
            let value = value.trim();
            if !value.is_empty() {
                return Some(pi::session_id_from_filename(std::path::Path::new(value)));
            }
        }
    }

    let sessions_dir = home_dir().join(".claude/sessions");
    let mut pid = std::process::id() as i32;
    while pid > 1 {
        let session_file = sessions_dir.join(format!("{pid}.json"));
        if let Ok(data) = std::fs::read_to_string(&session_file) {
            let v: serde_json::Value = serde_json::from_str(&data).ok()?;
            return v["sessionId"].as_str().map(|s| s.to_string());
        }
        pid = get_ppid(pid)?;
    }
    None
}

#[cfg(target_os = "macos")]
fn get_ppid(pid: i32) -> Option<i32> {
    let mut info: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<libc::proc_bsdinfo>() as i32;
    let ret = unsafe {
        libc::proc_pidinfo(pid, libc::PROC_PIDTBSDINFO, 0,
            &mut info as *mut _ as *mut libc::c_void, size)
    };
    if ret == size {
        let ppid = info.pbi_ppid as i32;
        if ppid > 0 { Some(ppid) } else { None }
    } else {
        None
    }
}

#[cfg(target_os = "linux")]
fn get_ppid(pid: i32) -> Option<i32> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // Field 4 (0-indexed: 3) is ppid. Fields 1 is (comm) which may contain spaces,
    // so skip past the closing paren first.
    let after_comm = stat.rfind(')')? + 2;
    let fields: Vec<&str> = stat[after_comm..].split_whitespace().collect();
    // fields[0] = state, fields[1] = ppid
    let ppid: i32 = fields.get(1)?.parse().ok()?;
    if ppid > 0 { Some(ppid) } else { None }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn get_ppid(_pid: i32) -> Option<i32> {
    None
}

#[derive(Default)]
struct IngestCounts(Vec<(&'static str, usize)>);

impl IngestCounts {
    fn total(&self) -> usize {
        self.0.iter().map(|(_, count)| count).sum()
    }

    fn summary(&self) -> String {
        self.0.iter()
            .filter(|(_, count)| *count > 0)
            .map(|(source, count)| format!("{source}: {count}"))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

fn ingest(
    db_name: &PathBuf,
    skip_session: Option<&str>,
    stale_ms: i64,
    types: &[String],
    quiet: bool,
) -> Result<IngestCounts> {
    let mut db = DB::new(db_name.clone()).unwrap();

    let want = |src: &str| types.is_empty() || types.iter().any(|t| t == src);

    if db.was_recreated() {
        reset_ingest_watermarks();
    }

    let (sessions, memories, authored, configs) = if want("claude") {
        let claude_skip = skip_session
            .filter(|_| watermark::is_fresh(&watermark::claude_path(), stale_ms));
        claude_code::ingest_claude_code(&mut db, claude_skip, quiet)?
    } else {
        (0, 0, 0, 0)
    };

    let codex_sessions = if want("codex") {
        codex::ingest_codex(&mut db, quiet)?
    } else {
        0
    };

    let pi_sessions = if want("pi") {
        let pi_skip = skip_session.filter(|_| watermark::is_fresh(&watermark::pi_path(), stale_ms));
        pi::ingest_pi(&mut db, pi_skip, quiet)?
    } else {
        0
    };

    let freehand_sessions = if want("freehand") {
        let skip = skip_session.filter(|_| watermark::is_fresh(&watermark::freehand_path(), stale_ms));
        freehand::ingest_freehand(&mut db, skip, quiet)?
    } else {
        0
    };

    let slack_conversations = if want("slack") {
        slack::ingest_slack(&mut db)?
    } else {
        0
    };

    let gemini_sessions = if want("gemini") {
        let gemini_skip = skip_session.filter(|_| watermark::is_fresh(&watermark::gemini_path(), stale_ms));
        gemini::ingest_gemini(&mut db, gemini_skip, quiet)?
    } else {
        0
    };

    let bookmark_count = if want("bookmarks") {
        bookmarks::ingest(&mut db, quiet)?
    } else {
        0
    };

    let counts = IngestCounts(vec![
        ("bookmarks", bookmark_count),
        ("claude", sessions + memories + authored + configs),
        ("codex", codex_sessions),
        ("pi", pi_sessions),
        ("freehand", freehand_sessions),
        ("slack", slack_conversations),
        ("gemini", gemini_sessions),
    ]);
    if counts.total() == 0 {
        if !quiet && log::max_level() >= LevelFilter::Debug {
            eprintln!("No new sessions to ingest.");
        }
        return Ok(counts);
    }
    if !quiet {
        if log::max_level() >= LevelFilter::Debug {
            eprintln!(
                "ingested {sessions} claude sessions, {codex_sessions} codex sessions, {pi_sessions} pi sessions, {freehand_sessions} freehand sessions, {slack_conversations} slack conversations, {gemini_sessions} gemini sessions, {memories} memory files, {authored} authored files, {configs} config files, {bookmark_count} bookmarks"
            );
        } else if log::max_level() == LevelFilter::Info
            && !PRINTED_INGEST_NOTICE.swap(true, std::sync::atomic::Ordering::Relaxed)
        {
            eprintln!("Ingesting... (run with '--log-level debug' to see messages)");
        }
    }
    Ok(counts)
}

pub(crate) fn embed_and_index(db: &DB, embedder: &Embedder, _device: &candle_core::Device) -> Result<()> {
    let _embedded = witchcraft::embed_chunks(db, embedder, None)?;
    let options = witchcraft::IndexOptions::default().force_flush();
    witchcraft::index_chunks_with_options(db, None, false, options)?;
    std::io::stderr().flush()?;
    Ok(())
}

// --- Search result data ---

#[derive(Clone)]
struct TurnMeta {
    role: String,
    timestamp: String,
    byte_offset: u64,
    byte_len: u64,
}

#[derive(Clone)]
pub(crate) struct SearchResult {
    pub(crate) timestamp: String,
    pub(crate) project: String,
    pub(crate) session_id: String,
    pub(crate) session_name: String,
    pub(crate) turn: u64,
    pub(crate) path: String,
    cwd: String,
    pub(crate) source: String,
    remote_host: String,
    pub(crate) branch: String,
    pub(crate) conv_key: String,
    slack_open: Option<SlackOpenTarget>,
    pub(crate) bodies: Vec<String>,
    pub(crate) match_idx: usize,
    turns: Vec<TurnMeta>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SlackOpenTarget {
    team_id: String,
    channel_id: String,
    root_ts: String,
    conv_key: String,
}

// A turn from the original JSONL session file
struct SessionTurn {
    role: String,
    text: String,
    timestamp: String,
}

fn read_jsonl_line(path: &str, offset: u64, len: u64) -> Option<String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).ok()?;
    f.seek(SeekFrom::Start(offset)).ok()?;
    let mut buf = vec![0u8; len as usize];
    f.read_exact(&mut buf).ok()?;
    String::from_utf8(buf).ok()
}

fn extract_pi_content_text(content: &serde_json::Value) -> Option<String> {
    if content.is_string() {
        return content.as_str().map(|s| s.to_string());
    }
    let blocks = content.as_array()?;
    let texts: Vec<&str> = blocks
        .iter()
        .filter_map(|b| match b.get("type").and_then(|t| t.as_str()) {
            Some("text") => b.get("text").and_then(|t| t.as_str()),
            Some("thinking") => b.get("thinking").and_then(|t| t.as_str()),
            _ => None,
        })
        .collect();
    if texts.is_empty() {
        None
    } else {
        Some(texts.join("\n"))
    }
}

pub(crate) fn read_turn_at(path: &str, source: &str, tm: &TurnMeta) -> Option<SessionTurn> {
    let line = read_jsonl_line(path, tm.byte_offset, tm.byte_len)?;
    let v: serde_json::Value = serde_json::from_str(&line).ok()?;

    let text = if source == "codex" {
        let payload = v.get("payload")?;
        let ptype = payload.get("type")?.as_str()?;
        if ptype == "message" {
            let text_type = match payload.get("role")?.as_str()? {
                "user" => "input_text",
                "assistant" => "output_text",
                _ => return None,
            };
            let content = payload.get("content")?.as_array()?;
            let texts: Vec<&str> = content
                .iter()
                .filter(|b| b.get("type").and_then(|t| t.as_str()) == Some(text_type))
                .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                .collect();
            texts.join("\n")
        } else if ptype == "agent_reasoning" {
            payload.get("text")?.as_str()?.to_string()
        } else {
            return None;
        }
    } else if source == "pi" {
        let content = if v.get("type").and_then(|t| t.as_str()) == Some("custom_message") {
            v.get("content")?
        } else {
            v.get("message")?.get("content")?
        };
        extract_pi_content_text(content)?
    } else if source == "freehand" {
        freehand::extract_text(&v)?
    } else if source == "gemini" {
        v.get("content").and_then(|c| c.as_str())?.to_string()
    } else {
        // Claude Code
        let msg = v.get("message")?;
        match msg.get("content")? {
            c if c.is_string() => c.as_str()?.to_string(),
            c if c.is_array() => {
                let blocks = c.as_array()?;
                blocks
                    .iter()
                    .filter(|b| b.get("type").and_then(|t| t.as_str()) == Some("text"))
                    .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                    .collect::<Vec<_>>()
                    .join("\n")
            }
            _ => return None,
        }
    };

    Some(SessionTurn {
        role: tm.role.clone(),
        text,
        timestamp: tm.timestamp.clone(),
    })
}


/// Parse a duration string like "24h", "7d", "2w" into milliseconds.
pub(crate) fn parse_since(s: &str) -> Option<i64> {
    let s = s.trim();
    let (num_str, unit) = s.split_at(s.len().saturating_sub(1));
    let n: i64 = num_str.parse().ok()?;
    let ms_per_unit = match unit {
        "h" => 3_600_000,
        "d" => 86_400_000,
        "w" => 604_800_000,
        _ => return None,
    };
    Some(n * ms_per_unit)
}

fn build_sql_filter(
    session: Option<&str>,
    branch: Option<&str>,
    exclude: &[String],
    since_ms: Option<i64>,
    types: &[String],
    dm_only: bool,
    no_dm: bool,
    unread_only: bool,
) -> Option<witchcraft::types::SqlStatementInternal> {
    build_sql_filter_with_project(
        session,
        None,
        branch,
        exclude,
        since_ms,
        types,
        dm_only,
        no_dm,
        unread_only,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_sql_filter_with_project(
    session: Option<&str>,
    project: Option<&str>,
    branch: Option<&str>,
    exclude: &[String],
    since_ms: Option<i64>,
    types: &[String],
    dm_only: bool,
    no_dm: bool,
    unread_only: bool,
) -> Option<witchcraft::types::SqlStatementInternal> {
    use witchcraft::types::*;
    let mut conditions: Vec<SqlStatementInternal> = Vec::new();
    if let Some(proj) = project {
        conditions.push(SqlStatementInternal {
            statement_type: SqlStatementType::Condition,
            condition: Some(SqlConditionInternal {
                key: "$.project".to_string(),
                operator: SqlOperator::Equals,
                value: Some(SqlValue::String(proj.to_string())),
            }),
            logic: None,
            statements: None,
        });
    }
    if let Some(id) = session {
        let name = id.strip_prefix('#').unwrap_or(id);
        let thread_ts = name.strip_prefix("thr:").unwrap_or(name);
        let thread_like = format!("%-{thread_ts}");
        conditions.push(SqlStatementInternal {
            statement_type: SqlStatementType::Group,
            condition: None,
            logic: Some(SqlLogic::Or),
            statements: Some(vec![
                SqlStatementInternal {
                    statement_type: SqlStatementType::Condition,
                    condition: Some(SqlConditionInternal {
                        key: "$.session_id".to_string(),
                        operator: SqlOperator::Equals,
                        value: Some(SqlValue::String(id.to_string())),
                    }),
                    logic: None,
                    statements: None,
                },
                SqlStatementInternal {
                    statement_type: SqlStatementType::Condition,
                    condition: Some(SqlConditionInternal {
                        key: "$.channel_id".to_string(),
                        operator: SqlOperator::Equals,
                        value: Some(SqlValue::String(id.to_string())),
                    }),
                    logic: None,
                    statements: None,
                },
                SqlStatementInternal {
                    statement_type: SqlStatementType::Condition,
                    condition: Some(SqlConditionInternal {
                        key: "$.channel_name".to_string(),
                        operator: SqlOperator::Equals,
                        value: Some(SqlValue::String(name.to_string())),
                    }),
                    logic: None,
                    statements: None,
                },
                SqlStatementInternal {
                    statement_type: SqlStatementType::Condition,
                    condition: Some(SqlConditionInternal {
                        key: "$.conv_key".to_string(),
                        operator: SqlOperator::Like,
                        value: Some(SqlValue::String(thread_like)),
                    }),
                    logic: None,
                    statements: None,
                },
            ]),
        });
    }
    if let Some(br) = branch {
        conditions.push(SqlStatementInternal {
            statement_type: SqlStatementType::Condition,
            condition: Some(SqlConditionInternal {
                key: "$.branch".to_string(),
                operator: SqlOperator::Equals,
                value: Some(SqlValue::String(br.to_string())),
            }),
            logic: None,
            statements: None,
        });
    }
    for id in exclude {
        conditions.push(SqlStatementInternal {
            statement_type: SqlStatementType::Condition,
            condition: Some(SqlConditionInternal {
                key: "$.session_id".to_string(),
                operator: SqlOperator::IsNot,
                value: Some(SqlValue::String(id.clone())),
            }),
            logic: None,
            statements: None,
        });
    }
    if let Some(ms) = since_ms {
        let cutoff_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64
            - ms / 1000;
        let cutoff_dt = chrono::DateTime::from_timestamp(cutoff_secs, 0).unwrap();
        let cutoff_iso = cutoff_dt.to_rfc3339();
        conditions.push(SqlStatementInternal {
            statement_type: SqlStatementType::Condition,
            condition: Some(SqlConditionInternal {
                key: "date".to_string(),
                operator: SqlOperator::GreaterThanOrEquals,
                value: Some(SqlValue::String(cutoff_iso)),
            }),
            logic: None,
            statements: None,
        });
    }
    if !types.is_empty() {
        if types.len() == 1 {
            conditions.push(SqlStatementInternal {
                statement_type: SqlStatementType::Condition,
                condition: Some(SqlConditionInternal {
                    key: "$.source".to_string(),
                    operator: SqlOperator::Equals,
                    value: Some(SqlValue::String(types[0].clone())),
                }),
                logic: None,
                statements: None,
            });
        } else {
            let stmts: Vec<SqlStatementInternal> = types
                .iter()
                .map(|t| SqlStatementInternal {
                    statement_type: SqlStatementType::Condition,
                    condition: Some(SqlConditionInternal {
                        key: "$.source".to_string(),
                        operator: SqlOperator::Equals,
                        value: Some(SqlValue::String(t.clone())),
                    }),
                    logic: None,
                    statements: None,
                })
                .collect();
            conditions.push(SqlStatementInternal {
                statement_type: SqlStatementType::Group,
                condition: None,
                logic: Some(SqlLogic::Or),
                statements: Some(stmts),
            });
        }
    }
    if dm_only {
        conditions.push(SqlStatementInternal {
            statement_type: SqlStatementType::Condition,
            condition: Some(SqlConditionInternal {
                key: "$.is_dm".to_string(),
                operator: SqlOperator::Equals,
                value: Some(SqlValue::Number(1.0)),
            }),
            logic: None,
            statements: None,
        });
    } else if no_dm {
        conditions.push(SqlStatementInternal {
            statement_type: SqlStatementType::Condition,
            condition: Some(SqlConditionInternal {
                key: "$.is_dm".to_string(),
                operator: SqlOperator::Equals,
                value: Some(SqlValue::Number(0.0)),
            }),
            logic: None,
            statements: None,
        });
    }
    if unread_only {
        conditions.push(SqlStatementInternal {
            statement_type: SqlStatementType::Condition,
            condition: Some(SqlConditionInternal {
                key: "$.has_unread".to_string(),
                operator: SqlOperator::Equals,
                value: Some(SqlValue::Number(1.0)),
            }),
            logic: None,
            statements: None,
        });
    }
    if conditions.is_empty() {
        None
    } else if conditions.len() == 1 {
        Some(conditions.remove(0))
    } else {
        Some(SqlStatementInternal {
            statement_type: SqlStatementType::Group,
            condition: None,
            logic: Some(SqlLogic::And),
            statements: Some(conditions),
        })
    }
}

fn parse_search_results(
    results: Vec<(f32, String, Vec<String>, u32, String)>,
) -> Vec<SearchResult> {
    results
        .into_iter()
        .map(|(_score, metadata, bodies, sub_idx, date)| {
            let meta: serde_json::Value = serde_json::from_str(&metadata).unwrap_or_default();
            let remote_host = remote_host_from_metadata(&meta);
            let idx = (sub_idx as usize).min(bodies.len().saturating_sub(1));
            let turns_arr: Vec<TurnMeta> = meta["turns"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .map(|v| TurnMeta {
                            role: v["role"].as_str().unwrap_or("").to_string(),
                            timestamp: v["timestamp"].as_str().unwrap_or("").to_string(),
                            byte_offset: v["off"].as_u64().unwrap_or(0),
                            byte_len: v["len"].as_u64().unwrap_or(0),
                        })
                        .collect()
                })
                .unwrap_or_default();
            SearchResult {
                timestamp: format_date(&date),
                project: meta["project"].as_str().unwrap_or("").to_string(),
                session_id: meta["session_id"].as_str().unwrap_or("").to_string(),
                session_name: meta["session_name"].as_str().unwrap_or("").to_string(),
                turn: meta["turn"].as_u64().unwrap_or(0),
                path: meta["path"].as_str().unwrap_or("").to_string(),
                cwd: meta["cwd"].as_str().unwrap_or("").to_string(),
                source: meta["source"].as_str().unwrap_or("claude").to_string(),
                remote_host,
                branch: meta["branch"].as_str().unwrap_or("").to_string(),
                conv_key: meta["conv_key"].as_str().unwrap_or("").to_string(),
                slack_open: slack_open_target_from_metadata(&meta),
                bodies,
                match_idx: idx,
                turns: turns_arr,
            }
        })
        .collect()
}

fn remote_host_from_metadata(meta: &serde_json::Value) -> String {
    let host = meta["remote_host"].as_str().unwrap_or("").to_string();
    if !host.is_empty() {
        return host;
    }
    if meta["source"].as_str() == Some("codex") {
        if let Some(path) = meta["path"].as_str() {
            if let Some(host) = codex::remote_origin_for_path(std::path::Path::new(path)) {
                return host;
            }
        }
    }
    host
}

fn run_search(
    db_name: &PathBuf,
    assets: &PathBuf,
    q: &str,
    session: Option<&str>,
    branch: Option<&str>,
    exclude: &[String],
    since_ms: Option<i64>,
    types: &[String],
    num_results: usize,
    dm_only: bool,
    no_dm: bool,
    unread_only: bool,
) -> Result<(Vec<SearchResult>, u128)> {
    let device = witchcraft::make_device();
    let embedder = witchcraft::Embedder::new(&device, assets)?;
    let db = match DB::new_reader(db_name.clone()) {
        Ok(db) => db,
        Err(e) => {
            eprintln!(
                "warning: lookup-only mode could not open {}: {e}",
                db_name.display()
            );
            return Ok((Vec::new(), 0));
        }
    };
    let sql_filter = build_sql_filter(session, branch, exclude, since_ms, types, dm_only, no_dm, unread_only);
    let effective_limit = if num_results == 0 { usize::MAX } else { num_results };
    let now = std::time::Instant::now();
    let results = if q.is_empty() {
        use witchcraft::sql_generator::build_filter_sql_and_params;
        let (filter_sql, params) = build_filter_sql_and_params(sql_filter.as_ref())?;
        let where_clause = if filter_sql.is_empty() { String::new() } else { format!("WHERE {filter_sql}") };
        let limit_clause = if num_results == 0 { String::new() } else { " LIMIT ?".to_string() };
        let sql = format!(
            "SELECT metadata, body, lens, date FROM document {where_clause} ORDER BY date DESC{limit_clause}",
        );
        let mut stmt = db.query(&sql)?;
        let mut param_refs: Vec<&dyn rusqlite::ToSql> = params.iter().map(|p| &**p as &dyn rusqlite::ToSql).collect();
        let limit = num_results as i64;
        if num_results > 0 {
            param_refs.push(&limit);
        }
        let rows: Vec<(f32, String, Vec<String>, u32, String)> = stmt
            .query_map(param_refs.as_slice(), |row| {
                let metadata: String = row.get(0)?;
                let body: String = row.get(1)?;
                let lens_str: String = row.get(2)?;
                let date: String = row.get(3)?;
                let lens: Vec<usize> = lens_str.split(',').map(|x| x.parse::<usize>().unwrap_or(0)).collect();
                let bodies: Vec<String> = witchcraft::split_by_codepoints(&body, &lens)
                    .into_iter().map(|s| s.to_string()).collect();
                Ok((0.0f32, metadata, bodies, 0u32, date))
            })?
            .filter_map(|r| r.ok())
            .collect();
        rows
    } else {
        witchcraft::search(
            &db,
            Some(&embedder),
            &mut witchcraft::EmbeddingsCache::new(1),
            q,
            0.5,
            effective_limit,
            true,
            sql_filter.as_ref(),
        )?
    };
    let search_ms = now.elapsed().as_millis();
    Ok((parse_search_results(results), search_ms))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_search_with(
    db: &DB,
    embedder: &Embedder,
    cache: &mut witchcraft::EmbeddingsCache,
    q: &str,
    session: Option<&str>,
    project: Option<&str>,
    branch: Option<&str>,
    exclude: &[String],
    since_ms: Option<i64>,
    types: &[String],
    num_results: usize,
    dm_only: bool,
    no_dm: bool,
    unread_only: bool,
) -> Result<(Vec<SearchResult>, u128)> {
    let sql_filter = build_sql_filter_with_project(
        session,
        project,
        branch,
        exclude,
        since_ms,
        types,
        dm_only,
        no_dm,
        unread_only,
    );
    let effective_limit = if num_results == 0 { usize::MAX } else { num_results };
    let now = std::time::Instant::now();
    let results = witchcraft::search(
        db,
        Some(embedder),
        cache,
        q,
        0.5,
        effective_limit,
        true,
        sql_filter.as_ref(),
    )?;
    let search_ms = now.elapsed().as_millis();
    Ok((parse_search_results(results), search_ms))
}

// --- TUI ---

enum View {
    List,
    Detail(usize),
}

fn search_tui(
    db_name: &PathBuf,
    assets: &PathBuf,
    q: Option<&str>,
    session: Option<&str>,
    branch: Option<&str>,
    exclude: &[String],
    since_ms: Option<i64>,
    types: &[String],
    num_results: usize,
    dm_only: bool,
    no_dm: bool,
    unread_only: bool,
) -> Result<Option<BranchSession>> {
    let device = witchcraft::make_device();
    let embedder = witchcraft::Embedder::new(&device, assets)?;
    let db = match DB::new_reader(db_name.clone()) {
        Ok(db) => db,
        Err(e) => {
            eprintln!(
                "warning: lookup-only mode could not open {}: {e}",
                db_name.display()
            );
            return Ok(None);
        }
    };
    let mut tui_cache = witchcraft::EmbeddingsCache::new(1);
    let (mut results, mut search_ms) = match q {
        Some(q) if !q.is_empty() => {
            run_search_with(&db, &embedder, &mut tui_cache, q, session, None, branch, exclude, since_ms, types, 10, dm_only, no_dm, unread_only)?
        }
        Some(_) => {
            // Empty query with filters: use filter-only search
            run_search(db_name, assets, "", session, branch, exclude, since_ms, types, num_results, dm_only, no_dm, unread_only)?
        }
        None => {
            (find_recent_sessions(db_name, branch)?, 0)
        }
    };
    if results.is_empty() {
        eprintln!("no results");
        return Ok(None);
    }
    let mut active_query = q.unwrap_or("sessions").to_string();

    use crossterm::event::{self, Event, KeyCode, KeyModifiers};
    use crossterm::terminal::{
        disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
    };
    use ratatui::backend::CrosstermBackend;
    use ratatui::layout::{Constraint, Direction, Layout};
    use ratatui::style::{Color, Modifier, Style};
    use ratatui::text::{Line, Span};
    use ratatui::widgets::{ListState, Paragraph, Wrap};
    use ratatui::Terminal;

    enable_raw_mode()?;
    let mut stdout = std::io::stdout();
    crossterm::execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let mut view = View::List;
    let mut selected: usize = 0;
    let mut list_state = ListState::default();
    list_state.select(Some(0));
    let mut scroll_offset: usize = 0;
    let mut resume_session: Option<BranchSession> = None;
    let mut bookmark_to_open = None;
    let mut slack_to_open: Option<SlackOpenTarget> = None;
    let mut confirm_resume: Option<BranchSession> = None;
    let mut searching = false;
    let mut search_filter = String::new();
    let mut saved_search: Option<(String, Vec<SearchResult>, u128)> = None;
    struct DetailState {
        result_idx: usize,
        turns: Vec<SessionTurn>,
        highlight: usize,
    }
    let mut detail_cache: Option<DetailState> = None;

    loop {
        if selected >= results.len() {
            selected = results.len().saturating_sub(1);
        }
        list_state.select(if results.is_empty() { None } else { Some(selected) });

        terminal.draw(|f| {
            let area = f.area();
            let show_footer = confirm_resume.is_some() && matches!(view, View::Detail(_));
            let show_search = searching || !search_filter.is_empty();
            let current_result = match view {
                View::List => results.get(selected),
                View::Detail(idx) => results.get(idx),
            };
            let can_open_slack = current_result.and_then(|r| r.slack_open.as_ref()).is_some();
            let can_resume = current_result.map(can_resume_result).unwrap_or(false);
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints(if show_footer {
                    vec![Constraint::Length(2), Constraint::Length(if show_search { 1 } else { 0 }), Constraint::Min(0), Constraint::Length(1)]
                } else {
                    vec![Constraint::Length(2), Constraint::Length(if show_search { 1 } else { 0 }), Constraint::Min(0), Constraint::Length(0)]
                })
                .split(area);

            // Header
            let help_text = if searching {
                "type to search  ⏎ done  esc undo"
            } else {
                match view {
                    View::List => "↑↓/jk navigate  ⏎ open  / search  q quit",
                    View::Detail(_) if current_result.is_some_and(|r| r.source == "bookmarks") => {
                        "↑↓/jk scroll  r open bookmark  / search  esc back  q quit"
                    }
                    View::Detail(_) if can_open_slack => {
                        "↑↓/jk scroll  r open slack  / search  esc back  q quit"
                    }
                    View::Detail(_) if current_result.is_some_and(|r| !r.remote_host.is_empty()) => {
                        "↑↓/jk scroll  r SSH instructions  / search  esc back  q quit"
                    }
                    View::Detail(_) if can_resume => {
                        "↑↓/jk scroll  r resume  / search  esc back  q quit"
                    }
                    View::Detail(_) => "↑↓/jk scroll  / search  esc back  q quit",
                }
            };
            let stats = if search_ms > 0 {
                format!("  {} results  {} ms  ", results.len(), search_ms)
            } else {
                format!("  {} sessions  ", results.len())
            };
            let header = Paragraph::new(Line::from(vec![
                Span::styled(
                    format!("[[ {} ]]", active_query),
                    Style::default()
                        .fg(Color::Rgb(0, 255, 0))
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    stats,
                    Style::default().fg(Color::DarkGray),
                ),
                Span::styled(help_text, Style::default().fg(Color::DarkGray)),
            ]));
            f.render_widget(header, chunks[0]);

            // Search input bar
            if show_search {
                let bar_style = if searching {
                    Style::default().bg(Color::DarkGray)
                } else {
                    Style::default()
                };
                let search_bar = Paragraph::new(Line::from(vec![
                    Span::styled("/ ", Style::default().fg(if searching { Color::White } else { Color::DarkGray })),
                    Span::styled(
                        &search_filter,
                        Style::default().fg(Color::White).add_modifier(Modifier::BOLD),
                    ),
                    if searching {
                        Span::styled("_", Style::default().fg(Color::DarkGray))
                    } else {
                        Span::raw("")
                    },
                ])).style(bar_style);
                f.render_widget(search_bar, chunks[1]);
            }

            let content_area = chunks[2];
            let footer_area = chunks[3];

            // Footer: resume confirmation
            if show_footer {
                let cr = confirm_resume.as_ref().unwrap();
                let cwd = if !cr.cwd.is_empty() { &cr.cwd } else { "?" };
                let sid = &cr.session_id;
                let src = &cr.source;
                let prompt = if cr.remote_host.is_empty() {
                    format!(" Exit pickbrain and resume {src} session {sid} in {cwd}? ")
                } else {
                    format!(" Exit pickbrain and show SSH instructions for {src} session {sid} on {}? ", cr.remote_host)
                };
                let footer = Paragraph::new(Line::from(vec![
                    Span::styled(
                        prompt,
                        Style::default()
                            .fg(Color::Yellow)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        "(Y/n)",
                        Style::default().add_modifier(Modifier::BOLD),
                    ),
                ]));
                f.render_widget(footer, footer_area);
            }

            match view {
                View::List => {
                    let width = content_area.width as usize;
                    let items: Vec<ratatui::widgets::ListItem> = results
                        .iter()
                        .map(|r| {
                            let preview_idx = if r.match_idx == 0 && r.bodies.len() > 1 {
                                1
                            } else {
                                r.match_idx
                            };
                            let raw_preview = first_line(&r.bodies[preview_idx]);
                            let preview = strip_body_prefix(&raw_preview);
                            let matched_tm = if r.match_idx > 0 {
                                r.turns.get(r.match_idx - 1)
                            } else {
                                r.turns.first()
                            };
                            let ts = matched_tm
                                .filter(|tm| !tm.timestamp.is_empty())
                                .map(|tm| format_date(&tm.timestamp))
                                .unwrap_or_else(|| r.timestamp.clone());
                            let mut meta_spans = session_meta_spans(
                                &ts, &r.project, &r.session_id, &r.session_name, &r.source, &r.branch, &r.conv_key,
                            );
                            if !r.remote_host.is_empty() {
                                meta_spans.push(Span::styled(
                                    format!("  from {}", r.remote_host),
                                    Style::default().fg(Color::Yellow),
                                ));
                            }
                            if r.path.ends_with(".md") {
                                meta_spans.push(Span::styled(
                                    format!("  {}", r.path),
                                    Style::default().fg(Color::Yellow),
                                ));
                            }
                            if !r.session_id.is_empty() {
                                meta_spans.push(Span::styled(
                                    format!("  turn {}", r.turn),
                                    Style::default().fg(Color::DarkGray),
                                ));
                            }
                            let match_role = matched_tm.map(|tm| tm.role.as_str()).unwrap_or("");
                            let role_prefix = if r.source == "slack" {
                                String::new()
                            } else if match_role == "user" {
                                "[User] ".to_string()
                            } else if match_role == "assistant" {
                                format!("{} ", role_label(&r.source))
                            } else {
                                String::new()
                            };
                            ratatui::widgets::ListItem::new(vec![
                                Line::from(meta_spans),
                                Line::from(vec![
                                    Span::styled(
                                        format!("  {role_prefix}"),
                                        Style::default().fg(if match_role == "user" {
                                            Color::Rgb(0, 255, 0)
                                        } else {
                                            Color::Cyan
                                        }),
                                    ),
                                    Span::raw(truncate(&preview, width.saturating_sub(4 + role_prefix.len()))),
                                ]),
                                Line::from(""),
                            ])
                        })
                        .collect();

                    let highlight = if searching {
                        Style::default()
                    } else {
                        Style::default()
                            .bg(Color::DarkGray)
                            .add_modifier(Modifier::BOLD)
                    };
                    let list = ratatui::widgets::List::new(items).highlight_style(highlight);
                    f.render_stateful_widget(list, content_area, &mut list_state);
                }
                View::Detail(idx) => {
                    let r = &results[idx];
                    let mut lines: Vec<Line> = Vec::new();

                    // Session header
                    lines.push(Line::from(vec![
                        Span::styled(
                            format!("{} ", r.timestamp),
                            Style::default().fg(Color::Green),
                        ),
                        Span::styled(&r.project, Style::default().fg(Color::Cyan)),
                    ]));
                    if !r.session_id.is_empty() {
                        let mut session_spans = vec![
                            Span::styled(&r.session_id, Style::default().fg(Color::Magenta)),
                        ];
                        if !r.session_name.is_empty() {
                            session_spans.push(Span::styled(
                                format!("  \"{}\"", r.session_name),
                                Style::default().fg(Color::White),
                            ));
                        }
                        session_spans.push(Span::styled(
                            format!("  turn {}", r.turn),
                            Style::default().fg(Color::DarkGray),
                        ));
                        if !r.branch.is_empty() {
                            session_spans.push(Span::styled(
                                format!("  {}", r.branch),
                                Style::default().fg(Color::Yellow),
                            ));
                        }
                        if !r.remote_host.is_empty() {
                            session_spans.push(Span::styled(
                                format!("  downloaded from {}", r.remote_host),
                                Style::default().fg(Color::Yellow),
                            ));
                        }
                        lines.push(Line::from(session_spans));
                    }
                    lines.push(Line::from(""));

                    // If we have a JSONL path and a session, show the real conversation
                    let dw = detail_cache
                        .as_ref()
                        .filter(|dw| dw.result_idx == idx);

                    if let Some(dw) = dw {
                        for (i, turn) in dw.turns.iter().enumerate() {
                            let is_highlight = i == dw.highlight;
                            let role_style = if turn.role == "user" {
                                Style::default()
                                    .fg(Color::Rgb(0, 255, 0))
                                    .add_modifier(Modifier::BOLD)
                            } else {
                                Style::default()
                                    .fg(Color::Cyan)
                                    .add_modifier(Modifier::BOLD)
                            };
                            let role_prefix = if r.source == "slack" {
                                String::new()
                            } else if turn.role == "user" {
                                "[User] ".to_string()
                            } else {
                                format!("{} ", role_label(&r.source))
                            };
                            lines.push(Line::from(vec![
                                Span::styled(role_prefix, role_style),
                                Span::styled(
                                    format_date(&turn.timestamp),
                                    Style::default().fg(Color::DarkGray),
                                ),
                            ]));
                            let text_style = if is_highlight {
                                Style::default().fg(Color::White)
                            } else {
                                Style::default().fg(Color::DarkGray)
                            };
                            for line in turn.text.lines() {
                                lines.push(Line::styled(format!("  {line}"), text_style));
                            }
                            lines.push(Line::from(""));
                        }
                    } else {
                        // Fallback: show indexed bodies (for .md files etc.)
                        for (i, chunk) in r.bodies.iter().enumerate() {
                            let style = if i == r.match_idx {
                                Style::default().add_modifier(Modifier::BOLD)
                            } else {
                                Style::default().fg(Color::DarkGray)
                            };
                            for line in chunk.lines().filter(|l| !l.is_empty()) {
                                lines.push(Line::styled(format!("  {line}"), style));
                            }
                            lines.push(Line::from(""));
                        }
                    }

                    let detail = Paragraph::new(lines)
                        .wrap(Wrap { trim: false })
                        .scroll((scroll_offset as u16, 0));
                    f.render_widget(detail, content_area);
                }
            }
        })?;

        if let Event::Key(key) = event::read()? {
            // Search mode: live-search as the user types
            if searching {
                match (key.code, key.modifiers) {
                    (KeyCode::Esc, _) => {
                        searching = false;
                        search_filter.clear();
                        if let Some((q, r, ms)) = saved_search.take() {
                            active_query = q;
                            results = r;
                            search_ms = ms;
                            selected = 0;
                            detail_cache = None;
                            view = View::List;
                        }
                        continue;
                    }
                    (KeyCode::Enter, _) => {
                        searching = false;
                        saved_search = None;
                        continue;
                    }
                    (KeyCode::Down, _) | (KeyCode::Up, _) => {
                        searching = false;
                        saved_search = None;
                        view = View::List;
                        continue;
                    }
                    (KeyCode::Char('c'), KeyModifiers::CONTROL) => break,
                    (KeyCode::Backspace, _) => {
                        search_filter.pop();
                        if search_filter.chars().count() >= 3 && search_filter != active_query {
                            if let Ok((new_results, ms)) = run_search_with(
                                &db, &embedder, &mut tui_cache, &search_filter, session, None, branch, exclude, since_ms, types, 10, dm_only, no_dm, unread_only,
                            ) {
                                active_query = search_filter.clone();
                                results = new_results;
                                search_ms = ms;
                                selected = 0;
                                detail_cache = None;
                                view = View::List;
                            }
                        } else if search_filter.is_empty() {
                            if let Some((ref q, ref r, ms)) = saved_search {
                                active_query = q.clone();
                                results = r.clone();
                                search_ms = ms;
                                selected = 0;
                                detail_cache = None;
                                view = View::List;
                            }
                        }
                        continue;
                    }
                    (KeyCode::Char(c), _) => {
                        search_filter.push(c);
                        if search_filter.chars().count() >= 3 && search_filter != active_query {
                            if let Ok((new_results, ms)) = run_search_with(
                                &db, &embedder, &mut tui_cache, &search_filter, session, None, branch, exclude, since_ms, types, 10, dm_only, no_dm, unread_only,
                            ) {
                                active_query = search_filter.clone();
                                results = new_results;
                                search_ms = ms;
                                selected = 0;
                                detail_cache = None;
                                view = View::List;
                            }
                        }
                        continue;
                    }
                    _ => { continue; }
                }
            }

            match (&view, key.code, key.modifiers) {
                (_, KeyCode::Char('q') | KeyCode::Esc, _) if confirm_resume.is_some() => {
                    confirm_resume = None;
                }
                (View::Detail(_), KeyCode::Char('q') | KeyCode::Esc, _) => {
                    view = View::List;
                }
                (View::List, KeyCode::Char('q'), _) => break,
                (View::List, KeyCode::Esc, _) => break,
                (_, KeyCode::Char('c'), KeyModifiers::CONTROL) => break,
                (_, KeyCode::Char('f'), KeyModifiers::CONTROL) |
                (_, KeyCode::Char('/'), _) => {
                    searching = true;
                    search_filter.clear();
                    saved_search = Some((active_query.clone(), results.clone(), search_ms));
                }
                #[cfg(unix)]
                (_, KeyCode::Char('z'), KeyModifiers::CONTROL) => {
                    disable_raw_mode()?;
                    crossterm::execute!(
                        std::io::stdout(),
                        LeaveAlternateScreen,
                        crossterm::cursor::Show
                    )?;
                    unsafe { libc::raise(libc::SIGTSTP); }
                    enable_raw_mode()?;
                    crossterm::execute!(
                        std::io::stdout(),
                        EnterAlternateScreen,
                        crossterm::cursor::Hide
                    )?;
                    terminal.clear()?;
                }

                // List view
                (View::List, KeyCode::Down | KeyCode::Char('j'), _) => {
                    if selected + 1 < results.len() {
                        selected += 1;
                        list_state.select(Some(selected));
                    }
                }
                (View::List, KeyCode::Up | KeyCode::Char('k'), _) => {
                    if selected > 0 {
                        selected -= 1;
                        list_state.select(Some(selected));
                    }
                }
                (View::List, KeyCode::Enter, _) => {
                    if selected < results.len() {
                        let r = &results[selected];
                        if !r.session_id.is_empty() && !r.path.is_empty() && !r.turns.is_empty() {
                            let mi = if r.match_idx > 0 { r.match_idx - 1 } else { 0 };
                            let mut turns = Vec::new();
                            for (turn_idx, tm) in r.turns.iter().enumerate() {
                                if let Some(turn) = read_or_indexed_turn(r, turn_idx, tm) {
                                    turns.push(turn);
                                }
                            }
                            let mut pre_lines: usize = if r.session_id.is_empty() { 2 } else { 3 };
                            for t in &turns[..mi.min(turns.len())] {
                                pre_lines += 2 + t.text.lines().count();
                            }
                            scroll_offset = pre_lines;
                            detail_cache = Some(DetailState {
                                result_idx: selected,
                                turns,
                                highlight: mi,
                            });
                        } else {
                            scroll_offset = 0;
                            detail_cache = None;
                        }
                        view = View::Detail(selected);
                    }
                }

                // Detail view
                (View::Detail(_), KeyCode::Down | KeyCode::Char('j'), _) => {
                    scroll_offset = scroll_offset.saturating_add(1);
                }
                (View::Detail(_), KeyCode::Up | KeyCode::Char('k'), _) => {
                    scroll_offset = scroll_offset.saturating_sub(1);
                }
                (View::Detail(idx), KeyCode::Char('r'), _) => {
                    let r = &results[*idx];
                    if r.source == "bookmarks" {
                        bookmark_to_open = Some(r.session_id.clone());
                        break;
                    } else if let Some(target) = r.slack_open.clone() {
                        slack_to_open = Some(target);
                        break;
                    } else if can_resume_result(r) {
                        let cwd = if !r.cwd.is_empty() {
                            r.cwd.clone()
                        } else {
                            read_cwd_from_jsonl(&r.path, &r.source)
                                .unwrap_or_default()
                        };
                        confirm_resume = Some(BranchSession {
                            session_id: r.session_id.clone(),
                            source: r.source.clone(),
                            branch: r.branch.clone(),
                            cwd,
                            path: r.path.clone(),
                            remote_host: r.remote_host.clone(),
                        });
                    }
                }
                (View::Detail(_), KeyCode::Char('y') | KeyCode::Enter, _) => {
                    if confirm_resume.is_some() {
                        resume_session = confirm_resume.take();
                        break;
                    }
                }
                (View::Detail(_), KeyCode::Char('n'), _) => {
                    confirm_resume = None;
                }
                _ => {}
            }
        }
    }

    disable_raw_mode()?;
    crossterm::execute!(std::io::stdout(), LeaveAlternateScreen)?;
    std::io::stdout().flush()?;
    if let Some(url) = bookmark_to_open {
        open_url(&url)?;
    }
    if let Some(target) = slack_to_open {
        let url = open_slack_target(&target)?;
        eprintln!("opened {url}");
    }
    Ok(resume_session)
}

fn read_cwd_from_jsonl(path: &str, source: &str) -> Option<String> {
    if source == "freehand" {
        return freehand::read_cwd(std::path::Path::new(path));
    }
    let raw = std::fs::read_to_string(path).ok()?;
    for line in raw.lines() {
        let v: serde_json::Value = serde_json::from_str(line).ok()?;
        if source == "codex" {
            // Codex: cwd is in payload of session_meta entries
            if v.get("type").and_then(|t| t.as_str()) == Some("session_meta") {
                if let Some(cwd) = v.get("payload").and_then(|p| p.get("cwd")).and_then(|c| c.as_str()) {
                    return Some(cwd.to_string());
                }
            }
        } else if source == "pi" {
            // Pi: cwd is in the session header
            if v.get("type").and_then(|t| t.as_str()) == Some("session") {
                if let Some(cwd) = v.get("cwd").and_then(|c| c.as_str()) {
                    return Some(cwd.to_string());
                }
            }
        } else {
            // Claude: cwd is a top-level field
            if let Some(cwd) = v.get("cwd").and_then(|c| c.as_str()) {
                return Some(cwd.to_string());
            }
        }
    }
    None
}

/// Returns true only if `git status --porcelain` succeeds with empty output
/// (i.e. no staged, unstaged, or untracked changes). Returns false if not
/// in a git repo or if the tree is dirty.
fn git_working_tree_clean() -> bool {
    std::process::Command::new("git")
        .args(["status", "--porcelain"])
        .output()
        .map(|o| o.status.success() && o.stdout.is_empty())
        .unwrap_or(false)
}

fn maybe_checkout_branch(branch: &str) {
    use std::io::IsTerminal;
    if branch.is_empty() || !std::io::stderr().is_terminal() {
        return;
    }
    let current = current_git_branch().unwrap_or_default();
    if current == branch {
        return;
    }
    if !git_working_tree_clean() {
        eprintln!(
            "warning: working tree is dirty, staying on '{current}' \
             (stash or commit before switching to '{branch}')"
        );
        return;
    }
    eprint!("Switch from '{current}' to '{branch}'? [y/N] ");
    let mut answer = String::new();
    std::io::stdin().read_line(&mut answer).ok();
    if answer.trim().eq_ignore_ascii_case("y") {
        let status = std::process::Command::new("git")
            .args(["checkout", branch])
            .status();
        match status {
            Ok(s) if s.success() => {}
            Ok(_) => eprintln!("warning: git checkout '{branch}' failed, continuing on '{current}'"),
            Err(e) => eprintln!("warning: git checkout failed: {e}"),
        }
    }
}

fn launch_resume(s: &BranchSession, checkout_branch: bool) -> Result<()> {
    #[cfg(unix)]
    use std::os::unix::process::CommandExt;
    let remote_host = if !s.remote_host.is_empty() {
        Some(s.remote_host.clone())
    } else if s.source == "codex" {
        codex::remote_origin_for_path(std::path::Path::new(&s.path))
    } else {
        None
    };
    if let Some(host) = remote_host {
        println!("\nSession {} is on {host}. SSH to that host to resume it:\n{}", s.session_id, remote_ssh_command(&host));
        return Ok(());
    }
    if !s.cwd.is_empty() {
        let _ = std::env::set_current_dir(&s.cwd);
    }
    if checkout_branch {
        maybe_checkout_branch(&s.branch);
    }
    let session_id = &s.session_id;
    let (program, args) = if s.source == "codex" {
        ("codex", ["resume", session_id.as_str()])
    } else if s.source == "pi" {
        ("pi", ["--session", session_id.as_str()])
    } else if s.source == "freehand" {
        ("freehand", ["--resume", session_id.as_str()])
    } else {
        ("claude", ["--resume", session_id.as_str()])
    };
    eprintln!("Resuming {program} session {session_id}...");
    let mut command = std::process::Command::new(program);
    command.args(args);
    #[cfg(unix)]
    {
        Err(command.exec().into())
    }
    #[cfg(not(unix))]
    {
        let status = command.status()?;
        anyhow::ensure!(status.success(), "{program} exited with {status}");
        Ok(())
    }
}

fn shell_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\"'\"'"))
}

fn remote_ssh_command(host: &str) -> String {
    format!("ssh {}", shell_quote(host))
}

fn parse_slack_conv_key(conv_key: &str) -> Option<(String, String, bool)> {
    let (rest, is_thread) = if let Some(rest) = conv_key.strip_prefix("thr:") {
        (rest, true)
    } else if let Some(rest) = conv_key.strip_prefix("sess:") {
        (rest, false)
    } else {
        return None;
    };
    let (channel_id, ts) = rest.rsplit_once('-')?;
    if channel_id.is_empty() || ts.is_empty() {
        None
    } else {
        Some((channel_id.to_string(), ts.to_string(), is_thread))
    }
}

fn slack_open_target_from_metadata(meta: &serde_json::Value) -> Option<SlackOpenTarget> {
    if meta["source"].as_str()? != "slack" {
        return None;
    }

    let conv_key = meta["conv_key"].as_str().unwrap_or("").to_string();
    let parsed = parse_slack_conv_key(&conv_key);
    let channel_id = meta["channel_id"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| parsed.as_ref().map(|(channel_id, _, _)| channel_id.clone()))?;
    let root_ts = meta["root_ts"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| parsed.as_ref().map(|(_, ts, _)| ts.clone()))
        .unwrap_or_default();

    Some(SlackOpenTarget {
        team_id: meta["team_id"].as_str().unwrap_or("").to_string(),
        channel_id,
        root_ts,
        conv_key,
    })
}

fn slack_deep_link(team_id: &str, channel_id: &str, ts: &str) -> Option<String> {
    if team_id.is_empty() || channel_id.is_empty() || ts.is_empty() {
        None
    } else {
        Some(format!(
            "slack://channel?team={team_id}&id={channel_id}&message={ts}"
        ))
    }
}

fn slack_channel_redirect(team_id: &str, channel_id: &str) -> Option<String> {
    if channel_id.is_empty() {
        None
    } else if team_id.is_empty() {
        Some(format!("https://slack.com/app_redirect?channel={channel_id}"))
    } else {
        Some(format!(
            "https://slack.com/app_redirect?channel={channel_id}&team={team_id}"
        ))
    }
}

fn slack_thread_redirect(team_id: &str, channel_id: &str, thread_ts: &str) -> Option<String> {
    if channel_id.is_empty() || thread_ts.is_empty() {
        return None;
    }
    let base = if team_id.is_empty() {
        "https://app.slack.com/client/".to_string()
    } else {
        format!("https://app.slack.com/client/{team_id}/")
    };
    Some(format!("{base}{channel_id}/thread/{channel_id}-{thread_ts}"))
}

fn slack_open_url(target: &SlackOpenTarget) -> Option<String> {
    let is_thread = parse_slack_conv_key(&target.conv_key)
        .map(|(_, _, is_thread)| is_thread)
        .unwrap_or(false);
    if is_thread {
        slack_thread_redirect(&target.team_id, &target.channel_id, &target.root_ts)
    } else {
        slack_deep_link(&target.team_id, &target.channel_id, &target.root_ts)
            .or_else(|| slack_channel_redirect(&target.team_id, &target.channel_id))
    }
}

fn open_url(url: &str) -> Result<()> {
    #[cfg(target_os = "macos")]
    let mut command = {
        let mut cmd = std::process::Command::new("open");
        cmd.arg(url);
        cmd
    };

    #[cfg(target_os = "windows")]
    let mut command = {
        let mut cmd = std::process::Command::new("explorer");
        cmd.arg(url);
        cmd
    };

    #[cfg(all(unix, not(target_os = "macos")))]
    let mut command = {
        let mut cmd = std::process::Command::new("xdg-open");
        cmd.arg(url);
        cmd
    };

    #[cfg(not(any(unix, target_os = "windows")))]
    compile_error!("unsupported platform for open_url");

    let status = command
        .status()
        .with_context(|| format!("failed to launch opener for {url}"))?;
    if status.success() {
        Ok(())
    } else {
        anyhow::bail!("opener exited with {status} for {url}");
    }
}

fn open_slack_target(target: &SlackOpenTarget) -> Result<String> {
    let url = slack_open_url(target).context("Slack result has no openable channel URL")?;
    match open_url(&url) {
        Ok(()) => Ok(url),
        Err(_err) if url.starts_with("slack://") => {
            let fallback = slack_channel_redirect(&target.team_id, &target.channel_id)
                .context("Slack result has no browser fallback URL")?;
            open_url(&fallback).with_context(|| {
                format!("failed to open native Slack URL {url}; browser fallback also failed")
            })?;
            Ok(fallback)
        }
        Err(err) => Err(err),
    }
}

/// Extract a display tag from a Slack conv_key.
/// Thread keys (`thr:CHAN-TS`) → `thr:TS` (the thread timestamp, usable with --session).
/// Session keys (`sess:CHAN-TS`) → empty (channel + turn is sufficient).
fn slack_conv_tag(conv_key: &str) -> String {
    if let Some(rest) = conv_key.strip_prefix("thr:") {
        if let Some((_chan, ts)) = rest.split_once('-') {
            return format!("thr:{ts}");
        }
    }
    String::new()
}

fn source_label(source: &str) -> &str {
    match source {
        "bookmarks" => "bookmarks",
        "slack" => "slack",
        "codex" => "codex",
        "pi" => "pi",
        "freehand" => "freehand",
        _ => "claude",
    }
}

fn role_label(source: &str) -> &str {
    match source {
        "codex" => "[Codex]",
        "pi" => "[Pi]",
        "freehand" => "[Freehand]",
        _ => "[Claude]",
    }
}

fn strip_body_prefix(s: &str) -> &str {
    s.strip_prefix("[User] ")
        .or_else(|| s.strip_prefix("[Claude] "))
        .or_else(|| s.strip_prefix("[Codex] "))
        .or_else(|| s.strip_prefix("[Pi] "))
        .or_else(|| s.strip_prefix("[Freehand] "))
        .unwrap_or(s)
}

fn indexed_turn_text(r: &SearchResult, turn_idx: usize) -> Option<String> {
    r.bodies
        .get(turn_idx + 1)
        .map(|body| strip_body_prefix(body).trim_end().to_string())
        .filter(|text| !text.trim().is_empty())
}

fn indexed_turn(r: &SearchResult, turn_idx: usize, tm: &TurnMeta) -> Option<SessionTurn> {
    Some(SessionTurn {
        role: tm.role.clone(),
        text: indexed_turn_text(r, turn_idx)?,
        timestamp: tm.timestamp.clone(),
    })
}

fn read_or_indexed_turn(r: &SearchResult, turn_idx: usize, tm: &TurnMeta) -> Option<SessionTurn> {
    read_turn_at(&r.path, &r.source, tm)
        .filter(|turn| !turn.text.trim().is_empty())
        .or_else(|| indexed_turn(r, turn_idx, tm))
}

fn can_resume_result(r: &SearchResult) -> bool {
    !r.session_id.is_empty() && matches!(r.source.as_str(), "claude" | "codex" | "pi" | "freehand")
}

fn first_line(text: &str) -> String {
    text.lines()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("")
        .to_string()
}

fn truncate(s: &str, max: usize) -> String {
    if s.len() <= max {
        s.to_string()
    } else {
        let end = floor_char_boundary(s, max.saturating_sub(3));
        format!("{}...", &s[..end])
    }
}

fn floor_char_boundary(s: &str, index: usize) -> usize {
    let mut index = index.min(s.len());
    while !s.is_char_boundary(index) {
        index -= 1;
    }
    index
}

// --- Plain text fallback (piped output) ---

fn search_plain(
    db_name: &PathBuf,
    assets: &PathBuf,
    q: &str,
    session: Option<&str>,
    branch: Option<&str>,
    exclude: &[String],
    since_ms: Option<i64>,
    types: &[String],
    num_results: usize,
    dm_only: bool,
    no_dm: bool,
    unread_only: bool,
) -> Result<()> {
    let (results, search_ms) = run_search(db_name, assets, q, session, branch, exclude, since_ms, types, num_results, dm_only, no_dm, unread_only)?;

    let mut buf = Vec::new();
    let you = slack::cached_self_user()
        .map(|(_id, name)| format!("  (you: {name})"))
        .unwrap_or_default();
    writeln!(buf, "\n[[ {q} ]]{you}")?;
    writeln!(buf, "search completed in {search_ms} ms\n")?;
    for r in &results {
        writeln!(buf, "---")?;
        // match_idx 0 = header, turns[0] = first turn → turns[match_idx - 1]
        let matched_tm = if r.match_idx > 0 {
            r.turns.get(r.match_idx - 1)
        } else {
            r.turns.first()
        };
        let ts = matched_tm
            .filter(|tm| !tm.timestamp.is_empty())
            .map(|tm| format_date(&tm.timestamp))
            .unwrap_or_else(|| r.timestamp.clone());
        let source_label = source_label(&r.source);
        let filename = if r.path.ends_with(".md") {
            format!("  {}", r.path)
        } else {
            String::new()
        };
        let session_info = if r.source == "bookmarks" {
            format!("  bookmark {}", r.session_id)
        } else if r.source == "slack" {
            let tag = slack_conv_tag(&r.conv_key);
            format!("  {source_label} {tag}")
        } else if !r.session_id.is_empty() {
            let name_info = if !r.session_name.is_empty() {
                format!(" \"{}\"", r.session_name)
            } else {
                String::new()
            };
            format!("  {source_label} {}{name_info} turn {}", r.session_id, r.turn)
        } else {
            String::new()
        };
        let branch_info = if !r.branch.is_empty() {
            format!("  [{}]", r.branch)
        } else {
            String::new()
        };
        writeln!(buf, "{ts}  {}{filename}{session_info}{branch_info}", r.project)?;
        if !r.remote_host.is_empty() {
            writeln!(buf, "downloaded from {}", r.remote_host)?;
            writeln!(buf, "SSH there to resume: {}", remote_ssh_command(&r.remote_host))?;
        }
        if r.source == "slack" || r.turns.is_empty() || r.path.is_empty() {
            // Slack and .md files: use indexed bodies directly
            let idx = r.match_idx;
            let start = idx.saturating_sub(1);
            let end = (idx + 3).min(r.bodies.len());
            for i in start..end {
                let prefix = if i == idx { ">>>" } else { "   " };
                for line in r.bodies[i].lines().filter(|l| !l.is_empty()) {
                    writeln!(buf, "{prefix} {line}")?;
                }
            }
        } else if !r.session_id.is_empty() {
            // Claude/Codex: read turns via byte offsets
            let mi = if r.match_idx > 0 { r.match_idx - 1 } else { 0 };
            let ctx_start = mi.saturating_sub(1);
            let ctx_end = (mi + 2).min(r.turns.len());
            for i in ctx_start..ctx_end {
                let tm = &r.turns[i];
                let label = if tm.role == "user" {
                    "[User]"
                } else {
                    role_label(&r.source)
                };
                let prefix = if i == mi { ">>>" } else { "  " };
                writeln!(buf, "{prefix} {label} {}", format_date(&tm.timestamp))?;
                if let Some(turn) = read_or_indexed_turn(r, i, tm) {
                    for line in turn.text.lines().take(10) {
                        writeln!(buf, "{prefix}   {line}")?;
                    }
                }
            }
        }
    }
    if results.is_empty() {
        writeln!(buf, "no results")?;
    }
    std::io::stdout().write_all(&buf)?;
    Ok(())
}

/// Build styled spans for session metadata display. Returns `Span<'static>`
/// because all values are owned (format!/to_string), not borrowed from args.
fn session_meta_spans(
    date: &str,
    project: &str,
    session_id: &str,
    session_name: &str,
    source: &str,
    branch: &str,
    conv_key: &str,
) -> Vec<ratatui::text::Span<'static>> {
    use ratatui::style::{Color, Style};
    use ratatui::text::Span;

    let mut spans = vec![
        Span::styled(format!("{date} "), Style::default().fg(Color::Green)),
        Span::styled(project.to_string(), Style::default().fg(Color::Cyan)),
    ];
    if source == "bookmarks" {
        spans.push(Span::styled(format!("  {session_id}"), Style::default().fg(Color::Magenta)));
    } else if source == "slack" {
        let tag = slack_conv_tag(conv_key);
        spans.push(Span::styled(
            format!("  slack {tag}"),
            Style::default().fg(Color::Magenta),
        ));
    } else if !session_id.is_empty() {
        let source_label = source_label(source);
        let short_sid = if session_id.len() > 8 { &session_id[..8] } else { session_id };
        spans.push(Span::styled(
            format!("  {source_label} {short_sid}"),
            Style::default().fg(Color::Magenta),
        ));
    }
    if !session_name.is_empty() {
        spans.push(Span::styled(
            format!("  \"{session_name}\""),
            Style::default().fg(Color::White),
        ));
    }
    if !branch.is_empty() {
        spans.push(Span::styled(
            format!("  {branch}"),
            Style::default().fg(Color::Yellow),
        ));
    }
    spans
}

fn current_git_branch() -> Option<String> {
    let output = std::process::Command::new("git")
        .args(["rev-parse", "--abbrev-ref", "HEAD"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let branch = String::from_utf8(output.stdout).ok()?.trim().to_string();
    if branch.is_empty() || branch == "HEAD" {
        None
    } else {
        Some(branch)
    }
}

#[derive(Clone)]
struct BranchSession {
    session_id: String,
    source: String,
    branch: String,
    cwd: String,
    path: String,
    remote_host: String,
}


fn find_recent_sessions(db_name: &PathBuf, branch: Option<&str>) -> Result<Vec<SearchResult>> {
    let db = match DB::new_reader(db_name.clone()) {
        Ok(db) => db,
        Err(e) => {
            eprintln!(
                "warning: lookup-only mode could not open {}: {e}",
                db_name.display()
            );
            return Ok(Vec::new());
        }
    };
    let sql = if branch.is_some() {
        "SELECT metadata, body, MAX(date) as date
         FROM document
         WHERE json_extract(metadata, '$.session_id') IS NOT NULL
           AND json_extract(metadata, '$.session_id') != ''
           AND json_extract(metadata, '$.branch') = ?1
         GROUP BY json_extract(metadata, '$.session_id')
         ORDER BY date DESC
         LIMIT 200"
    } else {
        "SELECT metadata, body, MAX(date) as date
         FROM document
         WHERE json_extract(metadata, '$.session_id') IS NOT NULL
           AND json_extract(metadata, '$.session_id') != ''
         GROUP BY json_extract(metadata, '$.session_id')
         ORDER BY date DESC
         LIMIT 200"
    };
    let mut stmt = db.query(sql)?;
    let rows: Vec<(String, String, String)> = if let Some(br) = branch {
        stmt.query_map((br,), |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?
            .filter_map(|r| r.ok()).collect()
    } else {
        stmt.query_map((), |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?
            .filter_map(|r| r.ok()).collect()
    };

    let mut results = Vec::new();
    for (metadata, body, date) in &rows {
        let meta: serde_json::Value = serde_json::from_str(metadata).unwrap_or_default();
        let remote_host = remote_host_from_metadata(&meta);
        let turns_arr: Vec<TurnMeta> = meta["turns"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .map(|v| TurnMeta {
                        role: v["role"].as_str().unwrap_or("").to_string(),
                        timestamp: v["timestamp"].as_str().unwrap_or("").to_string(),
                        byte_offset: v["off"].as_u64().unwrap_or(0),
                        byte_len: v["len"].as_u64().unwrap_or(0),
                    })
                    .collect()
            })
            .unwrap_or_default();
        results.push(SearchResult {
            timestamp: format_date(date),
            project: meta["project"].as_str().unwrap_or("").to_string(),
            session_id: meta["session_id"].as_str().unwrap_or("").to_string(),
            session_name: meta["session_name"].as_str().unwrap_or("").to_string(),
            turn: meta["turn"].as_u64().unwrap_or(0),
            path: meta["path"].as_str().unwrap_or("").to_string(),
            cwd: meta["cwd"].as_str().unwrap_or("").to_string(),
            source: meta["source"].as_str().unwrap_or("claude").to_string(),
            remote_host,
            branch: meta["branch"].as_str().unwrap_or("").to_string(),
            conv_key: meta["conv_key"].as_str().unwrap_or("").to_string(),
            slack_open: slack_open_target_from_metadata(&meta),
            bodies: vec![body.clone()],
            match_idx: 0,
            turns: turns_arr,
        });
    }
    Ok(results)
}

fn format_date(iso: &str) -> String {
    let month = match iso.get(5..7) {
        Some("01") => "Jan",
        Some("02") => "Feb",
        Some("03") => "Mar",
        Some("04") => "Apr",
        Some("05") => "May",
        Some("06") => "Jun",
        Some("07") => "Jul",
        Some("08") => "Aug",
        Some("09") => "Sep",
        Some("10") => "Oct",
        Some("11") => "Nov",
        Some("12") => "Dec",
        _ => "???",
    };
    let day = iso.get(8..10).unwrap_or("??");
    let time = iso.get(11..16).unwrap_or("??:??");
    format!("{month} {day} {time}")
}

fn parse_range(s: &str) -> (usize, usize) {
    if let Some((a, b)) = s.split_once('-') {
        let start = a.parse().unwrap_or(0);
        let end = b.parse().unwrap_or(usize::MAX);
        (start, end)
    } else {
        let n = s.parse().unwrap_or(0);
        (n, n)
    }
}

pub(crate) fn filter_turn_body(body: &str, is_channel: bool, no_thinking: bool) -> Vec<String> {
    if is_channel {
        return body.lines().map(|s| s.to_string()).collect();
    }

    let lines: Vec<&str> = body
        .lines()
        .skip_while(|l| {
            l.starts_with('[')
                && !l.starts_with("[User]")
                && !l.starts_with("[Claude]")
                && !l.starts_with("[Codex]")
                && !l.starts_with("[Pi]")
                && !l.starts_with("[Freehand]")
                && !l.starts_with("[Gemini]")
                && !l.starts_with("[Thinking]")
        })
        .collect();

    if !no_thinking {
        return lines.into_iter().map(|s| s.to_string()).collect();
    }

    fn is_block_header(line: &str) -> Option<&'static str> {
        if line.starts_with("[User]") {
            Some("[User]")
        } else if line.starts_with("[Gemini]") {
            Some("[Gemini]")
        } else if line.starts_with("[Thinking]") {
            Some("[Thinking]")
        } else if line.starts_with("[Claude]") {
            Some("[Claude]")
        } else if line.starts_with("[Codex]") {
            Some("[Codex]")
        } else if line.starts_with("[Pi]") {
            Some("[Pi]")
        } else if line.starts_with("[Freehand]") {
            Some("[Freehand]")
        } else {
            None
        }
    }

    struct Block<'a> {
        tag: &'a str,
        lines: Vec<&'a str>,
    }

    let mut blocks: Vec<Block> = Vec::new();
    let mut current_block: Option<Block> = None;

    for line in lines {
        if let Some(tag) = is_block_header(line) {
            if let Some(b) = current_block.take() {
                blocks.push(b);
            }
            current_block = Some(Block {
                tag,
                lines: vec![line],
            });
        } else if let Some(ref mut b) = current_block {
            b.lines.push(line);
        } else {
            current_block = Some(Block {
                tag: "",
                lines: vec![line],
            });
        }
    }
    if let Some(b) = current_block {
        blocks.push(b);
    }

    let last_gemini_idx = blocks.iter().rposition(|b| b.tag == "[Gemini]");

    let mut result = Vec::new();
    for (idx, b) in blocks.into_iter().enumerate() {
        if b.tag == "[Thinking]" {
            continue;
        }
        if b.tag == "[Gemini]" {
            if let Some(last_idx) = last_gemini_idx {
                if idx != last_idx {
                    continue;
                }
            }
        }
        result.extend(b.lines.into_iter().map(|s| s.to_string()));
    }

    result
}

pub(crate) fn fetch_session_text(
    db: &DB,
    session_id: &str,
    turns_range: Option<&str>,
    since_ms: Option<i64>,
    no_thinking: bool,
) -> Result<String> {
    fetch_session_text_bounded(db, session_id, turns_range, since_ms, no_thinking, None, None)
}

pub(crate) fn fetch_session_text_bounded(
    db: &DB,
    session_id: &str,
    turns_range: Option<&str>,
    since_ms: Option<i64>,
    no_thinking: bool,
    default_turn_window: Option<usize>,
    max_chars: Option<usize>,
) -> Result<String> {
    use witchcraft::types::*;
    use witchcraft::sql_generator::build_filter_sql_and_params;

    let name = session_id.strip_prefix('#').unwrap_or(session_id);

    // Try as session_id first, then thread conv_key, then channel_id/channel_name
    let (turn_start, turn_end) = turns_range.map(parse_range).unwrap_or((0, usize::MAX));
    let (all_rows, is_channel) = {
        let thread_ts = name.strip_prefix("thr:").unwrap_or(name);
        let thread_like = format!("%-{thread_ts}");

        // Helper: run a filter query and return matched rows
        fn query_filter(
            db: &DB,
            filter: &SqlStatementInternal,
            order: &str,
        ) -> Result<Vec<(String, String, i64)>> {
            let (filter_sql, params) = build_filter_sql_and_params(Some(filter))?;
            let sql = format!(
                "SELECT date, body, json_extract(metadata, '$.turn') as turn
                 FROM document WHERE {filter_sql} ORDER BY {order}"
            );
            let mut stmt = db.query(&sql)?;
            let param_refs: Vec<&dyn rusqlite::ToSql> = params.iter().map(|p| &**p as &dyn rusqlite::ToSql).collect();
            let rows: Vec<(String, String, i64)> = stmt
                .query_map(param_refs.as_slice(), |row| {
                    Ok((row.get(0)?, row.get(1)?, row.get(2)?))
                })?
                .filter_map(|r| r.ok())
                .collect();
            Ok(rows)
        }

        let since_filter = since_ms.map(|ms| {
            let cutoff_secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_secs() as i64
                - ms / 1000;
            let cutoff_iso = chrono::DateTime::from_timestamp(cutoff_secs, 0)
                .unwrap()
                .to_rfc3339();
            SqlStatementInternal {
                statement_type: SqlStatementType::Condition,
                condition: Some(SqlConditionInternal {
                    key: "date".to_string(),
                    operator: SqlOperator::GreaterThanOrEquals,
                    value: Some(SqlValue::String(cutoff_iso)),
                }),
                logic: None,
                statements: None,
            }
        });

        let with_since = |base: SqlStatementInternal| match since_filter.as_ref() {
            Some(since) => SqlStatementInternal {
                statement_type: SqlStatementType::Group,
                condition: None,
                logic: Some(SqlLogic::And),
                statements: Some(vec![base, since.clone()]),
            },
            None => base,
        };

        // 1. Try as Claude/Codex/Gemini session_id
        let session_match = with_since(SqlStatementInternal {
            statement_type: SqlStatementType::Condition,
            condition: Some(SqlConditionInternal {
                key: "$.session_id".to_string(),
                operator: SqlOperator::Equals,
                value: Some(SqlValue::String(session_id.to_string())),
            }),
            logic: None,
            statements: None,
        });
        let rows = query_filter(db, &session_match, "turn")?;
        if !rows.is_empty() {
            (rows, false)
        } else {
            // 2. Try as Slack thread TS (conv_key LIKE %-<ts>)
            let thread_match = with_since(SqlStatementInternal {
                statement_type: SqlStatementType::Condition,
                condition: Some(SqlConditionInternal {
                    key: "$.conv_key".to_string(),
                    operator: SqlOperator::Like,
                    value: Some(SqlValue::String(thread_like)),
                }),
                logic: None,
                statements: None,
            });
            let rows = query_filter(db, &thread_match, "date")?;
            if !rows.is_empty() {
                (rows, true)
            } else {
                // 3. Try as channel_id/channel_name
                let channel_match = with_since(SqlStatementInternal {
                    statement_type: SqlStatementType::Group,
                    condition: None,
                    logic: Some(SqlLogic::Or),
                    statements: Some(vec![
                        SqlStatementInternal {
                            statement_type: SqlStatementType::Condition,
                            condition: Some(SqlConditionInternal {
                                key: "$.channel_id".to_string(),
                                operator: SqlOperator::Equals,
                                value: Some(SqlValue::String(name.to_string())),
                            }),
                            logic: None,
                            statements: None,
                        },
                        SqlStatementInternal {
                            statement_type: SqlStatementType::Condition,
                            condition: Some(SqlConditionInternal {
                                key: "$.channel_name".to_string(),
                                operator: SqlOperator::Equals,
                                value: Some(SqlValue::String(name.to_string())),
                            }),
                            logic: None,
                            statements: None,
                        },
                    ]),
                });
                let rows = query_filter(db, &channel_match, "turn DESC")?;
                (rows, true)
            }
        }
    };

    if all_rows.is_empty() {
        anyhow::bail!("No session or channel found for {session_id}");
    }

    let total_rows = all_rows.len();
    let first_total_turn = all_rows.first().map(|(_, _, t)| *t).unwrap_or(0);
    let last_total_turn = all_rows.last().map(|(_, _, t)| *t).unwrap_or(0);

    let rows: Vec<(String, String, i64)> = all_rows
        .into_iter()
        .filter(|(_, _, t)| (*t as usize) >= turn_start && (*t as usize) <= turn_end)
        .collect();

    if rows.is_empty() {
        anyhow::bail!(
            "Session {session_id} has turns {first_total_turn}-{last_total_turn}, but no turns matched requested range '{}'",
            turns_range.unwrap_or("")
        );
    }

    let (shown_rows, turn_truncated) = match (turns_range, default_turn_window) {
        (None, Some(max_turns)) if total_rows > max_turns => (&rows[..max_turns], true),
        _ => (&rows[..], false),
    };

    let mut buf = Vec::new();
    for (date, body, turn) in shown_rows {
        writeln!(buf, "---")?;
        if is_channel {
            writeln!(buf, "conv {}  {}", *turn, format_date(date))?;
        } else {
            writeln!(buf, "turn {}  {}", *turn, format_date(date))?;
        }
        for line in filter_turn_body(body, is_channel, no_thinking) {
            writeln!(buf, "{line}")?;
        }
    }
    if !buf.is_empty() {
        writeln!(buf, "---")?;
    }

    let mut out = String::from_utf8(buf)?;

    if let Some(limit_chars) = max_chars {
        if out.chars().count() > limit_chars {
            let byte_idx = out
                .char_indices()
                .nth(limit_chars)
                .map(|(i, _)| i)
                .unwrap_or(out.len());
            out.truncate(byte_idx);
            out.push_str(&format!(
                "\n... [Output truncated at {limit_chars} characters to conserve context tokens. Pass a narrower `turns=\"N-M\"` range (available turns: {first_total_turn}-{last_total_turn}) to `read_session` to inspect specific turns.]\n"
            ));
            return Ok(out);
        }
    }

    if turn_truncated {
        let first_shown = shown_rows.first().map(|(_, _, t)| *t).unwrap_or(0);
        let last_shown = shown_rows.last().map(|(_, _, t)| *t).unwrap_or(0);
        let next_start = last_shown + 1;
        let next_end = (next_start + (shown_rows.len() as i64) - 1).min(last_total_turn);
        out.push_str(&format!(
            "\n... [Showing {} of {total_rows} turns (turns {first_shown}-{last_shown} of {first_total_turn}-{last_total_turn}). To read more, call `read_session` with `turns=\"{next_start}-{next_end}\"` (or any `turns=\"N-M\"` range), `since=\"24h\"`/`\"7d\"`, or `include_thinking=true`.]\n",
            shown_rows.len()
        ));
    }

    Ok(out)
}

fn dump(
    db_name: &std::path::Path,
    session_id: &str,
    turns_range: Option<&str>,
    since_ms: Option<i64>,
    no_thinking: bool,
) -> Result<()> {
    let db = match DB::new_reader(db_name.to_path_buf()) {
        Ok(db) => db,
        Err(e) => {
            eprintln!(
                "warning: lookup-only mode could not open {}: {e}",
                db_name.display()
            );
            return Ok(());
        }
    };

    let output = fetch_session_text(&db, session_id, turns_range, since_ms, no_thinking)?;

    use std::io::IsTerminal;
    if std::io::stdout().is_terminal() {
        use std::process::{Command, Stdio};
        let mut pager = Command::new("less")
            .args(["-RFX"])
            .stdin(Stdio::piped())
            .spawn()?;
        pager.stdin.take().unwrap().write_all(output.as_bytes())?;
        let _ = pager.wait();
    } else {
        print!("{output}");
    }
    Ok(())
}

fn parse_log_level(val: &str) -> Option<LevelFilter> {
    match val.to_lowercase().as_str() {
        "error" => Some(LevelFilter::Error),
        "warn" => Some(LevelFilter::Warn),
        "info" => Some(LevelFilter::Info),
        "debug" => Some(LevelFilter::Debug),
        _ => None,
    }
}

fn main() -> Result<()> {
    let _ = log::set_logger(&LOGGER).map(|()| log::set_max_level(LevelFilter::Info));

    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|arg| arg == "--register") {
        return pickbrain_watch::register(args.into_iter().map(std::ffi::OsString::from));
    }
    if args.iter().any(|arg| arg == "--watch") {
        return pickbrain_watch::watch(args.into_iter().map(std::ffi::OsString::from));
    }
    if args.iter().any(|arg| arg == "--install") {
        return install::install();
    }
    let mut session_filter: Option<String> = None;
    let mut branch_filter: Option<String> = None;
    let mut exclude_sessions: Vec<String> = Vec::new();
    let mut since_ms: Option<i64> = None;
    let mut type_filter: Vec<String> = Vec::new();
    let mut num_results: Option<usize> = None;
    let mut dump_session: Option<String> = None;
    let mut turns_range: Option<String> = None;
    let mut dm_only = false;
    let mut no_dm = false;
    let mut unread_only = false;
    let mut current = false;
    let mut exclude_current = false;
    let mut quiet = false;
    let mut ingest_only = false;
    let mut is_mcp = false;
    let mut log_level: Option<LevelFilter> = None;
    let mut no_thinking = false;
    let mut query_args: Vec<&str> = Vec::new();
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                eprintln!("Usage:");
                eprintln!("  pickbrain [options] [query]");
                eprintln!("  pickbrain --install           install binary and skills (~/.local/bin, editor skill dirs)");
                eprintln!("  pickbrain --dump <session-id|channel|thr:ts> [--turns N-M] [--since T] [--no-thinking]");
                eprintln!("  pickbrain --mcp");
                eprintln!("  pickbrain --nuke");
                eprintln!("  pickbrain --ingest-only [--quiet]");
                eprintln!("  pickbrain --watch [--delay SECONDS] [--max-delay SECONDS]");
                eprintln!("  pickbrain --register [--delay SECONDS] [--max-delay SECONDS]");
                eprintln!();
                eprintln!("With no arguments, opens an interactive session browser.");
                eprintln!();
                eprintln!("Options:");
                eprintln!("  --branch NAME|.      filter by git branch (. = current)");
                eprintln!("  --current            search within the calling session");
                eprintln!("  --exclude UUID,...   exclude sessions from results");
                eprintln!("  --exclude-current    exclude the calling session");
                eprintln!("  --session ID         search within a session, channel, or thread");
                eprintln!("  --since 24h|7d|2w    only search recent history");
                eprintln!("  --type {}  filter by source", VALID_SOURCES.join(","));
                eprintln!("  --log-level LEVEL    log level: error, warn, info, debug (default: info)");
                eprintln!("  -q, --quiet          suppress ingest progress output");
                eprintln!("  --ingest-only        ingest and index, then exit without searching");
                eprintln!("  --mcp                start stdio MCP server");
                eprintln!("  -n N                 number of results (0=unlimited, default: unlimited in TUI, 20 in pipe)");
                eprintln!("  --dm                 only DMs (Slack)");
                eprintln!("  --no-dm              exclude DMs (Slack)");
                eprintln!("  --unread             only unread conversations (Slack)");
                eprintln!("  --dump ID            dump a session, channel, or thread");
                eprintln!("  --turns N-M          limit turns/conversations in dump");
                eprintln!("  --no-thinking        omit internal thinking blocks when dumping turns");
                eprintln!("  -V, --version        print version and exit");
                eprintln!();
                eprintln!("Environment:");
                eprintln!("  PICKBRAIN_DIR        override the pickbrain DB and state directory");
                eprintln!("  PRE_INGEST_COMMAND   shell command run before checking for new sessions");
                eprintln!("  EXTRA_CODEX_DIRS    colon-separated additional .codex directories");
                eprintln!("  EXTRA_CLAUDE_DIRS   colon-separated additional .claude directories");
                eprintln!("  EXTRA_FREEHAND_DIRS colon-separated additional .freehand directories");
                eprintln!("  EXTRA_PI_DIRS       colon-separated additional .pi/agent directories");
                eprintln!("  EXTRA_GEMINI_DIRS   colon-separated additional .gemini/antigravity directories");
                std::process::exit(0);
            }
            "--version" | "-V" => {
                println!("pickbrain {}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            "--mcp" => {
                is_mcp = true;
            }
            "--quiet" | "-q" => {
                quiet = true;
            }
            "--ingest-only" => {
                ingest_only = true;
            }
            "--nuke" => {
                let db_name = db_path();
                if db_name.exists() {
                    std::fs::remove_file(&db_name)?;
                    eprintln!("removed {}", db_name.display());
                } else {
                    eprintln!("no database to remove");
                }
                witchcraft::DB::remove_all_sidecars(&db_name);
                reset_ingest_watermarks();
                std::process::exit(0);
            }
            "--session" | "--channel" => {
                session_filter = iter.next().cloned();
            }
            "--branch" => {
                branch_filter = iter.next().cloned();
            }
            "--exclude" => {
                if let Some(val) = iter.next() {
                    for id in val.split(',') {
                        let id = id.trim();
                        if !id.is_empty() {
                            exclude_sessions.push(id.to_string());
                        }
                    }
                }
            }
            "--since" => {
                if let Some(val) = iter.next() {
                    match parse_since(val) {
                        Some(ms) => since_ms = Some(ms),
                        None => {
                            eprintln!("invalid --since value: {val} (use e.g. 24h, 7d, 2w)");
                            std::process::exit(1);
                        }
                    }
                }
            }
            "--type" => {
                type_filter.extend(parse_type_filter(iter.next().map(String::as_str))?);
            }
            "-n" => {
                if let Some(val) = iter.next() {
                    num_results = Some(val.parse().unwrap_or(0));
                }
            }
            "--dump" => {
                dump_session = iter.next().cloned();
            }
            "--turns" => {
                turns_range = iter.next().cloned();
            }
            "--current" => {
                current = true;
            }
            "--exclude-current" => {
                exclude_current = true;
            }
            "--dm" => {
                dm_only = true;
            }
            "--no-dm" => {
                no_dm = true;
            }
            "--unread" => {
                unread_only = true;
            }
            "--log-level" => {
                if let Some(val) = iter.next() {
                    match parse_log_level(val) {
                        Some(lvl) => log_level = Some(lvl),
                        None => {
                            eprintln!("invalid --log-level: {val} (use error, warn, info, debug)");
                            std::process::exit(1);
                        }
                    }
                } else {
                    eprintln!("--log-level requires an argument (error, warn, info, debug)");
                    std::process::exit(1);
                }
            }
            s if s.starts_with("--log-level=") => {
                let val = s.strip_prefix("--log-level=").unwrap();
                match parse_log_level(val) {
                    Some(lvl) => log_level = Some(lvl),
                    None => {
                        eprintln!("invalid --log-level: {val} (use error, warn, info, debug)");
                        std::process::exit(1);
                    }
                }
            }
            "--no-thinking" => {
                no_thinking = true;
            }
            s if s.starts_with('-') => {
                eprintln!("unknown option: {s}");
                std::process::exit(1);
            }
            _ => {
                query_args.push(arg);
            }
        }
    }

    let effective_log_level = log_level.unwrap_or(if quiet {
        LevelFilter::Warn
    } else {
        LevelFilter::Info
    });
    log::set_max_level(effective_log_level);

    // Resolve `--branch .` to the current git branch
    if branch_filter.as_deref() == Some(".") {
        branch_filter = current_git_branch();
        if branch_filter.is_none() {
            eprintln!("error: --branch . used but not in a git repo");
            std::process::exit(1);
        }
    }

    let db_name = db_path();
    let assets = assets_path();

    // Migrate DB from old location (~/.claude/pickbrain.db) before MCP or CLI dispatch
    if !pickbrain_dir_overridden() && !db_name.exists() {
        let old_db = home_dir().join(".claude/pickbrain.db");
        if old_db.exists() {
            if !is_mcp {
                eprintln!("migrating database from {} to {}", old_db.display(), db_name.display());
            }
            std::fs::rename(&old_db, &db_name).ok();
        }
    }

    if is_mcp {
        log::set_max_level(LevelFilter::Off);
        return mcp::start_server(&db_name, &assets);
    }

    use std::io::IsTerminal;
    if !quiet && std::io::stderr().is_terminal() {
        eprintln!("pickbrain {} — Copyright (c) 2026 Dropbox Inc.", env!("CARGO_PKG_VERSION"));
    }

    // Detect the calling session once — used for both ingest-skip and --current filter.
    let active_session = if ingest_only { None } else { detect_active_session() };

    if current || exclude_current {
        match &active_session {
            Some(id) => {
                if current {
                    session_filter = Some(id.clone());
                }
                if exclude_current {
                    exclude_sessions.push(id.clone());
                }
            }
            None => {
                let flag = if current { "--current" } else { "--exclude-current" };
                eprintln!("{flag}: could not detect active session");
                std::process::exit(1);
            }
        }
    }

    // Skip the active session's JSONL if its watermark is fresh (<10 min).
    // If we can't detect the active session, nothing is skipped (eager by default).
    let stale_ms = 10 * 60 * 1000;
    run_pre_ingest_command()?;
    let pending = pickbrain_dir().join("ingest.pending");
    let resume_pending = ingest_only && pending.exists();
    let mut ingested = IngestCounts::default();
    let mut indexed = false;
    if resume_pending || needs_ingest(&db_name, active_session.as_deref(), stale_ms, &type_filter)? {
        match IngestLock::try_acquire(&db_name) {
            Ok(Some(_lock)) => {
                // Watermarks can advance before embedding finishes. Retain a retry marker on failure.
                if ingest_only {
                    std::fs::write(&pending, "")?;
                }
                match ingest(&db_name, active_session.as_deref(), stale_ms, &type_filter, quiet) {
                    Ok(counts) => {
                        ingested = counts;
                        if ingested.total() > 0 || resume_pending {
                            let db_rw = DB::new(db_name.clone()).unwrap();
                            let device = witchcraft::make_device();
                            let embedder = witchcraft::Embedder::new(&device, &assets)?;
                            embed_and_index(&db_rw, &embedder, &device)?;
                            indexed = true;
                        }
                    },
                    Err(e) => {
                        return Err(e).context("ingest sessions");
                    }
                }
                if ingest_only {
                    std::fs::remove_file(&pending)?;
                }
            },
            Ok(None) => {
                if ingest_only {
                    anyhow::bail!("another pickbrain process is ingesting");
                }
                warn_lookup_only("another pickbrain process is ingesting");
            }
            Err(e) => {
                if ingest_only {
                    return Err(e).context("acquire ingestion lock");
                }
                warn_lookup_only(format!("the ingest lock could not be acquired: {e}"));
            }
        }
    }

    if ingest_only {
        let total = ingested.total();
        if total > 0 {
            let suffix = if total == 1 { "" } else { "s" };
            eprintln!("pickbrain: processed {total} document{suffix} ({})", ingested.summary());
        } else if indexed {
            eprintln!("pickbrain: completed pending indexing");
        }
        return Ok(());
    }

    let has_branch = branch_filter.is_some();
    let has_filters = session_filter.is_some() || !exclude_sessions.is_empty() || since_ms.is_some()
        || !type_filter.is_empty() || dm_only || no_dm || unread_only || current || exclude_current
        || has_branch;

    if let Some(ref sid) = dump_session {
        if let Err(e) = dump(&db_name, sid, turns_range.as_deref(), since_ms, no_thinking) {
            eprintln!("{e}");
            std::process::exit(1);
        }
    } else if !query_args.is_empty() || has_filters {
        let q = query_args.join(" ");
        if std::io::stdout().is_terminal() {
            let n = num_results.unwrap_or(0);
            if let Some(s) = search_tui(&db_name, &assets, Some(&q), session_filter.as_deref(), branch_filter.as_deref(), &exclude_sessions, since_ms, &type_filter, n, dm_only, no_dm, unread_only)? {
                launch_resume(&s, has_branch)?;
            }
        } else {
            let n = num_results.unwrap_or(20);
            search_plain(&db_name, &assets, &q, session_filter.as_deref(), branch_filter.as_deref(), &exclude_sessions, since_ms, &type_filter, n, dm_only, no_dm, unread_only)?;
        }
    } else {
        if let Some(s) = search_tui(&db_name, &assets, None, session_filter.as_deref(), branch_filter.as_deref(), &exclude_sessions, since_ms, &type_filter, 0, dm_only, no_dm, unread_only)? {
            launch_resume(&s, has_branch)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn type_filter_validates_every_source() {
        assert_eq!(parse_type_filter(Some("pi, bookmarks")).unwrap(), ["pi", "bookmarks"]);
        for value in [None, Some(""), Some("--quiet"), Some("pi,"), Some("pi,bookmark")] {
            assert!(parse_type_filter(value).is_err());
        }
        let error = parse_type_filter(Some("bookmark")).unwrap_err().to_string();
        assert!(error.contains("'bookmark'") && error.contains("bookmarks"));
    }

    #[test]
    fn ingest_summary_reports_only_active_sources() {
        let counts = IngestCounts(vec![("bookmarks", 1), ("claude", 0), ("pi", 5)]);
        assert_eq!(counts.total(), 6);
        assert_eq!(counts.summary(), "bookmarks: 1, pi: 5");
    }

    #[test]
    fn test_freehand_active_session_and_labels() {
        let session_id = active_session_id_from_env(|key| match key {
            "FREEHAND_SESSION" => Some(" /home/me/.freehand/sessions/20261217-225338-abcdef/ ".to_string()),
            _ => None,
        });
        assert_eq!(session_id.as_deref(), Some("20261217-225338-abcdef"));
        assert_eq!(source_label("freehand"), "freehand");
        assert_eq!(role_label("freehand"), "[Freehand]");
        assert_eq!(strip_body_prefix("[Freehand] Answer"), "Answer");
        assert_eq!(filter_turn_body("[freehand:repo] Title\n[Freehand] Answer", false, true), vec!["[Freehand] Answer"]);
        let overridden = active_session_id_from_env(|key| match key {
            "PICKBRAIN_ACTIVE_SESSION_ID" => Some("override".to_string()),
            "FREEHAND_SESSION" => Some("/sessions/freehand-session".to_string()),
            _ => None,
        });
        assert_eq!(overridden.as_deref(), Some("override"));
    }

    #[test]
    fn test_active_session_id_from_codex_env() {
        let session_id = active_session_id_from_env(|key| match key {
            "CODEX_SESSION_ID" => Some("  codex-session-id  ".to_string()),
            _ => None,
        });
        assert_eq!(session_id.as_deref(), Some("codex-session-id"));
    }

    #[test]
    fn test_active_session_id_supports_codex_thread_id_fallback() {
        let session_id = active_session_id_from_env(|key| match key {
            "CODEX_SESSION_ID" => Some("  ".to_string()),
            "CODEX_THREAD_ID" => Some("codex-thread-id".to_string()),
            _ => None,
        });
        assert_eq!(session_id.as_deref(), Some("codex-thread-id"));
    }

    #[test]
    fn test_active_session_id_prefers_explicit_override() {
        let session_id = active_session_id_from_env(|key| match key {
            "PICKBRAIN_ACTIVE_SESSION_ID" => Some("override".to_string()),
            "CODEX_SESSION_ID" => Some("codex-session-id".to_string()),
            _ => None,
        });
        assert_eq!(session_id.as_deref(), Some("override"));
    }

    #[test]
    fn test_format_date() {
        assert_eq!(format_date("2025-01-15T10:30:00Z"), "Jan 15 10:30");
        assert_eq!(format_date("bad"), "??? ?? ??:??");
    }

    #[test]
    fn test_remote_ssh_command() {
        assert_eq!(remote_ssh_command("remote.example"), "ssh 'remote.example'");
        assert_eq!(remote_ssh_command("host's alias"), "ssh 'host'\"'\"'s alias'");
    }

    #[test]
    fn test_session_meta_spans_preserves_formatted_date() {
        let spans = session_meta_spans("May 12 10:09", "DM", "", "", "slack", "", "");
        assert_eq!(spans[0].content.as_ref(), "May 12 10:09 ");
    }

    #[test]
    fn test_indexed_turn_text_strips_role_prefix() {
        let result = SearchResult {
            timestamp: String::new(),
            project: String::new(),
            session_id: String::new(),
            session_name: String::new(),
            turn: 0,
            path: String::new(),
            cwd: String::new(),
            source: "claude".to_string(),
            remote_host: String::new(),
            branch: String::new(),
            conv_key: String::new(),
            slack_open: None,
            bodies: vec![
                "[project] title\n".to_string(),
                "[User] run oxidize\nmore text\n".to_string(),
                "[Claude] done\n".to_string(),
            ],
            match_idx: 1,
            turns: Vec::new(),
        };
        assert_eq!(
            indexed_turn_text(&result, 0).as_deref(),
            Some("run oxidize\nmore text")
        );
        let tm = TurnMeta {
            role: "user".to_string(),
            timestamp: "2026-04-15T14:12:36.044Z".to_string(),
            byte_offset: 0,
            byte_len: 0,
        };
        let turn = read_or_indexed_turn(&result, 0, &tm).unwrap();
        assert_eq!(turn.role, "user");
        assert_eq!(turn.timestamp, "2026-04-15T14:12:36.044Z");
        assert_eq!(turn.text, "run oxidize\nmore text");
    }

    #[test]
    fn test_parse_range() {
        assert_eq!(parse_range("3-7"), (3, 7));
        assert_eq!(parse_range("5"), (5, 5));
    }

    #[test]
    fn test_build_sql_filter_none() {
        assert!(build_sql_filter(None, None, &[], None, &[], false, false, false).is_none());
    }

    #[test]
    fn test_build_sql_filter_branch_only() {
        use witchcraft::types::*;
        let f = build_sql_filter(None, Some("main"), &[], None, &[], false, false, false).unwrap();
        assert_eq!(f.statement_type, SqlStatementType::Condition);
        let cond = f.condition.unwrap();
        assert_eq!(cond.key, "$.branch");
    }

    #[test]
    fn test_build_sql_filter_both() {
        use witchcraft::types::*;
        let f = build_sql_filter(Some("abc"), Some("main"), &[], None, &[], false, false, false).unwrap();
        assert_eq!(f.statement_type, SqlStatementType::Group);
        assert_eq!(f.logic, Some(SqlLogic::And));
        assert_eq!(f.statements.unwrap().len(), 2);
    }

    #[test]
    fn test_build_sql_filter_exclude_keeps_documents_without_session() -> Result<()> {
        let conn = rusqlite::Connection::open_in_memory()?;
        conn.execute_batch("CREATE TABLE document (uuid TEXT, metadata TEXT);")?;
        for (uuid, meta) in [
            ("excluded", serde_json::json!({"source": "claude", "session_id": "a"})),
            ("also-excluded", serde_json::json!({"source": "codex", "session_id": "b"})),
            ("session", serde_json::json!({"source": "codex", "session_id": "c"})),
            ("memory", serde_json::json!({"source": "claude", "path": "/p/memory/notes.md"})),
            ("config", serde_json::json!({"source": "claude", "path": "/p/CLAUDE.md"})),
        ] {
            conn.execute("INSERT INTO document VALUES (?1, ?2)", rusqlite::params![uuid, meta.to_string()])?;
        }
        let filter = build_sql_filter(None, None, &["a".into(), "b".into()], None, &[], false, false, false);
        let (sql, params) = witchcraft::sql_generator::build_filter_sql_and_params(filter.as_ref())?;
        let refs: Vec<&dyn rusqlite::ToSql> = params.iter().map(|p| &**p).collect();
        let mut stmt = conn.prepare(&format!("SELECT uuid FROM document WHERE {sql} ORDER BY uuid"))?;
        let uuids = stmt.query_map(refs.as_slice(), |row| row.get::<_, String>(0))?.collect::<rusqlite::Result<Vec<_>>>()?;
        assert_eq!(uuids, ["config", "memory", "session"]);
        Ok(())
    }

    #[test]
    fn test_slack_channel_open_url_uses_native_deep_link() {
        let meta = serde_json::json!({
            "source": "slack",
            "team_id": "T1",
            "channel_id": "C1",
            "conv_key": "sess:C1-1000.000100",
            "root_ts": "1000.000100"
        });
        let target = slack_open_target_from_metadata(&meta).unwrap();
        assert_eq!(
            slack_open_url(&target).as_deref(),
            Some("slack://channel?team=T1&id=C1&message=1000.000100")
        );
    }

    #[test]
    fn test_slack_thread_open_url_uses_https_thread_redirect() {
        let meta = serde_json::json!({
            "source": "slack",
            "team_id": "T1",
            "channel_id": "C1",
            "conv_key": "thr:C1-1000.000100",
            "root_ts": "1000.000100"
        });
        let target = slack_open_target_from_metadata(&meta).unwrap();
        assert_eq!(
            slack_open_url(&target).as_deref(),
            Some("https://app.slack.com/client/T1/C1/thread/C1-1000.000100")
        );
    }

    #[test]
    fn test_slack_open_target_falls_back_to_conv_key_parts() {
        let meta = serde_json::json!({
            "source": "slack",
            "team_id": "T1",
            "conv_key": "thr:C1-1000.000100"
        });
        let target = slack_open_target_from_metadata(&meta).unwrap();
        assert_eq!(target.channel_id, "C1");
        assert_eq!(target.root_ts, "1000.000100");
    }

    #[test]
    fn test_floor_char_boundary_matches_std_cases() {
        fn check_many(s: &str, arg: impl IntoIterator<Item = usize>, ret: usize) {
            for idx in arg {
                assert_eq!(floor_char_boundary(s, idx), ret);
            }
        }

        check_many("", [0, 1, isize::MAX as usize, usize::MAX], 0);
        check_many("x", [0], 0);
        check_many("x", [1, isize::MAX as usize, usize::MAX], 1);
        check_many("jp", [0], 0);
        check_many("jp", [1], 1);
        check_many("jp", 2..4, 2);
        check_many("ĵƥ", 0..2, 0);
        check_many("ĵƥ", 2..4, 2);
        check_many("ĵƥ", 4..6, 4);
        check_many("日本", 0..3, 0);
        check_many("日本", 3..6, 3);
        check_many("日本", 6..8, 6);
        check_many("🇯🇵", 0..4, 0);
        check_many("🇯🇵", 4..8, 4);
        check_many("🇯🇵", 8..10, 8);
    }

    #[test]
    fn test_parse_log_level_valid_and_case_insensitive() {
        assert_eq!(parse_log_level("error"), Some(LevelFilter::Error));
        assert_eq!(parse_log_level("ERROR"), Some(LevelFilter::Error));
        assert_eq!(parse_log_level("warn"), Some(LevelFilter::Warn));
        assert_eq!(parse_log_level("Warn"), Some(LevelFilter::Warn));
        assert_eq!(parse_log_level("info"), Some(LevelFilter::Info));
        assert_eq!(parse_log_level("INFO"), Some(LevelFilter::Info));
        assert_eq!(parse_log_level("debug"), Some(LevelFilter::Debug));
        assert_eq!(parse_log_level("DeBuG"), Some(LevelFilter::Debug));
        assert_eq!(parse_log_level("invalid"), None);
    }

    #[test]
    fn test_filter_turn_body_no_thinking_strips_thinking_blocks() {
        let body = "\
[gemini:antigravity] Session abc-123
[User] How do I fix the container?
[Thinking] Checking cgroups and systemd units...
Inspecting logs...
[Gemini] Run systemctl restart container.";

        let filtered = filter_turn_body(body, false, true);
        assert_eq!(
            filtered,
            vec![
                "[User] How do I fix the container?",
                "[Gemini] Run systemctl restart container."
            ]
        );

        let unfiltered = filter_turn_body(body, false, false);
        assert_eq!(
            unfiltered,
            vec![
                "[User] How do I fix the container?",
                "[Thinking] Checking cgroups and systemd units...",
                "Inspecting logs...",
                "[Gemini] Run systemctl restart container."
            ]
        );
    }

    #[test]
    fn test_filter_turn_body_no_thinking_keeps_only_final_gemini_block() {
        let body = "\
[gemini:antigravity] Session abc-123
[User] Perform migration
[Gemini] Running step 1: database schema
Done schema
[Gemini] Running step 2: data migration
Done data
[Gemini] Migration complete!";

        let filtered = filter_turn_body(body, false, true);
        assert_eq!(
            filtered,
            vec![
                "[User] Perform migration",
                "[Gemini] Migration complete!"
            ]
        );

        let unfiltered = filter_turn_body(body, false, false);
        assert_eq!(
            unfiltered,
            vec![
                "[User] Perform migration",
                "[Gemini] Running step 1: database schema",
                "Done schema",
                "[Gemini] Running step 2: data migration",
                "Done data",
                "[Gemini] Migration complete!"
            ]
        );
    }

    #[test]
    fn test_filter_turn_body_no_thinking_strips_both_thinking_and_intermediate_gemini() {
        let body = "\
[gemini:antigravity] Session abc-123
[User] Build release
[Thinking] Considering flags...
[Gemini] Running cargo build --release
Compiling...
[Gemini] Build succeeded.";

        let filtered = filter_turn_body(body, false, true);
        assert_eq!(
            filtered,
            vec![
                "[User] Build release",
                "[Gemini] Build succeeded."
            ]
        );
    }

    #[test]
    fn test_filter_turn_body_preserves_claude_and_codex() {
        let body = "\
[claude:homelab] Session xyz-789
[User] Fix the tests
[Claude] Ran pytest and all 15 tests passed.";

        let filtered = filter_turn_body(body, false, true);
        assert_eq!(
            filtered,
            vec![
                "[User] Fix the tests",
                "[Claude] Ran pytest and all 15 tests passed."
            ]
        );
    }

    #[test]
    fn test_fetch_session_text_applies_since_to_session() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut db = DB::new(dir.path().join("test.db"))?;
        let now_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_secs() as i64;
        let old_iso = chrono::DateTime::from_timestamp(now_secs - 10 * 86400, 0)
            .unwrap()
            .to_rfc3339();
        let recent_iso = chrono::DateTime::from_timestamp(now_secs - 3600, 0)
            .unwrap()
            .to_rfc3339();

        let old_body = "[claude:repo] Session sess-since\n[User] Old turn\n[Claude] Old reply";
        let recent_body = "[claude:repo] Session sess-since\n[User] Recent turn\n[Claude] Recent reply";
        db.add_doc(
            None,
            &uuid::Uuid::from_u128(101),
            iso8601_timestamp::Timestamp::parse(&old_iso),
            &serde_json::json!({"source": "claude", "session_id": "sess-since", "turn": 0}).to_string(),
            old_body,
            Some(vec![old_body.chars().count()]),
        )?;
        db.add_doc(
            None,
            &uuid::Uuid::from_u128(102),
            iso8601_timestamp::Timestamp::parse(&recent_iso),
            &serde_json::json!({"source": "claude", "session_id": "sess-since", "turn": 1}).to_string(),
            recent_body,
            Some(vec![recent_body.chars().count()]),
        )?;

        let unfiltered = fetch_session_text(&db, "sess-since", None, None, false)?;
        assert!(unfiltered.contains("Old turn"));
        assert!(unfiltered.contains("Recent turn"));

        let filtered = fetch_session_text(&db, "sess-since", None, parse_since("24h"), false)?;
        assert!(!filtered.contains("Old turn"), "old turn should be excluded: {filtered}");
        assert!(filtered.contains("Recent turn"), "recent turn should be included: {filtered}");

        let mcp_res = mcp::tools::handle_db_only_tool_call(
            "read_session",
            Some(serde_json::json!({"session_id": "sess-since", "since": "24h"})),
            &db,
        )
        .expect("MCP read_session should succeed");
        let mcp_text = mcp_res["content"][0]["text"].as_str().unwrap();
        assert!(!mcp_text.contains("Old turn"), "MCP read_session should exclude old turn: {mcp_text}");
        assert!(mcp_text.contains("Recent turn"), "MCP read_session should include recent turn: {mcp_text}");
        Ok(())
    }

    #[test]
    fn test_fetch_session_text_applies_since_to_slack_thread() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut db = DB::new(dir.path().join("test.db"))?;
        let now_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_secs() as i64;
        let old_iso = chrono::DateTime::from_timestamp(now_secs - 10 * 86400, 0)
            .unwrap()
            .to_rfc3339();
        let recent_iso = chrono::DateTime::from_timestamp(now_secs - 3600, 0)
            .unwrap()
            .to_rfc3339();

        let old_body = "[slack:eng] Thread\nAlice: Old thread message";
        let recent_body = "[slack:eng] Thread\nBob: Recent thread message";
        db.add_doc(
            None,
            &uuid::Uuid::from_u128(201),
            iso8601_timestamp::Timestamp::parse(&old_iso),
            &serde_json::json!({
                "source": "slack",
                "session_id": "C123",
                "channel_id": "C123",
                "channel_name": "eng",
                "conv_key": "thr:C123-1700000000.000100",
                "turn": 0
            })
            .to_string(),
            old_body,
            Some(vec![old_body.chars().count()]),
        )?;
        db.add_doc(
            None,
            &uuid::Uuid::from_u128(202),
            iso8601_timestamp::Timestamp::parse(&recent_iso),
            &serde_json::json!({
                "source": "slack",
                "session_id": "C123",
                "channel_id": "C123",
                "channel_name": "eng",
                "conv_key": "thr:C123-1700000000.000100",
                "turn": 1
            })
            .to_string(),
            recent_body,
            Some(vec![recent_body.chars().count()]),
        )?;

        let unfiltered = fetch_session_text(&db, "thr:1700000000.000100", None, None, false)?;
        assert!(unfiltered.contains("Old thread message"));
        assert!(unfiltered.contains("Recent thread message"));

        let filtered =
            fetch_session_text(&db, "thr:1700000000.000100", None, parse_since("24h"), false)?;
        assert!(
            !filtered.contains("Old thread message"),
            "old thread message should be excluded: {filtered}"
        );
        assert!(
            filtered.contains("Recent thread message"),
            "recent thread message should be included: {filtered}"
        );
        Ok(())
    }

    #[test]
    fn test_fetch_session_text_applies_since_to_channel_by_id_and_name() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut db = DB::new(dir.path().join("test.db"))?;
        let now_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_secs() as i64;
        let old_iso = chrono::DateTime::from_timestamp(now_secs - 10 * 86400, 0)
            .unwrap()
            .to_rfc3339();
        let recent_iso = chrono::DateTime::from_timestamp(now_secs - 3600, 0)
            .unwrap()
            .to_rfc3339();

        let old_body = "[slack:eng] Channel\nAlice: Old channel message";
        let recent_body = "[slack:eng] Channel\nBob: Recent channel message";
        db.add_doc(
            None,
            &uuid::Uuid::from_u128(301),
            iso8601_timestamp::Timestamp::parse(&old_iso),
            &serde_json::json!({
                "source": "slack",
                "session_id": "C999",
                "channel_id": "C999",
                "channel_name": "eng",
                "conv_key": "sess:C999-1",
                "turn": 0
            })
            .to_string(),
            old_body,
            Some(vec![old_body.chars().count()]),
        )?;
        db.add_doc(
            None,
            &uuid::Uuid::from_u128(302),
            iso8601_timestamp::Timestamp::parse(&recent_iso),
            &serde_json::json!({
                "source": "slack",
                "session_id": "C999",
                "channel_id": "C999",
                "channel_name": "eng",
                "conv_key": "sess:C999-2",
                "turn": 1
            })
            .to_string(),
            recent_body,
            Some(vec![recent_body.chars().count()]),
        )?;

        // Lookup by channel_id (matches branch 1 via $.session_id)
        let by_id = fetch_session_text(&db, "C999", None, parse_since("24h"), false)?;
        assert!(!by_id.contains("Old channel message"), "old message should be excluded by id: {by_id}");
        assert!(by_id.contains("Recent channel message"), "recent message should be included by id: {by_id}");

        // Lookup by #channel_name (matches branch 3 via $.channel_name)
        let by_name = fetch_session_text(&db, "#eng", None, parse_since("24h"), false)?;
        assert!(!by_name.contains("Old channel message"), "old message should be excluded by name: {by_name}");
        assert!(by_name.contains("Recent channel message"), "recent message should be included by name: {by_name}");

        // Without since, both messages are returned
        let all_by_name = fetch_session_text(&db, "#eng", None, None, false)?;
        assert!(all_by_name.contains("Old channel message"));
        assert!(all_by_name.contains("Recent channel message"));
        Ok(())
    }
}
