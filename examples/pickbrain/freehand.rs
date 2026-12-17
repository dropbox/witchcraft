//! Index Freehand's provider-independent journal, not its editable model context.
//! `transcript.json` can be compacted or rewritten; the journal keeps the conversation.
use anyhow::Result;
use chrono::{DateTime, Utc};
use once_cell::sync::Lazy;
use regex::Regex;
use serde::Deserialize;
use serde_json::Value;
use std::collections::HashSet;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use uuid::Uuid;
use witchcraft::DB;

use crate::watermark;

const MAX_CHUNK_CODEPOINTS: usize = 4000;
const FREEHAND_NAMESPACE: Uuid = Uuid::from_bytes(*b"pickbrain-freeh1");

#[derive(Default, Deserialize)]
struct SessionMeta {
    id: Option<String>,
    cwd: Option<String>,
    project: Option<String>,
    title: Option<String>,
}

struct Chunk {
    role: String,
    text: String,
    timestamp: String,
    byte_offset: u64,
    byte_len: u64,
    // Queued user messages do not count as rewind targets in Freehand.
    user_start: bool,
}

fn sanitize(text: &str, role: &str) -> String {
    let text = if role == "user" && text.starts_with("<context>") {
        text.split_once("</context>")
            .map(|(_, rest)| rest)
            .unwrap_or("")
    } else {
        text
    };
    static CODE: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"```[\s\S]*?```|```[\s\S]*$|`[^`]*`").unwrap());
    static SPACE: Lazy<Regex> = Lazy::new(|| Regex::new(r"\s{2,}").unwrap());
    let text = CODE.replace_all(text, " ");
    SPACE
        .replace_all(&text, " ")
        .trim()
        .chars()
        .take(MAX_CHUNK_CODEPOINTS)
        .collect()
}

pub fn session_id_from_path(path: &Path) -> String {
    // Accept a session directory or its log/journal.jsonl file.
    let dir = if path.file_name().is_some_and(|name| name == "journal.jsonl") {
        path.parent().and_then(Path::parent).unwrap_or(path)
    } else {
        path
    };
    dir.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string()
}

fn session_dir(path: &Path) -> &Path {
    path.parent().and_then(Path::parent).unwrap_or(path)
}

fn read_meta(path: &Path) -> SessionMeta {
    fs::read(session_dir(path).join("session.json"))
        .ok()
        .and_then(|raw| serde_json::from_slice(&raw).ok())
        .unwrap_or_default()
}

pub fn read_cwd(path: &Path) -> Option<String> {
    let meta = read_meta(path);
    meta.cwd.or(meta.project)
}

/// Read original message text for both ingestion and the search detail view.
pub fn extract_text(entry: &Value) -> Option<String> {
    match entry["kind"].as_str()? {
        "user" | "assistant" => entry["text"].as_str().map(str::to_string),
        // Early Freehand versions ended tasks with a finish tool.
        "tool_call" if entry["tool"].as_str() == Some("finish") => {
            let args: Value = serde_json::from_str(entry["args"].as_str()?).ok()?;
            args["summary"].as_str().map(str::to_string)
        }
        _ => None,
    }
}

fn parse_session_file(path: &Path) -> Result<Vec<Chunk>> {
    let mut reader = BufReader::new(fs::File::open(path)?);
    let mut chunks: Vec<Chunk> = Vec::new();
    let mut line = String::new();
    let mut offset = 0;
    loop {
        line.clear();
        let len = reader.read_line(&mut line)?;
        if len == 0 {
            break;
        }
        let byte_offset = offset;
        offset += len as u64;
        // Ignore partial writes and malformed records, without losing byte positions.
        let Ok(entry) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        let kind = entry["kind"].as_str().unwrap_or("");
        if kind == "rewind" {
            if let Some(users) = entry["users"].as_u64() {
                if let Some(index) = chunks
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.user_start)
                    .nth(users as usize)
                    .map(|(i, _)| i)
                {
                    chunks.truncate(index);
                }
            }
            continue;
        }
        if entry["context_only"].as_bool() == Some(true) {
            continue;
        }
        let role = match kind {
            "user" | "assistant" => kind,
            "tool_call" if entry["tool"].as_str() == Some("finish") => "assistant",
            _ => continue,
        };
        let Some(text) = extract_text(&entry) else {
            continue;
        };
        if let Some(chunk) = parse_chunk(&entry, role, &text, byte_offset, len as u64) {
            chunks.push(chunk);
        }
    }
    // Journal order is authoritative, even if the system clock moves backwards.
    Ok(chunks)
}

fn parse_chunk(
    entry: &Value,
    role: &str,
    text: &str,
    byte_offset: u64,
    byte_len: u64,
) -> Option<Chunk> {
    let seconds = entry["ts"].as_f64()?;
    if !seconds.is_finite() || seconds <= 0.0 {
        return None;
    }
    let date = DateTime::<Utc>::from_timestamp_millis((seconds * 1000.0) as i64)?;
    Some(Chunk {
        role: role.to_string(),
        text: sanitize(text, role),
        timestamp: date.to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
        byte_offset,
        byte_len,
        user_start: role == "user" && entry["queued"].as_bool() != Some(true),
    })
}

fn ingest_session(db: &mut DB, path: &Path, mtime_ms: i64) -> Result<usize> {
    let chunks = parse_session_file(path)?;
    let meta = read_meta(path);
    let session_id = meta.id.unwrap_or_else(|| session_id_from_path(path));
    let cwd = meta.cwd.or(meta.project);
    let project = cwd
        .as_deref()
        .map(|cwd| {
            Path::new(cwd)
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_else(|| cwd.to_string())
        })
        .unwrap_or_default();
    let title = meta
        .title
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| {
            chunks
                .iter()
                .find(|c| c.role == "user" && !c.text.is_empty())
                .map(|c| c.text.chars().take(240).collect())
                .unwrap_or_default()
        });

    let mut interactions = Vec::new();
    let mut start = 0;
    for (i, chunk) in chunks.iter().enumerate() {
        if chunk.role == "user" && i > start {
            interactions.push(&chunks[start..i]);
            start = i;
        }
    }
    if start < chunks.len() {
        interactions.push(&chunks[start..]);
    }

    let mut current_ids = HashSet::new();
    for (turn, interaction) in interactions.iter().enumerate() {
        let mut parts = vec![format!("[freehand:{project}] {title}\n")];
        let mut turns = Vec::new();
        for chunk in *interaction {
            if chunk.text.is_empty() {
                continue;
            }
            let label = if chunk.role == "user" {
                "[User]"
            } else {
                "[Freehand]"
            };
            parts.push(format!("{label} {}\n", chunk.text));
            turns.push(serde_json::json!({
                "role": chunk.role, "timestamp": chunk.timestamp,
                "off": chunk.byte_offset, "len": chunk.byte_len,
            }));
        }
        if turns.is_empty() {
            continue;
        }
        let uuid = Uuid::new_v5(
            &FREEHAND_NAMESPACE,
            format!("{session_id}:{turn}").as_bytes(),
        );
        let metadata = serde_json::json!({
            "source": "freehand", "project": project, "cwd": cwd,
            "session_id": session_id, "session_name": title, "turn": turn,
            "path": path.to_string_lossy(), "mtime_ms": mtime_ms, "turns": turns,
        });
        let lengths = parts.iter().map(|s| s.chars().count()).collect();
        let date = iso8601_timestamp::Timestamp::parse(&interaction[0].timestamp);
        db.add_doc(
            None,
            &uuid,
            date,
            &metadata.to_string(),
            &parts.join(""),
            Some(lengths),
        )?;
        current_ids.insert(uuid.to_string());
    }

    // A rewind can remove entire interactions. Do not leave them searchable.
    let old_ids = {
        let mut stmt = db.query("SELECT uuid FROM document WHERE json_extract(metadata, '$.source') = 'freehand' AND json_extract(metadata, '$.path') = ?1")?;
        let rows = stmt.query_map((path.to_string_lossy().as_ref(),), |row| {
            row.get::<_, String>(0)
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()?
    };
    for id in old_ids {
        if !current_ids.contains(&id) {
            db.remove_doc(&Uuid::parse_str(&id)?)?;
        }
    }
    Ok(current_ids.len())
}

fn freehand_dirs() -> Vec<PathBuf> {
    watermark::source_dirs(".freehand", "EXTRA_FREEHAND_DIRS")
}

fn collect_session_files(root: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(root.join("sessions")) else {
        return Vec::new();
    };
    let mut paths: Vec<_> = entries
        .flatten()
        .map(|e| e.path().join("log/journal.jsonl"))
        .filter(|p| p.is_file())
        .collect();
    paths.sort();
    paths
}

fn matches_skip(path: &Path, skip: Option<&str>) -> bool {
    skip.filter(|s| !s.is_empty()).is_some_and(|s| {
        s == session_id_from_path(path) || Path::new(s) == path || Path::new(s) == session_dir(path)
    })
}

fn newer_than(path: &Path, wm: i64) -> bool {
    watermark::file_newer_than(path, wm)
        || watermark::file_newer_than(&session_dir(path).join("session.json"), wm)
}

pub fn has_work(skip_session: Option<&str>) -> bool {
    let dirs = freehand_dirs();
    dirs.iter().any(|dir| {
        let wm = watermark::mtime_for_dir("freehand", &dirs, dir, &watermark::freehand_path());
        collect_session_files(dir)
            .iter()
            .any(|p| !matches_skip(p, skip_session) && newer_than(p, wm))
    })
}

pub fn ingest_freehand(db: &mut DB, skip_session: Option<&str>, quiet: bool) -> Result<usize> {
    let dirs = freehand_dirs();
    let wm_path = watermark::freehand_path();
    let mut seen = HashSet::new();
    let mut count = 0;
    let mut complete = true;
    for dir in &dirs {
        let wm = watermark::mtime_for_dir("freehand", &dirs, dir, &wm_path);
        for path in collect_session_files(dir) {
            if matches_skip(&path, skip_session) {
                // The shared watermark must not pass a skipped journal: its
                // updates still need to be ingested once the skip expires.
                complete = false;
                continue;
            }
            if !newer_than(&path, wm) || !seen.insert(path.clone()) {
                continue;
            }
            crate::print_ingest_path(&path, quiet);
            match ingest_session(db, &path, watermark::mtime_ms(&path)) {
                Ok(n) => count += n,
                Err(e) => {
                    complete = false;
                    log::warn!("failed to ingest freehand {}: {e}", path.display());
                }
            }
        }
    }
    if complete {
        watermark::touch(&wm_path);
        watermark::record_dirs("freehand", &dirs);
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{read_turn_at, TurnMeta};
    use std::io::Write;

    fn write_session(root: &Path, id: &str, entries: &[Value]) -> PathBuf {
        let dir = root.join("sessions").join(id);
        fs::create_dir_all(dir.join("log")).unwrap();
        fs::write(
            dir.join("session.json"),
            r#"{"id":"test-session","cwd":"/home/me/my-project","title":"Fix search"}"#,
        )
        .unwrap();
        let path = dir.join("log/journal.jsonl");
        let mut file = fs::File::create(&path).unwrap();
        for entry in entries {
            writeln!(file, "{entry}").unwrap();
        }
        path
    }

    fn message(kind: &str, text: &str, ts: f64) -> Value {
        serde_json::json!({"kind": kind, "text": text, "ts": ts, "turn": 1})
    }

    fn documents(db: &DB) -> Vec<(String, Value, String)> {
        let mut stmt = db.query("SELECT uuid, metadata, body FROM document ORDER BY json_extract(metadata, '$.turn')").unwrap();
        stmt.query_map((), |row| {
            let metadata: String = row.get(1)?;
            Ok((
                row.get(0)?,
                serde_json::from_str(&metadata).unwrap(),
                row.get(2)?,
            ))
        })
        .unwrap()
        .collect::<std::result::Result<Vec<_>, _>>()
        .unwrap()
    }

    #[test]
    fn freehand_ingests_interactions_with_metadata_and_stable_ids() {
        let root = tempfile::tempdir().unwrap();
        let path = write_session(root.path(), "test-session", &[
            message("user", "<context>environment and project instructions</context>\n\nFix semantic search", 1797544468.152),
            serde_json::json!({"kind":"tool_call","tool":"bash","args":"noisy command","ts":1797544469}),
            message("assistant", "I will investigate `internal_code` first", 1797544470.0),
            message("assistant", "Search now works", 1797544471.0),
            message("user", "Add regression tests", 1797544472.0),
            message("assistant", "Tests pass now", 1797544473.0),
        ]);
        // The editable transcript is deliberately empty: it is not the history.
        fs::write(
            session_dir(&path).join("transcript.json"),
            r#"{"items":[]}"#,
        )
        .unwrap();
        let mut db = DB::new(root.path().join("test.db")).unwrap();
        assert_eq!(ingest_session(&mut db, &path, 1234).unwrap(), 2);
        let docs = documents(&db);
        assert_eq!(docs.len(), 2);
        let (_, meta, body) = &docs[0];
        assert_eq!(meta["source"], "freehand");
        assert_eq!(meta["session_id"], "test-session");
        assert_eq!(meta["project"], "my-project");
        assert_eq!(meta["cwd"], "/home/me/my-project");
        assert_eq!(meta["session_name"], "Fix search");
        assert_eq!(meta["mtime_ms"], 1234);
        assert_eq!(meta["turns"].as_array().unwrap().len(), 3);
        assert_eq!(meta["turns"][0]["timestamp"], "2026-12-17T21:54:28.152Z");
        assert!(body.starts_with("[freehand:my-project] Fix search\n[User] Fix semantic search\n"));
        assert!(body.contains("[Freehand] Search now works"));
        assert!(!body.contains("internal_code"));
        assert!(!body.contains("environment"));
        assert!(!body.contains("noisy command"));
        assert_eq!(ingest_session(&mut db, &path, 5678).unwrap(), 2);
        let again = documents(&db);
        assert_eq!(
            docs.iter().map(|d| &d.0).collect::<Vec<_>>(),
            again.iter().map(|d| &d.0).collect::<Vec<_>>()
        );
        assert_eq!(again[0].1["mtime_ms"], 5678);
        let dumped = crate::fetch_session_text(&db, "test-session", None, None, false).unwrap();
        assert!(dumped.contains("[Freehand] Tests pass now"));
        assert!(!dumped.contains("[freehand:my-project]"));
    }

    #[test]
    fn freehand_offsets_read_original_unicode_messages_with_crlf_and_invalid_lines() {
        let root = tempfile::tempdir().unwrap();
        let text = "Please fix 日本語 🧙\n```rust\nlet code = 1;\n```";
        let path = write_session(root.path(), "id", &[]);
        let raw = format!(
            "{{bad json}}\r\n\r\n{}\r\n{}",
            message("user", text, 1797544468.152),
            message("assistant", "Fixed 日本語", 1797544470.0)
        );
        fs::write(&path, raw).unwrap();
        let chunks = parse_session_file(&path).unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].text, "Please fix 日本語 🧙");
        for (i, chunk) in chunks.iter().enumerate() {
            let tm = TurnMeta {
                role: chunk.role.clone(),
                timestamp: chunk.timestamp.clone(),
                byte_offset: chunk.byte_offset,
                byte_len: chunk.byte_len,
            };
            let turn = read_turn_at(path.to_str().unwrap(), "freehand", &tm).unwrap();
            assert_eq!(turn.text, if i == 0 { text } else { "Fixed 日本語" });
        }
    }

    #[test]
    fn freehand_rewind_removes_retracted_documents_and_ignores_queued_targets() {
        let root = tempfile::tempdir().unwrap();
        let path = write_session(
            root.path(),
            "test-session",
            &[
                message("user", "First request", 1797544468.0),
                message("assistant", "First answer", 1797544470.0),
                serde_json::json!({"kind":"user","text":"Queued request","queued":true,"ts":1797544471}),
                message("assistant", "Queued answer", 1797544472.0),
                message("user", "Retracted request", 1797544473.0),
                message("assistant", "Retracted answer", 1797544474.0),
            ],
        );
        let mut db = DB::new(root.path().join("test.db")).unwrap();
        assert_eq!(ingest_session(&mut db, &path, 1).unwrap(), 3);
        let mut file = fs::OpenOptions::new().append(true).open(&path).unwrap();
        writeln!(file, "{}", serde_json::json!({"kind":"rewind","users":1})).unwrap();
        assert_eq!(ingest_session(&mut db, &path, 2).unwrap(), 2);
        let docs = documents(&db);
        assert!(docs[1].2.contains("Queued answer"));
        assert!(!docs.iter().any(|d| d.2.contains("Retracted")));
        writeln!(file, "{}", serde_json::json!({"kind":"rewind","users":0})).unwrap();
        assert_eq!(ingest_session(&mut db, &path, 3).unwrap(), 0);
        assert!(documents(&db).is_empty());
    }

    #[test]
    fn freehand_skips_noise_and_invalid_timestamps_and_caps_unicode_text() {
        let root = tempfile::tempdir().unwrap();
        let path = write_session(
            root.path(),
            "id",
            &[
                serde_json::json!({"kind":"model_call","ts":1797544468,"input_tokens":100}),
                serde_json::json!({"kind":"user","text":"shared system context","context_only":true,"ts":1797544468}),
                serde_json::json!({"kind":"tool_result","text":"noisy tool output","ts":1797544468}),
                message("assistant", "Invalid timestamp", -1.0),
                serde_json::json!({"kind":"assistant","text":"Missing timestamp"}),
                message("user", &"界".repeat(5000), 1797544468.0),
                message("assistant", "A valid response", 1797544467.0),
            ],
        );
        let chunks = parse_session_file(&path).unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].text.chars().count(), MAX_CHUNK_CODEPOINTS);
        assert_eq!(chunks[1].text, "A valid response"); // not sorted by timestamp
        assert!(parse_session_file(&root.path().join("missing")).is_err());
    }

    #[test]
    fn freehand_falls_back_to_directory_id_cwd_project_and_first_prompt() {
        let root = tempfile::tempdir().unwrap();
        let path = write_session(
            root.path(),
            "fallback-id",
            &[message("user", "First user prompt", 1797544468.0)],
        );
        fs::write(
            session_dir(&path).join("session.json"),
            r#"{"project":"/home/me/repo"}"#,
        )
        .unwrap();
        let mut db = DB::new(root.path().join("test.db")).unwrap();
        assert_eq!(ingest_session(&mut db, &path, 0).unwrap(), 1);
        let docs = documents(&db);
        assert_eq!(docs[0].1["session_id"], "fallback-id");
        assert_eq!(docs[0].1["session_name"], "First user prompt");
        assert_eq!(docs[0].1["project"], "repo");
        assert_eq!(read_cwd(&path).as_deref(), Some("/home/me/repo"));
    }

    #[test]
    fn freehand_discovers_only_journals_and_skips_active_session_paths_or_ids() {
        let root = tempfile::tempdir().unwrap();
        let path = write_session(root.path(), "active", &[]);
        fs::write(root.path().join("other.jsonl"), "{}").unwrap();
        fs::write(session_dir(&path).join("transcript.json"), "{}").unwrap();
        assert_eq!(collect_session_files(root.path()), vec![path.clone()]);
        assert!(matches_skip(&path, Some("active")));
        assert!(matches_skip(&path, path.to_str()));
        assert!(matches_skip(&path, session_dir(&path).to_str()));
        assert!(!matches_skip(&path, Some("other")));
        assert!(!matches_skip(&path, Some("")));
        assert!(!matches_skip(&path, None));
        assert!(newer_than(&path, 0));
        // Renaming a session is new work even if its journal did not change.
        let future = watermark::mtime_ms(&path) + 60_000;
        assert!(!newer_than(&path, future));
        fs::File::open(session_dir(&path).join("session.json"))
            .unwrap()
            .set_times(fs::FileTimes::new().set_modified(
                std::time::UNIX_EPOCH + std::time::Duration::from_millis((future + 1) as u64),
            ))
            .unwrap();
        assert!(newer_than(&path, future));
    }

    #[test]
    fn freehand_skipped_session_stays_pending() {
        // Isolate HOME and watermark state without changing the environment of
        // other tests running in this process.
        const CHILD_ENV: &str = "PICKBRAIN_FREEHAND_WATERMARK_TEST";
        if std::env::var_os(CHILD_ENV).is_none() {
            let home = tempfile::tempdir().unwrap();
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "freehand::tests::freehand_skipped_session_stays_pending", "--nocapture"])
                .env(CHILD_ENV, "1")
                .env("HOME", home.path())
                .env("PICKBRAIN_DIR", home.path().join(".pickbrain"))
                .env_remove("EXTRA_FREEHAND_DIRS")
                .status()
                .unwrap();
            assert!(status.success(), "isolated watermark regression test failed");
            return;
        }

        let root = crate::home_dir().join(".freehand");
        let active = write_session(&root, "active", &[
            message("user", "Original request", 1797544468.0),
        ]);
        let mut db = DB::new(crate::pickbrain_dir().join("test.db")).unwrap();
        assert_eq!(ingest_freehand(&mut db, None, true).unwrap(), 1);

        // Keep the watermark fresh, but strictly older than subsequent writes
        // even on filesystems with coarse timestamp resolution.
        let wm_path = watermark::freehand_path();
        fs::File::open(&wm_path).unwrap().set_times(
            fs::FileTimes::new().set_modified(
                std::time::SystemTime::now() - std::time::Duration::from_secs(1),
            ),
        ).unwrap();
        let previous_wm = watermark::mtime_ms(&wm_path);
        assert!(watermark::is_fresh(&wm_path, 10 * 60 * 1000));
        let mut file = fs::OpenOptions::new().append(true).open(&active).unwrap();
        writeln!(file, "{}", message("assistant", "New active-session answer", 1797544470.0)).unwrap();
        let other = write_session(&root, "other", &[
            message("user", "Other session request", 1797544471.0),
        ]);
        fs::write(session_dir(&other).join("session.json"), r#"{"id":"other"}"#).unwrap();

        assert!(has_work(Some("active")));
        assert_eq!(ingest_freehand(&mut db, Some("active"), true).unwrap(), 1);
        assert!(!documents(&db).iter().any(|d| d.2.contains("New active-session answer")));
        assert_eq!(watermark::mtime_ms(&wm_path), previous_wm);
        assert!(has_work(None), "the skipped journal must remain pending");

        // Once the caller stops skipping the active session, ingest the missed
        // answer and allow the shared watermark to advance again.
        assert_eq!(ingest_freehand(&mut db, None, true).unwrap(), 2);
        assert!(documents(&db).iter().any(|d| d.2.contains("New active-session answer")));
        assert!(watermark::mtime_ms(&wm_path) > previous_wm);
        assert!(!has_work(None));
    }

    #[test]
    fn freehand_legacy_finish_summary_is_searchable_and_readable() {
        let root = tempfile::tempdir().unwrap();
        let path = write_session(
            root.path(),
            "id",
            &[
                message("user", "Fix the build", 1797544468.0),
                serde_json::json!({"kind":"tool_call","tool":"finish","args":"{\"summary\":\"Fixed the build\"}","ts":1797544470}),
            ],
        );
        let chunks = parse_session_file(&path).unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[1].text, "Fixed the build");
        let c = &chunks[1];
        let tm = TurnMeta {
            role: c.role.clone(),
            timestamp: c.timestamp.clone(),
            byte_offset: c.byte_offset,
            byte_len: c.byte_len,
        };
        assert_eq!(
            read_turn_at(path.to_str().unwrap(), "freehand", &tm)
                .unwrap()
                .text,
            c.text
        );
    }
}
