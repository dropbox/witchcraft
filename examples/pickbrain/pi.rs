use anyhow::Result;
use regex::Regex;
use serde::Deserialize;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use uuid::Uuid;

use witchcraft::DB;

const MIN_CHUNK_CODEPOINTS: usize = 5;
const MAX_CHUNK_CODEPOINTS: usize = 4000;

// Stable UUID namespace for Pi sessions.
const PI_NAMESPACE: Uuid = Uuid::from_bytes([
    0x70, 0x69, 0x63, 0x6b, 0x62, 0x72, 0x61, 0x69, 0x6e, 0x2d, 0x70, 0x69, 0x2d, 0x76, 0x31, 0x00,
]);

#[derive(Deserialize)]
struct Entry {
    #[serde(rename = "type")]
    entry_type: String,
    timestamp: Option<String>,
    id: Option<String>,
    cwd: Option<String>,
    message: Option<Message>,
    name: Option<String>,
    content: Option<Content>,
}

#[derive(Deserialize)]
struct Message {
    role: Option<String>,
    content: Option<Content>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Blocks(Vec<ContentBlock>),
}

#[derive(Deserialize)]
struct ContentBlock {
    #[serde(rename = "type")]
    block_type: String,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    thinking: Option<String>,
}

struct Chunk {
    role: String,
    text: String,
    timestamp: String,
    ts_ms: i64,
    byte_offset: u64,
    byte_len: u64,
}

struct SessionMeta {
    id: Option<String>,
    cwd: Option<String>,
    name: Option<String>,
}

fn codepoint_len(s: &str) -> usize {
    s.chars().count()
}

fn extract_text(content: &Content) -> Option<String> {
    match content {
        Content::Text(s) => Some(s.clone()),
        Content::Blocks(blocks) => {
            let texts: Vec<&str> = blocks
                .iter()
                .filter_map(|b| match b.block_type.as_str() {
                    "text" => b.text.as_deref(),
                    "thinking" => b.thinking.as_deref(),
                    _ => None,
                })
                .collect();
            if texts.is_empty() {
                None
            } else {
                Some(texts.join("\n"))
            }
        }
    }
}

fn sanitize(text: &str) -> String {
    let s = strip_code(text);
    let s = strip_tool_signatures(&s);
    compact(&s)
}

fn strip_code(text: &str) -> String {
    let re = Regex::new(r"```[\s\S]*?```").unwrap();
    let s = re.replace_all(text, " ").to_string();
    let re = Regex::new(r"```[\s\S]*$").unwrap();
    let s = re.replace_all(&s, " ").to_string();
    let re = Regex::new(r"`[^`]*`").unwrap();
    re.replace_all(&s, " ").to_string()
}

fn strip_tool_signatures(text: &str) -> String {
    // Pi stores provider-specific signatures beside assistant text/thinking in sibling
    // fields, not in the text itself. This catches pasted/exported variants if present.
    let re = Regex::new(r#"\{\"v\":\d+,\"id\":\"[^\"]+\"[\s\S]*?\}"#).unwrap();
    re.replace_all(text, " ").to_string()
}

fn compact(text: &str) -> String {
    let re = Regex::new(r"\s{2,}").unwrap();
    re.replace_all(text, " ").trim().to_string()
}

fn parse_session_file(path: &Path) -> (SessionMeta, Vec<Chunk>) {
    let raw = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(_) => {
            return (
                SessionMeta {
                    id: None,
                    cwd: None,
                    name: None,
                },
                vec![],
            );
        }
    };

    let mut meta = SessionMeta {
        id: None,
        cwd: None,
        name: None,
    };
    let mut chunks = Vec::new();
    let mut offset: u64 = 0;

    for line in raw.lines() {
        let line_offset = offset;
        offset += line.len() as u64 + 1; // +1 for newline
        if line.trim().is_empty() {
            continue;
        }

        let entry: Entry = match serde_json::from_str(line) {
            Ok(e) => e,
            Err(_) => continue,
        };

        match entry.entry_type.as_str() {
            "session" => {
                if meta.id.is_none() {
                    meta.id = entry.id;
                }
                if meta.cwd.is_none() {
                    meta.cwd = entry.cwd;
                }
                continue;
            }
            "session_info" => {
                if let Some(name) = entry.name {
                    meta.name = Some(name);
                }
                continue;
            }
            "custom_message" => {
                let raw_text = match entry.content.as_ref().and_then(extract_text) {
                    Some(t) => t,
                    None => continue,
                };
                push_chunk(
                    &mut chunks,
                    "assistant".to_string(),
                    raw_text,
                    entry.timestamp,
                    line_offset,
                    line.len() as u64,
                );
            }
            "message" => {
                let msg = match entry.message {
                    Some(m) => m,
                    None => continue,
                };
                let role = match msg.role.as_deref() {
                    Some("user") => "user".to_string(),
                    Some("assistant") => "assistant".to_string(),
                    _ => continue,
                };
                let raw_text = match msg.content.as_ref().and_then(extract_text) {
                    Some(t) => t,
                    None => continue,
                };
                push_chunk(
                    &mut chunks,
                    role,
                    raw_text,
                    entry.timestamp,
                    line_offset,
                    line.len() as u64,
                );
            }
            _ => continue,
        }
    }

    chunks.sort_by_key(|c| c.ts_ms);
    (meta, chunks)
}

fn push_chunk(
    chunks: &mut Vec<Chunk>,
    role: String,
    raw_text: String,
    timestamp: Option<String>,
    byte_offset: u64,
    byte_len: u64,
) {
    let text = sanitize(&raw_text);
    if text.is_empty() {
        return;
    }
    let cp_len = codepoint_len(&text);
    if !(MIN_CHUNK_CODEPOINTS..=MAX_CHUNK_CODEPOINTS).contains(&cp_len) {
        return;
    }

    let timestamp = match timestamp {
        Some(ts) if !ts.is_empty() => ts,
        _ => return,
    };
    let ts_ms = chrono::DateTime::parse_from_rfc3339(&timestamp)
        .map(|dt| dt.timestamp_millis())
        .unwrap_or(0);
    if ts_ms <= 0 {
        return;
    }

    chunks.push(Chunk {
        role,
        text,
        timestamp,
        ts_ms,
        byte_offset,
        byte_len,
    });
}

fn project_from_cwd(cwd: &str) -> String {
    Path::new(cwd)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| cwd.to_string())
}

pub fn session_id_from_filename(path: &Path) -> String {
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    // Filename: <timestamp>_<UUID>
    if let Some((_, id)) = stem.rsplit_once('_') {
        if id.chars().filter(|&c| c == '-').count() == 4 {
            return id.to_string();
        }
    }
    stem.to_string()
}

fn ingest_session(db: &mut DB, path: &Path, mtime_ms: i64) -> Result<usize> {
    let (meta, chunks) = parse_session_file(path);
    if chunks.is_empty() {
        return Ok(0);
    }

    let project_name = meta
        .cwd
        .as_deref()
        .map(project_from_cwd)
        .unwrap_or_default();
    let session_id = meta.id.unwrap_or_else(|| session_id_from_filename(path));
    let session_title = meta.name.unwrap_or_else(|| {
        chunks
            .iter()
            .find(|c| c.role == "user")
            .map(|c| c.text.chars().take(240).collect())
            .unwrap_or_default()
    });

    // Split into interactions starting at each user message.
    let mut interactions: Vec<&[Chunk]> = Vec::new();
    let mut start = 0;
    for (i, chunk) in chunks.iter().enumerate() {
        if chunk.role == "user" && i > start {
            interactions.push(&chunks[start..i]);
            start = i;
        }
    }
    interactions.push(&chunks[start..]);

    let mut count = 0;
    for (turn_idx, interaction) in interactions.iter().enumerate() {
        let header = format!("[pi:{project_name}] {session_title}\n");
        let mut all_parts = vec![header];
        let mut turns_meta: Vec<serde_json::Value> = Vec::new();

        for chunk in *interaction {
            let label = if chunk.role == "user" {
                "[User]"
            } else {
                "[Pi]"
            };
            all_parts.push(format!("{label} {}\n", chunk.text));
            turns_meta.push(serde_json::json!({
                "role": chunk.role,
                "timestamp": chunk.timestamp,
                "off": chunk.byte_offset,
                "len": chunk.byte_len,
            }));
        }

        let lengths: Vec<usize> = all_parts.iter().map(|p| p.chars().count()).collect();
        let body = all_parts.join("");
        if body.trim().is_empty() {
            continue;
        }

        let uuid = Uuid::new_v5(&PI_NAMESPACE, format!("{session_id}:{turn_idx}").as_bytes());
        let metadata = serde_json::json!({
            "source": "pi",
            "project": project_name,
            "session_id": session_id,
            "session_name": session_title,
            "turn": turn_idx,
            "path": path.to_string_lossy(),
            "cwd": meta.cwd,
            "mtime_ms": mtime_ms,
            "turns": turns_meta,
            "branch": null,
        })
        .to_string();

        let date = iso8601_timestamp::Timestamp::parse(&interaction[0].timestamp);
        db.add_doc(None, &uuid, date, &metadata, &body, Some(lengths))?;
        count += 1;
    }

    Ok(count)
}

fn file_mtime_ms(path: &Path) -> Option<i64> {
    fs::metadata(path)
        .ok()?
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| d.as_millis() as i64)
}

use crate::watermark;

fn pi_dirs() -> Vec<PathBuf> {
    watermark::source_dirs(".pi/agent", "EXTRA_PI_DIRS")
}

fn collect_session_files(base: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        let entries = match fs::read_dir(dir) {
            Ok(e) => e,
            Err(_) => return,
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().is_some_and(|ext| ext == "jsonl") {
                out.push(p);
            }
        }
    }
    walk(base, &mut files);
    files.sort();
    files
}

fn matches_skip(path: &Path, skip_session: Option<&str>) -> bool {
    let Some(skip) = skip_session else {
        return false;
    };
    if skip.is_empty() {
        return false;
    }
    if path.to_string_lossy() == skip {
        return true;
    }
    session_id_from_filename(path) == skip
}

pub fn ingest_pi(db: &mut DB, skip_session: Option<&str>, quiet: bool) -> Result<usize> {
    let dirs = pi_dirs();
    let wm_path = watermark::pi_path();
    let mut session_count = 0usize;
    let mut seen = HashSet::new();
    let mut complete = true;

    for dir in &dirs {
        let wm_ts = watermark::mtime_for_dir("pi", &dirs, dir, &wm_path);
        for jsonl_path in collect_session_files(&dir.join("sessions")) {
            if matches_skip(&jsonl_path, skip_session) {
                // Keep the shared watermark behind a skipped active session
                // so its updates are still ingested once the skip expires.
                complete = false;
                continue;
            }
            if !watermark::file_newer_than(&jsonl_path, wm_ts) {
                continue;
            }
            if !seen.insert(jsonl_path.clone()) {
                continue;
            }
            let mtime_ms = file_mtime_ms(&jsonl_path).unwrap_or(0);
            crate::print_ingest_path(&jsonl_path, quiet);
            match ingest_session(db, &jsonl_path, mtime_ms) {
                Ok(n) => session_count += n,
                Err(e) => {
                    complete = false;
                    log::warn!("failed to ingest pi {}: {e}", jsonl_path.display());
                }
            }
        }
    }

    if complete {
        watermark::touch(&wm_path);
        watermark::record_dirs("pi", &dirs);
    }
    Ok(session_count)
}

pub fn has_work(skip_session: Option<&str>) -> bool {
    let dirs = pi_dirs();
    dirs.iter().any(|dir| {
        let wm_ts = watermark::mtime_for_dir("pi", &dirs, dir, &watermark::pi_path());
        collect_session_files(&dir.join("sessions"))
            .iter().any(|path| !matches_skip(path, skip_session) && watermark::file_newer_than(path, wm_ts))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_tempfile(content: &str) -> tempfile::NamedTempFile {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        f.write_all(content.as_bytes()).unwrap();
        f.flush().unwrap();
        f
    }

    #[test]
    fn test_parse_pi_session() {
        let content = format!(
            "{}\n{}\n{}\n{}\n",
            r#"{"type":"session","version":3,"id":"abc","timestamp":"2026-01-01T00:00:00.000Z","cwd":"/Users/me/project"}"#,
            r#"{"type":"session_info","id":"n","parentId":null,"timestamp":"2026-01-01T00:00:00.000Z","name":"Named Session"}"#,
            r#"{"type":"message","id":"u","parentId":null,"timestamp":"2026-01-01T00:00:01.000Z","message":{"role":"user","content":[{"type":"text","text":"hello from user"}]}}"#,
            r#"{"type":"message","id":"a","parentId":"u","timestamp":"2026-01-01T00:00:02.000Z","message":{"role":"assistant","content":[{"type":"thinking","thinking":"thinking about it"},{"type":"text","text":"hello back"}]}}"#,
        );
        let f = write_tempfile(&content);
        let (meta, chunks) = parse_session_file(f.path());
        assert_eq!(meta.id.as_deref(), Some("abc"));
        assert_eq!(meta.cwd.as_deref(), Some("/Users/me/project"));
        assert_eq!(meta.name.as_deref(), Some("Named Session"));
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].role, "user");
        assert!(chunks[1].text.contains("hello back"));
    }

    #[test]
    fn test_session_id_from_filename() {
        let p =
            PathBuf::from("2026-06-03T12-19-44-826Z_019e8d6c-e63a-7e52-8290-f77811e9fdac.jsonl");
        assert_eq!(
            session_id_from_filename(&p),
            "019e8d6c-e63a-7e52-8290-f77811e9fdac"
        );
    }

    #[test]
    fn pi_skipped_session_stays_pending() {
        const CHILD_ENV: &str = "PICKBRAIN_PI_WATERMARK_TEST";
        if std::env::var_os(CHILD_ENV).is_none() {
            let home = tempfile::tempdir().unwrap();
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "pi::tests::pi_skipped_session_stays_pending",
                    "--nocapture",
                ])
                .env(CHILD_ENV, "1")
                .env("HOME", home.path())
                .env("PICKBRAIN_DIR", home.path().join(".pickbrain"))
                .env_remove("EXTRA_PI_DIRS")
                .status()
                .unwrap();
            assert!(status.success(), "isolated watermark regression test failed");
            return;
        }

        let sessions_dir = crate::home_dir().join(".pi/agent/sessions/proj");
        fs::create_dir_all(&sessions_dir).unwrap();
        let active_id = "019e8d6c-e63a-7e52-8290-f77811e9fdac";
        let active = sessions_dir.join(format!("2026-06-03T12-19-44-826Z_{active_id}.jsonl"));
        fs::write(
            &active,
            concat!(
                r#"{"type":"session","version":3,"id":"019e8d6c-e63a-7e52-8290-f77811e9fdac","timestamp":"2026-01-01T00:00:00.000Z","cwd":"/tmp/proj"}"#,
                "\n",
                r#"{"type":"message","id":"u1","parentId":null,"timestamp":"2026-01-01T00:00:01.000Z","message":{"role":"user","content":[{"type":"text","text":"Original request"}]}}"#,
                "\n",
            ),
        )
        .unwrap();

        let mut db = DB::new(crate::pickbrain_dir().join("test.db")).unwrap();
        assert_eq!(ingest_pi(&mut db, None, true).unwrap(), 1);

        let wm_path = watermark::pi_path();
        fs::File::open(&wm_path)
            .unwrap()
            .set_times(
                fs::FileTimes::new()
                    .set_modified(std::time::SystemTime::now() - std::time::Duration::from_secs(1)),
            )
            .unwrap();
        let previous_wm = watermark::mtime_ms(&wm_path);
        assert!(watermark::is_fresh(&wm_path, 10 * 60 * 1000));

        let mut file = fs::OpenOptions::new().append(true).open(&active).unwrap();
        writeln!(
            file,
            r#"{{"type":"message","id":"a1","parentId":"u1","timestamp":"2026-01-01T00:00:02.000Z","message":{{"role":"assistant","content":[{{"type":"text","text":"New active-session answer"}}]}}}}"#,
        )
        .unwrap();
        let other = sessions_dir.join("2026-06-03T12-20-00-000Z_019e8d6c-e63a-7e52-8290-f77811e9fdad.jsonl");
        fs::write(
            &other,
            concat!(
                r#"{"type":"session","version":3,"id":"019e8d6c-e63a-7e52-8290-f77811e9fdad","timestamp":"2026-01-01T00:00:03.000Z","cwd":"/tmp/proj"}"#,
                "\n",
                r#"{"type":"message","id":"u2","parentId":null,"timestamp":"2026-01-01T00:00:04.000Z","message":{"role":"user","content":[{"type":"text","text":"Other session request"}]}}"#,
                "\n",
            ),
        )
        .unwrap();

        let bodies = |db: &DB| -> Vec<String> {
            let mut stmt = db.query("SELECT body FROM document").unwrap();
            stmt.query_map((), |row| row.get::<_, String>(0))
                .unwrap()
                .map(|r| r.unwrap())
                .collect()
        };

        assert!(has_work(Some(active_id)));
        assert_eq!(ingest_pi(&mut db, Some(active_id), true).unwrap(), 1);
        assert!(!bodies(&db).iter().any(|b| b.contains("New active-session answer")));
        assert_eq!(watermark::mtime_ms(&wm_path), previous_wm);
        assert!(has_work(None), "the skipped session must remain pending");

        assert_eq!(ingest_pi(&mut db, None, true).unwrap(), 2);
        assert!(bodies(&db).iter().any(|b| b.contains("New active-session answer")));
        assert!(watermark::mtime_ms(&wm_path) > previous_wm);
        assert!(!has_work(None));
    }
}
