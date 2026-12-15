//! Browser bookmarks. Never visit arbitrary bookmarked URLs: construct requests
//! from validated paper identifiers, and cache even unsuccessful lookups.
use anyhow::{Context, Result};
use pickbrain_watch::Browser;
use regex::Regex;
use rusqlite::{Connection, OpenFlags, OptionalExtension};
use scraper::{Html, Selector};
use serde_json::Value;
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::{Duration, Instant};
use uuid::Uuid;
use witchcraft::DB;

use crate::watermark;

pub fn watermark_path() -> PathBuf {
    crate::pickbrain_dir().join("bookmarks-v3.watermark")
}

struct Changes {
    stores: BTreeSet<PathBuf>,
    changed: Vec<(Browser, PathBuf)>,
}

// The watermark records which stores were scanned, not just when. A restored
// store can predate the watermark, and a removed one has no mtime at all.
fn changes(roots: Vec<(Browser, PathBuf)>, stamp: &Path) -> Option<Changes> {
    let previous = fs::read(stamp)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<BTreeSet<PathBuf>>(&bytes).ok());
    let since = watermark::mtime_ms(stamp);
    let mut stores = BTreeSet::new();
    let mut changed = Vec::new();
    for (browser, root) in roots {
        for dir in browser.profiles(&root) {
            // The Firefox WAL belongs to places.sqlite, whereas each Chromium
            // file is an independent store with its own GUID namespace.
            let files = browser.files();
            let names = match browser {
                Browser::Firefox => &files[..1],
                Browser::Chromium(_) => files,
            };
            for name in names {
                let path = dir.join(name);
                if !path.is_file() {
                    continue;
                }
                if !previous.as_ref().is_some_and(|known| known.contains(&path))
                    || watermark::file_newer_than(&path, since)
                    || (browser == Browser::Firefox
                        && watermark::file_newer_than(&dir.join(files[1]), since))
                {
                    changed.push((browser, path.clone()));
                }
                stores.insert(path);
            }
        }
    }
    (!changed.is_empty() || previous.as_ref() != Some(&stores))
        .then_some(Changes { stores, changed })
}

fn pending_changes() -> Option<Changes> {
    changes(
        pickbrain_watch::browser_roots(&crate::home_dir()),
        &watermark_path(),
    )
}

pub fn has_work() -> bool {
    pending_changes().is_some()
}

struct Bookmark {
    guid: String,
    title: String,
    url: String,
    added: i64,
    modified: i64,
}

fn read_places(path: &Path) -> rusqlite::Result<Vec<Bookmark>> {
    let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    conn.busy_timeout(Duration::ZERO)?;
    let mut stmt = conn.prepare(
        "SELECT b.guid, coalesce(nullif(trim(b.title), ''), p.title, ''), p.url,
                b.dateAdded, b.lastModified
         FROM moz_bookmarks b JOIN moz_places p ON b.fk = p.id
         WHERE b.type = 1 AND (p.url LIKE 'https://%' OR p.url LIKE 'http://%')",
    )?;
    let rows = stmt.query_map([], |row| {
        Ok(Bookmark {
            guid: row.get(0)?,
            title: row.get(1)?,
            url: row.get(2)?,
            added: row.get(3)?,
            modified: row.get(4)?,
        })
    })?;
    rows.collect()
}

fn load_chromium(path: &Path) -> Result<Vec<Bookmark>> {
    fn visit(node: &Value, out: &mut Vec<Bookmark>) -> Result<()> {
        match node["type"].as_str() {
            Some("folder") => {
                for child in node["children"]
                    .as_array()
                    .context("missing bookmark children")?
                {
                    visit(child, out)?;
                }
            }
            Some("url") => {
                let url = node["url"].as_str().context("missing bookmark URL")?;
                if !url.starts_with("https://") && !url.starts_with("http://") {
                    return Ok(());
                }
                let guid = node["guid"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .or_else(|| node["id"].as_str())
                    .context("missing bookmark ID")?;
                // Chrome stores microseconds since 1601, not the Unix epoch.
                let added = node["date_added"]
                    .as_str()
                    .and_then(|s| s.parse::<i64>().ok())
                    .filter(|&t| t > 0)
                    .map_or(0, |t| t - 11_644_473_600_000_000);
                out.push(Bookmark {
                    guid: guid.to_owned(),
                    title: node["name"].as_str().unwrap_or_default().to_owned(),
                    url: url.to_owned(),
                    added,
                    modified: added,
                });
            }
            _ => {}
        }
        Ok(())
    }

    let json: Value = serde_json::from_slice(&fs::read(path)?)?;
    let roots = json["roots"]
        .as_object()
        .context("missing bookmark roots")?;
    let mut bookmarks = Vec::new();
    for root in roots.values() {
        visit(root, &mut bookmarks)?;
    }
    Ok(bookmarks)
}

fn load_profile(browser: Browser, path: &Path) -> Result<Vec<Bookmark>> {
    if matches!(browser, Browser::Chromium(_)) {
        return load_chromium(path);
    }
    match read_places(path) {
        Err(e)
            if matches!(
                e.sqlite_error_code(),
                Some(rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked)
            ) =>
        {
            // Firefox often holds an exclusive lock. Include the WAL so recent
            // bookmarks are visible without writing to the live profile.
            let tmp = tempfile::tempdir()?;
            let copy = tmp.path().join("places.sqlite");
            fs::copy(path, &copy)?;
            let wal = path.with_file_name("places.sqlite-wal");
            if wal.exists() {
                fs::copy(wal, tmp.path().join("places.sqlite-wal"))?;
            }
            Ok(read_places(&copy)?)
        }
        result => Ok(result?),
    }
}

fn paper_endpoint(url: &str) -> Option<String> {
    static ARXIV: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(concat!(
            r"(?i)^https?://(?:(?:www|export)\.)?(?:arxiv|alphaxiv)\.org/",
            r"(?:abs|pdf|html|overview)/([0-9]{4}\.[0-9]{4,5}|[a-z][a-z.-]*/[0-9]{7})",
            r"(v[0-9]+)?(?:\.pdf)?/?(?:[?#]|$)"
        ))
        .unwrap()
    });
    let c = ARXIV.captures(url)?;
    Some(format!(
        "https://arxiv.org/abs/{}{}",
        &c[1],
        c.get(2).map_or("", |m| m.as_str())
    ))
}

fn parse_abstract(body: &str) -> Option<String> {
    let html = Html::parse_document(body);
    let selector = Selector::parse("blockquote.abstract").unwrap();
    let block = html.select(&selector).next()?;
    let text = block.text().collect::<String>();
    let text = text.trim().trim_start_matches("Abstract:");
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    (!text.is_empty()).then_some(text)
}

fn cached_abstract(
    db: &DB,
    endpoint: &str,
    fetch: &mut impl FnMut(&str) -> Result<String>,
) -> Result<Option<String>> {
    let cached = db
        .query("SELECT abstract FROM pickbrain_papers WHERE endpoint = ?1")?
        .query_row([endpoint], |row| row.get::<_, Option<String>>(0))
        .optional()?;
    if let Some(text) = cached {
        return Ok(text);
    }
    let text =
        match fetch(endpoint).and_then(|body| parse_abstract(&body).context("missing abstract")) {
            Ok(text) => Some(text),
            Err(e) => {
                log::warn!("bookmark abstract unavailable ({endpoint}): {e}");
                None
            }
        };
    db.query("INSERT INTO pickbrain_papers(endpoint, abstract) VALUES (?1, ?2)")?
        .execute((endpoint, &text))?;
    Ok(text)
}

fn sync_profile(
    db: &mut DB,
    browser: Browser,
    profile: &Path,
    bookmarks: Vec<Bookmark>,
    mut fetch: impl FnMut(&str) -> Result<String>,
) -> Result<usize> {
    db.execute(
        "CREATE TABLE IF NOT EXISTS pickbrain_papers(endpoint TEXT PRIMARY KEY, abstract TEXT)",
    )?;
    db.execute("CREATE TABLE IF NOT EXISTS pickbrain_bookmarks(profile TEXT, uuid TEXT PRIMARY KEY, modified INTEGER)")?;
    let namespace = browser.name().to_ascii_lowercase();
    let profile = profile.to_string_lossy();
    let mut old = db
        .query("SELECT uuid, modified FROM pickbrain_bookmarks WHERE profile = ?1")?
        .query_map([profile.as_ref()], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
        })?
        .collect::<rusqlite::Result<HashMap<_, _>>>()?;
    let mut count = 0;
    for b in bookmarks {
        let title = match b.title.trim() {
            "" => b.url.as_str(),
            title => title,
        };
        let uuid = Uuid::new_v5(
            &Uuid::NAMESPACE_URL,
            format!("{namespace}:{profile}:{}", b.guid).as_bytes(),
        );
        // Chromium has no reliable edit timestamp on URL nodes. Fingerprint only
        // indexed fields, ignoring folder moves and date_last_used updates.
        let revision = match browser {
            Browser::Firefox => b.modified,
            Browser::Chromium(_) => {
                Uuid::new_v5(&uuid, format!("{}\0{title}\0{}", b.added, b.url).as_bytes()).as_u128()
                    as i64
            }
        };
        if old.remove(&uuid.to_string()) == Some(revision) {
            continue;
        }
        let mut body = title.to_owned();
        if let Some(endpoint) = paper_endpoint(&b.url) {
            if let Some(text) = cached_abstract(db, &endpoint, &mut fetch)? {
                body.push_str("\n\n");
                body.push_str(&text);
            }
        }
        let metadata = serde_json::json!({
            "source": "bookmarks", "project": browser.name(), "session_id": b.url,
            "url": b.url, "session_name": title, "turn": 1, "mtime_ms": b.modified / 1000,
        });
        let date = chrono::DateTime::from_timestamp_micros(b.added)
            .and_then(|d| iso8601_timestamp::Timestamp::parse(&d.to_rfc3339()));
        db.add_doc(None, &uuid, date, &metadata.to_string(), &body, None)?;
        db.query("INSERT OR REPLACE INTO pickbrain_bookmarks VALUES (?1, ?2, ?3)")?
            .execute((profile.as_ref(), uuid.to_string(), revision))?;
        count += 1;
    }
    Ok(count + remove_bookmarks(db, old.keys())?)
}

fn remove_bookmarks<'a>(db: &mut DB, uuids: impl Iterator<Item = &'a String>) -> Result<usize> {
    let mut count = 0;
    for uuid in uuids {
        db.remove_doc(&Uuid::parse_str(uuid)?)?;
        db.query("DELETE FROM pickbrain_bookmarks WHERE uuid = ?1")?
            .execute([uuid])?;
        count += 1;
    }
    Ok(count)
}

fn prune_missing(db: &mut DB, stores: &BTreeSet<PathBuf>) -> Result<(usize, bool)> {
    db.execute("CREATE TABLE IF NOT EXISTS pickbrain_bookmarks(profile TEXT, uuid TEXT PRIMARY KEY, modified INTEGER)")?;
    let indexed = db
        .query("SELECT DISTINCT profile FROM pickbrain_bookmarks")?
        .query_map([], |row| row.get::<_, String>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let mut count = 0;
    let mut complete = true;
    for profile in indexed {
        let path = Path::new(&profile);
        // Discovery can skip unreadable directories. Require a direct NotFound
        // before discarding anything, including stores from pre-manifest indexes.
        if stores.contains(path) {
            continue;
        }
        if !matches!(path.try_exists(), Ok(false)) {
            complete = false;
            continue;
        }
        let uuids = db
            .query("SELECT uuid FROM pickbrain_bookmarks WHERE profile = ?1")?
            .query_map([&profile], |row| row.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        count += remove_bookmarks(db, uuids.iter())?;
    }
    Ok((count, complete))
}

pub fn ingest(db: &mut DB, quiet: bool) -> Result<usize> {
    // Stamp the start, not the end: bookmarks may change during paper lookups.
    let started = std::time::SystemTime::now();
    let Some(Changes { stores, changed }) = pending_changes() else {
        return Ok(0);
    };
    let stamp = tempfile::NamedTempFile::new_in(crate::pickbrain_dir())?;
    serde_json::to_writer(&stamp, &stores)?;
    stamp.as_file().set_modified(started)?;
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(10)))
        .max_redirects(0)
        .build()
        .into();
    let mut last_arxiv: Option<Instant> = None;
    let (mut count, mut complete) = prune_missing(db, &stores)?;
    for (browser, path) in changed {
        let bookmarks = match load_profile(browser, &path) {
            Ok(items) => items,
            Err(e) => {
                log::warn!("cannot read {}: {e}", path.display());
                complete = false;
                continue;
            }
        };
        crate::print_ingest_path(&path, quiet);
        count += sync_profile(db, browser, &path, bookmarks, |endpoint| {
            if let Some(last) = last_arxiv {
                std::thread::sleep(Duration::from_secs(3).saturating_sub(last.elapsed()));
            }
            last_arxiv = Some(Instant::now());
            Ok(agent
                .get(endpoint)
                .call()?
                .body_mut()
                .with_config()
                .limit(2_000_000)
                .read_to_string()?)
        })?;
    }
    if complete {
        stamp.persist(watermark_path())?;
    } else {
        // A newly indexed store may disappear before the failed store recovers.
        watermark::remove(&watermark_path());
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paper_urls() {
        for url in [
            "https://arxiv.org/pdf/2301.12345v2.pdf#page=2",
            "https://www.alphaxiv.org/abs/2301.12345v2?foo=bar",
            "https://arxiv.org/html/2301.12345v2",
        ] {
            assert_eq!(
                paper_endpoint(url).as_deref(),
                Some("https://arxiv.org/abs/2301.12345v2")
            );
        }
        assert_eq!(
            paper_endpoint("https://arxiv.org/pdf/hep-th/9901001.pdf").as_deref(),
            Some("https://arxiv.org/abs/hep-th/9901001")
        );
        for url in [
            "https://arxiv.org.evil.test/abs/2001.12345",
            "https://example.org/?url=https://arxiv.org/abs/2301.12345",
            "https://openreview.net/pdf?id=abc",
        ] {
            assert!(paper_endpoint(url).is_none());
        }
    }

    #[test]
    fn chromium_folders_edits_and_shared_papers() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let mut db = DB::new(tmp.path().join("test.db"))?;
        let chrome = Browser::Chromium("Chrome");
        let path = tmp.path().join("Bookmarks");
        let mut tree = serde_json::json!({"roots": {
            "bookmark_bar": {"type":"folder", "children":[
                {"type":"folder", "children":[
                    {"type":"url", "guid":"page", "name":"Page", "url":"https://example.org/", "date_added":"13344473600000000"},
                    {"type":"url", "id":"3", "name":"Internal", "url":"chrome://settings/"}
                ]}
            ]},
            "other": {"type":"folder", "children":[
                {"type":"url", "id":"4", "name":"Paper", "url":"https://alphaxiv.org/abs/2301.12345"}
            ]}
        }});
        fs::write(&path, tree.to_string())?;
        let items = load_profile(chrome, &path)?;
        assert_eq!(items.len(), 2);
        assert_eq!(
            items.iter().find(|b| b.guid == "page").unwrap().added,
            1_700_000_000_000_000
        );
        assert_eq!(
            sync_profile(&mut db, chrome, &path, items, |url| {
                assert_eq!(url, "https://arxiv.org/abs/2301.12345");
                Ok("<blockquote class='abstract'>Summary</blockquote>".into())
            })?,
            2
        );
        assert_eq!(
            sync_profile(
                &mut db,
                chrome,
                &path,
                load_profile(chrome, &path)?,
                |_| panic!()
            )?,
            0
        );
        let brave = Browser::Chromium("Brave");
        assert_eq!(
            sync_profile(
                &mut db,
                brave,
                &tmp.path().join("Brave/Bookmarks"),
                load_profile(brave, &path)?,
                |_| panic!()
            )?,
            2
        );
        tree["roots"]["bookmark_bar"]["children"][0]["children"][0]["name"] = "Renamed".into();
        tree["roots"]["other"]["children"] = serde_json::json!([]);
        fs::write(&path, tree.to_string())?;
        assert_eq!(
            sync_profile(
                &mut db,
                chrome,
                &path,
                load_profile(chrome, &path)?,
                |_| panic!()
            )?,
            2
        );
        let rows = db.query("SELECT json_extract(metadata, '$.project') || ':' || body FROM document ORDER BY 1")?
            .query_map([], |row| row.get::<_, String>(0))?.collect::<rusqlite::Result<Vec<_>>>()?;
        assert_eq!(
            rows,
            ["Brave:Page", "Brave:Paper\n\nSummary", "Chrome:Renamed"]
        );
        fs::write(&path, "{}")?;
        assert!(load_profile(chrome, &path).is_err());
        Ok(())
    }

    #[test]
    fn independent_stores_untitled_papers_and_deletions() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path().join("Chrome");
        let profile = root.join("Default");
        fs::create_dir_all(&profile)?;
        let local = profile.join("Bookmarks");
        let account = profile.join("AccountBookmarks");
        let chrome = Browser::Chromium("Chrome");
        let stamp = tmp.path().join("watermark");
        let scan = || changes(vec![(chrome, root.clone())], &stamp);
        let mut db = DB::new(tmp.path().join("test.db"))?;
        let save = |path: &Path, title: &str, url: &str| {
            let tree = serde_json::json!({"roots": {"other": {"type":"folder", "children":[
                {"type":"url", "guid":"shared", "name":title, "url":url}
            ]}}});
            fs::write(path, tree.to_string())
        };
        let paper = "https://arxiv.org/abs/2301.12345";
        save(&local, "Page", "https://example.org/")?;
        save(&account, "  ", paper)?;
        let first = scan().unwrap();
        assert_eq!(first.changed.len(), 2);
        for (browser, path) in first.changed {
            assert_eq!(
                sync_profile(
                    &mut db,
                    browser,
                    &path,
                    load_profile(browser, &path)?,
                    |_| { Ok("<blockquote class='abstract'>Summary</blockquote>".into()) }
                )?,
                1
            );
        }
        fs::write(&stamp, serde_json::to_vec(&first.stores)?)?;
        assert!(scan().is_none());
        let bodies = |db: &DB| -> Result<Vec<String>> {
            Ok(db
                .query("SELECT body FROM document ORDER BY body")?
                .query_map([], |row| row.get(0))?
                .collect::<rusqlite::Result<_>>()?)
        };
        let summary = format!("{paper}\n\nSummary");
        assert_eq!(bodies(&db)?, ["Page", &summary]);
        save(&local, "", "https://example.org/")?;
        sync_profile(
            &mut db,
            chrome,
            &local,
            load_chromium(&local)?,
            |_| panic!(),
        )?;
        assert_eq!(bodies(&db)?, [summary.as_str(), "https://example.org/"]);

        // An incomplete directory scan is not evidence that a store was deleted.
        assert_eq!(prune_missing(&mut db, &BTreeSet::new())?, (0, false));
        fs::write(&stamp, serde_json::to_vec(&first.stores)?)?;
        fs::remove_file(local)?;
        let second = scan().unwrap();
        assert!(second.changed.is_empty());
        assert_eq!(prune_missing(&mut db, &second.stores)?, (1, true));
        assert_eq!(bodies(&db)?, [summary]);
        fs::write(&stamp, serde_json::to_vec(&second.stores)?)?;
        fs::remove_dir_all(profile)?;
        assert_eq!(prune_missing(&mut db, &scan().unwrap().stores)?, (1, true));
        assert!(bodies(&db)?.is_empty());
        Ok(())
    }

    #[test]
    fn locked_places_and_incremental_index() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("places.sqlite");
        let firefox = Connection::open(&path)?;
        firefox.execute_batch("PRAGMA locking_mode=EXCLUSIVE; PRAGMA journal_mode=WAL;
            CREATE TABLE moz_places(id INTEGER PRIMARY KEY, title TEXT, url TEXT);
            CREATE TABLE moz_bookmarks(guid TEXT, type INTEGER, fk INTEGER, title TEXT, dateAdded INTEGER, lastModified INTEGER);
            INSERT INTO moz_places VALUES (1,'Page','https://example.org/'),(2,'Paper','https://arxiv.org/pdf/2301.12345'),
                (3,'Mirror','https://alphaxiv.org/abs/2301.12345'),(4,'Review','https://openreview.net/forum?id=abc'),
                (5,'Offline','https://arxiv.org/pdf/2301.99999');
            INSERT INTO moz_bookmarks SELECT id,1,id,NULL,1700000000000000,1 FROM moz_places;
            UPDATE moz_bookmarks SET title='Saved' WHERE fk=1;")?;
        let mut db = DB::new(tmp.path().join("test.db"))?;
        let mut calls = 0;
        assert_eq!(
            sync_profile(
                &mut db,
                Browser::Firefox,
                &path,
                load_profile(Browser::Firefox, &path)?,
                |endpoint| {
                    calls += 1;
                    match endpoint {
                "https://arxiv.org/abs/2301.12345" => Ok("<blockquote class='abstract mathjax'><span>Abstract:</span> A &amp; B\n here</blockquote>".into()),
                "https://arxiv.org/abs/2301.99999" => anyhow::bail!("offline"),
                other => panic!("unexpected request {other}"),
            }
                }
            )?,
            5
        );
        assert_eq!(calls, 2);
        let bodies = |db: &DB| -> Result<Vec<String>> {
            Ok(db
                .query("SELECT body FROM document ORDER BY body")?
                .query_map([], |row| row.get(0))?
                .collect::<rusqlite::Result<_>>()?)
        };
        assert_eq!(
            bodies(&db)?,
            [
                "Mirror\n\nA & B here",
                "Offline",
                "Paper\n\nA & B here",
                "Review",
                "Saved"
            ]
        );
        assert_eq!(
            sync_profile(
                &mut db,
                Browser::Firefox,
                &path,
                load_profile(Browser::Firefox, &path)?,
                |_| panic!()
            )?,
            0
        );
        firefox.execute_batch("DELETE FROM moz_bookmarks WHERE fk=1; UPDATE moz_bookmarks SET title='Updated', lastModified=2 WHERE fk IN (2,5);")?;
        assert_eq!(
            sync_profile(
                &mut db,
                Browser::Firefox,
                &path,
                load_profile(Browser::Firefox, &path)?,
                |_| panic!()
            )?,
            3
        );
        assert_eq!(
            bodies(&db)?,
            [
                "Mirror\n\nA & B here",
                "Review",
                "Updated",
                "Updated\n\nA & B here"
            ]
        );
        Ok(())
    }
}
