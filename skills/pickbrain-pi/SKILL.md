---
name: pickbrain
description: Search the user's personal knowledge base, including browser bookmarks, saved papers, arXiv and alphaXiv abstracts, Freehand and other AI coding sessions, and Slack. Use when the user wants to find something they bookmarked, saved, previously read, or discussed.
---

# Pickbrain — Recall for Pi

Use `pickbrain_search` first for personal recall. Choose the source from the request:

- “Find a paper in my bookmarks” or “find that link I saved” → `type: "bookmarks"`. Search by topic even if the user doesn't remember the title.
- “What did we discuss about X?” → `type: "pi"` by default, or the named source if specified (for example, `type: "freehand"` for Freehand history).
- “Where did I see something about X?” → `allSources: true` when the source is unknown. This searches indexed material, not browsing history.

## Preferred Pi Usage

If the `pickbrain_search` tool is available, use it first. It automatically:

- defaults to `type: "pi"`
- passes the current Pi session to pickbrain
- suppresses ingest progress noise
- limits results to a small useful set unless asked otherwise

Examples:

- Search Pi history: `{ "query": "auth middleware fix" }`
- Search current Pi session: `{ "query": "install target", "current": true }`
- Exclude current Pi session: `{ "query": "dropbox witchcraft", "excludeCurrent": true }`
- Search Freehand history: `{ "query": "auth middleware fix", "type": "freehand" }`
- Search all coding agents: `{ "query": "extension api", "type": "pi,claude,codex,freehand,gemini" }`
- Find a saved paper by topic: `{ "query": "memory-efficient attention", "type": "bookmarks" }`
- Search everything, including Slack and bookmarks: `{ "query": "launch plan", "allSources": true }`
- Dump a session: `{ "dump": "<session-id>", "turns": "2-4" }`

## Slash Command

The Pi extension also registers:

```text
/pickbrain <query>
```

This searches Pi sessions by default. Pass flags to override:

```text
/pickbrain --type freehand auth middleware
/pickbrain --type pi,claude,codex,freehand,gemini auth middleware
/pickbrain --type bookmarks memory-efficient attention
/pickbrain --dump <session-id> --turns 2-4
```

## Bash Fallback

If the tool is unavailable, run `pickbrain` via Bash:

```bash
pickbrain -q --type pi "$ARGUMENTS"          # Pi discussions
pickbrain -q --type freehand "$ARGUMENTS"    # Freehand history
pickbrain -q --type bookmarks "$ARGUMENTS"   # saved links and papers
pickbrain -q "$ARGUMENTS"                    # unknown source
```

Pickbrain automatically ingests new sessions before each search. First run can take longer while building the local database.

## Interpreting Results

For bookmarks, use `type: "bookmarks"` (CLI: `--type bookmarks`). Search saved titles and available arXiv and alphaXiv abstracts, not full papers or ordinary page contents. Cite the saved title and URL. The result also identifies the browser.

Session results include:

- timestamp and project directory
- source: usually `pi`, or `claude`, `codex`, `freehand`, `gemini`, `slack` if requested
- session ID and turn number
- relevant matching text

Present results as a concise summary and quote the most relevant excerpts. To dig deeper:

```bash
pickbrain -q --dump <session-id> --turns <start>-<end>
```

## Useful CLI Filters

```bash
pickbrain -q --type pi "<query>"       # only Pi sessions
pickbrain -q --current "<query>"       # current calling session when detectable
pickbrain -q --exclude-current "<query>"
pickbrain -q --session <session-id> "<query>"
pickbrain -q --since 7d "<query>"
pickbrain -q -n 20 "<query>"
```

## Notes

- Freehand sessions are indexed from `~/.freehand/sessions/<id>/log/journal.jsonl`, not the editable model context. Compaction does not erase their history; rewound interactions are removed when reindexed. Set `EXTRA_FREEHAND_DIRS` to include additional `.freehand` directories.
- To resume a Freehand result, give the user `freehand --resume <session-id>`; do not launch an interactive agent from a tool yourself.
- The database lives at `~/.pickbrain/pickbrain.db`.
- Results are ranked by semantic similarity and may not contain exact query words.
- For best Pi integration, keep the Pi extension installed in `~/.pi/agent/extensions/pickbrain/`.
