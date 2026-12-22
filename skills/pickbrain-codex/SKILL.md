---
name: pickbrain
description: Search Pi, Claude Code, Codex, Freehand, Gemini, and Slack conversations, memories, authored files, browser bookmark titles, and available arXiv and alphaXiv abstracts. Use for requests like "what did we discuss about X?", "find where we fixed Y", or "find the paper I bookmarked about sparse attention".
---

# Pickbrain — Semantic Search for AI Coding History and Bookmarks

Search past Pi, Claude Code, Codex, Freehand, and Gemini conversations, memory files, authored files, and browser bookmarks using semantic search.

## MCP search

Prefer the persistent Pickbrain MCP server (`pickbrain --mcp`) to avoid starting a new process for each query. Use `search_knowledge` with a nonempty `query` and one optional `source`. Omit `source` when the user doesn't know where they saw something. For saved links and papers, use `{"source": "bookmarks", "query": "memory-efficient attention"}` and cite the saved title and URL.

Read surrounding turns with `read_session` using the returned `session_id` and a narrow `turns` range such as `"2-4"`. Use `list_recent_sessions` or `list_projects` for browsing. MCP searches the existing index; run `pickbrain` to refresh it or `pickbrain --watch` to keep it current.

## CLI fallback

Use the Bash examples below only when MCP is unavailable or lacks the requested filter. Run `pickbrain` with the user’s query:

```bash
pickbrain "$ARGUMENTS"
```

Pickbrain automatically ingests new Pi/Claude/Codex/Freehand/Gemini sessions, memories, browser bookmarks, and project config files (CLAUDE.md, AGENTS.md, and their @ references) before each search.

## Finding bookmarks and papers

When the user asks for a saved link or a paper they bookmarked, search by title or topic:

```bash
pickbrain --type bookmarks "memory-efficient attention"
```

Pickbrain searches bookmark titles from Firefox, Chrome, Chromium, Brave, Edge, and Vivaldi. For arXiv and alphaXiv papers it also searches the abstract when available. It does not index full papers or ordinary page contents. Return the saved title and URL, and use the abstract to explain why a paper matches.

## Interpreting Results

Conversation results include:
- **Source** — `pi`, `claude`, `codex`, `freehand`, `gemini`, or `slack`
- **Timestamp** and **project directory**
- **Session ID** and **turn number** — identifies the exact conversation turn
- **Matching text** — the relevant chunk from the conversation

Present results as a concise summary. Quote the most relevant excerpts. To dig deeper into a specific session:

```bash
pickbrain --dump <session-id> --turns <start>-<end>
```

## Filtering

Filter by source (`pi`, `claude`, `codex`, `freehand`, `gemini`, `slack`, or `bookmarks`):

```bash
pickbrain --type freehand "<query>"
pickbrain --type codex,freehand "<query>"
```

Use `--type freehand` when the user names Freehand; omit `--type` when the source is unknown.

Search within the current (calling) session:

```bash
pickbrain --current "<query>"
```

Search within a specific session by ID:

```bash
pickbrain --session <session-id> "<query>"
```

Exclude the current (calling) session from results:

```bash
pickbrain --exclude-current "<query>"
```

Exclude specific sessions by ID (comma-separated or repeated):

```bash
pickbrain --exclude <uuid1>,<uuid2> "<query>"
pickbrain --exclude <uuid1> --exclude <uuid2> "<query>"
```

Search only recent history:

```bash
pickbrain --since 24h "<query>"
pickbrain --since 7d "<query>"
pickbrain --since 2w "<query>"
```

## Notes

- Freehand sessions are indexed from `~/.freehand/sessions/<id>/log/journal.jsonl`, not the editable model context. Compaction does not erase their history; rewound interactions are removed when reindexed. Set `EXTRA_FREEHAND_DIRS` to include additional `.freehand` directories.
- To resume a Freehand result, give the user `freehand --resume <session-id>`; do not launch an interactive agent from a tool yourself.
- The first ingest can take several minutes while fetching paper abstracts. Subsequent searches are incremental.
- The database lives at `~/.pickbrain/pickbrain.db`.
- Results are ranked by semantic similarity — they may not contain the exact query words.
- The active session's JSONL is skipped during ingest if it was indexed less than 10 minutes ago. If the active session can't be detected, everything is ingested eagerly.
