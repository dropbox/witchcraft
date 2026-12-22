---
name: pickbrain
description: Search Pi, Claude Code, Codex, Freehand, Gemini, and Slack conversations, memories, authored files, browser bookmark titles, and available arXiv and alphaXiv abstracts. Use for requests like "what did we discuss about X?", "find where we fixed Y", or "find the paper I bookmarked about sparse attention".
allowed-tools: Bash mcp__pickbrain__search_knowledge mcp__pickbrain__read_session mcp__pickbrain__list_recent_sessions mcp__pickbrain__list_projects
---

# Pickbrain — Semantic Search for Coding History, Slack, and Bookmarks

Search past Pi, Claude Code, Codex, Freehand, and Gemini sessions, Slack messages, memory files, authored files, and browser bookmarks using semantic search.

## Installation

Build and install from the repo root:

```bash
make pickbrain
# then copy or symlink the binary to somewhere on your PATH:
ln -sf "$(pwd)/pickbrain" ~/bin/pickbrain
```

The binary embeds its own model weights (`embed-assets` feature), so no separate assets directory is needed.

## MCP search

Prefer the persistent Pickbrain MCP server (`pickbrain --mcp`) to avoid starting a new process for each query. Use `search_knowledge` with a nonempty `query` and one optional `source`. Omit `source` when the user doesn't know where they saw something. For saved links and papers, use `{"source": "bookmarks", "query": "memory-efficient attention"}` and cite the saved title and URL.

Read surrounding turns with `read_session` using the returned `session_id` and a narrow `turns` range such as `"2-4"`. Use `list_recent_sessions` or `list_projects` for browsing. MCP searches the existing index; run `pickbrain` to refresh it or `pickbrain --watch` to keep it current.

## CLI fallback

Use the Bash examples below only when MCP is unavailable or lacks the requested filter. Run `pickbrain` with the user’s query:

```bash
pickbrain "$ARGUMENTS"
```

Pickbrain automatically ingests new Pi/Claude/Codex/Freehand/Gemini sessions, Slack conversations (from the desktop app's local IndexedDB), memories, project config files, and browser bookmarks before each search.

## Finding bookmarks and papers

When the user asks for a saved link or a paper they bookmarked, search by title or topic:

```bash
pickbrain --type bookmarks "memory-efficient attention"
```

Pickbrain searches bookmark titles from Firefox, Chrome, Chromium, Brave, Edge, and Vivaldi. For arXiv and alphaXiv papers it also searches the abstract when available. It does not index full papers or ordinary page contents. Return the saved title and URL, and use the abstract to explain why a paper matches.

## Interpreting Results

Conversation results include:
- **Timestamp** and **project directory** (or **channel name** for Slack results)
- **Source** — `pi`, `claude`, `codex`, `freehand`, `gemini`, or `slack`
- **Session ID** and **turn number** (coding-agent sessions) or **channel + thread ID** (Slack)
- **Matching text** — the relevant chunk from the conversation

Slack results show `thr:TIMESTAMP` for threaded conversations. This thread ID can be passed to `--session` or `--dump` to filter/view that thread.

Present results as a concise summary. Quote the most relevant excerpts. If the user wants to dig deeper into a specific session, use `--dump`:

```bash
pickbrain --dump <session-id> [--turns <start>-<end>]
pickbrain --dump <channel-name> [--turns <start>-<end>] [--since 7d]
pickbrain --dump thr:<thread-ts>
```

Slack results include `(you: Name (@handle))` to identify the logged-in user.

## Filtering

To search within the current (calling) session:

```bash
pickbrain --current "<query>"
```

To search within a specific session, channel, or thread:

```bash
pickbrain --session <session-id> "<query>"
pickbrain --channel <channel-name> "<query>"
pickbrain --session thr:<thread-ts> "<query>"
```

`--channel` is an alias for `--session`.

To exclude the current (calling) session from results:

```bash
pickbrain --exclude-current "<query>"
```

To filter by git branch:

```bash
pickbrain --branch <branch-name> "<query>"
pickbrain --branch . "<query>"          # . = current branch
```

To exclude specific sessions from results (comma-separated or repeated):

```bash
pickbrain --exclude <uuid1>,<uuid2> "<query>"
pickbrain --exclude <uuid1> --exclude <uuid2> "<query>"
```

To search only recent history:

```bash
pickbrain --since 24h "<query>"
pickbrain --since 7d "<query>"
pickbrain --since 2w "<query>"
```

To filter by source type (pi, claude, codex, freehand, gemini, slack, bookmarks):

```bash
pickbrain --type bookmarks "<query>"
pickbrain --type slack "<query>"
pickbrain --type freehand "<query>"
pickbrain --type claude,codex,freehand "<query>"
```

Use `--type freehand` when the user names Freehand; omit `--type` when the source is unknown.

To filter Slack results by DM or non-DM:

```bash
pickbrain --dm "<query>"          # only DMs
pickbrain --no-dm "<query>"       # only channels (exclude DMs)
```

To show only Slack conversations with unread messages:

```bash
pickbrain --unread "<query>"
```

To control the number of results (0 = unlimited; default: unlimited in TUI, 20 in pipe):

```bash
pickbrain -n 50 "<query>"
pickbrain -n 0 "<query>"          # all results
```

When any filter is active (`--type`, `--session`, `--channel`, `--dm`, `--no-dm`, `--unread`, `--since`), the query can be omitted to browse matching results sorted by date:

```bash
pickbrain --type slack --unread
pickbrain --channel general --since 7d
pickbrain --dm --since 24h
```

## Notes

- Freehand sessions are indexed from `~/.freehand/sessions/<id>/log/journal.jsonl`, not the editable model context. Compaction does not erase their history; rewound interactions are removed when reindexed. Set `EXTRA_FREEHAND_DIRS` to include additional `.freehand` directories.
- To resume a Freehand result, give the user `freehand --resume <session-id>`; do not launch an interactive agent from a tool yourself.
- The first ingest can take several minutes while fetching paper abstracts. Subsequent searches auto-ingest incrementally.
- The database lives at `~/.pickbrain/pickbrain.db`.
- Results are ranked by semantic similarity — they may not contain the exact query words.
- The active session's JSONL is skipped during ingest if it was indexed less than 10 minutes ago. If the active session can't be detected (e.g. on Windows), everything is ingested eagerly.
