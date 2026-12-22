---
name: pickbrain
description: Search the user's personal knowledge base, including browser bookmarks, saved papers, arXiv and alphaXiv abstracts, Freehand and other AI coding sessions, and Slack. Use when the user wants to find something they bookmarked, saved, previously read, or discussed.
---

# Pickbrain — Recall for Pi

Prefer the persistent Pickbrain MCP server (`pickbrain --mcp`) to avoid starting a new process for each query. Use `search_knowledge` with a nonempty `query` and one optional `source`. Omit `source` when the user doesn't know where they saw something. For saved links and papers, use `{"source": "bookmarks", "query": "memory-efficient attention"}` and cite the saved title and URL.

Read surrounding turns with `read_session` using the returned `session_id` and a narrow `turns` range such as `"2-4"`. Use `list_recent_sessions` or `list_projects` for browsing. MCP searches the existing index; run `pickbrain` to refresh it or `pickbrain --watch` to keep it current.

For prior Pi discussions, explicitly set `source: "pi"`. Use the named source instead when specified (e.g. `"freehand"`). With Pi's default MCP exposure, inspect `return await api("mcp__pickbrain")` in codemode, then call:

```js
return await tools.mcp__pickbrain__search_knowledge({query: "auth middleware fix", source: "pi"})
```

## CLI fallback

Use Bash if MCP is unavailable or for CLI-only filters such as `--current`, `--exclude-current`, or comma-separated sources.

```bash
pickbrain -q --type pi "$ARGUMENTS"          # Pi discussions
pickbrain -q --type freehand "$ARGUMENTS"    # Freehand history
pickbrain -q --type bookmarks "$ARGUMENTS"   # saved links and papers
pickbrain -q "$ARGUMENTS"                    # unknown source
```

Pickbrain automatically ingests new sessions before each search. First run can take longer while building the local database.

## Interpreting Results

For bookmarks, use `source: "bookmarks"` (CLI: `--type bookmarks`). Search saved titles and available arXiv and alphaXiv abstracts, not full papers or ordinary page contents. Cite the saved title and URL. The result also identifies the browser.

Session results include:

- timestamp and project directory
- source: usually `pi`, or `claude`, `codex`, `freehand`, `gemini`, `slack` if requested
- session ID and turn number
- relevant matching text

Present results as a concise summary and quote the most relevant excerpts. For the CLI equivalent of `read_session`:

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
