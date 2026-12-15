---
name: pickbrain
description: Search AI coding sessions, Slack conversations, browser bookmark titles, and available arXiv and alphaXiv abstracts. Use to recall discussions, find previous implementations, or locate saved links and papers by topic.
---

# Pickbrain for Gemini

`pickbrain` provides semantic search and retrieval for past AI interactions, Slack conversations, and browser bookmarks (via `pickbrain --mcp` over stdio). Instead of searching by keywords, it understands the *meaning* of your questions to find relevant conversation turns. Run `pickbrain` once to build `~/.pickbrain/pickbrain.db` and `pickbrain --watch` (or `make pickbrain-install`) to keep the index updated in the background.

## Finding bookmarks and papers

For "find the paper I bookmarked about memory-efficient attention", call `search_knowledge` with:

```json
{"source": "bookmarks", "query": "memory-efficient attention"}
```

Search covers saved titles and available arXiv and alphaXiv abstracts, not full papers or ordinary page contents. Cite the title and saved URL (`Session`). `Project` identifies the browser. If the abstract is truncated, pass the saved URL as `session_id` to `read_session`.

## Tools

### 1. `search_knowledge`
Searches your indexed history for relevant context.
- **`query`**: (Required) Non-empty natural language description of what you are looking for.
- **`session_id`**: (Optional) Filter by session ID, Slack channel name/ID, Slack thread key (`thr:...`), or saved bookmark URL.
- **`source`**: (Optional) Filter by `gemini`, `claude`, `codex`, `pi`, `slack`, or `bookmarks`.
- **`project`**: (Optional) Filter by workspace directory basename or browser name (exact match, e.g. `witchcraft` or `Chrome`; see `list_projects`).
- **`since`**: (Optional) Duration filter like `"24h"`, `"7d"`, `"2w"`.
- **`limit`**: (Optional) Maximum number of results to return (default: `5`, `0` = unlimited).

**When to use**: Whenever the user asks "What did we talk about regarding X?" or "Find where we implemented Y."

### 2. `read_session`
Retrieves conversation turns or the indexed title and available abstract for a bookmark.
- **`session_id`**: (Required) The session ID, bookmark URL, or Slack `ConvKey` (`thr:...`) found in search results.
- **`turns`**: (Optional) Turn range like `"7-9"` or single turn `"7"` to conserve context tokens (defaults to the first 20 turns when omitted).
- **`since`**: (Optional) Duration filter like `"24h"`, `"7d"`, `"2w"`.
- **`include_thinking`**: (Optional) Include intermediate thinking blocks (default: `false`).

**When to use**: After finding a relevant turn via `search_knowledge`, use this (passing `turns` around the matched turn) to get the full context of the surrounding discussion.

### 3. `list_recent_sessions`
Shows the 20 most recent indexed sessions and bookmarks with a 150-character preview.

**When to use**: When the user wants to see what they were working on recently or wants a quick list of recent topics.

### 4. `list_projects`
Lists indexed project names and session counts. For bookmarks, the project is the browser name and the count is distinct saved URLs.

**When to use**: To get an overview of which projects have searchable history.

## Best Practices
- Always start with `search_knowledge` if the user's request is specific ("find the part where...").
- Use `list_recent_sessions` for vague requests ("what was I doing yesterday?").
- If a search result looks promising but is missing context, always call `read_session` to see the full interaction before summarizing for the user.
