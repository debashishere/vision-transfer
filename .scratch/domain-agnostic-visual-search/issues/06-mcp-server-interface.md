# 06: Model Context Protocol (MCP) Server Interface

**What to build:** Native Model Context Protocol (MCP) server running via `stdio` transport. Exposes visual search, natural language semantic search, item ingestion, and collection management tools directly to AI agents (Cursor, Claude Code, Antigravity, LLM shopping assistants) over the shared core engine.

**Blocked by:** 04: Dual-Modal Search with Group Rollup & Metadata Filtering

**Status:** completed

- [x] Standalone executable entrypoint (`mcp_server.py`) implementing the Model Context Protocol over `stdio`
- [x] Exposes `list_collections` tool returning collection summaries, total item counts, and status
- [x] Exposes `visual_search` tool allowing an AI agent to query a collection using a local image path or public image URL
- [x] Exposes `semantic_text_search` tool allowing an AI agent to query a collection using natural language prompts with optional metadata filters
- [x] Exposes `ingest_items` tool allowing an AI agent to register new catalog items and images into a collection
- [x] Tool responses format cleanly as structured text and image blocks easily interpreted by LLMs
- [x] Tests verify that the MCP server initializes over `stdio`, registers all tools with correct JSON schemas, and responds accurately to tool calls

