# 0007. Dual Interface Architecture (REST API and MCP Server)

## Context
Standard application backends (Node.js, Python, Go) communicate over HTTP/REST APIs, whereas modern AI agents, IDE assistants (e.g. Cursor, Claude, Antigravity), and agentic workflows interact via the Model Context Protocol (MCP). Dropping REST in favor of MCP would isolate traditional microservice backends; omitting MCP would prevent AI agents from leveraging the visual search engine natively.

## Decision
Adopt a dual-interface architecture over a single shared core engine (`core/` and `service/`). The service exposes:
1. **REST API (FastAPI)** for microservices, web apps, and batch pipelines.
2. **MCP Server** (`stdio` / SSE) exposing tools (`visual_search`, `semantic_text_search`, `ingest_catalog_items`, `list_collections`, etc.) for LLM agents.

## Rationale
Prevents duplicate logic while satisfying both traditional backend microservices and emerging AI agent tool-use patterns from a single codebase.
