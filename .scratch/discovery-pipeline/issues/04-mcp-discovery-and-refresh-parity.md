# 04: MCP Discovery & Refresh Tool Parity

**GitHub Issue:** #21

**What to build:** Exposes the `Discovery Pipeline` on the `Model Context Protocol (MCP) Server` so AI agents can create and refresh curated, ranked collections directly via `discover_collection` and `refresh_collection` tools with full parity with the REST API.

**Blocked by:** #20: On-Demand Collection Refresh & Discovery Provenance

**Status:** ready-for-agent

- [ ] Adds a `discover_collection` MCP tool accepting a search phrase, optional `collection_id`, model bindings, `top_n`, and `if_exists` collision mode
- [ ] Adds a `refresh_collection` MCP tool accepting `collection_id` and optional `top_n` / query overrides
- [ ] Returns structured JSON payloads with collection binding metadata, discovery provenance, ranked items (`discovery_rank`, `discovery_score`, `source_url`), and clear capability/validation errors
- [ ] MCP server integration tests verify `discover_collection` and `refresh_collection` parity across dual-modal and image-only collections
