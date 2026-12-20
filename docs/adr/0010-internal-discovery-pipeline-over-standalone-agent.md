# 0010. Internal Discovery Pipeline Over Standalone AI Agent

## Context & Decision
Populating and ranking a `Collection` from a product name or search phrase could be built either as an external autonomous AI agent calling Vision Transfer or as an internal pipeline inside the service. We decided to implement it as a deterministic orchestration pipeline in `service/`, exposed through Vision Transfer's existing `Dual-Interface Architecture` (REST API, Web UI, and MCP tools) rather than running a separate AI agent process.

## Rationale
Scoring, deduplicating, and ranking candidate images using Vision Transfer's own `Embedding Provider` and `Vision Enricher` is faster, cheaper, and testable, while exposing the capability as an MCP tool still allows external AI agents to orchestrate it on demand.
