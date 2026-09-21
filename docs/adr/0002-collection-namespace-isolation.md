# 0002. Collection-Based Namespace Isolation

## Context
A generic visual search platform needs to serve diverse catalogs (e.g., apparel, electronics, art) and potentially multiple tenants without cross-domain vector contamination or requiring a separate microservice deployment for each catalog.

## Decision
Introduce first-class `Collection` namespaces identified by `collection_id`. All item ingestion, search, deletion, and index management operations are scoped to a collection. Each collection encapsulates its own FAISS vector index and item metadata store.

## Rationale
Isolated collections prevent similarity dilution across divergent product verticals, enable per-collection lifecycle management (e.g., rebuilding, exporting, or wiping an index), and allow a single microservice instance to power multiple backends or catalogs.
