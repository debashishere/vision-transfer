# 0001. Two-Tier Entity Model (Item, Group, Metadata)

## Context
The legacy service was hardcoded to an artwork/artist structure (`/gallery/add` mapped to `artist_id` and `/recommend` returned deduplicated artists). To make the platform business-domain agnostic and act as an extension for e-commerce and other backends, the service must support both granular item searches (e.g., exact product/SKU) and aggregated searches (e.g., deduplicating by parent product, brand, seller, or artist).

## Decision
Adopt a two-tier entity model where every indexed vector corresponds to a unique `item_id`, an optional `group_id`, and arbitrary `metadata`. The query API will support returning raw `item_id`s or deduplicating/rolling up by `group_id`.

## Rationale
This generalizes the service across e-commerce (products/brands/SKUs), art concierges (artists/artworks), real estate, and digital catalogs without forcing consumers to either sacrifice item-level specificity or perform external aggregation passes.
