# 0006. Dual Ingestion Protocol (Multipart Files and Remote Image URLs)

## Context
E-commerce backends typically store millions of catalog images in object storage (S3/GCS/CDN). Pushing raw image binaries through multipart HTTP is bandwidth-prohibitive and fragile during bulk catalog imports, whereas interactive admin dashboards and local testing benefit from direct multipart binary uploads.

## Decision
Support dual ingestion on `/collections/{collection_id}/items`:
1. JSON batch ingestion taking lists of items with remote image URLs (`image_url`), processed asynchronously with connection pooling and batch embedding.
2. Multipart binary file ingestion for direct interactive uploads.

## Rationale
Enables seamless integration with modern cloud-hosted e-commerce catalogs without redundant network hops, while maintaining simple local developer and admin tooling ergonomics.
