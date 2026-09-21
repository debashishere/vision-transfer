# 0004. Dual-Modal Semantic Search (Image and Natural Language)

## Context
CLIP natively maps both images and natural language text to the identical 512-dimensional vector space. Restricting the platform to image-only uploads limits consumer backends that also need semantic text search (e.g. searching products by descriptive language or style keywords) or metadata-filtered queries.

## Decision
Support dual-modal search within each collection. Search queries can accept an image file or a natural language text query (`query_text`), mapped via the appropriate CLIP encoder into the vector space, with support for structured metadata attribute filtering.

## Rationale
Enables both reverse-image search and zero-shot natural language product discovery from a single endpoint without requiring additional vector indices, external text search engines, or complex synchronization between separate search infrastructures.
