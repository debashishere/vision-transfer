# 03: Hugging Face Dual-Encoder & Image-Only Provider Families with Modality Guards

**What to build:** Built-in `Embedding Provider` adapters for additional open-weight Hugging Face dual-encoder families (such as SigLIP and custom CLIP checkpoints) as well as image-only vision encoders (such as DINOv2 with `supports_text=False`). Collections bound to an image-only provider support image ingestion, visual search, and metadata filtering while returning clear capability errors if a caller requests natural-language text search or text-pair fine-tuning.

**Blocked by:** 02: Per-Collection Embedding Binding, Persistence, and Dimension-Safe Search

**Status:** ready-for-agent

- [ ] Provides config-driven built-in `Embedding Provider` adapters for additional dual-encoder families (e.g., SigLIP / OpenCLIP) and image-only encoders (`supports_text=False`)
- [ ] All registered providers respect `trust_remote_code=False` by default unless explicitly opted in
- [ ] Text search queries (`query_text`) against a collection bound to an image-only provider return HTTP `400` via REST and a structured capability error via MCP
- [ ] Text-pair active-learning fine-tuning against an image-only collection returns HTTP `400` explaining that text embeddings are unsupported
- [ ] Visual image search, uncertainty sampling, and metadata filtering work end-to-end on collections backed by both dual-encoder and image-only providers
- [ ] Tests verify capability enforcement, vector L2 normalization, and search behavior across dual-modal and image-only mock/adapter providers
