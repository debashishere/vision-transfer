# 0008. Separate Embedding Provider and Vision Enricher Plugins

Retrieval backbones (CLIP, SigLIP, MobileCLIP) and perception VLMs (such as Mirage) serve fundamentally different roles—producing comparable FAISS vectors versus structured metadata like tags and OCR. We decided to split pluggable models into two distinct interfaces (`Embedding Provider` and `Vision Enricher`) rather than a single generic model abstraction, so vector search remains strictly typed by embedding geometry while ingestion enrichment stays optional and decoupled.
