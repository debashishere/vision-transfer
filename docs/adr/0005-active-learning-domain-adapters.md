# 0005. Two-Stage Active Learning with Per-Collection Adapters

## Context
Fine-tuning the global CLIP model directly inside a multi-collection platform risks catastrophic forgetting and alters similarity spaces for unrelated collections (e.g. tuning for apparel could degrade art matching). Additionally, boundary images discovered through unsupervised clustering require external ground-truth supervision (labels or pairs) before gradient updates can occur.

## Decision
Structure Active Learning as a two-stage workflow: (1) Uncertainty Sampling (`POST /collections/{id}/active-learning/sample`) to extract ambiguous boundary items via K-Means distance metrics, and (2) Supervised Fine-Tuning (`POST /collections/{id}/active-learning/fine-tune`) taking confirmed pairs. Parameter updates are constrained to per-collection domain adapters (projection heads or LoRA layers), preserving the frozen base CLIP weights.

## Rationale
Prevents cross-collection interference, enables per-catalog specialization, and provides a clear API boundary for external human labeling or telemetry-driven feedback systems.
