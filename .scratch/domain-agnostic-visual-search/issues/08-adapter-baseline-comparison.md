# 08: Collection Adapter Baseline Comparison

**What to build:** Extend the evaluator to compare a frozen base CLIP representation with a trained per-collection adapter using the same labeled query set.

**Blocked by:** 05: Active Learning Loop; 07: Retrieval Evaluation Vertical Slice

**Status:** implemented

- [x] Capture the base-model evaluation before adapter training
- [x] Train or load a collection adapter using versioned training pairs
- [x] Capture the post-adapter evaluation using the same queries and filters
- [x] Report before/after metrics side by side
- [x] Verify that base CLIP parameters remain unchanged
- [x] Record adapter path, training epochs, learning rate, and training pair IDs
- [x] Fail evaluation when the adapter improves one protected metric while causing an unacceptable regression in another
- [x] Add a rollback-safe adapter selection result: `approved`, `rejected`, or `inconclusive`

**Acceptance criteria:** A fixture run produces a before/after report, proves the base model is frozen, and rejects an adapter that fails the configured regression threshold.
