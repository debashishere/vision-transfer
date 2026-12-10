import asyncio
import os
import time
from typing import Any, Dict, List, Optional

from core.model_registry import model_registry
from core.observability import emit_event


def merge_item_metadata(
    caller_metadata: Optional[Dict[str, Any]],
    enriched_metadata: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Merge VisionEnricher output into Item Metadata without overwriting caller-supplied keys."""
    if not enriched_metadata:
        return dict(caller_metadata) if caller_metadata is not None else None
    merged = dict(enriched_metadata)
    if caller_metadata:
        merged.update(caller_metadata)
    return merged


def enricher_timeout_seconds() -> float:
    raw = os.getenv("VISION_TRANSFER_ENRICHER_TIMEOUT_SECONDS", "10.0")
    try:
        val = float(raw)
        return val if val > 0 else 10.0
    except ValueError:
        return 10.0


async def enrich_item_metadata_best_effort(
    *,
    coll: Any,
    item_id: str,
    image: Any,
    caller_metadata: Optional[Dict[str, Any]],
    request_id: str,
    warnings: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Run collection's bound VisionEnricher best-effort, recording warnings on timeout/failure."""
    if not coll.vision_enricher_id:
        return caller_metadata

    enrich_start = time.perf_counter()
    timeout_s = enricher_timeout_seconds()

    def _run_enrich() -> Any:
        enricher = model_registry.get_vision_enricher(coll.vision_enricher_id)
        return enricher.enrich_image(image)

    def _record_warning(warning_type: str, warning_msg: str) -> Optional[Dict[str, Any]]:
        warnings.append(
            {
                "item_id": item_id,
                "vision_enricher_id": coll.vision_enricher_id,
                "warning_type": warning_type,
                "warning": warning_msg,
            }
        )
        emit_event(
            "enrichment_warning",
            count_as_request=False,
            level="warning",
            request_id=request_id,
            collection_id=coll.collection_id,
            adapter_version=coll.adapter_version,
            item_id=item_id,
            vision_enricher_id=coll.vision_enricher_id,
            warning_type=warning_type,
            warning=warning_msg,
            duration_ms=(time.perf_counter() - enrich_start) * 1000,
        )
        return caller_metadata

    try:
        enriched = await asyncio.wait_for(asyncio.to_thread(_run_enrich), timeout=timeout_s)
    except (asyncio.TimeoutError, TimeoutError):
        return _record_warning(
            "timeout",
            f"Vision enricher '{coll.vision_enricher_id}' timed out after {timeout_s}s.",
        )
    except Exception as exc:
        return _record_warning(
            type(exc).__name__,
            f"Vision enricher '{coll.vision_enricher_id}' failed: {exc}",
        )

    if not isinstance(enriched, dict):
        return caller_metadata
    return merge_item_metadata(caller_metadata, enriched)
