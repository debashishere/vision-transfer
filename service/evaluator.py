import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Dict, List, Optional

import numpy as np

from core.collection_manager import (
    CollectionInstance,
    CollectionManager,
    collection_manager,
    matches_filter,
)
from core.engine import engine
from core.model_registry import UnsupportedModalityError, model_registry


def _resolve_git_commit() -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if completed.returncode == 0:
            commit = completed.stdout.strip()
            if commit:
                return commit
    except Exception:
        pass
    return os.environ.get("GITHUB_SHA") or "unknown"


def _resolve_embedder(
    collection: Optional[CollectionInstance] = None,
    embedder: Optional[Any] = None,
    *,
    load: bool = True,
) -> Any:
    if embedder is not None:
        return embedder
    if collection is not None:
        model_id = getattr(collection, "embedding_model_id", None)
        if load:
            return model_registry.get_embedding_provider(model_id)
        return model_registry.resolve_embedding_provider(model_id)
    return engine


def _embed_image(active_embedder: Any, image: Any) -> np.ndarray:
    if hasattr(active_embedder, "embed_image"):
        return np.asarray(active_embedder.embed_image(image), dtype=np.float32)
    return np.asarray(active_embedder.get_embedding(image), dtype=np.float32)


def _embed_text(active_embedder: Any, text: str) -> np.ndarray:
    if hasattr(active_embedder, "embed_text"):
        return np.asarray(active_embedder.embed_text(text), dtype=np.float32)
    return np.asarray(active_embedder.get_text_embedding(text), dtype=np.float32)


def _supports_text(active_embedder: Any) -> bool:
    return bool(getattr(active_embedder, "supports_text", True))


def _resolve_model_version(
    embedder: Optional[Any] = None,
    collection: Optional[CollectionInstance] = None,
) -> str:
    if embedder is not None:
        return (
            getattr(embedder, "model_id", None)
            or getattr(embedder, "model_name", None)
            or "unknown"
        )
    if collection is not None:
        return getattr(collection, "embedding_model_id", None) or "unknown"
    return getattr(engine, "model_name", None) or "unknown"


def _resolve_relative_path(raw_path: str, base_dir: Path) -> str:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return str(candidate)
    resolved = base_dir / candidate
    if resolved.exists():
        return str(resolved)
    return raw_path


def load_manifest(manifest_path: str | Path) -> Dict[str, Any]:
    """Load a versioned query manifest and resolve fixture paths relative to it."""
    source = Path(manifest_path)
    with source.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    if not isinstance(manifest, dict):
        raise ValueError("Manifest must be a JSON object.")
    if not isinstance(manifest.get("queries"), list):
        raise ValueError("Manifest must contain a 'queries' list.")

    resolved_manifest = deepcopy(manifest)
    base_dir = source.resolve().parent
    for item in resolved_manifest.get("items", []):
        if isinstance(item, dict) and item.get("image_path"):
            item["image_path"] = _resolve_relative_path(item["image_path"], base_dir)
    for query in resolved_manifest.get("queries", []):
        if isinstance(query, dict) and query.get("image_path"):
            query["image_path"] = _resolve_relative_path(query["image_path"], base_dir)
    return resolved_manifest


def _normalize_query_vector(query: str, modality: str, embedder: Optional[Any] = None) -> np.ndarray:
    active_embedder = embedder or engine
    if modality == "text":
        return _embed_text(active_embedder, query)
    if modality == "image":
        if not isinstance(query, (str, Path)):
            raise ValueError("Image modality requires an image path or file-like input.")
        from PIL import Image

        with Image.open(query) as image:
            image = image.convert("RGB")
            return _embed_image(active_embedder, image)
    raise ValueError(f"Unsupported modality: {modality}")


def _metric_recall_at_k(rank_items: List[str], relevant_items: List[str], k: int) -> float:
    if not relevant_items:
        return 0.0 if rank_items else 1.0
    hits = 0
    for item_id in rank_items[:k]:
        if item_id in relevant_items:
            hits += 1
    return hits / len(relevant_items)


def _metric_mrr(rank_items: List[str], relevant_items: List[str]) -> float:
    if not relevant_items:
        return 0.0 if rank_items else 1.0
    for index, item_id in enumerate(rank_items, start=1):
        if item_id in relevant_items:
            return 1.0 / index
    return 0.0


def _metric_group_recall_at_k(
    ranked_results: List[Dict[str, Any]],
    relevant_groups: List[str],
    k: int,
    empty_expectation: bool = False,
) -> float:
    if not relevant_groups:
        if empty_expectation and ranked_results:
            return 0.0
        return 1.0
    ranked_groups = {entry.get("group_id") for entry in ranked_results[:k]}
    return len(ranked_groups & set(relevant_groups)) / len(set(relevant_groups))


def _metric_ndcg_at_k(
    ranked_item_ids: List[str], graded_relevance: Dict[str, Any], k: int
) -> float:
    if not graded_relevance:
        return 1.0

    def gain(item_id: str) -> float:
        return max(0.0, float(graded_relevance.get(item_id, 0)))

    def discounted_total(values: List[float]) -> float:
        return sum(value / math.log2(index + 2) for index, value in enumerate(values))

    actual = discounted_total([gain(item_id) for item_id in ranked_item_ids[:k]])
    ideal = discounted_total(sorted((gain(item_id) for item_id in graded_relevance), reverse=True)[:k])
    return actual / ideal if ideal else 1.0


def _rank_items_for_query(
    collection: CollectionInstance,
    query: str,
    modality: str,
    top_k: int = 10,
    group_by: bool = False,
    filter_dict: Optional[Dict[str, Any]] = None,
    use_adapter: bool = True,
    embedder: Optional[Any] = None,
):
    query_vector = _normalize_query_vector(query=query, modality=modality, embedder=embedder)
    return collection.search(
        query_vector=query_vector,
        top_k=top_k,
        group_by=group_by,
        filter_dict=filter_dict,
        use_adapter=use_adapter,
    )


def _evaluate_expected_outcome(
    query: Dict[str, Any],
    ranked_results: List[Dict[str, Any]],
    relevant_items: List[str],
) -> bool:
    expected = query.get("expected_outcome")
    if expected is None:
        if not relevant_items:
            return not ranked_results
        return bool(ranked_results and ranked_results[0].get("item_id") in relevant_items)

    if not isinstance(expected, dict):
        raise ValueError("expected_outcome must be a JSON object.")

    checks: List[bool] = []
    if "empty" in expected:
        checks.append((len(ranked_results) == 0) is bool(expected["empty"]))
    if "top_item" in expected:
        checks.append(bool(ranked_results and ranked_results[0].get("item_id") == expected["top_item"]))
    if "top_group" in expected:
        checks.append(bool(ranked_results and ranked_results[0].get("group_id") == expected["top_group"]))

    return all(checks) if checks else True


def _mean(values: List[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _evaluate_hard_negatives(
    ranked_item_ids: List[str],
    relevant_items: List[str],
    hard_negative_items: List[str],
) -> tuple[bool, int, bool]:
    if not hard_negative_items:
        return False, 0, True
    hn_set = set(hard_negative_items)
    hits = sum(1 for item_id in ranked_item_ids if item_id in hn_set)
    if relevant_items:
        rel_set = set(relevant_items)
        first_rel_rank = next(
            (index for index, item_id in enumerate(ranked_item_ids, start=1) if item_id in rel_set),
            None,
        )
        first_hn_rank = next(
            (index for index, item_id in enumerate(ranked_item_ids, start=1) if item_id in hn_set),
            None,
        )
        passed = first_rel_rank is not None and (first_hn_rank is None or first_rel_rank < first_hn_rank)
    else:
        passed = hits == 0
    return True, hits, passed


def _aggregate_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    hn_records = [record for record in records if record.get("has_hard_negatives")]
    return {
        "recall_at_1": _mean([record["recall_at_1"] for record in records]),
        "recall_at_5": _mean([record["recall_at_5"] for record in records]),
        "recall_at_10": _mean([record["recall_at_10"] for record in records]),
        "mrr": _mean([record["mrr"] for record in records]),
        "group_recall_at_1": _mean([record["group_recall_at_1"] for record in records]),
        "group_recall_at_5": _mean([record["group_recall_at_5"] for record in records]),
        "group_recall_at_10": _mean([record["group_recall_at_10"] for record in records]),
        "ndcg_at_5": _mean([record["ndcg_at_5"] for record in records]),
        "ndcg_at_10": _mean([record["ndcg_at_10"] for record in records]),
        "hard_negative_pass_rate": (
            _mean([float(record["hard_negative_passed"]) for record in hn_records])
            if hn_records
            else 1.0
        ),
        "filter_correctness": _mean([float(record["filter_correct"]) for record in records]),
        "outcome_correctness": _mean([float(record["outcome_correct"]) for record in records]),
        "test_pass_rate": _mean([float(record["passed"]) for record in records]),
        "query_count": len(records),
    }


def evaluate_manifest(
    manifest: Dict[str, Any],
    collection_id: Optional[str] = None,
    use_adapter: bool = True,
    manager: Optional[CollectionManager] = None,
    model_version: Optional[str] = None,
    git_commit: Optional[str] = None,
    embedder: Optional[Any] = None,
    validate_modalities: bool = False,
) -> Dict[str, Any]:
    if not isinstance(manifest, dict):
        raise ValueError("Manifest must be a dictionary.")

    manifest_collection_id = manifest.get("collection_id") or collection_id
    if not manifest_collection_id:
        raise ValueError("collection_id is required to evaluate a manifest.")

    active_manager = manager or collection_manager
    collection = active_manager.get_collection(manifest_collection_id)
    if collection is None:
        raise ValueError(f"Collection '{manifest_collection_id}' not found.")

    active_embedder = _resolve_embedder(collection, embedder=embedder, load=True)
    supports_text = _supports_text(active_embedder)

    records = []
    skipped_queries: List[Dict[str, str]] = []
    by_modality_records: Dict[str, List[Dict[str, Any]]] = {}

    for query in manifest.get("queries", []):
        query_id = query["query_id"]
        modality = query.get("modality", "text")
        if modality == "text" and not supports_text:
            if validate_modalities:
                bound_model_id = (
                    getattr(collection, "embedding_model_id", None)
                    or _resolve_model_version(embedder=active_embedder, collection=collection)
                )
                raise UnsupportedModalityError(
                    f"Collection '{manifest_collection_id}' is bound to image-only embedding model "
                    f"'{bound_model_id}' and does not support text queries (query_id='{query_id}')."
                )
            skipped_queries.append(
                {
                    "query_id": query_id,
                    "modality": modality,
                    "reason": "unsupported_modality",
                }
            )
            continue
        target_text = query.get("query") or query.get("image_path")
        if target_text is None:
            raise ValueError(f"Query '{query_id}' has no query string or image path.")

        relevant_items = query.get("relevant_items", [])
        relevant_groups = query.get("relevant_groups", [])
        hard_negative_items = query.get("hard_negative_items", [])
        graded_relevance = query.get("graded_relevance", {})
        filter_dict = query.get("filter")
        top_k = int(query.get("top_k", 10))
        group_by = bool(query.get("group_by", False))

        ranked_results = _rank_items_for_query(
            collection=collection,
            query=target_text,
            modality=modality,
            top_k=top_k,
            group_by=group_by,
            filter_dict=filter_dict,
            use_adapter=use_adapter,
            embedder=active_embedder,
        )
        ranked_item_ids = [entry["item_id"] for entry in ranked_results]
        filter_correct = all(
            matches_filter(entry.get("metadata", {}), filter_dict)
            for entry in ranked_results
        )
        outcome_correct = _evaluate_expected_outcome(
            query=query,
            ranked_results=ranked_results,
            relevant_items=relevant_items,
        )
        has_hard_negatives, hard_negative_hits, hard_negative_passed = _evaluate_hard_negatives(
            ranked_item_ids=ranked_item_ids,
            relevant_items=relevant_items,
            hard_negative_items=hard_negative_items,
        )

        empty_expectation = not relevant_items and not relevant_groups
        recall_at_1 = _metric_recall_at_k(ranked_item_ids, relevant_items, 1)
        passed = bool(outcome_correct and filter_correct and hard_negative_passed)

        query_record = {
            "query_id": query_id,
            "modality": modality,
            "ranked_items": [
                {"item_id": item_id, "rank": rank}
                for rank, item_id in enumerate(ranked_item_ids, start=1)
            ],
            "recall_at_1": recall_at_1,
            "recall_at_5": _metric_recall_at_k(ranked_item_ids, relevant_items, 5),
            "recall_at_10": _metric_recall_at_k(ranked_item_ids, relevant_items, 10),
            "mrr": _metric_mrr(ranked_item_ids, relevant_items),
            "group_recall_at_1": _metric_group_recall_at_k(
                ranked_results, relevant_groups, 1, empty_expectation=empty_expectation
            ),
            "group_recall_at_5": _metric_group_recall_at_k(
                ranked_results, relevant_groups, 5, empty_expectation=empty_expectation
            ),
            "group_recall_at_10": _metric_group_recall_at_k(
                ranked_results, relevant_groups, 10, empty_expectation=empty_expectation
            ),
            "ndcg_at_5": _metric_ndcg_at_k(ranked_item_ids, graded_relevance, 5),
            "ndcg_at_10": _metric_ndcg_at_k(ranked_item_ids, graded_relevance, 10),
            "has_hard_negatives": has_hard_negatives,
            "hard_negative_hits": hard_negative_hits,
            "hard_negative_passed": hard_negative_passed,
            "filter_correct": filter_correct,
            "outcome_correct": outcome_correct,
            "passed": passed,
        }
        records.append(query_record)
        by_modality_records.setdefault(modality, []).append(query_record)

    metrics = _aggregate_metrics(records)
    metrics["recall_at_1_by_modality"] = {
        modality: _mean([record["recall_at_1"] for record in mod_records])
        for modality, mod_records in by_modality_records.items()
    }
    metrics["metrics_by_modality"] = {
        modality: _aggregate_metrics(mod_records)
        for modality, mod_records in by_modality_records.items()
    }

    from service.benchmark import compute_labels_digest

    return {
        "dataset_version": manifest.get("dataset_version", "unknown"),
        "collection_id": manifest_collection_id,
        "embedding_model_id": (
            getattr(collection, "embedding_model_id", None)
            or getattr(active_embedder, "model_id", None)
            or getattr(active_embedder, "model_name", None)
        ),
        "dimension": (
            getattr(collection, "dimension", None)
            or getattr(active_embedder, "dimension", None)
        ),
        "supports_text": supports_text,
        "model_version": model_version or _resolve_model_version(embedder=active_embedder, collection=collection),
        "git_commit": git_commit or _resolve_git_commit(),
        "labels_digest": manifest.get("labels_digest") or compute_labels_digest(manifest),
        "query_count": len(records),
        "skipped_query_count": len(skipped_queries),
        "skipped_queries": skipped_queries,
        "queries": records,
        "metrics": metrics,
    }


def seed_collection_from_manifest(
    manifest: Dict[str, Any],
    collection_id: Optional[str] = None,
    manager: Optional[CollectionManager] = None,
    embedder: Optional[Any] = None,
    embedding_model_id: Optional[str] = None,
    vision_enricher_id: Optional[str] = None,
) -> CollectionInstance:
    """Create and seed a collection with the manifest's items via the production embedding flow."""
    target_collection_id = manifest.get("collection_id") or collection_id
    if not target_collection_id:
        raise ValueError("collection_id is required to seed a manifest collection.")

    active_manager = manager or collection_manager
    collection = active_manager.get_collection(target_collection_id)
    if collection is None:
        resolved_model_id = embedding_model_id or manifest.get("embedding_model_id")
        resolved_enricher_id = vision_enricher_id or manifest.get("vision_enricher_id")
        collection = active_manager.create_collection(
            collection_id=target_collection_id,
            description=manifest.get("description") or "Evaluation fixture collection",
            embedding_model_id=resolved_model_id,
            vision_enricher_id=resolved_enricher_id,
        )

    active_embedder = _resolve_embedder(collection, embedder=embedder, load=True)
    items = manifest.get("items", [])
    if items and collection.total_items == 0:
        from PIL import Image

        vectors = []
        item_ids = []
        group_ids = []
        metadatas = []
        for item in items:
            image_path = item.get("image_path")
            if not image_path:
                raise ValueError(f"Item '{item.get('item_id')}' requires 'image_path' for seeding.")
            with Image.open(image_path) as image:
                rgb_image = image.convert("RGB")
                vectors.append(_embed_image(active_embedder, rgb_image))
            item_ids.append(item["item_id"])
            group_ids.append(item.get("group_id"))
            metadatas.append(item.get("metadata"))

        collection.add_items(
            vectors=np.stack(vectors),
            item_ids=item_ids,
            group_ids=group_ids,
            metadatas=metadatas,
        )

    return collection


def run_manifest_evaluation(
    manifest_path: str | Path,
    output_path: Optional[str | Path] = None,
    collection_id: Optional[str] = None,
    storage_dir: Optional[str | Path] = None,
    use_adapter: bool = True,
    seed_if_missing: bool = True,
    model_version: Optional[str] = None,
    git_commit: Optional[str] = None,
    embedder: Optional[Any] = None,
    embedding_model_id: Optional[str] = None,
    vision_enricher_id: Optional[str] = None,
    validate_modalities: bool = False,
) -> Dict[str, Any]:
    """Load a manifest from disk, ensure collection & provider readiness, evaluate, and write JSON."""
    manifest = load_manifest(manifest_path)
    if collection_id:
        manifest["collection_id"] = collection_id

    if embedder is not None and getattr(embedder, "model", None) is None and hasattr(embedder, "initialize"):
        embedder.initialize()
    manager_dim = getattr(embedder, "dimension", None) if embedder is not None else None

    if storage_dir is not None:
        scoped_manager = CollectionManager(storage_dir=storage_dir, dimension=manager_dim)
        scoped_manager.rehydrate_all()
        if seed_if_missing:
            seed_collection_from_manifest(
                manifest,
                collection_id=collection_id,
                manager=scoped_manager,
                embedder=embedder,
                embedding_model_id=embedding_model_id,
                vision_enricher_id=vision_enricher_id,
            )
        result = evaluate_manifest(
            manifest=manifest,
            collection_id=collection_id,
            use_adapter=use_adapter,
            manager=scoped_manager,
            model_version=model_version,
            git_commit=git_commit,
            embedder=embedder,
            validate_modalities=validate_modalities,
        )
    elif seed_if_missing and manifest.get("items"):
        with tempfile.TemporaryDirectory(prefix="vision-transfer-eval-") as temp_dir:
            scoped_manager = CollectionManager(storage_dir=temp_dir, dimension=manager_dim)
            seed_collection_from_manifest(
                manifest,
                collection_id=collection_id,
                manager=scoped_manager,
                embedder=embedder,
                embedding_model_id=embedding_model_id,
                vision_enricher_id=vision_enricher_id,
            )
            result = evaluate_manifest(
                manifest=manifest,
                collection_id=collection_id,
                use_adapter=use_adapter,
                manager=scoped_manager,
                model_version=model_version,
                git_commit=git_commit,
                embedder=embedder,
                validate_modalities=validate_modalities,
            )
    else:
        result = evaluate_manifest(
            manifest=manifest,
            collection_id=collection_id,
            use_adapter=use_adapter,
            manager=collection_manager,
            model_version=model_version,
            git_commit=git_commit,
            embedder=embedder,
            validate_modalities=validate_modalities,
        )

    if output_path is not None:
        write_metrics_artifact(result, output_path)
    return result


def evaluate_benchmark(
    benchmark_path: str | Path,
    collection_id: Optional[str] = None,
    split: str = "test",
    use_adapter: bool = True,
    manager: Optional[CollectionManager] = None,
    model_version: Optional[str] = None,
    git_commit: Optional[str] = None,
    ci_safe_mode: bool = False,
    embedder: Optional[Any] = None,
    validate_modalities: bool = False,
) -> Dict[str, Any]:
    """Load a validated benchmark split and evaluate it through the production search path."""
    from service.benchmark import (
        collect_sensitive_strings,
        inspect_benchmark_metadata,
        load_benchmark,
        redact_sensitive_text,
        sanitize_evaluation_for_ci,
    )

    manifest = load_benchmark(benchmark_path, split=split)
    meta = inspect_benchmark_metadata(benchmark_path)
    target_collection_id = collection_id or manifest.get("collection_id")
    if target_collection_id:
        manifest["collection_id"] = target_collection_id

    should_redact = ci_safe_mode or (not meta["ci_safe"])
    sensitive_values = collect_sensitive_strings(manifest) if should_redact else []

    try:
        result = evaluate_manifest(
            manifest=manifest,
            collection_id=target_collection_id,
            use_adapter=use_adapter,
            manager=manager,
            model_version=model_version,
            git_commit=git_commit,
            embedder=embedder,
            validate_modalities=validate_modalities,
        )
    except Exception as exc:
        if should_redact and sensitive_values:
            raise type(exc)(redact_sensitive_text(str(exc), sensitive_values)) from None
        raise

    result["benchmark"] = {
        "split": split,
        "ci_safe": meta["ci_safe"],
        "access_classification": meta["access_classification"],
        "annotation": meta["annotation"],
        "labels_digest": manifest["labels_digest"],
    }
    if should_redact:
        result = sanitize_evaluation_for_ci(
            result,
            ci_safe=meta["ci_safe"],
            classification=meta["access_classification"],
        )
    return result


def run_benchmark_evaluation(
    benchmark_path: str | Path,
    output_path: Optional[str | Path] = None,
    collection_id: Optional[str] = None,
    split: str = "test",
    storage_dir: Optional[str | Path] = None,
    use_adapter: bool = True,
    adapter_path: Optional[str | Path] = None,
    seed_if_missing: bool = True,
    model_version: Optional[str] = None,
    git_commit: Optional[str] = None,
    ci_safe_mode: Optional[bool] = None,
    embedder: Optional[Any] = None,
    embedding_model_id: Optional[str] = None,
    vision_enricher_id: Optional[str] = None,
    validate_modalities: bool = False,
) -> Dict[str, Any]:
    """Load a benchmark split, seed an isolated collection if needed, evaluate, and write a safe JSON artifact."""
    from service.benchmark import (
        collect_sensitive_strings,
        inspect_benchmark_metadata,
        load_benchmark,
        redact_sensitive_text,
        sanitize_evaluation_for_ci,
    )

    manifest = load_benchmark(benchmark_path, split=split)
    meta = inspect_benchmark_metadata(benchmark_path)
    target_collection_id = collection_id or manifest.get("collection_id") or "benchmark_catalog"
    manifest["collection_id"] = target_collection_id

    effective_ci_safe = (not meta["ci_safe"]) or (
        ci_safe_mode if ci_safe_mode is not None else os.environ.get("CI", "").lower() == "true"
    )
    sensitive_values = collect_sensitive_strings(manifest) if effective_ci_safe else []

    if embedder is not None and getattr(embedder, "model", None) is None and hasattr(embedder, "initialize"):
        embedder.initialize()
    manager_dim = getattr(embedder, "dimension", None) if embedder is not None else None

    def _run_with_manager(active_manager: CollectionManager) -> Dict[str, Any]:
        if seed_if_missing and manifest.get("items"):
            collection = seed_collection_from_manifest(
                manifest,
                collection_id=target_collection_id,
                manager=active_manager,
                embedder=embedder,
                embedding_model_id=embedding_model_id,
                vision_enricher_id=vision_enricher_id,
            )
        else:
            collection = active_manager.get_collection(target_collection_id)
            if collection is None:
                raise ValueError(f"Collection '{target_collection_id}' not found.")

        previous_adapter = collection.adapter
        swapped_adapter = False
        if adapter_path is not None and use_adapter:
            from service.domain_adapter import DomainAdapter

            collection.adapter = DomainAdapter.load(adapter_path, dimension=collection.dimension)
            swapped_adapter = True

        try:
            return evaluate_manifest(
                manifest=manifest,
                collection_id=target_collection_id,
                use_adapter=use_adapter,
                manager=active_manager,
                model_version=model_version,
                git_commit=git_commit,
                embedder=embedder,
                validate_modalities=validate_modalities,
            )
        finally:
            if swapped_adapter:
                collection.adapter = previous_adapter

    try:
        if storage_dir is not None:
            scoped_manager = CollectionManager(storage_dir=storage_dir, dimension=manager_dim)
            scoped_manager.rehydrate_all()
            result = _run_with_manager(scoped_manager)
        elif seed_if_missing and manifest.get("items"):
            with tempfile.TemporaryDirectory(prefix="vision-transfer-bench-") as temp_dir:
                scoped_manager = CollectionManager(storage_dir=temp_dir, dimension=manager_dim)
                result = _run_with_manager(scoped_manager)
        else:
            result = _run_with_manager(collection_manager)
    except Exception as exc:
        if effective_ci_safe and sensitive_values:
            raise type(exc)(redact_sensitive_text(str(exc), sensitive_values)) from None
        raise

    result["benchmark"] = {
        "split": split,
        "ci_safe": meta["ci_safe"],
        "access_classification": meta["access_classification"],
        "annotation": meta["annotation"],
        "labels_digest": manifest["labels_digest"],
    }
    if effective_ci_safe:
        result = sanitize_evaluation_for_ci(
            result,
            ci_safe=meta["ci_safe"],
            classification=meta["access_classification"],
        )

    if output_path is not None:
        write_metrics_artifact(result, output_path)
    return result


def _metric_value(metrics: Dict[str, Any], metric: str) -> float:
    if metric in metrics and not isinstance(metrics[metric], dict):
        return float(metrics[metric])
    if metric == "text_recall_at_1":
        return float(metrics.get("recall_at_1_by_modality", {}).get("text", 0.0))
    if metric == "image_recall_at_1":
        return float(metrics.get("recall_at_1_by_modality", {}).get("image", 0.0))
    for modality in ("text", "image"):
        prefix = f"{modality}_"
        if metric.startswith(prefix):
            submetric = metric[len(prefix) :]
            mod_metrics = metrics.get("metrics_by_modality", {}).get(modality, {})
            if submetric in mod_metrics:
                return float(mod_metrics[submetric])
    return float(metrics.get(metric, 0.0))


def _resolve_base_model(active_embedder: Any) -> Optional[Any]:
    model = getattr(active_embedder, "model", None)
    if model is not None:
        return model
    return getattr(getattr(active_embedder, "_engine", None), "model", None)


def _resolve_device(active_embedder: Any) -> str:
    return (
        getattr(active_embedder, "device", None)
        or getattr(getattr(active_embedder, "_engine", None), "device", None)
        or "cpu"
    )


def _model_snapshot(embedder: Optional[Any] = None) -> Optional[list[tuple[str, np.ndarray]]]:
    active_embedder = embedder or engine
    model = _resolve_base_model(active_embedder)
    if model is None or not hasattr(model, "named_parameters"):
        return None
    return [
        (name, parameter.detach().cpu().numpy().copy())
        for name, parameter in model.named_parameters()
    ]


def _model_is_unchanged(
    snapshot: Optional[list[tuple[str, np.ndarray]]],
    embedder: Optional[Any] = None,
) -> bool:
    active_embedder = embedder or engine
    model = _resolve_base_model(active_embedder)
    if snapshot is None:
        return model is None or not hasattr(model, "named_parameters")
    if model is None or not hasattr(model, "named_parameters"):
        return False
    current = [
        (name, parameter.detach().cpu().numpy())
        for name, parameter in model.named_parameters()
    ]
    if len(snapshot) != len(current):
        return False
    return all(
        before_name == after_name and np.array_equal(before, after)
        for (before_name, before), (after_name, after) in zip(snapshot, current)
    )


def _parse_training_pairs(
    training_pairs: Optional[list[Dict[str, Any]] | Dict[str, Any] | str | Path],
    explicit_version: Optional[str] = None,
) -> tuple[list[Dict[str, Any]], str, Dict[str, Any]]:
    if training_pairs is None:
        return [], explicit_version or "none", {}

    meta: Dict[str, Any] = {}
    payload: Any = training_pairs
    if isinstance(training_pairs, (str, Path)):
        source = Path(training_pairs)
        with source.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        meta["training_pairs_path"] = str(source)

    if isinstance(payload, dict):
        pairs = payload.get("training_pairs")
        if pairs is None:
            pairs = payload.get("pairs")
        if not isinstance(pairs, list):
            raise ValueError("Versioned training pairs payload must contain a 'training_pairs' list.")
        version = (
            explicit_version
            or payload.get("dataset_version")
            or payload.get("version")
            or payload.get("schema_version")
            or "unversioned"
        )
        for key in ("epochs", "learning_rate", "collection_id"):
            if key in payload:
                meta[key] = payload[key]
        return list(pairs), str(version), meta

    if isinstance(payload, list):
        return list(payload), explicit_version or "unversioned", meta

    raise ValueError("training_pairs must be a list, versioned dict, or JSON file path.")


def _build_metrics_comparison(
    baseline_metrics: Dict[str, Any],
    adapted_metrics: Dict[str, Any],
    extra_metrics: Optional[List[str]] = None,
) -> Dict[str, Dict[str, float]]:
    ordered_metrics = [
        "recall_at_1",
        "recall_at_5",
        "recall_at_10",
        "mrr",
        "group_recall_at_1",
        "group_recall_at_5",
        "group_recall_at_10",
        "ndcg_at_5",
        "ndcg_at_10",
        "hard_negative_pass_rate",
        "filter_correctness",
        "outcome_correctness",
        "test_pass_rate",
    ]
    modalities = sorted(
        set(baseline_metrics.get("recall_at_1_by_modality", {}).keys())
        | set(adapted_metrics.get("recall_at_1_by_modality", {}).keys())
    )
    for modality in modalities:
        key = f"{modality}_recall_at_1"
        if key not in ordered_metrics:
            ordered_metrics.append(key)
    for metric in extra_metrics or []:
        if metric not in ordered_metrics:
            ordered_metrics.append(metric)

    comparison: Dict[str, Dict[str, float]] = {}
    for metric in ordered_metrics:
        before_val = _metric_value(baseline_metrics, metric)
        after_val = _metric_value(adapted_metrics, metric)
        comparison[metric] = {
            "before": before_val,
            "after": after_val,
            "delta": after_val - before_val,
        }
    return comparison


def compare_adapter_to_baseline(
    manifest: Dict[str, Any],
    training_pairs: Optional[list[Dict[str, Any]] | Dict[str, Any] | str | Path] = None,
    epochs: int = 10,
    learning_rate: float = 0.01,
    protected_metrics: Optional[Dict[str, float]] = None,
    collection_id: Optional[str] = None,
    adapter_path: Optional[str | Path] = None,
    train_adapter: Optional[bool] = None,
    training_pairs_version: Optional[str] = None,
    manager: Optional[CollectionManager] = None,
    model_version: Optional[str] = None,
    git_commit: Optional[str] = None,
    embedder: Optional[Any] = None,
    validate_modalities: bool = False,
) -> Dict[str, Any]:
    """Evaluate a collection before and after training or loading its isolated adapter."""
    parsed_pairs, pairs_version, pairs_meta = _parse_training_pairs(
        training_pairs, explicit_version=training_pairs_version
    )
    should_train = (adapter_path is None) if train_adapter is None else bool(train_adapter)
    if should_train and not parsed_pairs:
        raise ValueError("training_pairs must not be empty when training an adapter.")

    manifest_collection_id = manifest.get("collection_id") or collection_id or pairs_meta.get("collection_id")
    active_manager = manager or collection_manager
    collection = active_manager.get_collection(manifest_collection_id) if manifest_collection_id else None
    if collection is None:
        raise ValueError(f"Collection '{manifest_collection_id}' not found.")

    active_embedder = _resolve_embedder(collection, embedder=embedder, load=True)
    supports_text = _supports_text(active_embedder)
    if should_train and not supports_text:
        bound_model_id = (
            getattr(collection, "embedding_model_id", None)
            or _resolve_model_version(embedder=active_embedder, collection=collection)
        )
        raise UnsupportedModalityError(
            f"Collection '{manifest_collection_id}' is bound to image-only embedding model "
            f"'{bound_model_id}' and does not support text-pair adapter training."
        )
    effective_epochs = int(pairs_meta.get("epochs", epochs)) if should_train else 0
    effective_lr = float(pairs_meta.get("learning_rate", learning_rate)) if should_train else 0.0
    resolved_model_version = model_version or _resolve_model_version(
        embedder=active_embedder,
        collection=collection,
    )
    resolved_git_commit = git_commit or _resolve_git_commit()

    base_snapshot = _model_snapshot(embedder=active_embedder)
    baseline = evaluate_manifest(
        manifest,
        collection_id=manifest_collection_id,
        use_adapter=False,
        manager=active_manager,
        model_version=resolved_model_version,
        git_commit=resolved_git_commit,
        embedder=active_embedder,
        validate_modalities=validate_modalities,
    )

    item_vectors = []
    target_vectors = []
    pair_ids = []
    for index, pair in enumerate(parsed_pairs):
        item_id = pair.get("item_id")
        text = pair.get("text") or pair.get("label_text")
        pair_id = pair.get("pair_id") or pair.get("training_pair_id") or pair.get("id") or item_id or str(index)
        if should_train:
            item_vector = collection.get_item_vector(item_id) if item_id else None
            if item_vector is None or not text:
                continue
            item_vectors.append(item_vector)
            target_vectors.append(_embed_text(active_embedder, text))
        pair_ids.append(str(pair_id))

    if should_train and not item_vectors:
        raise ValueError("training_pairs must contain valid item_id and text values.")

    from service.domain_adapter import DomainAdapter, train_collection_adapter

    base_model = _resolve_base_model(active_embedder)
    target_device = _resolve_device(active_embedder)
    previous_adapter = collection.adapter
    if adapter_path is not None:
        candidate_adapter = DomainAdapter.load(
            adapter_path,
            dimension=collection.dimension,
            device=target_device,
        )
        if should_train:
            candidate_adapter = train_collection_adapter(
                adapter=candidate_adapter,
                item_vectors=np.asarray(item_vectors),
                target_vectors=np.asarray(target_vectors),
                epochs=effective_epochs,
                lr=effective_lr,
                base_model=base_model,
            )
        adapter_source = "trained" if should_train else "loaded"
        recorded_adapter_path = str(adapter_path)
    else:
        base_candidate = (
            previous_adapter.clone(device=target_device)
            if previous_adapter is not None
            else DomainAdapter(dimension=collection.dimension).to(target_device)
        )
        candidate_adapter = train_collection_adapter(
            adapter=base_candidate,
            item_vectors=np.asarray(item_vectors),
            target_vectors=np.asarray(target_vectors),
            epochs=effective_epochs,
            lr=effective_lr,
            base_model=base_model,
        )
        adapter_source = "trained"
        recorded_adapter_path = str(collection.adapter_path)

    collection.adapter = candidate_adapter
    try:
        adapted = evaluate_manifest(
            manifest,
            collection_id=manifest_collection_id,
            use_adapter=True,
            manager=active_manager,
            model_version=resolved_model_version,
            git_commit=resolved_git_commit,
            embedder=active_embedder,
            validate_modalities=validate_modalities,
        )
    except Exception:
        collection.adapter = previous_adapter
        raise

    if protected_metrics is None:
        thresholds = {
            "recall_at_1": 0.0,
            "mrr": 0.0,
            "filter_correctness": 0.0,
            "image_recall_at_1": 0.0,
        }
        if supports_text:
            thresholds["text_recall_at_1"] = 0.0
    else:
        thresholds = {k: float(v) for k, v in protected_metrics.items()}

    metrics_comparison = _build_metrics_comparison(
        baseline_metrics=baseline["metrics"],
        adapted_metrics=adapted["metrics"],
        extra_metrics=list(thresholds.keys()),
    )
    deltas = {metric: entry["delta"] for metric, entry in metrics_comparison.items()}

    violations = []
    for metric, threshold in thresholds.items():
        entry = metrics_comparison[metric]
        delta = entry["delta"]
        if delta < -float(threshold) - 1e-12:
            violations.append(
                {
                    "metric": metric,
                    "before": entry["before"],
                    "after": entry["after"],
                    "delta": delta,
                    "threshold": float(threshold),
                }
            )

    base_model_frozen = _model_is_unchanged(base_snapshot, embedder=active_embedder)
    if not base_model_frozen:
        violations.append(
            {
                "metric": "base_model_frozen",
                "before": 1.0,
                "after": 0.0,
                "delta": -1.0,
                "threshold": 0.0,
            }
        )

    improved = any(entry["delta"] > 1e-12 for entry in metrics_comparison.values())
    status = "rejected" if violations else ("approved" if improved else "inconclusive")

    if status == "approved":
        collection.save_adapter(candidate_adapter)
    else:
        collection.adapter = previous_adapter

    return {
        "dataset_version": manifest.get("dataset_version", "unknown"),
        "collection_id": manifest_collection_id,
        "embedding_model_id": (
            getattr(collection, "embedding_model_id", None)
            or getattr(active_embedder, "model_id", None)
            or getattr(active_embedder, "model_name", None)
        ),
        "dimension": getattr(collection, "dimension", None),
        "supports_text": supports_text,
        "model_version": resolved_model_version,
        "git_commit": resolved_git_commit,
        "baseline": baseline,
        "adapted": adapted,
        "metrics_comparison": metrics_comparison,
        "deltas": deltas,
        "adapter": {
            "path": recorded_adapter_path,
            "persisted_path": str(collection.adapter_path) if collection.adapter_path.exists() else None,
            "persisted": collection.adapter_path.exists(),
            "source": adapter_source,
            "epochs": effective_epochs,
            "learning_rate": effective_lr,
            "training_pairs_version": pairs_version,
            "training_pair_ids": pair_ids,
        },
        "base_model_frozen": base_model_frozen,
        "selection": {
            "status": status,
            "approved": status == "approved",
            "rollback_applied": status != "approved",
            "protected_metrics": thresholds,
            "violations": violations,
        },
    }


def run_adapter_comparison(
    manifest_path: str | Path,
    training_pairs: Optional[list[Dict[str, Any]] | Dict[str, Any] | str | Path] = None,
    output_path: Optional[str | Path] = None,
    collection_id: Optional[str] = None,
    storage_dir: Optional[str | Path] = None,
    adapter_path: Optional[str | Path] = None,
    train_adapter: Optional[bool] = None,
    epochs: int = 10,
    learning_rate: float = 0.01,
    protected_metrics: Optional[Dict[str, float]] = None,
    seed_if_missing: bool = True,
    model_version: Optional[str] = None,
    git_commit: Optional[str] = None,
    embedder: Optional[Any] = None,
    embedding_model_id: Optional[str] = None,
    vision_enricher_id: Optional[str] = None,
    validate_modalities: bool = False,
) -> Dict[str, Any]:
    """Load a manifest, run baseline vs adapter comparison, and optionally write JSON artifact."""
    manifest = load_manifest(manifest_path)
    if collection_id:
        manifest["collection_id"] = collection_id

    if embedder is not None and getattr(embedder, "model", None) is None and hasattr(embedder, "initialize"):
        embedder.initialize()
    manager_dim = getattr(embedder, "dimension", None) if embedder is not None else None

    def _run_with_manager(active_manager: CollectionManager) -> Dict[str, Any]:
        if seed_if_missing and manifest.get("items"):
            seed_collection_from_manifest(
                manifest,
                collection_id=collection_id,
                manager=active_manager,
                embedder=embedder,
                embedding_model_id=embedding_model_id,
                vision_enricher_id=vision_enricher_id,
            )
        return compare_adapter_to_baseline(
            manifest=manifest,
            training_pairs=training_pairs,
            epochs=epochs,
            learning_rate=learning_rate,
            protected_metrics=protected_metrics,
            collection_id=collection_id,
            adapter_path=adapter_path,
            train_adapter=train_adapter,
            manager=active_manager,
            model_version=model_version,
            git_commit=git_commit,
            embedder=embedder,
            validate_modalities=validate_modalities,
        )

    if storage_dir is not None:
        scoped_manager = CollectionManager(storage_dir=storage_dir, dimension=manager_dim)
        scoped_manager.rehydrate_all()
        result = _run_with_manager(scoped_manager)
    elif seed_if_missing and manifest.get("items"):
        with tempfile.TemporaryDirectory(prefix="vision-transfer-eval-") as temp_dir:
            scoped_manager = CollectionManager(storage_dir=temp_dir, dimension=manager_dim)
            result = _run_with_manager(scoped_manager)
    else:
        result = _run_with_manager(collection_manager)

    if output_path is not None:
        write_metrics_artifact(result, output_path)
    return result


def write_metrics_artifact(metrics_payload: Dict[str, Any], output_path: str | Path) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(metrics_payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return output


def main(argv: Optional[List[str]] = None, *, embedder: Optional[Any] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the deterministic offline retrieval evaluator on a versioned query manifest."
    )
    parser.add_argument(
        "--manifest",
        default="ci/fixtures/smoke-manifest.json",
        help="Path to the versioned query manifest JSON file.",
    )
    parser.add_argument(
        "--benchmark",
        default=None,
        help="Optional path to a benchmark-v1 JSON file (evaluates a validated split).",
    )
    parser.add_argument(
        "--split",
        default="test",
        help="Benchmark split to evaluate when --benchmark is provided (default: test).",
    )
    parser.add_argument(
        "--ci-safe",
        action="store_true",
        help="Redact private benchmark assets, paths, and per-query records from artifacts and logs.",
    )
    parser.add_argument(
        "--output",
        default="artifacts/retrieval-evaluation.json",
        help="Destination path for the JSON metrics artifact.",
    )
    parser.add_argument("--collection-id", default=None, help="Optional collection_id override.")
    parser.add_argument(
        "--storage-dir",
        default=None,
        help="Optional collection storage directory; defaults to an isolated temporary directory when seeding.",
    )
    parser.add_argument("--model-version", default=None, help="Optional model version identifier.")
    parser.add_argument("--git-commit", default=None, help="Optional git commit identifier.")
    parser.add_argument("--no-adapter", action="store_true", help="Evaluate without collection adapter.")
    parser.add_argument(
        "--no-seed",
        action="store_true",
        help="Do not seed items from manifest; require collection to already exist.",
    )
    parser.add_argument(
        "--training-pairs",
        default=None,
        help="Optional path to versioned training pairs JSON for adapter baseline comparison.",
    )
    parser.add_argument(
        "--adapter-path",
        default=None,
        help="Optional path to a saved collection adapter (.pt) to compare against baseline.",
    )
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs for adapter comparison.")
    parser.add_argument("--learning-rate", type=float, default=0.01, help="Learning rate for adapter comparison.")
    parser.add_argument(
        "--protected-metric",
        action="append",
        default=None,
        metavar="METRIC=MAX_REGRESSION",
        help="Override protected regression threshold (e.g. recall_at_1=0.0); may be repeated.",
    )
    args = parser.parse_args(argv)

    if args.benchmark is not None:
        run_benchmark_evaluation(
            benchmark_path=args.benchmark,
            output_path=args.output,
            collection_id=args.collection_id,
            split=args.split,
            storage_dir=args.storage_dir,
            use_adapter=not args.no_adapter,
            adapter_path=args.adapter_path,
            seed_if_missing=not args.no_seed,
            model_version=args.model_version,
            git_commit=args.git_commit,
            ci_safe_mode=True if args.ci_safe else None,
            embedder=embedder,
        )
        return 0

    if args.training_pairs is not None or args.adapter_path is not None:
        protected_metrics: Optional[Dict[str, float]] = None
        if args.protected_metric is not None:
            protected_metrics = {}
            for raw in args.protected_metric:
                metric, sep, value = raw.partition("=")
                if not sep:
                    parser.error(f"Invalid --protected-metric '{raw}'; expected METRIC=MAX_REGRESSION.")
                protected_metrics[metric] = float(value)

        comparison = run_adapter_comparison(
            manifest_path=args.manifest,
            training_pairs=args.training_pairs,
            output_path=args.output,
            collection_id=args.collection_id,
            storage_dir=args.storage_dir,
            adapter_path=args.adapter_path,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            protected_metrics=protected_metrics,
            seed_if_missing=not args.no_seed,
            model_version=args.model_version,
            git_commit=args.git_commit,
            embedder=embedder,
        )
        return 1 if comparison["selection"]["status"] == "rejected" else 0

    run_manifest_evaluation(
        manifest_path=args.manifest,
        output_path=args.output,
        collection_id=args.collection_id,
        storage_dir=args.storage_dir,
        use_adapter=not args.no_adapter,
        seed_if_missing=not args.no_seed,
        model_version=args.model_version,
        git_commit=args.git_commit,
        embedder=embedder,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
