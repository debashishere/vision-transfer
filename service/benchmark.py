import argparse
from copy import deepcopy
from datetime import datetime, date, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


ALLOWED_CLASSIFICATIONS = ("public", "internal", "restricted", "confidential")
PRIVATE_CLASSIFICATIONS = ("restricted", "confidential")
SENSITIVE_KEYS = {
    "owner",
    "access",
    "image_path",
    "image_url",
    "query",
    "metadata",
    "training_pairs_path",
}
TRACKED_COMPARISON_METRICS = (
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
    "image_recall_at_1",
    "text_recall_at_1",
)


class BenchmarkValidationError(ValueError):
    """Raised when a benchmark cannot be safely evaluated."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise BenchmarkValidationError(message)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_date(value: Any, field: str) -> date:
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError) as error:
        raise BenchmarkValidationError(f"{field} must be an ISO date.") from error


def _resolve_relative_path(raw_path: str, base_dir: Path) -> str:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return str(candidate)
    resolved = base_dir / candidate
    if resolved.exists():
        return str(resolved)
    return raw_path


def _validate_access(access: Any) -> None:
    _require(isinstance(access, dict), "access metadata is required.")
    classification = access.get("classification")
    _require(
        isinstance(classification, str) and classification in ALLOWED_CLASSIFICATIONS,
        f"access.classification must be one of {ALLOWED_CLASSIFICATIONS}.",
    )
    ci_safe = access.get("ci_safe")
    _require(isinstance(ci_safe, bool), "access.ci_safe must be boolean.")
    if classification in PRIVATE_CLASSIFICATIONS:
        _require(
            ci_safe is False,
            f"Benchmarks with classification '{classification}' must set access.ci_safe=false.",
        )

    if "allowed_roles" in access:
        roles = access["allowed_roles"]
        _require(
            isinstance(roles, list) and all(isinstance(role, str) and role for role in roles),
            "access.allowed_roles must be a list of non-empty strings.",
        )
    if "redacted_fields" in access:
        fields = access["redacted_fields"]
        _require(
            isinstance(fields, list) and all(isinstance(field, str) and field for field in fields),
            "access.redacted_fields must be a list of non-empty strings.",
        )


def _validate_annotation(annotation: Any) -> None:
    _require(isinstance(annotation, dict), "annotation metadata is required.")
    _require(
        isinstance(annotation.get("provenance"), str) and bool(annotation["provenance"].strip()),
        "annotation.provenance is required.",
    )
    annotator_count = annotation.get("annotator_count")
    _require(
        _is_int(annotator_count) and annotator_count >= 1,
        "annotation.annotator_count must be an integer >= 1.",
    )
    _require("disagreement_rate" in annotation, "annotation.disagreement_rate is required.")
    disagreement_rate = annotation["disagreement_rate"]
    _require(
        _is_number(disagreement_rate) and 0.0 <= float(disagreement_rate) <= 1.0,
        "annotation.disagreement_rate must be between 0.0 and 1.0.",
    )


def _validate_query_annotation(query_id: str, annotation: Any) -> None:
    _require(isinstance(annotation, dict), f"Query '{query_id}' annotation must be an object.")
    if "annotator_count" in annotation:
        count = annotation["annotator_count"]
        _require(
            _is_int(count) and count >= 1,
            f"Query '{query_id}' annotation.annotator_count must be an integer >= 1.",
        )
    if "disagreement_rate" in annotation:
        rate = annotation["disagreement_rate"]
        _require(
            _is_number(rate) and 0.0 <= float(rate) <= 1.0,
            f"Query '{query_id}' annotation.disagreement_rate must be between 0.0 and 1.0.",
        )


def _validate_payload(payload: Dict[str, Any]) -> None:
    _require(payload.get("schema_version") == "benchmark-v1", "schema_version must be benchmark-v1.")
    _require(bool(payload.get("dataset_version")), "dataset_version is required.")
    _require(bool(payload.get("owner")), "owner is required for dataset ownership.")

    _validate_access(payload.get("access"))
    _validate_annotation(payload.get("annotation"))

    items = payload.get("items")
    queries = payload.get("queries")
    _require(isinstance(items, list) and items, "items must be a non-empty list.")
    _require(isinstance(queries, list) and queries, "queries must be a non-empty list.")

    item_ids = set()
    group_splits: Dict[str, str] = {}
    split_dates: Dict[str, List[date]] = {}
    for item in items:
        _require(isinstance(item, dict), "Each item must be an object.")
        item_id = item.get("item_id")
        split = item.get("split")
        group_id = item.get("group_id")
        _require(bool(item_id), "Each item requires item_id.")
        _require(item_id not in item_ids, f"Duplicate item_id '{item_id}'.")
        _require(bool(split), f"Item '{item_id}' requires split.")
        _require(bool(group_id), f"Item '{item_id}' requires group_id for split isolation.")
        _require("captured_at" in item, f"Item '{item_id}' requires captured_at.")
        item_ids.add(item_id)
        previous_split = group_splits.setdefault(group_id, split)
        _require(previous_split == split, f"group '{group_id}' occurs in more than one split.")
        split_dates.setdefault(split, []).append(_parse_date(item["captured_at"], f"item '{item_id}'.captured_at"))

    val_dates = split_dates.get("val", []) + split_dates.get("validation", [])
    if "train" in split_dates and val_dates:
        _require(
            min(val_dates) >= max(split_dates["train"]),
            "validation items must not precede train items in time.",
        )
    if val_dates and "test" in split_dates:
        _require(
            min(split_dates["test"]) >= max(val_dates),
            "test items must not precede validation items in time.",
        )
    if "train" in split_dates and "test" in split_dates:
        _require(
            min(split_dates["test"]) >= max(split_dates["train"]),
            "test items must not precede train items in time.",
        )

    query_ids = set()
    for query in queries:
        _require(isinstance(query, dict), "Each query must be an object.")
        query_id = query.get("query_id")
        split = query.get("split")
        modality = query.get("modality", "text")
        _require(bool(query_id) and query_id not in query_ids, "Queries require unique query_id values.")
        _require(bool(split), f"Query '{query_id}' requires split.")
        _require(modality in ("text", "image"), f"Query '{query_id}' has unsupported modality.")
        if modality == "image":
            _require(bool(query.get("image_path")), f"Image query '{query_id}' requires image_path.")
        else:
            _require(bool(query.get("query") or query.get("image_path")), f"Query '{query_id}' has no input.")
        if "captured_at" in query:
            q_date = _parse_date(query["captured_at"], f"query '{query_id}'.captured_at")
            if split == "test" and "train" in split_dates:
                _require(
                    q_date >= max(split_dates["train"]),
                    f"test query '{query_id}' must not precede train items in time.",
                )

        relevant_items = query.get("relevant_items", [])
        relevant_groups = query.get("relevant_groups", [])
        hard_negatives = query.get("hard_negative_items", [])
        _require(isinstance(relevant_items, list), f"Query '{query_id}' relevant_items must be a list.")
        _require(isinstance(relevant_groups, list), f"Query '{query_id}' relevant_groups must be a list.")
        _require(isinstance(hard_negatives, list), f"Query '{query_id}' hard_negative_items must be a list.")
        _require(all(item_id in item_ids for item_id in relevant_items), f"Query '{query_id}' has unknown relevant item.")
        _require(all(item_id in item_ids for item_id in hard_negatives), f"Query '{query_id}' has unknown hard negative.")
        _require(not set(relevant_items) & set(hard_negatives), f"Query '{query_id}' has a relevant hard negative.")
        graded = query.get("graded_relevance", {})
        _require(isinstance(graded, dict), f"Query '{query_id}' graded_relevance must be an object.")
        _require(all(item_id in item_ids for item_id in graded), f"Query '{query_id}' grades an unknown item.")
        _require(
            all(_is_number(score) and float(score) >= 0.0 for score in graded.values()),
            f"Query '{query_id}' graded_relevance scores must be non-negative numbers.",
        )
        _require(
            all(float(graded[item_id]) == 0.0 for item_id in hard_negatives if item_id in graded),
            f"Query '{query_id}' hard_negative_items cannot have positive graded_relevance.",
        )
        _require(isinstance(query.get("filter", {}), dict), f"Query '{query_id}' filter must be an object.")
        _require(all(group_id in group_splits for group_id in relevant_groups), f"Query '{query_id}' has unknown relevant group.")
        if "annotation" in query:
            _validate_query_annotation(str(query_id), query["annotation"])
        query_ids.add(query_id)


def compute_labels_digest(payload: Dict[str, Any], split: Optional[str] = None) -> str:
    """Compute a deterministic SHA-256 digest of evaluation labels without raw asset paths."""
    queries = payload.get("queries", [])
    canonical_queries = []
    for query in sorted(
        (q for q in queries if split is None or q.get("split") == split),
        key=lambda q: str(q.get("query_id", "")),
    ):
        canonical_queries.append(
            {
                "query_id": query.get("query_id"),
                "split": query.get("split"),
                "modality": query.get("modality", "text"),
                "relevant_items": sorted(query.get("relevant_items", [])),
                "relevant_groups": sorted(query.get("relevant_groups", [])),
                "hard_negative_items": sorted(query.get("hard_negative_items", [])),
                "graded_relevance": {
                    str(k): float(v)
                    for k, v in sorted(query.get("graded_relevance", {}).items())
                },
                "filter": query.get("filter", {}),
                "expected_outcome": query.get("expected_outcome"),
                "group_by": bool(query.get("group_by", False)),
                "top_k": int(query.get("top_k", 10)),
            }
        )
    encoded = json.dumps(canonical_queries, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _read_benchmark_json(path: str | Path) -> Dict[str, Any]:
    source = Path(path)
    try:
        with source.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        raise BenchmarkValidationError(f"Unable to read benchmark '{source.name}'.") from error

    if not isinstance(payload, dict):
        raise BenchmarkValidationError("Benchmark must be a JSON object.")
    _validate_payload(payload)
    return payload


def inspect_benchmark_metadata(path: str | Path) -> Dict[str, Any]:
    """Return non-sensitive governance, split, and annotation summary for a benchmark."""
    payload = _read_benchmark_json(path)
    access = payload["access"]
    annotation = payload["annotation"]

    splits: Dict[str, Dict[str, int]] = {}
    for item in payload["items"]:
        entry = splits.setdefault(item["split"], {"items": 0, "queries": 0})
        entry["items"] += 1
    for query in payload["queries"]:
        entry = splits.setdefault(query["split"], {"items": 0, "queries": 0})
        entry["queries"] += 1

    adjudicated_count = sum(
        1
        for query in payload["queries"]
        if isinstance(query.get("annotation"), dict) and query["annotation"].get("adjudicated")
    )
    query_disagreement_count = sum(
        1
        for query in payload["queries"]
        if isinstance(query.get("annotation"), dict)
        and float(query["annotation"].get("disagreement_rate", 0.0)) > 0.0
    )

    summary = {
        "schema_version": payload["schema_version"],
        "dataset_version": payload["dataset_version"],
        "access_classification": access["classification"],
        "ci_safe": bool(access["ci_safe"]),
        "annotation": {
            "provenance": annotation["provenance"],
            "annotator_count": annotation["annotator_count"],
            "disagreement_rate": float(annotation["disagreement_rate"]),
            "adjudicated_query_count": adjudicated_count,
            "query_disagreement_count": query_disagreement_count,
        },
        "splits": splits,
        "test_labels_digest": compute_labels_digest(payload, split="test"),
    }
    if payload.get("collection_id"):
        summary["collection_id"] = payload["collection_id"]
    return summary


def load_benchmark(
    path: str | Path,
    split: Optional[str] = "test",
    resolve_paths: bool = True,
) -> Dict[str, Any]:
    """Load and validate a benchmark, returning only an evaluation-safe split."""
    source = Path(path)
    payload = _read_benchmark_json(source)

    available_splits = {item["split"] for item in payload["items"]}
    available_splits.update(query["split"] for query in payload["queries"])
    if split is not None and split not in available_splits:
        raise BenchmarkValidationError(f"Unknown benchmark split '{split}'.")

    items = [deepcopy(item) for item in payload["items"] if split is None or item["split"] == split]
    queries = [deepcopy(query) for query in payload["queries"] if split is None or query["split"] == split]
    item_ids = {item["item_id"] for item in items}
    group_ids = {item["group_id"] for item in items}
    for query in queries:
        _require(
            all(
                item_id in item_ids
                for item_id in (
                    query.get("relevant_items", [])
                    + query.get("hard_negative_items", [])
                    + list(query.get("graded_relevance", {}))
                )
            ),
            f"Query '{query['query_id']}' references an item outside split '{split}'.",
        )
        _require(
            all(group_id in group_ids for group_id in query.get("relevant_groups", [])),
            f"Query '{query['query_id']}' references a group outside split '{split}'.",
        )

    if resolve_paths:
        base_dir = source.resolve().parent
        for item in items:
            if item.get("image_path"):
                item["image_path"] = _resolve_relative_path(item["image_path"], base_dir)
        for query in queries:
            if query.get("image_path"):
                query["image_path"] = _resolve_relative_path(query["image_path"], base_dir)

    labels_digest = compute_labels_digest({"queries": queries}, split=None)
    declared_digest = payload.get("test_labels_digest")
    if declared_digest and split in ("test", None):
        expected_test_digest = (
            labels_digest if split == "test" else compute_labels_digest(payload, split="test")
        )
        _require(
            declared_digest == expected_test_digest,
            "Benchmark test labels do not match declared test_labels_digest.",
        )

    result: Dict[str, Any] = {
        "schema_version": payload["schema_version"],
        "dataset_version": payload["dataset_version"],
        "split": split or "all",
        "labels_digest": labels_digest,
        "queries": sorted(queries, key=lambda query: query["query_id"]),
        "items": sorted(items, key=lambda item: item["item_id"]),
    }
    if payload.get("collection_id"):
        result["collection_id"] = payload["collection_id"]
    if payload.get("description"):
        result["description"] = payload["description"]
    if payload.get("embedding_model_id"):
        result["embedding_model_id"] = payload["embedding_model_id"]
    if payload.get("vision_enricher_id"):
        result["vision_enricher_id"] = payload["vision_enricher_id"]
    return result


def collect_sensitive_strings(benchmark_payload: Dict[str, Any]) -> List[str]:
    """Extract private asset paths, query strings, identifiers, and owner fields for log redaction."""
    secrets: List[str] = []
    for key in ("owner", "collection_id"):
        if benchmark_payload.get(key):
            secrets.append(str(benchmark_payload[key]))
    for item in benchmark_payload.get("items", []):
        if isinstance(item, dict):
            for key in ("item_id", "group_id"):
                if item.get(key):
                    secrets.append(str(item[key]))
            if item.get("image_path"):
                raw = str(item["image_path"])
                secrets.append(raw)
                secrets.append(Path(raw).name)
    for query in benchmark_payload.get("queries", []):
        if isinstance(query, dict):
            for key in ("query_id", "query"):
                if query.get(key):
                    secrets.append(str(query[key]))
            if query.get("image_path"):
                raw = str(query["image_path"])
                secrets.append(raw)
                secrets.append(Path(raw).name)
    return sorted({s for s in secrets if len(s) >= 3}, key=len, reverse=True)


def redact_sensitive_text(text: str, sensitive_values: Iterable[str]) -> str:
    """Replace any sensitive benchmark paths or query strings inside log/error text."""
    cleaned = str(text)
    for secret in sorted({str(v) for v in sensitive_values if v}, key=len, reverse=True):
        cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


def _strip_sensitive_fields(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned: Dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if key_str in SENSITIVE_KEYS:
                continue
            cleaned[key_str] = _strip_sensitive_fields(item)
        return cleaned
    if isinstance(value, list):
        return [_strip_sensitive_fields(item) for item in value]
    return value


def sanitize_evaluation_for_ci(
    evaluation: Dict[str, Any],
    *,
    ci_safe: bool = False,
    classification: str = "public",
) -> Dict[str, Any]:
    """Return a CI-log-safe copy of an evaluation payload without private asset exposure."""
    is_private = (not ci_safe) or (classification in PRIVATE_CLASSIFICATIONS)
    sanitized = _strip_sensitive_fields(deepcopy(evaluation))

    if isinstance(sanitized.get("adapter"), dict):
        adapter_info = sanitized["adapter"]
        for path_key in ("path", "persisted_path"):
            if adapter_info.get(path_key):
                adapter_info[path_key] = Path(str(adapter_info[path_key])).name
        if is_private and "training_pair_ids" in adapter_info:
            adapter_info["training_pair_count"] = len(adapter_info["training_pair_ids"])
            adapter_info["training_pair_ids"] = []

    if is_private:
        sanitized.pop("queries", None)
        sanitized.pop("skipped_queries", None)
        if isinstance(sanitized.get("baseline"), dict):
            sanitized["baseline"].pop("queries", None)
            sanitized["baseline"].pop("skipped_queries", None)
        if isinstance(sanitized.get("adapted"), dict):
            sanitized["adapted"].pop("queries", None)
            sanitized["adapted"].pop("skipped_queries", None)
        sanitized["redacted"] = True
        sanitized["access_classification"] = classification
        sanitized["ci_safe"] = False
    else:
        sanitized.setdefault("redacted", False)
        sanitized.setdefault("access_classification", classification)
        sanitized.setdefault("ci_safe", True)

    return sanitized


def _extract_summary_metrics(metrics: Dict[str, Any]) -> Dict[str, float]:
    summary: Dict[str, float] = {}
    for metric in TRACKED_COMPARISON_METRICS:
        if metric in metrics and not isinstance(metrics[metric], dict):
            summary[metric] = float(metrics[metric])
        elif metric == "image_recall_at_1":
            val = metrics.get("recall_at_1_by_modality", {}).get("image")
            if val is None:
                val = metrics.get("metrics_by_modality", {}).get("image", {}).get("recall_at_1", 0.0)
            summary[metric] = float(val)
        elif metric == "text_recall_at_1":
            val = metrics.get("recall_at_1_by_modality", {}).get("text")
            if val is None:
                val = metrics.get("metrics_by_modality", {}).get("text", {}).get("recall_at_1", 0.0)
            summary[metric] = float(val)
    return summary


def build_benchmark_run_record(
    evaluation: Dict[str, Any],
    *,
    adapter_version: str = "none",
    recorded_at: Optional[str] = None,
    split: Optional[str] = None,
    benchmark_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Create a compact, CI-safe benchmark run record for longitudinal tracking."""
    meta = benchmark_meta or evaluation.get("benchmark") or {}
    resolved_split = split or meta.get("split") or "test"
    resolved_adapter = adapter_version
    if resolved_adapter == "none" and isinstance(evaluation.get("adapter"), dict):
        resolved_adapter = Path(str(evaluation["adapter"].get("path") or "none")).name

    return {
        "schema_version": "benchmark-run-v1",
        "recorded_at": recorded_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_version": str(evaluation.get("dataset_version", "unknown")),
        "split": str(resolved_split),
        "labels_digest": str(
            evaluation.get("labels_digest") or meta.get("labels_digest") or "unknown"
        ),
        "model_version": str(evaluation.get("model_version", "unknown")),
        "adapter_version": str(resolved_adapter),
        "git_commit": str(evaluation.get("git_commit", "unknown")),
        "collection_id": str(evaluation.get("collection_id", "unknown")),
        "query_count": int(evaluation.get("query_count", 0)),
        "metrics": _extract_summary_metrics(evaluation.get("metrics", {})),
    }


def load_benchmark_history(history_path: str | Path) -> List[Dict[str, Any]]:
    source = Path(history_path)
    if not source.exists():
        return []
    text = source.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        payload = json.loads(text)
        if not isinstance(payload, list):
            raise BenchmarkValidationError("Benchmark history JSON must be a list.")
        return [dict(item) for item in payload]
    records: List[Dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def append_benchmark_history(
    history_path: str | Path,
    run_record: Dict[str, Any],
    *,
    verify_labels_digest: bool = True,
) -> List[Dict[str, Any]]:
    """Append a run record to JSONL history while ensuring test labels did not mutate."""
    records = load_benchmark_history(history_path)
    if verify_labels_digest:
        for existing in records:
            if (
                existing.get("dataset_version") == run_record.get("dataset_version")
                and existing.get("split") == run_record.get("split")
                and existing.get("labels_digest") != "unknown"
                and run_record.get("labels_digest") != "unknown"
                and existing.get("labels_digest") != run_record.get("labels_digest")
            ):
                raise BenchmarkValidationError(
                    "Benchmark labels_digest changed across runs for the same dataset_version and split."
                )

    dest = Path(history_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    updated = records + [run_record]
    with dest.open("w", encoding="utf-8") as handle:
        for entry in updated:
            handle.write(json.dumps(entry, sort_keys=True))
            handle.write("\n")
    return updated


def compare_benchmark_history(
    records: List[Dict[str, Any]],
    *,
    baseline_index: int = 0,
    current_index: int = -1,
    dataset_version: Optional[str] = None,
    split: Optional[str] = None,
) -> Dict[str, Any]:
    """Compare model and adapter versions over time from recorded benchmark runs."""
    filtered = [
        record
        for record in records
        if (dataset_version is None or record.get("dataset_version") == dataset_version)
        and (split is None or record.get("split") == split)
    ]
    if not filtered:
        raise BenchmarkValidationError("No benchmark history records available to compare.")

    series = {(record.get("dataset_version"), record.get("split")) for record in filtered}
    if len(series) > 1:
        raise BenchmarkValidationError(
            "History contains multiple dataset_version or split series; filter by dataset_version and split."
        )

    baseline = filtered[baseline_index]
    current = filtered[current_index]
    digests = {
        record.get("labels_digest")
        for record in filtered
        if record.get("labels_digest") and record.get("labels_digest") != "unknown"
    }

    baseline_metrics = baseline.get("metrics", {})
    current_metrics = current.get("metrics", {})
    metric_keys = sorted(set(baseline_metrics.keys()) | set(current_metrics.keys()))
    deltas: Dict[str, Dict[str, float]] = {}
    for key in metric_keys:
        before_val = float(baseline_metrics.get(key, 0.0))
        after_val = float(current_metrics.get(key, 0.0))
        deltas[key] = {
            "before": before_val,
            "after": after_val,
            "delta": after_val - before_val,
        }

    return {
        "schema_version": "benchmark-comparison-v1",
        "dataset_version": dataset_version or current.get("dataset_version", "unknown"),
        "split": split or current.get("split", "test"),
        "run_count": len(filtered),
        "labels_unchanged": len(digests) <= 1,
        "labels_digests": sorted(digests),
        "baseline": {
            "recorded_at": baseline.get("recorded_at"),
            "model_version": baseline.get("model_version"),
            "adapter_version": baseline.get("adapter_version"),
            "git_commit": baseline.get("git_commit"),
        },
        "current": {
            "recorded_at": current.get("recorded_at"),
            "model_version": current.get("model_version"),
            "adapter_version": current.get("adapter_version"),
            "git_commit": current.get("git_commit"),
        },
        "deltas": deltas,
        "timeline": [
            {
                "recorded_at": entry.get("recorded_at"),
                "model_version": entry.get("model_version"),
                "adapter_version": entry.get("adapter_version"),
                "git_commit": entry.get("git_commit"),
                "labels_digest": entry.get("labels_digest"),
                "metrics": entry.get("metrics", {}),
            }
            for entry in filtered
        ],
    }


def main(argv: Optional[List[str]] = None, *, embedder: Optional[Any] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a representative benchmark safely and compare model/adapter versions over time."
    )
    parser.add_argument("--benchmark", default=None, help="Path to benchmark-v1 JSON file.")
    parser.add_argument("--split", default=None, help="Benchmark split to evaluate or compare (default: test).")
    parser.add_argument(
        "--dataset-version",
        default=None,
        help="Optional dataset_version filter when comparing benchmark history.",
    )
    parser.add_argument("--collection-id", default=None, help="Optional collection_id override.")
    parser.add_argument("--storage-dir", default=None, help="Optional collection storage directory.")
    parser.add_argument("--adapter-path", default=None, help="Optional path to a saved adapter (.pt).")
    parser.add_argument("--adapter-version", default=None, help="Adapter identifier to record in history.")
    parser.add_argument("--model-version", default=None, help="Model version identifier override.")
    parser.add_argument("--git-commit", default=None, help="Git commit SHA override.")
    parser.add_argument("--no-adapter", action="store_true", help="Disable collection adapter during evaluation.")
    parser.add_argument("--no-seed", action="store_true", help="Do not seed collection items from benchmark.")
    parser.add_argument(
        "--ci-safe",
        action="store_true",
        help="Redact private assets, paths, and per-query records from logs and artifacts.",
    )
    parser.add_argument("--history-file", default=None, help="JSONL file to append benchmark run records.")
    parser.add_argument(
        "--compare-history",
        default=None,
        help="Optional history JSONL path to compare model/adapter versions over time.",
    )
    parser.add_argument("--output", default=None, help="Optional JSON artifact output path.")
    args = parser.parse_args(argv)

    if not args.benchmark and not args.compare_history:
        parser.error("Provide --benchmark, --compare-history, or both.")

    output_payload: Dict[str, Any] = {}

    if args.benchmark:
        from service.evaluator import run_benchmark_evaluation, write_metrics_artifact

        effective_split = args.split or "test"
        evaluation = run_benchmark_evaluation(
            benchmark_path=args.benchmark,
            collection_id=args.collection_id,
            split=effective_split,
            storage_dir=args.storage_dir,
            use_adapter=not args.no_adapter,
            adapter_path=args.adapter_path,
            seed_if_missing=not args.no_seed,
            model_version=args.model_version,
            git_commit=args.git_commit,
            ci_safe_mode=True if args.ci_safe else None,
            embedder=embedder,
        )
        adapter_ver = args.adapter_version or (
            Path(args.adapter_path).name if args.adapter_path else ("none" if args.no_adapter else "default")
        )
        run_record = build_benchmark_run_record(
            evaluation,
            adapter_version=adapter_ver,
            split=effective_split,
        )
        output_payload = {"evaluation": evaluation, "run_record": run_record}

        if args.history_file:
            history = append_benchmark_history(args.history_file, run_record)
            if len(history) >= 2:
                output_payload["comparison"] = compare_benchmark_history(
                    history,
                    dataset_version=run_record["dataset_version"],
                    split=effective_split,
                )

    history_source = args.compare_history or (args.history_file if not args.benchmark else None)
    if history_source:
        history = load_benchmark_history(history_source)
        comparison = compare_benchmark_history(
            history,
            dataset_version=args.dataset_version or output_payload.get("run_record", {}).get("dataset_version"),
            split=args.split if not args.benchmark else (args.split or "test"),
        )
        if args.benchmark:
            output_payload["comparison"] = comparison
        else:
            output_payload = comparison

    if args.output:
        from service.evaluator import write_metrics_artifact

        write_metrics_artifact(output_payload, args.output)

    # Print only CI-safe summary to stdout (never raw queries, paths, or private items)
    safe_summary = output_payload.get("run_record") or output_payload
    print(json.dumps(safe_summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
