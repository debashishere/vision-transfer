from contextlib import contextmanager
from contextvars import ContextVar
from collections import deque
from datetime import datetime, timezone
import json
import logging
import re
import sys
import threading
import time
import uuid
from typing import Any, Dict, Iterable, List, Optional, Tuple


DEFAULT_HISTOGRAM_BUCKETS: Tuple[float, ...] = (
    0.001,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
)

_SENSITIVE_KEY_TOKENS: Tuple[str, ...] = (
    "image",
    "raw",
    "blob",
    "bytes",
    "secret",
    "token",
    "password",
    "passwd",
    "api_key",
    "apikey",
    "auth",
    "authorization",
    "credential",
    "private",
    "cookie",
    "session",
    "key",
)

_DATA_URL_PATTERN = re.compile(r"data:image/[^;]+;base64,[A-Za-z0-9+/=]+", re.IGNORECASE)
_BEARER_PATTERN = re.compile(r"Bearer\s+\S+", re.IGNORECASE)
_QUERY_SECRET_PATTERN = re.compile(
    r"([?&](?:token|api_key|apikey|secret|password|passwd|auth|key|signature|sig)=)([^&\s'\"`]+)",
    re.IGNORECASE,
)

_LOCK = threading.RLock()
_EVENT_STORE: deque[Dict[str, Any]] = deque(maxlen=500)

_REQUEST_ID_CTX: ContextVar[Optional[str]] = ContextVar("vision_transfer_request_id", default=None)
_INTERFACE_CTX: ContextVar[str] = ContextVar("vision_transfer_interface", default="internal")


def _configure_logger() -> logging.Logger:
    obs_logger = logging.getLogger("vision_transfer.observability")
    obs_logger.setLevel(logging.INFO)
    if not obs_logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(message)s"))
        obs_logger.addHandler(handler)
    return obs_logger


logger = _configure_logger()


def _new_metric_registry() -> Dict[str, Dict[str, Any]]:
    return {
        "vision_transfer_requests_total": {
            "type": "counter",
            "help": "Total number of service operations handled.",
            "label_names": ("interface", "operation", "status"),
            "series": {},
        },
        "vision_transfer_failures_total": {
            "type": "counter",
            "help": "Total number of failed service operations.",
            "label_names": ("operation", "error_type"),
            "series": {},
        },
        "vision_transfer_ingestion_failures_total": {
            "type": "counter",
            "help": "Total number of item or batch ingestion failures.",
            "label_names": ("collection_id", "error_type"),
            "series": {},
        },
        "vision_transfer_training_failures_total": {
            "type": "counter",
            "help": "Total number of adapter training failures.",
            "label_names": ("collection_id", "error_type"),
            "series": {},
        },
        "vision_transfer_embedding_latency_seconds": {
            "type": "histogram",
            "help": "Latency of embedding generation in seconds.",
            "label_names": ("modality", "model_version"),
            "buckets": DEFAULT_HISTOGRAM_BUCKETS,
            "series": {},
        },
        "vision_transfer_faiss_latency_seconds": {
            "type": "histogram",
            "help": "Latency of FAISS index operations in seconds.",
            "label_names": ("collection_id", "operation"),
            "buckets": DEFAULT_HISTOGRAM_BUCKETS,
            "series": {},
        },
        "vision_transfer_request_latency_seconds": {
            "type": "histogram",
            "help": "End-to-end request duration in seconds.",
            "label_names": ("interface", "operation"),
            "buckets": DEFAULT_HISTOGRAM_BUCKETS,
            "series": {},
        },
        "vision_transfer_training_duration_seconds": {
            "type": "histogram",
            "help": "Duration of collection adapter training jobs in seconds.",
            "label_names": ("collection_id", "status"),
            "buckets": DEFAULT_HISTOGRAM_BUCKETS,
            "series": {},
        },
        "vision_transfer_search_latency_seconds": {
            "type": "histogram",
            "help": "Duration of collection search execution in seconds.",
            "label_names": ("collection_id", "modality"),
            "buckets": DEFAULT_HISTOGRAM_BUCKETS,
            "series": {},
        },
        "vision_transfer_model_load_duration_seconds": {
            "type": "histogram",
            "help": "Duration of embedding model loading in seconds.",
            "label_names": ("model_version", "status"),
            "buckets": DEFAULT_HISTOGRAM_BUCKETS,
            "series": {},
        },
        "vision_transfer_collection_items": {
            "type": "gauge",
            "help": "Current number of indexed items in a collection.",
            "label_names": ("collection_id",),
            "series": {},
        },
        "vision_transfer_model_readiness": {
            "type": "gauge",
            "help": "Whether the embedding model is loaded and ready (1=ready, 0=not ready).",
            "label_names": ("model_version",),
            "series": {},
        },
        "vision_transfer_adapter_readiness": {
            "type": "gauge",
            "help": "Whether a collection domain adapter is loaded and ready (1=ready, 0=not ready).",
            "label_names": ("collection_id",),
            "series": {},
        },
    }


_METRICS: Dict[str, Dict[str, Any]] = _new_metric_registry()


def reset_observability() -> None:
    """Clears stored events and metric series while preserving metric definitions."""
    with _LOCK:
        _EVENT_STORE.clear()
        for spec in _METRICS.values():
            spec["series"].clear()


@contextmanager
def observability_context(request_id: Optional[str] = None, interface: Optional[str] = None):
    """Binds request_id and interface to the current execution context."""
    rid_token = _REQUEST_ID_CTX.set(request_id or str(uuid.uuid4()))
    iface_token = _INTERFACE_CTX.set(interface or _INTERFACE_CTX.get())
    try:
        yield _REQUEST_ID_CTX.get()
    finally:
        _REQUEST_ID_CTX.reset(rid_token)
        _INTERFACE_CTX.reset(iface_token)


@contextmanager
def track_request(interface: str, operation: str, request_id: Optional[str] = None):
    """Binds observability context and records end-to-end request latency."""
    start = time.perf_counter()
    with observability_context(request_id=request_id, interface=interface) as rid:
        try:
            yield rid, start
        finally:
            observe_histogram(
                "vision_transfer_request_latency_seconds",
                time.perf_counter() - start,
                labels={"interface": interface, "operation": operation},
            )


def record_embedding_latency(modality: str, model_version: str, elapsed_seconds: float) -> None:
    """Records embedding generation duration for a modality and model version."""
    observe_histogram(
        "vision_transfer_embedding_latency_seconds",
        elapsed_seconds,
        labels={"modality": modality, "model_version": model_version},
    )


def get_current_request_id() -> str:
    rid = _REQUEST_ID_CTX.get()
    return rid if rid else str(uuid.uuid4())


def get_current_interface() -> str:
    return _INTERFACE_CTX.get()


def _default_model_version() -> str:
    try:
        from core.engine import engine
        return str(getattr(engine, "model_name", "unknown"))
    except Exception:
        return "unknown"


def _is_sensitive_key(key: str) -> bool:
    key_lower = key.lower()
    return any(token in key_lower for token in _SENSITIVE_KEY_TOKENS)


def _redact_value(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return "[REDACTED_BYTES]"
    if hasattr(value, "tobytes") and hasattr(value, "size") and hasattr(value, "mode"):
        return "[REDACTED_IMAGE]"
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return "[REDACTED_ARRAY]"
    if isinstance(value, dict):
        cleaned: Dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if _is_sensitive_key(key_str):
                cleaned[key_str] = "[REDACTED]"
            else:
                cleaned[key_str] = _redact_value(item)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [_redact_value(item) for item in value]
    if isinstance(value, str):
        redacted = _DATA_URL_PATTERN.sub("[REDACTED]", value)
        redacted = _BEARER_PATTERN.sub("Bearer [REDACTED]", redacted)
        redacted = _QUERY_SECRET_PATTERN.sub(r"\1[REDACTED]", redacted)
        return redacted
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)


def sanitize_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Returns a JSON-safe redacted copy of a payload dictionary."""
    result = _redact_value(payload)
    return result if isinstance(result, dict) else {"value": result}


def _normalize_labels(labels: Optional[Dict[str, Any]]) -> Tuple[Tuple[str, str], ...]:
    if not labels:
        return ()
    return tuple(sorted((str(k), str(v)) for k, v in labels.items() if v is not None))


def _ensure_metric(name: str, metric_type: str, label_names: Iterable[str] = ()) -> Dict[str, Any]:
    if name not in _METRICS:
        _METRICS[name] = {
            "type": metric_type,
            "help": f"Generated by vision-transfer observability ({name}).",
            "label_names": tuple(label_names),
            "buckets": DEFAULT_HISTOGRAM_BUCKETS,
            "series": {},
        }
    return _METRICS[name]


def increment_counter(
    name: str,
    value: int = 1,
    labels: Optional[Dict[str, Any]] = None,
) -> int:
    label_key = _normalize_labels(labels)
    with _LOCK:
        metric = _ensure_metric(name, "counter", [k for k, _ in label_key])
        current = int(metric["series"].get(label_key, 0))
        updated = current + int(value)
        metric["series"][label_key] = updated
        return updated


def set_gauge(
    name: str,
    value: float,
    labels: Optional[Dict[str, Any]] = None,
) -> float:
    label_key = _normalize_labels(labels)
    with _LOCK:
        metric = _ensure_metric(name, "gauge", [k for k, _ in label_key])
        metric["series"][label_key] = float(value)
        return float(value)


def observe_histogram(
    name: str,
    value: float,
    labels: Optional[Dict[str, Any]] = None,
) -> None:
    val = float(value)
    label_key = _normalize_labels(labels)
    with _LOCK:
        metric = _ensure_metric(name, "histogram", [k for k, _ in label_key])
        buckets: Tuple[float, ...] = metric.get("buckets", DEFAULT_HISTOGRAM_BUCKETS)
        series = metric["series"]
        entry = series.get(label_key)
        if entry is None:
            entry = {
                "count": 0,
                "sum": 0.0,
                "bucket_counts": {b: 0 for b in buckets},
            }
            series[label_key] = entry
        entry["count"] += 1
        entry["sum"] += val
        for bound in buckets:
            if val <= bound:
                entry["bucket_counts"][bound] += 1


def emit_event(
    event_name: str,
    *,
    count_as_request: bool = True,
    level: Optional[str] = None,
    **payload: Any,
) -> Dict[str, Any]:
    request_id = payload.pop("request_id", None) or get_current_request_id()
    collection_id = payload.pop("collection_id", None)
    if collection_id is not None:
        collection_id = _redact_value(collection_id)
    model_version = payload.pop("model_version", None) or _default_model_version()
    adapter_version = payload.pop("adapter_version", None) or "none"
    duration_ms = payload.pop("duration_ms", 0.0)
    interface = payload.pop("interface", None) or get_current_interface()

    event: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "event_name": event_name,
        "request_id": str(request_id),
        "collection_id": collection_id,
        "model_version": str(model_version),
        "adapter_version": str(adapter_version),
        "duration_ms": round(float(duration_ms), 3) if duration_ms is not None else 0.0,
    }

    for key, value in payload.items():
        key_str = str(key)
        if _is_sensitive_key(key_str):
            event[key_str] = "[REDACTED]"
        else:
            event[key_str] = _redact_value(value)

    event_lower = event_name.lower()
    normalized_level = level.lower() if isinstance(level, str) else None
    is_warning = normalized_level == "warning"
    is_failure = (
        False
        if is_warning
        else ("error" in event_lower or "failed" in event_lower or bool(event.get("error_type")))
    )
    error_type = str(event.get("error_type") or "unknown_error")
    coll_label = str(collection_id) if collection_id is not None else "none"

    with _LOCK:
        _EVENT_STORE.append(event)

    if count_as_request:
        increment_counter(
            "vision_transfer_requests_total",
            labels={
                "interface": interface,
                "operation": event_name,
                "status": "error" if is_failure else "success",
            },
        )

    if is_failure:
        increment_counter(
            "vision_transfer_failures_total",
            labels={"operation": event_name, "error_type": error_type},
        )
        if "ingest" in event_lower or "ingestion" in event_lower:
            increment_counter(
                "vision_transfer_ingestion_failures_total",
                labels={"collection_id": coll_label, "error_type": error_type},
            )
        if "training" in event_lower:
            increment_counter(
                "vision_transfer_training_failures_total",
                labels={"collection_id": coll_label, "error_type": error_type},
            )

    serialized = json.dumps(event)
    if is_failure:
        logger.error(serialized)
    elif is_warning:
        logger.warning(serialized)
    else:
        logger.info(serialized)

    return event


def get_recent_events() -> List[Dict[str, Any]]:
    with _LOCK:
        return list(_EVENT_STORE)


def get_metrics_registry() -> Dict[str, Dict[str, Any]]:
    with _LOCK:
        snapshot: Dict[str, Dict[str, Any]] = {}
        for name, spec in _METRICS.items():
            series_copy: Dict[Any, Any] = {}
            for k, v in spec["series"].items():
                if isinstance(v, dict):
                    entry_copy = dict(v)
                    if "bucket_counts" in entry_copy and isinstance(entry_copy["bucket_counts"], dict):
                        entry_copy["bucket_counts"] = dict(entry_copy["bucket_counts"])
                    series_copy[k] = entry_copy
                else:
                    series_copy[k] = v
            snapshot[name] = {
                "type": spec["type"],
                "help": spec["help"],
                "label_names": tuple(spec.get("label_names", ())),
                "series": series_copy,
            }
        return snapshot


def _escape_label_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _format_labels(
    label_key: Tuple[Tuple[str, str], ...],
    extra: Optional[Tuple[str, str]] = None,
) -> str:
    items = list(label_key)
    if extra is not None:
        items.append(extra)
    if not items:
        return ""
    formatted = ",".join(f'{k}="{_escape_label_value(v)}"' for k, v in items)
    return f"{{{formatted}}}"


def _format_number(value: float) -> str:
    fval = float(value)
    if fval.is_integer():
        return str(int(fval))
    return f"{fval:.6f}".rstrip("0").rstrip(".")


def render_prometheus_metrics() -> str:
    lines: List[str] = []
    with _LOCK:
        for name, spec in _METRICS.items():
            metric_type = spec.get("type", "gauge")
            help_text = spec.get("help", "Generated by vision-transfer observability.")
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} {metric_type}")

            series = spec.get("series", {})
            if metric_type in ("counter", "gauge"):
                if not series:
                    default_labels = _format_labels(
                        tuple((lbl, "") for lbl in spec.get("label_names", ()))
                    )
                    lines.append(f"{name}{default_labels} 0")
                else:
                    for label_key, val in series.items():
                        lbl_str = _format_labels(label_key)
                        lines.append(f"{name}{lbl_str} {_format_number(val)}")
            elif metric_type == "histogram":
                buckets: Tuple[float, ...] = spec.get("buckets", DEFAULT_HISTOGRAM_BUCKETS)
                if not series:
                    default_key = tuple((lbl, "") for lbl in spec.get("label_names", ()))
                    for bound in buckets:
                        lines.append(f"{name}_bucket{_format_labels(default_key, ('le', _format_number(bound)))} 0")
                    lines.append(f"{name}_bucket{_format_labels(default_key, ('le', '+Inf'))} 0")
                    lines.append(f"{name}_sum{_format_labels(default_key)} 0")
                    lines.append(f"{name}_count{_format_labels(default_key)} 0")
                else:
                    for label_key, entry in series.items():
                        bucket_counts = entry.get("bucket_counts", {})
                        for bound in buckets:
                            b_lbl = _format_labels(label_key, ("le", _format_number(bound)))
                            lines.append(f"{name}_bucket{b_lbl} {bucket_counts.get(bound, 0)}")
                        inf_lbl = _format_labels(label_key, ("le", "+Inf"))
                        lines.append(f"{name}_bucket{inf_lbl} {entry.get('count', 0)}")
                        lbl_str = _format_labels(label_key)
                        lines.append(f"{name}_sum{lbl_str} {_format_number(entry.get('sum', 0.0))}")
                        lines.append(f"{name}_count{lbl_str} {entry.get('count', 0)}")
    return "\n".join(lines) + "\n"
