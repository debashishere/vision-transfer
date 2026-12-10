import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_THRESHOLDS = {
    "image_recall_at_1": 1.0,
    "text_recall_at_1": 1.0,
    "filter_correctness": 1.0,
    "test_pass_rate": 1.0,
}


class QualityGateFailure(RuntimeError):
    def __init__(self, artifact: Dict[str, Any]):
        self.artifact = artifact
        super().__init__("Evaluation quality gate failed.")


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


def _lookup_metric_value(metrics: Dict[str, Any], metric: str) -> Optional[float]:
    if metric in metrics and not isinstance(metrics[metric], dict):
        return float(metrics[metric])
    if metric == "text_recall_at_1":
        value = metrics.get("recall_at_1_by_modality", {}).get("text")
        if value is None:
            value = metrics.get("metrics_by_modality", {}).get("text", {}).get("recall_at_1")
        return float(value) if value is not None else None
    if metric == "image_recall_at_1":
        value = metrics.get("recall_at_1_by_modality", {}).get("image")
        if value is None:
            value = metrics.get("metrics_by_modality", {}).get("image", {}).get("recall_at_1")
        return float(value) if value is not None else None
    for modality in ("text", "image"):
        prefix = f"{modality}_"
        if metric.startswith(prefix):
            submetric = metric[len(prefix) :]
            mod_metrics = metrics.get("metrics_by_modality", {}).get(modality, {})
            if submetric in mod_metrics:
                return float(mod_metrics[submetric])
    return None


def _metric_value(metrics: Dict[str, Any], metric: str) -> float:
    found = _lookup_metric_value(metrics, metric)
    return found if found is not None else 0.0


def _resolve_identifiers(
    evaluation: Dict[str, Any],
    identifiers: Optional[Dict[str, str]] = None,
    expected: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    provided = identifiers or {}

    model_version = provided.get("model_version")
    if not model_version or model_version == "unknown":
        model_version = evaluation.get("model_version") or "unknown"

    git_commit = provided.get("git_commit")
    if not git_commit or git_commit == "unknown":
        git_commit = evaluation.get("git_commit") or _resolve_git_commit()

    adapter_version = provided.get("adapter_version")
    if not adapter_version:
        adapter_info = evaluation.get("adapter")
        if isinstance(adapter_info, dict) and adapter_info.get("path"):
            adapter_version = str(adapter_info["path"])
        else:
            adapter_version = evaluation.get("adapter_version") or "none"

    dataset_version = (
        provided.get("dataset_version")
        or evaluation.get("dataset_version")
        or (expected or {}).get("dataset_version")
        or "unknown"
    )

    resolved = dict(provided)
    resolved.update(
        {
            "model_version": str(model_version),
            "adapter_version": str(adapter_version),
            "dataset_version": str(dataset_version),
            "git_commit": str(git_commit),
        }
    )
    if evaluation.get("collection_id") and "collection_id" not in resolved:
        resolved["collection_id"] = str(evaluation["collection_id"])
    return resolved


def build_quality_gate_artifact(
    evaluation: Dict[str, Any],
    thresholds: Optional[Dict[str, float]] = None,
    identifiers: Optional[Dict[str, str]] = None,
    expected: Optional[Dict[str, Any]] = None,
    tolerance: Optional[float] = None,
    tolerances: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Evaluate retrieval metrics against protected thresholds and expected tolerances."""
    expected_metrics = (expected or {}).get("metrics", {})
    expected_thresholds = (expected or {}).get("protected_thresholds", {})
    expected_tolerances = (expected or {}).get("tolerances", {})
    explicit_thresholds = thresholds or {}
    explicit_tolerances = tolerances or {}

    metric_names = list(DEFAULT_THRESHOLDS.keys())
    for extra in list(expected_thresholds.keys()) + list(explicit_thresholds.keys()):
        if extra not in metric_names:
            metric_names.append(extra)

    metrics = evaluation.get("metrics", {})
    violations = []
    observed_metrics: Dict[str, float] = {}
    configured_thresholds: Dict[str, float] = {}
    configured_tolerances: Dict[str, float] = {}

    for metric in metric_names:
        if metric in explicit_thresholds:
            base_threshold = float(explicit_thresholds[metric])
        elif metric in expected_thresholds:
            base_threshold = float(expected_thresholds[metric])
        elif expected_metrics:
            base_threshold = _metric_value(expected_metrics, metric)
        else:
            base_threshold = float(DEFAULT_THRESHOLDS[metric])

        if metric in explicit_tolerances:
            metric_tolerance = float(explicit_tolerances[metric])
        elif tolerance is not None:
            metric_tolerance = float(tolerance)
        elif metric in expected_tolerances:
            metric_tolerance = float(expected_tolerances[metric])
        else:
            metric_tolerance = 0.0

        if metric_tolerance < 0:
            raise ValueError(f"Tolerance for '{metric}' must be non-negative.")

        expected_lookup = _lookup_metric_value(expected_metrics, metric) if expected_metrics else None
        expected_value = expected_lookup if expected_lookup is not None else base_threshold
        if metric in explicit_thresholds or metric in expected_thresholds:
            min_allowed = max(base_threshold, expected_value - metric_tolerance)
        else:
            min_allowed = expected_value - metric_tolerance

        observed = _metric_value(metrics, metric)
        observed_metrics[metric] = observed
        configured_thresholds[metric] = min_allowed
        configured_tolerances[metric] = metric_tolerance

        if observed < min_allowed - 1e-12:
            violations.append(
                {
                    "metric": metric,
                    "observed": observed,
                    "expected": expected_value,
                    "threshold": min_allowed,
                    "tolerance": metric_tolerance,
                    "delta": observed - expected_value,
                }
            )

    resolved_identifiers = _resolve_identifiers(
        evaluation=evaluation,
        identifiers=identifiers,
        expected=expected,
    )

    return {
        "schema_version": "quality-gate-v1",
        "dataset_version": resolved_identifiers["dataset_version"],
        "identifiers": resolved_identifiers,
        "metrics": observed_metrics,
        "thresholds": configured_thresholds,
        "tolerances": configured_tolerances,
        "gate": {
            "passed": not violations,
            "violations": violations,
        },
        "evaluation": evaluation,
    }


def run_quality_gate(
    evaluation: Dict[str, Any],
    output_path: str | Path,
    thresholds: Optional[Dict[str, float]] = None,
    identifiers: Optional[Dict[str, str]] = None,
    expected: Optional[Dict[str, Any]] = None,
    tolerance: Optional[float] = None,
    tolerances: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Write the quality gate JSON artifact and raise QualityGateFailure on regression."""
    artifact = build_quality_gate_artifact(
        evaluation=evaluation,
        thresholds=thresholds,
        identifiers=identifiers,
        expected=expected,
        tolerance=tolerance,
        tolerances=tolerances,
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(artifact, handle, indent=2, sort_keys=True)
        handle.write("\n")

    if not artifact["gate"]["passed"]:
        raise QualityGateFailure(artifact)
    return artifact


def run_manifest_quality_gate(
    manifest_path: str | Path,
    output_path: str | Path,
    thresholds: Optional[Dict[str, float]] = None,
    identifiers: Optional[Dict[str, str]] = None,
    expected: Optional[Dict[str, Any]] = None,
    tolerance: Optional[float] = None,
    tolerances: Optional[Dict[str, float]] = None,
    evaluation_output_path: Optional[str | Path] = None,
    storage_dir: Optional[str | Path] = None,
    use_adapter: bool = True,
    embedder: Optional[Any] = None,
) -> Dict[str, Any]:
    """Evaluate a query manifest with an optional injected embedder and enforce the quality gate."""
    from service.evaluator import run_manifest_evaluation

    provided = dict(identifiers or {})
    evaluation = run_manifest_evaluation(
        manifest_path=manifest_path,
        output_path=evaluation_output_path,
        storage_dir=storage_dir,
        use_adapter=use_adapter,
        model_version=provided.get("model_version"),
        git_commit=provided.get("git_commit"),
        embedder=embedder,
    )
    return run_quality_gate(
        evaluation=evaluation,
        output_path=output_path,
        thresholds=thresholds,
        identifiers=provided or None,
        expected=expected,
        tolerance=tolerance,
        tolerances=tolerances,
    )


def _parse_key_value_floats(
    raw_items: List[str], parser: argparse.ArgumentParser, flag_name: str
) -> Dict[str, float]:
    parsed: Dict[str, float] = {}
    for raw in raw_items:
        metric, separator, value = raw.partition("=")
        if not separator or not metric:
            parser.error(f"Invalid {flag_name} '{raw}'; expected METRIC=VALUE.")
        try:
            parsed[metric] = float(value)
        except ValueError:
            parser.error(f"Invalid numeric value for {flag_name} '{raw}'.")
    return parsed


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run the retrieval metrics quality gate.")
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--manifest",
        help="Path to a query manifest JSON to evaluate with the deterministic retriever.",
    )
    source_group.add_argument(
        "--evaluation",
        help="Path to a pre-computed JSON evaluation payload.",
    )
    parser.add_argument(
        "--expected",
        default=None,
        help="Optional path to expected baseline metrics JSON for regression checks.",
    )
    parser.add_argument("--output", required=True, help="JSON artifact destination.")
    parser.add_argument(
        "--evaluation-output",
        default=None,
        help="Optional path to also write the raw evaluator JSON when using --manifest.",
    )
    parser.add_argument(
        "--storage-dir",
        default=None,
        help="Optional collection storage directory when evaluating a manifest.",
    )
    parser.add_argument(
        "--threshold",
        action="append",
        default=[],
        metavar="METRIC=VALUE",
        help="Override a protected metric minimum; may be repeated.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=None,
        help="Allowed downward regression tolerance from expected/threshold values.",
    )
    parser.add_argument(
        "--metric-tolerance",
        action="append",
        default=[],
        metavar="METRIC=VALUE",
        help="Per-metric regression tolerance override; may be repeated.",
    )
    parser.add_argument("--model-version", default=None)
    parser.add_argument("--adapter-version", default=None)
    parser.add_argument("--git-commit", default=None)
    args = parser.parse_args(argv)

    git_commit = args.git_commit or None
    model_version = args.model_version or None

    expected = None
    if args.expected:
        with Path(args.expected).open("r", encoding="utf-8") as handle:
            expected = json.load(handle)

    thresholds = _parse_key_value_floats(args.threshold, parser, "--threshold")
    tolerances = _parse_key_value_floats(args.metric_tolerance, parser, "--metric-tolerance")

    identifiers: Dict[str, str] = {}
    if model_version is not None:
        identifiers["model_version"] = model_version
    if git_commit is not None:
        identifiers["git_commit"] = git_commit
    if args.adapter_version is not None:
        identifiers["adapter_version"] = args.adapter_version

    try:
        if args.manifest:
            run_manifest_quality_gate(
                manifest_path=args.manifest,
                output_path=args.output,
                thresholds=thresholds or None,
                identifiers=identifiers or None,
                expected=expected,
                tolerance=args.tolerance,
                tolerances=tolerances or None,
                evaluation_output_path=args.evaluation_output,
                storage_dir=args.storage_dir,
            )
        else:
            with Path(args.evaluation).open("r", encoding="utf-8") as handle:
                evaluation = json.load(handle)
            run_quality_gate(
                evaluation=evaluation,
                output_path=args.output,
                thresholds=thresholds or None,
                identifiers=identifiers or None,
                expected=expected,
                tolerance=args.tolerance,
                tolerances=tolerances or None,
            )
    except QualityGateFailure as exc:
        violations = exc.artifact.get("gate", {}).get("violations", [])
        summary = ", ".join(
            f"{v['metric']}={v['observed']:.4f} (< {v['threshold']:.4f})"
            for v in violations
        )
        print(f"Quality gate failed: {summary}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
