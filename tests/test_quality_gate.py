import json
from pathlib import Path

import pytest

from service.quality_gate import QualityGateFailure, build_quality_gate_artifact, main as quality_gate_main, run_quality_gate


def test_quality_gate_publishes_artifact_and_fails_on_protected_regression(tmp_path: Path):
    artifact_path = tmp_path / "artifacts" / "quality-gate.json"
    evaluation = {
        "dataset_version": "smoke-v1",
        "metrics": {
            "recall_at_1_by_modality": {"text": 0.5, "image": 1.0},
            "filter_correctness": 1.0,
            "test_pass_rate": 1.0,
        },
    }

    with pytest.raises(QualityGateFailure) as failure:
        run_quality_gate(
            evaluation=evaluation,
            output_path=artifact_path,
            thresholds={
                "text_recall_at_1": 1.0,
                "image_recall_at_1": 1.0,
                "filter_correctness": 1.0,
                "test_pass_rate": 1.0,
            },
            identifiers={
                "model_version": "clip-base-v1",
                "adapter_version": "adapter-v2",
                "git_commit": "abc123",
            },
        )

    assert failure.value.artifact["gate"]["passed"] is False
    assert failure.value.artifact["gate"]["violations"][0]["metric"] == "text_recall_at_1"
    assert failure.value.artifact["identifiers"]["git_commit"] == "abc123"
    assert json.loads(artifact_path.read_text()) == failure.value.artifact


def test_quality_gate_includes_all_required_identifiers_and_passes_when_metrics_meet_thresholds(
    tmp_path: Path,
):
    artifact_path = tmp_path / "artifacts" / "quality-gate.json"
    evaluation = {
        "dataset_version": "smoke-v1",
        "collection_id": "fixture_catalog",
        "model_version": "openai/clip-vit-base-patch32",
        "git_commit": "deadbeef",
        "metrics": {
            "recall_at_1_by_modality": {"text": 1.0, "image": 1.0},
            "filter_correctness": 1.0,
            "test_pass_rate": 1.0,
        },
    }

    artifact = run_quality_gate(
        evaluation=evaluation,
        output_path=artifact_path,
        identifiers={"adapter_version": "none"},
    )

    assert artifact["gate"]["passed"] is True
    assert artifact["gate"]["violations"] == []
    assert artifact["identifiers"] == {
        "model_version": "openai/clip-vit-base-patch32",
        "adapter_version": "none",
        "dataset_version": "smoke-v1",
        "git_commit": "deadbeef",
        "collection_id": "fixture_catalog",
    }
    assert json.loads(artifact_path.read_text()) == artifact


def test_quality_gate_checks_regression_against_expected_and_tolerance(tmp_path: Path):
    expected = json.loads(Path("ci/fixtures/fast-evaluation.json").read_text(encoding="utf-8"))

    within_tolerance = {
        "dataset_version": "smoke-v1",
        "metrics": {
            "recall_at_1_by_modality": {"text": 0.96, "image": 1.0},
            "filter_correctness": 1.0,
            "test_pass_rate": 1.0,
        },
    }
    artifact = run_quality_gate(
        evaluation=within_tolerance,
        output_path=tmp_path / "pass.json",
        expected=expected,
        tolerance=0.05,
    )
    assert artifact["gate"]["passed"] is True

    beyond_tolerance = {
        "dataset_version": "smoke-v1",
        "metrics": {
            "recall_at_1_by_modality": {"text": 0.90, "image": 1.0},
            "filter_correctness": 1.0,
            "test_pass_rate": 1.0,
        },
    }
    with pytest.raises(QualityGateFailure) as failure:
        run_quality_gate(
            evaluation=beyond_tolerance,
            output_path=tmp_path / "fail.json",
            expected=expected,
            tolerance=0.05,
        )

    violation = failure.value.artifact["gate"]["violations"][0]
    assert violation["metric"] == "text_recall_at_1"
    assert violation["expected"] == 1.0
    assert violation["tolerance"] == 0.05
    assert violation["observed"] == 0.90


def _install_deterministic_color_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np
    from core.engine import engine

    def _color_vector(color: str) -> np.ndarray:
        vec = np.zeros(512, dtype=np.float32)
        index = {"blue": 0, "red": 1, "green": 2}[color]
        vec[index] = 1.0
        return vec

    def fake_text_embedding(text: str):
        lowered = text.lower()
        for color in ("blue", "red", "green"):
            if color in lowered:
                return _color_vector(color)
        return np.zeros(512, dtype=np.float32)

    def fake_image_embedding(image):
        r, g, b = image.getpixel((0, 0))[:3]
        if b >= r and b >= g and b > 0:
            return _color_vector("blue")
        if r >= g and r >= b and r > 0:
            return _color_vector("red")
        if g >= r and g >= b and g > 0:
            return _color_vector("green")
        return np.zeros(512, dtype=np.float32)

    monkeypatch.setattr(engine, "initialize", lambda *args, **kwargs: None)
    monkeypatch.setattr(engine, "get_text_embedding", fake_text_embedding)
    monkeypatch.setattr(engine, "get_embedding", fake_image_embedding)


def test_quality_gate_cli_runs_manifest_and_fails_on_failing_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _install_deterministic_color_embeddings(monkeypatch)

    passing_output = tmp_path / "artifacts" / "passing-gate.json"
    exit_code = quality_gate_main(
        [
            "--manifest",
            "ci/fixtures/smoke-manifest.json",
            "--expected",
            "ci/fixtures/fast-evaluation.json",
            "--output",
            str(passing_output),
            "--adapter-version",
            "none",
            "--git-commit",
            "cafebabe",
        ]
    )
    assert exit_code == 0
    passing_artifact = json.loads(passing_output.read_text(encoding="utf-8"))
    assert passing_artifact["gate"]["passed"] is True
    assert passing_artifact["identifiers"]["dataset_version"] == "smoke-v1"
    assert passing_artifact["identifiers"]["adapter_version"] == "none"
    assert passing_artifact["identifiers"]["git_commit"] == "cafebabe"
    assert passing_artifact["metrics"] == {
        "image_recall_at_1": 1.0,
        "text_recall_at_1": 1.0,
        "filter_correctness": 1.0,
        "test_pass_rate": 1.0,
    }

    # Deliberately break a query in a copy of the smoke manifest
    broken_manifest = json.loads(Path("ci/fixtures/smoke-manifest.json").read_text(encoding="utf-8"))
    broken_manifest["items"][0]["image_path"] = str(Path("ci/fixtures/images/blue.png").resolve())
    broken_manifest["items"][1]["image_path"] = str(Path("ci/fixtures/images/red.png").resolve())
    broken_manifest["items"][2]["image_path"] = str(Path("ci/fixtures/images/green.png").resolve())
    for query in broken_manifest["queries"]:
        if "image_path" in query:
            query["image_path"] = str((Path("ci/fixtures") / query["image_path"]).resolve())
    broken_manifest["queries"][0]["relevant_items"] = ["red_fixture_001"]
    broken_manifest["queries"][0]["expected_outcome"] = {"top_item": "red_fixture_001", "empty": False}

    broken_manifest_path = tmp_path / "broken-manifest.json"
    broken_manifest_path.write_text(json.dumps(broken_manifest), encoding="utf-8")

    failing_output = tmp_path / "artifacts" / "failing-gate.json"
    failing_exit = quality_gate_main(
        [
            "--manifest",
            str(broken_manifest_path),
            "--expected",
            "ci/fixtures/fast-evaluation.json",
            "--output",
            str(failing_output),
            "--git-commit",
            "cafebabe",
        ]
    )
    assert failing_exit == 1
    failing_artifact = json.loads(failing_output.read_text(encoding="utf-8"))
    assert failing_artifact["gate"]["passed"] is False
    violated_metrics = {v["metric"] for v in failing_artifact["gate"]["violations"]}
    assert "text_recall_at_1" in violated_metrics
    assert "test_pass_rate" in violated_metrics


def test_ci_workflow_runs_fast_fixture_evaluator_and_separates_private_benchmark():
    workflow_text = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "fast-fixture:" in workflow_text
    assert "private-benchmark:" in workflow_text
    assert "RUN_PRIVATE_BENCHMARK" in workflow_text
    assert "service.quality_gate" in workflow_text
    assert "--manifest ci/fixtures/smoke-manifest.json" in workflow_text
    assert "--expected ci/fixtures/fast-evaluation.json" in workflow_text
    assert "actions/upload-artifact@v4" in workflow_text
    assert "artifacts/quality-gate.json" in workflow_text
