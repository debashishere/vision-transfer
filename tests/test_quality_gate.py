import json
from pathlib import Path

import pytest

from service.quality_gate import (
    QualityGateFailure,
    main as quality_gate_main,
    run_manifest_quality_gate,
    run_quality_gate,
)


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


def test_quality_gate_passes_within_baseline_tolerance(tmp_path: Path):
    expected = {
        "dataset_version": "smoke-v1",
        "metrics": {
            "recall_at_1_by_modality": {"text": 1.0, "image": 1.0},
            "filter_correctness": 1.0,
            "test_pass_rate": 1.0,
        },
    }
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


def test_quality_gate_fails_beyond_baseline_tolerance(tmp_path: Path):
    expected = {
        "dataset_version": "smoke-v1",
        "metrics": {
            "recall_at_1_by_modality": {"text": 1.0, "image": 1.0},
            "filter_correctness": 1.0,
            "test_pass_rate": 1.0,
        },
    }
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


def test_quality_gate_enforces_expected_protected_threshold_as_hard_floor_despite_tolerance(
    tmp_path: Path,
):
    expected = {
        "dataset_version": "smoke-v1",
        "metrics": {
            "recall_at_1_by_modality": {"text": 1.0, "image": 1.0},
            "filter_correctness": 1.0,
            "test_pass_rate": 1.0,
        },
        "protected_thresholds": {
            "text_recall_at_1": 0.98,
        },
    }
    evaluation = {
        "dataset_version": "smoke-v1",
        "metrics": {
            "recall_at_1_by_modality": {"text": 0.96, "image": 1.0},
            "filter_correctness": 1.0,
            "test_pass_rate": 1.0,
        },
    }

    with pytest.raises(QualityGateFailure) as failure:
        run_quality_gate(
            evaluation=evaluation,
            output_path=tmp_path / "floor-fail.json",
            expected=expected,
            tolerance=0.05,
        )

    violation = failure.value.artifact["gate"]["violations"][0]
    assert violation["metric"] == "text_recall_at_1"
    assert violation["threshold"] == 0.98


def test_quality_gate_resolves_git_commit_from_head_even_when_github_sha_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import subprocess

    expected_head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    monkeypatch.setenv("GITHUB_SHA", "env-fallback-sha")
    evaluation = {
        "dataset_version": "smoke-v1",
        "metrics": {
            "recall_at_1_by_modality": {"text": 1.0, "image": 1.0},
            "filter_correctness": 1.0,
            "test_pass_rate": 1.0,
        },
    }

    artifact = run_quality_gate(
        evaluation=evaluation,
        output_path=tmp_path / "gate.json",
    )

    assert artifact["identifiers"]["git_commit"] == expected_head


class _DeterministicColorEmbedder:
    model_name = "deterministic-color-test-v1"
    dimension = 512
    model = object()

    def initialize(self) -> None:
        return None

    def get_text_embedding(self, text: str):
        import numpy as np

        vec = np.zeros(512, dtype=np.float32)
        lowered = text.lower()
        for index, color in enumerate(("blue", "red", "green")):
            if color in lowered:
                vec[index] = 1.0
                return vec
        return vec

    def get_embedding(self, image):
        import numpy as np

        vec = np.zeros(512, dtype=np.float32)
        r, g, b = image.getpixel((0, 0))[:3]
        if b >= r and b >= g and b > 0:
            vec[0] = 1.0
        elif r >= g and r >= b and r > 0:
            vec[1] = 1.0
        elif g >= r and g >= b and g > 0:
            vec[2] = 1.0
        return vec


def test_run_manifest_quality_gate_evaluates_smoke_fixture_with_injected_embedder(tmp_path: Path):
    expected = json.loads(Path("ci/fixtures/fast-evaluation.json").read_text(encoding="utf-8"))
    artifact_path = tmp_path / "artifacts" / "quality-gate.json"
    eval_output_path = tmp_path / "artifacts" / "smoke-evaluation.json"

    artifact = run_manifest_quality_gate(
        manifest_path="ci/fixtures/smoke-manifest.json",
        output_path=artifact_path,
        evaluation_output_path=eval_output_path,
        expected=expected,
        identifiers={"adapter_version": "none", "git_commit": "cafebabe"},
        embedder=_DeterministicColorEmbedder(),
    )

    assert artifact["gate"]["passed"] is True
    assert artifact["identifiers"]["model_version"] == "deterministic-color-test-v1"
    assert artifact["identifiers"]["adapter_version"] == "none"
    assert artifact["identifiers"]["git_commit"] == "cafebabe"
    assert artifact["metrics"] == {
        "image_recall_at_1": 1.0,
        "text_recall_at_1": 1.0,
        "filter_correctness": 1.0,
        "test_pass_rate": 1.0,
    }
    assert eval_output_path.exists()


def test_run_manifest_quality_gate_fails_on_broken_fixture(tmp_path: Path):
    expected = json.loads(Path("ci/fixtures/fast-evaluation.json").read_text(encoding="utf-8"))
    broken_manifest = json.loads(Path("ci/fixtures/smoke-manifest.json").read_text(encoding="utf-8"))
    for item in broken_manifest["items"]:
        item["image_path"] = str((Path("ci/fixtures") / item["image_path"]).resolve())
    for query in broken_manifest["queries"]:
        if "image_path" in query:
            query["image_path"] = str((Path("ci/fixtures") / query["image_path"]).resolve())
    broken_manifest["queries"][0]["relevant_items"] = ["red_fixture_001"]
    broken_manifest["queries"][0]["expected_outcome"] = {"top_item": "red_fixture_001", "empty": False}

    broken_manifest_path = tmp_path / "broken-manifest.json"
    broken_manifest_path.write_text(json.dumps(broken_manifest), encoding="utf-8")
    failing_output = tmp_path / "artifacts" / "failing-gate.json"

    with pytest.raises(QualityGateFailure) as failure:
        run_manifest_quality_gate(
            manifest_path=broken_manifest_path,
            output_path=failing_output,
            expected=expected,
            identifiers={"git_commit": "cafebabe"},
            embedder=_DeterministicColorEmbedder(),
        )

    assert failure.value.artifact["gate"]["passed"] is False
    violated_metrics = {v["metric"] for v in failure.value.artifact["gate"]["violations"]}
    assert "text_recall_at_1" in violated_metrics
    assert "test_pass_rate" in violated_metrics
    assert json.loads(failing_output.read_text(encoding="utf-8")) == failure.value.artifact


def test_quality_gate_cli_subprocess_passes_on_valid_evaluation(tmp_path: Path):
    import subprocess
    import sys

    eval_path = tmp_path / "eval.json"
    output_path = tmp_path / "gate.json"
    eval_path.write_text(
        json.dumps(
            {
                "dataset_version": "smoke-v1",
                "model_version": "clip-v1",
                "metrics": {
                    "recall_at_1_by_modality": {"image": 1.0, "text": 1.0},
                    "filter_correctness": 1.0,
                    "test_pass_rate": 1.0,
                },
            }
        ),
        encoding="utf-8",
    )

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "service.quality_gate",
            "--evaluation",
            str(eval_path),
            "--expected",
            "ci/fixtures/fast-evaluation.json",
            "--output",
            str(output_path),
            "--adapter-version",
            "none",
            "--git-commit",
            "deadbeef",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0
    artifact = json.loads(output_path.read_text(encoding="utf-8"))
    assert artifact["gate"]["passed"] is True
    assert artifact["identifiers"]["git_commit"] == "deadbeef"


def test_quality_gate_cli_subprocess_exits_nonzero_and_reports_violations_to_stderr(
    tmp_path: Path,
):
    import subprocess
    import sys

    eval_path = tmp_path / "eval.json"
    output_path = tmp_path / "gate.json"
    eval_path.write_text(
        json.dumps(
            {
                "dataset_version": "smoke-v1",
                "model_version": "clip-v1",
                "metrics": {
                    "recall_at_1_by_modality": {"image": 1.0, "text": 0.5},
                    "filter_correctness": 1.0,
                    "test_pass_rate": 1.0,
                },
            }
        ),
        encoding="utf-8",
    )

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "service.quality_gate",
            "--evaluation",
            str(eval_path),
            "--expected",
            "ci/fixtures/fast-evaluation.json",
            "--output",
            str(output_path),
            "--git-commit",
            "deadbeef",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 1
    assert "text_recall_at_1" in completed.stderr
    assert json.loads(output_path.read_text(encoding="utf-8"))["gate"]["passed"] is False


def test_quality_gate_cli_applies_threshold_and_metric_tolerance_flags(tmp_path: Path):
    eval_path = tmp_path / "eval.json"
    expected_path = tmp_path / "expected.json"
    output_path = tmp_path / "gate.json"
    eval_path.write_text(
        json.dumps(
            {
                "dataset_version": "bench-v1",
                "metrics": {
                    "recall_at_1_by_modality": {"image": 1.0, "text": 0.92},
                    "filter_correctness": 1.0,
                    "test_pass_rate": 1.0,
                },
            }
        ),
        encoding="utf-8",
    )
    expected_path.write_text(
        json.dumps(
            {
                "dataset_version": "bench-v1",
                "metrics": {
                    "recall_at_1_by_modality": {"image": 1.0, "text": 0.95},
                    "filter_correctness": 1.0,
                    "test_pass_rate": 1.0,
                },
            }
        ),
        encoding="utf-8",
    )

    exit_code = quality_gate_main(
        [
            "--evaluation",
            str(eval_path),
            "--expected",
            str(expected_path),
            "--output",
            str(output_path),
            "--threshold",
            "text_recall_at_1=0.90",
            "--metric-tolerance",
            "text_recall_at_1=0.04",
            "--git-commit",
            "abc123",
        ]
    )

    assert exit_code == 0
    artifact = json.loads(output_path.read_text(encoding="utf-8"))
    assert artifact["thresholds"]["text_recall_at_1"] == pytest.approx(0.91)
    assert artifact["tolerances"]["text_recall_at_1"] == 0.04


def test_quality_gate_cli_rejects_malformed_threshold_flag(tmp_path: Path):
    eval_path = tmp_path / "eval.json"
    eval_path.write_text(json.dumps({"metrics": {}}), encoding="utf-8")

    with pytest.raises(SystemExit):
        quality_gate_main(
            [
                "--evaluation",
                str(eval_path),
                "--output",
                str(tmp_path / "gate.json"),
                "--threshold",
                "not_key_value",
            ]
        )


def test_quality_gate_rejects_negative_tolerance(tmp_path: Path):
    with pytest.raises(ValueError, match="non-negative"):
        run_quality_gate(
            evaluation={"metrics": {}},
            output_path=tmp_path / "gate.json",
            tolerance=-0.05,
        )


def test_ci_workflow_runs_fast_fixture_gate_and_separates_private_benchmark():
    import yaml

    workflow = yaml.safe_load(Path(".github/workflows/ci.yml").read_text(encoding="utf-8"))
    jobs = workflow["jobs"]

    assert "fast-fixture" in jobs
    assert "private-benchmark" in jobs
    assert "RUN_PRIVATE_BENCHMARK" in str(jobs["private-benchmark"].get("if", ""))

    fast_steps = jobs["fast-fixture"]["steps"]
    gate_step = next(
        (step for step in fast_steps if "service.quality_gate" in str(step.get("run", ""))),
        None,
    )
    assert gate_step is not None
    gate_cmd = gate_step["run"]
    assert "ci/fixtures/smoke-manifest.json" in gate_cmd
    assert "ci/fixtures/fast-evaluation.json" in gate_cmd
    assert Path("ci/fixtures/smoke-manifest.json").exists()
    assert Path("ci/fixtures/fast-evaluation.json").exists()

    upload_step = next(
        (
            step
            for step in fast_steps
            if str(step.get("uses", "")).startswith("actions/upload-artifact@")
        ),
        None,
    )
    assert upload_step is not None
    assert "artifacts/" in str(upload_step.get("with", {}).get("path", ""))
