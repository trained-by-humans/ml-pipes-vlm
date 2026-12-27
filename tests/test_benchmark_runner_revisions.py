"""Exercise run artifact writing with fake inference and no provider calls."""
import json
import sys
from types import SimpleNamespace

import datasets
from PIL import Image
import pytest

from benchmarks.src.artifacts import digest, encoded, sample_record, write_json
from ml_pipes import vlm


@pytest.mark.parametrize("backend", ["bedrock", "transformers"])
@pytest.mark.parametrize("task,dataset_name,revision", [("classify", "cifar10", 1), ("ground_box", "refcocog", 2)])
def test_runners_save_config_and_task_revisions_before_inference(
    tmp_path, monkeypatch, caplog, backend, task, dataset_name, revision,
):
    from benchmarks.src import generate_report, run_bedrock, run_transformers

    runner = run_bedrock if backend == "bedrock" else run_transformers
    rows = {"image": [Image.new("RGB", (2, 3), "red"), Image.new("RGB", (2, 3), "blue")], "label": [0, 1]}
    features = {"image": datasets.Image(), "label": datasets.ClassLabel(names=["cat", "dog"])}
    predictions = [{"labels": ["cat"]}, {"labels": ["cat"]}]
    if task == "ground_box":
        rows.update(text=["the cat", "the dog"], bbox=[[0., 0., 2., 3.], [0., 0., 2., 3.]])
        features.update(text=datasets.Value("string"), bbox=datasets.List(datasets.Value("float64"), length=4))
        box = {"x1": 0, "y1": 0, "x2": 1, "y2": 1}
        predictions = [{"status": "found", "box": box}, {"status": "not_found", "box": None}]
    dataset = datasets.Dataset.from_dict(rows, features=datasets.Features(features))
    identity = {"features": dataset.features.to_dict(),
                "samples": [sample_record(row, index) for index, row in enumerate(dataset)]}
    prepared, output = tmp_path / "prepared", tmp_path / "runs/test"
    dataset.save_to_disk(str(prepared / dataset_name))
    write_json(prepared / "manifest.json", {
        "samples_per_task": 2, "datasets": {dataset_name: {
            **identity, "fingerprint_sha256": digest(encoded(identity).encode()),
        }},
    })
    config = {"model": "test-model", "revision": 4,
              "max_new_tokens": 4096, "temperature": 0,
              "profile": "test", "region": "us-east-1", "sdk_total_max_attempts": 1,
              "seed": 42, "device": "cpu", "dtype": "float32", "checkpoint_revision": "hf-checkpoint"}
    config_path = tmp_path / "model-config.json"
    write_json(config_path, config)
    model = SimpleNamespace(generations=[], attempted_requests=0, settings={},
                            profile={"prompted_output_template": "test template"})
    checkpoint_requests = []

    class Backend:
        def __init__(self, model):
            self.model = model

        def __call__(self, request):
            assert (output / "setup_snapshots/model.json").is_file()
            assert (output / "setup_snapshots" / f"{task}.json").is_file()
            prediction = predictions[self.model.attempted_requests]
            model.attempted_requests += 1
            model.generations.append({
                "input_tokens": 10, "output_tokens": 5, "raw_text": json.dumps(prediction),
                "cache_read_tokens": 0, "cache_write_tokens": 0,
                "output_reasoning_tokens": 0, "unmeasured_requests": 0,
                "estimated_cost_usd": "0.001", "estimated_cost_source": "offline test",
            })
            return vlm.ModelResponse((prediction,))

    monkeypatch.setattr(vlm, "PydanticAIBackend", lambda model, **kwargs: Backend(model))
    monkeypatch.setattr(runner.metadata, "distributions", lambda: [])
    if backend == "bedrock":
        import boto3

        control = SimpleNamespace(get_foundation_model=lambda **kwargs: {"modelDetails": {
            "inputModalities": ["IMAGE"], "inferenceTypesSupported": ["ON_DEMAND"],
        }})
        runtime = SimpleNamespace(meta=SimpleNamespace(endpoint_url="https://bedrock.example"))
        monkeypatch.setattr(boto3, "Session", lambda **kwargs: SimpleNamespace(
            client=lambda service, **options: control if service == "bedrock" else runtime,
        ))
        monkeypatch.setattr(runner, "build_model", lambda *args: model)
    else:
        mps = SimpleNamespace(is_available=lambda: False)
        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
            backends=SimpleNamespace(mps=mps), get_num_threads=lambda: 1, float32="float32",
        ))
        weights = SimpleNamespace(
            config=SimpleNamespace(to_dict=lambda: {}), generation_config=SimpleNamespace(to_dict=lambda: {}),
            dtype="float32", device="cpu",
        )
        weights.to = lambda device: weights
        processor = SimpleNamespace(image_processor=SimpleNamespace(to_dict=lambda: {}), chat_template="test")

        def from_pretrained(value):
            def load(*args, **kwargs):
                checkpoint_requests.append(kwargs["revision"])
                return value
            return load

        monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
            set_seed=lambda seed: None,
            AutoProcessor=SimpleNamespace(from_pretrained=from_pretrained(processor)),
            AutoModelForImageTextToText=SimpleNamespace(from_pretrained=from_pretrained(weights)),
        ))
        monkeypatch.setattr(runner, "RecordingModel", lambda *args, **kwargs: model)

    def invalid_review(*args, **kwargs):
        raise ValueError("Invalid review in another run")

    monkeypatch.setattr(generate_report, "export_failure_tables", invalid_review)
    assert runner.main(["--config", str(config_path), "--prepared", str(prepared),
                        "--output", str(output), "--tasks", task, "--samples-per-task", "2"]) == 0
    assert "Could not refresh failure analysis exports (Invalid review in another run)" in caplog.text
    assert (output / "completed.json").is_file()
    assert (output.parent.parent / "reports/metrics.csv").is_file()
    with pytest.raises(ValueError, match="Invalid review in another run"):
        generate_report.generate_report(output.parent)
    findings = json.loads((output / f"{task}.failure-analysis.json").read_text())["samples"]
    category = "wrong_label" if task == "classify" else "missed_object"
    assert [row["checks"][category]["count"] for row in findings] == [0, 1]
    assert json.loads((output / "setup_snapshots/model.json").read_text()) == config
    assert json.loads((output / "config.json").read_text()) == {
        **config, "tasks": [task], "samples_per_task": 2,
    }
    assert not (output / "task-specs").exists()
    assert not (output / "setup_snapshots/task-specs").exists()
    task_spec = json.loads((output / "setup_snapshots" / f"{task}.json").read_text())
    report = json.loads((output / f"{task}.json").read_text())
    assert report["task_spec_revision"] == task_spec["revision"] == revision
    if task == "ground_box":
        assert task_spec["single_target"] is True
        if backend == "transformers":
            assert report["task_settings"] == {"geometry": "box", "single_target": True}
        journal = (output / "ground_box.jsonl").read_text().splitlines()
        assert all("Return found with one box when uniquely resolved" in json.loads(line)["instruction"] for line in journal)
        assert report["prediction_counts"] == {"zero": 1, "one": 1, "many": 0}
        assert report["metrics"]["mean_iou"] == .5
        assert "status_counts" not in report
    assert report["model_config_revision"] == 4
    assert report["revision"] == ("hf-checkpoint" if backend == "transformers" else None)
    if backend == "transformers":
        assert checkpoint_requests == ["hf-checkpoint", "hf-checkpoint"]
    assert model.attempted_requests == 2
    assert (output / "completed.json").is_file()
