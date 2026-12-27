import json
from types import SimpleNamespace

from PIL import Image
import pytest
from pydantic_ai.messages import ModelResponse, TextPart

from benchmarks.src.artifacts import digest, encoded, write_json
from benchmarks.src.evaluation import RecordingBackend, RecordingModel, evaluate
from benchmarks.src.failure_analysis import task_errors
from benchmarks.src.task_misses import save_findings, summarize_misses
from ml_pipes.vlm import Classify, PydanticAIBackend, TransformersModel


def test_historical_export_only_includes_recorded_errors(tmp_path):
    calls = [
        {"index": 0, "prediction": {"labels": ["cat"]},
         "generations": [{"raw_text": "broken"}, {"raw_text": '{"labels":["cat"]}'}]},
        {"index": 1, "generations": [{"raw_text": "broken"}],
         "error": {"type": "InvalidModelResponseError"}},
        {"index": 2, "generations": [{"raw_text": "also broken", "finish_reason": "length",
                                      "provider_details": {"finish_reason": "max_tokens"}}],
         "error": {"type": "ResponseSyntaxError"}},
    ]
    (tmp_path / "classify.jsonl").write_text("".join(json.dumps(call) + "\n" for call in calls))
    errors = list(task_errors(tmp_path, "classify", {"model": "test"}, []))
    assert [(row["sample_index"], row["sample_id"], row["category"]) for row in errors] == [
        (1, None, "unknown_response_failure"), (2, None, "syntax"),
    ]
    assert all(row["sample_status"] == "terminal_failure" and row["source"] == "recorded" for row in errors)
    assert errors[1]["generation_signals"] == "output_limit_stop"


def test_error_export_preserves_provider_stop_reason_on_interrupted_run(tmp_path):
    events = [
        {"index": 0, "attempt": 1, "event": "started"},
        {"index": 0, "attempt": 1, "event": "response", "provider_response": {
            "stopReason": "max_tokens", "usage": {"outputTokens": 8}}},
        {"index": 0, "attempt": 1, "event": "error", "type": "ResponseSyntaxError",
         "violations": [{"code": "json_invalid", "path": [], "message": "EOF while parsing"}]},
    ]
    (tmp_path / "classify.attempts.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events) + '{')
    error, = task_errors(tmp_path, "classify", {"model": "test", "max_new_tokens": 8}, [])
    assert error["sample_status"] == "interrupted"
    assert error["response"].endswith("classify.attempts.jsonl#L2")
    assert error["generation_signals"] == "at_output_cap,output_limit_stop,incomplete_output"


@pytest.mark.parametrize("tokens,eos,message,signals", [
    (8, False, "EOF while parsing", "at_output_cap,incomplete_output"),
    (8, False, "expected value", "at_output_cap"),
    (8, True, "EOF while parsing", "at_output_cap,end_of_sequence"),
    (8, None, "EOF while parsing", "at_output_cap"),
    (7, False, "EOF while parsing", ""),
])
def test_incomplete_local_output_requires_cap_without_eos_and_json_eof(tmp_path, tokens, eos, message, signals):
    events = [
        {"index": 0, "attempt": 1, "event": "tokens", "output_tokens": tokens,
         "effective_limit": 8, "eos_at_end": eos},
        {"index": 0, "attempt": 1, "event": "error", "type": "ResponseSyntaxError",
         "violations": [{"code": "json_invalid", "path": [], "message": message}]},
    ]
    (tmp_path / "classify.attempts.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    error, = task_errors(tmp_path, "classify", {"model": "test"}, [])
    assert error["generation_signals"] == signals


def test_empty_response_followed_by_interrupted_retry_is_exported(monkeypatch, tmp_path):
    def generate(*args):
        if model.attempted_requests == 1:
            return ModelResponse(parts=[TextPart("")])
        raise KeyboardInterrupt

    monkeypatch.setattr(TransformersModel, "_generate", generate)
    weights = SimpleNamespace(config=SimpleNamespace(is_encoder_decoder=False), eval=lambda: None)
    model = RecordingModel(weights, None, model_name="test")
    with ((tmp_path / "classify.jsonl").open("w") as journal,
          (tmp_path / "classify.attempts.jsonl").open("w") as attempts):
        backend = RecordingBackend(PydanticAIBackend(model, retries=1), journal, attempts)
        with pytest.raises(KeyboardInterrupt):
            Classify(backend, ["cat", "dog"])(Image.new("RGB", (2, 2)))
    error, = task_errors(tmp_path, "classify", {"model": "test"}, [{"sample_id": 42}])
    assert (error["sample_id"], error["attempt"], error["category"], error["sample_status"]) == (
        42, 1, "empty_response", "interrupted",
    )


def test_recovered_sample_retains_wrong_label(monkeypatch, tmp_path):
    datasets = pytest.importorskip("datasets")
    dataset = datasets.Dataset.from_dict({"image": [Image.new("RGB", (2, 2))], "label": [0]},
        features=datasets.Features({"image": datasets.Image(), "label": datasets.ClassLabel(names=["cat", "dog"])}))
    replies = iter(["broken", '{"labels":["dog"]}'])
    monkeypatch.setattr(TransformersModel, "_generate",
                        lambda *args: ModelResponse(parts=[TextPart(next(replies))]))
    weights = SimpleNamespace(config=SimpleNamespace(is_encoder_decoder=False), eval=lambda: None)
    model = RecordingModel(weights, None, model_name="test")
    findings = []
    with ((tmp_path / "classify.jsonl").open("w") as journal,
          (tmp_path / "classify.attempts.jsonl").open("w") as attempts):
        backend = RecordingBackend(PydanticAIBackend(model, retries=1), journal, attempts)
        evaluate("classify", backend, dataset, tmp_path, findings=findings)
    error, = task_errors(tmp_path, "classify", {"model": "test"}, [])
    assert (error["attempt"], error["category"], error["sample_status"]) == (1, "syntax", "recovered")
    assert findings[0]["checks"]["wrong_label"] == {"count": 1, "denominator": 1}


@pytest.fixture
def detection_report(tmp_path):
    manifest = {"features": {"objects": {"category": {"feature": {"names": ["cat"]}}}}, "samples": [
        {"index": 0, "sample_id": 17, "image_size": [10, 10], "targets": {"objects": {"bbox": [], "category": []}}}
    ]}
    fingerprint = digest(encoded(manifest).encode())
    write_json(tmp_path / "manifest.json", {"datasets": {"coco128": {**manifest, "fingerprint_sha256": fingerprint}}})
    call = {"index": 0, "prediction": {"detections": [{
        "label": "cat", "box": {"x1": 0, "y1": 0, "x2": 1, "y2": 1}}]}}
    (tmp_path / "detect.jsonl").write_text(json.dumps(call) + "\n")
    return {"task": "detect", "metrics": {"samples": 1, "failures": 0}, "dataset_fingerprint_sha256": fingerprint}


@pytest.mark.parametrize("subject", [0, 99, -1, False, 0.0, "0"])
def test_unmatched_box_is_only_a_candidate_until_reviewed(tmp_path, detection_report, subject):
    before = {row["category"]: row for row in summarize_misses(tmp_path, detection_report)}
    assert before["no_close_annotation"]["coverage"] == "unavailable"
    save_findings(tmp_path, "detect", [{"index": 0, "sample_id": 17, "accepted": True, "checks": {
        "no_close_annotation": {"count": 1, "denominator": 1, "subjects": [0]},
    }}])
    before = {row["category"]: row for row in summarize_misses(tmp_path, detection_report)}
    assert before["no_close_annotation"]["coverage"] == "candidate"
    assert before["no_close_annotation"]["count"] == 1
    assert before["hallucinated_object"]["count"] is None
    review = {"index": 0, "category": "hallucinated_object", "subject": subject, "confirmed": True,
              "note": "The box covers an empty floor."}
    (tmp_path / "detect.reviews.jsonl").write_text(json.dumps(review) + "\n")
    if type(subject) is not int or subject != 0:
        with pytest.raises(ValueError, match="Invalid or duplicate review"):
            list(summarize_misses(tmp_path, detection_report))
        return
    after = {row["category"]: row for row in summarize_misses(tmp_path, detection_report)}
    assert after["hallucinated_object"]["coverage"] == "reviewed"
    assert (after["hallucinated_object"]["count"], after["hallucinated_object"]["denominator"]) == (1, 1)


def test_post_backend_validation_error_uses_final_task_outcome(tmp_path):
    journal = tmp_path / "classify.jsonl"
    journal.write_text(json.dumps({"index": 0, "prediction": {"labels": ["cat"]}, "generations": [
        {"raw_text": '{"labels":["cat"]}'}]}) + "\n")
    write_json(tmp_path / "classify.failure-analysis.json", {
        "journal_sha256": digest(journal.read_bytes()),
        "samples": [{"index": 0, "error": {"type": "ResponseConstraintError"}}],
    })
    error, = task_errors(tmp_path, "classify", {"model": "test"}, [])
    assert error["sample_status"] == "terminal_failure"
    assert error["category"] == "constraint"
    assert error["response"].endswith("classify.jsonl#L1")
