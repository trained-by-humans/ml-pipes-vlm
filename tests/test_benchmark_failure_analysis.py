import csv
import json
from types import SimpleNamespace

from PIL import Image
import pytest
from pydantic_ai.messages import ModelResponse, TextPart

from benchmarks.src.artifacts import digest, encoded, write_json
from benchmarks.src.evaluation import RecordingBackend, RecordingModel, evaluate
from benchmarks.src.failure_analysis import export_failure_tables, task_errors
from benchmarks.src.task_misses import prediction_checks, save_findings, summarize_misses
from benchmarks.src.task_registry import DATASETS
from ml_pipes.vlm import Classify, PydanticAIBackend, TransformersModel
from ml_pipes.vlm.validation._vqa import score_answer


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


@pytest.mark.parametrize("case,expected_id", [
    ("matching", "42"),
    ("missing_report", ""),
    ("replaced_manifest", ""),
    ("changed_manifest_contents", ""),
    ("reordered_samples", ""),
])
def test_error_export_requires_a_verified_sample_mapping(tmp_path, case, expected_id):
    runs = tmp_path / "runs"
    run = runs / "model"
    write_json(run / "config.json", {"model": "test", "tasks": ["classify"]})
    (run / "classify.jsonl").write_text('{"index":0,"attempted_requests":1,"error":{"type":"ResponseSyntaxError"}}\n')
    samples = [{"index": 0, "sample_id": 42}, {"index": 1, "sample_id": 43}]
    if case == "reordered_samples":
        samples.reverse()
    identity = {"features": {}, "samples": samples}
    fingerprint = digest(encoded(identity).encode())
    report = {"task": "classify", "model": "test", "dataset_fingerprint_sha256": fingerprint}
    reports = []
    if case != "missing_report":
        report_path = run / "classify.json"
        write_json(report_path, report)
        reports.append((report_path, report))
    if case in {"changed_manifest_contents", "replaced_manifest"}:
        samples[0]["sample_id"] = 91
        if case == "replaced_manifest":
            fingerprint = digest(encoded(identity).encode())
    write_json(run / "manifest.json", {"datasets": {"cifar10": {**identity, "fingerprint_sha256": fingerprint}}})

    export_failure_tables(runs, tmp_path, reports)
    with (tmp_path / "error.csv").open(newline="") as stream:
        error, = csv.DictReader(stream)
    assert (error["sample_index"], error["sample_id"], error["sample_status"]) == ("0", expected_id, "terminal_failure")


def test_task_miss_export_waits_for_recorded_findings(tmp_path):
    runs = tmp_path / "runs"
    run = runs / "model"
    write_json(run / "config.json", {"model": "test", "tasks": ["classify", "describe"]})
    identity = {"features": {}, "samples": [{"index": 0, "sample_id": 42}]}
    fingerprint = digest(encoded(identity).encode())
    write_json(run / "manifest.json", {"datasets": {"cifar10": {**identity, "fingerprint_sha256": fingerprint}}})
    (run / "classify.jsonl").write_text('{"index":0,"prediction":{"labels":["dog"]}}\n')
    reports = []
    for task in ("classify", "describe"):
        report = {"task": task, "model": "test", "metrics": {"samples": 1},
                  "dataset_fingerprint_sha256": fingerprint}
        report_path = run / f"{task}.json"
        write_json(report_path, report)
        reports.append((report_path, report))

    misses_path = tmp_path / "task-misses.csv"
    misses_path.write_text("stale export\n")
    export_failure_tables(runs, tmp_path, reports)
    assert not misses_path.exists()

    save_findings(run, "classify", [{"index": 0, "sample_id": 42, "accepted": True,
                                     "checks": {"wrong_label": {"count": 1, "denominator": 1}}}])
    export_failure_tables(runs, tmp_path, reports)
    with misses_path.open(newline="") as stream:
        row, = csv.DictReader(stream)
    assert (row["category"], row["coverage"], row["sample_id"], row["example"]) == (
        "wrong_label", "measured", "42", "model/classify.jsonl#L1",
    )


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


@pytest.mark.parametrize("partial_summary", [False, True])
def test_terminal_event_sets_sample_status_without_a_final_summary(tmp_path, partial_summary):
    events = [
        {"index": 0, "attempt": 1, "event": "error", "type": "ResponseConstraintError"},
        {"index": 0, "attempt": 2, "event": "error", "type": "ResponseSyntaxError",
         "violations": [{"code": "json_invalid", "path": [], "message": "EOF while parsing"}]},
        {"index": 0, "attempt": 2, "event": "error", "type": "InvalidModelResponseError", "terminal": True},
    ]
    (tmp_path / "classify.attempts.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    if partial_summary:
        (tmp_path / "classify.jsonl").write_text('{"index":0,"attempted_requests":2}\n')
    first, last = task_errors(tmp_path, "classify", {"model": "test"}, [])
    assert first["sample_status"] == last["sample_status"] == "terminal_failure"
    assert (last["attempt"], last["category"]) == (2, "syntax")
    assert json.loads(last["details"]) == events[1]["violations"]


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
        with pytest.raises(ValueError, match="Invalid .*review"):
            list(summarize_misses(tmp_path, detection_report))
        return
    after = {row["category"]: row for row in summarize_misses(tmp_path, detection_report)}
    assert after["hallucinated_object"]["coverage"] == "reviewed"
    assert (after["hallucinated_object"]["count"], after["hallucinated_object"]["denominator"]) == (1, 1)


@pytest.mark.parametrize("task,category,decisions,valid", [
    ("describe", "caption_factuality_miss", [(0, 0)], True),
    ("describe", "caption_factuality_miss", [(0, "another caption")], False),
    ("describe", "caption_factuality_miss", [(0, 0), (0, 1)], False),
    ("ground_box", "hallucinated_object", [(0, 0)], True),
    ("ground_box", "hallucinated_object", [(1, 0)], False),
    ("ground_box", "inconsistent_outcomes", [(0, 1)], True),
    ("ground_box", "inconsistent_outcomes", [(1, 0)], True),
    ("ground_box", "inconsistent_outcomes", [(0, 0)], False),
    ("ground_box", "inconsistent_outcomes", [(0, 2)], False),
    ("ground_box", "inconsistent_outcomes", [(0, 1), (1, 0)], False),
])
def test_review_must_identify_a_unique_saved_item(tmp_path, task, category, decisions, valid):
    if task == "describe":
        predictions = [{"description": "A cat sleeps."}]
    else:
        predictions = [
            {"status": "found", "box": {"x1": 0, "y1": 0, "x2": 1, "y2": 1}},
            {"status": "not_found", "box": None},
            {"status": "not_found", "box": None},
        ]
    samples, calls, findings = [], [], []
    for index, prediction in enumerate(predictions):
        sample = {"index": index, "sample_id": 42 + index, "image_rgb_sha256": "other" if index == 2 else "same",
                  "targets": {"text": f"expression {index}", "bbox": [0, 0, 2, 2]}}
        samples.append(sample)
        calls.append({"index": index, "prediction": prediction})
        checks = {} if task == "describe" else {"missed_object": {"count": int(index != 0), "denominator": 1}}
        findings.append({"index": index, "sample_id": sample["sample_id"], "accepted": True, "checks": checks})
    identity = {"features": {}, "samples": samples}
    fingerprint = digest(encoded(identity).encode())
    write_json(tmp_path / "manifest.json", {"datasets": {DATASETS[task]: {**identity, "fingerprint_sha256": fingerprint}}})
    (tmp_path / f"{task}.jsonl").write_text("".join(json.dumps(call) + "\n" for call in calls))
    save_findings(tmp_path, task, findings)
    report = {"task": task, "metrics": {"samples": len(samples)}, "dataset_fingerprint_sha256": fingerprint}
    reviews = [{"index": index, "subject": subject, "category": category, "confirmed": False, "note": "Dismissed"}
               for index, subject in decisions]
    (tmp_path / f"{task}.reviews.jsonl").write_text("".join(json.dumps(review) + "\n" for review in reviews))
    if not valid:
        with pytest.raises(ValueError, match="Invalid .*review"):
            list(summarize_misses(tmp_path, report))
        return
    row = next(row for row in summarize_misses(tmp_path, report) if row["category"] == category)
    assert (row["count"], row["denominator"], row["coverage"]) == (0, 1, "reviewed")


@pytest.mark.parametrize("answer,votes,expected", [
    ("Yes, the windows are large.", ["yes"] * 8 + ["Yes", "no"], 1),
    ("Yes the windows are large.", ["yes"] * 8 + ["Yes", "no"], 1),
    ("No—the window is closed.", ["no"] * 9 + ["yes"], 1),
    ("Nobody is there.", ["no"] * 9 + ["yes"], 0),
    ("Yes, the windows are large.", ["yes"] * 3 + ["no"] * 7, 0),
    ("Yes", ["yes"] * 9 + ["no"], 0),
])
def test_extra_vqa_text_uses_full_consensus_on_prefix(answer, votes, expected):
    score = score_answer(answer, votes)
    checks = prediction_checks(
        "answer", {"status": "answered", "answer": answer}, {"targets": {"answer_type": "yes/no", "answers": votes}},
        {}, "", threshold=None, scored={"answer": score},
    )
    assert checks["extra_answer_text"] == {"count": expected, "denominator": 1}
    assert checks["zero_agreement"]["count"] == int(score == 0)
    assert checks["full_agreement"]["count"] == int(score == 1)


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
