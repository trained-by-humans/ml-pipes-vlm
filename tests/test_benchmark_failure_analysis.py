import json
from io import StringIO
from types import SimpleNamespace

from PIL import Image
import pytest
from pydantic_ai.messages import ModelResponse, TextPart

from benchmarks.src.evaluation import RecordingBackend, RecordingModel, ReplayBackend, evaluate
from benchmarks.src.failure_analysis import task_errors
from ml_pipes.vlm import PydanticAIBackend, TransformersModel
from ml_pipes.vlm._schemas import classification_spec


def test_error_export_keeps_recovered_and_terminal_attempts_separate(tmp_path):
    schema = classification_spec({"cat": "", "dog": ""}, multiple=False).schema
    calls = [
        {"index": 0, "response_schema": schema, "prediction": {"labels": ["cat"]},
         "generations": [{"raw_text": "broken"}, {"raw_text": '{"labels":["cat"]}'}]},
        {"index": 1, "response_schema": schema, "generations": [{"raw_text": ""}],
         "error": {"type": "InvalidModelResponseError"}},
    ]
    (tmp_path / "classify.jsonl").write_text("".join(json.dumps(call) + "\n" for call in calls))
    recovered, terminal = task_errors(tmp_path, "classify", {"model": "test"}, [{"sample_id": 42}])
    assert (recovered["sample_id"], recovered["attempt"], recovered["category"], recovered["source"]) == (
        42, 1, "syntax", "reconstructed")
    assert recovered["sample_status"] == "recovered"
    assert terminal["sample_status"] == "terminal_failure"
    assert terminal["category"] == "unknown_response_failure"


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


def test_recovered_sample_retains_wrong_label_after_replay(monkeypatch, tmp_path):
    datasets = pytest.importorskip("datasets")
    dataset = datasets.Dataset.from_dict({"image": [Image.new("RGB", (2, 2))], "label": [0]},
        features=datasets.Features({"image": datasets.Image(), "label": datasets.ClassLabel(names=["cat", "dog"])}))
    replies = iter(["broken", '{"labels":["dog"]}'])
    monkeypatch.setattr(TransformersModel, "_generate",
                        lambda *args: ModelResponse(parts=[TextPart(next(replies))]))
    weights = SimpleNamespace(config=SimpleNamespace(is_encoder_decoder=False), eval=lambda: None)
    model = RecordingModel(weights, None, model_name="test")
    journal = StringIO()
    backend = RecordingBackend(PydanticAIBackend(model, retries=1), journal, StringIO())
    live, replay = [], []
    original = evaluate("classify", backend, dataset, tmp_path, findings=live)
    call = json.loads(journal.getvalue())
    replayed = evaluate("classify", ReplayBackend([call]), dataset, tmp_path, findings=replay)
    assert call["attempted_requests"] == 2
    assert live == replay
    assert live[0]["checks"]["wrong_label"] == {"count": 1, "denominator": 1}
    assert original.results_dict == replayed.results_dict
