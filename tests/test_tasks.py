from __future__ import annotations

import json
import warnings
from copy import deepcopy
from dataclasses import is_dataclass, replace
from decimal import Decimal
from pathlib import Path
from typing import Union

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, RootModel
import pytest


from pydantic_ai import models
from pydantic_ai.messages import BinaryContent, ModelResponse as AIResponse, TextPart, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.usage import RequestUsage

from ml_pipes.core import Operator, Pipeline
from ml_pipes.standard import Gather, Map, Scatter
from ml_pipes.vision import ImagePayload
from ml_pipes.validation import PipelineValidationError
from ml_pipes.vlm import (
    Answer, AnswerPrediction, Attributes, AttributesPrediction, BoxInstance,
    ClassificationPrediction, Classify, ClassifyMultiLabel, Describe, DescriptionPrediction,
    Detect, DetectionPrediction, Ground, GroundingPrediction,
    InvalidModelResponseError, ModelExecutionError, ModelRequest, ModelResponse, PointInstance,
    PydanticAIBackend, ResponseConstraintError, ResponseSchemaError, ResponseSyntaxError, TaskOutput, Usage,
)
from ml_pipes.vlm._images import ImageInput
from ml_pipes.vlm._schemas import _spec
from ml_pipes.vlm.ops import AttributeChoices, LabelChoices


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", False)


@pytest.fixture
def image():
    return ImagePayload(np.zeros((100, 200, 3), dtype=np.uint8))


def backend_for(*responses, retries=0, output_mode="prompted"):
    calls = []

    def respond(messages, info):
        calls.append((list(messages), info))
        value = responses[min(len(calls) - 1, len(responses) - 1)]
        if isinstance(value, Exception):
            raise value
        if isinstance(value, AIResponse):
            return value
        if info.output_tools:
            return AIResponse(parts=[
                ToolCallPart(info.output_tools[0].name, value, tool_call_id="prediction")
            ])
        text = value if isinstance(value, str) else json.dumps(value)
        return AIResponse(parts=[TextPart(text)])

    model = FunctionModel(
        respond,
        profile=ModelProfile(supports_tools=True, supports_json_schema_output=True),
    )
    return PydanticAIBackend(model, retries=retries, output_mode=output_mode), calls


@pytest.mark.parametrize(("task", "payload", "result_type"), [
    (lambda b: Classify(b, ["cat"]), {"labels": ["cat"]}, ClassificationPrediction),
    (lambda b: ClassifyMultiLabel(b, ["cat"]), {"labels": []}, ClassificationPrediction),
    (lambda b: Detect(b, ["cat"]), {"detections": [{"label": "cat", "box": {
        "x1": .1, "y1": .2, "x2": .6, "y2": .8,
    }}]}, DetectionPrediction),
    (lambda b: Ground(b, "cat", geometry="point"), {"points": [{"x": .25, "y": .5}]}, GroundingPrediction),
    (lambda b: Ground(b, "cat", geometry="point", single_target=True), {"status": "not_found", "point": None}, GroundingPrediction),
    (lambda b: Attributes(b, {"color": ["red"]}), {"attributes": {"color": "red"}}, AttributesPrediction),
    (Describe, {"description": "A cat."}, DescriptionPrediction),
    (lambda b: Answer(b, "What is it?"), {"status": "answered", "answer": "cat"}, AnswerPrediction),
])
def test_multi_image_tasks_match_single_results_and_contracts(image, task, payload, result_type):
    other = ImagePayload(np.zeros((24, 32, 3), dtype=np.uint8))
    backend, calls = backend_for(
        payload, payload, {"results": [{"image_id": "im02", **payload}, {"image_id": "im01", **payload}]},
        payload,
    )
    operator = task(backend)
    pipeline = Pipeline([operator])
    assert pipeline.validate(strict=True).output_type == TaskOutput[result_type]
    assert pipeline.validate(pipeline_input_type=list[ImagePayload], strict=True).output_type == TaskOutput[list[result_type]]
    expected = [pipeline(image).result, pipeline(other).result]
    grouped = pipeline([image, other])
    assert isinstance(grouped, TaskOutput)
    predictions, usage = grouped
    assert predictions == expected
    assert predictions is grouped.result and usage is grouped.usage
    assert usage.requests == 1
    singleton = pipeline([image])
    assert singleton.result == expected[:1]
    assert singleton.usage.requests == 1
    assert [part.content for part in calls[3][0][0].parts] == [part.content for part in calls[0][0][0].parts]
    parts = [part.content for message in calls[2][0] for part in message.parts if isinstance(part, UserPromptPart)]
    assert len(parts) == 1
    instruction, first_id, first_image, second_id, second_image = parts[0]
    assert 'Set "image_id" to the ID shown immediately before the corresponding image.' in instruction
    assert f'Include the task fields ({", ".join(payload)}) alongside "image_id".' in instruction
    assert (first_id, second_id) == ("Image im01:", "Image im02:")
    assert isinstance(first_image, BinaryContent) and isinstance(second_image, BinaryContent)
    assert first_image.data != second_image.data


@pytest.mark.parametrize(("task", "settings", "instruction", "payload"), [
    (Ground, "left cup", 'Target: "left cup"', {"boxes": []}),
    (Answer, "Is it red?", 'Question: "Is it red?"', {"status": "unanswerable", "answer": None}),
    (Classify, ["clean"], 'Allowed labels and descriptions: {"clean": ""}', {"labels": ["clean"]}),
    (Detect, ["cup"], 'Allowed labels and descriptions: {"cup": ""}', {"detections": []}),
    (Attributes, {"color": ["red"]}, 'Attribute choices and descriptions: {"color": {"red": ""}}', {"attributes": {"color": "red"}}),
])
def test_multi_image_override_is_shared(image, task, settings, instruction, payload):
    backend, calls = backend_for({"results": [{"image_id": "im01", **payload}, {"image_id": "im02", **payload}]})
    operator = task(backend, context="Focus on the table.")
    assert len(operator(([image, image], settings)).result) == 2
    prompt = next(part.content for message in calls[0][0] for part in message.parts if isinstance(part, UserPromptPart))
    assert prompt[0].count(instruction) == 1
    assert prompt[0].count("Focus on the table.") == 1
    with pytest.raises(ValueError):
        operator([(image, settings), (image, settings)])
    assert len(calls) == 1


def test_batch_pipeline_composes_with_typed_producer_and_consumer(image):
    @Operator
    class Duplicate:
        def __call__(self, value: ImagePayload) -> list[ImagePayload]:
            return [value, value]

    def unwrap(output: TaskOutput[list[ClassificationPrediction]]) -> list[ClassificationPrediction]:
        return output.result

    def label(prediction: ClassificationPrediction) -> str:
        return prediction.labels[0]

    backend, _ = backend_for({"results": [
        {"image_id": "im02", "labels": ["dirty"]}, {"image_id": "im01", "labels": ["clean"]},
    ]})
    task = Classify(backend, ["clean", "dirty"])
    pipeline = Pipeline([Duplicate(), task, Map(unwrap), Scatter(max_concurrency=1), Map(label), Gather()])
    assert pipeline.validate(strict=True).output_type == list[str]
    assert pipeline(image) == ["clean", "dirty"]
    assert Pipeline([task]).validate(pipeline_input_type=tuple[list[ImagePayload], list[str]], strict=True).output_type == TaskOutput[list[ClassificationPrediction]]
    with pytest.raises(PipelineValidationError):
        Pipeline([task, Map(unwrap)]).validate(pipeline_input_type=ImagePayload, strict=True)
    with pytest.raises(PipelineValidationError):
        Pipeline([task]).validate(pipeline_input_type=list[int], strict=True)


@pytest.mark.parametrize("input_form", ["images", "override", "either"])
def test_pipeline_accepts_union_of_single_and_grouped_images(image, input_form):
    def select_images(images: list[ImagePayload]) -> ImagePayload | list[ImagePayload]:
        return images[0] if len(images) == 1 else images

    def with_labels(images: list[ImagePayload]) -> tuple[Union[ImagePayload, list[ImagePayload]], list[str]]:
        return select_images(images), ["cup"]

    def with_optional_labels(images: list[ImagePayload]) -> ImagePayload | tuple[list[ImagePayload], list[str]]:
        return images[0] if len(images) == 1 else (images, ["cup"])

    def backend(request):
        return ModelResponse(tuple({"labels": ["cup"]} for _ in request.images))

    select = {"images": select_images, "override": with_labels, "either": with_optional_labels}[input_form]
    task = Classify(backend, labels=None if input_form == "override" else ["cup"])
    pipeline = Pipeline([select, task])
    contract = pipeline.validate(pipeline_input_type=list[ImagePayload], strict=True)
    assert contract.output_type == TaskOutput[ClassificationPrediction] | TaskOutput[list[ClassificationPrediction]]
    prediction = ClassificationPrediction(("cup",))
    assert pipeline([image]).result == prediction
    assert pipeline([image, image]).result == [prediction, prediction]


@pytest.mark.parametrize("invalid_branch", [list[int], tuple[ImagePayload, ImagePayload]])
def test_pipeline_rejects_unsupported_union_members(invalid_branch):
    backend, _ = backend_for({})
    pipeline = Pipeline([Classify(backend, ["cup"])])
    input_type = ImagePayload | list[ImagePayload] | invalid_branch
    with pytest.raises(PipelineValidationError, match="contract mismatch"):
        pipeline.validate(pipeline_input_type=input_type, strict=True)


@pytest.mark.parametrize(("records", "error"), [
    ([{"image_id": "im01", "labels": ["clean"]}], ResponseSchemaError),
    ([{"image_id": "im01", "labels": ["clean"]}] * 2, ResponseConstraintError),
    ([{"image_id": "bad", "labels": ["clean"]}], ResponseConstraintError),
    ([{"labels": ["clean"]}], ResponseSchemaError),
    ([{"image_id": "im01", "labels": ["bad"]}], ResponseConstraintError),
])
def test_multi_image_rejects_invalid_records(image, records, error):
    backend, _ = backend_for({"results": records})
    with pytest.raises(error) as caught:
        Classify(backend, ["clean"])([image, image])
    assert caught.value.usage.requests == 1


@pytest.mark.parametrize("output_mode", ["prompted", "native", "tool"])
def test_multi_image_uses_configured_output_mode(image, output_mode):
    backend, calls = backend_for({"results": [
        {"image_id": "im01", "labels": ["clean"]}, {"image_id": "im02", "labels": ["clean"]},
    ]}, output_mode=output_mode)
    assert Classify(backend, ["clean"])([image, image]).result[0].labels == ("clean",)
    assert len(calls) == 1


def test_multi_image_correction_and_terminal_usage(image):
    # One pilot reply contained a complete JSON object followed by a fenced copy.
    raw = '{"results":[{"image_id":"im01","labels":["clean"]},{"image_id":"im02","labels":["clean"]}]}'
    invalid = AIResponse(parts=[TextPart(f"{raw}\n\n```json\n{raw}\n```")],
                         usage=RequestUsage(input_tokens=10, output_tokens=8), provider_details={"cost": 0.001})
    valid = AIResponse(parts=[TextPart(raw)], usage=RequestUsage(input_tokens=12, output_tokens=4),
                       provider_details={"cost": 0.002})
    backend, calls = backend_for(invalid, valid, retries=1)
    batch = Classify(backend, ["clean"])([image, image])
    assert batch.usage == Usage(input_tokens=22, output_tokens=12, requests=2, reported_cost=Decimal("0.003"))
    assert calls[1][0][0].parts == calls[0][0][0].parts
    with pytest.raises(ResponseSyntaxError) as caught:
        Classify(backend_for(invalid)[0], ["clean"])([image, image])
    assert caught.value.usage == Usage(input_tokens=10, output_tokens=8, requests=1, reported_cost=Decimal("0.001"))


def test_custom_backends_can_accept_or_reject_multiple_images(image):
    other = ImagePayload(np.zeros((20, 32, 3), dtype=np.uint8))

    class SingleImageBackend:
        def __call__(self, request):
            if len(request.images) != 1:
                raise ValueError("This backend supports one image per request")
            return ModelResponse(({"labels": ["clean"]},))

    class MultiImageBackend:
        def __call__(self, request):
            assert request.images[0] is image and request.images[1] is other
            assert request.prediction_spec.schema["required"] == ["labels"]
            assert "image_id" not in request.instruction
            return ModelResponse(({"labels": ["clean"]}, {"labels": ["dirty"]}))

    task = Classify(SingleImageBackend(), ["clean"])
    assert task(image).result.labels == ("clean",)
    assert task([image]).result == [ClassificationPrediction(("clean",))]
    with pytest.raises(ValueError, match="supports one image"):
        task([image, other])
    with pytest.raises(ValueError, match="at least one image"):
        task([])
    batch = Classify(MultiImageBackend(), ["clean", "dirty"])([image, other])
    assert [item.labels for item in batch.result] == [("clean",), ("dirty",)]


@pytest.mark.parametrize(("predictions", "error"), [
    (None, ResponseSchemaError),
    ((), ResponseSchemaError),
    (({"labels": ["unknown"]},), ResponseConstraintError),
    ((None,), ResponseSchemaError),
])
def test_task_checks_ordered_backend_predictions(image, predictions, error):
    class Backend:
        def __call__(self, request):
            return ModelResponse(predictions, usage=Usage(input_tokens=20, requests=1))

    with pytest.raises(error) as caught:
        Classify(Backend(), ["clean"])([image])
    assert caught.value.usage == Usage(input_tokens=20, requests=1)


def test_pydantic_backend_returns_one_response_in_input_order(image):
    backend, _ = backend_for({"labels": ["clean"]}, {"results": [
        {"image_id": "im02", "labels": ["dirty"]}, {"image_id": "im01", "labels": ["clean"]},
    ]})
    spec = Classify(backend, ["clean", "dirty"])._spec
    single = backend(ModelRequest((image,), "Classify the image.", spec))
    grouped = backend(ModelRequest((image, image), "Classify each image.", spec))
    assert isinstance(single, ModelResponse) and isinstance(grouped, ModelResponse)
    assert single.predictions == ({"labels": ["clean"]},)
    assert grouped.predictions == ({"labels": ["clean"]}, {"labels": ["dirty"]})
    assert single.usage.requests == grouped.usage.requests == 1


def test_pydantic_backend_groups_schema_without_required_fields(image):
    class Prediction(BaseModel):
        description: str | None = None

    backend, _ = backend_for({"results": [
        {"image_id": "im02", "description": "A cup."}, {"image_id": "im01"},
    ]})
    spec = _spec(Prediction)
    assert "required" not in spec.schema
    response = backend(ModelRequest((image, image), "Describe each image.", spec))
    assert response.predictions == ({"description": None}, {"description": "A cup."})


def test_pydantic_backend_preserves_dictionary_predictions_in_grouped_requests(image):
    spec = _spec(RootModel[dict[str, str]])
    backend, calls = backend_for(
        {"color": "blue"},
        {"results": [{"image_id": "im02", "material": "wood"}, {"image_id": "im01", "color": "blue"}]},
        {"results": [{"image_id": "im01", "color": 3}, {"image_id": "im02", "material": "wood"}]},
        output_mode="tool",
    )
    single = backend(ModelRequest((image,), "Read image metadata.", spec))
    request = ModelRequest((image, image), "Read metadata for each image.", spec)
    grouped = backend(request)

    assert single.predictions == ({"color": "blue"},)
    assert grouped.predictions == ({"color": "blue"}, {"material": "wood"})
    messages, info = calls[1]
    schema = info.output_tools[0].parameters_json_schema
    row_schema = schema["properties"]["results"]["items"]
    assert row_schema["required"] == ["image_id"]
    assert row_schema["additionalProperties"] == {"type": "string"}
    prompt = next(part.content for message in messages for part in message.parts if isinstance(part, UserPromptPart))
    assert 'Set "image_id" to the ID shown immediately before the corresponding image.' in prompt[0]
    assert 'Include the task fields alongside "image_id".' in prompt[0]

    with pytest.raises(ResponseSchemaError, match="color"):
        backend(request)


def test_pydantic_backend_rejects_unsupported_grouped_schema_keywords(image):
    backend, calls = backend_for({})
    spec = Describe(backend)._spec
    spec = replace(spec, schema={**spec.schema, "patternProperties": {"^attr_": {"type": "string"}}})
    with pytest.raises(ValueError, match="Unsupported keywords in grouped prediction schema: patternProperties"):
        backend(ModelRequest((image, image), "Describe each image.", spec))
    assert not calls


def test_pydantic_backend_reserves_image_id_only_for_grouped_predictions(image):
    class Prediction(BaseModel):
        image_id: str

    backend, calls = backend_for({"image_id": "catalog-123"})
    spec = _spec(Prediction)
    single = backend(ModelRequest((image,), "Read the catalog ID.", spec))
    assert single.predictions == ({"image_id": "catalog-123"},)
    with pytest.raises(ValueError, match="image_id.*reserved"):
        backend(ModelRequest((image, image), "Read each catalog ID.", spec))
    assert len(calls) == 1


@pytest.mark.parametrize("input_kind", ["str", "path", "array", "pil"])
@pytest.mark.parametrize(("make_task", "payload"), [
    (lambda b: Classify(b, ["clean"]), {"labels": ["clean"]}),
    (lambda b: ClassifyMultiLabel(b, ["clean"]), {"labels": ["clean"]}),
    (lambda b: Detect(b, ["window"]), {"detections": [
        {"label": "window", "box": {"x1": 0.1, "y1": 0.2, "x2": 0.6, "y2": 0.8}},
    ]}),
    (lambda b: Ground(b, "window"), {
        "boxes": [{"x1": 0.1, "y1": 0.2, "x2": 0.6, "y2": 0.8}],
    }),
    (lambda b: Ground(b, "window", geometry="point"), {
        "points": [{"x": 0.25, "y": 0.5}],
    }),
    (lambda b: Attributes(b, {"color": ["red"]}), {"attributes": {"color": "red"}}),
    (lambda b: Describe(b), {"description": "A red chair."}),
    (lambda b: Answer(b, "What color is the chair?"), {"status": "answered", "answer": "red"}),
])
def test_tasks_accept_image_paths_arrays_and_pil(tmp_path, image, input_kind, make_task, payload):
    path = tmp_path / "image.png"
    assert cv2.imwrite(str(path), image.array)
    backend, _ = backend_for(payload)
    task = make_task(backend)
    expected = task(image)

    value, input_type = {
        "str": (str(path), str), "path": (path, Path),
        "array": (image.array[..., ::-1], np.ndarray[tuple[int, int, int], np.dtype[np.uint8]]),
        "pil": (Image.fromarray(image.array[..., ::-1]), Image.Image),
    }[input_kind]
    assert task(value) == expected
    pipeline = Pipeline([task])
    pipeline.validate(pipeline_input_type=input_type, strict=True)
    assert pipeline(value) == expected


@pytest.mark.parametrize("path_type", [str, Path])
@pytest.mark.parametrize("configured", [False, True])
@pytest.mark.parametrize("kind", ["classify", "detect", "ground", "attributes", "answer"])
def test_paths_work_with_per_call_settings(tmp_path, image, path_type, configured, kind):
    path = tmp_path / "image.png"
    assert cv2.imwrite(str(path), image.array)
    if kind in {"classify", "detect"}:
        payload = {"labels": ["window"]} if kind == "classify" else {"detections": []}
        backend, _ = backend_for(payload)
        task_type = Classify if kind == "classify" else Detect
        task = task_type(backend, ["old label"] if configured else None)
        settings = {"window": "A visible window"}
        input_type = tuple[path_type, dict[str, str]]
    elif kind == "ground":
        backend, _ = backend_for({
            "boxes": [{"x1": 0, "y1": 0, "x2": 0.5, "y2": 1}],
        })
        task = Ground(backend, "old target" if configured else None)
        settings = "the window"
        input_type = tuple[path_type, str]
    elif kind == "attributes":
        backend, _ = backend_for({"attributes": {"color": "red"}})
        task = Attributes(backend, {"material": ["wood"]} if configured else None)
        settings = {"color": ["red"]}
        input_type = tuple[path_type, dict[str, list[str]]]
    else:
        backend, _ = backend_for({"status": "answered", "answer": "red"})
        task = Answer(backend, "Old question?" if configured else None)
        settings = "What color is the chair?"
        input_type = tuple[path_type, str]
    expected = task((image, settings))

    assert task((path_type(path), settings)) == expected
    pipeline = Pipeline([task])
    pipeline.validate(pipeline_input_type=input_type, strict=True)
    assert pipeline((path_type(path), settings)) == expected


@pytest.mark.parametrize(("contents", "error"), [
    (None, FileNotFoundError),
    (b"not an image", ValueError),
    (b"", ValueError),
])
def test_invalid_image_files_fail_before_inference(tmp_path, contents, error):
    path = tmp_path / "image.png"
    if contents is not None:
        path.write_bytes(contents)
    backend, calls = backend_for({"labels": ["clean"]})

    with pytest.raises(error, match=str(path)):
        Classify(backend, ["clean"])(path)
    assert calls == []


def test_public_exports():
    import ml_pipes.vlm as vlm

    expected = {
        "Classify", "ClassifyMultiLabel", "Detect", "Ground", "Attributes", "Describe", "Answer",
        "PydanticAIBackend", "TransformersModel", "BoxInstance", "PointInstance", "ClassificationPrediction",
        "DetectionPrediction", "GroundingPrediction", "AttributesPrediction", "DescriptionPrediction", "AnswerPrediction",
        "ModelBackend", "ModelRequest", "ModelResponse", "PredictionSpec", "TaskOutput", "Usage",
        "InvalidModelResponseError", "ResponseSyntaxError", "ResponseSchemaError",
        "ResponseConstraintError", "ModelExecutionError",
    }
    assert set(vlm.__all__) == expected
    assert all(getattr(vlm, name) is not None for name in expected)


def test_classification_context_descriptions_and_scores(image):
    backend, calls = backend_for({"labels": ["dirty"]})
    op = Classify(
        backend,
        {"clean": "No visible residue", "dirty": "Visible dirt"},
        context="Assess the visible windows.",
    )
    result = op(image).result
    assert result == ClassificationPrediction(("dirty",))
    assert result.scores is None
    from pydantic_ai.messages import BinaryContent, UserPromptPart
    content = [
        part.content for message in calls[0][0] for part in message.parts
        if isinstance(part, UserPromptPart)
    ][0]
    assert "visible windows" in content[0]
    assert "No visible residue" in content[0]
    assert isinstance(content[1], BinaryContent)
    assert content[1].media_type == "image/png"
    schema_text = json.dumps(op._spec.schema)
    assert '"enum": ["clean", "dirty"]' in schema_text


@pytest.mark.parametrize("task_type", [Classify, Detect])
@pytest.mark.parametrize("configured", [False, True])
def test_label_overrides_preserve_defaults_and_context(image, task_type, configured):
    requests = []

    def backend(request):
        requests.append(request)
        if task_type is Classify:
            return ModelResponse(({"labels": ["new" if len(requests) == 1 else "old"]},))
        return ModelResponse(({"detections": []},))

    task = task_type(backend, {"old": "Old description"} if configured else None, context="The subject.")
    spec, instruction = task._spec, task._instruction
    task((image, {"new": "New description"}))
    assert "New description" in requests[0].instruction
    assert "Old description" not in requests[0].instruction
    assert "The subject." in requests[0].instruction
    assert "old" not in json.dumps(requests[0].prediction_spec.schema)
    assert task.labels == ({"old": "Old description"} if configured else None)
    assert task._spec is spec and task._instruction == instruction
    if configured:
        task(image)
        assert requests[1].prediction_spec is spec
        assert "Old description" in requests[1].instruction
    else:
        with pytest.raises(ValueError, match="requires labels"):
            task(image)
        assert len(requests) == 1


@pytest.mark.parametrize("task_type", [Classify, Detect])
@pytest.mark.parametrize("labels", [None, [], {}, ["new", "new"], "new", {"new": 1}])
def test_invalid_label_overrides_fail_before_inference(image, task_type, labels):
    backend, calls = backend_for({})
    task = task_type(backend, ["old"])
    with pytest.raises(ValueError):
        task((image, labels))
    assert task.labels == {"old": ""}
    assert not calls


@pytest.mark.parametrize("task_type", [Classify, Detect])
@pytest.mark.parametrize("length", [0, 1, 3])
def test_label_tasks_reject_malformed_tuples_before_inference(image, task_type, length):
    backend, calls = backend_for({})
    with pytest.raises(ValueError, match="image, labels"):
        task_type(backend)(tuple([image] * length))
    assert not calls


@pytest.mark.parametrize("task_type,result_type", [(Classify, ClassificationPrediction), (Detect, DetectionPrediction)])
@pytest.mark.parametrize("configured", [False, True])
def test_label_task_pipeline_contracts(task_type, result_type, configured):
    backend, _ = backend_for({})
    pipeline = Pipeline([task_type(backend, ["old"] if configured else None)])
    contract = pipeline.validate(strict=True)
    expected = ImageInput | tuple[ImageInput, LabelChoices] if configured else tuple[ImageInput, LabelChoices]
    assert contract.input_type == expected
    assert contract.output_type == TaskOutput[result_type]
    pipeline.validate(pipeline_input_type=tuple[ImagePayload, list[str]], strict=True)
    with pytest.raises(PipelineValidationError):
        pipeline.validate(pipeline_input_type=tuple[ImagePayload, int], strict=True)
    if not configured:
        with pytest.raises(PipelineValidationError):
            pipeline.validate(pipeline_input_type=ImagePayload, strict=True)


@pytest.mark.parametrize("labels", [[], ["clean", "dirty"], ["absent"], ["clean", "clean"]])
def test_single_label_requires_exactly_one_allowed_label(image, labels):
    backend, calls = backend_for({"labels": labels})
    with pytest.raises(InvalidModelResponseError):
        Classify(backend, ["clean", "dirty"])(image)
    assert len(calls) == 1


@pytest.mark.parametrize("labels", [[], ["scratched"], ["scratched", "stained"]])
def test_multi_label_accepts_independent_selections(image, labels):
    backend, _ = backend_for({"labels": labels})
    result = ClassifyMultiLabel(backend, ["scratched", "stained"])(image).result
    assert result.labels == tuple(labels)


@pytest.mark.parametrize("labels", [["scratched", "scratched"], ["unknown"]])
def test_multi_label_rejects_duplicates_and_unknown_labels(image, labels):
    backend, _ = backend_for({"labels": labels})
    with pytest.raises(InvalidModelResponseError):
        ClassifyMultiLabel(backend, ["scratched", "stained"])(image)


def test_detect_overlapping_instances_and_pixel_conversion(image):
    first = {"x1": 0.102, "y1": 0.2, "x2": 0.6, "y2": 0.8}
    second = {"x1": 0.2, "y1": 0.3, "x2": 0.8, "y2": 0.9}
    third = {"x1": 0.3, "y1": 0.4, "x2": 0.9, "y2": 1.0}
    backend, _ = backend_for({"detections": [
        {"label": "window", "box": first},
        {"label": "door", "box": second},
        {"label": "window", "box": third},
    ]})
    result = Detect(backend, ["window", "door"])(image).result
    assert result.image_size == (200, 100)
    assert result.labels == ("window", "door", "window")
    np.testing.assert_array_equal(result.boxes, [[20.4, 20, 120, 80], [40, 30, 160, 90], [60, 40, 180, 100]])
    assert result.instances == (
        BoxInstance(result.boxes[0], "window"), BoxInstance(result.boxes[1], "door"),
        BoxInstance(result.boxes[2], "window"),
    )


def test_empty_detection_is_valid(image):
    backend, _ = backend_for({"detections": []})
    result = Detect(backend, ["window"])(image).result
    assert result == DetectionPrediction((), (), (200, 100))
    assert result.boxes.shape == (0, 4)
    assert result.instances == ()


def test_coordinate_results_own_writable_arrays_with_independent_views():
    boxes = np.array([[20.4, 20, 120, 80]])
    points = np.array([[20.4, 30]])
    labels = ["window"]
    detection = DetectionPrediction(boxes, labels, (200, 100))
    box_grounding = GroundingPrediction(boxes, (200, 100))
    grounding = GroundingPrediction((), (200, 100), geometry="point", points=points)
    boxes[:] = 0
    points[:] = 0
    labels[0] = "door"

    assert detection == DetectionPrediction([[20.4, 20, 120, 80]], ["window"], (200, 100))
    assert box_grounding == GroundingPrediction([[20.4, 20, 120, 80]], (200, 100))
    assert grounding == GroundingPrediction((), (200, 100), geometry="point", points=[[20.4, 30]])
    for result, array_name, row_name in (
        (detection, "boxes", "box"), (box_grounding, "boxes", "box"), (grounding, "points", "point"),
    ):
        array = getattr(result, array_name)
        instance = result.instances[0]
        row = getattr(instance, row_name)
        assert np.shares_memory(array, row)
        assert array.dtype == row.dtype == np.float64
        row[0] = 30
        assert array[0, 0] == 30
        array[0, 1] = 40
        assert row[1] == 40

        shape, row_shape = array.shape, row.shape
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            array.shape = (-1,)
            row.shape = (1, -1)
        assert getattr(result, array_name).shape == shape
        assert getattr(instance, row_name).shape == row_shape
        np.testing.assert_array_equal(getattr(result.instances[0], row_name), array)

        for copied in (deepcopy(result), replace(result)):
            assert copied == result
            getattr(copied, array_name)[0, 0] = 12
            assert getattr(result, array_name)[0, 0] == 30


@pytest.mark.parametrize(("constructor", "field", "width"), [
    (BoxInstance, "box", 4),
    (PointInstance, "point", 2),
])
def test_coordinate_instances_normalize_standalone_rows(constructor, field, width):
    integer_row = np.arange(width)
    read_only_row = np.arange(width, dtype=np.float64)
    read_only_row.flags.writeable = False
    for values in (integer_row, read_only_row, integer_row.tolist()):
        instance = constructor(values)
        row = getattr(instance, field)
        assert row.dtype == np.float64
        np.testing.assert_array_equal(row, values)
        row[0] = 0.5
        assert getattr(instance, field)[0] == 0.5
        assert values[0] == 0

    with pytest.raises(ValueError, match=rf"{field} must have shape \({width},\)"):
        constructor(np.zeros((1, width)))
    with pytest.raises(ValueError, match=rf"{field} must have shape \({width},\)"):
        constructor(np.zeros(width + 1))


def test_coordinate_result_constructors_reject_bad_shapes_and_label_counts():
    with pytest.raises(ValueError, match=r"boxes must have shape \(N, 4\)"):
        DetectionPrediction([20, 20, 120, 80], ["window"], (200, 100))
    with pytest.raises(ValueError, match="exactly one label"):
        DetectionPrediction([[20, 20, 120, 80]], ["window", "door"], (200, 100))
    with pytest.raises(ValueError, match=r"points must have shape \(N, 2\)"):
        GroundingPrediction((), (200, 100), geometry="point", points=np.empty((0, 4)))


@pytest.mark.parametrize("box", [
    {"x1": -0.1, "y1": 0, "x2": 1, "y2": 1},
    {"x1": 0, "y1": 0, "x2": 1000, "y2": 1000},
    {"x1": 0.8, "y1": 0, "x2": 0.2, "y2": 1},
    {"x1": 0, "y1": 0.5, "x2": 1, "y2": 0.5},
    {"x1": 0, "y1": 0, "x2": float("inf"), "y2": 1},
    {"x1": float("nan"), "y1": 0, "x2": 1, "y2": 1},
])
def test_invalid_boxes_are_rejected_without_repair(image, box):
    backend, _ = backend_for({"detections": [{"label": "window", "box": box}]})
    with pytest.raises(InvalidModelResponseError):
        Detect(backend, ["window"])(image)


def test_detection_rejects_unrequested_class(image):
    backend, _ = backend_for({"detections": [{
        "label": "door", "box": {"x1": 0, "y1": 0, "x2": 1, "y2": 1},
    }]})
    with pytest.raises(InvalidModelResponseError):
        Detect(backend, ["window"])(image)


@pytest.mark.parametrize("count", [0, 1, 2])
def test_ground_returns_matching_boxes_in_pixels(image, count):
    backend, _ = backend_for({
        "boxes": [
            {"x1": 0.1, "y1": 0.2, "x2": 0.6, "y2": 0.8},
            {"x1": 0.2, "y1": 0.3, "x2": 0.8, "y2": 0.9},
        ][:count],
    })
    result = Ground(backend, "the red window")(image).result
    expected = np.array([[20, 20, 120, 80], [40, 30, 160, 90]])[:count]
    np.testing.assert_array_equal(result.boxes, expected)
    assert result.image_size == (200, 100)
    assert result.points.shape == (0, 2)
    assert result.instances == tuple(BoxInstance(row) for row in expected)


@pytest.mark.parametrize("default", [None, "the left window"])
def test_ground_call_targets_do_not_change_configuration(image, default):
    requests = []

    def backend(request):
        requests.append(request)
        if 'Target: "the upper window"' in request.instruction:
            return ModelResponse(({"status": "found", "box": []},))
        return ModelResponse(({
            "status": "found", "box": {"x1": 0, "y1": 0, "x2": 0.5, "y2": 1},
        },))

    task = Ground(backend, default, context="Resolve a whole window.", single_target=True)
    instruction = task._instruction
    targets = ["the right window", "the upper window", "the middle window"]
    np.testing.assert_array_equal(task((image, targets[0])).result.boxes, [[0, 0, 100, 100]])
    with pytest.raises(ResponseSchemaError):
        task((image, targets[1]))
    np.testing.assert_array_equal(task((image, targets[2])).result.boxes, [[0, 0, 100, 100]])
    if default is not None:
        task(image=image)
        targets.append(default)
    else:
        with pytest.raises(ValueError, match="requires a target"):
            task(image)

    assert task.target == default
    assert task._instruction == instruction
    assert len(requests) == len(targets)
    for request, target in zip(requests, targets):
        assert request.images[0] is image
        assert "Return found with one box when uniquely resolved" in request.instruction
        assert "Target: " + json.dumps(target) + "\nContext:" in request.instruction
        assert request.instruction.count("Target: ") == 1
        assert "Resolve a whole window." in request.instruction


@pytest.mark.parametrize("target", ["", " ", 42])
def test_ground_invalid_call_target_fails_before_inference(image, target):
    backend, calls = backend_for({"boxes": []})
    task = Ground(backend, "the window")
    with pytest.raises(ValueError, match="target"):
        task((image, target))
    assert calls == []


@pytest.mark.parametrize("target", ["", " ", 42])
def test_ground_invalid_constructor_target_fails_before_inference(target):
    backend, calls = backend_for({"boxes": []})
    with pytest.raises(ValueError, match="target"):
        Ground(backend, target)
    assert calls == []


@pytest.mark.parametrize("single_target", [None, 1, "false"])
def test_ground_rejects_nonboolean_single_target(single_target):
    backend, calls = backend_for({"boxes": []})
    with pytest.raises(ValueError, match="single_target must be a boolean"):
        Ground(backend, "the window", single_target=single_target)
    assert calls == []


def test_ground_tuple_requires_an_explicit_string_target(image):
    backend, calls = backend_for({"boxes": []})
    assert Ground(backend, "the cat")(image=image).result.boxes.shape == (0, 4)
    with pytest.raises(ValueError, match="requires a target"):
        Ground(backend)((image, None))
    with pytest.raises(ValueError, match="requires a target"):
        Ground(backend, "the cat")((image, None))
    assert len(calls) == 1


def test_ground_default_target_in_pipeline(image):
    backend, _ = backend_for({"boxes": []})
    pipeline = Pipeline([Ground(backend, "the cat")])
    contract = pipeline.validate(strict=True)
    assert contract.input_type == ImageInput | tuple[ImageInput, str]
    assert contract.output_type == TaskOutput[GroundingPrediction]
    assert pipeline(image).result.boxes.shape == (0, 4)
    assert pipeline.validate(pipeline_input_type=ImagePayload, strict=True).input_type is ImagePayload
    with pytest.raises(PipelineValidationError):
        pipeline.validate(pipeline_input_type=tuple[ImagePayload, int], strict=True)


@pytest.mark.parametrize("default", [None, "the left window"])
def test_ground_dynamic_target_in_pipeline(image, default):
    backend, calls = backend_for({"boxes": []})

    def supply_target(image: ImagePayload) -> tuple[ImagePayload, str]:
        return image, "the right window"

    pipeline = Pipeline([supply_target, Ground(backend, default)])
    contract = pipeline.validate(strict=True)
    assert contract.input_type is ImagePayload
    assert contract.output_type == TaskOutput[GroundingPrediction]
    assert pipeline(image).result == GroundingPrediction((), (200, 100))
    assert len(calls) == 1


def test_ground_without_default_requires_target_in_pipeline(image):
    backend, calls = backend_for({"boxes": []})
    pipeline = Pipeline([Ground(backend)])
    contract = pipeline.validate(strict=True)
    assert contract.input_type == tuple[ImageInput, str]
    assert contract.output_type == TaskOutput[GroundingPrediction]
    assert pipeline((image, "the window")).result == GroundingPrediction((), (200, 100))
    with pytest.raises(PipelineValidationError):
        pipeline.validate(pipeline_input_type=ImagePayload, strict=True)
    with pytest.raises(PipelineValidationError):
        pipeline.validate(pipeline_input_type=tuple[ImagePayload, None], strict=True)
    assert len(calls) == 1


@pytest.mark.parametrize("data", [
    {},
    {"boxes": None},
    {"boxes": {"x1": 0, "y1": 0, "x2": 1, "y2": 1}},
    {"points": []},
    {"boxes": [], "points": []},
    {"box": None},
])
def test_ground_box_schema_requires_only_a_box_array(image, data):
    backend, _ = backend_for(data)
    with pytest.raises(ResponseSchemaError):
        Ground(backend, "window")(image)


@pytest.mark.parametrize(("data", "error"), [
    ({}, ResponseSchemaError),
    ({"box": None}, ResponseSchemaError),
    ({"status": "found", "box": [{"x1": 0, "y1": 0, "x2": 1, "y2": 1}]}, ResponseSchemaError),
    ({"status": "found", "box": None}, ResponseConstraintError),
    ({"status": "ambiguous", "box": {"x1": 0, "y1": 0, "x2": 1, "y2": 1}}, ResponseConstraintError),
])
def test_single_target_ground_requires_a_box_consistent_with_status(image, data, error):
    backend, _ = backend_for(data)
    with pytest.raises(error):
        Ground(backend, "window", single_target=True)(image)


@pytest.mark.parametrize("geometry", ["box", "point"])
@pytest.mark.parametrize("status", ["not_found", "ambiguous"])
def test_single_target_ground_returns_empty_collections_without_a_unique_match(image, geometry, status):
    backend, _ = backend_for({"status": status, geometry: None})
    assert Ground(backend, "the window", geometry=geometry, single_target=True)(image).result == GroundingPrediction(
        (), (200, 100), geometry=geometry,
    )


def test_attributes_require_exact_choices_and_support_arbitrary_names(image):
    values = {"window color": "blue", "model_config": "healthy"}
    backend, _ = backend_for({"attributes": values})
    result = Attributes(backend, {
        "window color": ["blue", "red"],
        "model_config": {"healthy": "Undamaged", "damaged": "Visible damage"},
    }, context="Assess the window.")(image).result
    assert result == AttributesPrediction(values)


@pytest.mark.parametrize("values", [
    {"color": "blue"},
    {"color": "green", "condition": "healthy"},
    {"color": "blue", "condition": "healthy", "extra": "value"},
])
def test_attributes_reject_missing_extra_or_invalid_values(image, values):
    backend, _ = backend_for({"attributes": values})
    with pytest.raises(InvalidModelResponseError):
        Attributes(backend, {
            "color": ["blue", "red"], "condition": ["healthy", "damaged"],
        })(image)


def test_describe_preserves_wording_and_context(image):
    requests = []
    description = "  A blue chair.\nThe label reads ‘椅子’.  "

    def backend(request):
        requests.append(request)
        return ModelResponse(({"description": description},))

    task = Describe(backend, context="Describe the chair and any visible text.")
    assert task(image).result == DescriptionPrediction(description)
    assert requests[0].images[0] is image
    assert "Context: Describe the chair and any visible text." in requests[0].instruction


@pytest.mark.parametrize("data", [
    {}, {"description": ""}, {"description": " \n\t"},
    {"description": None}, {"description": 42}, {"description": ["chair"]},
    {"description": "A chair.", "extra": "unexpected"},
])
def test_describe_validates_custom_backend_responses(image, data):
    with pytest.raises(InvalidModelResponseError):
        Describe(lambda request: ModelResponse((data,)))(image)


@pytest.mark.parametrize("answer", ["no", "zero", "0", "wood", "椅子", "  A blue chair.\n  "])
def test_answer_preserves_answer_text_including_negative_answers(image, answer):
    backend, _ = backend_for({"status": "answered", "answer": answer})
    assert Answer(backend, "What is visible?")(image).result == AnswerPrediction("answered", answer)


def test_answer_unanswerable_is_a_valid_result(image):
    backend, calls = backend_for({"status": "unanswerable", "answer": None}, retries=1)
    assert Answer(backend, "What does the unreadable label say?")(image).result == AnswerPrediction("unanswerable", None)
    assert len(calls) == 1


@pytest.mark.parametrize("data", [
    {}, {"status": "answered"}, {"answer": "wood"},
    {"status": "answered", "answer": None},
    {"status": "answered", "answer": ""},
    {"status": "answered", "answer": " \n\t"},
    {"status": "answered", "answer": 0},
    {"status": "answered", "answer": False},
    {"status": "answered", "answer": ["wood"]},
    {"status": "unanswerable", "answer": "unknown"},
    {"status": "ambiguous", "answer": None},
    {"status": "answered", "answer": "wood", "extra": "unexpected"},
])
def test_answer_validates_status_and_text_from_custom_backends(image, data):
    with pytest.raises(InvalidModelResponseError):
        Answer(lambda request: ModelResponse((data,)), "What material is the chair?")(image)


@pytest.mark.parametrize("default", [None, "What material is the chair?"])
def test_answer_call_questions_do_not_change_configuration(image, default):
    requests = []

    def backend(request):
        requests.append(request)
        return ModelResponse(({"status": "answered", "answer": "wood"},))

    task = Answer(backend, default, context="Assess the chair.")
    instruction = task._instruction
    questions = ["What color is the chair?", "What is resting on the chair?"]
    for question in questions:
        assert task((image, question)).result == AnswerPrediction("answered", "wood")
    if default is not None:
        task(image=image)
        questions.append(default)
    else:
        with pytest.raises(ValueError, match="requires a question"):
            task(image)

    assert task.question == default
    assert task.context == "Assess the chair."
    assert task._instruction == instruction
    assert len(requests) == len(questions)
    for request, question in zip(requests, questions, strict=True):
        assert request.images[0] is image
        assert "Question: " + json.dumps(question) + "\nContext:" in request.instruction
        assert request.instruction.count("Question: ") == 1
        assert "Assess the chair." in request.instruction


@pytest.mark.parametrize("question", ["", " \n\t", 42, True, []])
def test_invalid_constructor_questions_fail_before_inference(question):
    backend, calls = backend_for({"status": "answered", "answer": "wood"})
    with pytest.raises(ValueError, match="question"):
        Answer(backend, question)
    assert calls == []


@pytest.mark.parametrize("default", [None, "What material is the chair?"])
@pytest.mark.parametrize("question", [None, "", " \n\t", 42, True, []])
def test_invalid_question_overrides_fail_before_loading_the_image(default, question):
    backend, calls = backend_for({"status": "answered", "answer": "wood"})
    task = Answer(backend, default)
    with pytest.raises(ValueError, match="question"):
        task(("missing-image.png", question))
    assert task.question == default
    assert calls == []


@pytest.mark.parametrize("length", [0, 1, 3])
def test_answer_rejects_malformed_input_tuples_before_inference(length):
    backend, calls = backend_for({"status": "answered", "answer": "wood"})
    with pytest.raises(ValueError, match=r"\(image, question\)"):
        Answer(backend, "What is visible?")(("missing-image.png",) * length)
    assert calls == []


@pytest.mark.parametrize("mode", ["prompted", "native", "tool"])
def test_text_tasks_share_a_backend_without_sharing_questions_or_history(image, mode):
    backend, calls = backend_for(
        {"description": "A chair."},
        {"status": "answered", "answer": "wood"},
        {"status": "unanswerable", "answer": None},
        output_mode=mode,
    )
    assert Describe(backend)(image).result == DescriptionPrediction("A chair.")
    task = Answer(backend)
    assert task((image, "What is the chair made of?")).result == AnswerPrediction("answered", "wood")
    assert task((image, "Who manufactured it?")).result == AnswerPrediction("unanswerable", None)
    assert [len(messages) for messages, _ in calls] == [1, 1, 1]


@pytest.mark.parametrize("mode", ["prompted", "native", "tool"])
def test_inconsistent_answers_can_be_corrected_and_overrides_stay_isolated(image, mode):
    backend, calls = backend_for(
        {"status": "unanswerable", "answer": "wood"},
        {"status": "answered", "answer": "wood"},
        {"status": "answered", "answer": "blue"},
        retries=1, output_mode=mode,
    )
    task = Answer(backend, "What color is the chair?", context="Assess the chair.")
    assert task((image, "What is the chair made of?")).result == AnswerPrediction("answered", "wood")
    assert task(image).result == AnswerPrediction("answered", "blue")
    assert task.question == "What color is the chair?"
    assert task.context == "Assess the chair."
    assert [len(messages) for messages, _ in calls] == [1, 3, 1]


def test_failed_answer_override_preserves_default_and_remains_an_error(image):
    backend, _ = backend_for(
        {"status": "answered", "answer": None},
        {"status": "answered", "answer": "wood"},
    )
    task = Answer(backend, "What is the chair made of?", context="Assess the chair.")
    with pytest.raises(InvalidModelResponseError):
        task((image, "Who manufactured the chair?"))
    assert task.question == "What is the chair made of?"
    assert task.context == "Assess the chair."
    assert task(image).result == AnswerPrediction("answered", "wood")


@pytest.mark.parametrize("default", [None, "What material is the chair?"])
def test_answer_pipeline_publishes_and_checks_configured_inputs(image, default):
    backend, calls = backend_for({"status": "answered", "answer": "wood"})
    pipeline = Pipeline([Answer(backend, default)])
    contract = pipeline.validate(strict=True)
    expected = tuple[ImageInput, str] if default is None else ImageInput | tuple[ImageInput, str]
    assert contract.input_type == expected
    assert contract.output_type == TaskOutput[AnswerPrediction]
    assert pipeline((image, "What material is the chair?")).result == AnswerPrediction("answered", "wood")
    if default is None:
        with pytest.raises(PipelineValidationError):
            pipeline.validate(pipeline_input_type=ImagePayload, strict=True)
    else:
        pipeline.validate(pipeline_input_type=ImagePayload, strict=True)
        assert pipeline(image).result == AnswerPrediction("answered", "wood")
    with pytest.raises(PipelineValidationError):
        pipeline.validate(pipeline_input_type=tuple[ImagePayload, int], strict=True)
    assert len(calls) == (1 if default is None else 2)


@pytest.mark.parametrize("mode", ["prompted", "native", "tool"])
def test_dynamic_attributes_use_current_schema_with_fresh_backend_history(image, mode):
    backend, calls = backend_for(
        {"attributes": {"material": "wood"}},
        {"attributes": {"size": "large"}},
        output_mode=mode,
    )
    task = Attributes(backend)
    assert task((image, {"material": ["wood", "metal"]})).result.attributes == {"material": "wood"}
    assert task((image, {"size": ["small", "large"]})).result.attributes == {"size": "large"}
    assert [len(messages) for messages, _ in calls] == [1, 1]
    assert task.attributes is task._spec is task._instruction is None


@pytest.mark.parametrize("mode", ["prompted", "native", "tool"])
def test_output_modes_validate_task_constraints(image, mode):
    backend, calls = backend_for({"labels": ["clean"]}, output_mode=mode)
    assert Classify(backend, ["clean", "dirty"])(image).result.labels == ("clean",)
    assert len(calls) == 1


def test_validation_feedback_can_correct_response(image):
    backend, calls = backend_for({"labels": ["unknown"]}, {"labels": ["clean"]}, retries=1)
    assert Classify(backend, ["clean", "dirty"])(image).result.labels == ("clean",)
    assert len(calls) == 2
    assert len(calls[1][0]) > len(calls[0][0])


def test_ground_correction_preserves_multiple_matches(image):
    left = {"x1": 0.1, "y1": 0.2, "x2": 0.4, "y2": 0.8}
    right = {"x1": 0.6, "y1": 0.2, "x2": 0.9, "y2": 0.8}
    backend, calls = backend_for(
        {"boxes": [left, {**right, "x2": 2}]}, {"boxes": [left, right]}, retries=1,
    )
    result = Ground(backend, "the red window", single_target=False)(image)
    np.testing.assert_array_equal(result.result.boxes, [[20, 20, 80, 80], [120, 20, 180, 80]])
    assert len(calls) == result.usage.requests == 2


def test_correction_budget_is_bounded(image):
    backend, calls = backend_for({"labels": ["unknown"]}, retries=2)
    with pytest.raises(InvalidModelResponseError):
        Classify(backend, ["clean"])(image)
    assert len(calls) == 3


def test_malformed_output_is_an_invalid_response(image):
    backend, calls = backend_for("no structured answer")
    with pytest.raises(InvalidModelResponseError):
        Classify(backend, ["clean"])(image)
    assert len(calls) == 1


@pytest.mark.parametrize("mode", ["prompted", "native", "tool"])
def test_syntax_errors_preserve_parse_details(image, mode):
    backend, _ = backend_for('{"labels":[', output_mode=mode)
    with pytest.raises(ResponseSyntaxError, match="Invalid JSON") as caught:
        Classify(backend, ["clean"])(image)
    assert isinstance(caught.value, InvalidModelResponseError)
    assert caught.value.__cause__ is not None


@pytest.mark.parametrize("mode", ["custom", "prompted", "native", "tool"])
@pytest.mark.parametrize(("make_task", "payload", "error_type", "detail"), [
    (lambda b: Classify(b, ["clean"]), ["clean"], ResponseSchemaError, "Input should"),
    (lambda b: Classify(b, ["clean"]), {}, ResponseSchemaError, "labels"),
    (lambda b: Classify(b, ["clean"]), {"labels": "clean"}, ResponseSchemaError, "list"),
    (lambda b: Classify(b, ["clean"]), {"labels": [1]}, ResponseSchemaError, "labels.0"),
    (lambda b: Classify(b, ["clean"]), {"labels": []}, ResponseSchemaError, "at least 1"),
    (lambda b: Classify(b, ["clean"]), {"labels": ["clean", "clean"]}, ResponseSchemaError, "at most 1"),
    (lambda b: Classify(b, ["clean"]), {"labels": ["clean"], "extra": True}, ResponseSchemaError, "extra"),
    (lambda b: Classify(b, ["clean"]), {"labels": ["unknown"]}, ResponseConstraintError, "labels.0"),
    (lambda b: ClassifyMultiLabel(b, ["clean", "dirty"]), {"labels": ["clean", "clean"]}, ResponseConstraintError, "unique"),
    (lambda b: Ground(b, "chair", geometry="point"),
     {"points": [{"x": 0.5, "y": 0.5}, {"x": [0.55, 0.24], "y": 0.5}]},
     ResponseSchemaError, r"points\.1\.x"),
    (lambda b: Ground(b, "chair", geometry="point", single_target=True),
     {"status": "found", "point": {"x": "0.5", "y": 0.5}}, ResponseSchemaError, r"point\.x"),
    (lambda b: Ground(b, "chair", geometry="point", single_target=True),
     {"status": "found", "point": {"x": 2, "y": 0.5}}, ResponseConstraintError, r"point\.x"),
    (lambda b: Ground(b, "chair"),
     {"boxes": [{"x1": 0, "y1": 0, "x2": 1, "y2": 1}, {"x1": 0, "y1": 0, "x2": 0, "y2": 0}]},
     ResponseConstraintError, r"(?s)boxes\.1.*Boxes require"),
    (lambda b: Ground(b, "chair", single_target=True), {"status": "found", "box": {"x1": 0, "y1": 0, "x2": 0, "y2": 0}},
     ResponseConstraintError, r"(?s)box.*Boxes require"),
    (lambda b: Describe(b), {"description": " \n"}, ResponseConstraintError, "nonempty"),
    (lambda b: Describe(b), {"description": ""}, ResponseConstraintError, "at least 1"),
    (lambda b: Answer(b, "What color?"), {"status": "answered", "answer": None}, ResponseConstraintError, "required"),
])
def test_response_errors_distinguish_structure_from_values(image, mode, make_task, payload, error_type, detail):
    if mode == "custom":
        backend = lambda request: ModelResponse((payload,))
    else:
        # Tool-call arguments are a dict or raw JSON string in the SDK.
        backend, _ = backend_for(json.dumps(payload) if isinstance(payload, list) else payload, output_mode=mode)
    with pytest.raises(error_type, match=detail) as caught:
        make_task(backend)(image)
    assert type(caught.value) is error_type
    assert isinstance(caught.value, InvalidModelResponseError)
    assert caught.value.__cause__ is not None


def test_mixed_schema_and_constraint_errors_retain_both_details(image):
    backend, _ = backend_for({"labels": ["unknown"], "extra": True})
    with pytest.raises(ResponseSchemaError) as caught:
        Classify(backend, ["clean"])(image)
    assert "labels.0" in str(caught.value)
    assert "extra" in str(caught.value)


@pytest.mark.parametrize("mode", ["prompted", "native", "tool"])
@pytest.mark.parametrize(("first", "last", "error_type"), [
    ({"labels": ["unknown"]}, '{"labels":[', ResponseSyntaxError),
    ('{"labels":[', {"labels": ["unknown"]}, ResponseConstraintError),
    ({"labels": ["unknown"]}, {}, ResponseSchemaError),
    ({"labels": ["unknown"]}, AIResponse(parts=[]), InvalidModelResponseError),
])
def test_error_category_follows_final_attempt(image, mode, first, last, error_type):
    backend, calls = backend_for(first, last, retries=1, output_mode=mode)
    with pytest.raises(error_type) as caught:
        Classify(backend, ["clean"])(image)
    assert type(caught.value) is error_type
    assert len(calls) == 2
    # All original causes remain inspectable, without a circular cause chain.
    cause, seen = caught.value, set()
    while cause is not None:
        assert id(cause) not in seen
        seen.add(id(cause))
        cause = cause.__cause__


def test_execution_error_preserves_cause(image):
    failure = RuntimeError("inference service unavailable")
    backend, _ = backend_for(failure)
    with pytest.raises(ModelExecutionError) as caught:
        Classify(backend, ["clean"])(image)
    assert caught.value.__cause__ is failure


def test_shared_backend_does_not_share_task_schema_or_history(image):
    backend, calls = backend_for(
        {"labels": ["clean"]}, {"detections": []}, {"labels": ["dirty"]},
    )
    classify = Classify(backend, ["clean", "dirty"])
    detect = Detect(backend, ["window"])
    assert classify(image).result.labels == ("clean",)
    assert detect(image).result.instances == ()
    assert classify(image).result.labels == ("dirty",)
    assert [len(messages) for messages, _ in calls] == [1, 1, 1]


def test_usage_includes_corrections_and_is_scoped_to_each_call(image):
    def response(label, *, cost, reported):
        return AIResponse(
            parts=[TextPart(json.dumps({"labels": [label]}))],
            usage=RequestUsage(input_tokens=100, output_tokens=20, cache_read_tokens=30,
                               cache_write_tokens=10, output_reasoning_tokens=5, cost=Decimal(cost)),
            provider_details={"cost": reported},
        )

    backend, _ = backend_for(
        response("unknown", cost="0.002", reported=0.001),
        response("clean", cost="0.003", reported=0.002),
        response("clean", cost="0", reported=0),
        retries=1,
    )
    task = Classify(backend, ["clean"])
    first = task(image).usage
    second = task(image).usage
    assert first == Usage(input_tokens=200, output_tokens=40, cache_read_tokens=60,
                          cache_write_tokens=20, output_reasoning_tokens=10, requests=2,
                          estimated_cost=Decimal("0.005"), reported_cost=Decimal("0.003"))
    assert first.total_tokens == 240
    assert second.requests == 1
    assert second.input_tokens == 100 and second.output_tokens == 20
    assert second.estimated_cost == second.reported_cost == Decimal(0)


def test_partial_provider_cost_is_not_reported_as_a_total(image):
    backend, _ = backend_for(
        AIResponse(parts=[TextPart('{"labels": ["unknown"]}')],
                   usage=RequestUsage(input_tokens=100, output_tokens=10),
                   provider_details={"cost": 0.001}),
        AIResponse(parts=[TextPart('{"labels": ["clean"]}')],
                   usage=RequestUsage(input_tokens=100, output_tokens=10)),
        retries=1,
    )
    usage = Classify(backend, ["clean"])(image).usage
    assert usage.requests == 2
    assert usage.reported_cost is None and usage.estimated_cost is None


@pytest.mark.parametrize("reported_cost", ["unavailable", "NaN"])
@pytest.mark.parametrize(("last_reply", "expected_error"), [
    ({"labels": ["clean"]}, None),
    ({}, ResponseSchemaError),
])
def test_invalid_provider_cost_preserves_retry_outcome_and_usage(image, reported_cost, last_reply, expected_error):
    backend, _ = backend_for(
        AIResponse(parts=[TextPart('{"labels": ["unknown"]}')],
                   usage=RequestUsage(input_tokens=10, output_tokens=2, cost=Decimal("0.001")),
                   provider_details={"cost": reported_cost}),
        AIResponse(parts=[TextPart(json.dumps(last_reply))],
                   usage=RequestUsage(input_tokens=20, output_tokens=4, cost=Decimal("0.002")),
                   provider_details={"cost": "0.002"}),
        retries=1,
    )
    task = Classify(backend, ["clean"])
    if expected_error is None:
        output = task(image)
        assert output.result.labels == ("clean",)
        usage = output.usage
    else:
        with pytest.raises(expected_error, match="labels") as caught:
            task(image)
        usage = caught.value.usage
    assert usage == Usage(input_tokens=30, output_tokens=6, requests=2, estimated_cost=Decimal("0.003"))


def test_missing_usage_is_identified_and_unknown_cost_is_not_zero(image):
    backend, _ = backend_for(AIResponse(
        parts=[TextPart('{"labels": ["clean"]}')],
        usage=RequestUsage(unmeasured_requests=1),
    ))
    usage = Classify(backend, ["clean"])(image).usage
    assert usage.requests == usage.unmeasured_requests == 1
    assert usage.total_tokens == 0
    assert usage.estimated_cost is None and usage.reported_cost is None


def test_backend_preserves_pydantic_ai_price_estimates(image):
    model = FunctionModel(
        lambda messages, info: AIResponse(
            parts=[TextPart('{"labels": ["clean"]}')],
            usage=RequestUsage(input_tokens=100, output_tokens=10),
            provider_name="openai",
        ),
        model_name="gpt-4o-mini",
    )
    usage = Classify(PydanticAIBackend(model), ["clean"])(image).usage
    assert usage.estimated_cost is not None and usage.estimated_cost > 0
    assert usage.reported_cost is None


@pytest.mark.parametrize("usage", [None, Usage(input_tokens=100, output_tokens=20)])
@pytest.mark.parametrize(("task", "payload"), [
    (lambda b: Classify(b, ["clean"]), {"labels": ["clean"]}),
    (lambda b: ClassifyMultiLabel(b, ["clean"]), {"labels": []}),
    (lambda b: Detect(b, ["window"]), {"detections": []}),
    (lambda b: Ground(b, "window"), {"boxes": []}),
    (lambda b: Ground(b, "window", geometry="point"), {"points": []}),
    (lambda b: Attributes(b, {"color": ["red"]}), {"attributes": {"color": "red"}}),
    (lambda b: Describe(b), {"description": "A red chair."}),
    (lambda b: Answer(b, "What color?"), {"status": "answered", "answer": "red"}),
])
def test_task_results_preserve_optional_backend_usage(image, task, payload, usage):
    def backend(request):
        assert "usage" not in request.prediction_spec.schema["properties"]
        return ModelResponse((payload,), usage=usage)

    output = Pipeline([task(backend)])(image)
    prediction, reported_usage = output
    assert prediction is output.result
    assert reported_usage is output.usage is usage
    assert not hasattr(prediction, "usage")


@pytest.mark.parametrize(("task", "payload", "result_type"), [
    (lambda b: Classify(b, ["clean"]), {"labels": ["clean"]}, ClassificationPrediction),
    (lambda b: ClassifyMultiLabel(b, ["clean"]), {"labels": []}, ClassificationPrediction),
    (lambda b: Detect(b, ["window"]), {"detections": []}, DetectionPrediction),
    (lambda b: Ground(b, "window"), {"boxes": []}, GroundingPrediction),
    (lambda b: Attributes(b, {"color": ["red"]}),
     {"attributes": {"color": "red"}}, AttributesPrediction),
    (lambda b: Describe(b), {"description": "A red chair."}, DescriptionPrediction),
    (lambda b: Answer(b, "What color is the chair?"),
     {"status": "answered", "answer": "red"}, AnswerPrediction),
])
def test_operator_runs_and_validates_in_pipeline(image, task, payload, result_type):
    backend, _ = backend_for(payload)
    operator = task(backend)
    pipeline = Pipeline([operator])
    contract = pipeline.validate(strict=True)
    expected_input = ImageInput
    if result_type in (GroundingPrediction, AnswerPrediction):
        expected_input = ImageInput | tuple[ImageInput, str]
    elif result_type is AttributesPrediction:
        expected_input = ImageInput | tuple[ImageInput, AttributeChoices]
    elif isinstance(operator, (Classify, Detect)):
        expected_input = ImageInput | tuple[ImageInput, LabelChoices]
    assert contract.input_type == expected_input
    assert contract.output_type == TaskOutput[result_type]
    result = pipeline(image)
    assert isinstance(result, TaskOutput)
    assert isinstance(result.result, result_type)
    assert is_dataclass(result.result)


@pytest.mark.parametrize("labels", [[], ["clean", "clean"], [" "], "clean", {"clean": 3}])
def test_invalid_vocabularies_fail_before_inference(labels):
    backend, calls = backend_for({"labels": ["clean"]})
    with pytest.raises(ValueError):
        Classify(backend, labels)
    assert calls == []


@pytest.mark.parametrize("image", [
    ImagePayload(np.zeros((10, 10, 3), dtype=np.float32)),
    ImagePayload(np.zeros((3, 10, 10), dtype=np.uint8), layout="CHW"),
    ImagePayload(np.zeros((10, 10, 4), dtype=np.uint8)),
    ImagePayload(np.zeros((0, 10, 3), dtype=np.uint8)),
])
def test_bad_images_fail_before_inference(image):
    backend, calls = backend_for({"labels": ["clean"]})
    with pytest.raises(ValueError):
        Classify(backend, ["clean"])(image)
    assert calls == []


def test_task_boundary_validates_other_backend_responses(image):
    def invalid_backend(request):
        return ModelResponse(({"labels": ["outside-vocabulary"]},))

    with pytest.raises(InvalidModelResponseError):
        Classify(invalid_backend, ["clean"])(image)


def test_backend_requires_initialized_model_and_valid_settings():
    with pytest.raises(TypeError, match="initialized"):
        PydanticAIBackend("provider:model")
    model = FunctionModel(lambda messages, info: AIResponse(parts=[TextPart("{}")]))
    with pytest.raises(ValueError, match="output_mode"):
        PydanticAIBackend(model, output_mode="unsupported")
    for retries in (-1, True, 1.5):
        with pytest.raises(ValueError, match="retries"):
            PydanticAIBackend(model, retries=retries)
