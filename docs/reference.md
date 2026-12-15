# API reference

Public imports: `ml_pipes.vlm` and `ml_pipes.vlm.validation`. Python 3.11+.

Usage guides: [tasks](tasks.md), [model backends](model-backends.md),
and [validation](validation.md). For installation, see the [README](../README.md).

## Operators

Import from `ml_pipes.vlm`. `model` must be a callable `ModelBackend`, normally
`PydanticAIBackend`.

| Constructor | Call input | Return type |
|---|---|---|
| `Classify(model, labels=None, *, context=None)` | `ImageInput` or `tuple[ImageInput, LabelChoices]` | `TaskOutput[ClassificationPrediction]` with exactly one allowed label |
| `ClassifyMultiLabel(model, labels, *, context=None)` | `ImageInput` | `TaskOutput[ClassificationPrediction]` with zero or more distinct allowed labels |
| `Detect(model, labels=None, *, context=None)` | `ImageInput` or `tuple[ImageInput, LabelChoices]` | `TaskOutput[DetectionPrediction]`, which can contain empty detections |
| `Ground(model, target=None, *, context=None, geometry="box", single_target=False)` | `ImageInput` or `tuple[ImageInput, str]` | `TaskOutput[GroundingPrediction]` |
| `Attributes(model, attributes=None, *, context=None)` | `ImageInput` or `tuple[ImageInput, AttributeChoices]` | `TaskOutput[AttributesPrediction]` with exactly one allowed value per attribute |
| `Describe(model, *, context=None)` | `ImageInput` | `TaskOutput[DescriptionPrediction]` with one factual natural-language description |
| `Answer(model, question=None, *, context=None)` | `ImageInput` or `tuple[ImageInput, str]` | `TaskOutput[AnswerPrediction]` with an answer or an unanswerable outcome |

Each task also accepts a nonempty `list[ImageInput]`, returning
`TaskOutput[list[T]]` for its per-image prediction type `T`. Wherever the table
allows a tuple, `tuple[list[ImageInput], Settings]` applies the settings to the
whole list. [Multiple images](tasks.md#multiple-images-in-one-request)

Ground's `geometry` constructor setting accepts `"box"` (default) or `"point"`.
By default, the expression guides how many locations to return.
`single_target=True` returns one location when the model resolves a unique
match and an empty coordinate array for absence or ambiguity.

## Task inputs

`ImageInput`, `LabelChoices`, and `AttributeChoices` below describe accepted
types; they are not exports from `ml_pipes.vlm`.

### Images

`ImageInput` accepts one of:

| Type | Contract |
|---|---|
| `str` or `pathlib.Path` | Path to a local image file |
| `PIL.Image.Image` | Nonempty image; converted to RGB |
| `numpy.ndarray` | Nonempty HWC uint8 RGB array with three channels |
| `ml_pipes.vision.ImagePayload` | Nonempty uint8 array: HWC RGB/BGR with three channels, or HW GRAY |

See [image loading](tasks.md#images) for usage.

### Labels

`labels` uses `LabelChoices`:

| Type | Contract |
|---|---|
| `Sequence[str]` | Nonempty sequence of distinct, nonempty label names; a bare string is invalid |
| `Mapping[str, str]` | Nonempty mapping of nonempty label names to descriptions; descriptions may be empty |

Used by `Classify`, `ClassifyMultiLabel`, and `Detect`.

### Attributes

`attributes` uses `AttributeChoices`: a nonempty `Mapping[str, LabelChoices]`
with nonempty attribute names. Supply it at construction or per call as
`(image, attributes)`; a per-call mapping replaces all constructor choices for
that request. Stored choices and context are unchanged.

`Attributes(backend).val()` can discover choices from its dataset.

### Prompts

| Parameter | Task | Contract |
|---|---|---|
| `target` | `Ground` | Nonempty `str`; required at construction or per call as `(image, target)` |
| `question` | `Answer` | Nonempty `str`; required at construction or per call as `(image, question)` |
| `context` | All tasks | Nonempty `str` or `None` (default); constructor setting |

Per-call targets and questions replace their defaults for that request without
changing stored configuration. Missing or invalid values fail before inference.
Target, question, and attribute overrides preserve context. Describe uses
context to guide the subject, focus, language, and level of detail.

See the [task guide](tasks.md) for configuration examples.

## Result types

Import from `ml_pipes.vlm`. The output wrapper, predictions, and instance types
are frozen dataclasses. `TaskOutput[T]` has `result: T` and `usage: Usage | None`.
Unpack it as `result, usage`. When `result` is a list, it starts in input order
and can be edited. Usage describes the original call.

### Per-image predictions

| Type | Fields |
|---|---|
| `BoxInstance` | `box`: `float64` array of shape `(4,)`, pixel `xyxy`; `label`: `str` or `None` |
| `PointInstance` | `point`: `float64` array of shape `(2,)`, pixel `xy` |
| `ClassificationPrediction` | `labels: tuple[str, ...]`; `scores: Mapping[str, float]` or `None` (default) |
| `DetectionPrediction` | `boxes`: `float64` array of shape `(N, 4)`; `labels: tuple[str, ...]` aligned with rows; `image_size: tuple[int, int]`; `instances: tuple[BoxInstance, ...]` |
| `GroundingPrediction` | `boxes`: `float64` array of shape `(N, 4)`; `points`: `float64` array of shape `(N, 2)`; `image_size: tuple[int, int]`; `geometry`: `"box"` (default) or `"point"`; `instances`: tuple of `BoxInstance` or `PointInstance` according to `geometry` |
| `AttributesPrediction` | `attributes: Mapping[str, str]` |
| `DescriptionPrediction` | `description: str`; nonempty, non-whitespace text |
| `AnswerPrediction` | `status`: `"answered"` or `"unanswerable"`; `answer: str` or `None` in case of `unanswerable` |

The `boxes` and `points` arrays share coordinate values with their corresponding
rows in `instances`. Each access to a coordinate field returns a writable NumPy
view with its own shape. Empty or inactive `boxes` and `points` arrays have
shapes `(0, 4)` and `(0, 2)`, respectively. `image_size` gives the input image
dimensions as `(width, height)` in pixels.
See [coordinates and results](tasks.md#coordinates-and-results).

All task results have an optional `usage` object with these fields:

| Field | Type | Description |
|---|---|---|
| `input_tokens`, `output_tokens` | `int` | Input and output token counts; default `0` |
| `cache_read_tokens`, `cache_write_tokens`, `output_reasoning_tokens` | `int` | Cached and reasoning token counts; default `0` |
| `requests`, `unmeasured_requests` | `int` | Model-response steps and responses missing usage; default `0` |
| `estimated_cost`, `reported_cost` | `Decimal \| None` | Estimated and provider-reported costs in USD; default `None` |
| `total_tokens` | `int` | `input_tokens + output_tokens` |

See [usage](tasks.md#usage) for accounting and cost semantics.

Task results use original-image pixels and `image_size=(width, height)`.
Only the selected grounding collection can contain locations. An empty
collection means no matches were predicted. Current tasks leave scores unset.

## Model integration

Import from `ml_pipes.vlm`.

| API | Contract |
|---|---|
| `ModelBackend` | `__call__(request: ModelRequest) -> ModelResponse` |
| `PydanticAIBackend(model, *, output_mode="prompted", retries=0)` | `model` must be an initialized `pydantic_ai.models.Model` |
| `TransformersModel(model, processor, *, model_name, max_new_tokens=4096)` | PydanticAI `Model` adapter for loaded decoder-only image/text weights and a compatible processor; prompted output only |

| Parameter | Allowed values |
|---|---|
| `output_mode` | `"prompted"`, `"native"`, `"tool"`; requires matching model/provider support |
| `retries` | Nonnegative integer; structured-output correction attempts |
| `model_name` | Required model name for `TransformersModel` |
| `max_new_tokens` | Positive integer for `TransformersModel`; defaults to `4096` |

`TransformersModel` exposes `weights`, `processor`, and `max_new_tokens`.

The communication types are frozen dataclasses:

| Type | Fields |
|---|---|
| `ModelRequest` | Nonempty `images: tuple[ImagePayload, ...]` in input order; shared `instruction: str`; per-image `prediction_spec: PredictionSpec` |
| `PredictionSpec` | Per-image `schema: Mapping[str, object]`; `validate: Callable[[object], Mapping[str, object]]` |
| `ModelResponse` | `predictions: tuple[Mapping[str, object], ...]` in input order; `usage: Usage \| None` for the entire request |

See [model backends](model-backends.md) for provider setup, output modes,
retries, and custom backend integration. The
[Transformers guide](huggingface-transformers.md) covers loading, device
selection, dependencies, and supported model conventions.

## Task validation

```text
task.val(dataset=None, *, validator=None, **kwargs)
```

Returns metrics and assigns `task.metrics`. Built-in task validations use these
datasets and metric types:

| Task | Validator | Metrics | Available datasets / formats |
|---|---|---|---|
| `Classify` | `ClassificationValidator` | `ClassificationMetrics` | **`caltech101`**, `caltech256`, `cifar10`; class folders (local) |
| `Detect` | `DetectionValidator` | `DetectionMetrics` | **`coco2017`**, `coco128`; YOLO YAML/TXT (local) |
| `Ground` | `GroundingValidator` | `GroundingMetrics` | **`refcocog`** (automatic or local); `refcoco`, `refcoco+` (local) |
| `Attributes` | `AttributesValidator` | `AttributesMetrics` | **`ovad`** (automatic or local OVAD JSON) |
| `Answer` | `AnswerValidator` | `AnswerMetrics` | **`vqav2`** (automatic or local VQA v2 JSON) |
| `Describe` | `DescribeValidator` | `DescribeMetrics` | **`coco_captions2017`** (automatic or local COCO captions JSON) |
| `ClassifyMultiLabel` | Explicit custom validator required | Custom | Custom dataset |

Defaults are **bold**. Use the [dataset loaders](#dataset-loaders) and pass
loaded data as `dataset=`. Local options require your own files;
see [supported formats](validation.md#local-benchmark-formats).

Validation arguments:

| Argument | Default | Contract |
|---|---|---|
| `dataset` | `None` | Loaded `ValidationDataset`; omitted to load the task default |
| `max_samples` | `None` | Positive integer or unlimited; images, grounding expressions, attribute objects, or questions |
| `match_iou` | `0.5` | Detection only; finite value in `(0, 1]` |
| `tokenizer_version` | `"3.4.1"` | Describe only: Stanford PTB `"3.4.1"` or `"4.6.0"`; requires Java |
| `verbose` | `True` | Progress and aggregate metrics on stderr |
| `cache_dir` | `None` | Dataset/tokenizer cache override; otherwise uses Hugging Face cache settings |

`validator` is a class instantiated with `task=self`, `dataset=dataset`, and
forwarded keywords, then called without arguments.

See the [validation guide](validation.md) for dataset formats, sample selection,
scoring, failure handling, and examples.

### Dataset protocol

Import `ValidationDataset` and the sample TypedDicts from `ml_pipes.vlm.validation`:
`ClassificationSample`, `DetectionSample` (with `DetectionObjects`),
`GroundingSample`, `AttributesSample`, `AnswerSample`, and `DescribeSample`.

```python
class ValidationDataset(Protocol):
    @property
    def features(self) -> Mapping[str, Any] | None: ...

    def __iter__(self) -> Iterator[Mapping[str, Any]]: ...
```

See [sample schemas](validation.md#sample-schemas) and
[custom validation](validation.md#custom-loaders-and-validators).

### Dataset loaders

Import from `ml_pipes.vlm.validation`. Return type: Hugging Face `Dataset`.

```text
load_caltech101(*, split="val", max_samples=None, cache_dir=None)
load_caltech256(*, split="val", max_samples=None, cache_dir=None)
load_cifar10(*, split="test", classes=None, max_samples=None, cache_dir=None)
load_coco2017(*, split="val", max_samples=None, cache_dir=None)
load_coco128(*, split="val", max_samples=None, cache_dir=None)
load_refcocog(*, split="val", max_samples=None, cache_dir=None)
load_ovad(annotations=None, images=None, *, split="val", groups=None,
          max_samples=None, cache_dir=None)
load_vqav2(annotations=None, images=None, *, split="val",
           max_samples=None, cache_dir=None)
load_coco_captions2017(annotations=None, images=None, *, split="val",
                       max_samples=None, cache_dir=None)
load_classification(root, *, split="val", class_ids=None, max_samples=None, cache_dir=None)
load_yolo(data, *, split="val", max_samples=None, cache_dir=None)
load_refcoco(annotations, images, *, dataset="refcocog", split="val",
             max_samples=None, cache_dir=None)
```

See [validation calls](validation.md#calling-validation),
[Caltech-101 selection](validation.md#classify-caltech-101),
[COCO val2017 selection](validation.md#detect-coco-val2017), and
[local benchmark formats](validation.md#local-benchmark-formats).

### Validator classes

Import from `ml_pipes.vlm.validation`.

```text
BaseValidator(task, dataset, *, max_samples=None, verbose=True, cache_dir=None)
```

`DetectionValidator` adds `match_iou=0.5`;
`DescribeValidator` adds `tokenizer_version="3.4.1"`.
`validator()` returns fresh metrics and stores them as `validator.metrics`.

| Extension hook | Contract |
|---|---|
| `validate_sample(sample)` | Check required columns and target values; returns `None` |
| `predict_sample(sample)` | Return the per-image prediction from the task output's `.result` |
| `update_metrics(prediction, sample)` | Score the prediction; `None` represents a failed model call |

### Metrics

Import from `ml_pipes.vlm.validation`.

| Constructor | Task-specific members |
|---|---|
| `ClassificationMetrics(names)` | `top1`, `confusion_matrix`; result key `accuracy_top1` |
| `DetectionMetrics(names, match_iou=0.5)` | `precision`, `recall`, `f1`, `tp`, `fp`, `fn`, `match_iou` |
| `GroundingMetrics(names, *, geometry="box")` | `unique_images`, `prediction_counts`, `support`; box result keys `accuracy_iou_0.5`, `accuracy_iou_0.75`, `accuracy_iou_0.9`, `mean_iou`; point result key `point_in_box_accuracy` |
| `AttributesMetrics(attributes)` | `accuracy`, `mean_attribute_accuracy`, `macro_f1`, `attribute_decisions`, `unique_images`, `attributes`, `confusion_matrices` |
| `AnswerMetrics()` | `vqa_accuracy` (0–1), `unique_images`, `status_counts`; `names` contains answer-type reporting groups |
| `DescribeMetrics(*, tokenizer_version="3.4.1", cache_dir=None)` | `cider`, `bleu_1`–`bleu_4`, `rouge_l`, `unique_images`, `reference_captions`; `names=()` |

| Shared member | Value |
|---|---|
| `names` | Ordered tuple of class/group names |
| `results_dict` | Aggregate scores plus `samples`, `failures`, `failure_rate` |
| `summary()` | List of per-class, per-attribute, or per-type result dictionaries; Describe has one corpus row |
| `seen`, `failure_rate` | Evaluated sample count and failed-call fraction |
| `failures` | Records with `im_file`, `type`, `message`, and optional `sample_id`/`target` |
| `dataset_counts` | Dataset and evaluated counts where provided by the validator |
| `dataset_metadata` | Dataset/preparation metadata when available |
| `speed` | Mean milliseconds per sample: `load`, `inference`, `metrics` |
| `elapsed_seconds` | Total validation duration in seconds |

See [metric definitions](validation.md#metric-definitions-and-failures) and
[results](validation.md#results).

## Errors

Import from `ml_pipes.vlm`. `ResponseSyntaxError`, `ResponseSchemaError` and
`ResponseConstraintError` inherit from `InvalidModelResponseError`.

| Exception | Meaning |
|---|---|
| `FileNotFoundError` | Missing image or dataset file |
| `TypeError` | Invalid backend/model type |
| `ValueError` | Invalid task configuration, image, or dataset input |
| `InvalidModelResponseError` (`ValueError`) | Common base for invalid model responses |
| `ResponseSyntaxError` | Invalid JSON syntax |
| `ResponseSchemaError` | Invalid fields, structure or types |
| `ResponseConstraintError` | Invalid values or consistency constraints |
| `ModelExecutionError` (`RuntimeError`) | Model execution failure |

See [response error handling](model-backends.md#response-errors) for category
rules, retry behavior and examples.
