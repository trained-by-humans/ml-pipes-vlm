# Configure and run tasks

Choose a task, provide its labels or target, and add context to describe what
the model should assess. Start with an initialized
[model backend](model-backends.md); see the [API reference](reference.md#operators)
for signatures and result types.

## Images

Pass a local image path directly:

```python
from ml_pipes.vlm import Classify

task = Classify(backend, labels=["indoor", "outdoor"])
output = task("image.jpg")
print(output.result.labels)
```

`pathlib.Path` works too. Paths are loaded and decoded to BGR images;
missing files raise `FileNotFoundError`, and undecodable files raise `ValueError`.
An existing `ml_pipes.vision.ImagePayload` is used without reloading.
You can also pass a NumPy array containing a nonempty HWC uint8 RGB image.
PIL images are converted to RGB automatically.

Payloads must contain nonempty uint8 arrays: HWC RGB/BGR with three channels,
or HW GRAY. Convert normalized floats, CHW arrays, or alpha images before
calling a task.

### Multiple images in one request

Pass a nonempty list to send separate attachments with one shared instruction.
Use a model route that supports multiple images and the configured output mode.

```python
from ml_pipes.vlm import Ground

ground = Ground(backend, target="the red cup", geometry="point", single_target=True)
output = ground(["first.jpg", "second.jpg"])
first, second = output.result  # In input order
print(first.points, second.points)
```

For tasks that accept a call-time override, put the image list and the shared
override in the same tuple used for single-image calls.

Each call returns a `TaskOutput`. Its `.result` is a prediction for a single
image or a list of predictions for a list of images. A list of one sends
the same model request as a scalar image and returns a one-item prediction
list. A malformed reply or an invalid image ID fails the shared call after any
configured correction attempts.

## Labels, descriptions, and context

Use a list of distinct label names, or a mapping with descriptions to clarify
what each label means. Context identifies the subject, property, and any
aggregation rule:

```python
task = Classify(
    backend,
    labels={"clean": "No visible dirt", "dirty": "Visible dirt or stains"},
    context="Assess the chair, ignoring the surrounding room.",
)
```

`Classify` selects one label; `ClassifyMultiLabel` selects all applicable labels.
`Detect` finds matching object instances and returns labeled boxes. For its
relationship to expression-based grounding, see
[Detection vs grounding](design.md#detection-vs-grounding).

Set `Classify` and `Detect` labels at construction and override them for
individual calls:

```python
task = Classify(backend, labels=["indoor", "outdoor", "mixed"])
output = task("image.jpg")
print(output.result.labels)

output = task(("image.jpg", ["indoor", "outdoor"]))
print(output.result.labels)
```

Per-call labels replace the defaults for that request without changing stored
labels or context. If you omit the default labels, supply them with every call.
[Validation](validation.md) uses dataset labels.

## Grounding targets and geometry

Set a default target, then override it for individual requests:

```python
from ml_pipes.vlm import Ground

task = Ground(backend, target="the leftmost cat")
output = task("image.jpg")
print(output.result.boxes)

output = task(("image.jpg", "the rightmost cat"))
print(output.result.boxes)
```

If you omit the default target, supply `(image, target)` with every call.
Tuple targets must be nonempty strings, even when a default exists. Overrides
do not change the stored target or context. Missing or invalid targets raise
`ValueError` before inference.

Use `geometry="point"` for one interior point per match:

```python
task = Ground(backend, target="the leftmost cat", geometry="point")
output = task("image.jpg")
print(output.result.points)
```

Points are requested near the visible body center (the torso for people).
See the [geometry comparison](design.md#geometry).

By default, the expression determines how many objects `Ground` asks the
model to locate.

```python
task = Ground(backend, target="the two people on the right")
output = task("image.jpg")
print(output.result.boxes)
```

If “the red cup” yields two boxes, the application can use both to ask for
clarification. Use `single_target=True` for requests that expect one unique
location. An absent or ambiguous target yields an empty coordinate array in that mode.

## Attribute choices

Map each attribute name to its allowed values or value descriptions:

```python
from ml_pipes.vlm import Attributes

task = Attributes(backend, attributes={"material": ["wood", "metal"]})
output = task("image.jpg")
print(output.result.attributes)

output = task(("image.jpg", {"color": {"blue": "A blue surface", "red": ""}}))
print(output.result.attributes)
```

A per-call mapping replaces the complete attribute definition for that request;
it does not merge with the defaults. Stored choices and context stay unchanged,
including after a failed call. Empty or invalid overrides raise `ValueError`.

With `Attributes(backend)`, direct calls must supply `(image, attributes)`.
[Validation](validation.md#attributes-ovad) can discover choices
from the dataset instead.

## Descriptions and questions

Use `Describe` for a factual natural-language description. Context controls the
subject, focus, language, and level of detail; the default asks for a concise
description of salient visible content:

```python
from ml_pipes.vlm import Answer, Describe

describe = Describe(backend, context="Describe visible damage to the chair.")
output = describe("chair.jpg")
print(output.result.description)
```

Use `Answer` for an explicit question. Set a default question and override it
with `(image, question)` for an individual call:

```python
answer = Answer(backend, question="What material is the chair made of?")
output = answer("chair.jpg")
print(output.result.answer)

output = answer(("street.jpg", "What is the cyclist carrying?"))
print(output.result.status, output.result.answer)
```

Questions must be nonempty strings. A missing question or invalid override
raises `ValueError` before inference. Overrides preserve stored question and
context, and independent calls have no conversation history.

An `answered` result contains nonempty answer text. An `unanswerable` result has
`answer=None`, for example when evidence is insufficient, text is unreadable, or
a referent remains ambiguous. “No” and “zero” are answers, not abstentions.
Malformed responses and execution failures raise the usual task errors.

Answer uses visual evidence, relevant general knowledge, and supplied context.
Use context to specify a stricter evidence policy or answer language when needed.
Output wording is preserved; benchmark normalization belongs in a validator.
For allowed labels, categorical attributes, or coordinates, use the corresponding
task contract. Descriptions and free-text answers do not enforce those formats.

`Describe.val()` defaults to
[COCO Captions 2017](validation.md#describe-coco-captions).
`Answer.val()` defaults to [VQA v2](validation.md#answer-vqa-v2), with questions
supplied by the dataset.

## Coordinates and results

`Detect` and `Ground` return floating-point pixel coordinates with the origin
at the top-left corner of the input image. Boxes are `xyxy` rows and points are
`xy` rows. The tasks scale normalized model coordinates by the image width and
height, preserving fractions. Coordinates must be finite and within the image
bounds, including the edges. Boxes must have positive area and detection boxes
may overlap.

Keep fractional coordinates for geometry and metrics such as IoU. Convert them
when an API requires integers, such as NumPy indexing or slicing. For a crop,
floor `x1` and `y1` and ceil `x2` and `y2` to get slice bounds. For a point used
as an index, round it and clamp `x` to `0` through `width - 1` and `y` to `0`
through `height - 1`.

```python
from ml_pipes.vlm import Detect

task = Detect(backend, labels=["cup"])
output = task("image.jpg")
detection = output.result

print(detection.boxes)
if detection.instances:
    print(detection.instances[0].label, detection.instances[0].box)
```

```python
from ml_pipes.vlm import Ground

task = Ground(backend, target="the left cup", geometry="point")
output = task("image.jpg")
grounding = output.result

print(grounding.points)
if grounding.instances:
    print(grounding.instances[0].point)
```

Detection labels follow the box rows. Edits through coordinate arrays or
instance rows update the same values. Use a slice for in-place edits, for example
`detection.boxes[:] += 1`, because prediction fields are frozen. Use `.copy()` for an
independent array.
When filtering or reordering detections, select boxes and labels together.
Use `torch.from_numpy(detection.boxes)` to share coordinates with TorchVision.
For field types and empty shapes, see the
[API reference](reference.md#result-types). Use [validation](validation.md)
to measure prediction quality on labeled data.

## Usage

Task outputs expose optional `usage` supplied by the backend:

```python
task = Classify(backend, labels=["cat", "dog"])
output = task("image.jpg")
if output.usage is not None:
    print(output.usage.input_tokens, output.usage.output_tokens)
    print(output.usage.estimated_cost, output.usage.reported_cost)
```

`TaskOutput.usage` covers the entire call, including any structured-output
correction attempts. On a terminal response error, PydanticAI exposes available
usage on the exception.
Cached input tokens and reasoning output tokens are included in the respective
input/output totals. `requests` counts agent model-response steps; SDK transport
retries may be unobservable. A positive `unmeasured_requests` means some responses
omitted usage, so token totals are incomplete.

Costs use USD `Decimal` values. `estimated_cost` is PydanticAI's best-effort known
subtotal using its pricing data; it may be incomplete. `reported_cost` is
available when every response supplies a provider-reported charge, such as
OpenRouter. Unknown costs are `None`. Local Transformers report token counts
without monetary cost. Custom backends may omit usage entirely.

## Use in ml-pipes pipelines

Tasks also work as pipeline operators:

```python
from ml_pipes.core import Pipeline
from ml_pipes.vlm import Ground

pipeline = Pipeline([
    Ground(backend, target="the leftmost cat")
])
pipeline.validate(strict=True)

output = pipeline("image.jpg")
print(output.result.boxes)

output = pipeline(("image.jpg", "the person on the right"))
print(output.result.boxes)
```

Use the input type to select the grouped contract when the task starts the
pipeline. A preceding operator can also supply the list type. A typed `Map`
extracts predictions for downstream operators.

```python
from ml_pipes.standard import Map
from ml_pipes.vlm import GroundingPrediction, TaskOutput

def get_predictions(output: TaskOutput[list[GroundingPrediction]]) -> list[GroundingPrediction]:
    return output.result

pipeline = Pipeline([
    Ground(backend, target="the leftmost cat"),
    Map(get_predictions)
])
pipeline.validate(pipeline_input_type=list[str], strict=True)

predictions = pipeline(["first.jpg", "second.jpg"])
first, second = predictions
print(first.boxes, second.boxes)
```

The pipeline passes a tuple as one argument. Grounding without a default target
requires `(image, target)`; attributes without default choices requires
`(image, attributes)`. Answer without a default question requires
`(image, question)`. With defaults, these tasks also accept an image alone.
Describe accepts an image alone.

## Implementing a task

`_Task` in `ml_pipes.vlm.ops` is the internal shared base; its extension
interface may change. Subclasses follow this convention:

| Member | Subclass responsibility |
|---|---|
| `__init__` | Call `_configure(model, context)`, then set `_instruction` and `_spec` (`PredictionSpec`) defaults |
| `__call__` | Resolve task settings and call `_run()` with the task's prediction converter |
| `resolve_contract` | Declare the input and task output types for the upstream shape and task configuration |

An instruction or response specification may default to `None` when supplied
per call. Resolve it before calling `_run()`. The shared execution path loads
images, appends context, validates the response, and calls the converter for
each image before wrapping the predictions in a `TaskOutput`.

Decorate concrete tasks with `@Operator` and annotate their input and result
types for pipeline integration. New task types use
`.val(validator=MyValidator, ...)` for evaluation; see
[custom validation](validation.md#custom-loaders-and-validators).
