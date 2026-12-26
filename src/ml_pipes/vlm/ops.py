from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from time import perf_counter
from types import UnionType
from typing import Any, Literal, TypeAlias, TypeVar, Union, get_args, get_origin, overload

from ml_pipes.core import Operator
from ml_pipes.validation import is_assignable
from ml_pipes.vision import ImagePayload

from ._images import ImageInput, load_image
from ._schemas import (
    answer_spec, attributes_spec, classification_spec, description_spec,
    detection_spec, grounding_spec,
)
from .errors import InvalidModelResponseError, ResponseSchemaError
from .types import (
    AnswerPrediction, AttributesPrediction, ClassificationPrediction,
    DescriptionPrediction, DetectionPrediction, GroundingPrediction,
    ModelBackend, ModelRequest, ModelResponse, PredictionSpec, TaskOutput,
)

__all__ = ["Classify", "ClassifyMultiLabel", "Detect", "Ground", "Attributes", "Describe", "Answer"]

LabelChoices: TypeAlias = Sequence[str] | Mapping[str, str]
AttributeChoices: TypeAlias = Mapping[str, LabelChoices]
_Image = TypeVar("_Image", bound=ImageInput)
_Result = TypeVar("_Result")
_Prediction: TypeAlias = Mapping[str, object]


def _union_members(annotation: Any) -> tuple[Any, ...]:
    return get_args(annotation) if get_origin(annotation) in (Union, UnionType) else (annotation,)


def _text(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _choices(labels: LabelChoices) -> dict[str, str]:
    if isinstance(labels, Mapping):
        result = dict(labels)
        for hint in result.values():
            if not isinstance(hint, str):
                raise ValueError("Label descriptions must be strings")
    elif isinstance(labels, Sequence) and not isinstance(labels, (str, bytes)):
        names = list(labels)
        for name in names:
            _text(name, "Label")
        if len(names) != len(set(names)):
            raise ValueError("Labels must be unique")
        result = dict.fromkeys(names, "")
    else:
        raise ValueError("Labels must be a sequence or a name-to-description mapping")
    if not result:
        raise ValueError("At least one label is required")
    for name in result:
        _text(name, "Label")
    return result


def _attribute_choices(attributes: AttributeChoices) -> dict[str, dict[str, str]]:
    if not isinstance(attributes, Mapping) or not attributes:
        raise ValueError("attributes must be a nonempty mapping")
    return {
        _text(name, "Attribute name"): _choices(labels)
        for name, labels in attributes.items()
    }


def _attributes_instruction(attributes: Mapping[str, Mapping[str, str]]) -> str:
    return (
        "Predict all requested categorical attributes of the subject identified "
        "by context. Select exactly one allowed value for every attribute. "
        "Include every requested attribute and no extra attributes. "
        "Attribute choices and descriptions: " + json.dumps(attributes)
    )


def _classification_instruction(labels: Mapping[str, str]) -> str:
    return (
        "Classify the image. Select exactly one allowed label for the subject "
        "and property defined by context. This is one image-level decision. "
        "Allowed labels and descriptions: " + json.dumps(labels)
    )


class _Task:
    """Internal shared implementation for concrete task operators.

    Subclass constructors call ``_configure(model, context)`` and set
    ``_instruction`` and ``_spec`` to their request defaults. A default may be
    ``None`` when the corresponding value must be supplied per call.

    Subclasses implement a typed ``__call__`` that resolves task settings and
    passes them to ``_run`` with the task's result converter. Per-call settings
    leave stored defaults intact.

    Concrete operators use ``@Operator`` and resolve the result type from the
    upstream input shape. New task types supply
    their evaluator through ``val(validator=...)``.
    """

    model: ModelBackend
    context: str | None
    _instruction: str | None
    _spec: PredictionSpec | None

    def val(self, dataset=None, *, validator=None, **kwargs):
        """Evaluate a loaded dataset, or load this task's default evaluation dataset.

        ``dataset`` follows the HF-style dataset contract. Select splits and adapt
        columns when loading the dataset. ``validator`` accepts a custom evaluator
        class constructed with ``task``, ``dataset``, and validation options.
        """
        from . import validation

        defaults = {
            Classify: (validation.load_caltech101, validation.ClassificationValidator),
            Detect: (validation.load_coco2017, validation.DetectionValidator),
            Ground: (validation.load_refcocog, validation.GroundingValidator),
            Attributes: (validation.load_ovad, validation.AttributesValidator),
            Answer: (validation.load_vqav2, validation.AnswerValidator),
            Describe: (validation.load_coco_captions2017, validation.DescribeValidator),
        }
        default = next((value for kind, value in defaults.items() if isinstance(self, kind)), None)
        if validator is None:
            if default is None:
                raise NotImplementedError(
                    f"{type(self).__name__} has no default validator; supply validator= explicitly"
                )
            validator = default[1]
        loading_options = kwargs.keys() & {"split", "images", "dataloader", "data"}
        if loading_options:
            raise TypeError(
                f"val() does not accept {', '.join(sorted(loading_options))}; "
                "load and select the dataset first, then pass dataset=..."
            )
        started = perf_counter()
        if dataset is None:
            if default is None:
                raise ValueError("Supply dataset=... with a loaded dataset for this task")
            options = {key: kwargs[key] for key in ("max_samples", "cache_dir") if key in kwargs}
            if isinstance(self, Attributes) and self.attributes is not None:
                options["groups"] = tuple(self.attributes)
            dataset = default[0](**options)
        runner = validator(task=self, dataset=dataset, **kwargs)
        runner()
        self.metrics = runner.metrics
        if isinstance(runner, validation.BaseValidator):
            self.metrics.elapsed_seconds = perf_counter() - started
        return self.metrics

    def _configure(self, model: ModelBackend, context: str | None) -> None:
        """Validate and store the backend and context before setting defaults."""
        if not callable(model):
            raise TypeError("model must be a ModelBackend, such as PydanticAIBackend")
        if context is not None:
            _text(context, "context")
        self.model = model
        self.context = context

    @overload
    def _run(
        self,
        image: ImageInput,
        convert: Callable[[ImagePayload, _Prediction], _Result], *,
        instruction: str | None = None,
        prediction_spec: PredictionSpec | None = None,
    ) -> TaskOutput[_Result]: ...

    @overload
    def _run(
        self,
        image: list[_Image],
        convert: Callable[[ImagePayload, _Prediction], _Result], *,
        instruction: str | None = None,
        prediction_spec: PredictionSpec | None = None,
    ) -> TaskOutput[list[_Result]]: ...

    def _run(
        self,
        image: ImageInput | list[_Image],
        convert: Callable[[ImagePayload, _Prediction], _Result], *,
        instruction: str | None = None,
        prediction_spec: PredictionSpec | None = None,
    ) -> TaskOutput[_Result] | TaskOutput[list[_Result]]:
        if instruction is None:
            instruction = self._instruction
        if prediction_spec is None:
            prediction_spec = self._spec
        assert instruction is not None and prediction_spec is not None
        if self.context is not None:
            instruction += "\nContext: " + self.context
        instruction += "\nProvide a prediction matching the requested response schema."
        grouped = isinstance(image, list)
        images = image if grouped else [image]
        if not images:
            raise ValueError("A multi-image call requires at least one image")
        payloads = tuple(load_image(item) for item in images)

        request = ModelRequest(payloads, instruction, prediction_spec)
        response = self.model(request)

        if not isinstance(response, ModelResponse):
            raise InvalidModelResponseError("The backend must return a ModelResponse")
        try:
            if not isinstance(response.predictions, tuple):
                raise ResponseSchemaError("The backend must return predictions as a tuple")
            if len(response.predictions) != len(payloads):
                raise ResponseSchemaError("The backend must return one prediction per image")
            predictions = [
                convert(payload, prediction_spec.validate(prediction))
                for payload, prediction in zip(payloads, response.predictions, strict=True)
            ]
        except InvalidModelResponseError as exc:
            exc.usage = response.usage
            raise
        if grouped:
            return TaskOutput(predictions, usage=response.usage)
        return TaskOutput(predictions[0], usage=response.usage)

    def _contract(
        self, upstream: Any, prediction: Any, settings: Any = None, *, configured: bool = True,
    ) -> tuple[tuple[Any, ...], Any]:
        image_types = []
        for member in _union_members(upstream):
            tuple_args = get_args(member) if get_origin(member) is tuple else ()
            image_types.extend(_union_members(tuple_args[0] if tuple_args else member))

        lists = [image_type for image_type in image_types if image_type is list or get_origin(image_type) is list]
        images: Any = ImageInput
        output: Any = TaskOutput[prediction]
        if lists:
            # Sequence checks list element types covariantly. Keep the validated
            # list annotations in a union so other sequence types can't match them.
            grouped_images: Any = Sequence[ImageInput]
            if len(image_types) > 1 and all(is_assignable(image_type, grouped_images) for image_type in lists):
                grouped_images = Union[tuple(lists)]
            grouped_output = TaskOutput[list[prediction]]
            if len(lists) == len(image_types):
                images, output = grouped_images, grouped_output
            else:
                images |= grouped_images
                output |= grouped_output

        if settings is None:
            inputs = images
        else:
            override = tuple[images, settings]
            inputs = images | override if configured else override
        return (inputs,), output


def _classification_result(_image: ImagePayload, prediction: _Prediction) -> ClassificationPrediction:
    return ClassificationPrediction(labels=tuple(prediction["labels"]))


@Operator
class Classify(_Task):
    """Classify using labels supplied at construction or per call."""

    def __init__(
        self, model: ModelBackend, labels: LabelChoices | None = None, *, context: str | None = None
    ) -> None:
        self._configure(model, context)
        self.labels = None if labels is None else _choices(labels)
        self._spec = None if self.labels is None else classification_spec(self.labels, multiple=False)
        self._instruction = None if self.labels is None else _classification_instruction(self.labels)

    @overload
    def __call__(self, image: ImageInput) -> TaskOutput[ClassificationPrediction]: ...

    @overload
    def __call__(self, image: tuple[ImageInput, LabelChoices]) -> TaskOutput[ClassificationPrediction]: ...

    @overload
    def __call__(self, image: list[_Image] | tuple[list[_Image], LabelChoices]) -> TaskOutput[list[ClassificationPrediction]]: ...

    def __call__(self, image: Any) -> TaskOutput[ClassificationPrediction] | TaskOutput[list[ClassificationPrediction]]:
        prediction_spec, instruction = self._spec, self._instruction
        if isinstance(image, tuple):
            if len(image) != 2:
                raise ValueError("Classify requires an image or an (image, labels) tuple")
            image, choices = image
            labels = _choices(choices)
            prediction_spec = classification_spec(labels, multiple=False)
            instruction = _classification_instruction(labels)
        elif self.labels is None:
            raise ValueError("Classify requires labels at construction or when called")
        return self._run(image, _classification_result, instruction=instruction, prediction_spec=prediction_spec)

    def resolve_contract(
        self,
        upstream_annotation: Any,
        validation_error_type: type[Exception],
    ) -> tuple[tuple[Any, ...], Any]:
        return self._contract(
            upstream_annotation, ClassificationPrediction, LabelChoices, configured=self.labels is not None,
        )


@Operator
class ClassifyMultiLabel(_Task):
    def __init__(
        self, model: ModelBackend, labels: LabelChoices, *, context: str | None = None
    ) -> None:
        self._configure(model, context)
        self.labels = _choices(labels)
        self._spec = classification_spec(self.labels, multiple=True)
        self._instruction = (
            "Assess each label independently for the image and its context. "
            "Select every applicable label, once each; select none if none apply. "
            "Do not return a ranking or top-k alternatives to a single decision. "
            "Allowed labels and descriptions: " + json.dumps(self.labels)
        )

    @overload
    def __call__(self, image: ImageInput) -> TaskOutput[ClassificationPrediction]: ...

    @overload
    def __call__(self, image: list[_Image]) -> TaskOutput[list[ClassificationPrediction]]: ...

    def __call__(self, image: Any) -> TaskOutput[ClassificationPrediction] | TaskOutput[list[ClassificationPrediction]]:
        return self._run(image, _classification_result)

    def resolve_contract(
        self, upstream_annotation: Any, validation_error_type: type[Exception],
    ) -> tuple[tuple[Any, ...], Any]:
        return self._contract(upstream_annotation, ClassificationPrediction)


def _pixel_box(box: Mapping[str, float], size: tuple[int, int]) -> tuple[float, float, float, float]:
    width, height = size
    return (
        box["x1"] * width, box["y1"] * height,
        box["x2"] * width, box["y2"] * height,
    )


_GEOMETRY = (
    "Use xyxy boxes normalized to [0, 1] relative to the whole input image, "
    "with x1 < x2 and y1 < y2. Do not use pixels or a 0..1000 scale."
)


def _detection_instruction(labels: Mapping[str, str]) -> str:
    return (
        "Detect all instances matching the supplied labels and context. "
        "Search exhaustively; return an empty detections list if none match. "
        "Different instances may overlap. "
        + _GEOMETRY + "\nAllowed labels and descriptions: " + json.dumps(labels)
    )


@Operator
class Detect(_Task):
    """Detect objects using labels supplied at construction or per call."""

    def __init__(
        self, model: ModelBackend, labels: LabelChoices | None = None, *, context: str | None = None
    ) -> None:
        self._configure(model, context)
        self.labels = None if labels is None else _choices(labels)
        self._spec = None if self.labels is None else detection_spec(self.labels)
        self._instruction = None if self.labels is None else _detection_instruction(self.labels)

    @overload
    def __call__(self, image: ImageInput) -> TaskOutput[DetectionPrediction]: ...

    @overload
    def __call__(self, image: tuple[ImageInput, LabelChoices]) -> TaskOutput[DetectionPrediction]: ...

    @overload
    def __call__(self, image: list[_Image] | tuple[list[_Image], LabelChoices]) -> TaskOutput[list[DetectionPrediction]]: ...

    def __call__(self, image: Any) -> TaskOutput[DetectionPrediction] | TaskOutput[list[DetectionPrediction]]:
        prediction_spec, instruction = self._spec, self._instruction
        if isinstance(image, tuple):
            if len(image) != 2:
                raise ValueError("Detect requires an image or an (image, labels) tuple")
            image, choices = image
            labels = _choices(choices)
            prediction_spec = detection_spec(labels)
            instruction = _detection_instruction(labels)
        elif self.labels is None:
            raise ValueError("Detect requires labels at construction or when called")
        return self._run(image, self._result, instruction=instruction, prediction_spec=prediction_spec)

    @staticmethod
    def _result(image: ImagePayload, prediction: _Prediction) -> DetectionPrediction:
        detections = prediction["detections"]
        return DetectionPrediction(
            boxes=[_pixel_box(item["box"], image.size) for item in detections],
            labels=tuple(item["label"] for item in detections),
            image_size=image.size,
        )

    def resolve_contract(
        self,
        upstream_annotation: Any,
        validation_error_type: type[Exception],
    ) -> tuple[tuple[Any, ...], Any]:
        return self._contract(
            upstream_annotation, DetectionPrediction, LabelChoices, configured=self.labels is not None,
        )


@Operator
class Ground(_Task):
    """Locate instances matching a target supplied at construction or per call."""

    def __init__(
        self, model: ModelBackend, target: str | None = None, *, context: str | None = None,
        geometry: Literal["box", "point"] = "box", single_target: bool = False,
    ) -> None:
        self._configure(model, context)
        self.target = None if target is None else _text(target, "target")
        if not isinstance(single_target, bool):
            raise ValueError("single_target must be a boolean")
        self._spec = grounding_spec(geometry, single_target=single_target)
        self.geometry = geometry
        self.single_target = single_target
        if geometry == "box":
            coordinates = _GEOMETRY
        else:
            placement = (
                "Predict one point inside the target, preferably near the center of its visible "
                "body (the visible torso for a person). Predict the point directly from the image "
                if single_target else
                "Place each point inside its instance, preferably near the center of its visible "
                "body (the visible torso for a person). Predict points directly from the image "
            )
            coordinates = placement + (
                "and description. Use finite x and y normalized to [0, 1] relative to the whole "
                "input image. The origin is top-left; x increases rightward and y downward. "
                "Do not use pixels or a 0..1000 scale."
            )
        if single_target:
            selection = (
                "Resolve exactly one target in the image using the target description "
                f"and context. Return found with one {geometry} when uniquely resolved, "
                f"not_found with {geometry}=null when absent, or ambiguous with {geometry}=null "
                "when several plausible matches remain. Do not arbitrarily pick one. "
            )
        else:
            field = "boxes" if geometry == "box" else "points"
            selection = (
                "Locate the instances matching the target description and context. "
                "Honor selection rules such as a specified count or position. "
                "If several instances match and the only clue to pick one is singular wording, "
                "return all matching instances. "
                f"Return one {geometry} per instance in the {field} list. Use an empty list if none match. "
                "Different instances may overlap. "
            )
        self._instruction = selection + coordinates

    @overload
    def __call__(self, image: ImageInput) -> TaskOutput[GroundingPrediction]: ...

    @overload
    def __call__(self, image: tuple[ImageInput, str]) -> TaskOutput[GroundingPrediction]: ...

    @overload
    def __call__(self, image: list[_Image] | tuple[list[_Image], str]) -> TaskOutput[list[GroundingPrediction]]: ...

    def __call__(self, image: Any) -> TaskOutput[GroundingPrediction] | TaskOutput[list[GroundingPrediction]]:
        target = self.target
        if isinstance(image, tuple):
            if len(image) != 2:
                raise ValueError("Ground requires an image or an (image, target) tuple")
            image, target = image
        if target is None:
            raise ValueError("Ground requires a target at construction or when called")
        target = _text(target, "target")
        return self._run(
            image, self._result, instruction=self._instruction + "\nTarget: " + json.dumps(target)
        )

    def _result(self, image: ImagePayload, prediction: _Prediction) -> GroundingPrediction:
        box = prediction.get("box")
        point = prediction.get("point")
        boxes = (box,) if box is not None else prediction.get("boxes", ())
        points = (point,) if point is not None else prediction.get("points", ())
        return GroundingPrediction(
            boxes=tuple(_pixel_box(box, image.size) for box in boxes),
            image_size=image.size,
            geometry=self.geometry,
            points=tuple(
                (point["x"] * image.width, point["y"] * image.height)
                for point in points
            ),
        )

    def resolve_contract(
        self,
        upstream_annotation: Any,
        validation_error_type: type[Exception],
    ) -> tuple[tuple[Any, ...], Any]:
        return self._contract(upstream_annotation, GroundingPrediction, str, configured=self.target is not None)


@Operator
class Attributes(_Task):
    """Predict categorical attributes supplied at construction or per call."""

    def __init__(
        self,
        model: ModelBackend,
        attributes: AttributeChoices | None = None,
        *,
        context: str | None = None,
    ) -> None:
        self._configure(model, context)
        self.attributes = None if attributes is None else _attribute_choices(attributes)
        self._spec = None if self.attributes is None else attributes_spec(self.attributes)
        self._instruction = None if self.attributes is None else _attributes_instruction(self.attributes)

    @overload
    def __call__(self, image: ImageInput) -> TaskOutput[AttributesPrediction]: ...

    @overload
    def __call__(self, image: tuple[ImageInput, AttributeChoices]) -> TaskOutput[AttributesPrediction]: ...

    @overload
    def __call__(
        self, image: list[_Image] | tuple[list[_Image], AttributeChoices],
    ) -> TaskOutput[list[AttributesPrediction]]: ...

    def __call__(self, image: Any) -> TaskOutput[AttributesPrediction] | TaskOutput[list[AttributesPrediction]]:
        prediction_spec, instruction = self._spec, self._instruction
        if isinstance(image, tuple):
            if len(image) != 2:
                raise ValueError("Attributes requires an image or an (image, attributes) tuple")
            image, choices = image
            attributes = _attribute_choices(choices)
            prediction_spec = attributes_spec(attributes)
            instruction = _attributes_instruction(attributes)
        elif self.attributes is None:
            raise ValueError("Attributes requires attribute choices at construction or when called")
        return self._run(image, self._result, instruction=instruction, prediction_spec=prediction_spec)

    @staticmethod
    def _result(_image: ImagePayload, prediction: _Prediction) -> AttributesPrediction:
        return AttributesPrediction(attributes=dict(prediction["attributes"]))

    def resolve_contract(
        self,
        upstream_annotation: Any,
        validation_error_type: type[Exception],
    ) -> tuple[tuple[Any, ...], Any]:
        return self._contract(
            upstream_annotation, AttributesPrediction, AttributeChoices, configured=self.attributes is not None,
        )


@Operator
class Describe(_Task):
    """Describe visible image content, with optional focus and detail in context."""

    def __init__(self, model: ModelBackend, *, context: str | None = None) -> None:
        self._configure(model, context)
        self._spec = description_spec()
        self._instruction = (
            "Describe the image in natural language. Provide one concise, factual "
            "description of salient visible content. Use context to guide the "
            "subject, focus, language, and level of detail. Do not invent details "
            "unsupported by the image."
        )

    @overload
    def __call__(self, image: ImageInput) -> TaskOutput[DescriptionPrediction]: ...

    @overload
    def __call__(self, image: list[_Image]) -> TaskOutput[list[DescriptionPrediction]]: ...

    def __call__(self, image: Any) -> TaskOutput[DescriptionPrediction] | TaskOutput[list[DescriptionPrediction]]:
        return self._run(image, self._result)

    @staticmethod
    def _result(_image: ImagePayload, prediction: _Prediction) -> DescriptionPrediction:
        return DescriptionPrediction(description=prediction["description"])

    def resolve_contract(
        self, upstream_annotation: Any, validation_error_type: type[Exception],
    ) -> tuple[tuple[Any, ...], Any]:
        return self._contract(upstream_annotation, DescriptionPrediction)


@Operator
class Answer(_Task):
    """Answer a question supplied at construction or when calling the task."""

    def __init__(
        self, model: ModelBackend, question: str | None = None, *, context: str | None = None,
    ) -> None:
        self._configure(model, context)
        self.question = None if question is None else _text(question, "question")
        self._spec = answer_spec()
        self._instruction = (
            "Answer the supplied question about the image concisely and directly. "
            "Use visual evidence, relevant general knowledge, and any supplied context. "
            "Do not invent image-specific facts. Return answered with a nonempty answer "
            "when the answer can be determined, or unanswerable with answer=null when "
            "evidence is insufficient or the question remains ambiguous. A negative "
            "answer such as no or zero is still answered. Do not include a preamble "
            "or an unsolicited explanation."
        )

    @overload
    def __call__(self, image: ImageInput) -> TaskOutput[AnswerPrediction]: ...

    @overload
    def __call__(self, image: tuple[ImageInput, str]) -> TaskOutput[AnswerPrediction]: ...

    @overload
    def __call__(self, image: list[_Image] | tuple[list[_Image], str]) -> TaskOutput[list[AnswerPrediction]]: ...

    def __call__(self, image: Any) -> TaskOutput[AnswerPrediction] | TaskOutput[list[AnswerPrediction]]:
        question = self.question
        if isinstance(image, tuple):
            if len(image) != 2:
                raise ValueError("Answer requires an image or an (image, question) tuple")
            image, question = image
        if question is None:
            raise ValueError("Answer requires a question at construction or when called")
        question = _text(question, "question")
        return self._run(
            image, self._result, instruction=self._instruction + "\nQuestion: " + json.dumps(question)
        )

    @staticmethod
    def _result(_image: ImagePayload, prediction: _Prediction) -> AnswerPrediction:
        return AnswerPrediction(status=prediction["status"], answer=prediction["answer"])

    def resolve_contract(
        self,
        upstream_annotation: Any,
        validation_error_type: type[Exception],
    ) -> tuple[tuple[Any, ...], Any]:
        return self._contract(upstream_annotation, AnswerPrediction, str, configured=self.question is not None)
