"""Private Pydantic wire schemas; public task values are plain dataclasses."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Literal

from pydantic import (
    BaseModel, ConfigDict, Field, ValidationError, create_model,
    field_validator, model_validator,
)

from ._response_errors import validation_error
from .errors import ResponseConstraintError, ResponseSchemaError
from .types import PredictionSpec


class _WireModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _Selection(_WireModel):
    labels: list[str]

    @field_validator("labels")
    @classmethod
    def unique_labels(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("Selected labels must be unique")
        return value


class _DescriptionSchema(_WireModel):
    model_config = ConfigDict(title="_Description")
    description: str = Field(min_length=1)

    @field_validator("description")
    @classmethod
    def nonempty_description(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("description must be a nonempty string")
        return value


class _AnswerSchema(_WireModel):
    model_config = ConfigDict(title="_Answer")
    status: Literal["answered", "unanswerable"]
    answer: str | None = Field(min_length=1)

    @model_validator(mode="after")
    def consistent(self) -> _AnswerSchema:
        if self.answer is not None and not self.answer.strip():
            raise ValueError("answer must be a nonempty string or null")
        if (self.status == "answered") != (self.answer is not None):
            raise ValueError("An answer is required exactly when status is answered")
        return self


class _Box(_WireModel):
    x1: float = Field(ge=0, le=1, allow_inf_nan=False)
    y1: float = Field(ge=0, le=1, allow_inf_nan=False)
    x2: float = Field(ge=0, le=1, allow_inf_nan=False)
    y2: float = Field(ge=0, le=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def ordered(self) -> _Box:
        if self.x1 >= self.x2 or self.y1 >= self.y2:
            raise ValueError("Boxes require x1 < x2 and y1 < y2")
        return self


class _BoxGroundingSchema(_WireModel):
    model_config = ConfigDict(title="_Grounding")
    status: Literal["found", "not_found", "ambiguous"]
    box: _Box | None

    @model_validator(mode="after")
    def consistent(self) -> _BoxGroundingSchema:
        if (self.status == "found") != (self.box is not None):
            raise ValueError("A box is required exactly when status is found")
        return self


class _Point(_WireModel):
    x: float = Field(ge=0, le=1, allow_inf_nan=False)
    y: float = Field(ge=0, le=1, allow_inf_nan=False)


class _PointGroundingSchema(_WireModel):
    model_config = ConfigDict(title="_PointGrounding")
    status: Literal["found", "not_found", "ambiguous"]
    point: _Point | None

    @model_validator(mode="after")
    def consistent(self) -> _PointGroundingSchema:
        if (self.status == "found") != (self.point is not None):
            raise ValueError("A point is required exactly when status is found")
        return self


class _MultiBoxGroundingSchema(_WireModel):
    model_config = ConfigDict(title="_Grounding")
    boxes: list[_Box]


class _MultiPointGroundingSchema(_WireModel):
    model_config = ConfigDict(title="_PointGrounding")
    points: list[_Point]


def _spec(model: type[BaseModel]) -> PredictionSpec:
    def validate(data: object) -> Mapping[str, object]:
        try:
            value = model.model_validate(data)
        except ValidationError as exc:
            raise validation_error(exc) from exc
        return value.model_dump(mode="json", by_alias=True)

    return PredictionSpec(schema=model.model_json_schema(), validate=validate)


def batch_response_schema(
    item: PredictionSpec, image_ids: tuple[str, ...],
) -> tuple[Mapping[str, object], Callable[[object], Mapping[str, object]]]:
    """Build the schema and validator for a grouped model reply."""
    if item.schema.get("type", "object") != "object":
        raise ValueError("Grouped prediction schemas must describe an object")
    supported = {
        "type", "properties", "required", "additionalProperties", "$defs",
        "title", "description", "default", "examples", "deprecated", "readOnly", "writeOnly", "$comment",
    }
    unsupported = item.schema.keys() - supported
    if unsupported:
        raise ValueError(f"Unsupported keywords in grouped prediction schema: {', '.join(sorted(unsupported))}")

    properties = item.schema.get("properties", {})
    required = item.schema.get("required", ())
    if "image_id" in properties or "image_id" in required:
        raise ValueError("'image_id' is reserved for grouped predictions")
    record = {
        "type": "object",
        "properties": {"image_id": {"type": "string", "enum": list(image_ids)}, **properties},
        "required": ["image_id", *required],
        "additionalProperties": item.schema.get("additionalProperties", True),
    }
    schema = {
        "title": "ImagePredictions",
        "type": "object",
        "properties": {"results": {
            "type": "array", "items": record,
            "minItems": len(image_ids), "maxItems": len(image_ids),
        }},
        "required": ["results"],
        "additionalProperties": False,
    }
    if "$defs" in item.schema:
        schema["$defs"] = item.schema["$defs"]

    def validate(data: object) -> Mapping[str, object]:
        if not isinstance(data, Mapping) or data.keys() != {"results"} or not isinstance(data["results"], list):
            raise ResponseSchemaError("Expected an object containing a results list")
        results = {}
        for row in data["results"]:
            if not isinstance(row, Mapping) or not isinstance(row.get("image_id"), str):
                raise ResponseSchemaError("Each result requires a string image_id")
            image_id = row["image_id"]
            if image_id not in image_ids or image_id in results:
                raise ResponseConstraintError(f"Unknown or duplicate image ID: {image_id!r}")
            results[image_id] = item.validate({key: value for key, value in row.items() if key != "image_id"})
        if results.keys() != set(image_ids):
            missing = sorted(set(image_ids) - results.keys())
            raise ResponseSchemaError(f"Missing image IDs: {missing}")
        return {"results": [results[image_id] for image_id in image_ids]}

    return schema, validate


def _label_type(choices: Mapping[str, str]):
    return Literal.__getitem__(tuple(choices))


def description_spec() -> PredictionSpec:
    return _spec(_DescriptionSchema)


def answer_spec() -> PredictionSpec:
    return _spec(_AnswerSchema)


def classification_spec(choices: Mapping[str, str], *, multiple: bool) -> PredictionSpec:
    label = _label_type(choices)
    model = create_model(
        "_MultiLabelSchema" if multiple else "_ClassificationSchema",
        __base__=_Selection,
        __config__=ConfigDict(title="MultiLabelPrediction" if multiple else "ClassificationPrediction"),
        labels=(
            list[label],
            Field(min_length=0 if multiple else 1, max_length=len(choices) if multiple else 1),
        ),
    )
    return _spec(model)


def detection_spec(choices: Mapping[str, str]) -> PredictionSpec:
    item = create_model(
        "DetectedInstance",
        __base__=_WireModel,
        label=(_label_type(choices), ...),
        box=(_Box, ...),
    )
    model = create_model(
        "_DetectionSchema",
        __base__=_WireModel,
        __config__=ConfigDict(title="DetectionPrediction"),
        detections=(list[item], ...),
    )
    return _spec(model)


def grounding_spec(geometry: Literal["box", "point"], *, single_target: bool) -> PredictionSpec:
    if geometry == "point":
        return _spec(_PointGroundingSchema if single_target else _MultiPointGroundingSchema)
    if geometry == "box":
        return _spec(_BoxGroundingSchema if single_target else _MultiBoxGroundingSchema)
    raise ValueError("geometry must be 'box' or 'point'")


def attributes_spec(attributes: Mapping[str, Mapping[str, str]]) -> PredictionSpec:
    # Aliases permit arbitrary attribute names, including Pydantic-reserved names.
    fields = {
        f"attribute_{index}": (_label_type(choices), Field(alias=name))
        for index, (name, choices) in enumerate(attributes.items())
    }
    values = create_model("AttributeValues", __base__=_WireModel, **fields)
    model = create_model(
        "_AttributesSchema",
        __base__=_WireModel,
        __config__=ConfigDict(title="AttributePrediction"),
        attributes=(values, ...),
    )
    return _spec(model)
