"""Framework-independent task results and model communication contracts."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Generic, Literal, Protocol, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ml_pipes.vision import ImagePayload

__all__ = [
    "BoxInstance", "PointInstance", "ClassificationResult", "DetectionResult",
    "GroundingResult", "AttributePredictionResult", "DescriptionResult", "AnswerResult", "PredictionSpec",
    "Usage", "BatchResult", "ModelRequest", "ModelResponse", "ModelBackend",
]


@dataclass(frozen=True)
class Usage:
    """Usage across a task call, including structured-output correction attempts.

    Token totals include cached and reasoning tokens; those fields are subsets.
    Costs are in USD. Estimated cost is a best-effort known subtotal; reported
    cost is available only when every response supplies a provider charge.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_reasoning_tokens: int = 0
    requests: int = 0
    unmeasured_requests: int = 0
    estimated_cost: Decimal | None = None
    reported_cost: Decimal | None = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


_Item = TypeVar("_Item", covariant=True)


@dataclass(frozen=True)
class BatchResult(Generic[_Item]):
    """Per-image results in input order and usage for their shared request."""

    results: tuple[_Item, ...]
    usage: Usage | None = field(default=None, kw_only=True, compare=False)


@dataclass(frozen=True)
class ClassificationResult:
    labels: tuple[str, ...]
    scores: Mapping[str, float] | None = None
    usage: Usage | None = field(default=None, kw_only=True, compare=False)


def _coordinates(values: ArrayLike, width: int, name: str) -> NDArray[np.float64]:
    array = np.array(values, dtype=np.float64, copy=True, order="C")
    if array.shape == (0,):
        array = array.reshape(0, width)
    if array.ndim != 2 or array.shape[1] != width:
        raise ValueError(f"{name} must have shape (N, {width})")
    return array


def _coordinate_row(values: ArrayLike, width: int, name: str) -> NDArray[np.float64]:
    row = np.asarray(values, dtype=np.float64)
    if row.shape != (width,):
        raise ValueError(f"{name} must have shape ({width},)")
    if not row.flags.writeable:
        row = row.copy()
    return row


class _CoordinateView:
    """A dataclass field with shared values and independent array metadata."""

    def __init__(self, name: str) -> None:
        self._storage = f"_{name}"

    def __get__(self, instance: object | None, owner: type | None = None) -> NDArray[np.float64]:
        if instance is None:
            raise AttributeError(self._storage)
        return getattr(instance, self._storage).view()

    def __set__(self, instance: object, array: NDArray[np.float64]) -> None:
        object.__setattr__(instance, self._storage, array.view())


_Result = TypeVar("_Result")


def _coordinate_views(*names: str) -> Callable[[type[_Result]], type[_Result]]:
    """Install the descriptors after dataclass has collected the required fields."""
    def decorate(cls: type[_Result]) -> type[_Result]:
        for name in names:
            setattr(cls, name, _CoordinateView(name))
        return cls

    return decorate


@_coordinate_views("box")
@dataclass(frozen=True, eq=False, init=False)
class BoxInstance:
    """One pixel xyxy row and its label, when available."""

    box: NDArray[np.float64]
    label: str | None = None

    def __init__(self, box: ArrayLike, label: str | None = None) -> None:
        object.__setattr__(self, "box", _coordinate_row(box, 4, "box"))
        object.__setattr__(self, "label", label)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BoxInstance):
            return NotImplemented
        return self.label == other.label and np.array_equal(self.box, other.box)


@_coordinate_views("point")
@dataclass(frozen=True, eq=False, init=False)
class PointInstance:
    """One pixel xy row."""

    point: NDArray[np.float64]

    def __init__(self, point: ArrayLike) -> None:
        object.__setattr__(self, "point", _coordinate_row(point, 2, "point"))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PointInstance):
            return NotImplemented
        return np.array_equal(self.point, other.point)


@_coordinate_views("boxes")
@dataclass(frozen=True, eq=False, init=False)
class DetectionResult:
    """Pixel xyxy boxes and aligned labels for one input image."""

    boxes: NDArray[np.float64]
    labels: tuple[str, ...]
    image_size: tuple[int, int]
    usage: Usage | None = field(default=None, kw_only=True, compare=False)

    def __init__(
        self, boxes: ArrayLike, labels: Sequence[str], image_size: tuple[int, int], *,
        usage: Usage | None = None,
    ) -> None:
        coordinates = _coordinates(boxes, 4, "boxes")
        if isinstance(labels, str):
            raise ValueError("labels must be a sequence of strings")
        labels = tuple(labels)
        if any(not isinstance(label, str) for label in labels):
            raise ValueError("labels must be a sequence of strings")
        if len(labels) != len(coordinates):
            raise ValueError("Each box must have exactly one label")
        object.__setattr__(self, "boxes", coordinates)
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "image_size", image_size)
        object.__setattr__(self, "usage", usage)

    @property
    def instances(self) -> tuple[BoxInstance, ...]:
        return tuple(BoxInstance(box, label) for box, label in zip(self.boxes, self.labels, strict=True))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DetectionResult):
            return NotImplemented
        return (
            self.image_size == other.image_size and self.labels == other.labels
            and np.array_equal(self.boxes, other.boxes)
        )


@_coordinate_views("boxes", "points")
@dataclass(frozen=True, eq=False, init=False)
class GroundingResult:
    """Pixel xyxy boxes or xy points for one input image."""

    boxes: NDArray[np.float64]
    image_size: tuple[int, int]
    geometry: Literal["box", "point"]
    points: NDArray[np.float64]
    usage: Usage | None = field(default=None, kw_only=True, compare=False)

    def __init__(
        self, boxes: ArrayLike, image_size: tuple[int, int], geometry: Literal["box", "point"] = "box",
        points: ArrayLike = (), *, usage: Usage | None = None,
    ) -> None:
        box_rows = _coordinates(boxes, 4, "boxes")
        point_rows = _coordinates(points, 2, "points")
        if geometry not in ("box", "point"):
            raise ValueError("geometry must be 'box' or 'point'")
        if len(point_rows if geometry == "box" else box_rows):
            raise ValueError("Grounding results may only contain the selected geometry")
        object.__setattr__(self, "boxes", box_rows)
        object.__setattr__(self, "image_size", image_size)
        object.__setattr__(self, "geometry", geometry)
        object.__setattr__(self, "points", point_rows)
        object.__setattr__(self, "usage", usage)

    @property
    def instances(self) -> tuple[BoxInstance, ...] | tuple[PointInstance, ...]:
        if self.geometry == "point":
            return tuple(PointInstance(point) for point in self.points)
        return tuple(BoxInstance(box) for box in self.boxes)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GroundingResult):
            return NotImplemented
        return (
            self.image_size == other.image_size and self.geometry == other.geometry
            and np.array_equal(self.boxes, other.boxes) and np.array_equal(self.points, other.points)
        )


@dataclass(frozen=True)
class AttributePredictionResult:
    attributes: Mapping[str, str]
    usage: Usage | None = field(default=None, kw_only=True, compare=False)


@dataclass(frozen=True)
class DescriptionResult:
    description: str
    usage: Usage | None = field(default=None, kw_only=True, compare=False)


@dataclass(frozen=True)
class AnswerResult:
    status: Literal["answered", "unanswerable"]
    answer: str | None
    usage: Usage | None = field(default=None, kw_only=True, compare=False)


@dataclass(frozen=True)
class PredictionSpec:
    """Schema and validator for one image's prediction."""

    schema: Mapping[str, object]
    validate: Callable[[object], Mapping[str, object]] = field(repr=False)


@dataclass(frozen=True)
class ModelRequest:
    """Ordered images with a shared instruction and a per-image response spec."""

    images: tuple[ImagePayload, ...]
    instruction: str
    prediction_spec: PredictionSpec


@dataclass(frozen=True)
class ModelResponse:
    """Predictions in input-image order and usage for the model request."""

    predictions: tuple[Mapping[str, object], ...]
    usage: Usage | None = field(default=None, kw_only=True, compare=False)


class ModelBackend(Protocol):
    def __call__(self, request: ModelRequest) -> ModelResponse: ...
