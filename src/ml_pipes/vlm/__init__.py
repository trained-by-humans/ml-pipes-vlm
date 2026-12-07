"""Structured vision-language task operators."""
from .backend import PydanticAIBackend
from .errors import (
    InvalidModelResponseError, ModelExecutionError, ResponseConstraintError,
    ResponseSchemaError, ResponseSyntaxError,
)
from .ops import Answer, Attributes, Classify, ClassifyMultiLabel, Describe, Detect, Ground
from .transformer import TransformersModel
from .types import (
    AnswerPrediction, AttributesPrediction, BoxInstance, ClassificationPrediction,
    DescriptionPrediction, DetectionPrediction, GroundingPrediction,
    ModelBackend, ModelRequest, ModelResponse,
    PointInstance, PredictionSpec, TaskOutput, Usage,
)

__all__ = [
    "Classify", "ClassifyMultiLabel", "Detect", "Ground", "Attributes", "Describe", "Answer",
    "PydanticAIBackend", "TransformersModel", "BoxInstance", "PointInstance", "ClassificationPrediction",
    "DetectionPrediction", "GroundingPrediction", "AttributesPrediction", "DescriptionPrediction", "AnswerPrediction",
    "ModelBackend", "ModelRequest", "ModelResponse", "PredictionSpec", "TaskOutput", "Usage",
    "InvalidModelResponseError", "ResponseSyntaxError", "ResponseSchemaError",
    "ResponseConstraintError", "ModelExecutionError",
]
