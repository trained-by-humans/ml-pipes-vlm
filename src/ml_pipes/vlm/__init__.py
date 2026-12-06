"""Structured vision-language task operators."""
from .backend import PydanticAIBackend
from .errors import (
    InvalidModelResponseError, ModelExecutionError, ResponseConstraintError,
    ResponseSchemaError, ResponseSyntaxError,
)
from .ops import Answer, Attributes, Classify, ClassifyMultiLabel, Describe, Detect, Ground
from .transformer import TransformersModel
from .types import (
    AnswerResult, AttributePredictionResult, BoxInstance, ClassificationResult,
    DescriptionResult, DetectionResult, GroundingResult,
    ModelBackend, ModelRequest, ModelResponse,
    PointInstance, ResponseSpec, Usage,
)

__all__ = [
    "Classify", "ClassifyMultiLabel", "Detect", "Ground", "Attributes", "Describe", "Answer",
    "PydanticAIBackend", "TransformersModel", "BoxInstance", "PointInstance", "ClassificationResult",
    "DetectionResult", "GroundingResult", "AttributePredictionResult", "DescriptionResult", "AnswerResult",
    "ModelBackend", "ModelRequest", "ModelResponse", "ResponseSpec", "Usage",
    "InvalidModelResponseError", "ResponseSyntaxError", "ResponseSchemaError",
    "ResponseConstraintError", "ModelExecutionError",
]
