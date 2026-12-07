"""Structured vision-language task operators."""
from .backend import PydanticAIBackend
from .errors import (
    InvalidModelResponseError, ModelExecutionError, ResponseConstraintError,
    ResponseSchemaError, ResponseSyntaxError,
)
from .ops import Answer, Attributes, Classify, ClassifyMultiLabel, Describe, Detect, Ground
from .transformer import TransformersModel
from .types import (
    AnswerResult, AttributePredictionResult, BatchResult, BoxInstance, ClassificationResult,
    DescriptionResult, DetectionResult, GroundingResult,
    ModelBackend, ModelRequest, ModelResponse,
    PointInstance, PredictionSpec, Usage,
)

__all__ = [
    "Classify", "ClassifyMultiLabel", "Detect", "Ground", "Attributes", "Describe", "Answer",
    "PydanticAIBackend", "TransformersModel", "BoxInstance", "PointInstance", "ClassificationResult",
    "DetectionResult", "GroundingResult", "AttributePredictionResult", "DescriptionResult", "AnswerResult",
    "ModelBackend", "ModelRequest", "ModelResponse", "PredictionSpec", "BatchResult", "Usage",
    "InvalidModelResponseError", "ResponseSyntaxError", "ResponseSchemaError",
    "ResponseConstraintError", "ModelExecutionError",
]
