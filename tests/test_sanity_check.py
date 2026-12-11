"""Check all task results with synthetic responses, including installed wheels."""
from __future__ import annotations

import json
import numpy as np
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from ml_pipes.core import Pipeline
from ml_pipes.vision import ImagePayload
from ml_pipes.vlm import (
    Answer, AnswerPrediction, Attributes, AttributesPrediction, ClassificationPrediction,
    Classify, ClassifyMultiLabel, Describe, DescriptionPrediction, Detect, DetectionPrediction, Ground,
    GroundingPrediction, PydanticAIBackend,
)


def test_tasks_with_synthetic_responses() -> None:
    predictions = iter([
        {"labels": ["clean"]},
        {"labels": ["scratched", "stained"]},
        {"detections": [{
            "label": "window",
            "box": {"x1": 0.1, "y1": 0.2, "x2": 0.8, "y2": 0.9},
        }]},
        {"boxes": [
            {"x1": .1, "y1": .2, "x2": .4, "y2": .9},
            {"x1": .5, "y1": .2, "x2": .8, "y2": .9},
        ]},
        {"attributes": {"condition": "healthy", "color": "blue"}},
        {"description": "A blue window."},
        {"status": "answered", "answer": "blue"},
    ])

    def respond(messages, info):
        return ModelResponse(parts=[TextPart(json.dumps(next(predictions)))])

    backend = PydanticAIBackend(FunctionModel(respond))
    image = ImagePayload(np.zeros((100, 200, 3), dtype=np.uint8))
    operators = [
        Classify(backend, ["clean", "dirty"], context="Assess window cleanliness."),
        ClassifyMultiLabel(backend, ["scratched", "cracked", "stained"]),
        Detect(backend, ["window"]),
        Ground(backend, "the window"),
        Attributes(backend, {
            "condition": ["healthy", "damaged"], "color": ["blue", "red"],
        }),
        Describe(backend),
        Answer(backend, "What color is the window?"),
    ]
    expected = [
        ClassificationPrediction(("clean",)),
        ClassificationPrediction(("scratched", "stained")),
        DetectionPrediction([[20, 20, 160, 90]], ("window",), image_size=(200, 100)),
        GroundingPrediction([[20, 20, 80, 90], [100, 20, 160, 90]], image_size=(200, 100)),
        AttributesPrediction({"condition": "healthy", "color": "blue"}),
        DescriptionPrediction("A blue window."),
        AnswerPrediction("answered", "blue"),
    ]
    for operator, result in zip(operators, expected, strict=True):
        pipeline = Pipeline([operator])
        pipeline.validate(strict=True)
        assert pipeline(image).result == result


if __name__ == "__main__":
    test_tasks_with_synthetic_responses()
    print("Synthetic task checks passed.")
