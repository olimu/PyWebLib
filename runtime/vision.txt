import json
from dataclasses import dataclass


@dataclass
class Prediction:
    label: str
    confidence: float


@dataclass
class Detection:
    label: str
    confidence: float
    x: float
    y: float
    width: float
    height: float


async def classify(photo, top_k=1):
    from pyweblib_vision import classifyImage

    result = await classifyImage(
        photo.to_base64(), top_k
    )

    predictions = json.loads(str(result))

    predictions = [
        Prediction(
            item["className"],
            item["probability"]
        )
        for item in predictions
    ]

    if top_k == 1:
        return predictions[0]

    return predictions


async def detect(photo, confidence=0.5):
    from pyweblib_vision import detectObjects

    result = await detectObjects(
        photo.to_base64(), confidence
    )

    detections = json.loads(str(result))

    return [
        Detection(
            item["class"],
            item["score"],
            *item["bbox"]
        )
        for item in detections
    ]
