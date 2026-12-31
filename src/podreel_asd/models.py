from pydantic import BaseModel, field_validator

from podreel_asd.config import validate_clip_url_syntax


class DetectRequest(BaseModel):
    clip_url: str  # Signed S3 URL
    clip_id: str
    clip_ext: str
    start: int
    end: int

    @field_validator("clip_url")
    @classmethod
    def check_clip_url(cls, value: str) -> str:
        return validate_clip_url_syntax(value)


class Proc(BaseModel):
    x: float
    y: float
    s: float


class Detection(BaseModel):
    trackId: int
    score: float  # Raw ASD score, not a probability
    proc: Proc


class DetectedFrame(BaseModel):
    frame: int
    detections: list[Detection]


class DetectResponse(BaseModel):
    frames: list[DetectedFrame]
